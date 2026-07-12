import json
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from PIL import Image

from data.processors import get_image_processor, get_image_string, get_tokenizer


def load_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class NanoVLMRLEngine:
    """Small helper around nanoVLM for MMStar-style RL."""

    def __init__(self, model, device: str):
        self.model = model
        self.device = torch.device(device)
        self.tokenizer = get_tokenizer(
            model.cfg.lm_tokenizer,
            model.cfg.vlm_extra_tokens,
            model.cfg.lm_chat_template,
        )
        resize_to_max_side_len = getattr(model.cfg, "resize_to_max_side_len", False)
        self.image_processor = get_image_processor(
            model.cfg.max_img_size,
            model.cfg.vit_img_size,
            resize_to_max_side_len,
        )

    def prepare_prompt(self, sample: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image = Image.open(sample["image_path"]).convert("RGB")
        processed_image, grid = self.image_processor(image)
        if (
            not hasattr(self.tokenizer, "global_image_token")
            and grid[0] * grid[1] == len(processed_image) - 1
        ):
            processed_image = processed_image[1:]

        image_string = get_image_string(
            self.tokenizer,
            [grid],
            self.model.cfg.mp_image_token_length,
        )
        messages = [{"role": "user", "content": image_string + sample["question"]}]
        enc = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        return input_ids, attention_mask, processed_image.to(self.device)

    @torch.no_grad()
    def sample_response_ids(
        self,
        input_ids: torch.Tensor,
        image_tensor: torch.Tensor,
        attention_mask: torch.Tensor | None,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> torch.Tensor:
        return self.model.generate(
            input_ids,
            image_tensor,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            greedy=False,
        )

    def decode(self, ids: torch.Tensor) -> str:
        return self.tokenizer.batch_decode(ids, skip_special_tokens=True)[0]

    def response_logprob(
        self,
        prompt_ids: torch.Tensor,
        response_ids: torch.Tensor,
        image_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return sum and mean log-prob of response tokens under current policy."""
        full_ids = torch.cat([prompt_ids, response_ids], dim=1)
        attn = torch.ones_like(full_ids, device=full_ids.device)

        logits, _ = self.model(full_ids, image_tensor, attention_mask=attn, targets=None)
        if not getattr(self.model.decoder, "lm_use_tokens", False):
            logits = self.model.decoder.head(logits)
        prompt_len = prompt_ids.size(1)
        response_logits = logits[:, prompt_len - 1 : -1, :]
        response_targets = response_ids
        vocab_size = response_logits.size(-1)
        if response_targets.numel() and (
            response_targets.min().item() < 0 or response_targets.max().item() >= vocab_size
        ):
            raise ValueError(
                f"Response token id out of LM head range: "
                f"min={response_targets.min().item()}, "
                f"max={response_targets.max().item()}, vocab_size={vocab_size}"
            )

        log_probs = F.log_softmax(response_logits, dim=-1)
        selected = log_probs.gather(-1, response_targets.unsqueeze(-1)).squeeze(-1)
        return selected.sum(), selected.mean()


def cycle_rows(rows: list[dict]) -> Iterable[dict]:
    while True:
        for row in rows:
            yield row
