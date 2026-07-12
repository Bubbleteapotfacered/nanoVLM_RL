import argparse
import os
import random
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import torch.optim as optim

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.vision_language_model import VisionLanguageModel

from rl_mmstar.config import RLConfig
from rl_mmstar.policy_utils import NanoVLMRLEngine, cycle_rows, load_jsonl
from rl_mmstar.rewards import compute_reward


def parse_args() -> RLConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output_dir", default="checkpoints/mmstar_rl")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ref_device", default=None)
    parser.add_argument("--algorithm", choices=["gspo", "dapo"], default="gspo")
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--group_micro_size", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--lr_projector", type=float, default=1e-5)
    parser.add_argument("--lr_decoder", type=float, default=5e-6)
    parser.add_argument("--freeze_projector", action="store_true")
    parser.add_argument("--freeze_decoder", action="store_true")
    parser.add_argument("--train_vision", action="store_true")
    parser.add_argument("--lr_vision", type=float, default=1e-6)
    parser.add_argument("--clip_low", type=float, default=0.2)
    parser.add_argument("--clip_high", type=float, default=0.2)
    parser.add_argument("--dapo_clip_high", type=float, default=0.28)
    parser.add_argument("--kl_beta", type=float, default=0.0)
    parser.add_argument("--ref_model_path", default=None)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--min_group_reward_std", type=float, default=1e-6)
    parser.add_argument("--no_dynamic_sampling", action="store_true")
    parser.add_argument("--unparseable_reward", type=float, default=-0.25)
    parser.add_argument("--length_penalty_after", type=int, default=16)
    parser.add_argument("--length_penalty", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no_shuffle", action="store_true")
    ns = parser.parse_args()
    ns.dynamic_sampling = not ns.no_dynamic_sampling
    del ns.no_dynamic_sampling
    ns.shuffle_data = not ns.no_shuffle
    del ns.no_shuffle
    return RLConfig(**vars(ns))


def configure_optimizer(model: VisionLanguageModel, cfg: RLConfig):
    params = []
    if cfg.freeze_projector:
        for p in model.MP.parameters():
            p.requires_grad = False
    else:
        params.append({"params": model.MP.parameters(), "lr": cfg.lr_projector})

    if cfg.freeze_decoder:
        for p in model.decoder.parameters():
            p.requires_grad = False
    else:
        params.append({"params": model.decoder.parameters(), "lr": cfg.lr_decoder})

    if cfg.train_vision:
        params.append({"params": model.vision_encoder.parameters(), "lr": cfg.lr_vision})
    else:
        for p in model.vision_encoder.parameters():
            p.requires_grad = False
    if not params:
        raise ValueError("No trainable parameter groups. Check freeze flags.")
    return optim.AdamW(params)


def clipped_sequence_loss(
    current_logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantage: torch.Tensor,
    clip_low: float,
    clip_high: float,
):
    ratio = torch.exp(current_logp - old_logp)
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    objective = torch.minimum(ratio * advantage, clipped * advantage)
    return -objective


def main():
    cfg = parse_args()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = cfg.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    ref_device = cfg.ref_device or device
    if ref_device == "cuda" and not torch.cuda.is_available():
        ref_device = "cpu"
    os.makedirs(cfg.output_dir, exist_ok=True)

    rows = load_jsonl(cfg.data_path)
    if getattr(cfg, "shuffle_data", True):
        random.shuffle(rows)
    row_iter = cycle_rows(rows)

    model = VisionLanguageModel.from_pretrained(cfg.model_path).to(device)
    model.train()
    engine = NanoVLMRLEngine(model, device)
    optimizer = configure_optimizer(model, cfg)

    ref_engine = None
    if cfg.kl_beta > 0:
        ref_path = cfg.ref_model_path or cfg.model_path
        ref_model = VisionLanguageModel.from_pretrained(ref_path).to(ref_device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False
        ref_engine = NanoVLMRLEngine(ref_model, ref_device)

    print("RLConfig:", asdict(cfg))
    print(f"Policy device: {device}")
    if ref_engine is not None:
        print(f"Reference device: {ref_device}")
    print(f"Loaded {len(rows)} RL samples")

    total_updates = 0
    total_skipped = 0

    for step in range(cfg.max_steps):
        train_groups = []
        logs = []

        for _ in range(cfg.batch_size):
            sample = next(row_iter)
            prompt_ids, attention_mask, image_tensor = engine.prepare_prompt(sample)

            responses = []
            texts = []
            rewards = []
            old_logps = []
            ref_logps = []

            # Collect a group of sampled responses under the current old policy.
            model.eval()
            with torch.no_grad():
                group_micro_size = cfg.group_micro_size or cfg.group_size
                remaining = cfg.group_size
                while remaining > 0:
                    current_micro_size = min(group_micro_size, remaining)
                    for _ in range(current_micro_size):
                        response_ids = engine.sample_response_ids(
                            prompt_ids,
                            image_tensor,
                            attention_mask,
                            cfg.max_new_tokens,
                            cfg.temperature,
                            cfg.top_k,
                            cfg.top_p,
                        )
                        response_ids = response_ids.clone()
                        text = engine.decode(response_ids)
                        reward_result = compute_reward(
                            text,
                            sample,
                            unparseable_reward=cfg.unparseable_reward,
                            length_penalty_after=cfg.length_penalty_after,
                            length_penalty=cfg.length_penalty,
                        )
                        _, old_mean_logp = engine.response_logprob(prompt_ids, response_ids, image_tensor)
                        if ref_engine is not None:
                            ref_prompt_ids = prompt_ids.to(ref_device)
                            ref_response_ids = response_ids.to(ref_device)
                            ref_image_tensor = image_tensor.to(ref_device)
                            _, ref_mean_logp = ref_engine.response_logprob(
                                ref_prompt_ids,
                                ref_response_ids,
                                ref_image_tensor,
                            )
                            ref_logps.append(ref_mean_logp.detach().to(device))
                        responses.append(response_ids.detach())
                        texts.append(text)
                        rewards.append(reward_result.reward)
                        old_logps.append(old_mean_logp.detach())
                    remaining -= current_micro_size
            model.train()

            reward_t = torch.tensor(rewards, device=device, dtype=torch.float32)
            reward_std = reward_t.std(unbiased=False)
            if cfg.dynamic_sampling and reward_std.item() <= cfg.min_group_reward_std:
                logs.append({"skipped": True, "category": sample.get("category", "")})
                total_skipped += 1
                continue

            adv = (reward_t - reward_t.mean()) / (reward_std + 1e-6)
            clip_high = cfg.dapo_clip_high if cfg.algorithm == "dapo" else cfg.clip_high

            train_groups.append(
                {
                    "prompt_ids": prompt_ids,
                    "image_tensor": image_tensor,
                    "responses": responses,
                    "old_logps": old_logps,
                    "ref_logps": ref_logps,
                    "advantages": adv,
                    "clip_high": clip_high,
                }
            )

            logs.append(
                {
                    "skipped": False,
                    "category": sample.get("category", ""),
                    "reward_mean": float(reward_t.mean().item()),
                    "reward_std": float(reward_std.item()),
                    "texts": texts[:2],
                }
            )

        if not train_groups:
            print(f"step={step} skipped all groups")
            continue

        optimizer.zero_grad(set_to_none=True)
        total_losses = sum(len(group["responses"]) for group in train_groups)
        loss_sum = 0.0

        for group in train_groups:
            for resp_idx, (response_ids, old_logp, advantage) in enumerate(
                zip(group["responses"], group["old_logps"], group["advantages"])
            ):
                _, current_mean_logp = engine.response_logprob(
                    group["prompt_ids"],
                    response_ids,
                    group["image_tensor"],
                )
                loss = clipped_sequence_loss(
                    current_mean_logp,
                    old_logp,
                    advantage.detach(),
                    cfg.clip_low,
                    group["clip_high"],
                )
                if cfg.kl_beta > 0 and group["ref_logps"]:
                    # Sequence-level KL anchor: keep the trained policy close to the base VLM.
                    # A squared log-prob delta is more stable for tiny single-sample groups.
                    loss = loss + cfg.kl_beta * (
                        current_mean_logp - group["ref_logps"][resp_idx]
                    ).pow(2)
                loss_sum += float(loss.detach().item())
                (loss / total_losses).backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_updates += 1

        loss_value = loss_sum / total_losses
        print(
            f"step={step} loss={loss_value:.8f} grad_norm={float(grad_norm):.4f} "
            f"updates={total_updates} skipped={total_skipped} logs={logs[:2]}"
        )

        if (step + 1) % cfg.save_every == 0:
            save_dir = os.path.join(cfg.output_dir, f"step_{step + 1}")
            model.save_pretrained(save_dir)
            print(f"saved: {save_dir}")

    final_dir = os.path.join(cfg.output_dir, "final")
    model.save_pretrained(final_dir)
    print(f"saved: {final_dir}")


if __name__ == "__main__":
    main()
