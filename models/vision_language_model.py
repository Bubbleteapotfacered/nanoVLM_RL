# 导入 JSON，用于读取和写入模型配置文件 config.json。
import json
# 导入 os，用于判断路径存在、拼接本地路径。
import os
# 导入 tempfile，用于 push_to_hub 时创建临时保存目录。
import tempfile
# 导入 asdict，用于把 dataclass 配置对象转成普通 dict。
from dataclasses import asdict
# 导入 Optional，用于类型标注可选 revision 参数。
from typing import Optional


# 导入 top-k/top-p 过滤工具，用于非 greedy 生成采样。
from models.utils import top_k_top_p_filtering
# 导入视觉编码器 ViT。
from models.vision_transformer import ViT
# 导入语言模型 decoder。
from models.language_model import LanguageModel
# 导入模态投影器，把视觉特征投影到语言 embedding 空间。
from models.modality_projector import ModalityProjector
# 导入 VLM 配置 dataclass。
from models.config import VLMConfig

# 导入 tokenizer 构造函数，用于拿到带 VLM 额外 token 的 tokenizer。
from data.processors import get_tokenizer

# 导入 PyTorch 主库。
import torch
# 导入 PyTorch 神经网络模块。
import torch.nn as nn
# 导入函数式 API，用于 cross entropy。
import torch.nn.functional as F
# 导入 safetensors 的模型加载和保存函数。
from safetensors.torch import load_model, save_model


# nanoVLM 总装模型：视觉编码器 + 模态投影器 + 语言 decoder。
class VisionLanguageModel(nn.Module):
    # 初始化 VLM，load_backbone 控制是否从 HF backbone 加载预训练权重。
    def __init__(self, cfg: VLMConfig, load_backbone=True):
        # 调用 nn.Module 初始化逻辑。
        super().__init__()
        # 保存配置对象。
        self.cfg = cfg
        # 如果需要加载 backbone 权重，则从 HF 预训练视觉模型和语言模型初始化。
        if load_backbone:
            # 打印提示，说明当前不是从零初始化 backbone。
            print("Loading from backbone weights")
            # 加载 SigLIP/SigLIP2 风格 ViT 权重。
            self.vision_encoder = ViT.from_pretrained(cfg)
            # 加载 SmolLM/Llama 风格语言模型权重。
            self.decoder = LanguageModel.from_pretrained(cfg)
        # 如果不加载 backbone，则按 cfg 从零构造模型，通常用于测试或加载完整 VLM checkpoint 前的骨架创建。
        else:
            # 从零初始化视觉编码器。
            self.vision_encoder = ViT(cfg)
            # 从零初始化语言 decoder。
            self.decoder = LanguageModel(cfg)
        # 初始化模态投影器，将 ViT 输出投影到 LM hidden size。
        self.MP = ModalityProjector(cfg)
        # 记录初始化时是否加载过 backbone 权重。
        self.load_backbone = load_backbone
        # 构造 tokenizer，并注入 VLM 特殊 token 和 chat template。
        self.tokenizer = get_tokenizer(cfg.lm_tokenizer, cfg.vlm_extra_tokens, cfg.lm_chat_template)

    # 将 input_ids 中的 <|image|> token embedding 替换成真实图像 embedding。
    def _replace_img_tokens_with_embd(self, input_ids, token_embd, image_embd):
        """
        Replace every image-token placeholder in `input_ids` with the corresponding slice
        from `image_embd`. Supports an arbitrary number of image-token placeholders per sample.
        The first example in the batch might have 2 images and the second none.
        """
        # 克隆文本 embedding，避免在原 tensor 上原地写入造成 autograd 或复用问题。
        # Clone the original embeddings to avoid in-place issues
        updated_token_embd = token_embd.clone()

        # 找出 input_ids 中所有 image token 的位置，形状是 [B, T_seq]。
        # Build a mask of all image-token positions: shape [B, T_seq]
        mask = (input_ids == self.tokenizer.image_token_id)
        # 将 image_embd 展平成所有 image token 的序列，并写入 mask 对应位置。
        updated_token_embd[mask] = image_embd.view(-1, image_embd.size(-1)).to(updated_token_embd.dtype) # torch flattens before assigning

        # 返回已经混合文本和图像 embedding 的序列。
        return updated_token_embd

    # 将 dataloader 传入的图片结构整理成模型可处理的 tensor。
    def _process_images(self, images, device):
        # 训练时 images 通常是 list，里面可能还是每个样本的 list。
        if isinstance(images, list):
            # 如果是 list of list，就把所有样本中的图片展平成一个列表。
            if images and isinstance(images[0], list):
                # 展平嵌套图片列表。
                images = [img for sublist in images for img in sublist]

            # 如果没有任何图片，返回 None，后续跳过视觉编码路径。
            if not images:  # Handle cases with no images
                # 没有图片时无需创建空 tensor。
                return None
            # 如果有图片，把图片 batch 拼接并移动到 input_ids 所在设备。
            else:
                # 沿 batch 维拼接所有 processed image tensor。
                return torch.cat(images, dim=0).to(device)
        # 如果传入的已经是 tensor，直接返回。
        return images # Already a tensor

    # 训练/验证前向传播，返回 logits 或 hidden states 以及可选 loss。
    def forward(self, input_ids, images, attention_mask=None, targets=None):
        # 整理图片输入；没有图片时为 None。
        images_tensor = self._process_images(images, input_ids.device)
        # 先把所有文本 token id 映射成 LM embedding，包括 <|image|> 占位 token。
        token_embd = self.decoder.token_embedding(input_ids) # [B, T_sequence, D_lm]

        # 如果当前 batch 有图片，就走视觉编码和模态投影路径。
        if images_tensor is not None:
            # 用 ViT 编码图像 patch，得到视觉 token 特征。
            image_embd = self.vision_encoder(images_tensor)
            # 用模态投影器把视觉 token 映射到语言模型 embedding 空间。
            image_embd = self.MP(image_embd)  # [num_images, mp_image_token_length, D_lm]
            # 将文本序列中的 <|image|> embedding 替换为 image_embd。
            token_embd = self._replace_img_tokens_with_embd(input_ids, token_embd, image_embd)

        # 将混合后的 embedding 序列送入语言 decoder；lm_use_tokens=False 时返回 hidden states。
        logits, _ = self.decoder(token_embd, attention_mask=attention_mask)

        # 默认不计算 loss，只有传入 targets 时才计算。
        loss = None
        # 训练和验证会传入 targets。
        if targets is not None:
            # 将 decoder hidden states 投影到词表 logits。
            logits = self.decoder.head(logits) # Apply LM head
            # Loss is calculated over all tokens, but `targets` (labels) will have -100 for non-answer tokens.
            # No need to slice logits based on image embedding size here, as the target mask handles it.
            # 展平 batch 和 sequence 维度后计算交叉熵，labels 为 -100 的位置会被忽略。
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)

        # 返回词表 logits 和 loss；如果未传 targets，loss 为 None。
        return logits, loss

    # 生成模式不需要梯度，torch.inference_mode 会关闭 autograd 并减少开销。
    @torch.inference_mode()
    # 自回归生成，支持 greedy 或 top-k/top-p 采样。
    def generate(self, input_ids, images, attention_mask=None, max_new_tokens=5, top_k=50, top_p=0.9, temperature=0.5, greedy=False):
        # 整理图片输入。
        images_tensor = self._process_images(images, input_ids.device)
        # 将 prompt token id 映射为 embedding，后续会替换其中的 image token 位置。
        token_embd = self.decoder.token_embedding(input_ids) # [B, T_prompt_text, D_lm]

        # 如果 prompt 对应图片存在，就生成图像 embedding 并替换占位 token。
        if images_tensor is not None:
            # 1. Process image if present
            # 用视觉编码器提取图像特征。
            image_embd = self.vision_encoder(images_tensor) # [B, T_img_feat, D_model]
            # 通过模态投影器对齐到 LM hidden size。
            image_embd = self.MP(image_embd)      # [B, mp_image_token_length, D_lm]
            # 2. Combine image and text embeddings
            # 将 <|image|> token embedding 替换为真实图像 embedding。
            token_embd = self._replace_img_tokens_with_embd(input_ids, token_embd, image_embd)

        # 当前总序列长度从 prompt 长度开始，decode 每生成一个 token 就加 1。
        current_total_seq_len = token_embd.size(1)
        # batch size 取自 input_ids。
        batch_size = input_ids.size(0) # Or token_embd.size(0)

        # --- Multimodal Prefill Phase ---
        # Prefill 阶段一次性处理完整多模态 prompt，并建立每层 KV cache。
        prefill_output, kv_cache_list = self.decoder(
            # 输入是已经混合图像和文本的 embedding。
            token_embd,
            # 使用外部传入的 padding mask。
            attention_mask=attention_mask, # Use the provided attention mask
            # None 表示没有旧 cache，会初始化新的 KV cache。
            kv_cache=None,
            # prompt 从位置 0 开始。
            start_pos=0
        )

        # 只取 prompt 最后一个位置的输出，用来预测第一个新 token。
        last_token_output_from_prefill = prefill_output[:, -1, :]

        # VLM 中 decoder 返回 hidden states，因此需要手动接 LM head 得到 logits。
        if not self.decoder.lm_use_tokens:
            # hidden state -> vocab logits。
            current_logits = self.decoder.head(last_token_output_from_prefill)
        # 如果 decoder 自己已经输出 logits，则直接使用。
        else:
            # 兼容 lm_use_tokens=True 的情况。
            current_logits = last_token_output_from_prefill

        # Store newly generated token IDs
        # 保存每一步新生成的 token id，最后会 concat 成 [B, max_new_tokens]。
        newly_generated_ids_list = []

        # --- Decode Phase by sampling tokens autoregressively using the kv-cache ---
        # Decode 阶段每次只输入新生成的一个 token，并复用 prefill 得到的 KV cache。
        for _ in range(max_new_tokens):
            # greedy 模式直接取最大 logit 的 token。
            if greedy:
                # 选择概率最高的 token id。
                next_token_id = torch.argmax(current_logits, dim=-1, keepdim=True)
            # 非 greedy 模式使用 top-k/top-p 过滤后采样。
            else:
                # 先过滤低概率候选。
                filtered_logits = top_k_top_p_filtering(current_logits, top_k=top_k, top_p=top_p)
                # 温度缩放后转成概率分布。
                probs = torch.softmax(filtered_logits / temperature, dim=-1)
                # 从概率分布中采样一个 token。
                next_token_id = torch.multinomial(probs, num_samples=1)

            # 保存当前步生成的 token。
            newly_generated_ids_list.append(next_token_id)

            # Embed the newly generated token
            # 将新 token id 映射成 embedding，作为下一步 decoder 输入。
            next_token_embed = self.decoder.token_embedding(next_token_id) # [B, 1, D_lm]

            # The start_pos for the new token is the current total sequence length *before* adding this new token
            # 新 token 的 RoPE 位置等于加入该 token 前的总长度。
            current_token_start_pos = current_total_seq_len
            # 更新总长度，供下一轮使用。
            current_total_seq_len += 1

            # update attention mask
            # 如果有 attention mask，也要给新生成 token 追加一个可见位置。
            if attention_mask is not None:
                # 在序列末尾追加一列 1，表示新 token 不是 padding。
                attention_mask = torch.cat((attention_mask, torch.ones((batch_size, 1), device=attention_mask.device, dtype=attention_mask.dtype)), dim=1)

            # With KV cache: only process the new token
            # 使用 KV cache 时，只需计算当前新 token，而不必重算完整上下文。
            decode_step_output, kv_cache_list = self.decoder(
                # 当前步 token embedding。
                next_token_embed,
                # 更新后的 attention mask。
                attention_mask=attention_mask,
                # 传入上一轮 cache，decoder 会在各层追加当前 token 的 K/V。
                kv_cache=kv_cache_list,
                # 当前 token 的绝对位置。
                start_pos=current_token_start_pos
            )

            # 当前步只有一个 token，取最后位置输出。
            last_token_output = decode_step_output[:, -1, :]

            # Apply head to get logits (if model is in embedding mode)
            # 将当前输出转成下一步采样所需 logits。
            if not self.decoder.lm_use_tokens:
                # VLM 默认走这里：hidden state -> vocab logits。
                current_logits = self.decoder.head(last_token_output)
            # 兼容 decoder 直接输出 logits 的情况。
            else:
                # 直接使用 decoder 输出。
                current_logits = last_token_output

        # 如果 max_new_tokens 为 0，就返回空的生成结果。
        if not newly_generated_ids_list: # Handle case where max_new_tokens might be 0
            # 构造形状为 [B, 0] 的 long tensor。
            return torch.empty((batch_size,0), dtype=torch.long, device=input_ids.device)

        # 将每步生成的 [B, 1] token 拼成 [B, max_new_tokens]。
        generated_ids = torch.cat(newly_generated_ids_list, dim=1)

        # Post-process to handle EOS token.
        # 如果 tokenizer 有 EOS，则把每条序列第一个 EOS 之后的 token 全部替换成 EOS。
        if self.tokenizer.eos_token_id is not None and generated_ids.numel() > 0: # Ensure generated_ids is not empty
            # 生成序列长度。
            seq_len = generated_ids.size(1)
            # 生成结果所在设备。
            device = generated_ids.device

            # 标记每个位置是否为 EOS。
            eos_mask = (generated_ids == self.tokenizer.eos_token_id) # Create a boolean mask for EOS tokens

            # 构造列索引 [0, 1, ..., seq_len-1]。
            col_indices_for_min = torch.arange(seq_len, device=device) # Create column indices [0, 1, ..., seq_len-1]

            # In eos_mask, mark positions with actual col_idx, others with a large number
            # EOS 位置保留其列索引，非 EOS 位置设成 seq_len+1，方便后续取最小 EOS 位置。
            masked_col_indices = torch.where(eos_mask, col_indices_for_min.unsqueeze(0).expand_as(generated_ids), seq_len + 1)

            # 对每个样本取最早 EOS 的列索引；如果没有 EOS，则结果是 seq_len+1。
            first_eos_indices_values = torch.min(masked_col_indices, dim=1).values

            # Clamp values to seq_len (if no EOS found, min will be seq_len + 1, clamp brings it to seq_len0. This means if no EOS, or EOS is the last token, no replacement will happen for that sample.
            # 没有 EOS 的样本会被 clamp 到 seq_len，表示不需要替换任何位置。
            actual_first_eos_indices = torch.clamp(first_eos_indices_values, max=seq_len)

            # Create column indices for comparison, shape [batch_size, seq_len]
            # 构造与 generated_ids 同形状的列索引矩阵。
            col_indices_for_comparison = torch.arange(seq_len, device=device).unsqueeze(0).expand_as(generated_ids)

            # Tokens are replaced if their column index is greater than the index of the first EOS token
            # 第一个 EOS 之后的位置需要被替换。
            replace_mask = col_indices_for_comparison > actual_first_eos_indices.unsqueeze(1)

            # 将 EOS 后的所有 token 统一设为 EOS。
            generated_ids[replace_mask] = self.tokenizer.eos_token_id

        # 返回新生成 token，不包含 prompt。
        return generated_ids

    # 类方法：从本地目录或 Hugging Face Hub 加载完整 VLM。
    @classmethod
    def from_pretrained(
        # cls 是当前类本身，用来构造模型实例。
        cls,
        # 本地模型目录或 HF Hub repo id。
        repo_id_or_path: str,
        # 可选 HF revision，例如 branch、tag 或 commit hash。
        *,
        revision: Optional[str] = None
    ) -> "VisionLanguageModel":
        """
        Load a VisionLanguageModel from a local directory or a repo on the Hugging Face Hub.

        Args:
            repo_id_or_path (str): The path to the local directory or the Hugging Face Hub repo ID.

        Returns:
            VisionLanguageModel: The loaded model.
        """
        # If local folder exists => load from there
        # 如果路径在本地存在，就按本地保存格式加载。
        if os.path.exists(repo_id_or_path):
            # 本地配置文件路径。
            config_path = os.path.join(repo_id_or_path, "config.json")
            # 本地权重文件路径。
            weights_path = os.path.join(repo_id_or_path, "model.safetensors")

            # 缺少 config.json 时直接报错。
            if not os.path.exists(config_path):
                # 抛出清晰错误，提示用户提供有效路径。
                raise ValueError(
                    f"Config file not found at {config_path}. Please provide a valid path."
                )
            # 缺少 model.safetensors 时直接报错。
            if not os.path.exists(weights_path):
                # 抛出清晰错误，提示用户提供有效路径。
                raise ValueError(
                    f"Weights file not found at {weights_path}. Please provide a valid path."
                )
        # Otherwise, assume it's a Hugging Face Hub repo
        # 如果本地不存在，则假定它是 Hugging Face Hub 仓库 ID。
        else:
            # 延迟导入 HF Hub 下载函数，避免没有加载模型时强依赖。
            from huggingface_hub import hf_hub_download

            # 从 Hub 下载 config.json。
            config_path = hf_hub_download(
                repo_id=repo_id_or_path, filename="config.json", revision=revision
            )
            # 从 Hub 下载 model.safetensors。
            weights_path = hf_hub_download(
                repo_id=repo_id_or_path, filename="model.safetensors", revision=revision
            )

        # Load config
        # 读取 JSON 配置并构造成 VLMConfig。
        with open(config_path, "r") as f:
            # 用 JSON 字段初始化 dataclass。
            cfg = VLMConfig(**json.load(f))

        # Initialize model without loading the backbone
        # 这里不重新加载 backbone，因为完整 VLM 权重马上会覆盖所有参数。
        model = cls(cfg, load_backbone=False)

        # Load safetensors weights
        # 将 safetensors 中的完整 VLM 权重加载进模型。
        load_model(model, weights_path)

        # Done!
        # 返回加载好的模型。
        return model

    # 保存模型到本地目录，格式兼容 from_pretrained。
    def save_pretrained(self, save_directory: str) -> None:
        """
        Save the model and configuration to a directory.

        Args:
            save_directory (str): The directory to save the model and config.
        """
        # Create directory if it doesn't exist
        # 如果保存目录不存在则创建。
        os.makedirs(save_directory, exist_ok=True)

        # Save config
        # 保存配置为 config.json。
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            # 将 dataclass 转成 dict，再写成漂亮缩进的 JSON。
            f.write(json.dumps(asdict(self.cfg), indent=4))

        # Save weights as safetensors
        # 保存完整模型权重为 model.safetensors。
        save_model(self, os.path.join(save_directory, "model.safetensors"))

    # 将模型保存到临时目录后上传到 Hugging Face Hub。
    def push_to_hub(self, repo_id: str, private: bool = False) -> None:
        """
        Push the model and configuration to the Hugging Face Hub.

        Args:
            repo_id (str): The repo ID on the Hugging Face Hub.
        """
        # 导入创建仓库和上传文件夹的 HF Hub API。
        from huggingface_hub import create_repo, upload_folder

        # Create repo
        # 创建或复用目标模型仓库。
        repo_url = create_repo(repo_id=repo_id, private=private, exist_ok=True)
        # 从返回对象中取规范化后的 repo id。
        repo_id = repo_url.repo_id
        # 打印创建结果。
        print("Created repo: ", repo_url)

        # 使用临时目录暂存 config、weights 和 model card。
        with tempfile.TemporaryDirectory() as save_path:
            # Save to tmp directory
            # 先按本地 pretrained 格式保存模型。
            self.save_pretrained(save_path)

            # Save model card
            # 写入一个简单 model card README。
            with open(os.path.join(save_path, "README.md"), "w") as f:
                # 将 repo_id 填入模板。
                f.write(MODEL_CARD_TEMPLATE.format(repo_id=repo_id))

            # Upload
            # 上传临时目录中的所有文件到 Hub。
            return upload_folder(
                # 目标模型仓库。
                repo_id=repo_id,
                # 仓库类型是 model。
                repo_type="model",
                # 本地待上传目录。
                folder_path=save_path,
                # Hub commit 信息。
                commit_message="Upload nanoVLM using push_to_hub",
            )


# 默认模型卡模板，push_to_hub 时写入 README.md。
MODEL_CARD_TEMPLATE = """
---
# For reference on model card metadata, see the spec: https://github.com/huggingface/hub-docs/blob/main/modelcard.md?plain=1
# Doc / guide: https://huggingface.co/docs/hub/model-cards
library_name: nanovlm
license: mit
pipeline_tag: image-text-to-text
tags:
  - vision-language
  - multimodal
  - research
---

**nanoVLM** is a minimal and lightweight Vision-Language Model (VLM) designed for efficient training and experimentation. Built using pure PyTorch, the entire model architecture and training logic fits within ~750 lines of code. It combines a ViT-based image encoder (SigLIP-B/16-224-85M) with a lightweight causal language model (SmolLM2-135M), resulting in a compact 222M parameter model.

For more information, check out the base model on https://huggingface.co/lusxvr/nanoVLM-222M.

**Usage:**

Clone the nanoVLM repository: https://github.com/huggingface/nanoVLM.
Follow the install instructions and run the following code:

```python
from models.vision_language_model import VisionLanguageModel

model = VisionLanguageModel.from_pretrained("{repo_id}")
```
"""
