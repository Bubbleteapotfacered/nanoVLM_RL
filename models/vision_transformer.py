# 导入数学函数，主要用于手写 attention 时计算 sqrt 缩放。
import math
# 导入 PyTorch 主库，用于张量操作、参数初始化和权重拼接。
import torch
# 导入 PyTorch 神经网络模块，所有模型层都继承或来自这里。
import torch.nn as nn
# 导入函数式 API，用于 softmax 等无状态操作。
import torch.nn.functional as F


# 这个类参考 Hugging Face SigLIP 的 patch embedding 实现。
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/siglip/modeling_siglip.py#L245
# 将输入图像切成 patch，并把每个 patch 映射为一个视觉 token。
class ViTPatchEmbeddings(nn.Module):
    # 初始化 patch embedding 层，cfg 提供图像尺寸、patch 尺寸和 hidden 维度。
    def __init__(self, cfg):
        # 调用 nn.Module 初始化逻辑。
        super().__init__()

        # ViT 接收的正方形图像尺寸。  默认512
        self.img_size = cfg.vit_img_size
        # 每个 patch 的边长。   默认16
        self.patch_size = cfg.vit_patch_size
        # patch 总数，例如 512/16=32，32x32=1024 个 patch。
        self.num_patches = (self.img_size // self.patch_size) ** 2
        # 是否使用 CLS token 汇聚整张图信息。
        self.cls_flag = cfg.vit_cls_flag
        # 每个视觉 token 的 embedding 维度。
        self.embd_dim = cfg.vit_hidden_dim

        # 用 Conv2d 提取 patch：kernel_size 和 stride 都等于 patch_size，因此每个卷积窗口对应一个 patch。
        # Conv layer to extract the patches
        self.conv = nn.Conv2d(
            # 输入是 RGB 图像，因此通道数为 3。
            in_channels=3,
            # 输出通道数就是视觉 token 的 embedding 维度。
            out_channels=self.embd_dim,
            # 卷积核大小等于 patch 大小。
            kernel_size=self.patch_size,
            # 步长等于 patch 大小，保证 patch 不重叠。
            stride=self.patch_size,
            # 不做额外 padding，要求输入尺寸能被 patch size 整除。
            padding="valid",
        )

        # 如果启用 CLS token，需要给 CLS 额外分配位置编码。
        if self.cls_flag:
            # 可学习的 CLS token，batch 维度会在 forward 中 expand。
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embd_dim))
            # 位置编码长度是 patch 数加 1，因为包含 CLS token。
            self.position_embedding = nn.Parameter(torch.rand(1, self.num_patches + 1, self.embd_dim))
        # 不使用 CLS token 时，只需要给 patch token 分配位置编码。
        else:
            # 每个 patch token 对应一个可学习位置 embedding。
            self.position_embedding = nn.Parameter(torch.rand(1, self.num_patches, self.embd_dim))

    # 前向传播：图像张量 -> patch token embedding。
    def forward(self, x):
        # 通过卷积抽取 patch 特征，形状从 [B, 3, H, W] 变为 [B, D, H/P, W/P]。
        x = self.conv(x)  # extract patches
        # 展平空间维度，把二维 patch 网格变为一维 patch 序列。
        x = x.flatten(2)  # flatten the patches into a single dimension
        # 调整维度为 Transformer 常用格式 [batch_size, num_patches, hidden_dim]。
        x = x.transpose(1, 2)  # transpose to (batch_size, num_patches, hidden_dim)

        # 如果启用 CLS token，把 CLS token 拼到序列开头。
        # Add CLS token (according to original ViT Paper) and position embeddings
        if self.cls_flag:
            # 将单个 CLS 参数复制到当前 batch 的每个样本上。
            cls_token = self.cls_token.expand(x.shape[0], -1, -1)
            # 将 CLS token 和 patch token 在序列维拼接。
            x = torch.cat((cls_token, x), dim=1)
        # 加上可学习位置编码，让模型知道每个 patch 的位置。
        x = x + self.position_embedding
        # 返回 patch embedding 序列。
        return x


# ViT 多头注意力，参考 SigLIP 和 nanoGPT 的简洁实现。
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/siglip/modeling_siglip.py#L381
# https://github.com/karpathy/nanoGPT/blob/master/model.py#L29
class ViTMultiHeadAttention(nn.Module):
    # 初始化多头自注意力层。
    def __init__(self, cfg):
        # 调用 nn.Module 初始化逻辑。
        super().__init__()

        # 注意力头数量。
        self.n_heads = cfg.vit_n_heads
        # 输入和输出的 embedding 维度。
        self.embd_dim = cfg.vit_hidden_dim
        # 每个 head 必须能均分 hidden 维度。
        assert self.embd_dim % self.n_heads == 0, "embd_dim must be divisible by num_heads"
        # 单个 attention head 的维度。
        self.head_dim = self.embd_dim // self.n_heads
        # dropout 概率。
        self.dropout = cfg.vit_dropout

        # 一个 Linear 同时生成 Q、K、V，比三个独立 Linear 更紧凑。
        # Combined projections for all heads
        self.qkv_proj = nn.Linear(self.embd_dim, 3 * self.embd_dim, bias=True)
        # 输出投影，把多头注意力结果映射回 hidden 维度。
        self.out_proj = nn.Linear(self.embd_dim, self.embd_dim, bias=True)

        # 注意力权重 dropout。
        # Dropout layers
        self.attn_dropout = nn.Dropout(self.dropout)
        # 残差路径输出 dropout。
        self.resid_dropout = nn.Dropout(self.dropout)

        # 优先使用 PyTorch 内置 scaled_dot_product_attention，通常更快且可走高效 kernel。
        # Use scaled dot product attention if available
        self.sdpa = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        # 如果当前 PyTorch 版本没有 SDPA，则提醒会走手写 attention 分支。
        if not self.sdpa:
            # 打印兼容性提示，不影响运行。
            print("Warning: scaled dot product attention not available. Using standard attention in ViT.")

    # 前向传播：对视觉 token 做双向自注意力。
    def forward(self, x):
        # 读取 batch、序列长度和 hidden 维度。
        B, T, C = x.size()

        # 一次性投影出 Q、K、V，形状为 [B, T, 3C]。
        qkv = self.qkv_proj(x)
        # 沿最后一维切成 Q、K、V，各自形状为 [B, T, C]。
        q, k, v = qkv.split(C, dim=2)
        # Reshape  [B, T, C] -> [B, T, n_heads, head_dim] and transpose -> [B, n_heads, T, head_dim]
        # 把 Q 拆成多头格式，供 attention 计算使用。
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # (B, n_heads, T, head_dim)
        # 把 K 拆成多头格式。
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # (B, n_heads, T, head_dim)
        # 把 V 拆成多头格式。
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # (B, n_heads, T, head_dim)

        # 如果可用，使用 PyTorch 内置高效注意力实现。
        if self.sdpa:
            # ViT 是编码器结构，视觉 token 之间可以双向互看，因此 is_causal=False。
            y = torch.nn.functional.scaled_dot_product_attention(
                # query 张量。
                q,
                # key 张量。
                k,
                # value 张量。
                v,
                # ViT 这里没有额外 attention mask。
                attn_mask=None,
                # 训练时使用 dropout，评估时关闭 dropout。
                dropout_p=self.dropout if self.training else 0.0,
                # ViT attention is bidirectional
                is_causal=False
            )
        # 没有 SDPA 时走手写 attention。
        else:
            # 计算缩放点积注意力分数。
            attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            # 对 key 维度做 softmax 得到注意力权重。
            attn = F.softmax(attn, dim=-1)
            # 对注意力权重应用 dropout。
            attn = self.attn_dropout(attn)
            # 用注意力权重加权 value。
            y = attn @ v  # (B, n_heads, T, T) x (B, n_heads, T, head_dim) -> (B, n_heads, T, head_dim)

        # 把多头格式合并回 [B, T, C]。
        # Transpose back from [B, n_heads, T, head_dim] to [B, T, n_heads * head_dim] and combine all heads to [B, T, C]
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        # 通过输出投影混合各个 head 的信息。
        y = self.out_proj(y)
        # 应用残差 dropout。
        y = self.resid_dropout(y)

        # 返回注意力输出。
        return y


# ViT 前馈网络，参考 SigLIP 的 MLP 结构。
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/siglip/modeling_siglip.py#L453
class ViTMLP(nn.Module):
    # 初始化 MLP。
    def __init__(self, cfg):
        # 调用 nn.Module 初始化逻辑。
        super().__init__()
        # 使用 GELU 激活，approximate='tanh' 与常见 Transformer 实现一致。
        self.activation_fn = nn.GELU(approximate='tanh')
        # 第一层把 hidden 维度升到 intermediate 维度。
        self.fc1 = nn.Linear(cfg.vit_hidden_dim, cfg.vit_inter_dim)
        # 第二层把 intermediate 维度降回 hidden 维度。
        self.fc2 = nn.Linear(cfg.vit_inter_dim, cfg.vit_hidden_dim)
        # MLP 输出 dropout。
        self.dropout = nn.Dropout(cfg.vit_dropout)

    # 前向传播：Linear -> GELU -> Linear -> Dropout。
    def forward(self, x):
        # 升维。
        x = self.fc1(x)
        # 非线性激活。
        x = self.activation_fn(x)
        # 降维回 hidden size。
        x = self.fc2(x)
        # 输出 dropout。
        x = self.dropout(x)
        # 返回 MLP 输出。
        return x


# ViT Transformer block，使用 pre-norm + residual 的结构。
# https://github.com/karpathy/nanoGPT/blob/master/model.py#L94
class ViTBlock(nn.Module):
    # 初始化一个 ViT block。
    def __init__(self, cfg):
        # 调用 nn.Module 初始化逻辑。
        super().__init__()
        # attention 前的 LayerNorm。
        self.ln1 = nn.LayerNorm(cfg.vit_hidden_dim, eps=cfg.vit_ln_eps)
        # 多头自注意力。
        self.attn = ViTMultiHeadAttention(cfg)
        # MLP 前的 LayerNorm。
        self.ln2 = nn.LayerNorm(cfg.vit_hidden_dim, eps=cfg.vit_ln_eps)
        # 前馈网络。
        self.mlp = ViTMLP(cfg)

    # 前向传播：attention 残差，再 MLP 残差。
    def forward(self, x):
        # pre-norm attention，再加回残差。
        x = x + self.attn(self.ln1(x))
        # pre-norm MLP，再加回残差。
        x = x + self.mlp(self.ln2(x))
        # 返回 block 输出。
        return x


# 纯 PyTorch ViT 视觉编码器。
class ViT(nn.Module):
    # 初始化 ViT 主体。
    def __init__(self, cfg):
        # 调用 nn.Module 初始化逻辑。
        super().__init__()
        # 保存配置对象。
        self.cfg = cfg
        # 图像 patch embedding 层。
        self.patch_embedding = ViTPatchEmbeddings(cfg)
        # 是否使用 CLS token 汇聚输出。
        self.cls_flag = cfg.vit_cls_flag
        # patch embedding 后的 dropout。
        self.dropout = nn.Dropout(cfg.vit_dropout)
        # 堆叠多个 ViTBlock。
        self.blocks = nn.ModuleList([ViTBlock(cfg) for _ in range(cfg.vit_n_blocks)])
        # 最终 LayerNorm。
        self.layer_norm = nn.LayerNorm(cfg.vit_hidden_dim, eps=cfg.vit_ln_eps)

        # 初始化当前模块中的权重；如果后续加载预训练权重，这些值会被覆盖。
        self.apply(self._init_weights)

    # 自定义初始化逻辑。
    def _init_weights(self, module):
        # Linear 层用正态分布初始化。
        if isinstance(module, nn.Linear):
            # 初始化 Linear 权重。
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            # 如果有 bias，则初始化为 0。
            if module.bias is not None:
                # 清零 bias。
                torch.nn.init.zeros_(module.bias)
        # LayerNorm 权重初始化为 1，bias 初始化为 0。
        elif isinstance(module, nn.LayerNorm):
            # 清零 LayerNorm bias。
            module.bias.data.zero_()
            # 将 LayerNorm scale 初始化为 1。
            module.weight.data.fill_(1.0)
        # Conv2d 也用正态分布初始化。
        elif isinstance(module, nn.Conv2d):
            # 初始化卷积权重。
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            # 如果卷积有 bias，则初始化为 0。
            if module.bias is not None:
                # 清零卷积 bias。
                torch.nn.init.zeros_(module.bias)

    # 前向传播：图像 -> 视觉 token。
    def forward(self, x):
        # 把图像转成 patch embedding 序列。
        x = self.patch_embedding(x)
        # 对 embedding 应用 dropout。
        x = self.dropout(x)
        # 逐层通过 ViT block。
        for block in self.blocks:
            # 更新视觉 token 表示。
            x = block(x)

        # 如果使用 CLS token，只取 CLS 位置作为整图表示。
        if self.cls_flag:
            # 对 CLS token 做最终归一化。
            x = self.layer_norm(x[:, 0])
        # 默认不使用 CLS token，保留所有 patch token。
        else:
            # 对所有 patch token 做最终归一化。
            x = self.layer_norm(x)
            # 这是另一种可选设计：对 patch token 求平均得到单个图像向量，目前未启用。
            #x = x.mean(dim=1)

        # 返回视觉编码结果。
        return x

    # 从 Hugging Face SigLIP 视觉模型加载权重，避免从零训练视觉 backbone。
    # Load the model from a pretrained HuggingFace model (we don't want to have to train the Vision Backbone from scratch)
    @classmethod
    # 类方法返回一个加载了预训练权重的 ViT 实例。
    def from_pretrained(cls, cfg):
        # 导入 SigLIP 视觉配置类，用于读取 HF 模型结构参数。
        from transformers import SiglipVisionConfig
        # 导入 HF Hub 下载函数，用于下载 safetensors 权重。
        from huggingface_hub import hf_hub_download
        # 导入 safetensors 读取库。
        import safetensors

        # 读取 HF 视觉模型配置。
        hf_config = SiglipVisionConfig.from_pretrained(cfg.vit_model_type)
        # 用 HF 配置覆盖本地 cfg，保证结构和预训练权重匹配。
        cfg.vit_dropout=hf_config.attention_dropout
        # 覆盖视觉隐藏维度。
        cfg.vit_hidden_dim=hf_config.hidden_size
        # 覆盖输入图像尺寸。
        cfg.vit_img_size=hf_config.image_size
        # 覆盖 MLP 中间层维度。
        cfg.vit_inter_dim=hf_config.intermediate_size
        # 覆盖 LayerNorm epsilon。
        cfg.vit_ln_eps=hf_config.layer_norm_eps
        # 覆盖 attention head 数。
        cfg.vit_n_heads=hf_config.num_attention_heads
        # 覆盖 Transformer 层数。
        cfg.vit_n_blocks=hf_config.num_hidden_layers
        # 覆盖 patch size。
        cfg.vit_patch_size=hf_config.patch_size
        # 根据更新后的 cfg 创建本项目的 ViT。
        model = cls(cfg)
        # 下载 HF safetensors 权重文件。
        safetensors_file = hf_hub_download(repo_id=cfg.vit_model_type, filename="model.safetensors")

        # 获取本项目模型的 state_dict，后续把 HF 权重 copy 进去。
        sd = model.state_dict()

        # 定义 HF 参数名到本项目参数名的映射。
        mapping = {
            # patch embedding 卷积权重。
            'vision_model.embeddings.patch_embedding.weight': 'patch_embedding.conv.weight',
            # patch embedding 卷积 bias。
            'vision_model.embeddings.patch_embedding.bias': 'patch_embedding.conv.bias',
            # 位置编码。
            'vision_model.embeddings.position_embedding.weight': 'patch_embedding.position_embedding',
            # 最终 LayerNorm 权重。
            'vision_model.post_layernorm.weight': 'layer_norm.weight',
            # 最终 LayerNorm bias。
            'vision_model.post_layernorm.bias': 'layer_norm.bias',
        }

        # 为每个 encoder layer 补充映射规则。
        for i in range(cfg.vit_n_blocks):
            # Layer norms
            # attention 前 LayerNorm 权重映射。
            mapping[f'vision_model.encoder.layers.{i}.layer_norm1.weight'] = f'blocks.{i}.ln1.weight'
            # attention 前 LayerNorm bias 映射。
            mapping[f'vision_model.encoder.layers.{i}.layer_norm1.bias'] = f'blocks.{i}.ln1.bias'
            # MLP 前 LayerNorm 权重映射。
            mapping[f'vision_model.encoder.layers.{i}.layer_norm2.weight'] = f'blocks.{i}.ln2.weight'
            # MLP 前 LayerNorm bias 映射。
            mapping[f'vision_model.encoder.layers.{i}.layer_norm2.bias'] = f'blocks.{i}.ln2.bias'

            # MLP
            # MLP 第一层权重映射。
            mapping[f'vision_model.encoder.layers.{i}.mlp.fc1.weight'] = f'blocks.{i}.mlp.fc1.weight'
            # MLP 第一层 bias 映射。
            mapping[f'vision_model.encoder.layers.{i}.mlp.fc1.bias'] = f'blocks.{i}.mlp.fc1.bias'
            # MLP 第二层权重映射。
            mapping[f'vision_model.encoder.layers.{i}.mlp.fc2.weight'] = f'blocks.{i}.mlp.fc2.weight'
            # MLP 第二层 bias 映射。
            mapping[f'vision_model.encoder.layers.{i}.mlp.fc2.bias'] = f'blocks.{i}.mlp.fc2.bias'

            # Output projection
            # attention 输出投影权重映射。
            mapping[f'vision_model.encoder.layers.{i}.self_attn.out_proj.weight'] = f'blocks.{i}.attn.out_proj.weight'
            # attention 输出投影 bias 映射。
            mapping[f'vision_model.encoder.layers.{i}.self_attn.out_proj.bias'] = f'blocks.{i}.attn.out_proj.bias'

        # 打开 safetensors 文件并逐项 copy 权重。
        with safetensors.safe_open(filename=safetensors_file, framework="pt", device="cpu") as f:
            # 遍历普通一对一映射。
            for hf_key, our_key in mapping.items():
                # 只有当 HF 文件中存在该权重，且本项目模型也有对应权重时才加载。
                if hf_key in f.keys() and our_key in sd:
                    # 从 safetensors 读取 HF 权重张量。
                    tensor = f.get_tensor(hf_key)
                    # 如果形状完全一致，直接 copy。
                    if tensor.shape == sd[our_key].shape:
                        # 将 HF 权重复制到本项目 state_dict 对应位置。
                        sd[our_key].copy_(tensor)
                    # 如果形状不一致，需要处理特殊情况或打印提示。
                    else:
                        # HF position embedding 可能少一个 batch 维，因此 unsqueeze 后再 copy。
                        if 'position_embedding' in hf_key:
                            # 给位置编码补上 batch 维。
                            sd[our_key].copy_(tensor.unsqueeze(0))
                        # 其他形状不一致暂不处理，只打印提示。
                        else:
                            # 打印形状不匹配信息，方便排查配置不一致。
                            print(f"Shape mismatch for {hf_key} -> {our_key}: {tensor.shape} vs {sd[our_key].shape}")
                # 如果 key 不存在，打印更具体的诊断信息。
                else:
                    # HF 文件缺少该 key 时提示。
                    if hf_key not in f.keys():
                        # 打印 HF key 缺失警告。
                        print(f"Warning: Key {hf_key} not found in safetensors file")
                    # 本项目 state_dict 缺少该 key 时提示。
                    if our_key not in sd:
                        # 打印本项目 key 缺失警告。
                        print(f"Warning: Key {our_key} not found in model state dict")

            # 本项目把 Q、K、V 合并成一个 qkv_proj，而 HF 分成 q_proj/k_proj/v_proj，所以要手动拼接。
            # Manually handle QKV concatenation since our implementation combines Q, K, V into one
            for i in range(model.cfg.vit_n_blocks):
                # 读取当前层 query projection 权重。
                q_weight = f.get_tensor(f'vision_model.encoder.layers.{i}.self_attn.q_proj.weight')
                # 读取当前层 key projection 权重。
                k_weight = f.get_tensor(f'vision_model.encoder.layers.{i}.self_attn.k_proj.weight')
                # 读取当前层 value projection 权重。
                v_weight = f.get_tensor(f'vision_model.encoder.layers.{i}.self_attn.v_proj.weight')

                # 沿输出维拼接 Q/K/V 权重，得到本项目 qkv_proj.weight 需要的形状。
                qkv_weight = torch.cat((q_weight, k_weight, v_weight), dim=0)
                # 复制拼接后的 qkv 权重。
                sd[f'blocks.{i}.attn.qkv_proj.weight'].copy_(qkv_weight)

                # 读取 query projection bias。
                q_bias = f.get_tensor(f'vision_model.encoder.layers.{i}.self_attn.q_proj.bias')
                # 读取 key projection bias。
                k_bias = f.get_tensor(f'vision_model.encoder.layers.{i}.self_attn.k_proj.bias')
                # 读取 value projection bias。
                v_bias = f.get_tensor(f'vision_model.encoder.layers.{i}.self_attn.v_proj.bias')

                # 拼接 Q/K/V bias。
                qkv_bias = torch.cat((q_bias, k_bias, v_bias), dim=0)
                # 复制拼接后的 qkv bias。
                sd[f'blocks.{i}.attn.qkv_proj.bias'].copy_(qkv_bias)

        # 把填好的 state_dict 加载回模型。
        model.load_state_dict(sd)
        # 打印加载成功和参数量信息。
        print(f"Successfully loaded {cfg.vit_model_type} weights from safetensors. Model has {sum(p.numel() for p in model.parameters()):,} parameters.")
        # 返回加载好预训练权重的 ViT 模型。
        return model
