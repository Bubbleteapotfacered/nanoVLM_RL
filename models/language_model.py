# 导入数学函数，用于手写 attention 中的 sqrt 缩放。
import math
# 导入 PyTorch 主库，用于张量操作、参数初始化和权重拼接。
import torch
# 导入神经网络模块，所有模型层都来自或继承自这里。
import torch.nn as nn
# 导入函数式 API，用于 SiLU、softmax 等操作。
import torch.nn.functional as F

# RMSNorm 是 Llama/SmolLM 类模型常用的归一化层。
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py#L69
class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).

    Normalizes the input across the last dimension using RMS normalization,
    which scales the input without subtracting the mean. Commonly used as a
    lighter alternative to LayerNorm in transformer models.

    Args:
        cfg: A configuration object containing:
            - lm_hidden_dim (int): The dimensionality of the model hidden states. 
            - lm_rms_eps (float): A small constant to avoid division by zero.
    """
    # 初始化 RMSNorm，只包含一个可学习缩放向量。
    def __init__(self, cfg):
        # 调用 nn.Module 初始化逻辑。
        super().__init__()
        # 每个 hidden 维度一个可学习 scale 参数，初始值为 1。
        self.weight = nn.Parameter(torch.ones(cfg.lm_hidden_dim))
        # 保存 epsilon，避免归一化时除零。
        self.eps = cfg.lm_rms_eps

    # 前向传播：对最后一维做 RMS 归一化。
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for RMSNorm.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, sequence_length, lm_hidden_dim).

        Returns:
            torch.Tensor: Normalized tensor of the same shape as input.
        """
        # Compute inverse of RMS: square the tensor element-wise, mean is computed across lm_hidden_dim.
        # 计算均方根的倒数，形状保持为 [..., 1] 以便广播。
        irms = torch.rsqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps) # inverse of RMS
        # 用 RMS 倒数归一化，再乘以可学习权重。
        x = x * irms * self.weight

        # 返回归一化后的张量。
        return x

# RotaryEmbedding 负责生成 RoPE 所需的 cos/sin，不直接修改 q/k。
# Multiple derivates of Rotary Embeddings by now, this is a basic one with linear scaling to context length
# e.g. https://github.com/huggingface/smollm/blob/main/vision/m4/models/vllama3/modeling_vllama3.py#L190
class RotaryEmbedding(nn.Module):
    """
        Compute Rotary Embedding to introduce positional dependency to input sequence without additional training parameters and 
        relative distance of token position ids through angle rotation.

        Args:
            cfg: Configuration object containing:
                - lm_hidden_dim (int): Hidden dimension size.
                - lm_n_heads (int): Number of attention heads.
                - lm_re_base (float): Base for rotary embedding frequencies.
                - lm_max_position_embeddings (int): Max sequence length supported for rotary embedding.
                - lm_attn_scaling (float): Attention scaling factor.
        """

    # 初始化 RoPE 频率缓存。
    def __init__(self, cfg):
        # 调用 nn.Module 初始化逻辑。
        super().__init__()
        # RoPE 的 head_dim 必须能由 hidden_dim/head 数得到整数。
        assert cfg.lm_hidden_dim % cfg.lm_n_heads == 0, "Hidden dimension must be divisible by number of heads"

        # 每个 attention head 的维度。
        self.dim = cfg.lm_hidden_dim // cfg.lm_n_heads # dim of each head
        # RoPE base，也常叫 rope_theta。
        self.base = cfg.lm_re_base
        # 配置中的最大位置长度。
        self.max_seq_len = cfg.lm_max_position_embeddings
        # Standard RoPE implementation - create frequencies for each dimension
        # freq_i = 1 / (base^(2i/dim)) where i is the dimension index
        # 构造偶数维的倒频率，后续 position_ids 会乘以它得到旋转角。
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        # 注册为 buffer，使它随模型移动设备但不作为可训练参数。
        self.register_buffer("inv_freq", inv_freq)
        # 保存原始最大长度，用于超长上下文时做简单线性缩放。
        self.original_max_seq_len = cfg.lm_max_position_embeddings
        # cos/sin 的额外缩放系数。
        self.attention_scaling = cfg.lm_attn_scaling

    # RoPE 不需要梯度，只根据 position_ids 生成 cos/sin。
    @torch.no_grad()
    # 根据 position_ids 返回对应的 cos/sin 张量。
    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute rotary positional embeddings (cosine and sine components).

        Args:
            position_ids (torch.Tensor): Tensor of shape (batch_size, seq_len) containing position indices.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Tuple of two tensors (cos, sin), each of shape
                                  (batch_size, seq_len, dim), representing rotary embeddings.
        """

        # 读取 batch size 和当前序列长度。
        batch_size, seq_len = position_ids.shape
        # Dynamic scaling for longer sequences
        # Divide the angle frequency to fit more rotation into the embedding space.
        # 当前请求的最大位置，如果超过原始上下文长度，会缩小频率。
        max_seq = position_ids.max() + 1
        # 超出训练上下文时启用线性缩放，避免旋转角增长过快。
        if max_seq > self.original_max_seq_len:
            # 缩放比例为当前最大位置 / 原始最大位置。
            scale = max_seq / self.original_max_seq_len
            # 缩小 inv_freq，相当于把旋转拉伸到更长上下文。
            inv_freq = self.inv_freq / scale
        # 未超过原始长度时使用默认频率。
        else:
            # 使用注册的倒频率。
            inv_freq = self.inv_freq

        # Compute theta = position * frequency
        # Flatten position_ids for batch processing
        # 展平 position_ids 便于一次性计算所有位置的频率。
        flat_position_ids = position_ids.reshape(-1).float()

        # Element-wise outer product: [seq_len] x [dim/2] => [seq_len, dim/2]
        # 位置和频率做外积，得到每个位置每个维度的角度。
        freqs = flat_position_ids.unsqueeze(-1) * inv_freq.unsqueeze(0)

        # Reshape to include batch dimension
        # 恢复 batch 和 seq_len 维度。
        freqs = freqs.reshape(batch_size, seq_len, -1)

        # Now create interleaved pattern
        # 将 half-dim 频率复制一份，匹配 q/k 的 head_dim。
        emb = torch.cat([freqs, freqs], dim=-1)

        # Compute cos and sin
        # 计算 cos，并应用可选缩放。
        cos = torch.cos(emb) * self.attention_scaling
        # 计算 sin，并应用可选缩放。
        sin = torch.sin(emb) * self.attention_scaling

        # 返回 RoPE 所需的两个分量。
        # [B, T, 64]
        return cos, sin

# 把最后一维分成两半，然后交换并取负，用于 RoPE 的二维旋转。
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rotates the input by dividing the hidden dimension to two, then swapping and negating dimensions.
    """
    # 将最后一维切成两半。
    x1, x2 = x.chunk(2, dim=-1)
    # 返回 [-x2, x1]，相当于复数旋转中的乘以 i。
    return torch.cat((-x2, x1), dim=-1)

# Apply rotary position embeddings to queries and keys.
# 将 RoPE 的 cos/sin 应用到 query 和 key 上。
def apply_rotary_pos_embd(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim:int=1)-> tuple[torch.Tensor, torch.Tensor]:
    """
    Applies rotary positional embeddings to query and key tensors in attention mechanisms.

    Rotary positional embeddings inject position-dependent rotations into query and key vectors,
    enabling transformers to encode positional information effectively without explicit positional encoding.

    Args:
        q (torch.Tensor): Query tensor with shape [batch_size, num_heads, seq_len, head_dim].
        k (torch.Tensor): Key tensor with shape [batch_size, num_heads, seq_len, head_dim].
        cos (torch.Tensor): Precomputed cosine positional embeddings with shape [batch_size, seq_len, head_dim].
        sin (torch.Tensor): Precomputed sine positional embeddings with shape [batch_size, seq_len, head_dim].
        unsqueeze_dim (int, optional): Dimension index to unsqueeze `cos` and `sin` to enable broadcasting.
                                      Defaults to 1 (typically the heads dimension).

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The rotated query and key tensors (`q_embed`, `k_embed`), 
                                           each with the same shape as the input tensors.

    How it works:
        - `cos` and `sin` tensors are unsqueezed at `unsqueeze_dim` to broadcast across attention heads.
        - Rotary embeddings apply a complex number rotation in the embedding space using:
            rotated = (original * cos) + (rotate_half(original) * sin)
        - `rotate_half` performs a specific half-dimension rotation on the input tensor.
        - This operation encodes relative position information in q and k without adding explicit positional vectors.

    Example:
        q_embed, k_embed = apply_rotary_pos_embd(q, k, cos, sin)

    """

    # We need to make sure cos and sin can be properly broadcast
    # to the shape of q and k by adding the heads dimension
    # 给 cos 增加 head 维，使其能广播到 [B, n_heads, T, head_dim]。
    cos = cos.unsqueeze(unsqueeze_dim)  # [batch_size, 1, seq_len, head_dim]
    # 给 sin 增加 head 维，使其能广播到 q/k。
    sin = sin.unsqueeze(unsqueeze_dim)  # [batch_size, 1, seq_len, head_dim]

    # Apply complex multiplication:
    # (q * cos) + (rotate_half(q) * sin)
    # 对 query 应用旋转位置编码。
    q_embed = (q * cos) + (rotate_half(q) * sin)
    # 对 key 应用同样的旋转位置编码。
    k_embed = (k * cos) + (rotate_half(k) * sin)

    # 返回旋转后的 query 和 key。
    return q_embed, k_embed

# Grouped Query Attention：query head 多，key/value head 少，用 repeat 共享 KV。
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py#L214
# https://github.com/huggingface/smollm/blob/main/vision/m4/models/vllama3/modeling_vllama3.py#L382
class LanguageModelGroupedQueryAttention(nn.Module):
    """
    Implements Grouped Query Attention (GQA) as used in some transformer-based language models.

    GQA reduces computation by using fewer key-value heads than query heads,
    grouping multiple query heads to share the same key-value heads.

    Args:
        cfg: Configuration object containing:
            - lm_n_heads (int): Number of query heads.
            - lm_n_kv_heads (int): Number of key-value heads.
            - lm_hidden_dim (int): Hidden embedding dimension.
            - lm_dropout (float): Dropout rate.
    """
    # 初始化 GQA 注意力层。
    def __init__(self, cfg):
        # 调用 nn.Module 初始化逻辑。
        super().__init__()

        # query head 数量。
        self.n_heads = cfg.lm_n_heads
        # key/value head 数量。
        self.n_kv_heads = cfg.lm_n_kv_heads
        # hidden 维度。
        self.embd_dim = cfg.lm_hidden_dim
        # dropout 概率。
        self.dropout = cfg.lm_dropout

        # query head 数必须能被 kv head 数整除，才能分组共享 KV。
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        # hidden 维度必须能被 query head 数整除。
        assert self.embd_dim % self.n_heads == 0, "embd_dim must be divisible by num_heads"

        # 每个 KV head 会被复制给多少个 query head 使用。
        self.n_kv_groups = self.n_heads // self.n_kv_heads
        # 单个 attention head 的维度。
        self.head_dim = self.embd_dim // self.n_heads

        # query projection 输出完整 hidden 维度，对应所有 query heads。
        self.q_proj = nn.Linear(self.embd_dim, self.embd_dim, bias=False)
        # key projection 只输出 n_kv_heads 个 head 的维度。
        self.k_proj = nn.Linear(self.embd_dim, self.head_dim * self.n_kv_heads, bias=False)
        # value projection 只输出 n_kv_heads 个 head 的维度。
        self.v_proj = nn.Linear(self.embd_dim, self.head_dim * self.n_kv_heads, bias=False)
        # attention 输出投影，映射回 hidden 维度。
        self.out_proj = nn.Linear(self.embd_dim, self.embd_dim, bias=False)

        # 注意力权重 dropout。
        self.attn_dropout = nn.Dropout(self.dropout)
        # 输出残差 dropout。
        self.resid_dropout = nn.Dropout(self.dropout)

        # Use scaled dot product attention if available
        # 优先使用 PyTorch 内置 SDPA。
        self.sdpa = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        # 如果不可用，后续会走手写 attention 分支。
        if not self.sdpa:
            # 打印兼容性提示。
            print("Warning: scaled dot product attention not available, using standard attention in LM.")

    # 前向传播，支持 prefill 和带 KV cache 的增量 decode。
    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attention_mask=None, block_kv_cache=None) -> tuple[torch.Tensor, dict]:
        """
        Forward pass for grouped query attention.

        Args:
            x (Tensor): Input tensor of shape (B, T_curr, C), where
                        B = batch size,
                        T_curr = current sequence length,
                        C = embedding dimension.
            cos (Tensor): Rotary embedding cosines, shape compatible with q and k.
            sin (Tensor): Rotary embedding sines, shape compatible with q and k.
            attention_mask (Tensor, optional): Attention mask tensor of shape (B, total_kv_length),
                                               with 1 for tokens to attend to and 0 for padding.
            block_kv_cache (dict, optional): Cache dict with 'key' and 'value' tensors for autoregressive decoding.

        Returns:
            tuple[Tensor, dict]:
                - Output tensor after attention and projection, shape (B, T_curr, C).
                - Updated block_kv_cache dict for caching key-value states.
        """
        # block_kv_cache 为 None 表示 prefill 阶段，需要从当前输入创建 cache。
        is_prefill = block_kv_cache is None

        # T_curr 是当前输入片段长度；prefill 时通常是完整 prompt，decode 时通常是 1。
        B, T_curr, C = x.size() # T_curr is the sequence length of the current input x

        # 生成当前输入的 query，并整理成 [B, n_heads, T_curr, head_dim]。
        q_curr = self.q_proj(x).view(B, T_curr, self.n_heads, self.head_dim).transpose(1, 2)  # (B, n_heads, T_curr, head_dim)
        # 生成当前输入的 key，只包含 n_kv_heads 个 KV heads。
        k_curr = self.k_proj(x).view(B, T_curr, self.n_kv_heads, self.head_dim).transpose(1, 2) # (B, n_kv_heads, T_curr, head_dim)
        # 生成当前输入的 value，只包含 n_kv_heads 个 KV heads。
        v_curr = self.v_proj(x).view(B, T_curr, self.n_kv_heads, self.head_dim).transpose(1, 2) # (B, n_kv_heads, T_curr, head_dim)

        # Apply rotary embeddings to the current q and k
        # 只对当前输入片段的 q/k 应用 RoPE。
        q, k_rotated = apply_rotary_pos_embd(q_curr, k_curr, cos, sin)

        # Check if we can use cached keys and values
        # decode 阶段如果已有 cache，则把当前 token 的 K/V 追加到历史 K/V 后面。
        if not is_prefill and block_kv_cache['key'] is not None:
            # Concatenate with cached K, V
            # k_rotated and v_curr are for the new token(s)
            # 读取历史 key cache。
            k = block_kv_cache['key']
            # 读取历史 value cache。
            v = block_kv_cache['value']
            # 在序列维拼接历史 key 和当前 key。
            k = torch.cat([k, k_rotated], dim=2)
            # 在序列维拼接历史 value 和当前 value。
            v = torch.cat([v, v_curr], dim=2)
            # 写回更新后的 key cache。
            block_kv_cache['key'] = k
            # 写回更新后的 value cache。
            block_kv_cache['value'] = v
        else:
            # No cache, this is the first pass (prefill)
            # 当前 key 就是完整可见上下文的 key。
            k = k_rotated
            # 当前 value 就是完整可见上下文的 value。
            v = v_curr
            # 初始化当前 block 的 KV cache。
            block_kv_cache = {'key': k, 'value': v}

        # Repeat K, V for Grouped Query Attention
        # 将较少的 KV heads 复制到 query head 数量，使其能和 q 做注意力。
        k_exp = k.repeat_interleave(self.n_kv_groups, dim=1) # (B, n_heads, T_kv, head_dim)
        # value 同样复制到 query head 数量。
        v_exp = v.repeat_interleave(self.n_kv_groups, dim=1) # (B, n_heads, T_kv, head_dim)

        # 当前 key/value 的总长度，prefill 为 prompt 长度，decode 时会随生成增长。
        T_kv = k_exp.size(2) # Total sequence length of keys/values

        # Prepare attention mask for SDPA or manual path
        # attention_mask is (B, T_kv_total_length), 1 for attend, 0 for pad
        # additive_attn_mask 会把 padding 位置加上极小值，使 softmax 后概率接近 0。
        additive_attn_mask = None
        # 如果传入 padding mask，就转换成 attention 可用的 additive mask。
        if attention_mask is not None:
            # The current `attention_mask` parameter is assumed to be `[B, total_sequence_length_kv]`
            # Let's make it `[B, 1, 1, T_kv]` for SDPA.
            # 截断到当前 KV cache 的长度，避免 mask 比 key 序列更长。
            mask_for_keys = attention_mask[:, :T_kv] # Ensure mask matches key length [B, T_kv]
            # padding 位置为 0，会被转成 dtype 最小值；可见位置为 1，会转成 0。
            additive_attn_mask = (1.0 - mask_for_keys.unsqueeze(1).unsqueeze(2).float()) * torch.finfo(q.dtype).min
            # This additive_attn_mask shape is [B, 1, 1, T_kv]

        # 优先使用 SDPA；MPS 上这里禁用，避免兼容问题。
        if self.sdpa and x.device.type != 'mps':
            # During decode, no additional masking needed as [1, T_kv] is naturally causal
            # prefill 时 T_curr==T_kv，需要因果 mask；decode 单 token 时天然只能看到已有 cache。
            is_causal = (T_curr == T_kv and T_curr > 1)
            # 调用 PyTorch 内置 scaled dot product attention。
            y = torch.nn.functional.scaled_dot_product_attention(
                q, k_exp, v_exp,
                attn_mask=additive_attn_mask, 
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=is_causal
            )
        else:
            # Manual attention implementation
            # 计算缩放点积注意力分数。
            attn = torch.matmul(q, k_exp.transpose(2, 3)) / math.sqrt(self.head_dim) # (B, n_heads, T_curr, T_kv)
            # During decode: no additional masking needed as [1, T_kv] is naturally causal
            # prefill 时需要下三角因果 mask。
            if T_curr == T_kv and T_curr > 1:
                # 构造 [1, 1, T, T] 的布尔下三角 mask。
                causal_mask_val = torch.tril(torch.ones(T_curr, T_curr, device=x.device, dtype=torch.bool)).view(1, 1, T_curr, T_curr)
                # 将未来位置设为负无穷。
                attn = attn.masked_fill(~causal_mask_val, float('-inf'))

            # 如果有 padding mask，把它加到 attention 分数上。
            if additive_attn_mask is not None: # Additive padding mask
                # additive_attn_mask is [B,1,1,T_kv], needs to be broadcast to [B, n_heads, T_curr, T_kv]
                # 广播后 padding 位置会变成极小分数。
                attn = attn + additive_attn_mask 

            # 对 key 维做 softmax 得到注意力权重。
            attn = F.softmax(attn, dim=-1)
            # 对注意力权重应用 dropout。
            attn = self.attn_dropout(attn)
            # 用注意力权重加权 value。
            y = attn @ v_exp

        # 把多头结果合并回 [B, T_curr, C]。
        y = y.transpose(1, 2).contiguous().view(B, T_curr, C)
        # 输出投影。
        y = self.out_proj(y)
        # 输出 dropout。
        y = self.resid_dropout(y)

        # 返回 attention 输出和更新后的当前 block cache。
        return y, block_kv_cache

# Llama 风格 gated MLP：SiLU(gate_proj) * up_proj，再 down_proj 回 hidden。
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py#L160
class LanguageModelMLP(nn.Module):
    """
    Implements the feed-forward network (MLP) block used in transformer-based language models.

    This MLP uses a gated activation mechanism where two separate linear projections
    are applied to the input: one passed through an activation function (gate_proj),
    and the other as is (up_proj). Their element-wise product is then projected back
    to the embedding dimension (down_proj).

    Args:
        cfg: Configuration object containing:
            - lm_hidden_dim (int): The embedding dimension size.
            - lm_inter_dim (int): The intermediate dimension size for the MLP.

    Attributes:
        activation_fn (Callable): The activation function used (SiLU).
        gate_proj (nn.Linear): Linear projection for gating pathway.
        up_proj (nn.Linear): Linear projection for upscaling pathway.
        down_proj (nn.Linear): Linear projection for downscaling back to embedding dim.
    """

    # 初始化 gated MLP。
    def __init__(self, cfg):
        # 调用 nn.Module 初始化逻辑。
        super().__init__()
        # hidden 维度。
        self.embd_dim = cfg.lm_hidden_dim
        # MLP 中间层维度。
        self.inter_dim = cfg.lm_inter_dim

        # Llama 使用 SiLU 作为门控激活。
        self.activation_fn = F.silu
        # gate 分支投影。
        self.gate_proj = nn.Linear(self.embd_dim, self.inter_dim, bias=False)
        # up 分支投影。
        self.up_proj = nn.Linear(self.embd_dim, self.inter_dim, bias=False)
        # down 投影，把中间维度降回 hidden 维度。
        self.down_proj = nn.Linear(self.inter_dim, self.embd_dim, bias=False)

    # 前向传播：门控前馈网络。
    def forward(self, x):
        """
        Forward pass through the gated MLP block.

        Args:
            x (Tensor): Input tensor of shape (batch_size, seq_length, embd_dim).

        Returns:
            Tensor: Output tensor of shape (batch_size, seq_length, embd_dim),
                    after gated MLP transformation.
        """
        # gate 分支先线性投影再过 SiLU。
        gate = self.activation_fn(self.gate_proj(x))
        # up 分支只做线性投影。
        x = self.up_proj(x)
        # 两个分支逐元素相乘后 down projection。
        x = self.down_proj(gate * x)

        # 返回 MLP 输出。
        return x

# 单个语言模型 Transformer block，结构为 RMSNorm + GQA + RMSNorm + gated MLP。
# https://github.com/meta-llama/llama3/blob/main/llama/model.py#L222
class LanguageModelBlock(nn.Module):
    # 初始化一个 decoder block。
    def __init__(self, cfg):
        # 调用 nn.Module 初始化逻辑。
        super().__init__()
        # gated MLP。
        self.mlp = LanguageModelMLP(cfg)
        # grouped query attention。
        self.attn = LanguageModelGroupedQueryAttention(cfg)
        # attention 前的 RMSNorm。
        self.norm1 = RMSNorm(cfg) # Input Norm
        # MLP 前的 RMSNorm。
        self.norm2 = RMSNorm(cfg) # Post Attention Norm

    # 前向传播：attention 残差，再 MLP 残差。
    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attention_mask: torch.Tensor=None, block_kv_cache: dict=None):
        """
        Forward pass of the Transformer block.

        Args:
            x (Tensor): Input tensor of shape (batch_size, seq_len, hidden_dim).
            cos (Tensor): Cosine positional embeddings for rotary embedding, shape
                matching sequence length and head dimension.
            sin (Tensor): Sine positional embeddings for rotary embedding, same shape as cos.
            attention_mask (Tensor, optional): Attention mask of shape (batch_size, total_kv_length),
                with 1 indicating tokens to attend to and 0 for padding tokens.
            block_kv_cache (dict, optional): Key-value cache dict for cached keys and values
                during decoding. If None, no cache is used.

        Returns:
            Tuple[Tensor, dict]: Output tensor after the block (same shape as input),
                and the updated key-value cache dictionary.
        """
        # 保存 attention 子层的残差。
        res = x
        # attention 前归一化。
        x = self.norm1(x)
        # 执行 GQA，并更新当前 block 的 KV cache。
        x, block_kv_cache = self.attn(x, cos, sin, attention_mask, block_kv_cache)
        # 加回 attention 残差。
        x = res + x

        # 保存 MLP 子层的残差。
        res = x
        # MLP 前归一化。
        x = self.norm2(x)
        # 执行 gated MLP。
        x = self.mlp(x)
        # 加回 MLP 残差。
        x = res + x

        # 返回 block 输出和更新后的 cache。
        return x, block_kv_cache

# Llama/SmolLM 风格 decoder-only 语言模型。
# https://github.com/meta-llama/llama3/blob/main/llama/model.py#L251
class LanguageModel(nn.Module):
    # 初始化语言模型。
    def __init__(self, cfg):
        # 调用 nn.Module 初始化逻辑。
        super().__init__()
        # 保存配置对象。
        self.cfg = cfg
        # 控制 forward 输入是 token ids 还是已经准备好的 embeddings。
        self.lm_use_tokens = cfg.lm_use_tokens
        # 控制 LM head 和 embedding 表是否共享权重。
        self.lm_tie_weights = cfg.lm_tie_weights

        # token embedding 表，大小为扩展后的 VLM 词表。
        self.token_embedding = nn.Embedding(cfg.lm_vocab_size, cfg.lm_hidden_dim)
        # RoPE 位置编码生成器。
        self.rotary_embd = RotaryEmbedding(cfg)
        # 堆叠多个 decoder block。
        self.blocks = nn.ModuleList([
            LanguageModelBlock(cfg) for _ in range(cfg.lm_n_blocks)
        ])
        # 最终 RMSNorm。
        self.norm = RMSNorm(cfg) # Final Norm
        # 输出到词表维度的 LM head。
        self.head = nn.Linear(cfg.lm_hidden_dim, cfg.lm_vocab_size, bias=False)
        # 如果启用权重共享，LM head 直接复用 token embedding 权重。
        if self.lm_tie_weights:
            # tying 后两者指向同一个 Parameter。
            self.head.weight = self.token_embedding.weight

        # 初始化模型参数。
        self.apply(self._init_weights)

    # 自定义初始化函数。
    def _init_weights(self, module):
        # Linear 层权重用正态分布初始化。
        if isinstance(module, nn.Linear):
            # 初始化权重。
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            # 如果有 bias，初始化为 0。
            if module.bias is not None:
                # 清零 bias。
                torch.nn.init.zeros_(module.bias)
        # Embedding 表用正态分布初始化。
        elif isinstance(module, nn.Embedding):
            # 初始化 embedding 权重。
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        # RMSNorm 的 scale 初始为 1。
        elif isinstance(module, RMSNorm):
            # 初始化归一化权重。
            module.weight.data.fill_(1.0)

    # 语言模型前向传播，支持完整 prefill 和增量 decode。
    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor=None, kv_cache: list[dict]=None, start_pos: int=0):
        """
        Performs a forward pass through the language model.

        Args:
            x (Tensor): Input tensor. If `lm_use_tokens` is True, this should be
                token indices with shape (batch_size, sequence_length).
                If False, it should be embeddings of shape (batch_size, sequence_length, hidden_dim).
            attention_mask (Tensor, optional): Mask tensor for attention to
                specify which tokens to attend to, typically of shape
                (batch_size, sequence_length). Default is None.
            kv_cache (list[dict], optional): List of key-value caches for each transformer
                block to enable efficient autoregressive decoding.
                If None, no cache is used and new ones are created. Default is None.
            start_pos (int, optional): The starting position index for the current input
                sequence. Used to compute rotary positional embeddings correctly,
                especially for cached sequences during generation. Default is 0.

        Returns:
            Tuple:
                - Tensor: Output logits with shape (batch_size, sequence_length, vocab_size)
                if `lm_use_tokens` is True, otherwise the hidden state embeddings
                (batch_size, sequence_length, hidden_dim).
                - list: Updated list of key-value caches, one for each transformer block,
                useful for autoregressive decoding and incremental generation.

        Behavior:
            - If `lm_use_tokens` is True, the input token indices are first embedded.
            - Rotary positional embeddings are generated for the current input positions,
            which are passed along to each transformer block.
            - For each transformer block, the input is processed along with
            rotary embeddings, attention mask, and optional cached key-values.
            - After processing all blocks, a final RMS normalization is applied.
            - If tokens are used, the normalized hidden states are projected to logits
            over the vocabulary.
            - The method returns the logits or embeddings along with the updated
            cache for efficient decoding.
        """
        # 如果当前 LM 作为纯语言模型使用，输入 x 是 token ids，需要先查 embedding。
        if self.lm_use_tokens:
            # token ids -> token embeddings。
            x = self.token_embedding(x)

        # T_curr is the length of the current input sequence
        # 读取 batch size 和当前输入片段长度。
        B, T_curr, _ = x.size()

        # Create position_ids for the current sequence based on start_pos
        # 根据 start_pos 构造当前片段的绝对位置；增量 decode 时 start_pos 会继续增长。
        current_position_ids = torch.arange(start_pos, start_pos + T_curr, device=x.device).unsqueeze(0).expand(B, -1)
        # 用位置 id 生成当前片段对应的 RoPE cos/sin。
        cos, sin = self.rotary_embd(current_position_ids) # Get rotary position embeddings for current tokens

        # Initialize new KV cache if none provided
        # 如果没有传入 cache，就为每个 block 创建一个空 cache 槽位。
        if kv_cache is None:
            # 每层一个 cache；block 内部会把 None 替换成 {'key': ..., 'value': ...}。
            kv_cache = [None] * len(self.blocks)

        # 依次通过所有 decoder block。
        for i, block in enumerate(self.blocks):
            # 每层使用对应的 KV cache，并把更新后的 cache 写回列表。
            x, kv_cache[i] = block(x, cos, sin, attention_mask, kv_cache[i])

        # 所有 block 后做最终 RMSNorm。
        x = self.norm(x)

        # Compute logits if we are using tokens, otherwise stay in the embedding space
        # 如果作为纯 LM 使用，则直接输出 vocab logits。
        if self.lm_use_tokens: 
            # hidden states -> vocabulary logits。
            x = self.head(x) 

        # 返回输出张量和更新后的 KV cache。
        return x, kv_cache


    # 独立语言模型生成函数；VLM 推理主要使用 VisionLanguageModel.generate。
    @torch.inference_mode()
    # 从 token ids 或 embedding 序列开始自回归生成。
    def generate(self, inputs: torch.Tensor, max_new_tokens: int=20):
        """
        Generate tokens autoregressively from a given input sequence.

        Args:
            inputs (torch.Tensor): Input tensor containing token indices or embeddings.
                Shape: (batch_size, sequence_length) or (sequence_length,) for a single sequence.
            max_new_tokens (int): Number of new tokens to generate after the input sequence.

        Returns:
            torch.Tensor: The generated sequence, including the original inputs and newly generated tokens.
                Shape: (batch_size, sequence_length + max_new_tokens)
        """
        # Add batch dimension if needed
        # 如果输入是一维序列，则补 batch 维。
        if inputs.dim() == 1:
            # [T] -> [1, T]。
            inputs = inputs.unsqueeze(0)
        # 保存完整生成序列；lm_use_tokens=True 时是 token ids，False 时可能是 embedding 序列。
        generated_outputs = inputs.clone()

        # Prefill：先处理完整 prompt，并建立 KV cache。
        prompt_output, kv_cache_list = self.forward(
            # 完整 prompt。
            generated_outputs, 
            # 纯 LM generate 不传 padding mask。
            attention_mask=None,
            # 初始无 cache。
            kv_cache=None,
            # prompt 从位置 0 开始。
            start_pos=0
        )
        # 取 prompt 最后一个位置，用于预测下一步。
        last_output = prompt_output[:, -1, :]

        # Decode Phase with KV cache
        # 增量 decode，每轮只处理一个新 token 或 embedding。
        for i in range(max_new_tokens):
            # 如果模型输出 logits，就取 argmax 作为下一个 token id。
            if self.lm_use_tokens:
                # Now the model outputs logits
                # greedy 选择最高概率 token。
                next_output = torch.argmax(last_output, dim=-1, keepdim=True)
            # 如果模型输出 embedding，则把最后 hidden state 作为下一个输入 embedding。
            else:
                # Now the model outputs embeddings
                # [B, D] -> [B, 1, D]，保持序列维。
                next_output = last_output.unsqueeze(1)

            # 将新输出拼到生成序列后面。
            generated_outputs = torch.cat((generated_outputs, next_output), dim=1)

            # The token being processed is `next_token`. Its position is `generated_outputs.size(1) - 1`.
            # 当前新 token 的绝对位置。
            current_token_start_pos = generated_outputs.size(1) - 1

            # 最后一轮已经得到最终输出，不需要再跑一次 decoder。
            if i == max_new_tokens - 1: 
                # 退出 decode 循环。
                break

            # 用 KV cache 只处理当前新输出。
            decode_step_output, kv_cache_list = self.forward(
                # 当前步输入。
                next_output, 
                # 不使用 padding mask。
                attention_mask=None,
                # 复用并更新历史 KV cache。
                kv_cache=kv_cache_list,
                # 当前 token 的绝对位置。
                start_pos=current_token_start_pos
            )
            # 取当前步最后位置输出，供下一轮使用。
            last_output = decode_step_output[:, -1, :] 

        # 返回包含 prompt 和新生成内容的完整序列。
        return generated_outputs

    # Load the model from a pretrained HuggingFace model (we don't want to have to train the Language Backbone from scratch)
    # 从 Hugging Face Llama/SmolLM 风格模型加载语言 backbone 权重。
    @classmethod
    # 类方法返回一个加载了预训练权重的 LanguageModel。
    def from_pretrained(cls, cfg):
        # 导入 HF AutoConfig，读取语言模型结构参数。
        from transformers import AutoConfig
        # 导入 Hub 下载函数。
        from huggingface_hub import hf_hub_download
        # 导入 safetensors 读取库。
        import safetensors
        # 导入初始化工具，用于初始化扩展词表的新 token。
        import torch.nn.init as init
        # 导入 JSON，用于读取 sharded safetensors index。
        import json
        # 导入异常类型，用于判断是否存在 index 文件。
        from huggingface_hub.utils import EntryNotFoundError

        # Load the HuggingFace config
        # 读取 HF 语言模型配置。
        hf_config = AutoConfig.from_pretrained(cfg.lm_model_type)

        # Store original HF vocab size before we modify it
        # 记录原始 HF 词表大小，用于判断是否需要扩展 embedding。
        original_vocab_size = hf_config.vocab_size
        # print(f"Original vocabulary size from pretrained model: {original_vocab_size}")

        # Configure model parameters from HF config
        # 用 HF 配置覆盖本地 cfg，保证模型结构和权重形状匹配。
        cfg.lm_hidden_dim = hf_config.hidden_size
        # 覆盖 MLP 中间层维度。
        cfg.lm_inter_dim = hf_config.intermediate_size
        # 覆盖 RMSNorm epsilon。
        cfg.lm_rms_eps = hf_config.rms_norm_eps
        # 覆盖 RoPE base；部分 LlamaConfig/transformers 版本没有 rope_theta，保留本地默认值。
        cfg.lm_re_base = getattr(hf_config, "rope_theta", cfg.lm_re_base)
        # 覆盖最大位置长度。
        cfg.lm_max_position_embeddings = hf_config.max_position_embeddings
        # We're keeping our own vocab size in cfg, but checking it's larger than original
        # 如果 cfg 已经指定 VLM 扩展词表，确保它不能小于原始词表。
        if hasattr(cfg, 'lm_vocab_size'):
            # 小于原始词表会导致预训练 embedding 无法完整复制。
            if cfg.lm_vocab_size < original_vocab_size:
                # 抛出明确错误。
                raise ValueError(f"Config vocab size ({cfg.lm_vocab_size}) is smaller than pretrained model vocab size ({original_vocab_size})")
            # print(f"Using vocabulary size: {cfg.lm_vocab_size}")
        # 如果没有指定词表大小，就使用 HF 原始词表。
        else:
            # If not specified, use the original
            # 设置为原始词表大小。
            cfg.lm_vocab_size = original_vocab_size
            # print(f"Using original vocabulary size: {cfg.lm_vocab_size}")

        # 覆盖 query head 数。
        cfg.lm_n_heads = hf_config.num_attention_heads
        # 覆盖 key/value head 数。
        cfg.lm_n_kv_heads = hf_config.num_key_value_heads
        # 覆盖 attention dropout。
        cfg.lm_dropout = hf_config.attention_dropout
        # 覆盖 decoder block 层数。
        cfg.lm_n_blocks = hf_config.num_hidden_layers

        # Create our model with potentially larger vocabulary
        # 根据更新后的 cfg 创建本项目语言模型，词表可能比原始模型更大。
        model = cls(cfg)

        # 优先尝试读取 sharded safetensors 的 index 文件。
        try:
            # 下载 index JSON，里面记录每个权重在哪个 shard 文件。
            index_path = hf_hub_download(repo_id=cfg.lm_model_type, filename="model.safetensors.index.json")
            # 打开并解析 index。
            with open(index_path, 'r') as f:
                # 读取 JSON 内容。
                index = json.load(f)
            # Get unique filenames from weight map
            # 从 weight_map 中取所有唯一 shard 文件名。
            safetensors_filenames = sorted(list(set(index['weight_map'].values())))
            # Download all the sharded files
            # 下载所有 shard。
            safetensors_files = [hf_hub_download(repo_id=cfg.lm_model_type, filename=fn) for fn in safetensors_filenames]
        # 如果没有 index 文件，说明权重可能是单个 model.safetensors。
        except EntryNotFoundError:
            # 下载单文件权重。
            safetensors_files = [hf_hub_download(repo_id=cfg.lm_model_type, filename="model.safetensors")]

        # 取本项目模型 state_dict，后续将 HF 权重 copy 进去。
        sd = model.state_dict()

        # 定义 HF 参数名到本项目参数名的基础映射。
        mapping = {
            # token embedding。
            'model.embed_tokens.weight': 'token_embedding.weight',
            # 最终 RMSNorm。
            'model.norm.weight': 'norm.weight'
        }

        # 为每一层 decoder block 构造权重映射。
        for i in range(cfg.lm_n_blocks):
            # HF 当前层参数名前缀。
            layer_prefix = f'model.layers.{i}.'
            # 本项目当前 block 参数名前缀。
            block_prefix = f'blocks.{i}.'

            # 更新当前层的 attention、MLP 和 norm 映射。
            mapping.update({
                f"{layer_prefix}self_attn.q_proj.weight": f"{block_prefix}attn.q_proj.weight",
                f"{layer_prefix}self_attn.k_proj.weight": f"{block_prefix}attn.k_proj.weight",
                f"{layer_prefix}self_attn.v_proj.weight": f"{block_prefix}attn.v_proj.weight",
                f"{layer_prefix}self_attn.o_proj.weight": f"{block_prefix}attn.out_proj.weight",
                f"{layer_prefix}mlp.gate_proj.weight": f"{block_prefix}mlp.gate_proj.weight",
                f"{layer_prefix}mlp.up_proj.weight": f"{block_prefix}mlp.up_proj.weight",
                f"{layer_prefix}mlp.down_proj.weight": f"{block_prefix}mlp.down_proj.weight",
                f"{layer_prefix}input_layernorm.weight": f"{block_prefix}norm1.weight",
                f"{layer_prefix}post_attention_layernorm.weight": f"{block_prefix}norm2.weight"
            })

        # Special handling for token embeddings with extended vocabulary
        # 记录是否发生了词表扩展。
        has_extended_embeddings = False
        # 记录已经成功加载的本项目 key，避免多个 shard 重复处理。
        loaded_keys = set()

        # 遍历所有 safetensors 文件。
        for safetensors_file in safetensors_files:
            # 打开当前 safetensors shard。
            with safetensors.safe_open(filename=safetensors_file, framework="pt", device="cpu") as f:
                # 遍历 HF 到本项目的映射。
                for hf_key, our_key in mapping.items():
                    # 如果这个本项目 key 已经加载过，跳过。
                    if our_key in loaded_keys:
                        # 避免不同 shard 中重复尝试。
                        continue

                    # 只有 HF 文件中存在该 key，且本项目 state_dict 中也存在该 key，才加载。
                    if hf_key in f.keys() and our_key in sd:
                        # 读取 HF 权重张量。
                        tensor = f.get_tensor(hf_key)

                        # Special handling for token embeddings if vocab sizes differ
                        # 如果 token embedding 行数不同，说明 nanoVLM 词表包含额外特殊 token。
                        if hf_key == 'model.embed_tokens.weight' and tensor.shape[0] != sd[our_key].shape[0]:
                            # 标记发生了扩展 embedding。
                            has_extended_embeddings = True
                            # 打印扩展信息。
                            print(f"Extending token embeddings from {tensor.shape} to {sd[our_key].shape}")

                            # Copy existing embeddings to the beginning of our larger embedding matrix
                            # 将原始词表对应的 embedding 复制到扩展矩阵前部。
                            sd[our_key][:tensor.shape[0]].copy_(tensor)

                            # Initialize the new embeddings using the same approach as the original model
                            # 对新增 token embedding 使用正态分布初始化。
                            std = 0.02  # Common value, but you might want to adjust based on model
                            # 初始化新增行。
                            init.normal_(sd[our_key][tensor.shape[0]:], mean=0.0, std=std)

                            # 打印新增 token 数量。
                            print(f"Initialized {sd[our_key].shape[0] - tensor.shape[0]} new token embeddings")
                            # 如果权重共享，head.weight 也要同步为扩展后的 embedding。
                            sd['head.weight'].copy_(sd[our_key])  # Update the head weights as well
                        # 如果形状完全一致，直接复制。
                        elif tensor.shape == sd[our_key].shape:
                            # 普通权重复制路径。
                            sd[our_key].copy_(tensor)
                        # 形状不一致且不是特殊扩词表情况，打印警告。
                        else:
                            # 提示形状不匹配，通常意味着配置和权重不一致。
                            print(f"Shape mismatch for {hf_key} -> {our_key}: {tensor.shape} vs {sd[our_key].shape}")

                        # 标记本项目 key 已加载。
                        loaded_keys.add(our_key)

        # 遍历映射，提示哪些本项目权重没有从 HF 文件中加载到。
        for hf_key, our_key in mapping.items():
            # 如果未加载该 key。
            if our_key not in loaded_keys:
                # 只对本项目确实存在的 key 打印警告。
                if our_key in sd:
                    # 打印缺失信息。
                    print(f"Warning: Key {our_key} not found in any safetensors file (HF key: {hf_key})")

        # Load the state dict
        # 将已填充的 state_dict 加载回模型。
        model.load_state_dict(sd)

        # Handle output projection / language modeling head
        # 如果扩展了 embedding，并且存在独立 LM head，还需要处理输出投影权重。
        if has_extended_embeddings and hasattr(model, 'head') and 'head.weight' in sd:
            # If we have a separate output projection layer and extended the vocab
            # we should handle it similarly to the input embeddings
            # 记录是否在 HF 权重里找到了 lm_head。
            lm_head_loaded = False
            # 遍历所有权重 shard 寻找 lm_head.weight。
            for safetensors_file in safetensors_files:
                # 打开当前 shard。
                with safetensors.safe_open(filename=safetensors_file, framework="pt", device="cpu") as f:
                    # 如果当前 shard 有 lm_head.weight。
                    if 'lm_head.weight' in f.keys():
                        # 读取 HF lm_head。
                        lm_head = f.get_tensor('lm_head.weight')
                        # 如果输出词表维度不同，需要扩展 head。
                        if lm_head.shape[0] != sd['head.weight'].shape[0]:
                            # 打印扩展信息。
                            print(f"Extending LM head from {lm_head.shape} to {sd['head.weight'].shape}")
                            # Copy existing weights
                            # 复制原始词表对应的 LM head 权重。
                            sd['head.weight'][:lm_head.shape[0]].copy_(lm_head)
                            # Initialize new weights
                            # 初始化新增 token 对应的输出权重。
                            std = 0.02
                            # 用正态分布初始化新增行。
                            init.normal_(sd['head.weight'][lm_head.shape[0]:], mean=0.0, std=std)
                            # Load updated weights
                            # 重新加载更新后的 state_dict。
                            model.load_state_dict(sd)
                        # 标记已经处理过 lm_head。
                        lm_head_loaded = True
                        # 找到后即可退出 shard 遍历。
                        break

        # Handle weight tying (if needed)
        # 如果配置要求权重共享，确保 head.weight 最终仍指向 token_embedding.weight。
        if cfg.lm_tie_weights and hasattr(model, 'head') and hasattr(model, 'token_embedding'):
            # 重新绑定，避免加载 state_dict 后丢失共享引用。
            model.head.weight = model.token_embedding.weight
            # print("Tied token embedding and LM head weights")

        # 打印加载成功信息和参数量。
        print(f"Successfully loaded {cfg.lm_model_type} weights from safetensors. Model has {sum(p.numel() for p in model.parameters()):,} parameters.")
        # 返回加载了 HF backbone 权重的语言模型。
        return model
