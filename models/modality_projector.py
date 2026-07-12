# 这个模块负责把视觉编码器输出的 patch 特征投影到语言模型 embedding 空间。
# Modality Projection from Vision to Language
# 导入 PyTorch 神经网络模块，Linear、Module、初始化工具都来自这里。
import torch.nn as nn


# 定义视觉到语言的模态投影器，是 nanoVLM 中连接 ViT 和 LM 的桥。
class ModalityProjector(nn.Module):
    # 初始化投影器，cfg 提供 ViT 隐藏维度、LM 隐藏维度和 pixel shuffle 缩放因子。
    def __init__(self, cfg):
        # 调用 nn.Module 的初始化逻辑，注册参数和子模块需要这一步。
        super().__init__()
        # 保存配置对象，便于调试或后续访问。
        self.cfg = cfg
        # pixel shuffle 会把 scale_factor^2 个视觉 token 的通道拼起来，因此输入维度要乘以这个平方。
        self.input_dim = cfg.vit_hidden_dim * (cfg.mp_pixel_shuffle_factor**2)
        # 输出维度必须等于语言模型 hidden size，这样才能替换文本 token embedding。
        self.output_dim = cfg.lm_hidden_dim
        # 保存 pixel shuffle 的空间缩放因子，例如 4 表示 4x4 个 patch 合并成 1 个视觉 token。
        self.scale_factor = cfg.mp_pixel_shuffle_factor

        # 线性层负责把聚合后的视觉特征映射到语言模型 embedding 空间，不使用 bias。
        self.proj = nn.Linear(self.input_dim, self.output_dim, bias=False)

        # 对当前模块中的参数执行自定义初始化。
        self.apply(self._init_weights)

    # 初始化 Linear 层权重，使新建的投影层从较小随机值开始训练。
    def _init_weights(self, module):
        # 只处理 Linear 子模块。
        if isinstance(module, nn.Linear):
            # 使用均值 0、标准差 0.02 的正态分布初始化投影矩阵。
            nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
            # 如果某个 Linear 有 bias，则把 bias 初始化为 0；当前 self.proj 没有 bias。
            if module.bias is not None:
                # 将 bias 清零。
                nn.init.zeros_(module.bias)

    # https://github.com/huggingface/smollm/blob/main/vision/m4/models/vllama3/modeling_vllama3.py#L1281
    # pixel shuffle 用于降低视觉 token 数量，同时把局部 patch 信息合并到通道维度。
    def pixel_shuffle(self, x):
        # 读取输入形状：batch 大小、视觉 token 数、每个 token 的 embedding 维度。
        bsz, seq, embed_dim = x.size()
        # 假设视觉 token 能组成一个正方形网格，因此边长是 token 数的平方根。
        seq_root = int(seq**0.5)
        # 校验 token 数必须是完全平方数，否则无法还原成二维网格。
        assert seq_root**2 == seq # Sequence length must be a perfect square for pixel shuffle
        # 校验网格边长能被缩放因子整除，否则无法按 scale_factor 分块合并。
        assert seq_root % self.scale_factor == 0 # Sequence root must be divisible by scale factor

        # 高和宽都等于正方形网格边长。
        height = width = seq_root
        # 把一维 token 序列恢复为二维视觉网格。
        x = x.view(bsz, height, width, embed_dim)
        # 输出网格高度是原高度除以缩放因子。
        h_out = height // self.scale_factor
        # 输出网格宽度是原宽度除以缩放因子。
        w_out = width // self.scale_factor

        # 将网格拆成 h_out、scale_factor、w_out、scale_factor 的块状结构。
        x = x.reshape(bsz, h_out, self.scale_factor, w_out, self.scale_factor, embed_dim)
        # 调整维度顺序，让同一个输出位置内的局部块相邻，方便后续拼接到通道维度。
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        # 合并局部块的两个空间维度到 embedding 维度，token 数减少、通道数增大。
        x = x.reshape(bsz, h_out * w_out, embed_dim * self.scale_factor**2)

        # 返回 pixel shuffle 后的视觉 token 序列。
        return x

    # 前向传播：先做 pixel shuffle，再做线性投影。
    def forward(self, x):
        # 合并局部视觉 token，减少序列长度。
        x = self.pixel_shuffle(x)
        # 将视觉特征维度映射到语言模型隐藏维度。
        x = self.proj(x)

        # 返回可直接替换 <|image|> token embedding 的图像 embedding。
        return x
