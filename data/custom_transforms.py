# 导入 math，用于向上取整到 patch size 的倍数。
import math
# 导入 PyTorch，用于实现自定义 transforms。
import torch
# 导入 torchvision resize 和插值模式。
from torchvision.transforms.functional import resize, InterpolationMode
# 导入 einops rearrange，用更清楚的方式把图像重排成 patch。
from einops import rearrange
# 导入类型标注。
from typing import Tuple, Union
# 导入 PIL Image 类型，用于判断输入是否为 PIL 图像。
from PIL import Image


# 动态 resize：保证图像边长是 patch_size 的倍数，并限制最长边。
class DynamicResize(torch.nn.Module):
    """
    Resize so that:
      * the longer side ≤ `max_side_len` **and** is divisible by `patch_size`
      * the shorter side keeps aspect ratio and is also divisible by `patch_size`
    Optionally forbids up-scaling.

    Works on PIL Images, (C, H, W) tensors, or (B, C, H, W) tensors.
    Returns the same type it receives.
    """
    # 初始化动态 resize 参数。
    def __init__(
        # 当前 transform 实例。
        self,
        # patch_size，输出高宽都必须能被它整除。
        patch_size: int,
        # 最长边限制。
        max_side_len: int,
        # 是否强制把最长边 resize 到 max_side_len。
        resize_to_max_side_len: bool = False,
        # resize 插值方式，默认双三次。
        interpolation: InterpolationMode = InterpolationMode.BICUBIC,
    ) -> None:
        # 调用 torch.nn.Module 初始化。
        super().__init__()
        # 保存 patch size，转成 int 保守处理。
        self.p = int(patch_size)
        # 保存最长边限制，转成 int。
        self.m = int(max_side_len)
        # 保存插值模式。
        self.interpolation = interpolation
        # 打印当前 resize 策略，方便训练日志排查。
        print(f"Resize to max side len: {resize_to_max_side_len}")
        # 保存是否强制 resize 到最大边。
        self.resize_to_max_side_len = resize_to_max_side_len

    # ------------------------------------------------------------
    # 根据原始高宽计算目标高宽。
    def _get_new_hw(self, h: int, w: int) -> Tuple[int, int]:
        """Compute target (h, w) divisible by patch_size."""
        # 找出长边和短边，便于按长边控制缩放。
        long, short = (w, h) if w >= h else (h, w)

        # 1) upscale long side
        # 如果强制 resize，则长边直接等于 max_side_len；否则不超过 max_side_len 且向上取到 patch 倍数。
        target_long = self.m if self.resize_to_max_side_len else min(self.m, math.ceil(long / self.p) * self.p)

        # 2) scale factor
        # 根据长边变化计算缩放比例。
        scale = target_long / long

        # 3) compute short side with ceil -> never undershoot
        # 短边按比例缩放后，也向上取整到 patch size 的倍数。
        target_short = math.ceil(short * scale / self.p) * self.p
        # 短边至少保留一个 patch 的大小。
        target_short = max(target_short, self.p)  # just in case

        # 按原图宽高关系恢复成 (new_h, new_w) 顺序。
        return (target_short, target_long) if w >= h else (target_long, target_short)

    # ------------------------------------------------------------
    # 执行 resize，支持 PIL Image、单张 tensor 或 batch tensor。
    def forward(self, img: Union[Image.Image, torch.Tensor]):
        # PIL 图像路径。
        if isinstance(img, Image.Image):
            # PIL size 返回 (width, height)。
            w, h = img.size
            # 计算目标高宽。
            new_h, new_w = self._get_new_hw(h, w)
            # 返回 resize 后的 PIL 图像。
            return resize(img, [new_h, new_w], interpolation=self.interpolation)

        # 非 PIL 时必须是 torch tensor。
        if not torch.is_tensor(img):
            # 类型不匹配直接报错，避免静默出错。
            raise TypeError(
                "DynamicResize expects a PIL Image or a torch.Tensor; "
                f"got {type(img)}"
            )

        # tensor path ---------------------------------------------------------
        # 判断输入是否已经带 batch 维。
        batched = img.ndim == 4
        # 只接受 (C,H,W) 或 (B,C,H,W)。
        if img.ndim not in (3, 4):
            # 形状不合法时抛错。
            raise ValueError(
                "Tensor input must have shape (C,H,W) or (B,C,H,W); "
                f"got {img.shape}"
            )

        # operate batch-wise
        # 如果是单张图，临时补 batch 维以复用 resize。
        imgs = img if batched else img.unsqueeze(0)
        # 读取 batch/channel/high/width。
        _, _, h, w = imgs.shape
        # 计算目标高宽。
        new_h, new_w = self._get_new_hw(h, w)
        # 对 tensor batch resize。
        out = resize(imgs, [new_h, new_w], interpolation=self.interpolation)

        # 如果原输入是 batch，保持 batch；否则去掉临时 batch 维。
        return out if batched else out.squeeze(0)


# 将图像 tensor 切成固定大小的正方形 patch。
class SplitImage(torch.nn.Module):
    """Split (B, C, H, W) image tensor into square patches.

    Returns:
        patches: (B·n_h·n_w, C, patch_size, patch_size)
        grid:    (n_h, n_w)  - number of patches along H and W
    """
    # 初始化切图器。
    def __init__(self, patch_size: int) -> None:
        # 调用 torch.nn.Module 初始化。
        super().__init__()
        # 保存 patch size。
        self.p = patch_size

    # 前向切图。
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        # 如果输入是单张图 (C,H,W)，补 batch 维。
        if x.ndim == 3:            # add batch dim if missing
            # [C,H,W] -> [1,C,H,W]。
            x = x.unsqueeze(0)

        # 读取 batch、channel、高、宽。
        b, c, h, w = x.shape
        # 高或宽不能被 patch size 整除时无法切成完整 patch。
        if h % self.p or w % self.p:
            # 抛出明确错误。
            raise ValueError(f'Image size {(h,w)} not divisible by patch_size {self.p}')

        # 高方向 patch 数。
        n_h = h // self.p
        # 宽方向 patch 数。
        n_w = w // self.p
        # 用 einops 将图像重排为 (B*n_h*n_w, C, p, p) 的 patch 列表。
        patches = rearrange(x, 'b c (nh ph) (nw pw) -> (b nh nw) c ph pw',
                            ph=self.p, pw=self.p)
        # 返回 patch tensor 和网格大小。
        return patches, (n_h, n_w)


# 生成 global patch 加局部 split patches。
class GlobalAndSplitImages(torch.nn.Module):
    # 初始化：内部复用 SplitImage。
    def __init__(self, patch_size: int):
        # 调用 torch.nn.Module 初始化。
        super().__init__()
        # 保存 patch size。
        self.p = patch_size
        # 创建切图器。
        self.splitter = SplitImage(patch_size)

    # 前向处理：返回 patch tensor 和网格信息。
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        # 如果输入是单张图，补 batch 维。
        if x.ndim == 3:
            # [C,H,W] -> [1,C,H,W]。
            x = x.unsqueeze(0)

        # 先切成局部 patch。
        patches, grid = self.splitter(x)

        # 如果只有一个 patch，global patch 和局部 patch 重复，直接返回局部 patch。
        if grid == (1, 1):
            # Dont add global patch if there is only one patch
            return patches, grid

        # 将完整图像 resize 成一个 patch size 的全局视图。
        global_patch = resize(x, [self.p, self.p])
        # 将 global patch 放在最前面，再接所有局部 patch。
        return torch.cat([global_patch, patches], dim=0), grid
