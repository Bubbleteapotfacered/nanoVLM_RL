# 从 transformers 导入 AutoTokenizer，用于加载 Hugging Face tokenizer。
from transformers import AutoTokenizer
# 导入 torchvision transforms，用于组合图像预处理步骤。
import torchvision.transforms as transforms

# 导入自定义图像变换：动态 resize、切图、添加 global patch。
from data.custom_transforms import DynamicResize, SplitImage, GlobalAndSplitImages

# tokenizer 全局缓存，避免同一个 tokenizer 在训练/评测中重复加载。
TOKENIZERS_CACHE = {}


# 根据模型名获取 tokenizer，并可额外注入 VLM 特殊 token 和 chat template。
def get_tokenizer(name, extra_special_tokens=None, chat_template=None):
    # 如果缓存里没有这个 tokenizer，才真正从 HF 加载。
    if name not in TOKENIZERS_CACHE:
        # 默认使用 fast tokenizer。
        tokenizer_init_kwargs = {"use_fast": True}
        # 如果提供了额外特殊 token，就传给 AutoTokenizer。
        if extra_special_tokens is not None:
            # nanoVLM 会额外加入 <|image|>、<|global_image|> 和网格位置 token。
            tokenizer_init_kwargs["extra_special_tokens"] = extra_special_tokens
        # 如果提供了 chat template，就覆盖/设置 tokenizer 的对话模板。
        if chat_template is not None:
            # chat template 决定 user/assistant 消息如何转成 token。
            tokenizer_init_kwargs["chat_template"] = chat_template
        # 从 Hugging Face 加载 tokenizer。
        tokenizer = AutoTokenizer.from_pretrained(name, **tokenizer_init_kwargs,)
        # 复用 eos token 作为 pad token，避免 tokenizer 没有 pad token。
        tokenizer.pad_token = tokenizer.eos_token
        # 把 tokenizer 放入缓存。
        TOKENIZERS_CACHE[name] = tokenizer
    # 返回缓存或新加载的 tokenizer。
    return TOKENIZERS_CACHE[name]


# 构造图像预处理 pipeline。
def get_image_processor(max_img_size, splitted_image_size, resize_to_max_side_len=False):
    # Compose 会按顺序执行下面的图像变换。
    return transforms.Compose([
        # 先把图像 resize 到 patch size 的倍数，并限制最长边。
        DynamicResize(splitted_image_size, max_img_size, resize_to_max_side_len),
        # 再把 PIL Image 转为 torch Tensor。
        transforms.ToTensor(),
        # 最后生成 global patch 和切分 patch。
        GlobalAndSplitImages(splitted_image_size),
    ])


# 根据图像切分网格生成文本中的图像占位字符串。
def get_image_string(tokenizer, splitted_image_counts, mp_image_token_length):
    # 初始化最终要拼到 prompt 前面的图像字符串。
    image_string = ""
    # splitted_image_counts is a list of tuples (n_h, n_w)
    # 遍历每张图的切分网格，n_h/n_w 表示高/宽方向切成多少块。
    for idx, (n_h, n_w) in enumerate(splitted_image_counts):
        # 多图输入时，为每张图加一个简单编号标记。
        if len(splitted_image_counts) > 1:
            # 注意这个标记不是 tokenizer 特殊 token，只是普通文本提示。
            image_string += f"<image: {idx}>"
        # 如果 tokenizer 支持 global image token，则先插入全局图像区域。
        if hasattr(tokenizer, "global_image_token"):
            # 插入全局图像起始标记。
            image_string += tokenizer.global_image_token
            # 插入固定数量的 <|image|> 占位 token，对应 ModalityProjector 输出长度。
            image_string += tokenizer.image_token * mp_image_token_length
            # 如果原图只产生一个 patch，就把它视为 global image，不再重复插入网格 patch。
            if n_h == 1 and n_w == 1:  # If there is only one patch, treat it as the global image
                # 跳到下一张图。
                continue
        # 遍历图像切分网格的行。
        for i in range(n_h):
            # 遍历图像切分网格的列。
            for j in range(n_w):
                # 插入该 patch 的位置 token，例如 <row_1_col_1>。
                image_string += getattr(tokenizer, f'r{i+1}c{j+1}')
                # 插入该 patch 对应的一段 <|image|> 占位 token。
                image_string += tokenizer.image_token * mp_image_token_length
    # 返回完整图像占位字符串。
    return image_string
