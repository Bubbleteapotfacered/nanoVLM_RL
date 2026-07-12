# 导入 dataclass 用来定义轻量配置对象，导入 field 用来给可变默认值提供工厂函数。
from dataclasses import dataclass, field


# 将下面的类声明为 dataclass，使其自动拥有 __init__、__repr__ 等配置类常用方法。
@dataclass
# 定义视觉语言模型的整体配置，包含视觉编码器、语言模型、模态投影器、图像处理和 Hub 保存相关参数。
class VLMConfig:
    # ViT 隐藏层维度，也就是视觉 token 的特征维度；加载预训练 SigLIP 时会被 HF 配置覆盖。
    vit_hidden_dim: int = 768
    # ViT MLP 中间层维度，默认是隐藏层维度的 4 倍。
    vit_inter_dim: int = 4 * vit_hidden_dim
    # ViT patch 大小，图像会被切成 16x16 的小块再送入视觉编码器。
    vit_patch_size: int = 16
    # ViT 输入图像尺寸，单个切分图块会 resize 到 512x512。
    vit_img_size: int = 512
    # ViT 多头注意力的 head 数量。
    vit_n_heads: int = 12
    # ViT 内部 dropout 概率，当前默认关闭 dropout。
    vit_dropout: float = 0.0
    # ViT Transformer block 的层数。
    vit_n_blocks: int = 12
    # ViT LayerNorm 的 epsilon，避免归一化时除零。
    vit_ln_eps: float = 1e-6
    # 是否使用 CLS token 作为视觉输出；False 表示保留所有 patch token。
    vit_cls_flag: bool = False
    # 视觉 backbone 的 Hugging Face 模型名，用于加载 SigLIP2 预训练视觉权重。
    vit_model_type: str = 'google/siglip2-base-patch16-512'

    # 语言模型隐藏层维度，也就是文本 token embedding 的维度；加载预训练 LM 时会被 HF 配置覆盖。
    lm_hidden_dim: int = 960
    # 语言模型 MLP 中间层维度。
    lm_inter_dim: int = 2560
    # 语言模型 RMSNorm 的 epsilon，避免归一化时除零。
    lm_rms_eps: float = 1e-5
    # RoPE 旋转位置编码的 base，也常对应 HF 配置里的 rope_theta。
    lm_re_base: int = 100000
    # RoPE 支持的最大位置长度，用于长上下文位置编码。
    lm_max_position_embeddings: int = 8192
    # 基础语言模型原始词表大小，不包含 nanoVLM 额外添加的图像和网格 token。
    lm_base_vocab_size: int = 49152
    # VLM 额外 token 数量，包括 image token、global image token 和 8x8 网格位置 token。
    extra_token_amount: int = 66  # Number of extra tokens for the VLM (image start, image end, image token)
    # 扩展后的语言模型词表大小，等于基础词表加上 VLM 额外 token。
    lm_vocab_size: int = lm_base_vocab_size + extra_token_amount # Not a great way to do this, but it works for now (vlm_extra_tokens cannot be a dict, since this is mutable, and a Field has no len() function)
    # 语言模型 query attention head 的数量。
    lm_n_heads: int = 15
    # 语言模型 key/value attention head 的数量；小于 query head 时即为 GQA。
    lm_n_kv_heads: int = 5
    # 语言模型内部 dropout 概率，当前默认关闭 dropout。
    lm_dropout: float = 0.0
    # 语言模型 Transformer block 的层数。
    lm_n_blocks: int = 32
    # RoPE 输出 cos/sin 的缩放系数，通常保持 1.0。
    lm_attn_scaling: float = 1.0
    # 训练时单条 packed 序列的最大 token 长度，也是 collator padding 的目标长度。
    lm_max_length: int = 4096
    # 是否让 LanguageModel.forward 接收 token id；VLM 中需要接收混合 embedding，因此设为 False。
    lm_use_tokens: bool = False # Decide if the LM expects tokens or embeddings as input (if using as a backbone for the VLM, set to False)
    # 是否让 LM head 与 token embedding 共享权重，Llama/SmolLM 风格模型通常会共享。
    lm_tie_weights: bool = True # Decide if you want to tie the LM Head weight to the token embedding weights
    # 语言 backbone 的 Hugging Face 模型名，用于加载 SmolLM2 Instruct 权重。
    lm_model_type: str = 'HuggingFaceTB/SmolLM2-360M-Instruct' #'HuggingFaceTB/SmolLM2-135M' #
    # tokenizer 的 Hugging Face 模型名，通常和语言 backbone 保持一致。
    lm_tokenizer: str = 'HuggingFaceTB/SmolLM2-360M-Instruct'
    # 聊天模板，定义 user/assistant 消息如何被格式化成模型输入文本。
    lm_chat_template: str = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"

    # 模态投影器 pixel shuffle 的缩放因子；值越大，视觉 token 数越少、每个 token 聚合的信息越多。
    mp_pixel_shuffle_factor: int = 4
    # 每个图像图块经过模态投影后对应的 image token 数量，必须和文本中插入的 <|image|> 数量对齐。
    mp_image_token_length: int = 64

    # 原始图像进入切分流程前允许的最长边上限。
    max_img_size: int = 2048
    # 是否把图像最长边强制 resize 到 max_img_size；False 时只在超过上限时缩小。
    resize_to_max_side_len: bool = True

    # 额外加入 tokenizer 的 VLM 特殊 token 字典，用 default_factory 避免 dataclass 共享可变默认值。
    vlm_extra_tokens: dict[str, str] = field(default_factory=lambda: {"image_token": "<|image|>", "global_image_token": "<|global_image|>",
      # 第 1 行图像网格位置 token，用于标记切分图块在原图中的行列位置。
      "r1c1": "<row_1_col_1>", "r1c2": "<row_1_col_2>", "r1c3": "<row_1_col_3>", "r1c4": "<row_1_col_4>", "r1c5": "<row_1_col_5>", "r1c6": "<row_1_col_6>", "r1c7": "<row_1_col_7>", "r1c8": "<row_1_col_8>",
      # 第 2 行图像网格位置 token，用于标记切分图块在原图中的行列位置。
      "r2c1": "<row_2_col_1>", "r2c2": "<row_2_col_2>", "r2c3": "<row_2_col_3>", "r2c4": "<row_2_col_4>", "r2c5": "<row_2_col_5>", "r2c6": "<row_2_col_6>", "r2c7": "<row_2_col_7>", "r2c8": "<row_2_col_8>",
      # 第 3 行图像网格位置 token，用于标记切分图块在原图中的行列位置。
      "r3c1": "<row_3_col_1>", "r3c2": "<row_3_col_2>", "r3c3": "<row_3_col_3>", "r3c4": "<row_3_col_4>", "r3c5": "<row_3_col_5>", "r3c6": "<row_3_col_6>", "r3c7": "<row_3_col_7>", "r3c8": "<row_3_col_8>",
      # 第 4 行图像网格位置 token，用于标记切分图块在原图中的行列位置。
      "r4c1": "<row_4_col_1>", "r4c2": "<row_4_col_2>", "r4c3": "<row_4_col_3>", "r4c4": "<row_4_col_4>", "r4c5": "<row_4_col_5>", "r4c6": "<row_4_col_6>", "r4c7": "<row_4_col_7>", "r4c8": "<row_4_col_8>",
      # 第 5 行图像网格位置 token，用于标记切分图块在原图中的行列位置。
      "r5c1": "<row_5_col_1>", "r5c2": "<row_5_col_2>", "r5c3": "<row_5_col_3>", "r5c4": "<row_5_col_4>", "r5c5": "<row_5_col_5>", "r5c6": "<row_5_col_6>", "r5c7": "<row_5_col_7>", "r5c8": "<row_5_col_8>",
      # 第 6 行图像网格位置 token，用于标记切分图块在原图中的行列位置。
      "r6c1": "<row_6_col_1>", "r6c2": "<row_6_col_2>", "r6c3": "<row_6_col_3>", "r6c4": "<row_6_col_4>", "r6c5": "<row_6_col_5>", "r6c6": "<row_6_col_6>", "r6c7": "<row_6_col_7>", "r6c8": "<row_6_col_8>",
      # 第 7 行图像网格位置 token，用于标记切分图块在原图中的行列位置。
      "r7c1": "<row_7_col_1>", "r7c2": "<row_7_col_2>", "r7c3": "<row_7_col_3>", "r7c4": "<row_7_col_4>", "r7c5": "<row_7_col_5>", "r7c6": "<row_7_col_6>", "r7c7": "<row_7_col_7>", "r7c8": "<row_7_col_8>",
      # 第 8 行图像网格位置 token，用于标记切分图块在原图中的行列位置，并在此结束字典。
      "r8c1": "<row_8_col_1>", "r8c2": "<row_8_col_2>", "r8c3": "<row_8_col_3>", "r8c4": "<row_8_col_4>", "r8c5": "<row_8_col_5>", "r8c6": "<row_8_col_6>", "r8c7": "<row_8_col_7>", "r8c8": "<row_8_col_8>"})
    # 初始化 VLM 时是否加载视觉和语言 backbone 的预训练权重。
    vlm_load_backbone_weights: bool = True
    # 本地保存或恢复 VLM checkpoint 的默认目录。
    vlm_checkpoint_path: str = 'checkpoints'
    # 训练完成后推送到 Hugging Face Hub 的仓库名；None 表示只保存本地 checkpoint，不推送到 Hub。
    hf_repo_name: str | None = None


# 将下面的类声明为 dataclass，使训练参数也能像普通对象一样访问。
@dataclass
# 定义训练流程配置，包含学习率、batch、数据集、日志和评测相关参数。
class TrainConfig:
    # 模态投影器的学习率；通常比 backbone 更大，因为该层是新初始化的。
    lr_mp: float = 0.00512
    # 视觉 backbone 的学习率；设为 0 时 train.py 会冻结视觉编码器。
    lr_vision_backbone: float = 5e-5 #0.0005 #
    # 语言 backbone 的学习率；设为 0 时 train.py 会冻结语言模型。
    lr_language_backbone: float = 5e-5 #0
    # 验证集样本数量；DDP 时会按 world size 分摊到每张 GPU。
    # val_size: int = 50000
    
    val_size = 8
    
    # 每张设备上的 DataLoader batch size。
    batch_size: int = 2
    # 梯度累积步数；全局有效 batch size = batch_size * world_size * gradient_accumulation_steps。
    # gradient_accumulation_steps: int = 8

    gradient_accumulation_steps: int = 1

    # 梯度裁剪的最大范数；用于稳定训练。
    max_grad_norm: float = 1.0
    # 是否在训练 epoch/step 过程中执行验证。
    eval_in_epochs: bool = True
    # 每隔多少个 optimizer update step 做一次验证。
    # eval_interval: int = 500

    eval_interval: int = 1

    # 每隔多少个 optimizer update step 汇总并记录训练速度、耗时和图像数量等统计。
    # stats_log_interval: int = 100

    stats_log_interval: int = 1

    # 最大训练 update step 数，不是原始 batch 数；梯度累积后才加 1。
    # max_training_steps: int = 40000

    max_training_steps: int = 10

    # 单个原始样本最多允许包含的图片数量，超过会在 packing 阶段跳过。
    max_images_per_example: int = 4
    # 单个 packed 序列最多允许包含的图片数量，防止图像过多导致显存爆炸。
    max_images_per_knapsack: int = 18
    # 单个原始样本 token 长度上限，超过会在 ConstantLengthDataset 中跳过。
    max_sample_length: int = 4096
    # 是否使用 torch.compile 编译模型以尝试提升训练性能。
    compile: bool = False
    # 是否从完整 VLM checkpoint 恢复训练，而不是重新加载原始 backbone 权重。
    resume_from_vlm_checkpoint: bool = False # Indicate if the training should be resumed from a checkpoint of the whole VLM or you want to start from scratch
    # 训练数据集的 Hugging Face dataset 路径或本地 shard 路径前缀。
    train_dataset_path: str = 'HuggingFaceM4/FineVision_concat_shuffled_2'
    # 要加载的数据集配置名；也可以用 "all" 加载所有配置，或用 "shards" 加载本地 shard。
    train_dataset_name: tuple[str, ...] = ("default", ) #('allava_laion', 'allava_vflan', 'cambrian(filtered)_processed', 'LLaVA_Instruct_150K', 'mmevol', 'sharegpt4o', 'sharegpt4v(coco)', 'sharegpt4v(knowledge)', 'sharegpt4v(llava)', 'sharegpt4v(sam)') # 'vision_flan(filtered)', 'lvis_instruct4v',
    # 是否用 streaming 模式读取 Hugging Face dataset，适合大规模数据。
    stream_dataset: bool = True
    # 样本相关性评分下限，低于该值的对话轮会被过滤。
    relevance_min_rating: int = 1
    # 图文对应评分下限，低于该值的对话轮会被过滤。
    image_correspondence_min_rating: int = 1
    # 视觉依赖评分下限，低于该值的对话轮会被过滤。
    visual_dependency_min_rating: int = 1
    # 格式质量评分下限，低于该值的对话轮会被过滤。
    formatting_min_rating: int = 1
    # SwanLab 项目名，用于组织训练实验。
    swanlab_project: str = "nanoVLM"
    # SwanLab 工作空间名；None 表示使用当前登录账号的默认工作空间。
    swanlab_workspace: str | None = None
    # 是否启用 SwanLab 日志记录。
    log_swanlab: bool = False
    # 是否在训练过程中调用 lmms-eval 做多模态 benchmark 评测。
    use_lmms_eval: bool = False # Use lmms-eval for evaluation
    # lmms-eval 要运行的任务列表，用逗号分隔且不带空格。
    # lmms_eval_tasks: str = 'mmstar,mmmu_val,ocrbench,textvqa_val,docvqa_val,scienceqa,mme,infovqa_val,chartqa' # Pass additional task as one string, seperated by commas without spaces (e.g. 'mmstar,mmmu,ocrbench')

    lmms_eval_tasks: str = 'mmstar'

    # lmms-eval 的样本数量限制；None 表示不限制。
    lmms_eval_limit: float = None
    # lmms-eval 推理时使用的 batch size。
    lmms_eval_batch_size: int = 64
