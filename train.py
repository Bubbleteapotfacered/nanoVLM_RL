# 导入 os，用于读取分布式环境变量和设置运行环境变量。
import os   
# 导入 re，用于匹配评测结果文件名。
import re
# 导入 json，用于读取 lmms-eval 结果。
import json
# 导入 math，用于 cosine 学习率调度。
import math
# 导入 time，用于计时和生成 run name。
import time
# 导入 torch，训练、张量和设备管理都依赖它。
import torch
# 导入 SwanLab，用于训练日志记录。
import swanlab
# 导入 numpy，用于 dataloader worker 随机种子设置。
import numpy
# 导入 random，用于 dataloader worker 随机种子设置。
import random
# 导入 argparse，用于解析训练命令行参数。
import argparse
# 导入 contextlib，用于在 DDP no_sync 和普通上下文之间切换。
import contextlib
# 导入 subprocess，用于提交 slurm 评测任务。
import subprocess
# 导入优化器模块。
import torch.optim as optim
# 导入 mean，用于聚合统计指标。
from statistics import mean
# 导入 asdict，用于把 dataclass 配置写入 SwanLab。
from dataclasses import asdict
# 导入 timedelta，用于设置 DDP 初始化超时时间。
from datetime import timedelta
# 导入 torch.distributed，用于多 GPU/多节点训练。
import torch.distributed as dist
# 导入 DDP 包装器。
from torch.nn.parallel import DistributedDataParallel
# 导入 DataLoader 和 DistributedSampler；当前代码主要使用 DataLoader。
from torch.utils.data import DataLoader, DistributedSampler
# 导入 Hugging Face datasets API，用于加载/拼接/读取数据集。
from datasets import load_dataset, concatenate_datasets, get_dataset_config_names, load_from_disk

# 固定 PyTorch CPU 随机种子。
torch.manual_seed(0)
# 如果有 CUDA，也固定所有 GPU 随机种子。
if torch.cuda.is_available():
    # 固定 CUDA 随机性。
    torch.cuda.manual_seed_all(0)

# DDP 下用于 CPU all_gather_object 的进程组，避免占用 GPU buffer。
PG_CPU = None

# 导入 VQA 数据集包装器。
from data.datasets import VQADataset
# 导入 VQA collator。
from data.collators import VQACollator
# 导入安全 dataloader 迭代器，负责过滤无效 batch 和 DDP 同步停止。
from data.data_utils import synchronized_dataloader_step
# 导入定长 packing 数据集。
from data.advanced_datasets import ConstantLengthDataset
# 导入图像 processor 和 tokenizer 构造函数。
from data.processors import get_image_processor, get_tokenizer

# 导入配置模块。
import models.config as config
# 导入完整 VLM 模型。
from models.vision_language_model import VisionLanguageModel

#Otherwise, the tokenizer will throw a warning
# 关闭 tokenizer 并行警告。
import os
# 禁用 tokenizer 内部并行，避免多 worker 时频繁 warning。
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# 使用可扩展 CUDA 分配段，缓解显存碎片问题。
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# 导入 warnings，用于屏蔽 IterableDataset 长度相关 warning。
import warnings
# 忽略 DataLoader 对 IterableDataset 长度估计的 warning。
warnings.filterwarnings("ignore", message=".*Length of IterableDataset.*")

# Fix for "Decompressed data too large" error with certain PNGs
# 放宽 PIL PNG 文本 chunk 上限，避免某些 PNG 元数据过大时报错。
import PIL.PngImagePlugin
# 设置 PNG 文本 chunk 最大长度。
PIL.PngImagePlugin.MAX_TEXT_CHUNK = 100 * 1024 * 1024

# 为 DataLoader worker 设置独立随机种子。
def seed_worker(worker_id):
    # 基于 PyTorch 当前 worker seed 生成 32-bit seed。
    worker_seed = torch.initial_seed() % 2**32
    # 同步 numpy 随机种子。
    numpy.random.seed(worker_seed)
    # 同步 Python random 随机种子。
    random.seed(worker_seed)

# 初始化分布式训练。
def init_dist():
    # 使用 NCCL backend 初始化进程组，并设置较长超时。
    dist.init_process_group(backend='nccl', timeout=timedelta(minutes=30))
    # LOCAL_RANK 表示当前进程绑定的本机 GPU id。
    local_rank = int(os.environ["LOCAL_RANK"])
    # 将当前进程绑定到对应 CUDA 设备。
    torch.cuda.set_device(local_rank)
    # torch.cuda.manual_seed(0)           # seed *this* GPU only

# 销毁分布式进程组。
def destroy_dist():
    # 释放 torch.distributed 资源。
    dist.destroy_process_group()

# 判断当前是否处于已初始化的分布式训练状态。
def is_dist():
    # dist 可用且已初始化才算分布式。
    return dist.is_available() and dist.is_initialized()

# 判断当前进程是否为主进程。
def is_master():
    # DDP 下 rank 0 是主进程；单进程默认是主进程。
    return dist.get_rank() == 0 if is_dist() else True

# 获取全局进程数。
def get_world_size():
    # DDP 下返回 world size；单进程返回 1。
    return dist.get_world_size() if is_dist() else 1

# 获取当前进程 rank。
def get_rank():
    # DDP 下返回当前 rank；单进程返回 0。
    return dist.get_rank() if is_dist() else 0

# 跨 rank 收集任意可 pickle 对象。
def dist_gather(obj):
    """
    Gather *any* picklable object from every rank without allocating
    temporary CUDA buffers.  Returns a list [rank0_obj, rank1_obj, …].

    Falls back to a single-rank list when torch.distributed is not initialised.
    """
    # 单进程时直接返回单元素列表。
    if not (dist.is_available() and dist.is_initialized()):
        # 保持返回类型和 DDP 一致。
        return [obj]

    # 为每个 rank 准备一个接收槽位。
    result = [None] * dist.get_world_size()
    # 使用 CPU gloo 进程组收集对象，避免临时 CUDA buffer。
    dist.all_gather_object(result, obj, group=PG_CPU)  # CPU path
    # 返回 rank 顺序排列的对象列表。
    return result

# 跨 rank 对标量取平均。
def dist_mean_scalar(x: float | int) -> float:
    # 单进程时直接转 float。
    if not (dist.is_available() and dist.is_initialized()):
        # 返回 Python float。
        return float(x)

    # 在当前 CUDA 设备上创建标量 tensor。
    t = torch.tensor(x, device=torch.cuda.current_device(), dtype=torch.float32)
    # 对所有 rank 求和。
    dist.all_reduce(t, op=dist.ReduceOp.SUM)           # in‑place, returns None
    # 除以 world size 得到平均值。
    t /= dist.get_world_size()
    # 转回 Python float。
    return t.item()

# 用 DistributedDataParallel 包装模型。
def wrap_model(model):
    # 获取当前进程本地 GPU id。
    local_rank = int(os.environ["LOCAL_RANK"])
    # DDP 绑定当前进程的设备。
    return DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank)

# 根据训练配置和模型配置生成可读的实验名。
def get_run_name(train_cfg, vlm_cfg):
    # 计算全局有效 batch size。
    batch_size = f"bs{int(train_cfg.batch_size*get_world_size()*train_cfg.gradient_accumulation_steps)}"
    # 最大训练 step。
    max_training_steps = f"{train_cfg.max_training_steps}"
    # 三组学习率写入 run name。
    learning_rate = f"lr_vision_{train_cfg.lr_vision_backbone}-language_{train_cfg.lr_language_backbone}-{train_cfg.lr_mp}"
    # GPU 数写入 run name。
    num_gpus = f"{get_world_size()}xGPU"
    # 当前日期时间写入 run name。
    date = time.strftime("%m%d-%H%M%S")
    # 视觉 backbone 和最大图像尺寸。
    vit = f"{vlm_cfg.vit_model_type.split('/')[-1]}" + f"_{vlm_cfg.max_img_size}"
    # 模态投影 pixel shuffle 因子。
    mp = f"mp{vlm_cfg.mp_pixel_shuffle_factor}"
    # 语言模型名称。
    llm = f"{vlm_cfg.lm_model_type.split('/')[-1]}"

    # 拼出完整 run name。
    return f"nanoVLM_{vit}_{mp}_{llm}_{num_gpus}_{batch_size}_{max_training_steps}_{learning_rate}_{date}"

# 构造训练和验证 dataloader。
def get_dataloaders(train_cfg, vlm_cfg):
    # 打印数据集来源，方便日志确认。
    print(f"Getting dataloaders from {train_cfg.train_dataset_path}")
    # Create datasets
    # 根据 VLM 配置创建图像预处理 pipeline。
    image_processor = get_image_processor(vlm_cfg.max_img_size, vlm_cfg.vit_img_size, vlm_cfg.resize_to_max_side_len)
    # 根据 VLM 配置创建 tokenizer，并加入额外图像 token。
    tokenizer = get_tokenizer(vlm_cfg.lm_tokenizer, vlm_cfg.vlm_extra_tokens, vlm_cfg.lm_chat_template)

    # 读取需要加载的数据集配置名。
    dataset_names_to_load = train_cfg.train_dataset_name
    # 如果配置中写了 "shards"，则按本地 shard_0...shard_55 加载。
    if "shards" in train_cfg.train_dataset_name:
        # 打印 shard 模式。
        print("Loading shards")
        # 当前硬编码总 shard 数。
        total_shards = 56
        # 构造所有 shard 路径。
        dataset_names_to_load = [train_cfg.train_dataset_path + f"/shard_{i}" for i in range(total_shards)]

    # 如果配置中写了 "all"，则从 HF dataset 查询所有 config。
    if "all" in dataset_names_to_load:
        # 获取该 dataset path 下所有配置名。
        dataset_names_to_load = get_dataset_config_names(train_cfg.train_dataset_path)

    # Load and combine all training datasets
    # 保存所有成功加载的数据集。
    combined_train_data = []

    # 逐个加载 dataset config 或本地 shard。
    for dataset_name in dataset_names_to_load:
        # 打印当前加载项。
        print(f"Loading dataset: {dataset_name}")
        # 本地 shard 走 load_from_disk。
        if "shard_" in dataset_name:
            # 尝试读取本地 Arrow dataset。
            try:
                # 从磁盘加载 shard。
                train_ds = load_from_disk(dataset_name)
                # 加入待合并列表。
                combined_train_data.append(train_ds)
                # 当前 shard 成功后处理下一个。
                continue
            # shard 加载失败时跳过。
            except Exception as e:
                # 打印失败原因。
                print(f"Warning: Failed to load dataset shard '{dataset_name}' from '{train_cfg.train_dataset_path}'. Error: {e}")
                # 继续下一个数据集。
                continue
        # 普通 HF dataset config 加载路径。
        try:
            # 加载 train split；streaming=True 时返回 iterable dataset。
            train_ds = load_dataset(train_cfg.train_dataset_path, dataset_name, streaming=train_cfg.stream_dataset, on_bad_files='warn')['train']
            # streaming 模式下取一个样本测试是否可读。
            if train_cfg.stream_dataset:
                # 触发一次迭代，尽早暴露加载问题。
                next(iter(train_ds)) # Check if the dataset is loaded correctly
            # 非 streaming 模式下取第 0 条测试。
            else:
                # 触发索引读取。
                train_ds[0] # Check if the dataset is loaded correctly
            # 加载成功则加入列表。
            combined_train_data.append(train_ds)
        # 某个 config 加载失败时跳过，不中断其他 config。
        except Exception as e:
            # 只让主进程打印 warning，避免 DDP 日志重复。
            if is_master():
                # 打印失败信息。
                print(f"Warning: Failed to load dataset config '{dataset_name}' from '{train_cfg.train_dataset_path}'. Error: {e}")
            # 继续下一个配置。
            continue

    # 如果没有任何数据集成功加载，训练无法继续。
    if not combined_train_data:
        # 抛出明确错误。
        raise ValueError("No valid datasets were loaded. Please check your dataset path and configurations.")

    # 合并所有数据集配置。
    train_ds = concatenate_datasets(combined_train_data)

    # 非 streaming 模式下可以整体 shuffle。
    if not train_cfg.stream_dataset:
        # 固定 seed 打乱，保证 train/val 来自不同 config 的比例更均衡。
        train_ds = train_ds.shuffle(seed=0) # Shuffle the training dataset, so train and val get equal contributions from all concatenated datasets  


    # DDP 下提前按 rank shard 数据，避免不同 rank 读到同样样本。
    if is_dist():  # We need to shard the dataset in DDP since we are using an iterable dataset instead of the distributed sampler
        # 当前 rank 只拿属于自己的 shard。
        train_ds = train_ds.shard(num_shards=get_world_size(), index=get_rank())

    # train_ds = train_ds.shuffle(buffer_size=10000, seed=0) # Shuffle the training dataset, so train and val get equal contributions from all concatenated datasets  

    # 验证集大小按 GPU 数平分。
    val_size = int(train_cfg.val_size/get_world_size())
    # 打印每张 GPU 的验证集大小。
    print(f"Val size per GPU: {val_size}")

    # streaming dataset 用 take/skip 切出验证集和训练集。
    if train_cfg.stream_dataset:
        # 前 val_size 条作为验证集。
        val_ds = train_ds.take(val_size)
        # 跳过验证集后作为训练集。
        train_ds = train_ds.skip(val_size)
    # map-style dataset 用 select 切分。
    else:
        # 选择前 val_size 条做验证集。
        val_ds = train_ds.select(range(val_size))
        # 剩余样本做训练集。
        train_ds = train_ds.select(range(val_size, len(train_ds)))

    # 将原始训练 dataset 包装成 VQA 样本处理器。
    train_dataset = VQADataset(
        # 原始训练 split。
        train_ds,
        # tokenizer。
        tokenizer,
        # 图像处理器。
        image_processor,
        # 每个图像 patch 的 image token 长度。
        vlm_cfg.mp_image_token_length,
        # 相关性过滤阈值。
        train_cfg.relevance_min_rating,
        # 图文对应过滤阈值。
        train_cfg.image_correspondence_min_rating,
        # 视觉依赖过滤阈值。
        train_cfg.visual_dependency_min_rating,
        # 格式质量过滤阈值。
        train_cfg.formatting_min_rating,
    )
    # 将原始验证 dataset 包装成 VQA 样本处理器。
    val_dataset = VQADataset(
        # 原始验证 split。
        val_ds,
        # tokenizer。
        tokenizer,
        # 图像处理器。
        image_processor,
        # 每个图像 patch 的 image token 长度。
        vlm_cfg.mp_image_token_length,
        # 相关性过滤阈值。
        train_cfg.relevance_min_rating,
        # 图文对应过滤阈值。
        train_cfg.image_correspondence_min_rating,
        # 视觉依赖过滤阈值。
        train_cfg.visual_dependency_min_rating,
        # 格式质量过滤阈值。
        train_cfg.formatting_min_rating,
    )

    # 将训练样本进一步打包成固定长度 packed 序列。
    train_dataset = ConstantLengthDataset(train_dataset, infinite=False, max_sample_length=train_cfg.max_sample_length, seq_length=vlm_cfg.lm_max_length, num_of_sequences=train_cfg.batch_size*4, queue_size=8,
                                        max_images_per_example=train_cfg.max_images_per_example, max_images_per_knapsack=train_cfg.max_images_per_knapsack)

    # 验证集也使用同样的 packing 逻辑。
    val_dataset = ConstantLengthDataset(val_dataset, infinite=False, max_sample_length=train_cfg.max_sample_length, seq_length=vlm_cfg.lm_max_length, num_of_sequences=train_cfg.batch_size*4, queue_size=8,
                                        max_images_per_example=train_cfg.max_images_per_example, max_images_per_knapsack=train_cfg.max_images_per_knapsack)

    # Create collators
    # 创建 VQA collator，负责 padding 和 batch 化。
    vqa_collator = VQACollator(tokenizer, vlm_cfg.lm_max_length)

    # 创建 DataLoader 随机生成器。
    g = torch.Generator()
    # 固定 DataLoader 相关随机性。
    g.manual_seed(0)

    # Create dataloaders

    # 训练 DataLoader。
    train_loader = DataLoader(
        # packed 训练 dataset。
        train_dataset,
        # 每张设备上的 batch size。
        batch_size=train_cfg.batch_size,    # =per device BS in DDP
        # 自定义 collator。
        collate_fn=vqa_collator,
        # 训练使用多个 worker 加速数据处理。
        num_workers=3,
        # CUDA 训练时 pin memory 可加速 host-to-device 拷贝。
        pin_memory=True,
        # 不持久化 worker，避免 iterable dataset 状态复杂化。
        persistent_workers=False,
        # 丢弃最后不足 batch 的样本。
        drop_last=True,
        # 设置 worker 随机种子。
        worker_init_fn=seed_worker,
        # 传入固定随机生成器。
        generator=g,
    )

    # 验证 DataLoader。
    val_loader = DataLoader(
        # packed 验证 dataset。
        val_dataset,
        # 验证 batch size。
        batch_size=train_cfg.batch_size,
        # 同样使用 VQA collator。
        collate_fn=vqa_collator,
        # 验证 worker 数较少。
        num_workers=1,
        # pin memory。
        pin_memory=True,
        # 不持久化 worker。
        persistent_workers=False,
        # 丢弃最后不足 batch 的样本。
        drop_last=True,
        # 设置 worker 随机种子。
        worker_init_fn=seed_worker,
        # 传入固定随机生成器。
        generator=g,
    )

    # Warmup dataloaders to kickstart worker processes
    # 预热 dataloader，尽早启动 worker 并暴露数据处理错误。
    print("Warming up dataloaders...")   
    # 创建训练迭代器。
    iter_train_loader = iter(train_loader)
    # 创建验证迭代器。
    iter_val_loader = iter(val_loader)
    # 取一个训练 batch 触发 worker 启动。
    next(iter_train_loader)
    # 取一个验证 batch 触发 worker 启动。
    next(iter_val_loader)
    # 打印预热完成。
    print("Warmup complete.")

    # 返回 dataloader 和预热后的迭代器。
    return train_loader, val_loader, iter_train_loader, iter_val_loader

# Cosine learning rate schedule with warmup (from Karpathy)
# https://github.com/karpathy/build-nanogpt/blob/master/train_gpt2.py#L353
# 带 warmup 的 cosine 学习率调度。
def get_lr(it, max_lr, max_steps):
    # 最低学习率设为最高学习率的 10%。
    min_lr = max_lr * 0.1
    # warmup 步数为总步数的 3%。
    warmup_steps = max_steps * 0.03
    # 1) linear warmup for warmup_iters steps
    # warmup 阶段线性增大学习率。
    if it < warmup_steps:
        # 从 0 线性升到 max_lr。
        return max_lr * (it+1) / warmup_steps
    # 2) if it > lr_decay_iters, return min learning rate
    # 超过最大训练步后固定为 min_lr。
    if it > max_steps:
        # 返回最低学习率。
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    # warmup 结束到训练结束之间，执行 cosine decay。
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    # decay_ratio 应在 [0, 1]。
    assert 0 <= decay_ratio <= 1
    # cosine 系数从 1 平滑下降到 0。
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff starts at 1 and goes to 0
    # 在 max_lr 和 min_lr 之间插值。
    return min_lr + coeff * (max_lr - min_lr)

# 训练主函数，接收训练配置和 VLM 配置。
def train(train_cfg, vlm_cfg):
    # 构造训练/验证 dataloader 和已经预热的迭代器。
    train_loader, val_loader, iter_train_loader, iter_val_loader = get_dataloaders(train_cfg, vlm_cfg)

    # DDP 下等待所有 rank 都完成 dataloader 初始化。
    if is_dist():
        # 打印当前 rank 等待信息。
        print("Rank", get_rank(), "Waiting for all workers to get dataloaders...")
        # 主进程打印总提示。
        if is_master():
            # 提示所有 worker 正在同步。
            print("Waiting for all workers to get dataloaders...")
        # 分布式 barrier，确保所有进程一起进入训练。
        dist.barrier(device_ids=int(os.environ["LOCAL_RANK"]))
        # 主进程打印完成提示。
        if is_master():
            # 所有进程已同步。
            print("All workers have gotten dataloaders.")

    # 根据配置生成实验名。
    run_name = get_run_name(train_cfg, vlm_cfg)
    # 主进程初始化 SwanLab。
    if train_cfg.log_swanlab and is_master():
        # 创建 SwanLab 初始化参数。
        swanlab_init_kwargs = {
            # SwanLab 项目名称。
            "project": train_cfg.swanlab_project,
            # 记录完整配置。
            "config": {
                "VLMConfig": asdict(vlm_cfg),
                "TrainConfig": asdict(train_cfg)
            },
            # 实验名称。
            "experiment_name": run_name,
        }
        # 如果配置了工作空间，则显式传入；否则使用 SwanLab 默认工作空间。
        if train_cfg.swanlab_workspace is not None:
            # 设置 SwanLab 工作空间。
            swanlab_init_kwargs["workspace"] = train_cfg.swanlab_workspace
        # 创建 SwanLab run。
        swanlab.init(**swanlab_init_kwargs)

    # Initialize model
    # 如果从完整 VLM checkpoint 恢复，直接加载完整模型。
    if train_cfg.resume_from_vlm_checkpoint:
        # 打印恢复路径。
        print(f"Resuming from VLM checkpoint: {vlm_cfg.vlm_checkpoint_path}")
        # 从本地/Hub checkpoint 加载完整 VLM。
        model = VisionLanguageModel.from_pretrained(vlm_cfg.vlm_checkpoint_path)
    # 否则新建模型，可选择加载视觉和语言 backbone 预训练权重。
    else:
        # 根据配置初始化 VLM。
        model = VisionLanguageModel(vlm_cfg, load_backbone=vlm_cfg.vlm_load_backbone_weights)

    # 主进程打印模型规模和训练摘要。
    if is_master():
        # 打印参数量。
        print(f"nanoVLM initialized with {sum(p.numel() for p in model.parameters()):,} parameters") 
        # 打印全局训练 batch 摘要。
        print(f"Training summary{' (global)' if is_dist() else ''}: {-1*get_world_size()} samples, batch size {int(train_cfg.batch_size*get_world_size()*train_cfg.gradient_accumulation_steps)}{', training on ' + str(get_world_size()) + ' GPUs' if is_dist() else ''}")
        # DDP 下额外打印每 GPU batch size。
        if is_dist():
            # 打印 per-GPU batch。
            print(f"Training summary per GPU: batch size {train_loader.batch_size}")
        # 打印验证摘要。
        print(f"Validation summary{' (global)' if is_dist() else ''}: {-1*get_world_size()} samples, batch size {int(train_cfg.batch_size*get_world_size()*train_cfg.gradient_accumulation_steps)}{', training on ' + str(get_world_size()) + ' GPUs' if is_dist() else ''}")
        # DDP 下额外打印验证 per-GPU batch。
        if is_dist():
            # 打印验证 per-GPU batch。
            print(f"Validation summary per GPU: batch size {val_loader.batch_size}")

    # Define optimizer groups
    # Since we have pretrained vision and language backbones, but a newly initialized modality projection layer, it doesn't make sense to train them with the same learning rate
    # You could opt to fully freeze the backbones and only train the MP layer, but finetuning them with a lower learning rate makes the training as a whole easier
    # optimizer 分组：MP、视觉 backbone、语言 backbone 分别使用不同学习率或冻结。
    param_groups = []
    # 如果 MP 学习率大于 0，则训练模态投影器。
    if train_cfg.lr_mp > 0:
        # 添加 MP 参数组。
        param_groups.append({'params': list(model.MP.parameters()), 'lr': train_cfg.lr_mp})
    # 否则冻结 MP。
    else:
        # 遍历 MP 参数。
        for p in list(model.MP.parameters()):
            # 禁用梯度。
            p.requires_grad = False
    # 如果视觉 backbone 学习率大于 0，则训练视觉编码器。
    if train_cfg.lr_vision_backbone > 0:
        # 添加视觉参数组。
        param_groups.append({'params': list(model.vision_encoder.parameters()), 'lr': train_cfg.lr_vision_backbone})
    # 否则冻结视觉编码器。
    else:
        # 遍历视觉编码器参数。
        for p in list(model.vision_encoder.parameters()):
            # 禁用梯度。
            p.requires_grad = False
    # 如果语言 backbone 学习率大于 0，则训练语言模型。
    if train_cfg.lr_language_backbone > 0:
        # 添加语言参数组。
        param_groups.append({'params': list(model.decoder.parameters()), 'lr': train_cfg.lr_language_backbone})
    # 否则冻结语言模型。
    else:
        # 遍历语言模型参数。
        for p in list(model.decoder.parameters()):
            # 禁用梯度。
            p.requires_grad = False

    # 创建 AdamW 优化器。
    optimizer = optim.AdamW(param_groups)
    # 收集所有需要优化的参数，用于梯度裁剪。
    all_params = [p for group in optimizer.param_groups for p in group['params']]

    # 选择训练设备：优先 CUDA，其次 MPS，最后 CPU。
    device = (
        torch.device("cuda") if torch.cuda.is_available()
        else torch.device("mps") if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else torch.device("cpu")
    )
    # MPS 后端部分算子可能需要 fallback 到 CPU。
    if device.type == "mps":
        # 开启 MPS fallback。
        torch.backends.mps.enable_fallback_to_cpu = True
        # 清理 MPS 缓存。
        torch.mps.empty_cache()

    # 打印当前设备。
    print(f"Using device: {device}")
    # 将模型移动到设备。
    model.to(device)

    # 如果启用 torch.compile，则编译模型。
    if train_cfg.compile:
        # 编译模型以尝试提升性能。
        model = torch.compile(model)
    # DDP 下用 DistributedDataParallel 包装模型。
    if is_dist():
        # 打印包装提示。
        print("Wrapping model for DDP")
        # 包装模型。
        model = wrap_model(model)
        # 打印完成提示。
        print("Model wrapped for DDP")

    # 记录每个 epoch 用时。
    epoch_times = []
    # 当前最佳验证 loss。
    best_val_loss = float('inf')
    # 当前最佳 checkpoint 路径。
    best_model_path = None
    # 记录已经写入 SwanLab 的 lmms-eval step。
    logged_eval_steps = set()
    # optimizer update step 计数。
    global_step = 0
    # epoch 计数。
    epoch = 0

    # Training stats accumulators
    # 训练统计累积器，定期聚合到 SwanLab。
    accumulated_stats = {
        'tokens_per_second': [],
        'data_load_time': [],
        'fw_bw_time': [],
        'post_process_time': [],
        'images_per_sample': [],
    }
    # 主训练循环，直到达到最大 update step。
    while global_step < train_cfg.max_training_steps:
        # epoch 计数加 1。
        epoch += 1
        # 记录 epoch 开始时间。
        epoch_start_time = time.time()
        # 切换训练模式。
        model.train()
        # 累计训练 loss。
        total_train_loss = 0
        # 累计有效 token 数。
        total_tokens_processed = 0
        # 清空优化器梯度。
        optimizer.zero_grad()
        # 记录数据加载开始时间。
        data_load_start = time.time()

        # 打印训练循环开始。
        print("Starting training loop")
        # 遍历 dataloader；synchronized_dataloader_step 会过滤无效 batch 并处理 DDP 同步停止。
        for i, batch in enumerate(synchronized_dataloader_step(iter_train_loader, is_dist())):
            # 判断当前 micro-step 是否到了 optimizer update 的时机。
            is_update_step = (i + 1) % train_cfg.gradient_accumulation_steps == 0
            # 记录当前 batch 起始时间。
            batch_start_time = time.time()
            # images 保持 list 结构，后续 VLM 内部会展平和拼接。
            images = batch["images"]
            # input_ids 移动到训练设备。
            input_ids = batch["input_ids"].to(device)
            # labels 移动到训练设备。
            labels = batch["labels"].to(device)
            # attention_mask 移动到训练设备。
            attention_mask = batch["attention_mask"].to(device)
            # 计算本 batch 数据加载耗时。
            data_load_time = time.time() - data_load_start

            # When using DDP with gradient accumulation,
            # skip gradient synchronization on intermediate steps to save time.
            # Gradients only need to be synced at the end of each accumulation cycle.
            # DDP + 梯度累积时，中间 micro-step 使用 no_sync 减少通信。
            if (is_dist()
                and train_cfg.gradient_accumulation_steps > 1
                and not is_update_step):
                # 中间 micro-step 不同步梯度。
                context = model.no_sync()
            # 单卡或 update step 正常同步/普通上下文。
            else:
                # 空上下文。
                context = contextlib.nullcontext()

            # 记录前向+反向开始时间。
            fw_bw_start = time.time()
            # 使用 autocast 混合精度，CUDA/CPU 用 bf16，MPS 用 fp16。
            autocast_context = torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16 if device.type in ['cuda', 'cpu'] else torch.float16
            )
            # 混合精度上下文。
            with autocast_context:
                # DDP no_sync 或普通上下文。
                with context:
                    # 前向计算 loss。
                    _, loss = model(input_ids, images, attention_mask=attention_mask, targets=labels)

            # 梯度累积时将 loss 均分，保证累计梯度尺度不变。
            if train_cfg.gradient_accumulation_steps > 1:
                # 缩放 loss。
                loss = loss / train_cfg.gradient_accumulation_steps

            # 反向传播。
            loss.backward()

            # 记录前后向耗时。
            fw_bw_time = time.time() - fw_bw_start
            # 记录后处理开始时间。
            post_process_start = time.time()
            # 只有 update step 才执行梯度裁剪、调学习率和 optimizer.step。
            if is_update_step:
                # 如果配置了梯度裁剪。
                if train_cfg.max_grad_norm is not None:
                    # 对所有优化参数裁剪梯度范数。
                    grad_norm = torch.nn.utils.clip_grad_norm_(all_params, max_norm=train_cfg.max_grad_norm)

                # param_group_idx 用于按实际存在的参数组更新学习率。
                param_group_idx = 0
                # 如果 MP 参数组存在，更新其学习率。
                if train_cfg.lr_mp > 0:
                    # 计算当前 step 的 MP 学习率。
                    adj_lr_mp = get_lr(global_step, train_cfg.lr_mp, train_cfg.max_training_steps)
                    # 写入优化器参数组。
                    optimizer.param_groups[param_group_idx]['lr'] = adj_lr_mp
                    # 移动到下一个参数组。
                    param_group_idx += 1

                # 如果视觉参数组存在，更新其学习率。
                if train_cfg.lr_vision_backbone > 0:
                    # 计算当前 step 的视觉学习率。
                    adj_lr_vision_backbone = get_lr(global_step, train_cfg.lr_vision_backbone, train_cfg.max_training_steps)
                    # 写入优化器参数组。
                    optimizer.param_groups[param_group_idx]['lr'] = adj_lr_vision_backbone
                    # 移动到下一个参数组。
                    param_group_idx += 1

                # 如果语言参数组存在，更新其学习率。
                if train_cfg.lr_language_backbone > 0:
                    # 计算当前 step 的语言学习率。
                    adj_lr_language_backbone = get_lr(global_step, train_cfg.lr_language_backbone, train_cfg.max_training_steps)
                    # 写入优化器参数组。
                    optimizer.param_groups[param_group_idx]['lr'] = adj_lr_language_backbone

                # 执行参数更新。
                optimizer.step()
                # 清空梯度，准备下一轮累积。
                optimizer.zero_grad()

            # 取当前 batch loss 数值。
            batch_loss = loss.item()
            # 如果前面缩放过 loss，这里还原成原始 batch loss 便于日志理解。
            if train_cfg.gradient_accumulation_steps > 1:
                # 还原 loss 数值。
                batch_loss = batch_loss * train_cfg.gradient_accumulation_steps
            # 累加训练 loss。
            total_train_loss += batch_loss

            # attention_mask 中 1 的数量就是有效 token 数。
            num_tokens = torch.sum(attention_mask).item() # Sum of attention mask gives number of tokens
            # 累计当前 epoch token 数。
            total_tokens_processed += num_tokens
            # 计算 optimizer 后处理耗时。
            post_process_time = time.time() - post_process_start

            # 统计每个 batch item 中包含多少张图片。
            images_per_sample = [len(image_pack) for image_pack in images]

            # 记录 batch 结束时间。
            batch_end_time = time.time()
            # 计算 batch 总耗时。
            batch_duration = batch_end_time - batch_start_time
            # 估算全局 tokens/s；DDP 下乘 world size。
            tokens_per_second = get_world_size() * num_tokens / batch_duration  # Multiply by world size to get global tokens/s

            # Accumulate training stats
            # 累积吞吐。
            accumulated_stats['tokens_per_second'].append(tokens_per_second)
            # 累积数据加载时间。
            accumulated_stats['data_load_time'].append(data_load_time)
            # 累积前后向时间。
            accumulated_stats['fw_bw_time'].append(fw_bw_time)
            # 累积后处理时间。
            accumulated_stats['post_process_time'].append(post_process_time)
            # 累积样本图片数量。
            accumulated_stats['images_per_sample'].extend(images_per_sample)

            # 按间隔执行验证，只在 optimizer update step 上触发。
            if train_cfg.eval_in_epochs and global_step % train_cfg.eval_interval == 0 and is_update_step:
                # 打印验证开始。
                print("Starting evaluation")
                # 切换 eval 模式。
                model.eval()
                # CUDA 下尝试释放缓存。
                if device == "cuda":
                    # 清理 CUDA cache。
                    torch.cuda.empty_cache()
                # 验证不需要梯度。
                with torch.no_grad():
                    # 验证 loss 累计。
                    total_val_loss = 0
                    # 验证 batch 计数。
                    val_batches = 0
                    # 遍历验证 dataloader。
                    for batch in synchronized_dataloader_step(iter_val_loader, is_dist()):
                        # 只评估有限 batch，控制验证耗时。
                        if val_batches > 64:
                            # 打印已评估 batch 数。
                            print(f"Evaluated {val_batches} batches")
                            # 停止验证循环。
                            break
                        # 取图片列表。
                        images = batch["images"]
                        # input ids 到设备。
                        input_ids = batch["input_ids"].to(device)
                        # labels 到设备。
                        labels = batch["labels"].to(device)
                        # attention mask 到设备。
                        attention_mask = batch["attention_mask"].to(device)

                        # 验证也使用 autocast。
                        with autocast_context:
                            # 前向计算验证 loss。
                            _, loss = model(input_ids, images, attention_mask=attention_mask, targets=labels)

                        # 累加验证 loss。
                        total_val_loss += loss.item()
                        # batch 计数加 1。
                        val_batches += 1

                    # 重置验证迭代器，供下一次验证使用。
                    iter_val_loader = iter(val_loader)
                    # 计算当前 rank 的平均验证 loss。
                    avg_val_loss = total_val_loss / val_batches if val_batches > 0 else 0
                    # DDP 下收集各 rank 平均值再取平均。
                    avg_val_loss = mean(dist_gather(avg_val_loss)) if is_dist() else avg_val_loss

                    # 当前 step checkpoint 路径。
                    checkpoint_path_step = ""
                    # 只有主进程保存 checkpoint 和提交评测任务。
                    if is_master():
                        # Save a checkpoint for this evaluation step
                        # 构造 step checkpoint 目录。
                        checkpoint_path_step = os.path.join(vlm_cfg.vlm_checkpoint_path, run_name, f"step_{global_step}")
                        # DDP 下需要取 module 里的原始模型。
                        save_model = model.module if is_dist() else model # unwrap the model for saving if DDP
                        # 保存模型和配置。
                        save_model.save_pretrained(save_directory=checkpoint_path_step)

                        # 如果启用 lmms-eval，每 2 个 eval_interval 提交一次评测。
                        if train_cfg.use_lmms_eval and global_step % (train_cfg.eval_interval*2) == 0:
                            # Submit evaluation job
                            # 构造 sbatch 命令。
                            cmd = f"sbatch eval.slurm {checkpoint_path_step} {global_step} {run_name} {train_cfg.lmms_eval_limit} {train_cfg.lmms_eval_tasks} {train_cfg.lmms_eval_batch_size}"
                            # 打印提交命令。
                            print(f"Submitting evaluation job: {cmd}")
                            # 提交 slurm 任务。
                            subprocess.run(cmd, shell=True)

                    # 如果当前验证 loss 更好，更新最佳记录。
                    if avg_val_loss < best_val_loss:
                        # 更新最佳验证 loss。
                        best_val_loss = avg_val_loss
                        # 主进程保存最佳模型路径。
                        if is_master():
                            # 记录当前 checkpoint 为最佳模型。
                            best_model_path = checkpoint_path_step

                    # 主进程打印并记录验证结果。
                    if is_master():
                        # 打印 step、验证 loss 和吞吐。
                        print(f"Step: {global_step}, Val Loss: {avg_val_loss:.4f}, Tokens/s: {tokens_per_second:.2f}")
                        # SwanLab 记录验证 loss。
                        if train_cfg.log_swanlab:
                            # 写入 SwanLab。
                            swanlab.log({"val_loss": avg_val_loss}, step=global_step)

                # 验证结束后切回训练模式。
                model.train()

            # Log training stats every N steps (ALL RANKS must participate in collective ops)
            # 每隔 stats_log_interval 聚合训练性能统计；DDP 下所有 rank 都必须参与 collective。
            if global_step % train_cfg.stats_log_interval == 0 and len(accumulated_stats['tokens_per_second']) > 0 and is_update_step:
                # ALL RANKS: Perform collective operations for training stats
                # 保存聚合后的统计值。
                stats = {}
                # 先计算平均值类指标。
                for key in ['tokens_per_second', 'data_load_time', 'fw_bw_time', 'post_process_time', 'images_per_sample']:
                    # DDP 下从所有 rank 收集列表。
                    if is_dist():
                        # 收集每个 rank 的累积列表。
                        all_values = dist_gather(accumulated_stats[key])
                        # 展平成一个列表。
                        all_values_flat = [item for sublist in all_values for item in sublist]  # Flatten list of lists
                        # 计算全局平均。
                        stats[f'avg_{key}'] = mean(all_values_flat)
                    # 单进程直接对本地列表求平均。
                    else:
                        # 计算本地平均。
                        stats[f'avg_{key}'] = mean(accumulated_stats[key])

                # 再计算最大值类指标。
                for key in ['data_load_time', 'fw_bw_time', 'post_process_time', 'images_per_sample']:
                    # DDP 下收集所有 rank。
                    if is_dist():
                        # 收集每个 rank 的列表。
                        all_values = dist_gather(accumulated_stats[key])
                        # 展平。
                        all_values_flat = [item for sublist in all_values for item in sublist]
                        # 取全局最大。
                        stats[f'max_{key}'] = max(all_values_flat)
                    # 单进程直接取本地最大。
                    else:
                        # 取本地最大。
                        stats[f'max_{key}'] = max(accumulated_stats[key])

                # 计算每个样本图片数量的最小值。
                if is_dist():
                    # 收集所有 rank 的图片数量列表。
                    all_images_values = dist_gather(accumulated_stats['images_per_sample'])
                    # 展平。
                    all_images_flat = [item for sublist in all_images_values for item in sublist]
                    # 取全局最小。
                    stats['min_images_per_sample'] = min(all_images_flat)
                # 单进程直接取本地最小。
                else:
                    # 取本地最小。
                    stats['min_images_per_sample'] = min(accumulated_stats['images_per_sample'])

                # MASTER ONLY: Log to SwanLab
                # 只有主进程写 SwanLab。
                if train_cfg.log_swanlab and is_master():
                    # 写入训练统计。
                    swanlab.log({
                        **{f"training_stats/{key}": value for key, value in stats.items()},
                    }, step=global_step)

                    # Check for and log new lmms-eval results
                    # 检查 lmms-eval 任务是否已经写出结果文件。
                    eval_results_dir = os.path.join('eval_results', run_name)
                    # 只有结果目录存在时才扫描。
                    if os.path.exists(eval_results_dir):
                        # 当前 step 记录了多少个结果文件。
                        logged_results_count = 0
                        # 遍历结果目录。
                        for result_file in os.listdir(eval_results_dir):
                            # Match only files like "step_1234.json" (no extra text)
                            # 只匹配 step_数字.json 形式的结果文件。
                            match = re.fullmatch(r"step_(\d+)\.json", result_file)
                            # 不匹配则跳过。
                            if not match:
                                continue  # skip if the filename has extra text like taskname

                            # 尝试读取并写入 SwanLab。
                            try:
                                # 从文件名解析 step。
                                step = int(match.group(1))
                                # 同一个 step 只记录一次。
                                if step not in logged_eval_steps:
                                    # 打开结果 JSON。
                                    with open(os.path.join(eval_results_dir, result_file), 'r') as f:
                                        # 解析评测结果。
                                        eval_data = json.load(f)

                                    # 取结果 metrics。
                                    lmms_results = eval_data.get('results', {})
                                    # 如果有结果，写入 SwanLab。
                                    if lmms_results:
                                        # 指标名前加 lmms_eval/。
                                        metrics = {f"lmms_eval/{key}": value for key, value in lmms_results.items()}
                                        # 额外记录评测对应的训练 step。
                                        metrics["lmms_eval/global_step"] = eval_data['global_step']
                                        # 如果同一训练 step 写多个结果，打印提醒。
                                        if logged_results_count > 0:
                                            # 提示可能重复。
                                            print(f"Logging more than one lmms-eval result for step {global_step}, try to avoid this.")
                                        # 写入 SwanLab；使用评测自己的 global_step 作为 step。
                                        swanlab.log(metrics, step=eval_data['global_step'])
                                        # 结果计数加 1。
                                        logged_results_count += 1
                                        # 打印写入提示。
                                        print(f"Logged lmms-eval results from step {eval_data['global_step']}")

                                    # 标记该 step 已经记录。
                                    logged_eval_steps.add(step)
                            # 文件损坏或字段缺失时跳过。
                            except (ValueError, KeyError, json.JSONDecodeError) as e:
                                # 打印 warning。
                                print(f"Warning: Could not process eval result file {result_file}. Error: {e}")
                                # 继续下一个文件。
                                continue

                # ALL RANKS: Reset accumulators
                # 所有 rank 都重置统计累积器。
                for key in accumulated_stats:
                    # 清空该指标列表。
                    accumulated_stats[key] = []

            # Log batch loss  
            # 每个 update step 记录 batch loss。
            if is_update_step:
                # ALL RANKS: gather loss from all ranks if DDP
                # DDP 下对所有 rank 的 loss 取平均。
                if is_dist():
                    # 计算平均 batch loss。
                    batch_loss_gathered = dist_mean_scalar(batch_loss)
                # 单进程直接使用本地 loss。
                else:
                    # 本地 loss。
                    batch_loss_gathered = batch_loss

                # MASTER ONLY: Log to SwanLab
                # 主进程写 SwanLab。
                if train_cfg.log_swanlab and is_master():
                    # 记录 batch loss 和可选 grad norm。
                    swanlab.log({
                        "batch_loss": batch_loss_gathered,
                        **({"grad_norm": grad_norm} if train_cfg.max_grad_norm is not None else {})
                    }, step=global_step)

            # update step 后增加 global_step。
            if is_update_step:
                # 完成一次 optimizer update。
                global_step += 1
                # 达到最大训练步则退出当前 epoch。
                if global_step >= train_cfg.max_training_steps:
                    # 跳出 batch 循环。
                    break
            # 重置下一轮数据加载计时起点。
            data_load_start = time.time()

        # 当前 epoch 结束后，重建训练迭代器。
        iter_train_loader = iter(train_loader)
        # 计算当前 epoch 平均训练 loss。
        avg_train_loss = total_train_loss / i
        # gather average batch loss from all ranks if DDP
        # DDP 下收集各 rank 平均 loss 后取平均。
        avg_train_loss = mean(dist_gather(avg_train_loss)) if is_dist() else avg_train_loss  

        # 记录 epoch 结束时间。
        epoch_end_time = time.time()
        # 计算 epoch 耗时。
        epoch_duration = epoch_end_time - epoch_start_time
        # 保存 epoch 耗时。
        epoch_times.append(epoch_duration)

        # gather and sum total_tokens_processed across all ranks if DDP
        # DDP 下汇总所有 rank 的 token 数。
        total_tokens_processed = sum(dist_gather(total_tokens_processed)) if is_dist() else total_tokens_processed  
        # 计算 epoch 级吞吐。
        epoch_tokens_per_second = total_tokens_processed / epoch_duration

        # 主进程记录 epoch 级指标。
        if is_master():
            # SwanLab 记录 epoch loss、耗时和吞吐。
            if train_cfg.log_swanlab:
                # 写入 SwanLab。
                swanlab.log({"epoch_loss": avg_train_loss,
                         "epoch_duration": epoch_duration,
                         "epoch_tokens_per_second": epoch_tokens_per_second})

            # 打印 epoch 总结。
            print(f"Epoch: {epoch}, Step: {global_step}/{train_cfg.max_training_steps}, Train Loss: {avg_train_loss:.4f} | Time: {epoch_duration:.2f}s | T/s: {epoch_tokens_per_second:.2f}")

    # Summary Statistics
    # 训练完成后由主进程做总结和可选推送 Hub。
    if is_master():
        # 平均 epoch 耗时。
        avg_epoch_time = sum(epoch_times) / len(epoch_times)
        # 总训练耗时。
        total_training_time = sum(epoch_times)
        # 全局有效 batch size。
        batch_size = int(train_cfg.batch_size*get_world_size()*train_cfg.gradient_accumulation_steps)
        # 估算总处理样本数。
        total_samples_processed = batch_size * global_step
        # 平均每样本耗时。
        avg_time_per_sample = total_training_time / total_samples_processed
        # 打印平均 epoch 时间。
        print(f"Average time per epoch: {avg_epoch_time:.2f}s")
        # 打印平均样本时间。
        print(f"Average time per sample: {avg_time_per_sample:.4f}s")

        # Push the best model to the hub (Please set your user name in the config!)
        # 如果配置了 Hub 仓库名，并且存在最佳 checkpoint，则推送最佳模型到 Hub。
        if vlm_cfg.hf_repo_name is not None and best_model_path:
            # 打印推送提示。
            print(f"Training complete. Pushing best model from {best_model_path} to Hugging Face Hub...")
            # 从最佳 checkpoint 重新加载模型。
            hf_model = VisionLanguageModel.from_pretrained(best_model_path)
            # 推送到 Hub。
            hf_model.push_to_hub(vlm_cfg.hf_repo_name)

        # 结束 SwanLab run。
        if train_cfg.log_swanlab:
            # 写入最终 summary 指标。
            swanlab.log({
                "summary/avg_epoch_time": avg_epoch_time,
                "summary/avg_time_per_sample": avg_time_per_sample,
            }, step=global_step)
            # 关闭 SwanLab run。
            swanlab.finish()

# 脚本主入口：解析命令行参数、构造配置、初始化 DDP、启动训练。
def main():
    # 声明要修改全局 PG_CPU。
    global PG_CPU
    # 创建命令行参数解析器。
    parser = argparse.ArgumentParser()
    # 模态投影器学习率。
    parser.add_argument('--lr_mp', type=float, help='Learning rate for the mapping network')
    # 视觉 backbone 学习率。
    parser.add_argument('--lr_vision_backbone', type=float, help='Learning rate for the vision backbone')
    # 语言 backbone 学习率。
    parser.add_argument('--lr_language_backbone', type=float, help='Learning rate for the language backbone')
    # VLM checkpoint 路径。
    parser.add_argument('--vlm_checkpoint_path', type=str, help='Path to the VLM checkpoint for loading or saving')
    # 是否使用 torch.compile。
    parser.add_argument('--compile', type=bool, help='Use torch.compile to optimize the model')
    # 是否启用 SwanLab 日志。
    parser.add_argument('--log_swanlab', type=bool, help='Log to SwanLab')
    # SwanLab 项目名。
    parser.add_argument('--swanlab_project', type=str, help='SwanLab project name')
    # SwanLab 工作空间名。
    parser.add_argument('--swanlab_workspace', type=str, help='SwanLab workspace name')
    # 是否从完整 VLM checkpoint 恢复训练。
    parser.add_argument('--resume_from_vlm_checkpoint', type=bool, default=False, help='Resume training from VLM checkpoint specified by vlm_checkpoint_path (or default if not provided)')
    # 显式关闭 SwanLab 的开关。
    parser.add_argument('--no_log_swanlab', action='store_true', help='Do not log to SwanLab')
    # 兼容旧命令：过去用于关闭 wandb，现在同样用于关闭 SwanLab。
    parser.add_argument('--no_log_wandb', action='store_true', help='Deprecated alias of --no_log_swanlab')
    # 覆盖训练数据集路径。
    parser.add_argument('--train_dataset_path', type=str, help='Train dataset path')
    # 覆盖相关性评分阈值。
    parser.add_argument('--relevance_min_rating', type=int, help='Minimum relevance rating of images per sample')
    # 覆盖图文对应评分阈值。
    parser.add_argument('--image_correspondence_min_rating', type=int, help='Minimum image correspondence rating of images per sample')
    # 覆盖视觉依赖评分阈值。
    parser.add_argument('--visual_dependency_min_rating', type=int, help='Minimum visual dependency rating of images per sample')
    # 覆盖格式质量评分阈值。
    parser.add_argument('--formatting_min_rating', type=int, help='Minimum formatting rating of images per sample')

    # 解析命令行参数。
    args = parser.parse_args()

    # 创建默认 VLM 配置。
    vlm_cfg = config.VLMConfig()
    # 创建默认训练配置。
    train_cfg = config.TrainConfig()

    # 如果命令行传入 MP 学习率，则覆盖配置。
    if args.lr_mp is not None:
        # 覆盖 MP 学习率。
        train_cfg.lr_mp = args.lr_mp
    # 如果命令行传入视觉学习率，则覆盖配置。
    if args.lr_vision_backbone is not None:
        # 覆盖视觉 backbone 学习率。
        train_cfg.lr_vision_backbone = args.lr_vision_backbone
    # 如果命令行传入语言学习率，则覆盖配置。
    if args.lr_language_backbone is not None:
        # 覆盖语言 backbone 学习率。
        train_cfg.lr_language_backbone = args.lr_language_backbone
    # 如果命令行传入 checkpoint 路径，则覆盖配置。
    if args.vlm_checkpoint_path is not None:
        # 覆盖 checkpoint 路径。
        vlm_cfg.vlm_checkpoint_path = args.vlm_checkpoint_path
    # 如果传入 compile 参数，则覆盖配置。
    if args.compile is not None:
        # 覆盖 torch.compile 开关。
        train_cfg.compile = args.compile
    # 如果传入 SwanLab 开关，则覆盖配置。
    if args.log_swanlab is not None:
        # 覆盖 SwanLab 日志开关。
        train_cfg.log_swanlab = args.log_swanlab
    # 如果传入 SwanLab 项目名，则覆盖配置。
    if args.swanlab_project is not None:
        # 覆盖 SwanLab 项目名。
        train_cfg.swanlab_project = args.swanlab_project
    # 如果传入 SwanLab 工作空间，则覆盖配置。
    if args.swanlab_workspace is not None:
        # 覆盖 SwanLab 工作空间。
        train_cfg.swanlab_workspace = args.swanlab_workspace
    # 如果显式 no_log_swanlab 或旧的 no_log_wandb，则关闭 SwanLab。
    if args.no_log_swanlab is True or args.no_log_wandb is True:
        # 关闭 SwanLab。
        train_cfg.log_swanlab = False
    # 如果传入数据集路径，则覆盖配置。
    if args.train_dataset_path is not None:
        # 覆盖数据集路径。
        train_cfg.train_dataset_path = args.train_dataset_path
    # 如果传入相关性阈值，则覆盖配置。
    if args.relevance_min_rating is not None:
        # 覆盖相关性阈值。
        train_cfg.relevance_min_rating = args.relevance_min_rating
    # 如果传入图文对应阈值，则覆盖配置。
    if args.image_correspondence_min_rating is not None:
        # 覆盖图文对应阈值。
        train_cfg.image_correspondence_min_rating = args.image_correspondence_min_rating
    # 如果传入视觉依赖阈值，则覆盖配置。
    if args.visual_dependency_min_rating is not None:
        # 覆盖视觉依赖阈值。
        train_cfg.visual_dependency_min_rating = args.visual_dependency_min_rating
    # 如果传入格式阈值，则覆盖配置。
    if args.formatting_min_rating is not None:
        # 覆盖格式质量阈值。
        train_cfg.formatting_min_rating = args.formatting_min_rating

    # 如果要从完整 VLM checkpoint 恢复，并且传入了路径。
    if args.resume_from_vlm_checkpoint and args.vlm_checkpoint_path is not None:
        # 开启恢复训练模式。
        train_cfg.resume_from_vlm_checkpoint = True
        # When resuming a full VLM, we don't need to load individual backbone weights from original sources
        # 恢复完整 VLM 时不再单独加载原始视觉/语言 backbone。
        vlm_cfg.vlm_load_backbone_weights = False

    # torchrun/slurm DDP 会设置 RANK 和 WORLD_SIZE 环境变量。
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        # 初始化 NCCL 分布式进程组。
        init_dist()
        # 创建 CPU gloo 进程组，用于 all_gather_object。
        PG_CPU = dist.new_group(backend="gloo")   # host‑RAM, zero GPU allocations

    # 主进程打印最终配置。
    if is_master():
        # 打印 VLM 配置标题。
        print("--- VLM Config ---")
        # 打印 VLM 配置内容。
        print(vlm_cfg)
        # 打印训练配置标题。
        print("--- Train Config ---")
        # 打印训练配置内容。
        print(train_cfg)

    # 启动训练。
    train(train_cfg, vlm_cfg)

    # DDP 训练结束后销毁进程组。
    if is_dist():
        # 释放分布式资源。
        destroy_dist()

# 直接执行 train.py 时运行 main。
if __name__ == "__main__":
    # 进入训练脚本。
    main()
