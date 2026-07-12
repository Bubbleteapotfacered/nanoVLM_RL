# 导入 PyTorch，用于创建 DDP 同步用 tensor。
import torch
# 导入 torch.distributed，用于多进程训练同步。
import torch.distributed as dist
# 导入 Iterator 类型，用于判断 train_loader 是否已经是迭代器。
from collections.abc import Iterator


# 判断一个 batch 是否适合进入训练/验证循环。
def _is_batch_valid(batch):
    """
    Check if a batch is valid for training/evaluation.
    A valid batch must have input_ids and at least one image.
    """
    # 空对象无效。
    if not batch:
        # 返回无效。
        return False
    # The collator can return a batch with empty lists
    # collator 可能返回空列表结构，此时不能送进模型。
    if len(batch['input_ids']) == 0:
        # 返回无效。
        return False

    # 没有 images 字段内容也无效。
    if len(batch['images']) == 0:
        # 返回无效。
        return False

    # `images` is a list of lists of tensors. Check that at least one image is not None.
    # images 是 list of list，展平后检查是否真的有图片 tensor。
    if len([img for sublist in batch['images'] for img in sublist]) == 0:
        # During training, not having images creates gradients computed without all model parameters.
        # This creates deadlocks in DDP.
        # DDP 下无图样本可能导致某些参数没有梯度，从而造成同步死锁。
        return False

    # 通过所有检查，batch 有效。
    return True


# 生成一个安全的数据迭代器；单卡过滤无效 batch，DDP 下还同步各 rank 的停止条件。
def synchronized_dataloader_step(train_loader, is_dist):
    """
    Create a synchronized iterator that handles uneven data distribution in DDP.
    All ranks will stop when the first rank runs out of data.
    This happens because when packing a presharded dataset, a rank might have less groups than the others.
    It also handles cases where a collator returns an empty/invalid batch on some ranks,
    by ensuring all ranks skip the invalid batch and attempt to fetch a new one.
    """
    # 单卡/非分布式时不需要进程间同步。
    if not is_dist:
        # For single GPU, we don't need synchronization, just filter invalid batches.
        # 逐个读取 batch。
        for batch in train_loader:
            # 只产出有效 batch。
            if _is_batch_valid(batch):
                # yield 给训练循环。
                yield batch
        # 数据耗尽后结束生成器。
        return

    # For DDP, we need synchronization.
    # 如果传入的已经是 iterator，直接使用。
    if isinstance(train_loader, Iterator):
        # 保存现有 iterator。
        train_iter = train_loader
    # 否则创建一个新的 iterator。
    else:
        # 从 DataLoader 创建迭代器。
        train_iter = iter(train_loader)

    # DDP 训练循环会一直尝试取 batch，直到任一 rank 数据耗尽。
    while True:
        # 当前 rank 是否拿到有效 batch。
        is_valid = False
        # 尝试从本 rank 的 dataloader 中取下一个有效 batch。
        try:
            # 如果取到无效 batch，就继续取。
            while not is_valid:
                # 读取下一个 batch。
                batch = next(train_iter)
                # 检查 batch 是否有效。
                is_valid = _is_batch_valid(batch)
            # 当前 rank 有数据，用 1 表示。
            has_data = torch.tensor(1, device=torch.cuda.current_device())
        # 当前 rank 数据耗尽。
        except StopIteration:
            # 没有 batch 可产出。
            batch = None
            # 当前 rank 无数据，用 0 表示。
            has_data = torch.tensor(0, device=torch.cuda.current_device())

        # We synchronize across all ranks. If any rank is out of data, all ranks stop.
        # 对所有 rank 的 has_data 取 MIN；只要一个 rank 是 0，所有 rank 都会得到 0。
        dist.all_reduce(has_data, op=dist.ReduceOp.MIN)

        # 如果任一 rank 没数据，所有 rank 同时停止。
        if has_data.item() == 0:
            # At least one rank is out of data. All ranks should stop.
            # 跳出 while 循环。
            break
        # 所有 rank 都有有效 batch，产出当前 batch。
        yield batch
    # 显式返回 None，表示迭代结束。
    return None
