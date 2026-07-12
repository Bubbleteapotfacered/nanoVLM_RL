# 导入 PyTorch，用于 tensor 拼接和 stack。
import torch
# 导入 IterableDataset 和 worker 信息获取函数，用于流式数据和多 worker 分片。
from torch.utils.data import IterableDataset, get_worker_info
# 导入 threading，用后台线程预取和 packing 样本。
import threading
# 导入 Queue，用于 producer-consumer 缓冲。
from queue import Queue
# 导入 Iterator 类型标注。
from typing import Iterator
# 导入 itertools，用 islice 做 worker 索引分片。
import itertools
# 导入 random，用于打乱装箱结果。
import random

# 固定 packing 中的随机行为，保证实验更可复现。
random.seed(42)  # Set the random seed to the meaning of life for good luck


# 将变长 VQA 样本打包为固定长度序列的 IterableDataset。
class ConstantLengthDataset(IterableDataset):
    # 初始化定长 packing 数据集。
    def __init__(
        # 当前实例。
        self,
        # 底层 VQADataset。
        dataset,
        # 是否在数据耗尽后重新开始迭代。
        infinite: bool = False,
        # 单个原始样本最大 token 长度。
        max_sample_length: int = 1024,
        # 打包后每条序列的目标长度。
        seq_length: int = 1024,
        # 每轮 producer 缓冲约多少条序列的 token 量。
        num_of_sequences: int = 1024,
        # producer 到 consumer 的队列大小。
        queue_size: int = 2,
        # 单个原始样本最多允许多少张图。
        max_images_per_example: int = 4,
        # 单个 packed 序列最多允许多少张图。
        max_images_per_knapsack: int = 18,
    ):
        # 保存底层 dataset。
        self.dataset = dataset
        # 保存单样本最大长度。
        self.max_sample_length = max_sample_length
        # 保存 packed 序列长度。
        self.seq_length = seq_length
        # producer 每次尽量收集的 token 总量。
        self.max_length = seq_length * num_of_sequences
        # 记录 epoch，仅 infinite=True 时会递增。
        self.epoch = 0  # only advanced when infinite=True
        # 保存是否无限迭代。
        self.infinite = infinite
        # 队列大小至少为 1。
        self.queue_size = max(queue_size, 1)
        # 保存单样本图片数量限制。
        self.max_images_per_example = max_images_per_example
        # 保存单个 packed 序列图片数量限制。
        self.max_images_per_knapsack = max_images_per_knapsack
        # sentinel 对象用于通知 consumer：producer 已结束。
        self._sentinel = object()
        # 估算平均样本长度，用于 __len__ 近似计算。
        self._average_length_per_sample = (
            # 图像 token 数加上 cauldron 数据集平均文本 token 数。
            self.dataset.mp_image_token_length + 198
        )  # 198 is the average tokens for the cauldron dataset

    # 返回 packed dataset 的估算长度。
    def __len__(self):
        # 原始样本数 * 平均长度 / packed 序列长度。
        return int(
            len(self.dataset) * self._average_length_per_sample / self.seq_length
        )

    # 创建迭代器，启动后台 producer，把 packed 样本从队列中 yield 出来。
    def __iter__(self) -> Iterator[dict]:
        """
        Returns an iterator over the dataset that yields fixed-length sequences for training.

        The iterator uses a producer-consumer pattern with a background thread to efficiently
        pre-fetch and buffer samples. The producer thread continuously reads from the base
        dataset and fills a queue, while the main thread consumes from the queue.

        The dataset is automatically sharded across workers when using num_workers > 1.

        Returns:
            Iterator[dict]: An iterator that yields training samples with the following structure:
                - input_ids: Tensor of token ids of shape (seq_length,)
                - labels: Tensor of labels of shape (seq_length,)
                - attention_mask: Tensor of attention mask of shape (seq_length,)
                - images: List of processed image tensors
        """
        # 获取当前 DataLoader worker 信息。
        worker_info = get_worker_info()
        # 当前 worker id；单 worker/主进程时为 0。
        worker_id = worker_info.id if worker_info else 0
        # worker 总数；单 worker/主进程时为 1。
        num_workers = worker_info.num_workers if worker_info else 1

        # 创建底层 dataset 的迭代器，并按 worker 分片。
        def make_base_iterator():
            """Return a (sharded) iterator over the underlying dataset."""
            # 如果底层 dataset 没有 __len__，说明它可能已经是 iterable/streaming dataset。
            if not hasattr(self.dataset.dataset, "__len__"):
                # 对 iterable dataset，直接使用它自己的 worker 迭代逻辑。
                return self.dataset.iter_for_worker()  # with iterable datasets, each worker gets different shards

            # map-style dataset：先构造全部索引。
            all_indices = range(len(self.dataset))

            # Shard the *indices* first, before any data is fetched.
            # 多 worker 时按 worker_id 间隔切分索引。
            if num_workers > 1:
                # worker 0 取 0, num_workers, 2*num_workers...；worker 1 类推。
                worker_indices = itertools.islice(
                    all_indices, worker_id, None, num_workers
                )
            # 单 worker 时使用全部索引。
            else:
                # 不切分。
                worker_indices = all_indices

            # Create an iterator that only calls __getitem__ for the assigned indices.
            # 延迟按分配到的索引取样本。
            def sharded_item_iterator():
                # 遍历当前 worker 分到的索引。
                for idx in worker_indices:
                    # 取并处理样本。
                    yield self.dataset[idx]

            # 返回当前 worker 的样本迭代器。
            return sharded_item_iterator()

        # 创建 producer-consumer 队列。
        queue: Queue = Queue(maxsize=self.queue_size)

        # 创建后台 producer 线程，负责读取原始样本并打包。
        producer = threading.Thread(
            # producer 目标函数和参数。
            target=self._producer, args=(make_base_iterator, queue), daemon=True
        )
        # 启动后台线程。
        producer.start()

        # consumer 主循环，从队列中取 packed batch。
        while True:
            # 取一个 producer 放入的 packed_group 或 sentinel。
            batch_of_batches = queue.get()
            # sentinel 表示 producer 结束。
            if batch_of_batches is self._sentinel:
                # 停止迭代。
                break
            # packed_group 中可能有多条 packed 序列。
            for batch in batch_of_batches:
                # 逐条 yield 给 DataLoader。
                yield batch

    # producer 后台线程：读取样本、过滤、装箱、打包并放入队列。
    def _producer(
        # 当前实例。
        self,
        # 一个零参数函数，每次调用返回新的底层迭代器。
        make_iterator,  # a zero-arg lambda that returns a fresh (possibly sharded) iterator
        # 输出队列。
        queue: Queue,
    ):
        """Runs in a separate daemon thread and keeps `queue` full."""
        # 创建底层样本迭代器。
        iterator = make_iterator()
        # 控制外层循环是否继续。
        more_examples = True

        # 只要还有数据就持续生产 packed 样本。
        while more_examples:
            # ------------- 1) pull raw samples until we have enough -------- #
            # buffer 保存待装箱的样本，buffer_len 保存 token 总长度。
            buffer, buffer_len = [], 0
            # 持续拉取原始样本，直到达到本轮目标 token 量。
            while buffer_len < self.max_length:
                # 尝试取下一个样本。
                try:
                    # 从底层迭代器获取已处理的 VQA 样本。
                    sample = next(iterator)
                # 如果底层数据耗尽。
                except StopIteration:
                    # infinite=True 时重新创建 iterator。
                    if self.infinite:
                        # 重置迭代器。
                        iterator = make_iterator()
                        # epoch 计数加 1。
                        self.epoch += 1
                        # 打印重启提示。
                        print(f"Epoch {self.epoch} finished, restarting iterator")
                        # 继续取样本。
                        continue
                    # 非无限模式下停止外层生产。
                    else:
                        # 标记没有更多样本。
                        more_examples = False
                        # 跳出收集循环。
                        break

                # dataset 可能因为评分过滤返回 None。
                if sample is None:  # Ratings filtered out the sample
                    # 跳过无效样本。
                    continue

                # 过长样本不参与 packing。
                if len(sample["input_ids"]) >= self.max_sample_length:
                    # skip overly long samples
                    continue
                # 图片过多的样本容易导致显存过高，直接跳过。
                if len(sample["images"]) > self.max_images_per_example:
                    # skip samples that exceed the image constraint
                    continue

                # 在样本末尾加一个 pad token 作为样本间分隔。
                sample["input_ids"] = torch.cat(
                    [
                        # 原始 input ids。
                        sample["input_ids"],
                        # 分隔 token。
                        torch.tensor([self.dataset.tokenizer.pad_token_id]),
                    ]
                )
                # attention_mask 末尾补 0，让分隔 pad 不参与注意力。
                sample["attention_mask"] = torch.cat(
                    [sample["attention_mask"], torch.tensor([0])]
                )
                # labels 末尾补 -100，让分隔位置不参与 loss。
                sample["labels"] = torch.cat([sample["labels"], torch.tensor([-100])])

                # 将样本加入 buffer。
                buffer.append(sample)
                # 累加 token 长度。
                buffer_len += len(sample["input_ids"])

            # 如果没有收集到任何样本，说明数据耗尽。
            if not buffer:
                # nothing left and not infinite
                break

            # ------------- 2) run greedy knapsack & pack groups ------------ #
            # 使用贪心装箱算法，把样本分到多个长度不超过 seq_length 的组里。
            groups = self._balanced_greedy_knapsack(
                # 待装箱样本。
                buffer,
                # 每个箱子的最大 token 长度。
                self.seq_length,
                # 多创建少量空箱子，降低装箱过满和顺序偏差。
                delta=5,
                # 同时限制每个箱子的图片数量。
                max_images_per_knapsack=self.max_images_per_knapsack,
            )

            # 保存本轮打包出的样本。
            packed_group = []
            # 遍历每个装箱组。
            for g in groups:
                # 将该组中的多个样本拼成一个 packed 序列。
                packed = self._pack_one_group(g, buffer, self.seq_length)
                # 转成训练样本 dict。
                packed_group.append({
                    # packed input_ids。
                    "input_ids":      packed[0],
                    # packed labels。
                    "labels":         packed[1],
                    # packed attention mask。
                    "attention_mask": packed[2],
                    # packed 图片列表。
                    "images":         packed[3],
                })

            # 如果本轮有 packed 样本，把它们放入队列。
            if packed_group:
                # 交给 consumer。
                queue.put(packed_group)

        # finished -> unblock consumer
        # producer 结束时放入 sentinel，通知 consumer 停止。
        queue.put(self._sentinel)

    # 贪心装箱：把多个样本分配到若干 knapsack 中，尽量接近 seq_length 且满足图片数量限制。
    def _balanced_greedy_knapsack(
        # 当前实例。
        self,
        # 待打包样本列表。
        buffer,
        # 单个 packed 序列最大长度。
        L,
        # 额外创建的箱子数。
        delta=0,
        # 单个箱子的最大图片数量。
        max_images_per_knapsack=None
    ):
        # Extract lengths and image counts from buffer
        # 计算每个样本 token 长度。
        lengths = [len(x["input_ids"]) for x in buffer]
        # 计算每个样本图片数量。
        image_counts = [len(x["images"]) for x in buffer]

        # keep the position while sorting
        # 按样本长度从大到小排序，同时保留原始索引。
        items = sorted(
            enumerate(zip(lengths, image_counts)), key=lambda x: x[1][0], reverse=True
        )

        # 根据总长度估算最少需要多少个箱子，再加 delta 留余量。
        min_knapsacks = (sum(lengths) + L - 1) // L + delta
        # 每个箱子当前 token 装载量。
        knapsack_load = [0] * min_knapsacks
        # 每个箱子当前图片数量。
        knapsack_image_counts = [0] * min_knapsacks
        # 每个箱子里放的样本索引。
        knapsack_groups = [[] for _ in range(min_knapsacks)]

        # 逐个放置样本，长样本优先。
        for idx, (item_len, item_image_count) in items:
            # Find a suitable knapsack that satisfies both length and image count constraints
            # 记录当前样本要放入的箱子。
            suitable_knapsack = None

            # First try to find a knapsack that can fit both constraints
            # 按当前装载量从小到大尝试箱子，尽量平衡。
            for ks_id in sorted(
                range(len(knapsack_load)), key=knapsack_load.__getitem__
            ):
                # 检查 token 长度是否放得下。
                length_fits = knapsack_load[ks_id] + item_len <= L
                # 检查图片数量是否放得下。
                image_fits = (
                    max_images_per_knapsack is None
                    or knapsack_image_counts[ks_id] + item_image_count
                    <= max_images_per_knapsack
                )

                # 两个限制都满足时选择该箱子。
                if length_fits and image_fits:
                    # 记录箱子 id。
                    suitable_knapsack = ks_id
                    # 停止继续寻找。
                    break

            # If no existing knapsack can fit, create a new one
            # 如果现有箱子都放不下，就新建一个箱子。
            if suitable_knapsack is None:
                # 新箱子的 id 是当前箱子数。
                suitable_knapsack = len(knapsack_load)
                # 新箱子初始 token 装载量为 0。
                knapsack_load.append(0)
                # 新箱子初始图片数量为 0。
                knapsack_image_counts.append(0)
                # 新箱子的样本列表为空。
                knapsack_groups.append([])

            # 将当前样本索引放入选中的箱子。
            knapsack_groups[suitable_knapsack].append(idx)
            # 更新箱子 token 装载量。
            knapsack_load[suitable_knapsack] += item_len
            # 更新箱子图片数量。
            knapsack_image_counts[suitable_knapsack] += item_image_count

        # remove the completely empty bags that the +delta heuristic created
        # 打乱箱子顺序，避免装箱排序带来的训练顺序偏差。
        random.shuffle(knapsack_groups)  # Knapsacks are semi-ordered after packing, thanks Luis for noticing!
        # 移除 delta 创建但未使用的空箱子。
        return [g for g in knapsack_groups if g]

    # 将一个装箱组中的多个样本真正拼接成一条 packed 序列。
    def _pack_one_group(self, group_indices, batch, max_len):
        # 分别收集 input ids、labels、attention mask 和 images。
        ids, lbl, am, ims = [], [], [], []

        # 按组内索引依次拼接样本。
        for i in group_indices:
            # 拼接 token ids。
            ids.extend(batch[i]["input_ids"])
            # 拼接 labels。
            lbl.extend(batch[i]["labels"])
            # 拼接 attention mask。
            am.extend(batch[i]["attention_mask"])
            # 合并图片列表。
            ims.extend(batch[i]["images"])

        # safety: assert we never overflow
        # 安全检查：装箱算法应保证长度不超过 max_len。
        if len(ids) > max_len:
            # 如果溢出，说明装箱逻辑有 bug。
            raise ValueError(f"Packed length {len(ids)} > max_len {max_len}")

        # 将 token 相关列表 stack 成 tensor，图片继续保留 list。
        return torch.stack(ids), torch.stack(lbl), torch.stack(am), ims
