# 导入 PyTorch，用于 padding 和 stack。
import torch


# 基础 collator：把 dataset 返回的样本列表整理成 batch。
class BaseCollator(object):
    # 初始化时保存 tokenizer，后续 padding 需要 pad_token_id。
    def __init__(self, tokenizer):
        # 保存 tokenizer。
        self.tokenizer = tokenizer

    # 对 batch 内的 input_ids、labels、attention_mask 做左 padding。
    def _pad_batch(self, batch, max_length):
        # 将 input_ids 左侧 pad 到 max_length，pad 值为 tokenizer.pad_token_id。
        batch["input_ids"] = [torch.nn.functional.pad(ids, (max_length - len(ids), 0), value=self.tokenizer.pad_token_id) for ids in batch["input_ids"]]
        # 将 labels 左侧 pad 到 max_length，基础类默认用 pad_token_id。
        batch["labels"]    = [torch.nn.functional.pad(labels, (max_length - len(labels), 0), value=self.tokenizer.pad_token_id) for labels in batch["labels"]]
        # 将 attention_mask 左侧 pad 到 max_length，pad 位置为 0。
        batch["attention_mask"] = [torch.nn.functional.pad(attention_mask, (max_length - len(attention_mask), 0), value=0) for attention_mask in batch["attention_mask"]]

    # 通用 batch 准备逻辑：过滤空样本、可选过滤过长样本、padding、stack。
    def prepare_batch(self, batch, max_length=None):
        # 1) Handle empty
        # 如果 DataLoader 传入空 batch，返回统一结构的空 batch。
        if not batch:
            # 空 batch 用空列表占位，后续 data_utils 会过滤。
            return {"input_ids": [], "labels": [], "attention_mask": [], "images": []}

        # 2) Drop None rows
        # 丢弃 dataset 返回的 None 样本，例如评分过滤后没有有效对话。
        batch = [s for s in batch if s is not None]
        # 如果过滤后没有样本，返回空 batch。
        if not batch:
            # 空 batch 用统一结构表示。
            return {"input_ids": [], "labels": [], "attention_mask": [], "images": []}

        # batch is a list of dicts, each containing "input_ids", "attention_mask", "labels", "images"
        # let's convert it to a dict of lists of tensors
        # 将 list[dict] 转成 dict[list]，方便逐字段处理。
        batch = {k: [item[k] for item in batch] for k in batch[0]}

        # 如果指定了最大长度，先丢弃超过长度限制的样本。
        if max_length is not None:
            # 保留长度不超过 max_length 的样本。
            batch = self._discard_samples_that_are_too_long(batch, max_length)

        # 如果所有样本都因过长被丢弃，直接返回空 batch。
        if len(batch["input_ids"]) == 0:
            # 返回空结构。
            return batch

        # Pad samples to max length
        # 如果外部指定 max_length，就 pad 到固定长度。
        if max_length is not None:
            # 使用固定最大长度。
            max_len = max_length
        # 否则 pad 到当前 batch 中最长样本长度。
        else:
            # 计算当前 batch 最大 token 长度。
            max_len = max(map(len, batch["input_ids"]))
        # 执行 padding；字典是可变对象，函数内部会直接修改 batch。
        self._pad_batch(batch, max_len) #  dictionaries in Python are mutable and passed by reference

        # 将文本相关字段 stack 成 tensor，images 保持列表，因为每个样本图片数可能不同。
        return {
            # [B, T] token ids。
            "input_ids": torch.stack(batch["input_ids"]),
            # [B, T] attention mask。
            "attention_mask": torch.stack(batch["attention_mask"]),
            # 图片列表不 stack，留给 VLM 内部展平和拼接。
            "images": batch["images"],
            # [B, T] labels。
            "labels": torch.stack(batch["labels"]),
        }

    # 丢弃长度超过 max_length 的样本。
    def _discard_samples_that_are_too_long(self, batch, max_length):
        # 同步过滤 input_ids、labels、attention_mask、images，保证字段对齐。
        filtered = [
            # 保留四元组，避免单独过滤某个字段造成错位。
            (ids, label, attn, img)
            # 同时遍历所有字段。
            for ids, label, attn, img in zip(batch["input_ids"], batch["labels"], batch["attention_mask"], batch["images"])
            # 只保留 token 长度不超过上限的样本。
            if len(ids) <= max_length
        ]
        # 如果没有任何样本保留，返回空 batch。
        if not filtered:
            # 统一空 batch 结构。
            return {"input_ids": [], "labels": [], "attention_mask": [], "images": []}
        # 将过滤后的四元组拆回四个字段。
        batch_token_ids, batch_labels, batch_attentions, batch_images = zip(*filtered)
        # 返回 dict[list] 结构。
        return {"input_ids": list(batch_token_ids), "labels": list(batch_labels), "attention_mask": list(batch_attentions), "images": list(batch_images)}


# VQA 任务专用 collator。
class VQACollator(BaseCollator):  # Visual Question Answering Collator
    # 保存最大长度，并初始化父类 tokenizer。
    def __init__(self, tokenizer, max_length):
        # 训练中固定 pad 到 lm_max_length。
        self.max_length = max_length
        # 调用父类初始化 tokenizer。
        super().__init__(tokenizer)

    # 重写 padding：labels 的 pad 值必须是 -100，才能被 cross entropy 忽略。
    def _pad_batch(self, batch, max_length):  # Reimplementing to use -100 as the pad value for labels, so that it's ignored by the loss
        # input_ids 仍然用 tokenizer.pad_token_id 左 padding。
        batch["input_ids"] = [torch.nn.functional.pad(ids, (max_length - len(ids), 0), value=self.tokenizer.pad_token_id) for ids in batch["input_ids"]]
        # labels 用 -100 左 padding，训练 loss 会忽略这些位置。
        batch["labels"]    = [torch.nn.functional.pad(labels, (max_length - len(labels), 0), value=-100) for labels in batch["labels"]]
        # attention_mask 的 padding 位置为 0。
        batch["attention_mask"] = [torch.nn.functional.pad(attention_mask, (max_length - len(attention_mask), 0), value=0) for attention_mask in batch["attention_mask"]]

    # DataLoader 会调用 collator 对象本身。
    def __call__(self, batch):
        # 使用固定最大长度准备 batch。
        batch = self.prepare_batch(batch, max_length=self.max_length)
        # 返回整理后的 batch。
        return batch
