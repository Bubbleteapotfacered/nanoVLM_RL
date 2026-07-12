# 导入 PyTorch，用于构造 tensor 和 label mask。
import torch
# 导入 PIL Image 类型，用于判断数据集图片格式。
from PIL import Image
# 导入 Dataset 基类。
from torch.utils.data import Dataset
# 导入图像占位 token 字符串生成函数。
from data.processors import get_image_string
# 导入 logging，用于记录数据异常但不中断整个训练。
import logging


# 数据集基类，封装图像处理、消息构造和 loss mask 构造逻辑。
class BaseDataset(Dataset):
    # 初始化基础数据集包装器。
    def __init__(self, dataset, tokenizer, image_processor, mp_image_token_length, relevance_min_rating=1, image_correspondence_min_rating=1, visual_dependency_min_rating=1, formatting_min_rating=1):
        # 原始 Hugging Face dataset 或 iterable dataset。
        self.dataset = dataset
        # tokenizer，包含 chat template 和 VLM 特殊 token。
        self.tokenizer = tokenizer
        # 图像处理 pipeline。
        self.image_processor = image_processor
        # 每个图像 patch 对应多少个 <|image|> token。
        self.mp_image_token_length = mp_image_token_length
        # 文本/图像相关性评分下限。
        self.relevance_min_rating = relevance_min_rating
        # 图文对应评分下限。
        self.image_correspondence_min_rating = image_correspondence_min_rating
        # 回答是否依赖视觉信息的评分下限。
        self.visual_dependency_min_rating = visual_dependency_min_rating
        # 数据格式质量评分下限。
        self.formatting_min_rating = formatting_min_rating
        # assistant 内容前缀 token 长度，用于只给 assistant 正文位置打 loss mask。
        self.prefix_len = self._get_prefix_len()

    # 返回底层 dataset 长度。
    def __len__(self):
        # 直接委托给原始 dataset。
        return len(self.dataset)

    # 计算 assistant 消息模板中正文开始前有多少 token。
    def _get_prefix_len(self):
        # 用一个不太可能出现在模板其他位置的字符串定位正文。
        random_string_5_letters = "xzyvd"
        # 将一条 assistant 消息套入 chat template，但不 tokenize。
        random_string_chat_templated = self.tokenizer.apply_chat_template([{"role": "assistant", "content": random_string_5_letters}], tokenize=False, add_special_tokens=False)
        # 找到正文字符串在模板化文本中的起始字符位置。
        random_string_location = random_string_chat_templated.find(random_string_5_letters)
        # 对正文前缀 tokenize，得到 assistant 正文前的 token 数。
        return len(self.tokenizer.encode(random_string_chat_templated[:random_string_location]))

    # 从原始样本中构造 user/assistant messages，并在第一条 user 前插入图像占位字符串。
    def _get_messages(self, item, splitted_image_counts):
        # 初始化消息列表。
        messages = []
        # 遍历样本中的每一组 user/assistant 文本。
        for index, text in enumerate(item['texts']):
            # 评分字段可能缺失或格式异常，所以用 try 包住。
            try:
                # 如果相关性评分低于阈值，跳过该轮对话。
                if item.get('relevance_ratings') is not None and item['relevance_ratings'][index] is not None and item['relevance_ratings'][index] < self.relevance_min_rating:
                    # 跳过当前 text。
                    continue
                # 如果图文对应评分低于阈值，跳过该轮对话。
                if item.get('image_correspondence_ratings') is not None and item['image_correspondence_ratings'][index] is not None and item['image_correspondence_ratings'][index] < self.image_correspondence_min_rating:
                    # 跳过当前 text。
                    continue
                # 如果视觉依赖评分低于阈值，跳过该轮对话。
                if item.get('visual_dependency_ratings') is not None and item['visual_dependency_ratings'][index] is not None and item['visual_dependency_ratings'][index] < self.visual_dependency_min_rating:
                    # 跳过当前 text。
                    continue
                # 如果格式评分低于阈值，跳过该轮对话。
                if item.get('formatting_ratings') is not None and item['formatting_ratings'][index] is not None and item['formatting_ratings'][index] < self.formatting_min_rating:
                    # 跳过当前 text。
                    continue
            # 如果评分字段读取异常，只记录 warning，不让整个训练中断。
            except Exception as e:
                # 打印问题样本和索引，方便后续清洗数据。
                logging.warning(f"Error processing item: {item}, index: {index}: {e}")

            # 添加 user 消息。
            messages.append({"role": "user", "content": text['user']})
            # 添加 assistant 消息。
            messages.append({"role": "assistant", "content": text['assistant']})

        # 如果所有对话轮都被过滤，返回空消息。
        if len(messages) == 0:
            # 上层会把该样本视为 None。
            return messages

        # Safety check to ensure no image tokens are present in the text before adding them.
        # 防止原始文本里已经含有 image token，导致和自动插入的图像 token 对不上。
        for msg in messages:
            # 如果消息正文中出现 image token。
            if self.tokenizer.image_token in msg["content"]:
                # 记录 warning。
                logging.warning(f"Found and removed an image token in the {msg['role']} text before adding the image string.")
                # 移除原文中的 image token。
                msg["content"] = msg["content"].replace(self.tokenizer.image_token, "")

        # 如果当前样本有图像切分信息，就构造图像占位字符串。
        if len(splitted_image_counts) > 0:
            # 根据图像网格和 mp_image_token_length 生成 image token 串。
            image_string = get_image_string(self.tokenizer, splitted_image_counts, self.mp_image_token_length)
            # 把图像占位字符串放到第一条 user 消息最前面。
            messages[0]["content"] = image_string + messages[0]["content"]

        # 返回符合 chat template 输入格式的 messages。
        return messages

    # 处理一组 PIL 图片，返回处理后的图像 tensor 列表和每张图的切分网格。
    def _process_images(self, images):
        # 保存每张图经过 processor 后的 tensor。
        processed_images = []
        # 保存每张图的 (n_h, n_w) 网格。
        splitted_image_counts = []
        # 遍历输入图片。
        for image in images:
            # 只接受 PIL Image。
            if isinstance(image, Image.Image):
                # 如果不是 RGB，先转成 RGB。
                if image.mode != 'RGB':
                    # 转换通道格式。
                    image = image.convert('RGB')
                # 图像 processor 返回 patch tensor 和网格信息。
                processed_image, splitted_image_count = self.image_processor(image)
                # 如果 tokenizer 不支持 global image token，但 processor 生成了 global patch，就去掉 global patch。
                if not hasattr(self.tokenizer, "global_image_token") and splitted_image_count[0]*splitted_image_count[1] == len(processed_image) - 1:
                    # If the tokenizer doesn't have a global image token, but the processor generated it, remove it
                    # 第 0 个 patch 是 global patch。
                    processed_image = processed_image[1:]
                # 保存处理后的图像 tensor。
                processed_images.append(processed_image)
                # 保存切分网格。
                splitted_image_counts.append(splitted_image_count)
            # 非 PIL 图片直接报错。
            else:
                # 提示当前无法处理的图片对象。
                raise ValueError(f"Error processing image: {image}")
        # 返回图像 tensor 列表和网格列表。
        return processed_images, splitted_image_counts

    # 将 messages tokenize，并构造哪些位置参与 loss 的布尔 mask。
    def _prepare_inputs_and_loss_mask(self, messages):
        # 对完整多轮对话应用 chat template，返回 input_ids 和 attention_mask。
        conv_ids = self.tokenizer.apply_chat_template(
            # user/assistant 消息列表。
            messages,
            # 直接 tokenize。
            tokenize=True,
            # 不额外添加 tokenizer 默认特殊 token，避免和 chat template 重复。
            add_special_tokens=False,
            # 返回 dict，包含 input_ids 和 attention_mask。
            return_dict=True,
        )
        # 初始化 loss mask，默认所有位置不参与 loss。
        mask = [0] * len(conv_ids["input_ids"])

        # Locate each assistant turn and flip its mask to 1
        # cursor 记录当前消息段在完整 token 序列中的起点。
        cursor = 0
        # 逐条消息单独套模板，以估算它在完整序列中的 token 范围。
        for msg in messages:
            # 单条消息 tokenize。
            segment_ids = self.tokenizer.apply_chat_template(
                [msg], tokenize=True, add_special_tokens=False
            )
            # 当前消息段 token 长度。
            seg_len = len(segment_ids)

            # 只有 assistant 回复正文参与 loss。
            if msg["role"] == "assistant":
                # assistant 正文开始位置，跳过 role/template 前缀。
                start = cursor + self.prefix_len
                # assistant 当前消息结束位置。
                end   = cursor + seg_len
                # 将 assistant 正文 token 位置标成 1。
                mask[start:end] = [1] * (end - start)  # attend to these tokens

            # 移动 cursor 到下一条消息段起点。
            cursor += seg_len

        # 返回 input ids、布尔 loss mask 和 attention mask。
        return torch.tensor(conv_ids["input_ids"]), torch.tensor(mask).to(torch.bool), torch.tensor(conv_ids["attention_mask"])


# VQA 数据集：把原始图文问答样本转成模型训练样本。
class VQADataset(BaseDataset):  # Visual Question Answering Dataset
    # iterable dataset worker 的迭代入口。
    def iter_for_worker(self):  # with iterable datasets, each worker gets different shards
        # 遍历底层 iterable dataset。
        for data in self.dataset:
            # 逐条处理原始样本。
            yield self._process_data(data)

    # map-style dataset 的索引入口。
    def __getitem__(self, idx):
        # 从底层 dataset 取原始样本。
        item = self.dataset[idx]
        # 返回处理后的样本。
        return self._process_data(item)

    # 将单条原始 item 转换为 images/input_ids/attention_mask/labels。
    def _process_data(self, item):
        # Handle images (should be a list)
        # 如果样本没有图片，使用空列表。
        if item['images'] is None:
            # 无图样本。
            images_data = []
        # 样本有图片。
        else:
            # 读取图片字段。
            images_data = item['images']
            # 如果只有单张图且不是 list，包装成 list。
            if not isinstance(images_data, list):
                # 统一成 list 便于后续遍历。
                images_data = [images_data]

        # 初始化处理后图片列表。
        processed_images = []
        # 初始化切分网格列表。
        splitted_image_counts = []
        # 只有有图时才执行图像处理。
        if images_data: # Only process if there are images
            # 处理图片并得到每张图的网格信息。
            processed_images, splitted_image_counts = self._process_images(images_data)

        # 根据文本和图像网格构造 messages。
        messages = self._get_messages(item, splitted_image_counts)

        # 如果没有有效 messages，返回 None，collator 会过滤。
        if len(messages) == 0:
            # 该样本不参与训练。
            return None

        # 对 messages tokenize，并得到 assistant loss mask。
        input_ids, mask, attention_mask = self._prepare_inputs_and_loss_mask(messages)
        # 根据 loss mask 构造 causal LM labels。
        labels = self._get_labels(input_ids, mask)

        # 返回训练所需字段。
        return {
            # 图像 patch tensor 列表。
            "images": processed_images,
            # 文本 token ids。
            "input_ids": input_ids,
            # attention mask。
            "attention_mask": attention_mask,
            # causal LM labels，非 assistant 位置为 -100。
            "labels": labels,
        }

    # 根据 input_ids 和 assistant mask 构造 labels。
    def _get_labels(self, input_ids, mask):
        # 非 assistant 位置填 -100，assistant 位置保留 token id。
        labels = input_ids.clone().masked_fill(~mask, -100)
        # causal LM 预测下一个 token，因此 label 左移一位。
        labels = labels.roll(-1) # Shift labels for causal LM
        # 最后一个 token 没有下一个 token 作为目标，因此忽略。
        labels[-1] = -100 # Last token has no target

        # 返回 labels。
        return labels
