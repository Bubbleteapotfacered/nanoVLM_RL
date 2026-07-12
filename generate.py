# 导入 argparse，用于解析命令行参数。
import argparse
# 导入 PyTorch，用于设备选择、tensor 构造和显存统计。
import torch
# 导入 PIL Image，用于读取输入图片。
from PIL import Image

# 固定 CPU 随机种子，让采样结果更可复现。
torch.manual_seed(0)
# 如果有 CUDA，也固定所有 GPU 随机种子。
if torch.cuda.is_available():
    # 固定 CUDA 随机种子。
    torch.cuda.manual_seed_all(0)

# 导入完整 VLM 模型类。
from models.vision_language_model import VisionLanguageModel
# 导入 tokenizer、图像 processor 和图像占位字符串生成函数。
from data.processors import get_tokenizer, get_image_processor, get_image_string



# 解析生成脚本的命令行参数。
def parse_args():
    # 创建参数解析器。
    parser = argparse.ArgumentParser(
        description="Generate text from an image with nanoVLM")
    # 本地 checkpoint 路径；如果为空，则从 HF Hub 加载。
    parser.add_argument(
        "--checkpoint", type=str, default="/home/hwj/workspace/Project/Data/hf_cache/hub/models--lusxvr--nanoVLM-460M-8k/snapshots/1a7d00d767c475e05598fd1e421311680d7b6475",
        help="Path to a local checkpoint (directory or safetensors/pth). If omitted, we pull from HF."
    )
    # 默认 Hugging Face 模型仓库。
    parser.add_argument(
        "--hf_model", type=str, default="lusxvr/nanoVLM-460M-8k",
        help="HuggingFace repo ID to download from incase --checkpoint isnt set."
    )
    # 输入图片路径。
    parser.add_argument("--image", type=str, default="assets/image.png",
                        help="Path to input image")
    # 文本问题或提示词。
    parser.add_argument("--prompt", type=str, default="What is this?",
                        help="Text prompt to feed the model")
    # 生成几次输出。
    parser.add_argument("--generations", type=int, default=5,
                        help="Num. of outputs to generate")
    # 每次最多生成多少新 token。
    parser.add_argument("--max_new_tokens", type=int, default=300,
                        help="Maximum number of tokens per output")
    # 是否打印 CUDA 显存使用情况。
    parser.add_argument("--measure_vram", action="store_true",
                        help="Measure and display VRAM usage during model loading and generation")
    # 返回解析后的参数对象。
    return parser.parse_args()


# 生成脚本主入口。
def main():
    # 读取命令行参数。
    args = parse_args()

    # 优先使用 CUDA。
    if torch.cuda.is_available():
        # CUDA GPU 设备。
        device = torch.device("cuda")
    # 其次尝试 Apple MPS。
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # Apple Silicon MPS 设备。
        device = torch.device("mps")
    # 否则使用 CPU。
    else:
        # CPU 设备。
        device = torch.device("cpu")
    # 打印当前设备。
    print(f"Using device: {device}")

    # 如果用户传了本地 checkpoint，优先加载本地；否则加载 HF 模型。
    source = args.checkpoint if args.checkpoint else args.hf_model
    # 打印模型来源。
    print(f"Loading weights from: {source}")

    # 如果需要测显存，先重置峰值统计。
    if args.measure_vram and torch.cuda.is_available():
        # 清空 CUDA peak memory 记录。
        torch.cuda.reset_peak_memory_stats(device)

    # 从本地目录或 HF Hub 加载完整 VLM，并移动到目标设备。
    model = VisionLanguageModel.from_pretrained(source).to(device)
    # 切换到 eval 模式，关闭 dropout 等训练行为。
    model.eval()

    # 加载完成后打印模型占用显存。
    if args.measure_vram and torch.cuda.is_available():
        # 等待 CUDA 操作完成，保证统计准确。
        torch.cuda.synchronize()
        # 当前已分配显存字节数。
        model_vram_bytes = torch.cuda.memory_allocated(device)
        # 转成 MB。
        model_vram_mb = model_vram_bytes / (1024 ** 2)
        # 打印模型加载后的显存。
        print(f"VRAM used after loading model: {model_vram_mb:.2f} MB")

    # Get tokenizer and image processor from model config if not provided
    # 根据模型配置构造 tokenizer，确保特殊 token 和训练时一致。
    tokenizer = get_tokenizer(model.cfg.lm_tokenizer, model.cfg.vlm_extra_tokens, model.cfg.lm_chat_template)
    # 默认不强制放大到 max side。
    resize_to_max_side_len = False
    # 如果 checkpoint 配置中保存了 resize 策略，则使用 checkpoint 的配置。
    if hasattr(model.cfg, "resize_to_max_side_len"):
        # 读取配置值。
        resize_to_max_side_len = model.cfg.resize_to_max_side_len
    # 根据模型配置构造图像处理 pipeline。
    image_processor = get_image_processor(model.cfg.max_img_size, model.cfg.vit_img_size, resize_to_max_side_len)

    # 打开输入图片并转成 RGB。
    img = Image.open(args.image).convert("RGB")
    # 图像预处理，得到图像 patch tensor 和切分网格。
    processed_image, splitted_image_ratio = image_processor(img)
    # 如果 tokenizer 没有 global image token，但 processor 生成了 global patch，则移除 global patch。
    if not hasattr(tokenizer, "global_image_token") and splitted_image_ratio[0]*splitted_image_ratio[1] == len(processed_image) - 1:
        # If the tokenizer doesn't have a global image token, but the processor generated it, remove it
        # 去掉第一个 global patch，只保留网格 patch。
        processed_image = processed_image[1:]

    # 根据切分网格构造 prompt 前缀中的图像占位 token 字符串。
    image_string = get_image_string(tokenizer, [splitted_image_ratio], model.cfg.mp_image_token_length)

    # 构造单轮 user message，把图像占位字符串拼在用户问题前。
    messages = [{"role": "user", "content": image_string + args.prompt}]
    # 应用 chat template；不同 transformers/tokenizers 版本可能返回 Tensor、BatchEncoding 或 Encoding。
    encoded_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    # 从 BatchEncoding 中取出真正的 input_ids tensor。
    tokens = encoded_prompt["input_ids"] if "input_ids" in encoded_prompt else encoded_prompt
    # 如果 tokenizer 返回裸 Encoding，则使用其中的 token id。
    if hasattr(tokens, "ids"):
        tokens = tokens.ids
    # 兜底：如果还不是 tensor，就显式转成 long tensor。
    if not isinstance(tokens, torch.Tensor):
        tokens = torch.tensor(tokens, dtype=torch.long)
    # VisionLanguageModel.generate 期望 input_ids 是 [B, T]。
    if tokens.dim() == 1:
        tokens = tokens.unsqueeze(0)
    # 移动 token 到目标设备。
    tokens = tokens.to(device)

    # 如果 tokenizer 返回了 attention_mask，也一起传入 generate。
    attention_mask = encoded_prompt.get("attention_mask") if hasattr(encoded_prompt, "get") else None
    if attention_mask is not None:
        if not isinstance(attention_mask, torch.Tensor):
            attention_mask = torch.tensor(attention_mask, dtype=torch.long)
        if attention_mask.dim() == 1:
            attention_mask = attention_mask.unsqueeze(0)
        attention_mask = attention_mask.to(device)
    # 图像 tensor 移动到目标设备。
    img_t = processed_image.to(device)

    # 打印输入和输出标题。
    print("\nInput:\n ", args.prompt, "\n\nOutput:")
    # 重复生成指定次数。
    for i in range(args.generations):
        # 调用 VLM 生成新 token；返回的是不含 prompt 的 generated ids。
        gen = model.generate(tokens, img_t, attention_mask=attention_mask, max_new_tokens=args.max_new_tokens)
        # 将生成 token 解码成文本，并跳过特殊 token。
        out = tokenizer.batch_decode(gen, skip_special_tokens=True)[0]

        # 如果测显存，打印当前轮生成后的峰值和当前显存。
        if args.measure_vram and torch.cuda.is_available():
            # 等待 CUDA 操作完成，保证统计准确。
            torch.cuda.synchronize()
            # 峰值显存字节数。
            peak_vram_bytes = torch.cuda.max_memory_allocated(device)
            # 峰值显存 MB。
            peak_vram_mb = peak_vram_bytes / (1024 ** 2)
            # 当前显存字节数。
            current_vram_bytes = torch.cuda.memory_allocated(device)
            # 当前显存 MB。
            current_vram_mb = current_vram_bytes / (1024 ** 2)
            # 打印当前生成结果。
            print(f"  >> Generation {i+1}: {out}")
            # 打印显存统计。
            print(f"     VRAM - Peak: {peak_vram_mb:.2f} MB, Current: {current_vram_mb:.2f} MB")
        # 不测显存时，只打印生成文本。
        else:
            # 打印当前生成结果。
            print(f"  >> Generation {i+1}: {out}")


# 当脚本被直接执行时运行 main。
if __name__ == "__main__":
    # 启动生成流程。
    main()
