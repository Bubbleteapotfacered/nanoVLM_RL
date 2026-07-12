# 基于 nanoVLM 的多模态视觉语言模型推理评测与 RL 对齐实践

本项目基于 Hugging Face 开源项目 [nanoVLM](https://github.com/huggingface/nanoVLM) 进行扩展，围绕轻量级多模态视觉语言模型的模型结构、推理链路、自动化评测和强化学习优化展开实践。

原始 nanoVLM 提供了一个简洁的 PyTorch VLM 实现。本仓库在此基础上重点补充：

- 本地推理与 MMStar 评测流程验证
- 基于 `lmms-eval` 的多模态 benchmark 接入
- 面向 VQA 任务的 GSPO + DAPO-style RL 优化模块
- reference-policy log-prob regularization，用于约束 RL 后的策略偏移
- 小规模公开 VQA 数据构建、reward 设计、训练与复测脚本

## 项目概览

当前使用的主要模型结构：

```text
SigLIP2 Vision Encoder
  -> Pixel Shuffle Modality Projector
  -> SmolLM2 Decoder
  -> LM Head
```

默认推理模型为 `lusxvr/nanoVLM-460M-8k`，大致由以下模块组成：

```text
SmolLM2-360M-Instruct Decoder      约 360M
SigLIP2 Base vision tower          约 86M
Pixel Shuffle Modality Projector   约 11.8M
```

其中 `google/siglip2-base-patch16-512` 在 Hugging Face 上是完整 SigLIP2 checkpoint，但 nanoVLM 实际只加载其中的 `vision_model.*` 作为视觉编码器。

## 本项目工作

### 1. 推理链路

完成 nanoVLM-460M-8k 的本地 CUDA 推理验证，支持图像问答与开放式多模态生成。

```bash
python generate.py \
  --image assets/image.png \
  --prompt "What is this?" \
  --generations 1 \
  --max_new_tokens 80
```

### 2. MMStar 自动化评测

接入 `lmms-eval`，完成 MMStar 全量 1500 样本评测。原始 nanoVLM-460M-8k 结果：

```text
average                  36.04%
coarse perception        56.58%
fine-grained perception  30.65%
instance reasoning       41.00%
logical reasoning        36.22%
math                     24.99%
science & technology     26.80%
```

示例命令：

```bash
python evaluation.py \
  --model lusxvr/nanoVLM-460M-8k \
  --tasks mmstar \
  --batch_size 8 \
  --device cuda
```

### 3. 多模态 RL 优化

新增 `rl_mmstar/` 独立模块，不修改原始 nanoVLM 主训练流程。RL 流程主要包括：

- 构建公开 VQA 强化学习训练集
- 对同一 prompt 采样多个 responses
- 基于规则 reward 计算组内 advantage
- 使用 GSPO-style sequence-level clipped objective 更新模型
- 借鉴 DAPO-style dynamic sampling，跳过无 reward 方差的 group
- 使用 reference-policy log-prob regularization 约束策略偏移
- 支持 policy model 与 reference model 分别放置在不同 GPU
- 支持 `group_micro_size`，在显存受限时实现逻辑大 group 训练

训练集配比：

```text
ScienceQA-IMG  400
AI2D           500
ChartQA        600
Total          1500
```

RL 后在 MMStar 分项上观察到部分能力提升：

```text
instance reasoning       41.00% -> 44.64%
logical reasoning        36.22% -> 38.45%
fine-grained perception  30.65% -> 32.75%
coarse perception        56.58% -> 57.05%
```

这些提升来自不同 RL 配置下的分项最优结果。实验同时表明，小规模公开 VQA 数据与 MMStar 的数学/科学技术分布仍存在差异，整体 average 未超过原始模型；引入 reference regularization 后可显著缓解无约束 RL 带来的分布漂移。

## RL 使用方式

导出公开 VQA 子集：

```bash
python rl_mmstar/export_public_vqa_subset.py \
  --output rl_mmstar/public_vqa_rl_1500.jsonl \
  --image_dir rl_mmstar/public_vqa_images_1500 \
  --scienceqa_samples 400 \
  --ai2d_samples 500 \
  --chartqa_samples 600 \
  --overwrite
```

检查重复与图片完整性：

```bash
python rl_mmstar/check_public_vqa_duplicates.py \
  rl_mmstar/public_vqa_rl_1500.jsonl
```

评估原始模型在该 VQA 子集上的表现：

```bash
python rl_mmstar/evaluate_public_vqa.py \
  --model_path lusxvr/nanoVLM-460M-8k \
  --data_path rl_mmstar/public_vqa_rl_1500.jsonl \
  --output_path rl_mmstar/public_vqa_rl_1500_baseline_preds.jsonl \
  --device cuda \
  --max_new_tokens 64 \
  --greedy
```

运行 GSPO + DAPO-style RL：

```bash
CUDA_VISIBLE_DEVICES=0,1 python rl_mmstar/train_rl.py \
  --model_path lusxvr/nanoVLM-460M-8k \
  --ref_model_path lusxvr/nanoVLM-460M-8k \
  --data_path rl_mmstar/public_vqa_rl_1500.jsonl \
  --output_dir checkpoints_rl/public_vqa_gspo_1500_kl008_short \
  --device cuda:0 \
  --ref_device cuda:1 \
  --algorithm gspo \
  --max_steps 500 \
  --batch_size 1 \
  --group_size 4 \
  --max_new_tokens 24 \
  --temperature 1.0 \
  --top_k 50 \
  --top_p 0.98 \
  --lr_projector 3e-6 \
  --lr_decoder 2e-7 \
  --kl_beta 0.08 \
  --save_every 250
```

## Reward 设计

选择题样本：

```text
答对              +1.0
答错               0.0
无法解析 A/B/C/D  -0.25
回答过长          额外长度惩罚
```

短答案样本：

```text
文本/数值匹配      +1.0
匹配失败            0.0
回答过长           额外长度惩罚
```

数值答案支持小范围误差：

```text
abs(pred - gold) <= max(1e-3, abs(gold) * 1e-3)
```

## 目录结构

```text
models/              nanoVLM 模型结构
data/                图像处理、VQA 数据集与 collator
eval/                benchmark 辅助脚本
rl_mmstar/           新增 RL 优化模块
generate.py          本地推理脚本
evaluation.py        lmms-eval 评测入口
train.py             原始 nanoVLM 训练脚本
```

## 注意事项

本仓库不包含以下本地实验产物：

```text
checkpoints_rl/
rl_mmstar/public_vqa_images_*/
rl_mmstar/public_vqa_rl_*.jsonl
rl_mmstar/*_preds.jsonl
rl_mmstar/mmstar_after_*.txt
lmm-eval/
```

如需运行 `lmms-eval`，请单独安装官方仓库：

```bash
pip install -e /path/to/lmms-eval
```

## 致谢

本项目基于以下开源项目：

- [huggingface/nanoVLM](https://github.com/huggingface/nanoVLM)
- [lmms-lab/lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval)

原始 nanoVLM citation：

```bibtex
@misc{wiedmann2025nanovlm,
  author = {Luis Wiedmann and Aritra Roy Gosthipaty and Andrés Marafioti},
  title = {nanoVLM},
  year = {2025},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/huggingface/nanoVLM}}
}
```
