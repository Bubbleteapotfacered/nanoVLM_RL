<div align="center">

# 基于 nanoVLM 的多模态视觉语言模型推理评测与 RL 对齐实践

基于 Hugging Face [nanoVLM](https://github.com/huggingface/nanoVLM) 扩展的轻量级 VLM 实践项目，覆盖模型结构理解、本地推理、MMStar 自动化评测，以及 GSPO + DAPO-style 多模态强化学习优化。

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-VLM-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="MMStar" src="https://img.shields.io/badge/MMStar-Evaluation-4B8BBE?style=flat-square">
  <img alt="RL" src="https://img.shields.io/badge/RL-GSPO%20%2B%20DAPO--style-7B61FF?style=flat-square">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green?style=flat-square">
</p>

</div>

---

## 项目简介

原始 nanoVLM 提供了一个简洁的 PyTorch VLM 实现。本仓库在其基础上进行扩展，重点围绕以下方向展开：

| 模块 | 内容 |
|---|---|
| 推理验证 | 跑通 `lusxvr/nanoVLM-460M-8k` 本地 CUDA 图像问答生成 |
| 自动化评测 | 接入 `lmms-eval`，完成 MMStar 全量 1500 样本评测 |
| RL 优化 | 新增 `rl_mmstar/`，实现 GSPO + DAPO-style 多模态 RL 流程 |
| 策略约束 | 引入 reference-policy log-prob regularization，缓解 RL 后策略漂移 |
| 数据构建 | 从 ScienceQA-IMG、AI2D、ChartQA 构建 1500 条公开 VQA 训练集 |

## 模型结构

```text
Image
  -> SigLIP2 Vision Encoder
  -> Pixel Shuffle Modality Projector
  -> SmolLM2 Decoder
  -> LM Head
  -> Text Response
```

默认推理模型为 `lusxvr/nanoVLM-460M-8k`，大致参数组成如下：

| 组件 | 说明 | 参数量 |
|---|---|---:|
| SmolLM2 Decoder | `HuggingFaceTB/SmolLM2-360M-Instruct` | 约 360M |
| SigLIP2 vision tower | `google/siglip2-base-patch16-512` 中的 `vision_model.*` | 约 86M |
| Pixel Shuffle Projector | 视觉特征到 LLM hidden size 的投影层 | 约 11.8M |

> 注意：`google/siglip2-base-patch16-512` 在 Hugging Face 上是完整 SigLIP2 checkpoint，但 nanoVLM 实际只加载其中的视觉塔。

## 主要结果

### MMStar 原始评测

原始 `nanoVLM-460M-8k` 在 MMStar 全量 1500 样本上的结果：

| Metric | Score |
|---|---:|
| average | 36.04% |
| coarse perception | 56.58% |
| fine-grained perception | 30.65% |
| instance reasoning | 41.00% |
| logical reasoning | 36.22% |
| math | 24.99% |
| science & technology | 26.80% |

### RL 分项提升

在新增 RL 流程中，使用 1500 条公开 VQA 样本进行 GSPO + DAPO-style 强化学习实验。部分 MMStar 分项在不同 RL 配置下取得提升：

| Metric | Before | After |
|---|---:|---:|
| instance reasoning | 41.00% | 44.64% |
| logical reasoning | 36.22% | 38.45% |
| fine-grained perception | 30.65% | 32.75% |
| coarse perception | 56.58% | 57.05% |

这些提升来自不同 RL 配置下的分项最优结果。实验同时表明，公开 VQA 子集与 MMStar 的数学/科学技术分布仍存在差异，整体 average 未超过原始模型；引入 reference regularization 后可显著缓解无约束 RL 带来的分布漂移。

## RL 训练集

本项目没有使用 nanoVLM 原始大规模训练数据，而是重新构建轻量级公开 VQA 强化学习训练集。

| 数据集 | 数量 | 任务方向 |
|---|---:|---|
| ScienceQA-IMG | 400 | 科学问答、多模态选择题 |
| AI2D | 500 | 科学图示理解、diagram reasoning |
| ChartQA | 600 | 图表理解、数值/短答案推理 |
| Total | 1500 | VQA RL training set |

统一后的 JSONL 格式：

```json
{
  "id": "ai2d-000002",
  "source": "lmms-lab/ai2d",
  "image_path": "/path/to/image.png",
  "question": "question + options",
  "answer": "B",
  "task_type": "multi_choice",
  "category": "science & technology",
  "subcategory": "diagram understanding"
}
```

## RL 方法

本项目采用 **GSPO 为主、DAPO-style dynamic sampling 为辅** 的训练方案。

| 设计 | 作用 |
|---|---|
| GSPO-style sequence-level objective | 用整条 response 的平均 log-prob 构造 ratio，更贴合 VQA 的答案级 reward |
| DAPO-style dynamic sampling | 同一 prompt 下若 reward 无方差，则跳过该 group，减少无效更新 |
| Rule-based reward | 根据选择题/短答案正确性自动计算 reward |
| Reference-policy log-prob regularization | 用冻结 reference model 约束 policy 偏移 |
| Multi-GPU policy/ref split | policy model 和 reference model 可放在不同 GPU |
| `group_micro_size` | 在显存受限时实现逻辑大 group 的分块训练 |

reference regularization 的实现是对同一条 response 计算：

```text
loss += beta * (policy_mean_logp - reference_mean_logp)^2
```

它不是严格 token-level KL，而是轻量级的 reference-policy log-prob regularization，用于约束 RL 后的策略漂移。

## Reward 设计

| 任务类型 | 规则 |
|---|---|
| 选择题答对 | `+1.0` |
| 选择题答错 | `0.0` |
| 无法解析 A/B/C/D | `-0.25` |
| 短答案匹配 | `+1.0` |
| 短答案错误 | `0.0` |
| 过长回答 | 额外长度惩罚 |

数值答案允许小范围误差：

```text
abs(pred - gold) <= max(1e-3, abs(gold) * 1e-3)
```

## 快速开始

<details>
<summary>1. 本地推理</summary>

```bash
python generate.py \
  --image assets/image.png \
  --prompt "What is this?" \
  --generations 1 \
  --max_new_tokens 80
```

</details>

<details>
<summary>2. MMStar 评测</summary>

```bash
python evaluation.py \
  --model lusxvr/nanoVLM-460M-8k \
  --tasks mmstar \
  --batch_size 8 \
  --device cuda
```

</details>

<details>
<summary>3. 导出公开 VQA 子集</summary>

```bash
python rl_mmstar/export_public_vqa_subset.py \
  --output rl_mmstar/public_vqa_rl_1500.jsonl \
  --image_dir rl_mmstar/public_vqa_images_1500 \
  --scienceqa_samples 400 \
  --ai2d_samples 500 \
  --chartqa_samples 600 \
  --overwrite
```

</details>

<details>
<summary>4. 检查重复与图片完整性</summary>

```bash
python rl_mmstar/check_public_vqa_duplicates.py \
  rl_mmstar/public_vqa_rl_1500.jsonl
```

</details>

<details>
<summary>5. 运行 GSPO + DAPO-style RL</summary>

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

</details>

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

## 仓库说明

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
