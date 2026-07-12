# 面向 MMStar 的 nanoVLM 强化学习模块

本目录是独立新增的 RL 模块，刻意不修改原项目已有代码：

```text
models/
data/
train.py
evaluation.py
```

该模块只复用 nanoVLM 的模型、tokenizer 和图像处理能力，用新的训练脚本实现面向 MMStar 的小数据 RL 优化。

## 目标

当前 nanoVLM-460M-8k 在 MMStar 全量评测上的结果为：

```text
average                 36.04%
coarse perception       56.58%
fine-grained perception 30.65%
instance reasoning      41.00%
logical reasoning       36.22%
math                    24.99%
science & technology    26.80%
```

瓶颈主要集中在：

```text
1. math
2. science & technology
3. fine-grained perception
4. logical reasoning
```

因此本模块不使用大规模通用 VQA 数据，而是构造一个小规模 MMStar 瓶颈类别数据集，通过可验证奖励对模型做针对性强化学习。

## 推荐算法

主算法建议使用 **GSPO**。

原因：

```text
MMStar 是多选题任务
奖励来自最终答案是否正确
reward 是整条回答级别的 sequence-level reward
```

GSPO 使用序列级 likelihood ratio 和序列级 clipping，比 token-level ratio 更贴合这种短回答、多选题、可验证奖励场景。

同时借鉴 **DAPO 的动态采样思想**：

```text
对同一个问题采样 K 个回答
计算每个回答的正确/错误 reward
如果 K 个回答全对或全错，就跳过该样本
只保留 reward 有差异的样本做更新
```

这样可以避免把计算浪费在没有学习信号的样本上，更适合小数据 RL。

整体流程：

```text
MMStar 瓶颈类别样本
  ↓
每个 prompt 采样 K 个回答
  ↓
根据答案字母计算规则奖励
  ↓
组内 reward 标准化得到 advantage
  ↓
GSPO 序列级 clipped objective
  ↓
可选 DAPO dynamic sampling / clip-higher
```

## 文件说明

```text
mmstar_bottleneck_report.md
  当前 MMStar 结果的瓶颈分析，以及建议优先优化的类别。

config.py
  RL 训练配置 dataclass。

rewards.py
  多选题答案抽取和规则奖励函数。

policy_utils.py
  nanoVLM 的 prompt 构造、图像处理、生成结果解码和 response log-prob 计算工具。

export_mmstar_subset.py
  从 Hugging Face MMStar 数据集中导出小规模瓶颈类别 JSONL 数据。

train_rl.py
  独立 GSPO / DAPO 风格强化学习训练脚本。
```

## 数据格式

RL 训练脚本读取 JSONL，每一行是一条样本：

```json
{
  "id": "mmstar-0001",
  "image_path": "/abs/path/to/image.jpg",
  "question": "Question text with options A/B/C/D",
  "answer": "C",
  "category": "math",
  "subcategory": "geometry"
}
```

字段含义：

```text
image_path:
图片本地路径。

question:
包含问题和 A/B/C/D 选项的文本。

answer:
标准答案字母。

category:
MMStar 一级类别，例如 math、science & technology。

subcategory:
MMStar 二级类别，例如 geometry、object counting。
```

## 导出小规模瓶颈数据集

示例：导出 256 条样本。

```bash
python rl_mmstar/export_mmstar_subset.py \
  --output rl_mmstar/mmstar_bottleneck_256.jsonl \
  --image_dir rl_mmstar/mmstar_images \
  --max_samples 256
```

默认采样比例：

```text
math                    35%
science & technology    30%
fine-grained perception 25%
logical reasoning       10%
```

这样可以让训练数据更集中在当前模型的弱项上。

## 运行 RL smoke test

先用很小步数确认链路能跑通：

```bash
python rl_mmstar/train_rl.py \
  --model_path /path/to/nanoVLM-460M-8k \
  --data_path rl_mmstar/mmstar_bottleneck_256.jsonl \
  --output_dir checkpoints/mmstar_gspo_smoke \
  --algorithm gspo \
  --max_steps 10 \
  --group_size 4 \
  --batch_size 1
```

推荐先使用：

```text
algorithm = gspo
group_size = 4
batch_size = 1
max_steps = 10
```

如果 smoke test 正常，再逐步增加：

```text
max_steps
group_size
数据量
```

## 正式小规模实验建议

第一轮可以采用：

```text
数据量: 256 - 1024 条瓶颈类别样本
group_size: 4 或 8
batch_size: 1
视觉编码器: 冻结
训练模块: projector + decoder
学习率: projector 略大，decoder 较小
```

推荐命令：

```bash
python rl_mmstar/train_rl.py \
  --model_path /path/to/nanoVLM-460M-8k \
  --data_path rl_mmstar/mmstar_bottleneck_1024.jsonl \
  --output_dir checkpoints/mmstar_gspo_1024 \
  --algorithm gspo \
  --max_steps 500 \
  --group_size 4 \
  --batch_size 1 \
  --lr_projector 1e-5 \
  --lr_decoder 5e-6
```

如果想尝试 DAPO 风格 clip-higher：

```bash
python rl_mmstar/train_rl.py \
  --model_path /path/to/nanoVLM-460M-8k \
  --data_path rl_mmstar/mmstar_bottleneck_1024.jsonl \
  --output_dir checkpoints/mmstar_dapo_1024 \
  --algorithm dapo \
  --max_steps 500 \
  --group_size 4 \
  --batch_size 1
```

## 奖励函数

当前使用规则奖励：

```text
回答字母正确       reward = 1.0
回答字母错误       reward = 0.0
无法解析答案       reward = -0.25
回答过长           额外长度惩罚
```

为什么要惩罚无法解析和过长回答：

```text
MMStar 是多选题
评测最终关注 A/B/C/D
过长开放式回答容易导致答案抽取失败
```

因此 RL 会鼓励模型输出更稳定、更可解析的选项答案。

## 注意事项

1. 本模块是独立实验代码，不影响原始 nanoVLM 训练流程。
2. 第一轮不要训练视觉编码器，先冻结 vision encoder，只训练 projector 和 decoder。
3. RL 后建议重新跑完整 MMStar，看 average 和瓶颈类别是否提升。
4. 如果 average 提升但 coarse perception 明显下降，说明模型可能过拟合瓶颈子集，需要降低学习率或混入少量强项类别样本。
5. 如果 reward 长期没有方差，说明采样太确定，可以适当提高 temperature 或 group_size。

