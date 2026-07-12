# MMStar 瓶颈分析报告

结果来源：`MMstar-results.txt`

本报告用于分析当前 nanoVLM-460M-8k 在 MMStar 上的分项表现，并据此设计后续 RL 优化目标。

## 1. 当前完整评测结果

| 类别 | 分数 |
|---|---:|
| average | 0.3604 |
| coarse perception | 0.5658 |
| fine-grained perception | 0.3065 |
| instance reasoning | 0.4100 |
| logical reasoning | 0.3622 |
| math | 0.2499 |
| science & technology | 0.2680 |

整体 average score 为：

```text
36.04%
```

## 2. 主要瓶颈类别

按照分数从低到高排序，当前模型最弱的类别是：

```text
1. math                    24.99%
2. science & technology    26.80%
3. fine-grained perception 30.65%
4. logical reasoning       36.22%
```

其中：

```text
math
science & technology
fine-grained perception
```

是最明显的短板。

相比之下：

```text
coarse perception = 56.58%
```

已经明显高于其他类别，说明模型对大场景、整体语义、风格质量等粗粒度视觉信息的识别能力相对较好。

因此，后续 RL 不应平均采样所有类别，而应该把训练样本集中在低分瓶颈类别上。

## 3. 类别能力解读

### coarse perception

当前得分：

```text
56.58%
```

该类别表现最好，说明模型对以下任务相对可靠：

```text
场景主题识别
图像情绪判断
风格与质量感知
整体图像语义理解
```

这部分不是 RL 优先优化对象。

### fine-grained perception

当前得分：

```text
30.65%
```

该类别分数较低，说明模型在细粒度视觉感知上仍有明显不足，例如：

```text
目标识别
目标计数
空间定位
局部属性判断
```

这类问题通常依赖局部图像细节，因此适合结合 global/local patch 输入机制进行针对性优化。

### instance reasoning

当前得分：

```text
41.00%
```

该类别中等偏低，说明模型具备一定实例级推理能力，但在跨实例关系、属性比较等问题上仍有提升空间。

这部分可以作为第二阶段补充优化类别。

### logical reasoning

当前得分：

```text
36.22%
```

该类别接近 overall average，但仍偏低。  
说明模型在图文条件下的逻辑推断、常识判断、图表/序列推理上存在一定短板。

### math

当前得分：

```text
24.99%
```

这是最弱类别。

该类别通常涉及：

```text
几何关系
数量比较
数学常识
视觉条件下的计算
```

这类任务对模型的视觉解析、结构理解和语言推理都有要求，因此是 RL 的首要优化目标。

### science & technology

当前得分：

```text
26.80%
```

这是第二弱类别。

该类别通常涉及：

```text
物理、化学、生物常识
电子、机械、能源相关知识
地理、地球科学、农业相关知识
```

分数低说明模型对视觉信息和专业知识的结合能力不足，适合通过可验证问答样本进行强化学习。

## 4. RL 采样建议

为了让小规模 RL 数据更高效，建议按瓶颈程度分配样本比例：

| 类别 | 推荐采样比例 |
|---|---:|
| math | 35% |
| science & technology | 30% |
| fine-grained perception | 25% |
| logical reasoning | 10% |

不建议第一轮大量采样：

```text
coarse perception
instance reasoning
```

原因：

```text
coarse perception 当前已经较强，继续优化的边际收益较低。
instance reasoning 虽然有提升空间，但不是当前最低分瓶颈。
```

## 5. 为什么适合做 RL

MMStar 任务具有几个适合 RL 的特点：

```text
1. 多数样本是 A/B/C/D 多选题。
2. 最终答案可以直接验证。
3. 不需要训练额外 reward model。
4. 可以用规则奖励快速判断回答是否正确。
```

奖励可以设计为：

```text
正确答案字母      reward = 1.0
错误答案字母      reward = 0.0
无法解析答案      reward = -0.25
回答过长          额外长度惩罚
```

这属于典型的可验证奖励场景。

## 6. DAPO 与 GSPO 的选择

### 推荐主算法：GSPO

GSPO 更适合当前任务，原因是：

```text
MMStar 的 reward 是整条回答级别的。
模型最终只需要输出一个选项或简短答案。
sequence-level reward 与 sequence-level policy ratio 更匹配。
实现复杂度低于完整 token-level RLHF。
```

因此，第一版 RL 可以使用：

```text
GSPO sequence-level clipped objective
```

### 借鉴 DAPO：Dynamic Sampling

DAPO 中最适合当前小数据场景的是 dynamic sampling：

```text
对同一个问题采样 K 个回答
计算每个回答的 reward
如果所有回答 reward 都相同，则跳过该问题
只保留 reward 有差异的问题用于训练
```

这样可以避免把训练计算浪费在：

```text
模型已经稳定答对的问题
模型完全不会的问题
```

只训练那些模型处于“可被强化”的边界样本。

### 可选：DAPO Clip-Higher

如果使用 DAPO 风格，可以加入 asymmetric clipping：

```text
clip_low = 0.2
clip_high = 0.28
```

它允许正向优势样本有稍大的更新空间，有助于保持生成多样性。  
但对小模型和小数据集来说，建议先保守使用 GSPO，等 smoke test 稳定后再尝试 DAPO。

## 7. 推荐实验顺序

### 阶段一：RL smoke test

目标：

```text
确认 RL 训练链路可以跑通
确认 reward 能正常计算
确认 checkpoint 能保存
```

建议配置：

```text
样本数: 64 - 256
group_size: 4
batch_size: 1
max_steps: 10 - 50
训练模块: projector + decoder
冻结 vision encoder
```

### 阶段二：瓶颈类别小规模 RL

目标：

```text
验证 MMStar average 和低分类别是否提升
```

建议配置：

```text
样本数: 256 - 1024
group_size: 4 或 8
max_steps: 300 - 1000
算法: GSPO
```

### 阶段三：重新评测

训练后重新跑：

```text
MMStar full evaluation
```

重点观察：

```text
average 是否提升
math 是否提升
science & technology 是否提升
fine-grained perception 是否提升
coarse perception 是否明显下降
```

如果瓶颈类别提升，但 coarse perception 明显下降，说明模型可能过拟合瓶颈类别，需要降低学习率或混入少量通用感知样本。

## 8. 总结

当前模型的主要短板不是粗粒度视觉理解，而是：

```text
数学视觉推理
科学技术类图文推理
细粒度视觉感知
逻辑推理
```

因此，后续 RL 应该采用：

```text
小数据
瓶颈类别优先
规则奖励
GSPO 主目标
DAPO 动态采样
```

而不是继续使用大规模通用 VQA 数据进行无差别训练。

