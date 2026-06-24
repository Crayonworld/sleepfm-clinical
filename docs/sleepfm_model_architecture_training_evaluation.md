# SleepFM 模型构造、训练与评估详解

本文档面向需要阅读、复现或改造本仓库模型的研究和工程人员。内容以项目代码为主线，结合论文 *A multimodal sleep foundation model for disease prediction* 及其关键参考文献，解释 SleepFM 在本仓库中的数据流、模型结构、训练方法、测试流程和性能评估方法。

主要代码来源：

- `sleepfm/models/models.py`：模型模块与 forward 数据形状。
- `sleepfm/models/dataset.py`：数据集、padding、mask、标签和 time-to-event 数据。
- `sleepfm/pipeline/pretrain.py`：多模态对比学习预训练。
- `sleepfm/pipeline/generate_embeddings.py`：预训练模型生成下游 embedding。
- `sleepfm/pipeline/finetune_sleep_staging.py`：睡眠分期微调。
- `sleepfm/pipeline/finetune_diagnosis_coxph.py`：疾病预测 CoxPH 微调。
- `sleepfm/pipeline/evaluate_sleep_staging.py`：睡眠分期推理输出保存。
- `sleepfm/pipeline/evaluate_disease_prediction.py`：疾病预测推理输出保存。

注意：仓库中还存在 `sleepfm/pipeline/finetune_disease_prediction.py`，其中 `DiagnosisFinetuneFullLSTMCOXPHWithDemo""]` 有明显字符串语法错误。疾病预测训练应优先参考可运行的 `finetune_diagnosis_coxph.py`。

## 1. 项目与论文背景

SleepFM 的目标是从多导睡眠监测 PSG（polysomnography）中学习通用睡眠表征，再迁移到睡眠分期、睡眠呼吸暂停分类、年龄/性别预测和未来疾病风险预测等任务。PSG 通常包含脑电/眼电相关信号、心电、肌电、呼吸、血氧、气流等通道。不同医院、设备和研究队列的通道数量和命名差异很大，因此 SleepFM 的核心设计不是假设固定 montage，而是使用通道无关的 pooling 机制聚合同一模态内的可用通道。

论文将 PSG 信号划分为四类主要模态：

| 模态 | 含义 | 典型信号 | 仓库配置 |
| --- | --- | --- | --- |
| `BAS` | brain activity signals | EEG、EOG 等脑电/眼电相关信号 | `sleepfm/configs/channel_groups.json` |
| `RESP` | respiratory signals | 鼻气流、胸腹带、血氧、脉搏、打鼾等 | `channel_groups.json` |
| `EKG` | electrocardiography | ECG/EKG 心电信号 | `channel_groups.json` |
| `EMG` | electromyography | 下颌、腿部、手臂等肌电信号 | `channel_groups.json` |

论文与参考文献的关系可以概括为：

- AASM 手册和睡眠医学教材定义了 PSG 与睡眠分期的临床背景。
- U-Sleep、YASA、STAGES、PhysioEx 等工作提供了自动睡眠分期基线。
- SleepFM 2024 工作提供了早期多模态 PSG 表征学习基础。
- PheWAS 文献支持把 ICD 诊断码映射为 phecode，并系统评估大量疾病表型。
- CoxPH 与生存分析文献支持 time-to-event 疾病预测，而不是只做二分类。
- 睡眠与心血管、神经退行性疾病、代谢疾病之间的文献关联，为模型预测的临床意义提供解释背景。

## 2. 数据流与输入表示

### 2.1 EDF 到 HDF5

预处理入口是 `sleepfm/preprocessing/preprocessing.py`。核心类 `EDFToHDF5Converter` 做以下工作：

1. 递归扫描 `.edf` 或 `.EDF` 文件。
2. 使用 `mne.io.read_raw_edf(..., preload=True)` 读取每个通道信号。
3. 对高采样率信号先做四阶 Butterworth 低通滤波，避免下采样混叠。
4. 用线性插值重采样到目标采样率。
5. 对每条信号做标准化，近似得到零均值、单位方差。
6. 保存为 HDF5，每个 PSG 通道对应一个 dataset，dataset 名称来自原始通道名并保证唯一。

论文主实验统一使用 `128 Hz`。仓库预处理脚本命令行默认 `--resample_rate 256`，但模型配置 `config_set_transformer_contrastive.yaml` 中设置 `sampling_freq: 128`。复现实验时应让预处理采样率与训练配置一致。

### 2.2 5 秒 patch/token

SleepFM 的基本输入 token 是 5 秒 PSG 片段。论文配置下：

- 采样率：`128 Hz`
- token 时长：`5 s`
- 单 token 原始长度：`L = 128 * 5 = 640`
- token embedding 维度：`D = 128`

在 `SetTransformerDataset` 中：

```text
samples_per_chunk = sampling_duration * 60 * sampling_freq
```

仓库预训练配置为：

```yaml
sampling_duration: 5
sampling_freq: 128
patch_size: 640
```

因此每个训练样本是 5 分钟 PSG：

```text
T = 5 min * 60 s/min * 128 Hz = 38,400 samples
S = T / patch_size = 38,400 / 640 = 60 tokens
```

这里 `S` 是 5 秒 token 的数量。一个模态内可能有多个通道，因此单模态原始输入形状为：

```text
x: (B, C, T)
```

其中：

- `B`：batch size。
- `C`：该模态在当前样本中可用的通道数，collate 后会 padding 到 batch 内最大通道数。
- `T`：连续原始时间点数量。

### 2.3 mask 约定

本项目所有主要 collate 函数都采用同一 mask 语义：

```text
0 = 真实数据
1 = padding
```

这一点非常重要，因为 PyTorch `TransformerEncoderLayer` 的 `src_key_padding_mask` 也使用 `True` 表示忽略位置。代码会把 mask 转成 `bool`，因此：

```text
mask == 1 / True  -> padding，被 attention 忽略
mask == 0 / False -> 有效数据
```

预训练阶段的 `collate_fn` 为每个模态分别生成：

```text
padded_batch_list[modality]: (B, C_max, T)
mask_list[modality]:         (B, C_max)
```

下游 embedding 阶段的 collate 函数生成：

```text
x_data:      (B, C_max, S_max, D)
padded_mask: (B, C_max, S_max)
```

其中 `S_max` 是 token 序列长度，`D=128`。

## 3. 预训练模型 SetTransformer

预训练模型定义在 `sleepfm/models/models.py` 的 `SetTransformer`。它接收单个模态的原始信号，输出两类 embedding：

```python
x, embedding = model(signal, mask)
```

含义如下：

| 输出 | 形状 | 用途 |
| --- | --- | --- |
| `x` | `(B, D)` | 经过时序 pooling 的 5 分钟模态级 embedding，用于对比学习 |
| `embedding` | `(B, S, D)` | 保留 5 秒级 token embedding，用于下游任务 |

完整 forward 路径：

```text
(B, C, T)
  -> Tokenizer
(B, C, S, D)
  -> reshape
(B*S, C, D)
  -> AttentionPooling over channels
(B*S, D)
  -> reshape
(B, S, D)
  -> PositionalEncoding + LayerNorm
(B, S, D)
  -> TransformerEncoder
(B, S, D)
  -> AttentionPooling over time
(B, D)
```

### 3.1 Tokenizer

`Tokenizer` 是一维卷积编码器，负责把每个 5 秒原始波形 token 转成固定维度 embedding。

初始化参数：

```python
Tokenizer(input_size=640, output_size=128)
```

输入：

```text
x: (B, C, T)
```

内部变换：

```python
B, C, T = x.shape
x = x.view(B, C, -1, input_size)
x = x.view(-1, 1, input_size)
```

因此 `Tokenizer` 实际逐 token 处理：

```text
(B*C*S, 1, 640)
```

逐层结构如下。所有卷积都使用：

```text
kernel_size=5, stride=2, padding=2
```

当 `input_size=640` 时，每层后时序长度减半。每个卷积块后的固定顺序是 `BatchNorm1d + ELU + LayerNorm`。

| 层 | 操作 | 输入形状 | 输出形状 | 作用 |
| --- | --- | --- | --- | --- |
| 1 | `Conv1d(1, 4)` | `(N, 1, 640)` | `(N, 4, 320)` | 从单通道原始波形提取低级局部模式 |
| 2 | `BatchNorm1d(4)` | `(N, 4, 320)` | `(N, 4, 320)` | 稳定 batch 内通道统计 |
| 3 | `ELU()` | `(N, 4, 320)` | `(N, 4, 320)` | 引入非线性，保留负值平滑响应 |
| 4 | `LayerNorm([4, 320])` | `(N, 4, 320)` | `(N, 4, 320)` | 对单个 token 的特征图归一化 |
| 5 | `Conv1d(4, 8)` | `(N, 4, 320)` | `(N, 8, 160)` | 增加特征通道并压缩时间分辨率 |
| 6 | `BatchNorm1d(8) + ELU + LayerNorm([8,160])` | `(N, 8, 160)` | `(N, 8, 160)` | 稳定和归一化第二级局部特征 |
| 7 | `Conv1d(8, 16)` | `(N, 8, 160)` | `(N, 16, 80)` | 学习更长时间尺度的局部模式 |
| 8 | `BatchNorm1d(16) + ELU + LayerNorm([16,80])` | `(N, 16, 80)` | `(N, 16, 80)` | 稳定中层特征 |
| 9 | `Conv1d(16, 32)` | `(N, 16, 80)` | `(N, 32, 40)` | 扩大通道容量 |
| 10 | `BatchNorm1d(32) + ELU + LayerNorm([32,40])` | `(N, 32, 40)` | `(N, 32, 40)` | 归一化更抽象的时间局部表示 |
| 11 | `Conv1d(32, 64)` | `(N, 32, 40)` | `(N, 64, 20)` | 将 5 秒信号压缩到较短特征序列 |
| 12 | `BatchNorm1d(64) + ELU + LayerNorm([64,20])` | `(N, 64, 20)` | `(N, 64, 20)` | 稳定深层卷积特征 |
| 13 | `Conv1d(64, 128)` | `(N, 64, 20)` | `(N, 128, 10)` | 输出 128 个高层特征通道 |
| 14 | `BatchNorm1d(128) + ELU + LayerNorm([128,10])` | `(N, 128, 10)` | `(N, 128, 10)` | 归一化最终卷积特征 |
| 15 | `AdaptiveAvgPool1d(1)` | `(N, 128, 10)` | `(N, 128, 1)` | 将 token 内时间轴聚合成一个向量 |
| 16 | `Flatten()` | `(N, 128, 1)` | `(N, 128)` | 展平 |
| 17 | `Linear(128, output_size)` | `(N, 128)` | `(N, 128)` | 投影到统一 token embedding 维度 |

其中 `N = B*C*S`。最终 reshape 回：

```text
(B, C, S, D)
```

模块作用：

- 将不同模态、不同通道的原始 5 秒波形映射到统一 `D=128` 表征空间。
- 通过 stride 卷积逐步扩大感受野，降低 token 内时间分辨率。
- 同时使用 BatchNorm 和 LayerNorm，分别稳定 batch 统计和单 token 特征尺度。

### 3.2 AttentionPooling

`AttentionPooling` 在本项目中被复用两次：

1. 空间/通道 pooling：把同一时间点的多个通道聚合。
2. 时间 pooling：把多个 5 秒 token 聚合成单个序列级 embedding。

结构：

```python
nn.TransformerEncoderLayer(
    d_model=input_dim,
    nhead=num_heads,
    dropout=dropout,
    batch_first=True
)
```

输入：

```text
x: (B_pool, seq_len, D)
key_padding_mask: (B_pool, seq_len), 可选
```

输出：

```text
pooled_output: (B_pool, D)
```

如果传入 mask，流程是：

1. 将 mask 转为 `bool`。
2. 使用 `TransformerEncoderLayer` 对有效 token 做 self-attention。
3. 将 padding 位置置零。
4. 对有效位置做 masked mean。

如果 `key_padding_mask.size(1) == 1`，代码直接返回 `x.mean(dim=1)`，避免长度为 1 时 attention 的额外计算。

模块作用：

- 通道数不固定时，仍能输出固定维度向量。
- 通道顺序不作为强约束，模型通过 self-attention 学习不同通道之间的关系。
- 在时间 pooling 中，将一段 5 分钟序列压缩为单个 `(B, D)` 模态 embedding。

### 3.3 PositionalEncoding

`PositionalEncoding` 使用标准正弦/余弦位置编码。

输入：

```text
x: (B, S, D)
```

输出：

```text
x + pe[:, :S, :]: (B, S, D)
```

作用：

- Transformer 本身对序列顺序不敏感。
- 位置编码提供 token 的时间位置信息，使模型区分第 1 个 5 秒片段和第 60 个 5 秒片段。

### 3.4 SetTransformer forward 逐步解释

`SetTransformer` 初始化：

```python
SetTransformer(
    in_channels,
    patch_size,
    embed_dim,
    num_heads,
    num_layers,
    pooling_head=4,
    dropout=0.1,
    max_seq_length=128
)
```

代码中 `in_channels` 没有直接用于构造层，因为通道数量由数据和 mask 动态处理。

#### 第一步：patch embedding

```python
x = self.patch_embedding(x)
```

输入：

```text
x: (B, C, T)
mask: (B, C)
```

输出：

```text
x: (B, C, S, D)
```

#### 第二步：通道 pooling

```python
x = rearrange(x, 'b c s e -> (b s) c e')
mask = mask.unsqueeze(1).expand(-1, S, -1)
mask = rearrange(mask, 'b t c -> (b t) c')
x = self.spatial_pooling(x, mask)
```

输入：

```text
x:    (B*S, C, D)
mask: (B*S, C)
```

输出：

```text
x: (B*S, D)
```

作用：对每个时间 token 内的多个通道做 attention pooling，得到该模态在该时间点的单个 embedding。

#### 第三步：时间 Transformer

```python
x = x.view((B, S, D))
x = self.positional_encoding(x)
x = self.layer_norm(x)
x = self.transformer_encoder(x)
embedding = x.clone()
```

输入：

```text
x: (B, S, D)
```

输出：

```text
embedding: (B, S, D)
```

作用：建模 5 分钟窗口内 5 秒 token 之间的时间依赖。

注意：论文 Methods 中描述主实验使用 3 个 temporal transformer encoder layers、8 heads、dropout 0.3；仓库 demo 的 `config_set_transformer_contrastive.yaml` 设置为 `num_layers: 6`、`num_heads: 8`、`dropout: 0.3`。

#### 第四步：时间 pooling

```python
x = self.temporal_pooling(x)
return x, embedding
```

输入：

```text
x: (B, S, D)
```

输出：

```text
x:         (B, D)
embedding: (B, S, D)
```

作用：将 5 分钟 token 序列压缩成一个模态级向量，用于多模态对比学习。

## 4. 下游模型结构

预训练后，`generate_embeddings.py` 会把原始 PSG 转换成 embedding HDF5。下游模型一般不再直接吃原始波形，而是吃预训练模型产生的 token embedding：

```text
x: (B, C, S, D)
```

这里的 `C` 在下游通常表示模态数或可用 embedding 通道数，`S` 是整晚或上下文窗口内的 5 秒 token 数，`D=128`。

### 4.1 SleepEventLSTMClassifier

用途：逐 token 睡眠事件/睡眠分期分类。仓库配置 `config_finetune_sleep_events.yaml` 中 `num_classes: 5`，对应 Wake、N1、N2、N3、REM 等五类睡眠阶段。

初始化：

```python
SleepEventLSTMClassifier(
    embed_dim=128,
    num_heads=4,
    num_layers=1,
    num_classes=5,
    pooling_head=4,
    dropout=0.3,
    max_seq_length=8196
)
```

输入：

```text
x:    (B, C, S, D)
mask: (B, C, S)
```

forward 路径：

| 步骤 | 操作 | 输入 | 输出 | 作用 |
| --- | --- | --- | --- | --- |
| 1 | reshape | `(B, C, S, D)` | `(B*S, C, D)` | 把每个时间点的通道集合展开成 pooling batch |
| 2 | 构造空间 mask | `(B, C, S)` | `(B*S, C)` | 取 `mask[:, :, 0]` 作为通道 padding 信息 |
| 3 | `spatial_pooling` | `(B*S, C, D)` | `(B*S, D)` | 融合同一时间点的多个模态/通道 embedding |
| 4 | reshape | `(B*S, D)` | `(B, S, D)` | 恢复时间序列 |
| 5 | `PositionalEncoding + LayerNorm` | `(B, S, D)` | `(B, S, D)` | 注入时间顺序信息 |
| 6 | `TransformerEncoder` | `(B, S, D)` | `(B, S, D)` | 初步时序上下文建模 |
| 7 | BiLSTM | `(B, S, D)` | `(B, S, D)` | 双向 LSTM 建模更长时间依赖 |
| 8 | `Linear(D, num_classes)` | `(B, S, D)` | `(B, S, num_classes)` | 输出每个 5 秒 token 的类别 logits |

返回：

```text
outputs:       (B, S, num_classes)
temporal_mask: (B, S)
```

其中 `temporal_mask = mask[:, 0, :]`，用于训练时忽略 padding token。

作用：

- 对睡眠分期这类逐时间点任务保留序列输出。
- 使用 masked cross entropy 只计算有效 token 的损失。
- 论文中提到 SleepFM 使用 5 秒分辨率做分期，比传统 30 秒 epoch 更细。

### 4.2 DiagnosisFinetuneFullLSTMCOXPH

用途：不使用人口学特征，只用 SleepFM embedding 做多标签疾病风险预测。

输入：

```text
x:    (B, C, S, D)
mask: (B, C, S)
```

forward 路径：

| 步骤 | 操作 | 输入 | 输出 | 作用 |
| --- | --- | --- | --- | --- |
| 1 | reshape | `(B, C, S, D)` | `(B*S, C, D)` | 展开时间点用于通道 pooling |
| 2 | `spatial_pooling` | `(B*S, C, D)` | `(B*S, D)` | 融合多个模态 embedding |
| 3 | reshape | `(B*S, D)` | `(B, S, D)` | 恢复患者级序列 |
| 4 | 构造长度 | `(B, C, S)` | `(B,)` | `lengths = (mask[:,0,:] == 0).sum(dim=1)` |
| 5 | `pack_padded_sequence` | `(B, S, D)` | packed sequence | 避免 LSTM 处理 padding |
| 6 | BiLSTM | packed | packed | 双向时序建模，hidden size `D//2` |
| 7 | `pad_packed_sequence` | packed | `(B, S_valid, D)` | 还原序列 |
| 8 | valid mean pooling | `(B, S_valid, D)` | `(B, D)` | 只对有效 token 求均值 |
| 9 | `Linear(D, num_classes)` | `(B, D)` | `(B, num_classes)` | 输出每个疾病标签的 hazard score |

返回：

```text
hazards: (B, num_classes)
```

作用：

- 将整晚 PSG embedding 压缩为患者级风险向量。
- 输出不是概率，而是 CoxPH 生存模型中的相对风险/hazard 分数。

代码中定义了 `positional_encoding` 和 `layer_norm`，但当前 forward 没有使用它们；实际疾病微调路径主要是 spatial pooling + BiLSTM + mean pooling + linear head。

### 4.3 DiagnosisFinetuneFullLSTMCOXPHWithDemo

用途：在 SleepFM embedding 基础上加入人口学特征。仓库疾病预测配置默认使用该模型。

输入：

```text
x:             (B, C, S, D)
mask:          (B, C, S)
demo_features: (B, 2)
```

其中论文描述主要追加 age 和 sex；仓库 demo path 使用 `demo_labels_path` 提供归一化人口学特征。该模型的 `demo_embedding` 固定接收 2 维输入：

```python
self.demo_embedding = nn.Sequential(
    nn.Linear(2, embed_dim // 4),
    nn.ReLU(),
    nn.Dropout(dropout)
)
```

forward 路径：

| 步骤 | 操作 | 输入 | 输出 | 作用 |
| --- | --- | --- | --- | --- |
| 1-8 | 同 `DiagnosisFinetuneFullLSTMCOXPH` | `(B, C, S, D)` | `(B, D)` | 从 PSG embedding 得到患者级睡眠向量 |
| 9 | `demo_embedding` | `(B, 2)` | `(B, D//4)` | 将人口学特征投影到隐藏空间 |
| 10 | concat | `(B, D)` + `(B, D//4)` | `(B, D + D//4)` | 融合睡眠和人口学信息 |
| 11 | `Linear(D + D//4, num_classes)` | `(B, D + D//4)` | `(B, num_classes)` | 输出多疾病 hazard score |

当 `D=128` 时：

```text
demo embedding: 2 -> 32
concat: 128 + 32 = 160
hazards: (B, num_classes)
```

作用：

- 论文报告 age/sex 与 SleepFM embedding 结合能提高疾病预测。
- 相比 demographic-only baseline，该模型仍主要依赖 PSG 表征，同时让模型利用强临床先验变量。

### 4.4 DiagnosisFinetuneDemoOnlyEmbed

用途：人口学特征 baseline，只用结构化人口学变量，不使用 PSG embedding。

输入：

```text
demo_features: (B, 4)
```

结构：

```python
Linear(4, D//4) -> ReLU -> Dropout -> Linear(D//4, num_classes)
```

当 `D=128` 时：

```text
(B, 4) -> (B, 32) -> (B, num_classes)
```

作用：

- 对应论文中的 demographics baseline。
- 用于判断 SleepFM 是否真的从 PSG 中提供了超出 age、sex、BMI、race/ethnicity 等人口学变量的信息。

注意：`DiagnosisFinetuneFullLSTMCOXPHWithDemo` 的 demo 输入是 2 维，而 `DiagnosisFinetuneDemoOnlyEmbed` 的 demo 输入是 4 维。写新数据集时必须保证 CSV 列数与模型定义匹配。

### 4.5 DiagnosisFullSupervisedLSTMCOXPHWithDemoEmbed

用途：端到端监督 baseline。它直接从原始 PSG 信号训练疾病预测模型，而不是先用预训练 SleepFM 生成 embedding。

输入：

```text
x:             (B, C, T)
mask:          (B, C, S) 或与 patch 后序列对齐的 padding mask
demo_features: (B, 2)
```

forward 路径：

| 步骤 | 操作 | 输入 | 输出 | 作用 |
| --- | --- | --- | --- | --- |
| 1 | `Tokenizer` | `(B, C, T)` | `(B, C, S, D)` | 直接从原始信号学习 token embedding |
| 2 | `spatial_pooling` | `(B*S, C, D)` | `(B*S, D)` | 融合通道 |
| 3 | reshape | `(B*S, D)` | `(B, S, D)` | 恢复时序 |
| 4 | BiLSTM | `(B, S, D)` | `(B, S, D)` | 时序建模 |
| 5 | mean pooling | `(B, S, D)` | `(B, D)` | 患者级向量 |
| 6 | `demo_embedding` | `(B, 2)` | `(B, D//4)` | 人口学特征投影 |
| 7 | concat + linear | `(B, D + D//4)` | `(B, num_classes)` | 输出 hazard |

作用：

- 作为 end-to-end PSG baseline，帮助隔离“预训练表征”的贡献。
- 论文比较发现，在疾病预测上 SleepFM 预训练模型通常优于从零开始的监督模型。

代码注意点：`supervised_diagnosis_full_coxph_with_demo_collate_fn` 中有 `c, s = item.size()`，但原始 PSG tensor 通常是二维 `(C, T)`；这一路径需要按实际数据确认，不是当前 README 主推 demo 流程。

## 5. 预训练方法

预训练入口：

```bash
python sleepfm/pipeline/pretrain.py \
  --config_path sleepfm/configs/config_set_transformer_contrastive.yaml \
  --channel_groups_path sleepfm/configs/channel_groups.json
```

核心目标：让同一 PSG 片段的不同模态 embedding 在潜空间中靠近，让 batch 中不同样本的 embedding 分开。

### 5.1 数据加载

`SetTransformerDataset` 对每个 HDF5 文件做索引：

1. 读取文件中的 dataset 名称。
2. 根据 `channel_groups.json` 将通道归入 `BAS`、`RESP`、`EKG`、`EMG`。
3. 只有每个请求模态至少存在一个通道时，样本才会进入索引。
4. 按 `sampling_duration * 60 * sampling_freq` 切成 chunk。

`__getitem__` 返回：

```text
target:            List[Tensor], 每个元素是一个模态，形状 (C_modality, T)
file_path:         原始 HDF5 路径
dset_names:        文件内通道名
chunk_start:       chunk 起点
modalities_length: 配置中每个模态允许的通道数
```

`collate_fn` 对每个模态单独 padding，输出：

```text
batch_data: List[(B, C_max_modality, T)]
mask_list:  List[(B, C_max_modality)]
```

### 5.2 单次 forward

`pretrain.py` 中 `run_iter` 固定按四个模态解包：

```python
(bas, resp, ekg, emg) = batch_data
```

因此当前实现实际假设 `modality_types` 包含四个模态，并按 `BAS, RESP, EKG, EMG` 顺序使用。

每个模态共用同一个 `SetTransformer`：

```python
emb = [
    model(bas, mask_bas),
    model(resp, mask_resp),
    model(ekg, mask_ekg),
    model(emg, mask_emg),
]
emb = [e[0] for e in emb]
emb[i] = normalize(emb[i])
```

此处使用 `e[0]`，即 `(B, D)` 的 5 分钟模态级 embedding。

### 5.3 pairwise contrastive loss

当配置：

```yaml
mode: "pairwise"
```

模型对每一对模态 `(i, j)` 计算双向交叉熵：

```text
logits = emb_i @ emb_j.T * exp(temperature)
labels = [0, 1, ..., B-1]
loss_i_to_j = CE(logits, labels)
loss_j_to_i = CE(logits.T, labels)
```

含义：

- 同一 batch 中相同 index 的两个模态 embedding 是正样本。
- 其他 index 是负样本。
- 双向损失要求 `i` 能检索 `j`，`j` 也能检索 `i`。

### 5.4 leave-one-out contrastive loss

仓库默认：

```yaml
mode: "leave_one_out"
temperature: 0.0
```

对每个模态 `i`，先把其他模态 embedding 平均：

```python
other_emb = mean([emb[j] for j != i])
```

然后计算：

```text
logits = emb_i @ other_emb.T * exp(temperature)
labels = [0, 1, ..., B-1]
```

并计算双向交叉熵：

```text
emb_i -> other_emb
other_emb -> emb_i
```

作用：

- 让单一模态 embedding 对齐“其余所有模态的平均语义”。
- 对缺失模态或异构通道更鲁棒，因为训练目标不是只依赖某一个固定模态对。
- 与论文 LOO-CL 目标一致：每个模态都学习预测同一样本的其他模态组合。

### 5.5 优化与 checkpoint

预训练配置来自 `config_set_transformer_contrastive.yaml`：

```yaml
batch_size: 128
epochs: 2
lr: 0.001
lr_step_period: 2
gamma: 0.1
momentum: 0.9
embed_dim: 128
num_heads: 8
num_layers: 6
pooling_head: 8
dropout: 0.3
```

优化器：

```python
torch.optim.SGD(
    model.parameters() + [temperature],
    lr=lr,
    momentum=momentum,
    weight_decay=weight_decay
)
```

学习率调度：

```python
StepLR(step_size=lr_step_period, gamma=gamma)
```

保存文件：

| 文件 | 含义 |
| --- | --- |
| `checkpoint.pt` | 最近 checkpoint，含模型、优化器、scheduler、temperature |
| `best.pt` | 按训练 loss 最优保存 |
| `config.json` | 当前训练配置快照 |
| `log/*.tsv` | loss、accuracy、temperature 日志 |

论文主实验与仓库 demo 配置有差异：

| 项目 | 论文 Methods | 当前仓库预训练 YAML |
| --- | --- | --- |
| token | 5 秒，128 Hz，640 点 | `patch_size: 640` |
| embedding | 128 维 | `embed_dim: 128` |
| batch size | 32 | 128 |
| temporal transformer layers | 3 | 6 |
| pooling heads | 8 | 8 |
| dropout | 0.3 | 0.3 |
| 参数量 | 约 4.44M | 取决于 YAML |
| 训练数据 | 论文约 432,000 小时预训练子集 | README demo 可用 MESA，小得多 |

## 6. 生成 embedding

预训练结束后，下游任务通常先运行：

```bash
python sleepfm/pipeline/generate_embeddings.py \
  --model_path <pretrained_model_dir> \
  --dataset_name mesa \
  --channel_groups_path sleepfm/configs/channel_groups.json \
  --split_path sleepfm/configs/dataset_split.json
```

该脚本会加载：

```text
<model_path>/config.json
<model_path>/best.pt
```

对每个 chunk、每个模态执行：

```python
model(modality_signal, modality_mask)
```

得到两个输出：

```text
e[0]: (B, D)    5 分钟聚合 embedding
e[1]: (B, S, D) 5 秒 token embedding
```

保存路径：

| 输出目录 | 保存内容 | HDF5 dataset 形状 |
| --- | --- | --- |
| `<model_path>/<dataset_name>_5min_agg` | 5 分钟聚合 embedding | 每模态约 `(num_chunks, 1, D)` |
| `<model_path>/<dataset_name>` | 5 秒 token embedding | 每模态约 `(num_tokens, D)` 或按代码写入的 token 序列 |

下游睡眠分期和疾病预测主要使用 5 秒 token embedding，因为它需要整晚或长窗口的时间序列。

实现注意点：

- 脚本中 chunk 写入位置使用 `chunk_start_correct = chunk_start // (embed_dim * 5)` 或 `// (embed_dim * 5 * 60)`，这里用 `embed_dim` 参与时间换算并不直观。理解文档时应关注保存结果的语义：一个目录保存 5 秒级序列，一个目录保存 5 分钟聚合表示。
- 写入 HDF5 时 dataset 名称为模态名，如 `BAS`、`RESP`、`EKG`、`EMG`。

## 7. 睡眠分期微调

训练入口：

```bash
python sleepfm/pipeline/finetune_sleep_staging.py \
  --config_path sleepfm/configs/config_finetune_sleep_events.yaml \
  --channel_groups_path sleepfm/configs/channel_groups.json
```

### 7.1 数据集

`SleepEventClassificationDataset` 读取：

- 已生成的 embedding HDF5：来自 `config["model_path"]`。
- 睡眠分期 CSV：来自 `config["labels_path"]`。
- 数据 split：来自 `config["split_path"]`。

单样本返回：

```text
x_data:      (C, S, D)
y_data:      (S,)
max_channels
max_seq_len
hdf5_path
```

`sleep_event_finetune_full_collate_fn` 输出：

```text
x_data:      (B, C_max, S_max, D)
y_data:      (B, S_max)
padded_mask: (B, C_max, S_max)
hdf5_paths
```

其中：

- `x_data` 不足的通道和时间位置补零。
- `y_data` 不足部分补零，但训练 loss 会用 mask 忽略 padding。
- `padded_mask == 0` 表示真实 token，`== 1` 表示 padding。

### 7.2 模型与损失

模型：

```text
SleepEventLSTMClassifier
```

输出：

```text
outputs: (B, S, num_classes)
mask:    (B, S)
```

损失函数：

```python
masked_cross_entropy_loss(outputs, y_data, mask)
```

内部步骤：

1. 将输出 reshape 为 `(B*S, num_classes)`。
2. 将标签 reshape 为 `(B*S,)`。
3. 使用类别权重：

```python
class_weights = {
    0: 1,
    1: 4,
    2: 2,
    3: 4,
    4: 3,
}
```

4. 逐 token 计算 `cross_entropy(..., reduction='none')`。
5. 乘以 `(mask == 0)`，只保留真实 token。
6. 对真实 token 的损失求平均。

作用：

- 处理睡眠阶段类别不均衡，尤其 N1、N3 等阶段通常样本更少。
- 避免 padding token 影响梯度。

### 7.3 优化与保存

优化器：

```python
AdamW(model.parameters(), lr=config["lr"])
```

学习率调度：

```python
ReduceLROnPlateau(mode="min", factor=0.1, patience=10)
```

训练期间：

- 每 `log_interval` 记录训练 loss。
- 每 `save_iter` 保存 `checkpoint.pth`。
- 每 `eval_iter` 在 validation 上计算 loss。
- 每个 epoch 结束后再次 validation。
- validation loss 更低时保存 `best.pth` 和 `config.json`。

仓库默认 sleep staging 配置：

```yaml
batch_size: 16
epochs: 2
lr: 0.001
model: SleepEventLSTMClassifier
num_classes: 5
embed_dim: 128
num_layers: 1
max_seq_length: 8196
```

## 8. 疾病预测 CoxPH 微调

推荐训练入口：

```bash
python sleepfm/pipeline/finetune_diagnosis_coxph.py \
  --config_path sleepfm/configs/config_finetune_diagnosis_coxph.yaml \
  --channel_groups_path sleepfm/configs/channel_groups.json
```

或使用：

```bash
python sleepfm/pipeline/finetune_diagnosis_coxph.py \
  --config_path sleepfm/configs/config_finetune_disease_prediction.yaml \
  --channel_groups_path sleepfm/configs/channel_groups.json
```

两个 YAML 都描述 CoxPH 微调任务，但默认 dataset、split path 和标签路径不同。

### 8.1 标签格式

疾病预测使用两个 CSV：

```text
is_event.csv
time_to_event.csv
```

代码要求两者都包含：

```text
Study ID
```

作为索引列。其余列是疾病标签。对每个疾病标签：

- `is_event = 1`：该疾病事件发生。
- `is_event = 0`：右删失或未观察到事件。
- `event_time`：事件发生时间或删失时间。

`finetune_diagnosis_coxph.py` 会读取 `is_event.csv`，并用列数自动设置：

```python
num_classes = is_event_df.shape[1] - 1
config["model_params"]["num_classes"] = num_classes
```

### 8.2 数据集与 collate

默认模型是：

```yaml
model: DiagnosisFinetuneFullLSTMCOXPHWithDemo
```

因此实际数据集切换为：

```python
DiagnosisFinetuneFullCOXPHWithDemoDataset
diagnosis_finetune_full_coxph_with_demo_collate_fn
```

单样本返回：

```text
x_data:      (C, S, D)
event_time:  (num_classes,)
is_event:    (num_classes,)
demo_feats:  (2,) 或配置 CSV 中对应列数
max_channels
max_seq_len
hdf5_path
```

collate 后：

```text
x_data:      (B, C_max, S_max, D)
event_time:  (B, num_classes)
is_event:    (B, num_classes)
demo_feats:  (B, demo_dim)
padded_mask: (B, C_max, S_max)
hdf5_paths
```

### 8.3 Multi-label CoxPH loss

损失函数定义在 `finetune_diagnosis_coxph.py`：

```python
cox_ph_loss(hazards, event_times, is_event)
```

输入：

```text
hazards:     (B, L)
event_times: (B, L)
is_event:    (B, L)
```

其中 `L = num_classes`，即疾病标签数量。

代码逻辑：

1. 对每个标签维度按 event time 降序排序：

```python
event_times, sorted_idx = event_times.sort(dim=0, descending=True)
hazards = hazards.gather(0, sorted_idx)
is_event = is_event.gather(0, sorted_idx)
```

2. 用 `logcumsumexp` 计算风险集的 log 累积 hazard：

```python
log_cumulative_hazard = torch.logcumsumexp(hazards.float(), dim=0)
```

3. 计算 Cox partial likelihood 的负对数形式：

```python
losses = -(hazards - log_cumulative_hazard) * is_event
```

4. 每个标签只对发生事件的样本归一化：

```python
label_loss = losses.sum(dim=0) / (is_event.sum(dim=0) + 1e-9)
```

5. 对所有标签平均：

```python
total_loss = label_loss.mean()
```

作用：

- 支持多疾病 time-to-event 预测。
- 对每个疾病标签独立计算 CoxPH 损失，再平均成一个训练目标。
- 输出 hazard score 的绝对值不是概率，主要用于风险排序。

论文使用 CoxPH 是因为疾病预测天然是生存分析问题：患者可能在 PSG 后若干年才出现疾病，也可能在随访期结束前未出现事件。CoxPH 能利用删失样本，而简单二分类会丢失随访时间信息。

### 8.4 训练流程

优化器：

```python
AdamW(model.parameters(), lr=config["lr"])
```

调度器：

```python
ReduceLROnPlateau(mode="min", factor=0.1, patience=10)
```

每个 batch：

```text
data -> model -> hazards -> cox_ph_loss -> backward -> optimizer.step
```

保存逻辑：

| 文件 | 触发条件 | 内容 |
| --- | --- | --- |
| `checkpoint.pth` | 每 `save_iter` | epoch、模型、优化器、loss |
| `best.pth` | validation loss 降低 | 仅模型 state_dict |
| `config.json` | 保存 checkpoint/best 时 | 当前配置 |

仓库疾病微调配置示例：

```yaml
batch_size: 32
epochs: 10
lr: 0.001
model: DiagnosisFinetuneFullLSTMCOXPHWithDemo
embed_dim: 128
num_layers: 2
pooling_head: 4
dropout: 0.3
max_seq_length: 6480
```

论文主实验描述：

- 微调 batch size 为 32。
- 学习率为 0.001。
- 两层双向 LSTM。
- dropout 为 0.3。
- 9 小时标准上下文对应 `9 * 60 * 60 / 5 = 6480` 个 5 秒 token。
- 微调模型约 0.91M 可学习参数。

## 9. 推理与测试输出

### 9.1 睡眠分期推理

入口：

```bash
python sleepfm/pipeline/evaluate_sleep_staging.py \
  --output_path <finetuned_sleep_staging_dir> \
  --split test
```

脚本会：

1. 从 `output_path/config.json` 加载训练配置。
2. 初始化 `SleepEventLSTMClassifier`。
3. 加载 `output_path/best.pth`。
4. 在目标 split 上推理。
5. 保存 pickle 文件：

| 文件 | 内容 |
| --- | --- |
| `all_targets.pickle` | 真实睡眠分期标签 |
| `all_outputs.pickle` | softmax 后类别概率 |
| `all_logits.pickle` | 原始 logits |
| `all_masks.pickle` | 有效 token mask |
| `all_paths.pickle` | 样本路径 |

该脚本只保存推理结果，不直接计算 F1 或混淆矩阵。后处理时应读取这些 pickle，先用 mask 去掉 padding，再计算指标。

睡眠分期推荐评估：

- macro F1：更重视少数类，适合类别不均衡。
- weighted F1：反映整体样本分布下表现。
- per-class F1：分别观察 Wake、N1、N2、N3、REM。
- confusion matrix：查看 N1 与相邻阶段混淆、REM 与 Wake 混淆等常见问题。

后处理逻辑示例：

```python
y_true = targets[mask == 0]
y_pred = outputs.argmax(axis=-1)[mask == 0]
```

然后用 `sklearn.metrics.f1_score`、`classification_report`、`confusion_matrix` 计算指标。

### 9.2 疾病预测推理

入口：

```bash
python sleepfm/pipeline/evaluate_disease_prediction.py \
  --output_path <finetuned_diagnosis_dir> \
  --split test
```

脚本会：

1. 从 `output_path/config.json` 加载训练配置。
2. 设置 `config["model_params"]["dropout"] = 0.0`。
3. 初始化 CoxPH 微调模型。
4. 加载 `output_path/best.pth`。
5. 在 test 或 external validation split 上推理。
6. 保存：

| 文件 | 内容 |
| --- | --- |
| `all_outputs.pickle` | 模型输出 hazard score，形状 `(N, L)` |
| `all_event_times.pickle` | time-to-event 标签，形状 `(N, L)` |
| `all_is_event.pickle` | 事件指示，形状 `(N, L)` |
| `all_paths.pickle` | 样本路径 |

该脚本也只保存输出，不直接计算 AUROC 或 C-Index。

### 9.3 疾病预测性能评估

论文报告两类主要疾病预测指标：

#### C-Index

Harrell's concordance index 衡量模型对风险排序的正确程度。对任意可比较患者对，如果模型给实际更早发病的患者更高 hazard，则该 pair 一致。

适用原因：

- CoxPH 输出本质是风险排序分数。
- 能处理 time-to-event 信息。
- 是生存分析中常见评估指标。

后处理时可使用 `sksurv.metrics.concordance_index_censored` 或 lifelines/scikit-survival 的同类实现。

输入通常为：

```text
event_indicator: is_event[:, k].astype(bool)
event_time:      event_times[:, k]
risk_score:      outputs[:, k]
```

#### AUROC

论文还报告固定预测窗口下的 AUROC，例如 6 年 horizon。构造二分类标签时：

```text
positive = 事件发生且 event_time <= horizon
negative = 未在 horizon 内发生事件
```

需要谨慎处理在 horizon 前删失的患者，因为他们在该 horizon 下真实状态未知。论文用 6 年 AUROC 平衡长期和短期疾病预测。

#### Bootstrapping 置信区间

论文使用 patient-level bootstrap / bootstrapping 估计 95% CI。推荐流程：

1. 以患者为单位有放回采样。
2. 每次采样重新计算 AUROC 或 C-Index。
3. 重复 1000 次。
4. 取 2.5% 和 97.5% 分位数作为 95% CI。

#### 多重检验校正

论文在大量疾病表型上评估，使用 Bonferroni 校正控制多重检验风险。复现 PheWAS 风格分析时，应报告：

- 未校正 p 值。
- 校正后阈值，例如 `0.05 / number_of_tests`。
- 达到显著性的疾病数量。

## 10. 论文配置与仓库配置差异

| 方面 | 论文主实验 | 当前仓库/demo |
| --- | --- | --- |
| 数据规模 | 约 65,000 参与者、585,000+ 小时 PSG | README 主要示例使用 MESA，小得多 |
| 预训练数据 | SSC、BioSerenity、MESA、MrOS；SHHS 不参与预训练 | 由 `dataset_split.json` 和本地数据决定 |
| 采样率 | 128 Hz | 配置为 128 Hz，预处理脚本默认参数需手动对齐 |
| token | 5 秒，640 点 | `patch_size: 640` |
| 预训练上下文 | 5 分钟，60 tokens | `sampling_duration: 5` |
| 预训练 batch size | 32 | YAML 为 128 |
| 预训练 transformer 层数 | Methods 描述 3 层 | YAML 为 6 层 |
| 预训练参数量 | 约 4.44M | 随 YAML 改变 |
| 下游疾病上下文 | 9 小时，6480 tokens | `max_seq_length: 6480` |
| 疾病微调 batch size | 32 | YAML 为 32 |
| 疾病微调 LSTM | 2 层 BiLSTM，hidden size 64 | `num_layers: 2`, `embed_dim//2` |
| 疾病微调参数量 | 约 0.91M | 随标签数和 demo 特征改变 |

阅读或复现实验时，应将论文结论与仓库 demo 配置分开理解。README 也明确指出 demo 数据较小，结果不会匹配论文主实验。

## 11. 实践复现流程

一个完整的工程流程如下：

### 11.1 预处理

```bash
python sleepfm/preprocessing/preprocessing.py \
  --root_dir <edf_root> \
  --target_dir <hdf5_output> \
  --num_threads 8 \
  --resample_rate 128
```

检查点：

- HDF5 中每个 dataset 是一个信号通道。
- 通道名称能被 `channel_groups.json` 归入目标模态。
- 采样率与训练配置一致。

### 11.2 预训练

```bash
python sleepfm/pipeline/pretrain.py \
  --config_path sleepfm/configs/config_set_transformer_contrastive.yaml \
  --channel_groups_path sleepfm/configs/channel_groups.json
```

检查点：

- 输出目录下有 `best.pt`、`checkpoint.pt`、`config.json`。
- log 中 loss 下降。
- LOO contrastive accuracy 不应长期停留在随机水平。

### 11.3 生成 embedding

```bash
python sleepfm/pipeline/generate_embeddings.py \
  --model_path <pretrain_output_dir> \
  --dataset_name <dataset_name> \
  --channel_groups_path sleepfm/configs/channel_groups.json \
  --split_path sleepfm/configs/dataset_split.json
```

检查点：

- `<model_path>/<dataset_name>` 下生成每个 study 的 HDF5。
- HDF5 中有 `BAS`、`RESP`、`EKG`、`EMG` 等 dataset。
- token 序列长度与 PSG 时长大致匹配。

### 11.4 睡眠分期微调与评估

```bash
python sleepfm/pipeline/finetune_sleep_staging.py \
  --config_path sleepfm/configs/config_finetune_sleep_events.yaml \
  --channel_groups_path sleepfm/configs/channel_groups.json
```

```bash
python sleepfm/pipeline/evaluate_sleep_staging.py \
  --output_path <sleep_staging_output_dir> \
  --split test
```

后处理指标：

- macro F1
- per-class F1
- confusion matrix

### 11.5 疾病预测微调与评估

```bash
python sleepfm/pipeline/finetune_diagnosis_coxph.py \
  --config_path sleepfm/configs/config_finetune_diagnosis_coxph.yaml \
  --channel_groups_path sleepfm/configs/channel_groups.json
```

```bash
python sleepfm/pipeline/evaluate_disease_prediction.py \
  --output_path <diagnosis_output_dir> \
  --split test
```

后处理指标：

- 每个疾病标签的 C-Index。
- 固定 horizon 的 AUROC，例如 6 年 AUROC。
- bootstrap 95% CI。
- 多重检验校正后的显著性。

## 12. 常见实现注意点

1. `pretrain.py` 虽然配置支持 `modality_types`，但 `run_iter` 当前硬编码解包四个模态：`bas, resp, ekg, emg`。如果只训练部分模态，需要改代码。
2. `mask` 的 `1` 是 padding，不是有效值。写新模块时不要反用。
3. `AttentionPooling` 的输出是 transformer 后的 masked mean，不是显式 learnable query pooling。
4. 疾病预测输出 hazard score，不应直接解释为概率。
5. `evaluate_*` 脚本只保存推理结果，不计算最终论文指标。
6. 人口学特征维度要和模型匹配：with-demo 疾病模型是 2 维，demo-only baseline 是 4 维。
7. `finetune_disease_prediction.py` 存在语法错误，建议使用 `finetune_diagnosis_coxph.py`。
8. 论文中的 SHHS 是外部迁移评估数据，不参与预训练；复现时不要把外部验证数据混入预训练。

## 13. 精选参考文献与其作用

以下不是论文全部参考文献，而是与本项目建模、训练和评估最直接相关的关键文献。

| 主题 | 参考文献 | 与本项目的关系 |
| --- | --- | --- |
| PSG 与睡眠分期标准 | Berry et al., AASM Manual, 2012 | 定义 PSG 事件和睡眠分期规则，是标签解释基础 |
| 睡眠医学背景 | Kryger, Roth & Dement, *Principles and Practice of Sleep Medicine*, 2010 | 解释 EEG/EOG/EMG/呼吸/心电在睡眠医学中的意义 |
| 睡眠年龄预测 | Brink-Kjaer et al., NPJ Digital Medicine, 2022 | 说明 PSG 深度学习可捕捉与健康和寿命相关的睡眠特征 |
| U-Sleep | Perslev et al., NPJ Digital Medicine, 2021 | 自动睡眠分期强基线，论文用其对比 SleepFM 分期能力 |
| STAGES | Stephansen et al., Nature Communications, 2018 | 使用神经网络做睡眠分期和发作性睡病诊断，是重要 sleep staging baseline |
| YASA | Vallat & Walker, eLife, 2021 | 开源高性能自动睡眠分期工具，作为实用基线 |
| PhysioEx | Gagliardi et al., Physiological Measurement, 2025 | 外部睡眠分期验证中的可解释深度学习基线 |
| SleepFM 早期工作 | Thapa et al., PMLR, 2024 | 当前 SleepFM 临床疾病预测模型的前序多模态表征学习工作 |
| Foundation model 背景 | Bommasani et al., 2021 | 支持“用大规模自监督预训练学习通用表征”的方法论 |
| PheWAS | Pendergrass et al., Genetic Epidemiology, 2011 | 支持大规模 phenotype-wide 疾病表型扫描 |
| ICD 到 phecode | Wu et al., JMIR Medical Informatics, 2019 | 支持将 EHR ICD 编码映射为 phecode 疾病类别 |
| SHHS 数据 | Quan et al., Sleep, 1997 | 外部迁移评估数据集的设计背景 |
| MESA 数据 | Chen et al., Sleep, 2015 | 公共 PSG 数据来源之一，也用于 README demo |
| MrOS 数据 | Blackwell et al., JAGS, 2011 | 公共 PSG 数据来源之一 |
| 睡眠与心血管 | Nii Ossah Addo et al., BMC Public Health, 2024；Mitra et al., Diseases, 2021 | 解释睡眠紊乱、呼吸暂停与心血管风险关联 |
| 睡眠与痴呆 | Wennberg et al., Seminars in Neurology, 2017；Shi et al., Sleep Medicine Reviews, 2018；Bubu et al., Sleep, 2017 | 支持睡眠异常预测认知下降和神经退行性疾病的临床背景 |
| 睡眠与死亡风险 | Windred et al., Sleep, 2024；Leary et al., JAMA Neurology, 2020；Wallace et al., Journal of Sleep Research, 2021 | 解释 SleepFM 对全因死亡风险预测的生理合理性 |

## 14. 总结

本仓库的 SleepFM 实现可以分成三层理解：

1. **预训练编码器**：`Tokenizer + channel AttentionPooling + temporal Transformer + temporal AttentionPooling`，从原始 PSG 中学习每个模态的 5 分钟级 embedding 和 5 秒级 token embedding。
2. **下游时序头**：使用预训练 embedding，先跨模态/通道 pooling，再用 Transformer 或 BiLSTM 建模整晚时间序列。
3. **任务输出层**：睡眠分期输出逐 token 类别 logits；疾病预测输出每个疾病标签的 CoxPH hazard score。

SleepFM 的关键工程思想是把不规则 PSG montage 转换为统一 token 表征，并通过 LOO 多模态对比学习让不同生理模态在同一潜空间对齐。评估时不能只看训练 loss：睡眠分期应看 F1 和混淆矩阵，疾病预测应看 C-Index、固定 horizon AUROC、bootstrap 置信区间和多重检验校正后的显著性。
