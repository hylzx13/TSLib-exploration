# Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting

> 标准 Transformer 做长序列预测有三座大山：O(L²) 的注意力计算、O(N·L) 的编码器内存、以及逐步解码的累积误差。Informer 用 ProbSparse 自注意力 + 蒸馏 + 生成式解码一口气把三座山全推平了。

---

## 1. 论文元数据

| 字段 | 内容 |
|-------|---------|
| **标题** | Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting |
| **作者** | Haoyi Zhou, Shanghang Zhang, Jieqi Peng, Shuai Zhang, Jianxin Li, Hui Xiong, Wancai Zhang (北航、UC Berkeley、罗格斯大学等) |
| **发表** | AAAI 2021 (Best Paper Award) |
| **日期** | 2021 |
| **关键词** | ProbSparse Self-Attention, Self-Attention Distilling, Generative Decoder, Long Sequence Time-series Forecasting, O(L log L) Complexity |
| **代码** | https://github.com/zhouhaoyi/Informer2020 |
| **阅读日期** | 2026-05-24 |

---

## 2. 核心贡献

### 一句话总结
Informer 针对长序列时间序列预测（LSTF）场景，提出三个互相配合的改进——(1) 基于 KL 散度稀疏度量选出"有用 query"的 ProbSparse 注意力，(2) 在编码器层间插入蒸馏层逐层减半序列长度，(3) 生成式一次输出整个预测序列的解码器——把复杂度从 O(L²) 降到 O(L log L)，同时解决了累积误差问题。

### 有什么特别的
- **填了什么坑**：标准 Transformer 做长序列预测有三个核心痛点——注意力矩阵是 O(L²) 的、堆叠多层的激活值内存是 O(N·L) 的、逐步自回归解码既慢又有累积误差。之前的方法（Reformer、Sparse Transformer 等）主要解决注意力复杂度，但都忽略了后两个问题，且不是专门为时间序列预测设计的。
- **创新的本质**：三项创新都属于"对 Transformer 的精准外科手术"而非架构革命——(1) 通过观察注意力权重的长尾分布特征，发现很多 query 的点积接近均匀分布（即"惰性 query"），只需对少数"活跃 query"计算完整注意力即可；(2) 蒸馏层用 MaxPooling 剪枝，简单粗暴但有效；(3) 生成式解码借鉴了 NLP 中"非自回归生成"的思想，直接一次性输出所有预测位置。
- **为什么前人没做到**：之前的高效 Transformer（Reformer, Linformer 等）都是通用架构，没有利用时间序列的特有结构。Informer 直接从时间序列注意力模式的统计特性出发设计稀疏机制——那个"长尾分布"的观察才是整篇论文的支点。

### 定位
- **Before this paper**：长序列时间序列预测要么用 RNN/CNN 模型（捕捉长程依赖能力弱），要么用标准 Transformer（算不动长序列），要么用轻量级稀疏 Transformer（没考虑时间序列特性）。
- **After this paper**：时间序列预测正式进入"高效 Transformer"时代。Informer 成为该领域的基准模型，直接催生了 Autoformer、FEDformer、PatchTST 等一系列后续工作。AAAI 2021 最佳论文奖也证明了 LSTF 问题本身的重要性。

---

## 3. 方法深度剖析

### 3.1 整体流程

```
输入序列 (L_x 个历史时间点)                [B, L_x, d]
    ↓
Encoder: ProbSparse Self-Attention + Distilling
    ├── EncoderLayer 1: ProbSparse Attention → FFN          输出长度 L_x
    ├── ConvLayer 1 (Distilling): Conv1d → MaxPool1d        输出长度 L_x/2
    ├── EncoderLayer 2: ProbSparse Attention → FFN          输出长度 L_x/2
    ├── ConvLayer 2: Conv1d → MaxPool1d                     输出长度 L_x/4
    └── ...                                                 最终输出 L_x/2^(N-1)
    ↓
Decoder: ProbSparse Self-Attention + Cross-Attention + Generative
    输入 = [L_token 个最近已知标记; L_y 个零占位符]
    ↓
一次前向 → 取出最后 L_y 个输出 → 预测序列  [B, L_y, d]
```

### 3.2 关键模块

#### 模块一：ProbSparse Self-Attention

**解决什么问题？**
标准自注意力中，每个 query 要与所有 L 个 key 计算点积——O(L²) 的计算和内存。但论文发现：**注意力分数呈现明显的长尾分布**——少数 query 的注意力分布远离均匀分布（很"尖锐"，真正在关注特定的几个 key），大多数 query 的注意力分布接近均匀分布（很"平坦"，什么 key 都关注一点，等于什么都没关注）。这些"惰性 query"计算出来也没用。如果只对少数"活跃 query"算完整注意力，其余 query 直接用全局平均 V 作为近似输出，就能大幅降低计算量。

**怎么设计的？**
1. **稀疏度量 M(q_i, K)**：定义 M(q_i, K) = max_j{q_i · k_j^T / √d} − (1/L_K) Σ_j q_i · k_j^T / √d。这个公式的本质是衡量 query 的注意力分布与均匀分布的差距——第一项是最大值，第二项是平均值。如果某个 query 对各个 key 的注意力都一样，那么 max ≈ mean，M 接近 0；如果某个 query 只对特定几个 key 特别关注，max >> mean，M 很大。这正是 KL 散度的一个上界近似（论文证明了这一点）。
2. **采样近似**：精确计算 M 需要完整的 QK^T（又是 O(L²)！），所以对每个 query 只随机采样 U = c·ln L_Q 个 key 来近似计算 M。理论分析表明这种近似的误差是可控的。
3. **选 top-u 个活跃 query**：对所有 query 按 M 值排序，只取前 u = c·ln L_Q 个作为"活跃 query"。只有这 u 个 query 才与所有 key 做完整点积。
4. **其余 query 用全局平均替代**：不活跃的 query 直接用 V 的全局均值（或因果注意力下的累积均值）作为输出。

最终复杂度：O(L_Q ln L_K) 个点积 + O(L_K ln L_Q) 个点积 ≈ O(L log L)。

**为什么这个设计？**
- 相比 Reformer 的 LSH（用随机哈希分桶），ProbSparse 是从数据本身的统计特性筛选 query，不依赖外部哈希函数，对时间序列的数值不稳定性更鲁棒。
- 相比标准注意力，直接跳过了大量"算出来也没用"的注意力计算。
- 采样而不是完整计算 M——虽然采样引入了随机近似，但 n_heads 的多样性和 ln L_K 的采样量保证了近似的质量。

#### 模块二：Self-Attention Distilling

**解决什么问题？**
即使注意力本身是 O(L log L)，堆叠 N 层编码器的内存占用仍然是 O(N·L·d_model)。且多层自注意力会不断提取和重组特征，前半段和后半段的特征可能会有大量冗余。

**怎么设计的？**
在每两个 EncoderLayer 之间插入一个蒸馏层（Conv1d + ELU + MaxPool1d，stride=2），将序列长度逐层减半：
```
第1层: L → 第2层: L/2 → 第3层: L/4 → ...
```
蒸馏层用 1D 卷积在时间维度上提取主导特征，然后 MaxPooling 下采样。

**为什么这个设计？**
- 逐层减半比一次性池化更平滑，保留了层次化的特征提取能力。
- 相当于一个特征金字塔：浅层有细粒度局部特征，深层有粗粒度全局特征。深层通过 Cross-Attention 传给 Decoder 时，同时包含了多尺度的表示。
- 加法简单，且对时间序列预测特别有效（序列越长，冗余越多，剪枝越有效）。

#### 模块三：Generative Style Decoder

**解决什么问题？**
传统 Transformer 预测采用"动态解码"（dynamic decoding）：先预测 t+1，把 t+1 的预测值拼回输入再预测 t+2……直到 t+L_y。这有两个问题：(1) **速度慢**——需要 L_y 次前向传播；(2) **累积误差**——t+1 的预测误差会影响 t+2，以此类推，越远越偏。对于 LSTF（如预测未来 168 个点），累积误差会毁掉中远距离的预测。

**怎么设计的？**
一次前向输出整个预测序列。Decoder 的输入格式为：
```
X_de = {X_token, X_0} = [已知序列的最后 L_token 个点; 长度为 L_y 的全零占位符]
```
其中 L_token 是输入给 Decoder 的先验标记（通常取历史序列的后半段），L_y 的零占位符是需要填充的预测长度。通过一次前向传播，模型直接从输出中取出最后 L_y 个位置作为预测结果。零占位符的作用是提供位置锚点——模型知道这些位置"应该"填上预测值。

**为什么这个设计？**
- 区别于 NLP 的"Teacher Forcing + 自回归推理"范式——时间序列预测没有可变长度的"句子"需要逐 token 生成，预测长度是固定的，天然适合非自回归方案。
- 一次前向传播避免了 L_y 倍的计算量，对于长预测（如 720 点）至关重要。
- 零占位符是"位置标记"而非"数值填充"，模型学会忽略占位符的具体值而利用位置编码来推断输出。
- CSC（Causal Self-attention with a Mask）保证了 Decoder 的 self-attention 中，每个预测位置不能看到未来的预测位置，防止信息泄漏。

### 3.3 核心公式

**稀疏度量（Query Sparsity Measurement）：**
```
M(q_i, K) = max_j {q_i · k_j^T / √d} − 1/L_K · Σ_j q_i · k_j^T / √d
```
直觉：M 越大→该 query 的注意力越"尖锐"→越应该保留。M 趋近于 0→该 query 的注意力接近均匀分布→可以丢掉。

**ProbSparse 注意力：**
```
A(Q, K, V) = softmax(Q̄ · K^T / √d) · V
```
其中 Q̄ 是选出的 top-u 个活跃 query（u = c·ln L_Q），其余 query 的输出直接取 V 的均值。

**蒸馏操作：**
```
X_{j+1}^{t} = MaxPool(ELU(Conv1d([X_j^{t}]_{AB})))
```
其中 [·]_{AB} 表示注意力块的输出。

**生成式解码器输入：**
```
X_{de}^{t} = Concat(X_{token}^{t}, X_{0}^{t})
X_{token}^{t} ∈ R^{L_token × d_model}   (已知序列标记)
X_{0}^{t} ∈ R^{L_y × d_model}           (待预测占位符)
```

### 3.4 设计决策与权衡

| 设计选择 | 更简单的替代方案 | 代价 | 我会同样选吗？ |
|---------|----------------|------|:---:|
| ProbSparse (基于 M 度量) | 固定窗口/膨胀注意力 | 需要额外采样和 top-k 选择，增加代码复杂度 | ✓ 数据驱动的筛选比固定模式更灵活 |
| 采样 U 个 key 来近似 M | 直接算所有 L 个点积来求 M | 近似误差（理论上可控），采样方差 | ✓ 不采样就变回 O(L²) 了，近似是必要的 |
| MaxPool 蒸馏而非 Attention 蒸馏 | 无蒸馏，或 conv stride=1 | 可能丢掉一些细节信息 | ✓ 时间序列的长程趋势比细节更重要 |
| 生成式一次输出 | 自回归逐步预测 | 不能根据中间预测调整后续预测 | ✓ 累积误差是 LSTF 的致命伤 |
| 零占位符而非学习占位符 | 可学习的占位向量 | 零占位符自身不带信息，完全依赖位置编码 | ✓ 简单且效果足够好 |

---

## 4. 实验

### 4.1 实验设置

- **数据集**：
  - **ETT (Electricity Transformer Temperature)**：2 年、每 15 分钟采样的变压器数据（含油温 + 6 个电力负荷特征）。4 个子集：ETTh1、ETTh2（1 小时粒度）、ETTm1、ETTm2（15 分钟粒度）。
  - **ECL (Electricity Consuming Load)**：321 个客户 2 年的用电量。
  - **Weather**：美国 1600 个站点的 4 年气象数据。
- **预测长度**：{1d, 2d, 7d, 14d, 30d, 40d}（对应 ETT 的 {24, 48, 168, 336, 720, 960} 个时间步）。
- **指标**：MSE（均方误差）、MAE（平均绝对误差）。MSE 对大误差更敏感，MAE 更鲁棒且可解释。
- **基线**：ARIMA、Prophet、LSTMa、DeepAR、LSTNet、LogTrans、Reformer。注意 LogTrans 是 Informer 团队的前序工作（用卷积自注意力处理局部性）。
- **实现细节**：Adam 优化器，初始学习率 1e-4，每 epoch 减半，Early Stopping（10 epochs），batch size 32。Informer 默认配置：3 层编码器 + 2 层解码器，d_model=512，8 头注意力，factor=5。

### 4.2 主要结果

**Informer 在所有预测长度和数据集上一致优于所有基线**（Table 2-3）：
- 在 ETTh1 的 720 点预测上，Informer 的 MSE=0.277，相比 LogTrans（0.330）降低了 ~16%，相比 Reformer（2.633）降低了近一个数量级。
- 在 Weather 数据集上表现尤其突出——720 点预测的 MSE 从 LogTrans 的 0.458 降到 0.345。
- **ARIMA 表现很差**——长预测窗口下，差分法无法捕捉复杂的长期依赖。
- **Reformer 表现不佳**——它的 LSH 注意力是为 NLP 长文本设计的，时间序列的数值相似性不等于时间相似性（时间和数值是两个维度）。

**关键对比实验**（Table 5，不同模块的消融）：
- 标准 Transformer → Informer：MSE 降 20%+ 同时训练时间减少。
- ProbSparse 单独比 Full Attention 在 MSE 上相近但速度快。
- 蒸馏使内存占用大幅下降（尤其是长序列时）。
- 生成式解码器 vs 动态解码：MSE 几乎不变但推理速度快了 N 倍。

**推理速度**（Figure 5）：在 192→720 配置下，Informer 的单次推理时间几乎不随预测长度增长，而动态解码线性增长。

### 4.3 消融实验

- **factor 参数消融**：factor 控制采样率 u = c·ln L。太小→选太少活跃 query→信息不足；太大→接近全注意力。实验显示 factor=5 是最佳平衡点。
- **蒸馏层数消融**：2 层蒸馏（序列减半两次）在大多数数据集上最优。蒸馏太多会导致特征粒度太粗。
- **L_token 消融**：Decoder 输入中已知 token 的数量。L_token 太小→模型缺乏足够的先验信息；太大→模型倾向于复制已知部分。最优值约为 L_y（预测长度）的一半。
- **自注意力图谱可视化**（Figure 4 最有力证据）：将所有 query 按 M 值排序后可视化注意力矩阵——高频 query 的注意力分布确实非常"尖锐"，低频 query 确实接近均匀分布。长尾分布在所有数据集上都稳定出现。

---

## 5. 局限性与未来工作

### 作者自述的局限
- 实验限于常规的多变量时间序列预测，没有在金融、交通流量等更广泛的长尾领域上验证。
- ProbSparse 的有效性依赖于"注意力分布确实是长尾的"这一经验假设，作者没有给出该假设失败的反例。

### 我的评估
- **最大隐患**：ProbSparse 用均匀分布的 query 的输出来近似"惰性 query"——这在静态统计意义下可行，但万一某些"惰性 query"对应的时间点恰好是关键转折点（如突变、异常点），它们的近似替代会掩盖关键信息。换句话说，"均匀注意"≠"不重要"。
- **蒸馏层的粗糙假设**：MaxPool 蒸馏本质是"后续层每个位置代表前面层的一段区间"，这个假设在周期性信号上成立（同一周期内的点相似），但在非平稳、非周期性数据上可能丢失细节。
- **零占位符的局限性**：零占位符完全依赖位置编码来区分"已知"和"待预测"，在极端长预测（L_y >> L_token）下，位置信息可能不足以支撑准确预测。
- **没有考虑变量间依赖**：Informer 的多变量处理是标准做法——所有变量通道独立处理。后续工作（如 Crossformer、iTransformer）发现变量间的显式建模对多变量预测至关重要。


## 6. 个人反思

### 从中学到了什么
- **统计观察驱动设计**：Informer 最精妙的部分不是复杂的数学推导，而是那个"注意力分布长尾图"的简单观察。一个好的 empirical observation 胜过十页公式。这是做研究的典范——先发现现象，再设计方法，而不是反过来。
- **"三个问题一起解决"的反直觉**：通常论文解决一个问题，Informer 同时解决注意力复杂度、内存占用和推理速度。三项设计互相配合（ProbSparse 减计算 + 蒸馏减内存 + 生成式解码加速），形成系统级优化。这种"整体思维"值得学习。
- **生成式解码是一个"观念转变"**——不是改进自回归，而是直接抛弃自回归。在 NLP 领域这件事是后来才发生的（非自回归生成在机器翻译中），Informer 很早就认识到了时间序列预测不需要自回归。

### 与其他工作的关联
- **前身**：LogTrans（作者自己的 NeurIPS 2019 论文）提出了卷积自注意力，Informer 是 LogTrans 的升级版，从"改进注意力模式"升级为"系统性地重新设计 Transformer 架构"。
- **竞争者**：与 Reformer（ICLR 2020）、Longformer（2020）同期——但它们面向 NLP 长文本，Informer 是时间序列专用设计。
- **后续**：直接启发了 Autoformer、FEDformer；生成式解码的思想被 Pyraformer、DLinear 等广泛采用。

### 仍然不清楚的问题
- ProbSparse 的稀疏度量 M 和最终的预测误差之间有没有可以被数学描述的关系？（比如，丢掉 M < ε 的 query 带来的误差上界是多少？）
- 如果输入序列本身很短（L ≤ 96），ProbSparse 还有意义吗？u = c·ln L 在 L 不大时会退化到接近全注意力。
- 蒸馏层在什么条件下会"有害"？（数据极短、变化极快？）

---

