# 论文研读交接卡 · Attention Is All You Need · Section 2 Background

- 日期：2026-12-26
- 论文：《Attention Is All You Need》（Vaswani et al., 2017，arXiv:1706.03762）
- 版本：arXiv:1706.03762v7（PDF 第 2 页）

```
【交接卡】
论文：《Attention Is All You Need》第 2 节 Background（arXiv:1706.03762v7，PDF 第 2 页）
核心结论（3-5 条）：
1. 卷积系模型（Extended Neural GPU [16]、ByteNet [18]、ConvS2S [9]）同样以减少顺序计算为目标，全位置并行；
2. 但它们的操作数随距离增长（ConvS2S 线性 O(d)、ByteNet 对数 O(log d)），远距离依赖仍难学 [12]
3. Transformer 降至常数 O(1)，albeit at the cost of —— 加权平均导致 effective resolution 下降，用 Multi-Head Attention（Sec 3.2）抵消
4. self-attention（intra-attention）定义：单条序列内部位置相互关联建模；已用于阅读理解、摘要、文本蕴含、句子表示 [4,27,28,22]
5. 记忆网络 [34] 用 recurrent attention 替代 sequence-aligned recurrence；Transformer 是首个 relying entirely on self-attention、不用 sequence-aligned RNN 或卷积的 transduction 模型（To the best of our knowledge）
关键术语：
- Extended Neural GPU / ByteNet / ConvS2S
- linear / logarithmic / constant operations
- effective resolution、averaging attention-weighted positions
- self-attention / intra-attention、recurrent attention
- end-to-end memory networks、sequence-aligned recurrence
- To the best of our knowledge
我的疑问：（由你填写）
```
