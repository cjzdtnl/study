# 论文研读交接卡 · Attention Is All You Need · Section 1 Introduction

- 日期：2026-12-26
- 论文：《Attention Is All You Need》（Vaswani et al., 2017，arXiv:1706.03762）
- 版本：arXiv:1706.03762v7（PDF 第 2 页）

```
【交接卡】
论文：《Attention Is All You Need》第 1 节 Introduction（arXiv:1706.03762v7，PDF 第 2 页）
核心结论（3-5 条）：
1. RNN/LSTM/GRU 把计算沿序列位置排成时间步：h_t = f(h_{t-1}, x_t)，本质串行
2. 串行性使单样本内部无法并行；序列越长越严重；显存限制跨样本 batching，无法靠大 batch 弥补
3. 分解技巧 [21]、条件计算 [32] 只提效率，不改变顺序计算的根本约束
4. 注意力能无视距离建模依赖，但此前（除极少数 [27]）都与 RNN 联用
5. 本文主张：Transformer 弃用循环、完全靠注意力建立输入输出间的全局依赖 → 更可并行；8×P100 训练 12 小时达翻译新 SOTA
关键术语：
- sequence transduction（序列转换）/ state of the art（SOTA）
- hidden state h_t、sequential computation、parallelization within training examples
- batching across examples、显存/内存约束
- attention without regard to distance、global dependencies
- eschewing recurrence、relying entirely on attention
我的疑问：（由你填写）
```
