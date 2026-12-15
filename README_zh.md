<p align="right"><a href="README.md">English</a> | <b>中文</b></p>

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Biopython](https://img.shields.io/badge/Biopython-1.8+-1E8449?style=for-the-badge&logo=python&logoColor=white)](https://biopython.org/)

</div>

<br/>

<h1 align="center">🧬 DNA 序列分析模型</h1>

<h3 align="center"><em>深度学习序列建模 · 基因特征提取 · 生物信息学 · CNN/LSTM/Transformer</em></h3>

<br/>

---

## 📖 项目概述

面向 DNA 序列分析的深度学习项目，利用神经网络模型对基因序列进行自动特征提取与功能预测。

### 序列分析流程

```
原始 DNA 序列 (ATCG...)
    │
    ▼
┌──────────────────┐
│  序列编码         │
│  One-Hot / k-mer │
└────────┬─────────┘
         ▼
┌──────────────────┐
│  特征提取         │
│  CNN / LSTM      │
│  卷积+池化层     │
└────────┬─────────┘
         ▼
┌──────────────────┐
│  分类/预测        │
│  Softmax / FC    │
└────────┬─────────┘
         ▼
    输出结果
```

### 技术对比

| 方法 | 优点 | 缺点 |
|------|------|------|
| BLAST 序列比对 | 准确、可解释 | 计算量大 |
| k-mer + ML | 快速 | 丢失长程信息 |
| **深度学习** | 自动特征学习 | 需标注数据 |

### 应用场景

- DNA 序列功能分类
- 启动子/增强子区域识别
- 基因突变位点检测
- 序列相似性搜索加速

---

## 🚀 快速开始

```bash
git clone https://github.com/77hu/DNA_model.git
cd DNA_model

pip install torch numpy pandas biopython scikit-learn

python train.py
```

---

## 📄 License

本项目仅供学习和研究使用。
