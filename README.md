<h1 align="center">🧬 DNA_model — Deep Learning for Plant Gene-Expression Prediction</h1>

<p align="center">
  <b>A PyTorch CNN + Transformer model that predicts gene-expression class directly from DNA sequence, across multiple temperature conditions, using Arabidopsis (TAIR10) genomic data</b><br>
  <em>1D-CNN feature extraction · Transformer long-range modeling · multi-class expression prediction · Enformer reference</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Scikit--learn-metrics-F7931E?logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Genomics-Arabidopsis_TAIR10-1E8449?logoColor=white" alt="Genomics">
</p>

<p align="center">
  <b>English</b> | <a href="README_zh.md">中文文档</a>
</p>

---

## What is DNA_model?

**DNA_model** is a **deep-learning model for predicting gene expression directly from DNA sequence**. Given a gene's genomic sequence (one-hot encoded over ~5000 bp), a hybrid **CNN + Transformer** network (`GeneExpressionModel`) classifies the gene into one of **three expression states** — up-regulated, down-regulated, or not-expressed — and the project studies how this prediction varies across **multiple temperature conditions** (27 / 30 / 33 / 36 / 39 °C). The convolutional stem and tower extract local sequence motifs, while a Transformer encoder captures long-range regulatory interactions. Data is derived from the **Arabidopsis thaliana TAIR10** genome annotation. The repository also includes DeepMind's **Enformer** (TensorFlow) as an architectural reference, plus binary-classification and pretraining variants.

## ✨ Key Features

- 🧠 **Hybrid CNN + Transformer architecture** — a 1D-convolutional stem (4 → 64 channels) and conv tower (64 → 128 → 192 → 256) extract local motif features, then a Transformer encoder models long-range dependencies before the classification head.
- 🌡️ **Multi-temperature expression study** — gene sets labeled up/down-regulated at five temperatures (27–39 °C), with `run_all_temperatures.py` sweeping conditions and `run_all_binary.py` running binary up-vs-down variants.
- 🌱 **Arabidopsis TAIR10 genomics** — sequences and gene classes derived from the TAIR10 GFF3 annotation; `extract_genome_data.py` and `dataset.py` build the one-hot sequence dataset.
- 📐 **Rigorous training harness** — `train.py` with fixed seeds for reproducibility, class-weight balancing for imbalanced expression classes, and multi-class metrics (accuracy, macro/weighted F1, ROC-AUC OvR, confusion matrix).
- 🔬 **Enformer reference** — includes the DeepMind Enformer TensorFlow implementation and an attention module for comparison with the state of the art in sequence-based expression prediction.

## 🚀 Quick Start

```bash
git clone https://github.com/77hu/DNA_model.git
cd DNA_model

pip install torch numpy pandas scikit-learn biopython

# prepare sequences from the TAIR10 annotation, then train:
python train.py                 # 3-class expression prediction
python train_binary.py          # binary (up vs down) variant
python run_all_temperatures.py  # sweep all temperature conditions
```

## 🏗️ Model Architecture

```
DNA sequence (one-hot, 4 × ~5000)
   ▼  Stem: Conv1d(4→64, k=15) + BatchNorm + GELU + MaxPool
   ▼  Conv tower: ConvBlock(64→128→192→256) with BN/GELU/pool
   ▼  Permute → Transformer encoder (long-range interactions)
   ▼  Classification head → 3 classes {up, down, none-expressed}
```

## 📁 Project Structure

```
DNA_model/
├── model.py                 # ★ GeneExpressionModel (CNN + Transformer)
├── attention_module.py      # attention building blocks
├── dataset.py               # DNA sequence dataset (one-hot encoding)
├── extract_genome_data.py   # build sequences from TAIR10 GFF3
├── train.py                 # 3-class training (seeds, class weights, metrics)
├── train_binary.py          # binary classification variant
├── pretrain.py              # pretraining routine
├── run_all_temperatures.py  # multi-temperature sweep
├── run_all_binary.py        # binary sweep
├── analyze_data.py / analyze_results.py
├── enformer.py              # DeepMind Enformer (TensorFlow reference)
├── classes_data/            # up/down gene lists per temperature + none-expressed
├── TAIR10_GFF3_genes.gff    # Arabidopsis genome annotation
└── Copy_of_enformer_training.ipynb
```

## 🛠️ Tech Stack

`Python 3.10+` · `PyTorch` (Conv1d, TransformerEncoder) · `scikit-learn` (metrics, class weights) · `Biopython` · `NumPy` / `pandas` · TensorFlow (Enformer reference) — computational genomics, gene expression prediction, DNA sequence modeling, CNN-Transformer, plant genomics, Arabidopsis, deep learning for biology.

## ❓ FAQ

### What exactly does the model predict?

Given a gene's DNA sequence, it predicts the gene's **expression class** — up-regulated, down-regulated, or not-expressed — rather than a continuous expression value. Separate runs study this classification at different growth temperatures.

### Why combine CNN and Transformer?

Convolutional layers efficiently detect short local sequence motifs (promoter/enhancer-like signals), while the Transformer captures long-range interactions across the sequence — the same intuition behind models like Enformer. The hybrid gets local feature extraction and global context in one network.

### What organism and data are used?

*Arabidopsis thaliana*, using the **TAIR10** GFF3 gene annotation. Gene classes per temperature are provided under `classes_data/`, and `extract_genome_data.py` builds the one-hot sequence inputs.

## 📄 License

For learning and research purposes. Enformer code is © DeepMind, Apache-2.0. © [77hu](https://github.com/77hu)

---

<p align="center">
  If this reference implementation helped your research, a ⭐ star helps others find it.<br>
  <sub><a href="README_zh.md">中文文档（注：原中文 README 为通用模板，以本英文说明与实际代码为准）</a></sub>
</p>
