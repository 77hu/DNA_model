# DNA_model
基于CNN-Transformer的基因表达预测深度学习系统，面向拟南芥热胁迫基因表达预测。  
本项目针对基因组学场景，采用CNN局部特征提取 + Transformer长程依赖建模的混合架构，支持自监督MLM预训练和下游监督微调的完整流程。覆盖5个温度梯度（27°C-39°C），实现三分类（下调/不变/上调）和二分类（Up vs NC / Down vs NC）任务。  
项目还完整复现了DeepMind的Enformer架构（TensorFlow + Sonnet），支持多种相对位置编码。

# 时间表
#### 2025.02.08
初版项目搭建，确定CNN+Transformer混合架构  
#### 2025.02.10
完成核心模型GeneExpressionModel开发（model.py）  
#### 2025.02.12
完成DNADataset数据加载器开发（dataset.py）  
#### 2025.02.15
完成MLM预训练脚本开发（pretrain.py），实现15%随机掩码  
#### 2025.02.18
完成多分类训练脚本开发（train.py），支持5温度批量训练  
#### 2025.02.20
完成二分类训练脚本开发（train_binary.py），支持数据增强和动态阈值  
#### 2025.02.22
开发extract_genome_data.py，实现TAIR10基因组序列提取  
#### 2025.03.01
完成Enformer架构复现（enformer.py + attention_module.py）  
#### 2025.03.05
完成批量训练控制器和可视化工具  
#### 2025.06.25
整理论文参考材料（2025.06.25.661532v1.full.pdf）

# 目录
<a href="#1-项目介绍">1 项目介绍</a>  
- <a href="#关于基因表达预测">1.1 关于基因表达预测</a>  
- <a href="#目录结构">1.2 目录结构</a>  
- <a href="#依赖">1.3 依赖</a>  
- <a href="#模型结构">1.4 模型结构</a>  

<a href="#如何使用">2 如何使用</a>  
- <a href="#数据准备">2.1 数据准备</a>  
- <a href="#预训练">2.2 预训练</a>  
- <a href="#多分类训练">2.3 多分类训练</a>  
- <a href="#二分类训练">2.4 二分类训练</a>  
- <a href="#批量运行">2.5 批量运行</a>  
- <a href="#结果分析">2.6 结果分析</a>  

<a href="#统计数据">3 统计数据</a>  
- <a href="#训练数据统计">3.1 训练数据统计</a>  

<a href="#开发说明">4 开发说明</a>  

<a href="#已知问题">5 已知问题</a>  


# 1 项目介绍
## 1.1 关于基因表达预测
基因表达预测是计算生物学的核心任务，通过DNA序列本身预测基因在不同条件下的表达水平变化。传统方法依赖手工设计的特征（如motif匹配、GC含量等），而深度学习方法可以端到端学习序列特征。

目前常见的方法对比：

| 方法名称 | 相关要点 |
| ------ | ------ |
| 传统特征工程（motif/GC含量） | 依赖领域知识，特征设计耗时，泛化能力有限 |
| 简单CNN | 只能捕获局部序列模式，无法建模长程依赖 |
| 纯Transformer | 计算量大，对小规模基因组数据容易过拟合 |
| CNN+Transformer混合架构 | 本项目采用的方案，CNN提取局部motif，Transformer捕获远程调控关系 |

本项目使用**CNN塔 + Transformer Encoder + 自监督预训练**方案，支持完整的两阶段训练流程：
- Phase 1：MLM自监督预训练（mask 15%核苷酸，重建原始序列）
- Phase 2：监督微调（三分类/二分类任务）

## 1.2 目录结构
### 1.2.1 核心代码
| 序号 | 文件名称 | 说明 |
| ------ | ------ | ------ |
| 1 | `model.py` | 核心模型定义（GeneExpressionModel） |
| 2 | `dataset.py` | 多分类数据集（DNADataset） |
| 3 | `train.py` | 多分类训练脚本 |
| 4 | `pretrain.py` | MLM预训练脚本 |
| 5 | `train_binary.py` | 二分类训练脚本 |
| 6 | `extract_genome_data.py` | 基因组序列提取工具 |
| 7 | `enformer.py` | 完整Enformer模型（TensorFlow） |
| 8 | `attention_module.py` | Enformer注意力模块（TensorFlow） |

### 1.2.2 控制器与分析工具
| 序号 | 文件名称 | 说明 |
| ------ | ------ | ------ |
| 1 | `run_all_temperatures.py` | 批量训练控制器（多分类，5温度） |
| 2 | `run_all_binary.py` | 批量训练控制器（二分类，10模型） |
| 3 | `analyze_data.py` | 数据分布分析与可视化 |
| 4 | `analyze_results.py` | 训练结果分析绘图 |
| 5 | `训练步骤.txt` | 中文训练步骤说明 |

### 1.2.3 数据文件
| 序号 | 文件名称 | 说明 |
| ------ | ------ | ------ |
| 1 | `TAIR10_chr_all.fas` | 拟南芥染色体FASTA（~47MB） |
| 2 | `TAIR10_GFF3_genes.gff` | 基因注释GFF（~165KB） |
| 3 | `pretrain_genes_5k.fas` | 预训练序列（~69KB） |
| 4 | `classes_data/` | 基因表达类别标签（11个文件） |

## 1.3 依赖
```
pip install torch torchvision scikit-learn matplotlib seaborn pandas numpy tqdm
# Enformer需要额外安装
pip install tensorflow dm-sonnet
```

## 1.4 模型结构

| 序号 | 层级 | 输出形状 |
| :------: | :------: | :------: |
| 输入 | one-hot DNA序列 (B, 4, ~5000) | (B, 4, 5000) |
| 1 | Conv Stem: Conv1d(4→64, k=15) + BN + GELU + MaxPool(2) | (B, 64, 2500) |
| 2 | ConvBlock(64→128, k=5, pool=2) | (B, 128, 1250) |
| 3 | ConvBlock(128→192, k=5, pool=2) | (B, 192, 625) |
| 4 | ConvBlock(192→256, k=5, pool=1) | (B, 256, 625) |
| 5 | Permute (B,C,L) → (B,L,C) | (B, 625, 256) |
| 6 | Transformer Encoder: 4 × TransformerEncoderLayer(d=256, nhead=4, FF=625) | (B, 625, 256) |
| 7 | Global Average Pooling | (B, 256) |
| 8 | Classification Head: Linear(256→64) + ReLU + Drop(0.3) + Linear(64→num_classes) | (B, 3)或(B, 2) |
| 输出 | 分类概率 | (B, num_classes) |

# 2 如何使用
## 2.1 数据准备
基因组序列提取：
```
python extract_genome_data.py
```
从TAIR10参考基因组提取5000bp窗口序列（TSS区域 -500/+2000 + TTS区域 -2000/+500），正确处理正/负链。

## 2.2 预训练
```
python pretrain.py
```
- Mask 15%核苷酸（排除'N'碱基），替换为[0.25, 0.25, 0.25, 0.25]
- 解码器：Conv1d(256→128) → GELU → Upsample×8 → Conv1d(128→4)
- 输出：`backbone_pretrained_final.pth`

## 2.3 多分类训练
```
python train.py --temperature 27 --pretrained_path backbone_pretrained_final.pth
```
- AdamW优化器，lr=1e-4，ReduceLROnPlateau调度
- 平衡类权重（sqrt平滑），CrossEntropyLoss
- 早停（patience=5），最多50轮

## 2.4 二分类训练
```
python train_binary.py --temperature 27 --task UP --pretrained_path backbone_pretrained_final.pth
```
- CosineAnnealingLR调度，lr=5e-5
- 数据增强：随机反向互补（训练集50%概率）
- 动态阈值搜索（0.1-0.95，步长0.05）最大化F1
- 支持`--freeze_backbone`冻结主干

## 2.5 批量运行
```
python run_all_temperatures.py   # 5温度 × 三分类 = 5个模型
python run_all_binary.py         # 5温度 × 2任务 = 10个模型
```

## 2.6 结果分析
```
python analyze_data.py      # 基因分布 + 序列长度 + GC含量
python analyze_results.py   # 训练/验证Loss和Accuracy曲线
```

# 3 统计数据
## 3.1 训练数据统计
| 任务 | 模型数 | 输出目录 |
| ------ | ------ | ------ |
| 多分类（三分类） | 5个（27/30/33/36/39°C） | `final_results/` |
| 二分类（UP/DOWN） | 10个（5温度 × 2任务） | `binary_results/` |
| 预训练 | 1个 | `backbone_pretrained_final.pth` |
| 输出文件 | 100+个 | 模型权重(.pth) + 训练历史(.json) + 可视化(.png) |

# 4 开发说明
- CNN塔捕获局部序列模式（motifs、k-mers），Transformer捕获长程基因组依赖
- 支持`return_embedding=True`接口，用于中间特征提取
- Enformer完整复现：11层Transformer + 8头注意力 + 6种相对位置编码

# 5 已知问题
1. Enformer需要TensorFlow + Sonnet，与PyTorch模型不兼容，需要单独环境
2. 序列长度固定为5000bp，更长序列需要截断
3. GPU内存不足时，可减少batch_size或冻结backbone
