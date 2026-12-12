# DFP-DTransNILM

基于双频物理先验与特征解耦的轻量 Transformer 非侵入式负荷分解模型。

本仓库是论文《基于双频物理先验与特征解耦的轻量 Transformer 负荷分解方法研究》的官方开源实现。

## 方法概述

模型针对负荷分解中的四个问题分别给出对应设计：

| 问题 | 设计 |
|---|---|
| 不同电器物理特征异质（微波炉瞬态 vs 冰箱稳态） | **双频物理先验注入**：一阶差分刻画功率阶跃、滑动平均刻画稳态包络，与原序列构成三通道物理张量 |
| 长序列建模易丢失局部细节、注意力二次复杂度高 | **轻量 Transformer + 四路多尺度池化**：步长卷积将序列长度减半，中心切片/全局最大/差分极值/注意力池化并行聚合 |
| 多任务共享预测层导致梯度冲突 | **物理特征解耦路由 + SGN 因果门控**：瞬态分量仅服务于状态判别，稳态分量由两分支共享；以状态概率约束功率输出 |
| 数据零膨胀与长尾分布 | **代价敏感加权损失**：按开启样本稀缺程度对回归项加权 |

模型参数量 0.627 M，计算量 62.34 MFLOPs。

## 主要结果

| 数据集 | F1/% | MAE/W | NEP |
|---|---|---|---|
| UK-DALE | 80.23 | 10.64 | 0.5201 |
| REDD | 64.11 | 20.86 | 0.6319 |

## 环境依赖

```
Python 3.8+
TensorFlow 2.9.0
PyTorch 1.12+      # 仅用于数据加载与随机种子设置
numpy 1.23.1
pandas 2.0.3
scikit-learn 1.3.2
```

安装：

```bash
pip install -r requirements.txt
```

## 数据准备

原始数据集体积较大，本仓库不直接提供。**经过统一预处理与划分、可直接用于训练和测试的数据**已上传至夸克网盘：

**下载地址：https://pan.quark.cn/s/8c528d2e4466**

下载完成后，将压缩包解压至项目根目录，保持如下结构：

```
DFP-DTransNILM/
├── data/
│   ├── UK_DALE/        # UK-DALE 低采样率数据（1/6 Hz）
│   └── REDD/           # REDD 数据
├── train_ukdale_mymodel.py
└── ...
```

数据路径在训练脚本顶部配置，默认为相对路径：

```python
UKDALE_DATA_ROOT = "./data/UK_DALE"
```

如数据存放在其他位置，修改这一行即可（REDD 脚本对应 `REDD_DATA_ROOT`）。

> 数据说明：原始数据分别来自 UK-DALE 与 REDD 两个公开数据集，网盘中的版本已按本文的窗口构造、归一化与训练/验证/测试划分方式完成预处理。若需原始数据，请访问 UK-DALE 与 REDD 的官方发布页面。

## 代码结构

```
DFP-DTransNILM/
├── config.py                 # 参数解析与预处理参数（cutoff / threshold / min_on / min_off）
├── UKDALE_Parser.py          # UK-DALE 解析与滑窗构造
├── REDD_Parser.py            # REDD 解析与滑窗构造
├── NILM_Dataset.py           # 数据集封装
├── Pretrain_Dataset.py       # 预训练数据集封装
├── train_ukdale_mymodel.py   # UK-DALE 训练与测试
├── train_redd_mymodel.py     # REDD 训练与测试
├── requirements.txt
└── README.md
```

## 训练与测试

```bash
# UK-DALE
python train_ukdale_mymodel.py

# REDD
python train_redd_mymodel.py
```

脚本会依次遍历该数据集下的全部电器，为每个电器单独训练、测试，并把模型与指标保存到输出目录：

```
outputs/
└── ukdale/
    ├── fridge/
    │   ├── best_model.keras
    │   └── metrics.json
    ├── kettle/
    └── ...
```

## 关键超参数

| 参数 | 取值 | 说明 |
|---|---|---|
| `WINDOW_SIZE` | 480 | 输入窗口长度（1/6 Hz 采样下约 48 分钟） |
| `BATCH_SIZE` | 32 | 批大小 |
| `EPOCHS` | 50 | 训练轮次 |
| `LEARNING_RATE` | 0.001 | Adam 初始学习率 |
| 早停 | 15 | 验证集 MAE 连续 15 轮不下降则停止 |
| `embed_dim` | 64 | 编码器隐藏维 |
| `num_heads` | 4 | 注意力头数 |
| `d_ff` | 128 | 前馈网络宽度（2×） |

各电器的过采样比例、样本权重指数与分类损失权重在 `train_*_mymodel.py` 的 `CONF` 字典中按电器分别设置。

## 复现说明

- 训练/验证/测试划分：UK-DALE 用房屋 1、3、4、5 训练、房屋 2 测试；REDD 用房屋 2–6 训练、房屋 1 测试。训练房屋内按时间顺序前 85% 为训练集、后 15% 为验证集。
- 结果可能因硬件、TF 版本与随机种子有轻微浮动，本仓库报告的是论文中的数值。
- 计算量按逐层解析统计，显式计算注意力二次项。

## 引用

如果本代码对你有帮助，请引用：

```bibtex
@article{he2026dfp,
  title   = {基于双频物理先验与特征解耦的轻量 Transformer 负荷分解方法研究},
  author  = {何敬洋 and 章永龙},
  journal = {计算机科学与探索},
  year    = {2026},
  note    = {in press}
}
```

## 许可

本项目仅供学术研究使用。如需商用请联系作者。

## 联系方式

745051742@qq.com
