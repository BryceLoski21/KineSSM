# KineSSM

基于骨骼姿态的康复动作分析实验代码仓库。仓库包含以下内容：

- 三个公开数据集（KIMORE、UI-PRMD、EHE）上的全部训练实验代码，覆盖动作识别（分类）与动作质量评估（回归）两类任务；
- 每个实验目录均可独立运行，包含训练/测试脚本、数据加载代码、训练权重与结果记录；
- `Demo/` 提供自包含的推理示例，不依赖任何训练代码即可直接运行。

对应论文：**KineSSM: Body-Structure-Aware State Space Learning for Pose-Based Rehabilitation Assessment**

数据集不随仓库分发，请按各数据集的官方发布条款自行获取，详见下文。

## 目录结构

```text
KineSSM/
|-- README.md
|-- Demo/                          # 自包含推理示例（UI-PRMD 十类动作识别）
|   |-- KineSSM.py                 # 网络定义
|   |-- best.pt                    # 预训练权重
|   |-- demo.py                    # 命令行推理入口
|   |-- requirements.txt           # 推理依赖清单
|   `-- README.md                  # 输入格式与类别说明
|-- EHE_CLS/
|   `-- main/                      # EHE 动作识别（6 类，五折交叉验证）
|       |-- KineSSM.py
|       |-- train.py
|       |-- Build_Dataset.py
|       |-- data_processing.py
|       |-- checkpoints/           # 各折最优权重
|       `-- results.txt
|-- KIMORE_CLS/
|   `-- main/                      # KIMORE 动作识别（5 类）
|       |-- KineSSM.py
|       |-- train.py
|       |-- Build_Dataset.py
|       |-- data_processing.py
|       |-- checkpoints/
|       `-- results.txt
|-- KIMORE_REG/
|   |-- ex1/                       # KIMORE 练习 1 的动作质量回归
|   |-- ex2/                       # 练习 2
|   |-- ...                        # （共 5 个练习，目录结构相同）
|   `-- ex5/                       # 练习 5
|-- UI-PRMD_CLS/
|   `-- main/                      # UI-PRMD 动作识别（10 类）
|       |-- KineSSM.py
|       |-- train.py
|       |-- Build_Dataset.py
|       |-- data_processing.py
|       |-- checkpoints/
|       `-- results.txt
`-- UI-PRMD_REG/
    |-- ex1/                       # UI-PRMD 练习 1 的动作质量回归
    |-- ex2/                       # 练习 2
    |-- ...                        # （共 10 个练习，目录结构相同）
    `-- ex10/                      # 练习 10
```

## 实验目录说明

除 `Demo/` 外，每个实验目录（如 `UI-PRMD_REG/ex1/`）内部结构一致，各文件作用如下：

- `KineSSM.py`：网络定义，供 `train.py` 导入；
- `train.py`：训练、验证与测试入口。全部超参数和数据路径集中在文件顶部的
  `TrainingConfig` 类中，直接运行即可完成一次完整实验；
- `Build_Dataset.py`：读取原始数据并完成数据集划分与 DataLoader 构建。KIMORE 与
  UI-PRMD 的实验按 80% / 10% / 10% 划分训练 / 验证 / 测试；EHE 的实验使用数据集
  自带的五折划分（训练折合并后再按 80% / 20% 划分训练 / 验证）；
- `data_processing.py`：原始数据文件的读取与整理；
- `checkpoints/`：训练过程中验证指标最优的模型权重（`EHE_CLS` 按交叉验证的每一折
  单独保存）；
- `results.txt`：测试集指标记录（分类为 Accuracy / F1 等，回归为 MAE / RMSE）；
- `checkLabel.py`、`test_groups.py`：标签与关节分组的辅助检查脚本（仅部分目录提供）。

`EHE_CLS/main/train.py` 与其余实验的区别：它会依次执行五折交叉验证，每一折独立
训练、保存权重并记录该折指标，运行结束后在 `results.txt` 中输出各折结果及汇总
（均值 ± 标准差）。

## 环境准备

- Python 3 与 PyTorch（GPU 版本，需与 CUDA 匹配）；
- `mamba-ssm`：Windows 原生环境支持不完整，建议在 Linux 或 WSL 中安装与运行
  （`KIMORE_REG` 各目录下的 `requirements.txt` 附有 WSL 路径说明）；
- 其他依赖：`numpy`、`pandas`、`scikit-learn`。

安装示例：

```bash
pip install numpy pandas scikit-learn torch mamba-ssm
```

若在 WSL 中运行，可直接访问 Windows 磁盘（`/mnt/c` 对应 `C:\`，`/mnt/d`
对应 `D:\`），实验代码中的默认数据路径即按此方式书写。

## 数据集

KIMORE、UI-PRMD、EHE 三个数据集均不随仓库分发，请根据各自论文的发布条款获取，
并整理为各实验 `data_processing.py` 可读取的格式。

数据路径由各实验 `train.py` 中 `TrainingConfig.data_dir` 指定，运行前修改为本机
实际路径即可。各实验的默认值如下（作者环境下的 WSL 路径，仅供参考）：

| 实验 | 默认 data_dir |
| --- | --- |
| `EHE_CLS/main` | `/mnt/d/Code/EHE/egcnplusplus/EHE_dataset/elderlyhome` |
| `KIMORE_CLS/main` | `/mnt/d/Code/NewDataset` |
| `KIMORE_REG/exN` | `/mnt/d/Code/NewDataset/exN`（N = 1..5） |
| `UI-PRMD_CLS/main` | `/mnt/d/Code/Data and Scores csv` |
| `UI-PRMD_REG/exN` | `/mnt/d/Code/Data and Scores csv`（N = 1..10） |

## 使用方法

### 训练与评估

进入任一实验目录，修改 `TrainingConfig.data_dir` 后运行 `train.py`。例如：

```bash
cd UI-PRMD_REG/ex1
# 编辑 train.py，将 TrainingConfig.data_dir 改成本机数据路径
python train.py
```

运行完成后：

- 最优权重保存在 `checkpoints/` 下；
- 测试指标写入 `results.txt`。

`EHE_CLS` 一次运行即完成五折交叉验证，无需重复启动：

```bash
cd EHE_CLS/main
python train.py
```

### Demo 推理

`Demo/` 是一个自包含的 UI-PRMD 十类动作识别示例，包含预训练权重、网络定义、
推理脚本与依赖清单：

```bash
cd Demo
pip install -r requirements.txt
python demo.py --input path/to/sample.npy
```

支持的输入包括：形状为 `(T, 39, 3)`、`(3, T, 39)` 或批量形式的 NumPy 文件，以及
展平的 UI-PRMD CSV 文件（需通过 `--frames` 指定帧数）。`--top-k`（输出前 k 个
预测）、`--device`（cpu / cuda）、`--weights`（指定其他权重）等参数的完整说明及
类别映射见 [`Demo/README.md`](Demo/README.md)。

## 引用

引用信息将在论文发表后补充，现阶段请以论文标题引用：

> KineSSM: Body-Structure-Aware State Space Learning for Pose-Based Rehabilitation Assessment
