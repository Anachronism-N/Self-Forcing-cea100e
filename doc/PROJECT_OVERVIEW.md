# Self-Forcing-Ultra 项目概述

## 1. 项目简介

Self-Forcing-Ultra 是基于 Self-Forcing-Plus 的进化版本，专注于步骤蒸馏 (Step Distillation) 和 CFG 蒸馏 (CFG Distillation) 技术，用于高效的视频生成模型训练和推理。

### 1.1 核心技术

- **模型规模**: 支持 1.3B 和 14B 参数的大规模视频生成模型
- **生成类型**: T2V (文本到视频) 和 I2V (图像到视频)
- **训练方法**: 步骤蒸馏、CFG 蒸馏、DMD (Distribution Matching Distillation)
- **优化技术**: TensorRT 推理优化、分布式训练、内存管理

### 1.2 主要特性

- 将扩散模型推理从数十步减少到仅 4 步
- 支持 14B 参数的业界领先模型规模
- 完整的从研究到生产部署的解决方案

## 2. 项目结构

```
Self-Forcing-Ultra/
├── train.py                 # 主训练入口
├── inference.py             # 推理脚本
├── demo.py                  # Web 演示应用
├── configs/                 # 配置文件目录
│   ├── default_config.yaml  # 默认配置
│   ├── self_forcing_14b_dmd.yaml          # 14B T2V DMD 训练
│   ├── self_forcing_14b_i2v_dmd.yaml      # 14B I2V DMD 训练
│   └── ...                  # 其他配置
├── model/                   # 模型架构
│   ├── base.py             # 基础模型类
│   ├── dmd.py              # DMD 模型
│   ├── gan.py              # GAN 模型
│   └── ...                 # 其他模型
├── trainer/                 # 训练框架
│   ├── distillation.py     # 知识蒸馏训练器
│   ├── diffusion.py        # 扩散训练器
│   └── ...                 # 其他训练器
├── pipeline/                # 训练和推理管道
│   ├── bidirectional_training.py     # 双向训练管道
│   ├── self_forcing_training.py      # Self-forcing 训练管道
│   └── ...                 # 其他管道
├── utils/                   # 工具函数
│   ├── wan_wrapper.py      # WAN 模型包装器
│   ├── dataset.py          # 数据集处理
│   └── ...                 # 其他工具
├── wan/                     # WAN 视频生成框架
│   ├── modules/            # 核心模块（VAE、T5、CLIP 等）
│   └── ...                 # 其他 WAN 相关
├── demo_utils/              # 演示工具
├── scripts/                 # 数据处理脚本
├── prompts/                 # 提示词集合
└── doc/                     # 项目文档
```

## 3. 核心模块说明

### 3.1 模型层 (model/)

| 文件 | 功能 |
|------|------|
| `base.py` | 基础模型类，包含 `BaseModel` 和 `SelfForcingModel` |
| `dmd.py` | DMD (Distribution Matching Distillation) 实现 |
| `gan.py` | GAN 训练相关模型 |
| `sid.py` | Scaled Infinite Depth 模型 |
| `diffusion.py` | 扩散模型相关 |

### 3.2 训练器层 (trainer/)

| 文件 | 功能 |
|------|------|
| `distillation.py` | 主要的蒸馏训练器，支持 FSDP 分布式训练 |
| `diffusion.py` | 扩散模型训练器 |
| `gan.py` | GAN 训练器 |
| `ode.py` | ODE 训练器 |

### 3.3 管道层 (pipeline/)

| 文件 | 功能 |
|------|------|
| `bidirectional_training.py` | 双向模型训练管道 |
| `self_forcing_training.py` | Self-forcing 训练管道 |
| `bidirectional_inference.py` | 双向推理管道 |
| `causal_inference.py` | 因果推理管道 |

### 3.4 工具层 (utils/)

| 文件 | 功能 |
|------|------|
| `wan_wrapper.py` | WAN 模型的封装，包括 VAE、T5、CLIP 编码器 |
| `dataset.py` | 数据集加载和处理 |
| `distributed.py` | 分布式训练工具 |
| `scheduler.py` | 学习率调度器 |

## 4. 训练配置说明

### 4.1 关键参数

```yaml
# 模型设置
generator_type: bidirectional   # 生成器类型：bidirectional/causal
generator_name: Wan2.1-I2V-14B-480P  # 模型名称
i2v: true                       # 是否为 I2V 模式

# 蒸馏步骤
denoising_step_list:
  - 1000
  - 750
  - 500
  - 250

# 训练参数
lr: 2.0e-06                     # 生成器学习率
lr_critic: 4.0e-07              # 判别器学习率
batch_size: 1                   # 单卡批次大小
total_batch_size: 64            # 总批次大小
ema_weight: 0.99                # EMA 权重

# 视频形状
image_or_video_shape: [1, 21, 16, 60, 104]  # [B, F, C, H, W]
```

### 4.2 训练资源需求

| 模型 | GPU 数量 | 训练时间 | 迭代次数 |
|------|----------|----------|----------|
| T2V-14B | 64 × H100 | ~3 天 | 3000 |
| I2V-14B-480P | 64 × H100 | ~12 小时 | 1000 |

## 5. 数据流程

```
输入文本/图像 → T5/CLIP 编码 → 扩散模型 → VAE 解码 → 输出视频
      ↓
   DMD 训练
      ↓
4 步快速推理模型
```

## 6. 相关资源

- **原始仓库**: [Self-Forcing](https://github.com/guandeh17/Self-Forcing)
- **基础框架**: [Wan2.1](https://github.com/Wan-Video/Wan2.1)
- **参考实现**: [CausVid](https://github.com/tianweiy/CausVid)
