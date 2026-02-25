Self-Forcing-Plus 项目内容详解

  项目概述

  Self-Forcing-Plus 是一个基于 Python 的深度学习项目，专注于步骤蒸馏 (Step Distillation) 和 CFG 蒸馏 (CFG Distillation) 技术，用于双向视频生成模型。该项目基于 Self-Forcing
  方法，支持 4 步骤的 T2V-14B 和 I2V-14B 模型训练。

  核心技术特点

  - 模型规模: 支持 1.3B 和 14B 参数的大规模视频生成模型
  - 生成类型: T2V (文本到视频) 和 I2V (图像到视频)
  - 训练方法: 步骤蒸馏、CFG 蒸馏、DMD (Dynamic Mode Decomposition)
  - 优化技术: TensorRT 推理优化、分布式训练、内存管理

  主要文件功能详解

  核心训练和推理文件

  train.py - 主训练脚本

  - 功能: 统一的训练入口，支持多种训练器类型
  - 支持的训练器:
    - DiffusionTrainer - 扩散模型训练
    - GANTrainer - GAN 训练
    - ODETrainer - ODE 训练
    - ScoreDistillationTrainer - 分数蒸馏训练
  - 关键特性: 配置文件驱动、支持分布式训练、集成 wandb 实验跟踪

  inference.py - 模型推理脚本

  - 功能: 支持训练后模型的推理验证
  - 支持模式:
    - T2V (文本到视频) - 默认模式
    - I2V (图像到视频) - 通过 --i2v 参数启用
  - 关键特性: 分布式推理、EMA 参数支持、可配置输出帧数、多种保存格式

  demo.py - 交互式演示应用

  - 功能: 基于 Flask 的 Web 演示界面
  - 特性:
    - SocketIO 实时通信
    - 动态内存管理 (GPU 内存 < 40GB 时启用低内存模式)
    - TensorRT 优化支持
    - FP8 和 torch.compile 优化

  配置文件系统

  configs/default_config.yaml - 基础配置

  - 包含: 全局默认参数设置
  - 关键参数: 帧数 (81 帧)、分辨率 (480x832)、训练帧数 (21 帧)、因果标志等

  configs/self_forcing_14b_dmd.yaml - 14B 模型 DMD 训练配置

  - 专门配置: 14B T2V 模型的 DMD 训练
  - 关键设置:
    - 去噪步骤: [1000, 750, 500, 250] (4 步骤蒸馏)
    - 学习率: 2e-6 (生成器) / 4e-7 (判别器)
    - 批次大小: 1 (总批次大小: 64)
    - EMA 权重: 0.99

  核心模块

  /model/ - 模型架构实现

  - base.py - 基础模型类
  - sid.py - Scaled Infinite Depth 模型
  - ode_regression.py - ODE 回归模型
  - gan.py - GAN 模型
  - diffusion.py - 扩散模型
  - causvid.py - CausVid 专用模型
  - dmd.py - DMD 模型

  /pipeline/ - 训练和推理管道

  - 训练管道:
    - self_forcing_training.py - Self-forcing 训练
    - bidirectional_training.py - 双向训练
  - 推理管道:
    - causal_inference.py - 因果推理
    - bidirectional_inference.py - 双向推理
    - causal_diffusion_inference.py - 因果扩散推理
    - bidirectional_diffusion_inference.py - 双向扩散推理

  /trainer/ - 训练框架

  - diffusion.py - 扩散训练实现
  - gan.py - GAN 训练实现
  - ode.py - ODE 训练实现
  - score_distillation.py - 分数蒸馏训练
  - distillation.py - 知识蒸馏

  /wan/ - WAN 视频生成框架

  - 核心模块 (/modules/):
    - vae.py - 变分自编码器
    - clip.py - CLIP 视觉编码器
    - t5.py - T5 文本编码器
    - causal_model.py - 因果模型
    - attention.py - 注意力机制
    - model.py - 主 WAN 模型
  - 生成脚本: text2video.py, image2video.py

  工具和实用程序

  /utils/ - 通用工具

  - misc.py - 杂项工具函数
  - dataset.py - 数据集处理
  - loss.py - 损失函数
  - distributed.py - 分布式训练工具
  - scheduler.py - 学习率调度器
  - lmdb.py - LMDB 数据库工具
  - wan_wrapper.py - WAN 模型包装器

  /scripts/ - 数据处理脚本

  - compute_vae_latent.py - VAE 潜在空间计算
  - create_lmdb_14b_shards.py - LMDB 数据集创建
  - generate_ode_pairs.py - ODE 数据对生成
  - create_lmdb_iterative.py - 迭代式 LMDB 创建

  /demo_utils/ - 演示工具

  - vae.py, vae_torch2trt.py, vae_block3.py - 不同 VAE 实现
  - taehv.py, memory.py - 内存管理工具
  - constant.py, utils.py - 常量和工具函数

  数据和提示词

  /prompts/ - 提示词集合

  - vbench/ - 视频基准测试提示词
  - MovieGenVideoBench.txt - 电影生成提示词

  /data/ - 数据目录

  - prompt/ - 输入提示词
  - video/ - 输入视频
  - 预留空间: latent/ (潜在表示), lmdb/ (LMDB 数据)

  核心依赖 (requirements.txt)

  深度学习框架

  - torch>=2.4.0, torchvision>=0.19.0 - PyTorch 生态系统
  - diffusers==0.31.0 - 扩散模型库
  - transformers>=4.49.0 - Transformer 模型库

  视频和图像处理

  - opencv-python>=4.9.0.80 - 计算机视觉
  - imageio, imageio-ffmpeg - 图像/视频 I/O
  - av==13.1.0 - 视频处理
  - scikit-image - 图像处理

  模型优化

  - nvidia-tensorrt, pycuda - NVIDIA TensorRT
  - onnx, onnxruntime - ONNX 推理
  - torchao - PyTorch AO 优化

  实验跟踪和部署

  - wandb - 实验跟踪
  - flask, flask-socketio - Web 部署
  - lmdb - 高性能数据库

  项目优势

  1. 先进技术: 集成了最新的步骤蒸馏和 CFG 蒸馏技术
  2. 高可扩展性: 支持从 1.3B 到 14B 的模型规模
  3. 生产就绪: 包含 TensorRT 优化、分布式训练、Web 演示
  4. 完整生态: 从数据处理、模型训练到推理部署的完整工具链
  5. 性能优化: 内存管理、梯度检查点、混合精度训练

⏺ 这是一个前沿的视频生成研究项目，专门用于高效的文本到视频 (T2V) 和图像到视频 (I2V) 生成。项目通过步骤蒸馏技术将复杂的扩散模型压缩为仅需 4
  步推理的高效模型，同时保持高质量的生成效果。

  该项目的核心价值在于：
  - 大幅提升推理效率: 从传统扩散模型的数十步减少到仅 4 步
  - 支持大规模模型: 可处理 14B 参数的业界领先模型
  - 完整工程化: 从研究到生产部署的完整解决方案

  对于想学习视频生成、模型蒸馏或部署大规模 AI 模型的开发者来说，这是一个非常有价值的项目。