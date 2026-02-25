# 开发日志

本文档记录项目的所有重要开发活动和变更，便于追踪和回溯。

---

## 2026-01-13 - 项目初始化

### 变更内容
1. **项目重命名与迁移**
   - 从 Self-Forcing-Plus 迁移至 Self-Forcing-Ultra
   - 设置新的 GitHub 仓库: https://github.com/Anachronism-N/Self-Forcing-Ultra.git

2. **文档体系建立**
   - 创建 `doc/` 目录用于项目文档管理
   - 添加 `README.md` - 文档目录说明
   - 添加 `PROJECT_OVERVIEW.md` - 项目概述
   - 添加 `DEVELOPMENT_LOG.md` - 开发日志（本文件）
   - 添加 `VERSION_HISTORY.md` - 版本历史

3. **Git 配置优化**
   - 添加 `.gitignore` 文件，排除以下内容：
     - Python 缓存文件 (`__pycache__/`, `*.pyc`)
     - 模型权重文件 (`*.pt`, `*.pth`, `*.ckpt`)
     - 数据文件 (`wan_models/`, `data/`, `checkpoints/`)
     - 日志文件 (`logs/`, `wandb/`)
     - IDE 配置 (`.idea/`, `.vscode/`)

### 原因说明
- 建立完善的文档管理体系，确保项目开发过程可追溯
- 规范 Git 版本控制，避免提交不必要的大文件

### 负责人
- AI Assistant (Antigravity)

---

## 2026-01-13 - T2V 推理与训练验证

### 变更内容

1. **T2V 推理验证 (已完成)**
   - 修改 `inference.py`:
     - 添加 `.safetensors` 文件加载支持 (使用 `safetensors.torch.load_file`)
     - 修复 `load_state_dict` 逻辑，处理无 `generator` 包装的权重键
   - 修改 `pipeline/causal_inference.py`:
     - 将硬编码的 `num_heads=12` 改为动态获取 `self.generator.model.num_heads`
     - 将硬编码的 `num_transformer_blocks=30` 改为 `len(self.generator.model.blocks)`
     - 添加 `clear_video_memory` 参数用于 VAE 解码前释放显存
   - 生成测试视频: `output/t2v_test_debug/A cat playing with a ball.-0.mp4`

2. **T2V 训练验证 (代码预备)**
   - 修改 `trainer/distillation.py`:
     - 添加 `from safetensors.torch import load_file`
     - 在 `load_lora_from_checkpoint` 中支持 `.safetensors` 格式
   - 创建 `configs/test_train_t2v.yaml` 测试配置
   - 修复配置错误: 添加 `resume_step: 0`，移除重复键
   - 修改 `train.py` 和 `trainer/__init__.py` 临时移除 LoRA 依赖 (缺少 `peft` 模块)
   - **注意**: 用户已还原这些训练相关文件

3. **IT2V 可行性评估 (已完成)**
   - 分析 `CausalInferencePipeline` 的自回归块生成机制
   - 评估流式生成的可行性: **高**
   - 详见 `walkthrough.md`

### 关键发现

- **模型路径**: `wan_models/wan_models/Wan2.1-T2V-14B-StepDistill-CfgDistill-Lightx2v/`
- **模型配置**: 14B 参数, 40 attention heads, 40 transformer layers
- **safetensors 权重格式**: 扁平键 (如 `blocks.0.cross_attn.k.bias`)，无 `generator.` 前缀
- **I2V 支持**: 通过 `clip_fea` (CLIP 图像特征) 和 `y` (VAE 编码的首帧) 注入

### 负责人
- AI Assistant (Antigravity)

---

## 2026-01-13 - 视觉分支集成 (I2V/IT2V 支持)

### 变更内容

1. **Pipeline 修改** (`pipeline/causal_inference.py`)
   - 添加 `WanCLIPEncoder` 导入
   - 在 `__init__` 中添加 `image_encoder` 参数，I2V 模式下自动初始化
   - 新增 `self.i2v_mode` 标志位
   - `inference()` 方法新增 `clip_fea` 和 `y` 参数
   - 所有 `self.generator()` 调用均传递 `clip_fea` 和 `y` 参数

2. **推理脚本修改** (`inference.py`)
   - I2V 模式下提取 CLIP 图像特征: `pipeline.image_encoder(clip_image)`
   - I2V 模式下获取 VAE 编码的首帧: `pipeline.vae.run_vae_encoder(image)`
   - 将 `clip_fea` 和 `y` 传递给 `pipeline.inference()`

3. **配置文件** (`configs/i2v_inference_14b.yaml`)
   - 创建 I2V 推理专用配置
   - 启用 `i2v: true` 和 `independent_first_frame: true`
   - 配置 4-step 去噪步骤

### 数据流

```
Image → WanCLIPEncoder → clip_fea [B, 257, 1280]
      → WanVAEWrapper.run_vae_encoder → y (首帧 latent + mask)
      ↓
Text  → WanTextEncoder → prompt_embeds [B, 512, 4096]
      ↓
WanDiffusionWrapper(clip_fea, y, prompt_embeds) → Video
```

### 影响范围
- `pipeline/causal_inference.py` - 核心推理逻辑
- `inference.py` - 推理入口脚本
- 新增配置文件

### 使用方法

```bash
# I2V 推理命令
python inference.py \
    --config_path configs/i2v_inference_14b.yaml \
    --checkpoint_path <your_i2v_checkpoint> \
    --data_path <image_text_pairs_folder> \
    --output_folder output/i2v_test \
    --i2v
```

### 注意事项
- 需要使用 I2V 模型权重 (包含 `img_emb` 层)
- T2V 模型权重无法直接用于 I2V 推理

### 负责人
- AI Assistant (Antigravity)

---

## 2026-01-14 - I2V 1.3B 推理实现

### 变更内容

1. **模型路径配置** (`pipeline/causal_inference.py`)
   - 添加 `wrapper_model_name` 配置参数支持
   - 将 `WanTextEncoder`, `WanVAEWrapper`, `WanCLIPEncoder` 的模型路径改为可配置

2. **I2V y 参数处理** (`pipeline/causal_inference.py`)
   - 添加 `slice_y_for_block()` 辅助函数
   - 实现 I2V 36通道输入 (16 latent + 4 mask + 16 y_latent) 的正确切片
   - 所有 generator 调用使用 `slice_y_for_block(y_full, start, num_frames)`

3. **I2V 兼容性修复** (`wan/modules/causal_model.py`)
   - `WanI2VCrossAttention` 不支持 `crossattn_cache` 参数
   - 添加 try/except 回退机制处理 I2V 交叉注意力

4. **配置文件**
   - `configs/i2v_inference_1.3b.yaml` - 1.3B I2V 推理配置
   - `configs/t2v_inference_1.3b.yaml` - 1.3B T2V 推理配置

### 测试结果
- **T2V 1.3B**: ✅ `output/t2v_1.3b_test/A futuristic city with flying cars-0.mp4`
- **I2V 1.3B**: ✅ `output/i2v_1.3b_test/A cinematic shot of a futuristic city...-0.mp4`

### I2V 与 T2V 模型差异

| 特性 | T2V | I2V |
|------|-----|-----|
| `in_dim` | 16 | 36 |
| Cross-Attention | `WanT2VCrossAttention` | `WanI2VCrossAttention` |
| `crossattn_cache` 支持 | ✅ | ❌ |
| `y` 参数 | 不需要 | 必需 (mask + latent) |

### 负责人
- AI Assistant (Antigravity)

---

## 日志格式模板

```markdown
## YYYY-MM-DD - 变更标题

### 变更内容
1. **功能/模块名称**
   - 具体变更说明
   - 相关文件列表

### 原因说明
- 为什么要做这个变更

### 影响范围
- 这个变更会影响哪些模块

### 测试情况
- 是否通过测试
- 测试方法

### 负责人
- 负责人姓名
```

---
