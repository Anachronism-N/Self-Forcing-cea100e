# Self-Forcing vs cea100e 实现对比分析报告

## 概述

本报告详细对比了原始 **Self-Forcing** (T2V 流式自回归) 与 **Self-Forcing-Ultra-cea100e** (添加 I2V 支持) 的代码差异，旨在诊断 I2V 训练后视频质量问题的根本原因。

---

## 关键发现汇总

| 问题类别 | 问题描述 | 严重程度 | 风险评估 |
|---------|---------|---------|---------|
| **Mask 逻辑混乱** | `slice_y_for_block` 中 Mask 设置不一致 (Training vs Inference) | 🔴 高 | 可能导致静止帧/跳帧 |
| **y 张量广播策略** | 当前策略可能导致历史信息丢失 | 🔴 高 | 可能导致跳帧 |
| **KV Cache 索引管理** | 添加了 `_reset_kv_cache_indices`，但策略不明确 | 🟡 中 | 可能导致历史丢失 |
| **clip_fea 传递路径** | 推理时可能未正确传递 | 🟡 中 | 可能导致颜色偏移 |

---

## 1. 训练流水线对比 (`pipeline/self_forcing_training.py`)

### 1.1 函数签名差异

**原版 Self-Forcing:**
```python
def inference_with_trajectory(
    self,
    noise: torch.Tensor,
    initial_latent: Optional[torch.Tensor] = None,
    return_sim_step: bool = False,
    **conditional_dict
)
```

**cea100e:**
```python
def inference_with_trajectory(
    self,
    noise: torch.Tensor,
    clip_fea: Optional[torch.Tensor] = None,  # 新增
    y: Optional[torch.Tensor] = None,          # 新增
    initial_latent: Optional[torch.Tensor] = None,
    return_sim_step: bool = False,
    **conditional_dict
)
```

### 1.2 核心差异：`slice_y_for_block` 函数

**原版 Self-Forcing:** 不存在此函数 (T2V 无需处理 y 张量)

**cea100e 实现:**
```python
def slice_y_for_block(y_full, initial_latent, start_frame, num_frames_in_block):
    """Slice y tensor with Hybrid Masked Broadcast strategy."""
    ...
    is_first_block = (start_frame == 0)  # 注意这里的判断条件
    
    if is_first_block:
        # Block 0: Mask=1. Replicate Frame 0
        sliced_y.append(frame0.repeat(1, num_frames_in_block, 1, 1))
    else:
        # Block 1+: Mask=0. Replicate Frame 0
        mask = torch.zeros_like(frame0[:4]).repeat(1, num_frames_in_block, 1, 1)
        latent = frame0[4:].repeat(1, num_frames_in_block, 1, 1)
        block_y = torch.cat([mask, latent], dim=0)
        sliced_y.append(block_y)
```

> [!WARNING]
> **潜在问题**: 当 `start_frame == 0` 时，这是指 **initial_latent 的 Frame 0**，不是生成的第一个 Block。
> 如果 `initial_latent` 存在，`current_start_frame` 从 1 开始后，所有生成的帧都会使用 `Mask=0`。
> 这可能导致模型对参考帧的依赖较弱，从而导致颜色偏移和 ID 丢失。

### 1.3 KV Cache 初始化差异

**原版 Self-Forcing:**
```python
kv_cache_size = self.num_max_frames * self.frame_seq_length
```

**cea100e:**
```python
# 增加 1 帧以容纳 initial_latent
kv_cache_size = (self.num_max_frames + 1) * self.frame_seq_length
```

### 1.4 Generator 调用差异

**原版 Self-Forcing:**
```python
self.generator(
    noisy_image_or_video=noisy_input,
    conditional_dict=conditional_dict,
    timestep=timestep,
    kv_cache=self.kv_cache1,
    crossattn_cache=self.crossattn_cache,
    current_start=current_start_frame * self.frame_seq_length
)
```

**cea100e:**
```python
self.generator(
    noisy_image_or_video=noisy_input,
    conditional_dict=conditional_dict,
    timestep=timestep,
    kv_cache=self.kv_cache1,
    crossattn_cache=self.crossattn_cache,
    current_start=current_start_frame * self.frame_seq_length,
    clip_fea=clip_fea,  # 新增
    y=slice_y_for_block(y_full, initial_latent, current_start_frame, current_num_frames)  # 新增
)
```

---

## 2. 推理流水线对比 (`pipeline/causal_inference.py`)

### 2.1 I2V 专用逻辑

**原版 Self-Forcing:** 无 I2V 支持，不处理 `clip_fea` 和 `y`

**cea100e:**
- 新增 `WanCLIPEncoder` 导入
- 新增 `image_encoder` 初始化
- 新增 `slice_y_for_block` 内置函数

### 2.2 关键差异：初始帧处理逻辑

**原版 Self-Forcing (T2V with initial_latent):**
```python
if initial_latent is not None:
    if self.independent_first_frame:
        assert (num_input_frames - 1) % self.num_frame_per_block == 0
```

**cea100e (I2V):**
```python
if initial_latent is not None:
    if self.independent_first_frame or num_input_frames == 1:  # 这里添加了对单帧输入的支持
        assert (num_input_frames - 1) % self.num_frame_per_block == 0
```

> [!IMPORTANT]
> 这个修改是为了支持 I2V 模式下的单帧输入 (`num_input_frames == 1`)。但需要确保后续逻辑一致。

### 2.3 推理 Mask 策略 vs 训练 Mask 策略

| 阶段 | Block 0 (`start_frame == 0`) | Block 1+ (`start_frame > 0`) |
|------|------------------------------|------------------------------|
| Training | Mask=1, 广播 Frame 0 | Mask=0, 广播 Frame 0 |
| Inference | Mask=1, 广播 Frame 0 | Mask=0, 广播 Frame 0 |

> [!NOTE]
> 目前 Training 和 Inference 的 Mask 策略一致，但问题在于：
> - 当 `initial_latent` 存在时，`current_start_frame` 从 **1** 开始
> - 这意味着所有 **生成的帧** 都使用 `Mask=0`
> - 这可能导致模型对参考帧的依赖不够强

---

## 3. 模型层对比 (`wan/modules/causal_model.py`)

### 3.1 文件大小差异
- 原版 Self-Forcing: 42,167 bytes (1,059 lines)
- cea100e: 48,624 bytes (1,187 lines)

### 3.2 关键新增函数

**cea100e 新增:**
```python
@staticmethod
def _prepare_teacher_forcing_mask_i2v(...)  # 新增，用于 I2V Teacher Forcing
    
@staticmethod
def _prepare_blockwise_causal_attn_mask_i2v(...)  # 新增，用于 I2V 因果注意力
```

### 3.3 `_forward_inference` 对比

**原版 Self-Forcing:**
```python
def _forward_inference(self, x, t, context, seq_len, clip_fea=None, y=None, ...):
    if self.model_type == 'i2v':
        assert clip_fea is not None and y is not None
    
    if y is not None:
        x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]  # y 拼接到 x
```

**cea100e:** 逻辑相同

> [!TIP]
> `y` 张量的拼接方式很关键：它将 VAE 编码的参考帧特征与当前帧噪声拼接。
> 如果 `y` 的内容 (特别是 Mask 通道) 设置不当，会影响生成质量。

---

## 4. Wrapper 层对比 (`utils/wan_wrapper.py`)

### 4.1 函数签名差异

**原版 Self-Forcing:**
```python
def forward(
    self,
    noisy_image_or_video: torch.Tensor,
    conditional_dict: dict,
    timestep: torch.Tensor,
    kv_cache: Optional[List[dict]] = None,
    crossattn_cache: Optional[List[dict]] = None,
    current_start: Optional[int] = None,
    ...
    cache_start: Optional[int] = None
)
```

**cea100e:**
```python
def forward(
    self,
    noisy_image_or_video: torch.Tensor,
    conditional_dict: dict,
    timestep: torch.Tensor,
    kv_cache: Optional[List[dict]] = None,
    crossattn_cache: Optional[List[dict]] = None,
    current_start: Optional[int] = None,
    ...
    cache_start: Optional[int] = None,
    clip_fea: Optional[torch.Tensor] = None,  # 新增
    y: Optional[torch.Tensor] = None           # 新增
)
```

### 4.2 新增模块

**cea100e 新增:**
- `WanCLIPEncoder` 类
- `WanVAEWrapper.run_vae_encoder()` 方法
- `WanVAEWrapper.encode()` 方法

---

## 5. Trainer 层对比 (`trainer/distillation.py`)

### 5.1 文件大小差异
- 原版 Self-Forcing: 15,827 bytes (389 lines)
- cea100e: 30,662 bytes (688 lines)

### 5.2 主要差异

| 特性 | 原版 Self-Forcing | cea100e |
|-----|------------------|---------|
| `resume_step` | 从 0 开始 | 从 config 读取 |
| `load_lora_from_checkpoint` | 无 | 新增 |
| `fwdbwd_one_step` 行数 | ~80 行 | ~90+ 行 |
| I2V 数据处理 | 简单 | 复杂 (batch["ode_latent"] 处理) |

---

## 6. 问题根因分析

### 6.1 问题一：人物主体几乎不移动

**可能原因:**
1. **Mask 策略过强**: 在 `self_forcing_training.py` 中，`start_frame == 0` 判断导致只有 Frame 0 使用 Mask=1。
2. **y 张量广播问题**: 所有生成帧都广播了 Frame 0 的 latent，但 Mask=0 可能让模型忽略这个参考。

**建议修复:**
- 考虑对生成的前几个 Block 也使用 Mask=1，逐渐过渡到 Mask=0

### 6.2 问题二：跳帧 (历史信息未复用)

**可能原因:**
1. **KV Cache 索引管理问题**: `_reset_kv_cache_indices` 可能在错误的时机被调用
2. **y 张量未包含历史信息**: 每个 Block 都只广播 Frame 0，而非使用前一帧的信息

**建议修复:**
- 检查 KV Cache 的 `global_end_index` 和 `local_end_index` 是否正确更新
- 考虑修改 `slice_y_for_block` 以使用前一帧而非 Frame 0

### 6.3 问题三：背景颜色偏移

**可能原因:**
1. **clip_fea 传递问题**: CLIP 特征可能未正确传递或权重不足
2. **VAE 编码/解码问题**: `run_vae_encoder` 可能与原始 I2V 模型的处理方式不一致

**建议修复:**
- 检查 `clip_fea` 是否在每个 generator 调用中正确传递
- 验证 VAE 编码结果与预期一致

---

## 7. 建议解决方案

### 短期方案 (快速验证)

1. **修改 Mask 策略**:
   ```python
   # 在 slice_y_for_block 中
   if start_frame <= 3:  # 前几个 Block 使用强 Mask
       # Mask=1
   else:
       # Mask=0
   ```

2. **验证 clip_fea 传递**:
   在每个 generator 调用前添加断言：
   ```python
   assert clip_fea is not None, "clip_fea must be passed for I2V"
   ```

### 长期方案 (代码重构)

1. **复用原版代码**: 尽量让 cea100e 的流式推理/训练逻辑与原版 Self-Forcing 保持一致，仅在必要位置添加 I2V 特有逻辑

2. **统一 y 张量处理**: 参考原始 Wan2.1-Fun-InP 的 y 张量构建方式，确保 Mask 通道正确

3. **添加详细日志**: 在关键位置添加张量形状和值的日志，便于问题追踪

---

## 8. 代码复用建议

以下文件可以直接从原版 Self-Forcing 复用：

| 文件 | 复用程度 | 注意事项 |
|-----|---------|---------|
| `pipeline/causal_inference.py` | 部分复用 | 需添加 clip_fea/y 参数 |
| `pipeline/self_forcing_training.py` | 部分复用 | 需添加 slice_y_for_block |
| `wan/modules/causal_model.py` | 大部分复用 | 仅添加 I2V 专用 mask |
| `utils/wan_wrapper.py` | 部分复用 | 需添加 clip_fea/y 传递 |

---

## 9. 下一步行动

1. [ ] 验证 `slice_y_for_block` 的 Mask 策略是否符合原始 I2V 模型
2. [ ] 检查 `clip_fea` 在推理时是否正确传递
3. [ ] 对比原始 Wan2.1-Fun-InP 的 y 张量构建方式
4. [ ] 添加调试日志，追踪关键张量的形状和值
5. [ ] 考虑回退到更简单的实现，逐步添加功能
