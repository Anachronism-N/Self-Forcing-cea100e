# LiveTalk vs Self-Forcing-Ultra-cea100e 实现对比分析

## 核心发现

**关键差异**：LiveTalk 的 Mask 语义与我们**相反**！

| 项目 | LiveTalk | 我们的实现 (cea100e) |
|-----|----------|---------------------|
| Mask=0 位置 | 第一帧 (参考帧) | Frame 0 以外的所有生成帧 |
| Mask=1 位置 | 除第一帧外的所有帧 | 只有 Frame 0 |
| Mask=0 语义 | "这是参考帧，请参考它" | "可以自由生成" |
| Mask=1 语义 | "这是要生成的帧" | "强制参考" |

---

## 1. LiveTalk 的 y 张量处理

### 1.1 数据集 (dataset.py) - 构建 ref_image

```python
# Line 500-505
# 构建 block-sized 参考图像
img_cat_block = img_lat.repeat(1, T_block, 1, 1, 1)  # [1, T_block, 16, H, W]
msk_block = torch.zeros_like(img_cat_block[:, :, :1])  # [1, T_block, 1, H, W]
msk_block[:, 1:] = 1  # ← 关键：只有第一帧 Mask=0，其他都是 Mask=1
image_emb_block = torch.cat([img_cat_block, msk_block], dim=2)  # [1, T_block, 17, H, W]
```

**LiveTalk 的 Mask 语义**：
- `Mask = 0`：表示"这是干净的参考帧"
- `Mask = 1`：表示"这是需要生成的帧（有噪声）"

### 1.2 Wrapper (wan_wrapper.py) - 切片 ref_image

```python
# Line 323-329
if current_start != 0:
    ref_image_block = ref_image[:, 3:6]  # Block 1+ 使用 Frame 3-5 的 ref
else:
    # Block 0 使用 ref_image_block (来自 dataset 的默认切片)
    
y = ref_image_block.permute(0, 2, 1, 3, 4)  # 传给模型
```

**切片逻辑**：
- Block 0：使用 `ref_image_block`（默认 Frame 0-2）
- Block 1+：使用 `ref_image[:, 3:6]`（Frame 3-5）

### 1.3 训练流水线 (self_forcing_training.py)

```python
# Line 133-135
img_lat = conditional_dict["ref_image"]
if current_start_frame == 0:
    noisy_input[:, :1] = img_lat[:, :1, :16]  # Block 0 首帧直接用参考帧 latent 替换
```

**关键操作**：Block 0 的第一帧直接用干净的参考帧 latent 替换噪声！

---

## 2. Self-Forcing-Ultra-cea100e 的实现

### 2.1 Pipeline (causal_inference.py) - 切片 y

```python
# 我们在 pipeline 中切片，而非 wan_wrapper
def slice_y_for_block(y_full, start_frame, num_frames_in_block):
    if start_frame == 0:  # Frame 0 caching
        # Mask=1 (保持完整 y)
        sliced_y.append(frame0.repeat(1, num_frames_in_block, 1, 1))
    else:  # Block 0+
        # Mask=0
        mask = torch.zeros_like(frame0[:4])
        ...
```

### 2.2 Wrapper (wan_wrapper.py) - 直接传递 y

```python
# Line 330-331
clip_fea=clip_fea,
y=y  # 直接传递，不做切片
```

**关键差异**：
- LiveTalk：在 **wan_wrapper** 中根据 `current_start` 切片
- 我们：在 **pipeline** 中切片，wan_wrapper 直接传递

---

## 3. 数据流对比

### LiveTalk 数据流

```
Dataset                           → Trainer → wan_wrapper → Model
┌────────────────────────────┐
│ ref_image: [B, 21, 17, H, W] │  → conditional_dict["ref_image"]
│ ref_image_block: [B, 3, 17, H, W] │  → conditional_dict["ref_image_block"]
│                            │
│ Mask 通道:                  │
│  - Frame 0: Mask=0 (参考)   │
│  - Frame 1+: Mask=1 (生成)  │
└────────────────────────────┘
                │
                ▼
          wan_wrapper.forward()
                │
    ┌───────────────────────┐
    │ if current_start != 0: │
    │   ref_image_block =    │
    │     ref_image[:, 3:6]  │ ← Block 1+ 使用不同切片
    └───────────────────────┘
                │
                ▼
          model(y=ref_image_block)
```

### cea100e 数据流

```
Dataset → Trainer → pipeline → wan_wrapper → Model
                        │
                        ▼
              slice_y_for_block()
              ┌───────────────────────┐
              │ 根据 start_frame 切片  │
              │ - start_frame=0: Mask=1│
              │ - start_frame>0: Mask=0│
              └───────────────────────┘
                        │
                        ▼
                  wan_wrapper.forward()
                        │
                        ▼
                  model(y=sliced_y)
```

---

## 4. Mask 语义问题

### LiveTalk 的 Mask 语义

```
LiveTalk Mask 设置 (dataset.py):
msk_block[:, 1:] = 1  # 只有第一帧 Mask=0

结果：
 Frame 0  │ Frame 1  │ Frame 2  │ ...
  Mask=0  │  Mask=1  │  Mask=1  │
"参考帧"  │ "生成帧" │ "生成帧" │
```

**语义**：
- 模型看到 `Mask=0` 知道这是"干净参考"
- 模型看到 `Mask=1` 知道这是"需要生成的帧"

### 我们的 Mask 设置 (当前)

```
cea100e Mask 设置 (slice_y_for_block):
if start_frame == 0:
    Mask=1 (完整 y)
else:
    Mask=0 (强制置零)

结果：
 Frame 0  │ Frame 1-3 │ Frame 4-6 │ ...
  Mask=1  │  Mask=0   │  Mask=0   │
  ???     │   ???     │   ???     │
```

**问题**：我们的 Mask 语义与 LiveTalk **完全相反**！

---

## 5. 建议修复

### 方案 A：对齐 LiveTalk 的语义

修改 `slice_y_for_block` 以匹配 LiveTalk 的逻辑：

```python
def slice_y_for_block(y_full, initial_latent, start_frame, num_frames_in_block):
    for i, y_tensor in enumerate(y_full):
        if initial_latent is not None:
            img_lat = initial_latent[i].permute(1, 0, 2, 3)  # [16, 1, H, W]
        else:
            img_lat = y_tensor[4:, 0:1]  # [16, 1, H, W]
        
        # 广播到 num_frames_in_block
        img_broadcast = img_lat.repeat(1, num_frames_in_block, 1, 1)  # [16, num_frames, H, W]
        
        # 构建 Mask：只有第一帧 Mask=0，其他 Mask=1 (LiveTalk 语义)
        mask = torch.ones(4, num_frames_in_block, *img_lat.shape[2:], device=img_lat.device, dtype=img_lat.dtype)
        mask[:, 0] = 0  # 第一帧 Mask=0
        
        block_y = torch.cat([img_broadcast, mask], dim=0)  # [20, num_frames, H, W]
        sliced_y.append(block_y)
```

### 方案 B：将切片逻辑移到 wan_wrapper

像 LiveTalk 一样，在 `wan_wrapper.forward()` 中根据 `current_start` 切片，而非在 pipeline 中提前切片。

---

## 6. 关键文件的数据流说明

### 训练流程 (self_forcing_training.py)

```
1. inference_with_trajectory(noise, clip_fea, y, initial_latent, ...)
   │
   ├─ 初始化 KV Cache
   │
   ├─ Step 2: 缓存 initial_latent (如果存在)
   │   └─ generator(initial_latent, timestep=0, kv_cache, current_start=0)
   │       → 将 Frame 0 的 KV 写入缓存
   │
   └─ Step 3: 逐 Block 去噪
       └─ for block_index, current_num_frames in enumerate(all_num_frames):
           │
           ├─ slice_y_for_block(y_full, initial_latent, current_start_frame, num_frames)
           │   → 构建当前 Block 的 y 张量
           │
           └─ for denoising_step in denoising_step_list:
               │
               └─ generator(noisy_input, timestep, kv_cache, current_start, clip_fea, y_block)
                   │
                   └─ wan_wrapper.forward(...)
                       │
                       └─ model(x=noisy, t=timestep, y=y_block, clip_fea=clip_fea, kv_cache=...)
```

### 推理流程 (causal_inference.py)

与训练类似，但：
1. 不需要计算梯度
2. 每个 Block 完成后用干净结果更新 KV Cache

### Wrapper (wan_wrapper.py)

```
forward(noisy_image_or_video, conditional_dict, timestep, kv_cache, ..., clip_fea, y):
    │
    ├─ 提取 prompt_embeds
    │
    ├─ 处理 timestep
    │
    └─ if kv_cache is not None:  # 流式推理/训练
        │
        └─ model(x, t, context, y, clip_fea, kv_cache, current_start, ...)
            │
            └─ 模型内部将 x 和 y 在通道维度拼接
                x_combined = torch.cat([x, y], dim=channel)  # [B, 36, F, H, W]
```

### Model (causal_model.py)

```
_forward_inference(x, t, context, clip_fea, y, kv_cache, ...):
    │
    ├─ if y is not None:
    │   x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]
    │   # x: [16, F, H, W] + y: [20, F, H, W] → [36, F, H, W]
    │
    ├─ x = patch_embedding(x)  # Conv3d(in_dim=36, out_dim=dim)
    │
    ├─ 添加位置编码 (RoPE)
    │
    ├─ 添加 CLIP 特征到 context
    │   context = torch.cat([img_emb(clip_fea), text_embedding], dim=1)
    │
    └─ for block in self.blocks:
        │
        └─ x = block(x, e, context, kv_cache[block_index], current_start, ...)
            │
            └─ Self-Attention (使用 KV Cache)
            └─ Cross-Attention (使用 context)
            └─ FFN
```
