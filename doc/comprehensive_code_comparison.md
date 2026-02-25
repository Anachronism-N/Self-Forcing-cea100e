# Self-Forcing vs LiveTalk vs cea100e 完整代码对比分析

## 问题一解答：ref_image[:, 3:6] 的含义

### LiveTalk 的 ref_image 结构

查看 `LiveTalk/utils/dataset.py` Line 494-497:

```python
# img_lat 是单张参考图的 latent: [1, 1, 16, H, W]
img_cat_full = img_lat.repeat(1, T_full, 1, 1, 1)  # [1, 21, 16, H, W] - 广播到所有帧
msk_full = torch.zeros_like(img_cat_full[:, :, :1])  # [1, 21, 1, H, W]
msk_full[:, 1:] = 1  # Frame 0 Mask=0, Frame 1-20 Mask=1
image_emb_full = torch.cat([img_cat_full, msk_full], dim=2)  # [1, 21, 17, H, W]
```

**关键发现**：`ref_image` 的每一帧都包含**相同的 img_lat**（参考图 latent），只是 Mask 不同：
- Frame 0: `[img_lat, Mask=0]` 
- Frame 1-20: `[img_lat, Mask=1]`

### ref_image[:, 3:6] 的实际含义

```python
# LiveTalk/utils/wan_wrapper.py Line 323-324
if current_start != 0:
    ref_image_block = ref_image[:, 3:6]  # 取 Frame 3, 4, 5
```

**这不是取"第3-5帧的实际视频内容"！**

而是取 `[img_lat, Mask=1]` 重复 3 次：
- ref_image[:, 3] = `[img_lat, Mask=1]`
- ref_image[:, 4] = `[img_lat, Mask=1]` 
- ref_image[:, 5] = `[img_lat, Mask=1]`

**本质**：Block 1+ 使用的是 `[参考图 latent, Mask=1]`

### 与我们实现的对比

| 项目 | LiveTalk | 我们 (cea100e) |
|-----|----------|---------------|
| **Block 0 的 y** | `[img_lat, Mask=0] + [img_lat, Mask=1]*2` | `[Mask=原值, img_lat]` repeat 3 次 |
| **Block 1+ 的 y** | `[img_lat, Mask=1]` repeat 3 次 | `[Mask=0, img_lat]` repeat 3 次 |
| **latent 内容** | 始终是参考图 latent | 始终是 Frame 0 latent |
| **本质相同？** | ✅ 两者都是广播参考图 latent 到所有帧 |

**结论**：`ref_image[:, 3:6]` 切片只是为了获取 Mask=1 的版本，latent 内容与 Frame 0 完全相同。

---

## 问题二：完整代码差异对比

### 1. 函数签名对比

| 文件 | 原版 Self-Forcing | LiveTalk | 我们 (cea100e) |
|-----|------------------|----------|---------------|
| **inference_with_trajectory** | `(noise, initial_latent, **conditional_dict)` | `(noise, initial_latent, **conditional_dict)` | `(noise, clip_fea, y, initial_latent, **conditional_dict)` |
| **generator.forward** | 无 y, clip_fea 参数 | y, clip_fea 通过 conditional_dict | 直接 y, clip_fea 参数 |

### 2. initial_latent 缓存对比

**原版 Self-Forcing (T2V)**:
```python
# Line 116-127
if initial_latent is not None:
    output[:, :1] = initial_latent
    with torch.no_grad():
        self.generator(
            noisy_image_or_video=initial_latent,  # 缓存 initial_latent
            timestep=timestep * 0,
            kv_cache=self.kv_cache1,
            current_start=current_start_frame * self.frame_seq_length
        )
    current_start_frame += 1
```

**LiveTalk**:
```python
# Line 99-113 (几乎相同)
if initial_latent is not None:
    output[:, :1] = initial_latent
    with torch.no_grad():
        self.generator(
            noisy_image_or_video=initial_latent,
            conditional_dict=conditional_dict,  # 包含 ref_image
            timestep=timestep * 0,
            kv_cache=self.kv_cache1,
            current_start=current_start_frame * self.frame_seq_length
        )
    current_start_frame += 1
```

**我们 (cea100e)**:
```python
# Line 181-200
if initial_latent is not None:
    output[:, :num_input_frames] = initial_latent
    with torch.no_grad():
        self.generator(
            noisy_image_or_video=initial_latent,
            conditional_dict=conditional_dict,
            timestep=timestep * 0,
            kv_cache=self.kv_cache1,
            current_start=current_start_frame * self.frame_seq_length,
            clip_fea=clip_fea,  # ← 额外参数
            y=slice_y_for_block(y_full, initial_latent, 0, num_input_frames)  # ← 额外参数
        )
    current_start_frame += num_input_frames
```

**差异**：
- 我们额外传递了 `clip_fea` 和 `y`
- 我们使用 `num_input_frames` 而非固定的 `1`

---

### 3. wan_wrapper.forward 对比

**原版 Self-Forcing**:
```python
# Line 240-249
flow_pred = self.model(
    noisy_image_or_video.permute(0, 2, 1, 3, 4),
    t=input_timestep, 
    context=prompt_embeds,
    seq_len=self.seq_len,
    kv_cache=kv_cache,
    crossattn_cache=crossattn_cache,
    current_start=current_start,
    cache_start=cache_start
    # ← 无 y, clip_fea
).permute(0, 2, 1, 3, 4)
```

**LiveTalk**:
```python
# Line 322-337
if kv_cache is not None:
    if current_start != 0:
        ref_image_block = ref_image[:, 3:6]  # ← 切片逻辑在这里！
    flow_pred = self.model(
        noisy_image_or_video.permute(0, 2, 1, 3, 4),
        timestep=input_timestep, 
        context=prompt_embeds,
        y=ref_image_block.permute(0, 2, 1, 3, 4) if ref_image is not None else None,  # ← y 传递
        seq_len=self.seq_len,
        clip_fea=clip_fea,  # ← clip_fea 传递
        audio_emb=audio_emb,  # ← LiveTalk 特有
        kv_cache=kv_cache,
        crossattn_cache=crossattn_cache,
        current_start=current_start,
        cache_start=cache_start
    ).permute(0, 2, 1, 3, 4)
```

**我们 (cea100e)**:
```python
# Line 321-332
if kv_cache is not None:
    flow_pred = self.model(
        noisy_image_or_video.permute(0, 2, 1, 3, 4),
        t=input_timestep, 
        context=prompt_embeds,
        seq_len=self.seq_len,
        kv_cache=kv_cache,
        crossattn_cache=crossattn_cache,
        current_start=current_start,
        cache_start=cache_start,
        clip_fea=clip_fea,  # ← 直接传递
        y=y  # ← 直接传递（已在 pipeline 中切片）
    ).permute(0, 2, 1, 3, 4)
```

**差异**：
- LiveTalk 在 wan_wrapper 中切片 y
- 我们在 pipeline 中切片 y，wan_wrapper 直接转发

---

### 4. Block 0 首帧替换 ⚠️ 重要差异

**LiveTalk** (Line 188-189):
```python
# Step 3.2: record the model's output
if current_start_frame == 0:
    denoised_pred[:, :1] = img_lat[:, :1, :16]  # ← Block 0 首帧强制替换！
output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred
```

**我们 (cea100e)** (Line 304-305):
```python
# Step 3.2: record the model's output
output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred
# ← 没有首帧替换！
```

**差异**：LiveTalk 在 Block 0 完成后，将第一帧强制替换为参考图 latent，我们没有这个操作！

---

### 5. KV Cache 大小对比

**原版 Self-Forcing** (Line 29):
```python
self.kv_cache_size = num_max_frames * self.frame_seq_length
```

**LiveTalk** (Line 226):
```python
kv_cache_size = 32760  # 固定值 = 21 * 1560
```

**我们 (cea100e)** (Line 45-46):
```python
# 当前已恢复为原版
self.kv_cache_size = num_max_frames * self.frame_seq_length
```

---

### 6. y 张量结构对比

| 属性 | LiveTalk | 我们 (cea100e) |
|-----|----------|---------------|
| **结构** | `[B, F, 17, H, W]` (latent + mask) | `List[[20, F, H, W]]` (mask + latent) |
| **Mask 位置** | 后置 (第 17 通道) | 前置 (前 4 通道) |
| **Mask 通道数** | 1 | 4 |
| **来源** | dataset.py 构建 | pipeline 中 slice_y_for_block 构建 |

---

### 7. 完整差异总结表

| 项目 | 原版 Self-Forcing | LiveTalk | 我们 (cea100e) | 说明 |
|-----|------------------|----------|---------------|------|
| **模型类型** | T2V | ITA2V | I2V | |
| **传递 y** | ❌ | ✅ (conditional_dict) | ✅ (直接参数) | |
| **传递 clip_fea** | ❌ | ✅ (conditional_dict) | ✅ (直接参数) | |
| **y 切片位置** | N/A | wan_wrapper | pipeline | |
| **Block 0 首帧替换** | ❌ | ✅ | ❌ | ⚠️ 可能影响一致性 |
| **y 中 Mask 位置** | N/A | 后置 (1通道) | 前置 (4通道) | |
| **Block 0 Mask** | N/A | Frame 0=0, 其他=1 | 全部=原值 | |
| **Block 1+ Mask** | N/A | 全部=1 | 全部=0 | |

---

## 建议修改

### 高优先级：添加 Block 0 首帧替换

```python
# 在 self_forcing_training.py Step 3.2 处添加
# Step 3.2: record the model's output
if current_start_frame == 0 and initial_latent is not None:
    denoised_pred[:, :1] = initial_latent[:, :1]  # Block 0 首帧替换为参考帧
output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred
```

这确保视频第一帧与参考图完全一致，可能显著改善 ID 保持问题。

### 可选：将 y 切片移到 wan_wrapper

保持与 LiveTalk 一致的架构，但当前方案也是可行的。
