# I2V 实现关键概念详解 (Updated 2026-01-24)

本文档详细记录 LongLive I2V 实现中的关键技术问题及其最终解决方案。

---

## 1. 核心问题解决总结

| 问题 | 根因 | 最终解决方案 |
|-----|-----|-------------|
| **Pipeline 传参缺失** | `inference_with_trajectory` (Step 3.3) 和 DMD 评分函数调用时未传递 `clip_fea` 和 `y` | 修改 `pipeline/self_forcing_training.py` 和 `model/dmd.py`，从 `conditional_dict` 中提取并传递这两个参数（Pipeline 中对 `y` 进行了切片处理）。 |
| **CrossAttention 签名错误** | `WanI2VCrossAttention.forward` 不接受 `crossattn_cache` 参数，导致 Pipeline 调用失败 | 修改 `wan/modules/model.py`，更新签名并实现对文本条件的缓存逻辑。 |
| **Frame/Block 不匹配** | 数据集产生 21 帧，但 `block_size=3` 时 `(21-1)%3 != 0`，违反 `independent_first_frame` 生成逻辑 | 修改配置文件 `configs/longlive_train_i2v_local.yaml`，设置 `num_frame_per_block: 4`，匹配 21 帧生成逻辑 (20 % 4 == 0)。 |
| **CLIP 维度错误** | `WanCLIPEncoder` 多余的 `squeeze(0)` 导致 Batch 维度丢失 | 移除 `squeeze(0)`，确保输出形状为 `[B, 257, 1024]`。 |

---

## 2. 关键概念与实现细节

### 2.1 数据流与 Tensor 形状

在 I2V 模式下，关键 Tensor 的传递路径如下：

1.  **输入图像 (`img`)**: `[B, 3, 480, 832]`
2.  **CLIP 特征 (`clip_fea`)**:
    *   经过 `WanCLIPEncoder` 编码
    *   Shape: `[B, 257, 1024]` (257 tokens = 256 patches + 1 class token)
    *   作用：作为 Global Context 注入到 CrossAttention
3.  **VAE 编码 (`y`)**:
    *   经过 `WanVAEWrapper.run_vae_encoder` 编码
    *   Shape: `[B, 4, 16, 60, 104]` (包含 Mask 通道)
        *   Channel 0-3: Mask (4 channels) - 指示 Copy 还是 Generate
        *   Channel 4-19: Latent (16 channels) - 参考帧的 VAE Latent
    *   作用：在 `CausalWanModel` 中与输入噪声 `x` 进行 Concat (`dim=0` 或 `dim=1` 取决于实现，最终作为条件输入)

### 2.2 Pipeline 中的历史传递 (Self-Forcing 机制)

I2V 训练利用 Self-Forcing 机制，通过 KV Cache 传递历史信息，同时结合 `y` Tensor 提供参考帧引导。

1.  **初始帧 (Frame 0)**:
    *   作为 `initial_latent` 传入
    *   不参与去噪训练，但会先运行一次 Generator (timestep=0) 将其 Key/Value 写入 Cache。

2.  **生成循环 (Block-wise Generation)**:
    *   每次生成一个 Block (如 4 帧)。
    *   **关键修正**: 调用 Generator 时，必须传递当前 Block 对应的 `y` 切片和全局 `clip_fea`。
    *   代码片段 (修正后):
        ```python
        # pipeline/self_forcing_training.py
        _, denoised_pred = self.generator(
            noisy_image_or_video=noisy_input,
            conditional_dict=conditional_dict,
            # ... 其他参数
            clip_fea=conditional_dict.get("clip_fea"),
            y=[u[:, current_start:current_end] for u in conditional_dict.get("y")]
        )
        ```

### 2.3 帧数与 Block 的对齐

由于 `independent_first_frame: true`，生成逻辑如下：
*   总帧数 (N) = 21 (来自数据集)
*   第一帧 (Frame 0) 独立，作为参考。
*   剩余生成帧数 = 20帧。
*   要求：`20 % num_frame_per_block == 0`。
*   **修正**: 原配置 `block=3` (20%3!=0) 导致崩溃。新配置 `block=4` (20%4==0) 解决此问题。

---

## 3. 验证结果

经过修复后的代码已在 `train_i2v_local.sh` 中验证通过：

*   **Generator Loss**: ~0.3 (正常范围)
*   **Critic Loss**: ~0.08 (正常范围)
*   **Checkpoint**: 能够正常保存模型权重。

## 4. 遗留/未来优化点

*   **Mask 策略**: 当前实现中 `y` 的 Mask 通道在 Frame 0 为 1，后续帧可能为 0。可以进一步探索渐变 Mask 或其他策略来增强参考帧的引导效果（如文档前部分分析所述）。
*   **KV Cache 大小**: 目前保持原版大小，依赖 Ring Buffer 机制。如果发现长视频生成质量下降，可考虑调整 `local_attn_size` 或 Cache 容量。
