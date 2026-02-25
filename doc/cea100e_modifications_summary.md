# Self-Forcing-Ultra-cea100e Modifications Summary

该文档总结了截止当前对 `Self-Forcing-Ultra-cea100e` 版本进行的所有修改、遇到的问题及其解决方案。

## 1. 训练相关修改 (`pipeline/self_forcing_training.py`)

### 1.1 KV Cache 溢出错误修复 (RuntimeError: 3120 vs 4680)
*   **问题描述**: 在使用 `num_frame_per_block=3` 进行 I2V 训练时，Input Frames 实际上是 22 帧 (1 Frame0 + 21 生成帧)。默认的 KV Cache 大小是按 max_num_frames (21) 计算的，导致最后一帧溢出。
*   **修改**:
    ```python
    # 增加 KV Cache 大小以容纳额外的 Frame 0
    self.kv_cache_size = (self.num_max_frames + 1) * self.frame_seq_length
    ```

### 1.2 I2V 视频静止/质量下降问题 (Mask Logic Fix)
*   **问题描述**: 之前的一个修复尝试中，我们在 `slice_y_for_block` 函数中错误地使用了 `start_frame <= 1` 来判断是否为第一块 (`is_first_block`)。这导致生成的第一个 Block (Frame 1-3) 被应用了 `Mask=1` (强制复制参考帧)，导致视频开场静止，并破坏了后续的运动生成历史。
*   **修改**:
    *   回退并纠正 `slice_y_for_block` 中的逻辑：
    ```python
    # 正确逻辑：只有 Frame 0 (参考帧本身) 使用 Mask=1
    # 所有生成帧 (Block 0, Block 1...) 都使用 Mask=0 以进行运动生成
    is_first_block = (start_frame == 0)
    ```
    *   确保 `initial_latent` 正确传递给所有 `generator` 调用。

### 1.3 Gradient Checkpointing 支持
*   **问题描述**: 开启 Gradient Checkpointing 时，Forward Pass 会重跑。KV Cache 的索引 (`global_end_index`) 是有状态的，重跑时索引未归位，导致索引错乱。
*   **修改**:
    *   新增 `_reset_kv_cache_indices` 辅助函数。
    *   在 Denoising Loop 的每一次 `generator` 调用前，显式重置 KV Cache 索引。

## 2. 推理相关修改 (`pipeline/causal_inference.py`)

### 2.1 修复 I2V 推理单帧输入断言错误
*   **问题描述**: 原逻辑要求 input frames 必须是 block size 的倍数。但在 I2V 任务中，input 只有 1 帧 (Frame 0)。
*   **修改**:
    ```python
    # 允许 single frame 输入
    if self.independent_first_frame or num_input_frames == 1:
        # I2V Logic
    ```

### 2.2 保持与训练一致的 I2V Mask 逻辑
*   **问题描述**: 推理代码中也存在类似的 `start_frame <= 1` 错误，导致推理出的视频开头静止。
*   **修改**:
    *   同步修正为 `start_frame == 0`，确保生成的第一个 Block 拥有正确的 Mask (Mask=0)，从而生成自然的运动。

### 2.3 恢复丢失的文件
*   **问题描述**: `pipeline/causal_inference.py` 文件曾经意外丢失，导致 `ModuleNotFoundError`。
*   **修改**:
    *   已重新创建该文件，并包含了上述所有最新的修复逻辑。

## 3. 遗留/注意事项

### 3.1 显存溢出 (OOM)
*   **现象**: 在最新的推理测试 (Step 784) 中，出现了 `CUDA out of memory`。
*   **原因**: 使用 1.3B 模型生成 22 帧且开启 VAE Decoding 时，VAE 模块需要巨大的显存。在一张 GPU 上同时跑 Pipeline + VAE 有时会显存不足。
*   **建议**:
    1.  推理时使用更小的 `num_output_frames` 进行测试。
    2.  如果必须生成长视频，考虑将 `return_latents=True`，先保存 Latents，再单独起一个脚本分批进行 VAE decode。
    3.  开启 `clear_video_memory=True` (如果支持) 来在 VAE 阶段前释放 DiT 显存。
