# 版本历史

本文档记录项目的版本发布历史，与 GitHub Release/Tag 保持同步。

---

## 版本 v1.0.0 (2026-01-13)

### 概述
Self-Forcing-Ultra 首个正式版本，基于 Self-Forcing-Plus 项目迁移和优化。

### 主要功能
- ✅ 支持 T2V (文本到视频) 14B 模型训练
- ✅ 支持 I2V (图像到视频) 14B-480P 模型训练
- ✅ 4 步快速推理（步骤蒸馏）
- ✅ CFG 蒸馏优化
- ✅ 分布式训练支持 (FSDP)
- ✅ Web 演示界面

### 支持模型
| 模型类型 | 参数量 | 分辨率 |
|----------|--------|--------|
| T2V-14B | 14B | 480P |
| I2V-14B-480P | 14B | 480×832 |

### 配置文件
- `self_forcing_14b_dmd.yaml` - T2V 14B DMD 训练
- `self_forcing_14b_i2v_dmd.yaml` - I2V 14B DMD 训练
- 其他 1.3B 模型配置

### 已知问题
- 暂无

### 依赖版本
- Python >= 3.10
- PyTorch >= 2.4.0
- diffusers == 0.31.0
- transformers >= 4.49.0

### GitHub
- 仓库: https://github.com/Anachronism-N/Self-Forcing-Ultra
- Tag: v1.0.0

---

## 版本命名规范

版本号格式: `vX.Y.Z`

- **X (主版本)**: 重大架构变更或不兼容更新
- **Y (次版本)**: 新功能添加
- **Z (修订版本)**: Bug 修复或小改进

### 版本命名示例
- `v1.0.0` - 首个正式版本
- `v1.1.0` - 添加新功能
- `v1.1.1` - 修复 Bug
- `v2.0.0` - 重大架构更新

---
