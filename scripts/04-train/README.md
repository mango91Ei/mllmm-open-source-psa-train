# 04-train — 训练执行与控制

> 英文目录名含义：`train` = 训练；含执行入口与暂停/续训控制。

**目录作用**：QLoRA 训练主程序与训练过程的启停控制。主程序负责"数据校验 → 4bit 基座 → LoRA 续训 → 保存"，控制脚本负责在另一个窗口随时暂停/恢复训练。

## 包含脚本

| 脚本 | 作用 |
|---|---|
| `train_jsonout.py` | QLoRA 训练主程序：K1 长度校验（超长直接拒训不截断）、NF4 4bit 基座、LoRA 续训、检查点保存；子命令 `smoke / train / status / merge` |
| `train_ctl_s22.py` | S22 训练暂停/继续/状态：写读 stop flag 与 pause_state，只碰文件不占 GPU |

## 使用方式

```bash
# 训练（先 --dry-run 校验配置与路径）
python -m psa_ml_dl train --config configs/s22.yaml --dry-run
python -m psa_ml_dl train --config configs/s22.yaml

# 训练运行时在另一窗口控制
python scripts/04-train/train_ctl_s22.py pause
python scripts/04-train/train_ctl_s22.py status
python scripts/04-train/train_ctl_s22.py resume
```

## 注意

- 8GB 显存可跑（4bit 基座 + LoRA），工程已内置分块交叉熵 `chunk_ce` 与分块注意力 `lean_attn`。
- 基座、adapter、数据路径均由 `configs/*.yaml` 决定，可用 `PSA_WORK_ROOT` 覆盖工作根。
