# 08-export — 模型合并导出与上线

> 英文目录名含义：`export` = 合并与导出。

**目录作用**：把训练得到的 LoRA adapter 变成可部署的模型文件——反量化、GPU fp16 真合并、转 GGUF、量化、生成 Modelfile、打印上线命令链。全流程默认 `--dry-run`，不会自动改动线上。

## 包含脚本

| 脚本 | 作用 |
|---|---|
| `dequant_to_fp16.py` | NF4 → fp16 反量化（CPU 逐层替换，不占 GPU 显存） |
| `merge_gpu_fp16.py` | GPU fp16 真合并：把 LoRA 权重焊进基座，避免 4bit merge 的舍入误差 |
| `make_modelfile.py` | 由 Schema 提示词生成 Modelfile（SYSTEM 唯一来源） |
| `promote_s22_export.py` | S22 导出链：GGUF F16 → Q8_0 → Modelfile，默认 `--dry-run`，`--confirm` 才执行 |

## 使用方式

```bash
python scripts/08-export/promote_s22_export.py --dry-run     # 只看计划
python scripts/08-export/promote_s22_export.py --confirm     # 执行导出

# 也可走统一入口（只打印 7 步上线命令链，不自动改线上）
python -m psa_ml_dl export --config configs/s22.yaml --plan
```

## 注意

- 转 GGUF 与量化依赖本机 llama.cpp 工具链，路径用 `PSA_GGUF_CONVERT` / `PSA_GGUF_QUANT` 指定。
- 导出目录用 `PSA_EXPORT_DIR` 指定，默认 `<work_root>/export/S22-model`。
- `.gguf` 权重文件被 `.gitignore` 排除，不入库；发布请走 Release / 网盘 / LFS。
