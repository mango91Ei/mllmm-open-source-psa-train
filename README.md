# 天纪大模型 · 训练工程

紫微斗数结构化解盘模型的 QLoRA 训练工程，从 S05 迭代到 S22，链路是「数据构建 → QLoRA 续训 → 早验 → 门禁评估 → 导出 GGUF」。历次散落的训练、数据、评估脚本统一收进 `psa_ml_dl` 一个包，按阶段配置驱动。

配套项目：

- 解盘模型（GGUF + Modelfile）：[mllmm-open-source-s22-model](https://github.com/mango91Ei/mllmm-open-source-s22-model)
- 排盘与解盘后端：[mllmm-open-source-backend-psa](https://github.com/mango91Ei/mllmm-open-source-backend-psa)
- 移动端 H5：[mllmm-open-source-mobile-web](https://github.com/mango91Ei/mllmm-open-source-mobile-web)
- S22 模型 20 份完整入参出参：[docs/s22-io-samples-20.md](https://github.com/mango91Ei/mllmm-open-source-backend-psa/blob/main/docs/s22-io-samples-20.md)

在线演示：[元局奇门](http://39.105.88.194/qm/) - [元局紫微](http://39.105.88.194/psa/) - [网页版](http://39.105.88.194/web/)。演示站只放了界面和排盘交互，没有解盘模型；本地按下面步骤部署后即可体验完整解盘。

## 任务

输入是排盘投影后的 JSON（生辰、四柱、十二宫、四化、时辰经络等），输出固定 16 个字段的解读 JSON：事业、健康、婚姻、财运、大运、命格总览、适合方位，各自带分数与解析。

## 运行

```bash
git clone https://github.com/mango91Ei/mllmm-open-source-psa-train.git
cd mllmm-open-source-psa-train
pip install -r requirements.txt
```

按顺序走一遍 S22：

```bash
# 体检：检查配置、路径和 GPU，缺数据时提示 MISSING 属正常
python -m psa_ml_dl doctor --config configs/s22.yaml

# 查看 S05 → S22 时间线
python -m psa_ml_dl stages

# 数据构建，默认 dry-run 只过门禁不写文件，加 --confirm 才落盘
python -m psa_ml_dl data --config configs/s22.yaml --confirm

# 训练，先 --dry-run 校验配置和路径
python -m psa_ml_dl train --config configs/s22.yaml --dry-run
python -m psa_ml_dl train --config configs/s22.yaml

# 早验：80 条逐条推理、收口、校验，约 2 小时
python -m psa_ml_dl early-check --config configs/s22.yaml

# 门禁评估，不通过退出码为 4
python -m psa_ml_dl eval --config configs/s22.yaml

# 导出：合并 fp16、生成 Modelfile、打印上线命令链（不改动线上）
python -m psa_ml_dl export --config configs/s22.yaml --merge-run
python -m psa_ml_dl export --config configs/s22.yaml --plan
```

训练跑起来后，另开一个窗口可以随时暂停和继续：

```bash
python -m psa_ml_dl control pause  --config configs/s22.yaml
python -m psa_ml_dl control status --config configs/s22.yaml
python -m psa_ml_dl control resume --config configs/s22.yaml
```

## 环境

| 项 | 要求 | 说明 |
|---|---|---|
| 系统 | Windows 10/11 或 Linux x86_64 | 需 NVIDIA 驱动和 CUDA 12.x；macOS 不支持 bitsandbytes 4bit 训练 |
| CPU | 4 核以上 | 数据构建、指标、收口校验只用 CPU |
| 内存 | 16 GB 起，推荐 32 GB | 训练加载基座和分词器约 8–12 GB，导出阶段更高 |
| GPU | NVIDIA，8 GB 显存起 | RTX 5060 8GB 实测显存峰值约 7.2 GB |
| 磁盘 | 30 GB 可用 | 基座约 2 GB、合并 fp16 约 6 GB、三档 GGUF 约 11 GB，另加检查点 |
| Python | 3.10 以上，验证环境 3.13.14 | torch 2.11.0+cu128、transformers 4.57.6、trl 0.29.1、peft 0.22.0、bitsandbytes 0.50.2、datasets 5.0.1、accelerate 1.16.0 |
| 导出工具 | llama.cpp、Ollama | 仅导出和推理需要：`convert_hf_to_gguf.py`、`llama-quantize` |

数据构建、指标复算和收口自检可以纯 CPU 跑；训练和早验要 GPU，导出量化时内存占用会明显上升。8GB 卡上单轮训练约 3 小时，80 条早验约 2 小时 10 分。

## 数据目录

仓库不带训练数据。默认工作根就是仓库根（`configs/base.yaml` 里 `paths.work_root: "."`），数据按下面的结构放好就能直接跑 s22 配置：

```
data/jsonl/train/s21_train.jsonl   # S22 数据构建的输入
data/jsonl/train/s22_train.jsonl   # 训练集，data 阶段生成
data/jsonl/eval/s19_eval.jsonl     # 早验集，80 条
out/merged_s07_fact/               # 基座
out/adapter/s21_ca/                # 续训的起点 adapter
logs/                              # 构建报告、早验结果、训练日志
```

目录换了的话，改 `configs/base.yaml` 的 `paths.work_root`，或者设环境变量 `PSA_WORK_ROOT`（优先级更高）。

## 环境变量

| 变量 | 用途 |
|---|---|
| `PSA_WORK_ROOT` | 工作根目录，覆盖 `paths.work_root` |
| `PSA_GGUF_CONVERT` | `convert_hf_to_gguf.py` 路径 |
| `PSA_GGUF_QUANT` | `llama-quantize` 路径 |
| `PSA_EXPORT_DIR` | 导出目录，默认 `<work_root>/export/S22-model` |
| `PSA_SCHEMA_MODULE` | 提示词 schema，默认 `json_schema_s15`，`json_schema` 为历史基线 |
| `PSA_AES_KEY` / `PSA_SYS_CODE` | `gen_plates.py` 调本地排盘引擎用的加密参数，没有默认值 |

## 几个关键做法

- **数据门禁**：每代构建先查四化覆盖、字数涨幅（<8%）、套句和复述，不过门禁一字节不写盘。
- **确定性收口层** `fix/deterministic_fix.py`：重排 16 字段、基础字段真值回填、时辰经络回填、分数末句统一。推理和早验共用，不改模型也不改训练数据。
- **分数由规则算**：`score_engine` 按主星权重、四化加减、煞星扣分计算，不靠模型估。
- **随时暂停续跑**：每 2 步写完整检查点，靠 stop flag 在步末停下，不 kill 进程。
- **8GB 显卡适配**：分块交叉熵（`chunk_ce`）和分块注意力（`lean_attn`）。
- **评估**：盘级 N2（四化全覆盖的盘占比）≥ 95%；硬红线是结构 16/16、基础字段回填、分数末句一致、token 触顶为 0。

方法细节、时间线和指标口径见 [docs/TRAINING_OVERVIEW.md](docs/TRAINING_OVERVIEW.md)。

## 目录

```
psa_ml_dl/    统一训练包：data / train / eval / fix / schema / export
configs/      base.yaml、s20 / s21 / s22.yaml、stages_history.yaml、pipeline/
scripts/      从历史脚本挑出的 22 个代表性脚本，按用途分目录
docs/         TRAINING_OVERVIEW.md，训练总览
```

`scripts/` 下的脚本和 `psa_ml_dl` 的模块大致对应，能单独运行也能被 import，清单见 [scripts/README.md](scripts/README.md)。想先确认环境可用：

```bash
python -m psa_ml_dl --version
python -m psa_ml_dl --help
python -m psa_ml_dl stages
```

## 许可

Apache License 2.0，详见 [LICENSE](LICENSE)。项目仅供传统文化研究与学习，不构成任何命理决策、投资、医疗或人生建议。
