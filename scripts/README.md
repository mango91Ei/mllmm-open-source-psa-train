# scripts/ — 精选代表性脚本

本目录从历次迭代的脚本中精选出 **22 个代表性脚本**，按用途分类留存，
配套 `psa_ml_dl/`（统一训练工程）对照阅读：`psa_ml_dl` 是去重合并后的"现行版"，
本目录是各技术点的"原始实现"，可以单独运行或按需 import。

> 使用说明：分类目录自动加入 `sys.path`（跨分类 `import json_schema` 等直接可用），
> 路径统一走环境变量 / 相对路径（默认指向仓库根，见根 README 的「环境变量」）。

## 目录结构

| 目录 | 数量 | 用途 |
|---|---:|---|
| `01-schema-rules/` | 6 | 16 字段出参规范、子午流注、评分引擎、确定性收口（被多处 import 的核心模块） |
| `02-data-build/` | 2 | S22 数据构建（四化总述句注入 + 门禁）、本地排盘引擎批量造真盘 |
| `03-text-refine/` | 1 | 解析文本精炼（填充词/句式清理） |
| `04-train/` | 2 | QLoRA 训练主程序、训练暂停/继续控制 |
| `05-eval/` | 4 | 逐条早验、N1–N14 指标、盘级 N2 门禁、模型全量测试 |
| `07-inference/` | 2 | 本地 Peft 推理封装、线上 Ollama 推理封装（含收口） |
| `08-export/` | 4 | NF4 反量化、GPU fp16 合并、Modelfile 生成、GGUF 导出 |
| `10-report/` | 1 | 测试报告 HTML 生成 |

> 每个分类目录下另有一份 `README.md`，用中文说明该目录的职责、内含脚本与运行方式。

## 脚本清单

### 01-schema-rules
| 脚本 | 说明 |
|---|---|
| `json_schema.py` | 16 字段出参规范唯一真源：`FIELD_ORDER` / `BASE_FIELDS` / `PARSE_FIELDS` / 校验 / 提示词 |
| `json_schema_s15.py` | s15 方位松绑版 schema（经环境变量 `PSA_SCHEMA_MODULE=json_schema_s15` 切换） |
| `schema_loader.py` | 按名字动态加载 schema 模块（core / s15） |
| `ziwu_liuzhu.py` | 子午流注 / 时辰经络（十二时辰 ↔ 经络脏腑） |
| `score_engine.py` | 确定性评分引擎（主星权重、四化加减、煞星扣分，可逐项复算） |
| `deterministic_fix.py` | 确定性收口层 `repair()`：字段重排、基础字段回填、缺段兜底（推理/早验共用） |

### 02-data-build
| 脚本 | 说明 |
|---|---|
| `build_s22_train.py` | S22 数据构建：命格总览注入权威四化总述句 + 涨字门禁（默认 dry-run，`--confirm` 才落盘） |
| `gen_plates.py` | 调本地排盘引擎批量造真盘（AES-ECB 封装请求；密钥走 `PSA_AES_KEY`，默认不内置） |

### 03-text-refine
| 脚本 | 说明 |
|---|---|
| `refine_text.py` | 解析文本精炼：填充词模式、句式清理（`FILLER_CLAUSE_PATTERNS` 等） |

### 04-train
| 脚本 | 说明 |
|---|---|
| `train_jsonout.py` | QLoRA 训练主程序（数据长度校验 → 4bit 基座 → LoRA 续训 → 合并保存） |
| `train_ctl_s22.py` | S22 训练暂停/继续/状态（写读 stop flag，只碰文件不碰 GPU） |

### 05-eval
| 脚本 | 说明 |
|---|---|
| `early_check_s19.py` | 逐条早验：抽样推理 → 收口 → 校验 → 汇总硬红线（支持断点续跑） |
| `metrics_s19.py` | N1–N14 指标计算（含方向/借宫/四化覆盖等） |
| `s22_eval.py` | 盘级 N2 门禁判定 + 文本质量（套句/复述/万能句） |
| `run_model_test.py` | 模型全量测试（套话探针、因果连接词统计） |

### 07-inference
| 脚本 | 说明 |
|---|---|
| `infer_jsonout.py` | 本地推理封装（Peft adapter + 收口 + 校验） |
| `ollama_infer_fixed.py` | 线上 Ollama 推理封装（`/api/chat` + 收口 + 校验） |

### 08-export
| 脚本 | 说明 |
|---|---|
| `merge_gpu_fp16.py` | GPU fp16 真合并（LoRA 焊进基座，避免 4bit merge 舍入误差） |
| `dequant_to_fp16.py` | NF4 → fp16 反量化（CPU 逐层替换，不占 GPU） |
| `make_modelfile.py` | 由 schema 提示词生成 Modelfile（`SYSTEM` 唯一来源） |
| `promote_s22_export.py` | S22 导出链：GGUF F16 → Q8_0 → Modelfile（默认 `--dry-run`，`--confirm` 执行） |

### 10-report
| 脚本 | 说明 |
|---|---|
| `gen_model_test_report.py` | 模型测试报告 HTML 生成器 |

## 运行方式

```bash
# 在仓库根目录执行；依赖见 requirements.txt
python "scripts/02-data-build/build_s22_train.py"          # 默认 dry-run
python "scripts/02-data-build/build_s22_train.py" --confirm
python "scripts/08-export/promote_s22_export.py" --dry-run
```

> 数据/模型/日志不在本仓库分发：运行前把数据放到 `data/`，或设置 `PSA_WORK_ROOT` 指向你的工作目录。
> 日常新流程推荐用统一入口 `python -m psa_ml_dl <命令> --config configs/<stage>.yaml`（见根 README）。
