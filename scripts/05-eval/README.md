# 05-eval — 早验评估与指标

> 英文目录名含义：`eval` = 评估（early-check 早验 + metrics 指标）。

**目录作用**：回答"这代模型到底行不行"。包含逐条早验（带断点续跑）、N1–N14 指标计算、盘级 N2 门禁判定，以及模型全量测试（套话探针、因果连接词统计）。

## 包含脚本

| 脚本 | 作用 |
|---|---|
| `early_check_s19.py` | 逐条早验：抽样推理 → 收口 `repair()` → 校验 → 汇总硬红线（结构 16/16、基础字段回填、分数末句一致、token 触顶=0）；支持 `--ckpt` 断点续跑 |
| `metrics_s19.py` | N1–N14 指标计算：方向、借宫、四化覆盖、复述率等 |
| `s22_eval.py` | 盘级 N2 门禁判定 + 文本质量（套句/复述/万能句）；不通过退出码 4 |
| `run_model_test.py` | 模型全量测试：套话探针、因果连接词统计，可生成测试报告数据 |

## 使用方式

```bash
# 逐条早验（80 条约 2h10m；--ckpt 断点续跑，完成自动删断点）
python scripts/05-eval/early_check_s19.py --n 80 --ckpt logs/early_check.json.partial.jsonl

# 盘级门禁（N2 不达标退出码 4）
python scripts/05-eval/s22_eval.py --report logs/s22_eval_report.json

# 模型测试（冒烟 2 条 / 正式 10 条）
python scripts/05-eval/run_model_test.py --n 2 --seed 20261130 --source eval
```

## 注意

- 评估遵循"**盘级 N2 才是真实门禁**"：单条过了不算过，整盘 16 字段都过才算。
- 早验与线上推理共用同一份收口层 `deterministic_fix.repair()`，保证"测的是什么，线上就是什么"。
- 早验结果文件（`logs/*.json`）不入库。
