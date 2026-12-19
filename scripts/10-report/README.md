# 10-report — 报告生成

> 英文目录名含义：`report` = 报告。

**目录作用**：把模型测试结果整理成可阅读的 HTML 报告，方便对比各代模型的套话率、因果连接词占比与失败样例。

## 包含脚本

| 脚本 | 作用 |
|---|---|
| `gen_model_test_report.py` | 读取模型测试结果，生成 HTML 测试报告（套话探针、因果连接词统计、失败样例清单） |

## 使用方式

```bash
python scripts/10-report/gen_model_test_report.py
```

## 注意

- 报告输入来自 `05-eval/run_model_test.py` 的输出；结果文件默认在 `logs/` 下，不入库。
- 生成的 HTML 仅本地查看，不随仓库分发。
