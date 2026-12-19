# 07-inference — 推理与接口调用

> 英文目录名含义：`inference` = 推理调用。

**目录作用**：把训练好的模型跑起来的两个入口——本地 Peft adapter 推理（验证用）与线上 Ollama 接口推理（含确定性收口），两者都走 `json_schema.validate_text` 校验。

## 包含脚本

| 脚本 | 作用 |
|---|---|
| `infer_jsonout.py` | 本地推理封装：加载 4bit 基座 + Peft adapter，逐条生成 → `repair()` 收口 → 校验；支持单条与 `--batch N` 批量 |
| `ollama_infer_fixed.py` | 线上 Ollama 推理封装：POST `http://127.0.0.1:11434/api/chat`，出参做确定性收口 + 校验 |

## 使用方式

```bash
# 本地单条推理
python scripts/07-inference/infer_jsonout.py "1992-03-15 10:30:00" 男
python scripts/07-inference/infer_jsonout.py --batch 20

# 线上 Ollama 推理（需本地已启动 ollama serve 并加载模型）
python scripts/07-inference/ollama_infer_fixed.py --input input.json
python scripts/07-inference/ollama_infer_fixed.py --batch cases.jsonl --limit 2
```

## 注意

- 两处示例日期均为虚构占位（非真实用户样本）。
- 模型路径 / 接口地址均可用环境变量覆盖，默认指向本机回环地址。
- 线上文本质量下限由 `deterministic_fix.repair()` 兜底：分数回填、时辰经络回填、空段兜底。
