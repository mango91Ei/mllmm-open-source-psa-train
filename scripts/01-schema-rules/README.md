# 01-schema-rules — Schema 与规则引擎

> 英文目录名含义：`schema-rules` = 出参 Schema + 规则引擎。

**目录作用**：本模型"输出长什么样、字段怎么算、文本怎么收口"的规则唯一真源。
这些模块被数据构建、训练、早验、推理全链路反复 import，是工程里最核心的共享底座。

## 包含脚本

| 脚本 | 作用 |
|---|---|
| `json_schema.py` | 16 字段出参规范唯一真源：`FIELD_ORDER` / `BASE_FIELDS` / `PARSE_FIELDS` / 字数上限 / 校验函数 / 提示词 |
| `json_schema_s15.py` | s15 方位松绑版 Schema（与 `json_schema.py` 并存，经 `PSA_SCHEMA_MODULE` 切换） |
| `schema_loader.py` | 按名字动态加载 Schema 模块（`core` / `s15`） |
| `ziwu_liuzhu.py` | 子午流注 / 时辰经络：十二时辰 ↔ 经络脏腑、五行偏盛、基础句生成 |
| `score_engine.py` | 确定性评分引擎：主星权重、四化加减、煞星扣分，每项可复算 |
| `deterministic_fix.py` | 确定性收口层 `repair()`：字段重排、基础字段真值回填、缺段兜底（推理与早验共用） |

## 使用方式

- 作为模块被其它脚本 `import`（`scripts/` 分类目录已自动加入 `sys.path`）：
  `from json_schema import validate_text`、`from deterministic_fix import repair`
- 单独自检：
  ```bash
  python scripts/01-schema-rules/json_schema.py     # 校验自带 EXAMPLE 是否合规
  python scripts/01-schema-rules/ziwu_liuzhu.py     # 打印时辰/经络/偏盛演示
  ```

## 注意

- 改 Schema 字段顺序、字数上限会同时影响训练口径与线上收口，务必同步 `psa_ml_dl/schema/`。
- `EXAMPLE` 为合成示例盘（虚构），仅用于格式自检与 few-shot 说明，非真实用户数据。
