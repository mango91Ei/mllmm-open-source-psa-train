# 紫微斗数 JSON 结构化解析模型 — 训练总览（S05 → S22）

> 更新：2026-12-19
> 工程路径：`psa-ml-dl`（本仓库，统一训练工程）
> 数据/模型根：仓库根（`configs/base.yaml: paths.work_root = "."`，可用环境变量 `PSA_WORK_ROOT` 覆盖）
> 当前线上：`wh-ai-psa:latest` = **S19**（回退 tag `s16-rollback` 保留）
> 最新版本：**S22** 已完成训练、早验与盘级门禁（N2 100%），GGUF 已导出，待人工切换上线

---

## 0. 一句话概览

这是一个 **Qwen2.5-3B 的 QLoRA(LoRA) 续训工程**：输入 1221 排盘投影 JSON（唯一数据源），
输出严格 16 字段 JSON 命理解读；经过 S05→S22 共 17 个阶段迭代，把“格式→流注→事实→深度→
三字段→方位→门禁→采样→N2”逐项打磨，并配套了**数据门禁 → 训练 → 早验 → 盘级门禁 → 导出上线**
的可复现闭环。本工程把历次重复脚本合并为一份配置驱动的统一代码。

---

## 1. 训练任务与内容

### 1.1 任务定义
- **输入**：`1221` 排盘服务查询结果的投影（JSON），包含：农历生辰/生肖/性别/出生时间/四柱、
  十二宫宫名天干主星诸星（庙旺）、五行局阴阳、命主身主、先天卦后天卦、**四化落宫**、
  **空宫借宫**、**时辰经络/当令脏腑/五行偏盛** 等（预计算事实，视为唯一真源）。
- **输出**：**严格 16 字段 JSON**（字段名与顺序固定，值全为字符串）：
  `事业分数, 事业解析, 健康分数, 健康解析, 农历生辰, 命主性别, 命主生辰, 命格总览,
  四柱信息, 婚姻分数, 婚姻解析, 当前十年大运分数, 当前十年大运解析, 财运分数, 财运解析, 适合方位`
- **约束**（SYSTEM_PROMPT 最高纪律）：不得重新排盘/推算宫位；四化落宫与空宫借宫必须与入参逐字一致；
  基础字段原样回填；写“评 X 分。”末句；不得出现书名/作者名/流派名。

### 1.2 解析段结构与文风（schema s15，S15 起统一口径）
每段解析按六步写：**判断先行 → 流注依据 → 类象桥接 → 星曜佐证 → 可操作收束 → 分数依据**；
主线是**子午流注**（时辰→经络→脏腑→五行→类象）；「适合方位」必须落地到固定方位表
（`子=正北, 丑=北偏东, …`）+ 迁移宫 + 四化禄忌，不再整段免责。
字数约束：命格总览、五年大运段 ≤500 字，其余解析段 ≤330 字。

### 1.3 数据门禁（每代构建脚本内置）
至少包含：`validate_text`（16 字段 + 基础真值）、评估集 input MD5 泄漏=0、
四化覆盖率不退化、套句=0、复述=0、空段=0、字数增幅 <8%；s22 新增「盘级四化全覆盖」显著提升。

### 1.4 收口层（deterministic_fix.repair，推理/早验共用）
模型输出先经过确定性收口再验收：别名归一、空段/缺因果兜底、时辰经络回填、
五分数末句统一、四化落宫解析、套句净化（`refine_prose`）、复述去重（`REPHRASE_DEDUP_ON`）、
流注差异化改写（`diversify_liuzhu`）、JSON 末尾补 `}` 等。

### 1.5 训练-早验闭环
```
data build（门禁） → train（QLoRA 续训，可 pause/resume）
   → early-check（80 条逐条生成 → repair 收口 → validate → N1–N14）
   → eval（盘级 N2 门禁 ≥95% + 硬红线 + 三代对比）
   → export（fp16 合并 → GGUF F16 → Q8_0 → Modelfile → ollama create/cp，人工确认）
```

---

## 2. 关键迭代记录（时间线 S05 → S22）

### 2.1 总表

| 阶段 | 日期 | 训练目标（一句话） | 数据 | 关键参数（lr / epochs / max_len） | 产物 adapter | 结果/备注 |
|---|---|---|---|---|---|---|
| S05 | 11-30 | 两段式文本 → 16 字段紧凑 JSON（格式微调） | data/jsonl/train/base_train.jsonl（1160） | 1e-4 / 2 / 2560 | s05_jsonout | loss 0.334；4.6h |
| S06 | 12-01 | 子午流注六段结构重训（C1 确定性重组） | data/ziwu（1160） | 1e-4 / 2 / 2560 | s06_ziwu | loss 0.419 |
| S07 | 12-02 | 事实前置注入：四化落宫/空宫借宫写入 input | 事实前置版 | 1e-4 / 2 / 3456 | s07_fact | 产出 `merged_s07_fact`，成为 S15+ 统一基座 |
| S08 | 12-04 | depth 深度增强 | convergence 系 | - | s08_depth | |
| S10 | 12-04 | C3 数据深度训练 | c3 | - | s10_c3 | **教训：max_len 不足导致截断（5/5 格式跑偏）→ 后续 K1 校验** |
| S11 | 12-05 | C3 二轮 | c3 | - | s11_c3 | **教训：4bit merge 舍入误差 → 后续 GPU fp16 真合并** |
| S12 | 12-08 | 三字段入口（是否解析路由，模型内化排盘） | s12_three_field | - | s12_ca | 3120 条按年份切分 train/val/test |
| S13 | 12-10 | 数据修复：方位扩样/分数校准/四化补齐 | data/s13 | - | s13_clean | 引出 S15 去模板（骨架/套句）路线 |
| S14 | 12-14 | 基线打底：s12_ca + dropout 0.10（引入 train_s14） | s13 | 5e-5 / 1 / 3712 | s14_ca | 建立 K1 前置校验 + 双模式（continue/fresh） |
| S15 | 12-14 | **schema s15 方位松绑** + DeepSeek 改写去模板；G1–G5 | s15 | 3e-5 / 1 / 3840 | s15_ca | loss 0.119；s15 prompt 从此统一口径 |
| S16 | 12-15 | G1–G9 九道门禁（分数分化/固定方位/流注锚定） | s16（868） | 5e-5 / 2 / 3840 | s16_ca | rank16/alpha32/dropout0.10 |
| S17 | 12-15 | G1–G12 十二道门禁（四化落宫完整/化科段级覆盖/万能句禁令） | s17（631） | 5e-5 / 1 / 3840 | s17_ca | loss 0.110 |
| S18 | 12-15 | **分数稀有度采样** + **随时暂停/续训** | s17 | 5e-5 / 1 / 3840 | s18_ca | 分块 CE + lean_attn 省 3~4GB；loss 0.032 |
| S19 | 12-16 | S19 数据修复（时辰经络回填/化科入核心四段/四化落宫补全） | s19（631）+ eval_set 80 | 3e-5 / 1 / 3840 | s19_ca | loss 0.138；A/B 36/36；**上线 latest（当前线上）** |
| S20 | 12-17 | 数据根治：去套句(2029→0)+去复述(2041→0) | s20（631） | 2e-5 / 1 / 3840 | s20_ca | loss 0.134；套句/复述清零（早验 3 句残留） |
| S21 | 12-18 | N2 定向增强：`<化星>坐守` 裸名补四化标签（138 处） | s21（631） | 1.5e-5 / 1 / 3840 | s21_ca | loss 0.123；盘级 N2 87.5%→**86.25%**（未达 95%，门禁假阳性被揭露） |
| S22 | 12-18 | **根因修复**：命格总览注入权威四化总述句（治“化星落闲宫整段不提”） | s22（631） | 1.5e-5 / 1 / 3840 | s22_ca | **门禁 PASS**：盘级 N2 **100%**、N10 98.75%、N8 98.75%，套句/复述/万能句=0；早验 80/80 |

### 2.2 分阶段脉络（为什么会这样演进）

1. **格式期（S05–S07）**：先把输出从自由文本收敛为 16 字段 JSON（S05）；再换成子午流注六段骨架（S06）；
   最后把“四化落宫/空宫借宫”变成 input 里预计算好的事实——模型只负责组织语言（S07）。
   S07 的合并模型 `merged_s07_fact` 成了之后所有阶段的统一基座。
2. **深度/入口期（S08–S12）**：尝试加深理解（S08/S10/S11）；S12 做了「是否解析」三字段路由，
   让模型把排盘内化。期间踩了两个大坑：**截断**（S10）与**4bit merge 舍入**（S11），
   分别催生了 K1 校验与 GPU fp16 合并。
3. **数据质量期（S13–S17）**：S13 发现方位 100% 免责、分数塌缩、四化覆盖低，开始数据修复；
   S15 用 schema 松绑方位 + DeepSeek 改写去模板，并上线 **G1–G5** 门禁；S16→S17 把门禁加到
   **G1–G12**（分数分化、固定方位、流注锚定、四化落宫完整、化科段级覆盖、万能句禁令…）。
   训练主脚本在这一段定型为 `train_s14.py`（continue/fresh、K1、dropout 覆盖）。
4. **训练技巧期（S18–S19）**：S18 加入 **score_balance（分数稀有度采样）** 对冲分数众数塌缩，
   并把暂停/续训做成内建回调；同时上 **分块 CE + lean_attn** 省显存；
   S19 做最后的数据修复（时辰经络/化科/四化落宫），A/B 36/36 不输 S16 → **上线**。
5. **质量与指标打磨期（S20–S22）**：
   - S20：从**数据层**根治套句/复述（`refine_prose` + `diversify_liuzhu`），文字质量跃升；
   - S21：针对 N2 做「裸名补化星标签」，但漏标根因其实是**落闲宫的化星整段没出现** →
     方向错了，而且 `s21_eval.py` 的 N2 是**假阳性**（满分 400 比 95）；
   - S22：修正诊断后，改为在「命格总览」注入一句权威「四化引动：…」总述句（617/631 盘注入），
     并把门禁改成**盘级四化全覆盖 ≥95%（需 76/80 盘）**。

---

## 3. 使用的 ML/DL 技术

| 类别 | 技术 | 说明 |
|---|---|---|
| 基座 | **Qwen2.5-3B**（Qwen2ForCausalLM，hidden 2048、36 层、vocab 151936） | 4bit 加载后为 `merged_s07_fact`（事实前置注入版，统一基座） |
| 微调 | **QLoRA 4bit (nf4 + double quant) + LoRA** | `r=16, alpha=32, dropout=0.10`（continue 模式可运行时改 dropout；rank 不可改） |
| LoRA 目标层 | `q/k/v/o_proj + gate/up/down_proj` | 7 个 projection 全挂 |
| 训练框架 | **HuggingFace Transformers 4.57.6 + TRL 0.29.1 (SFTTrainer/SFTConfig) + PEFT 0.22 + bitsandbytes 0.50.2 + datasets 5.0.1 + accelerate 1.16** | PyTorch 2.11.0+cu128 / RTX 5060 8GB |
| 训练超参 | `epochs=1, lr=1.5e-5, cosine, warmup_ratio=0.03, max_grad_norm=0.3, seed=42, bf16, gradient_checkpointing` | `per_device_train_batch_size=1, grad_accum=16`；`logging_steps=5`；`save_steps=2` |
| 省显存 | **分块交叉熵**（`chunked_ce=512`，LeanSFTTrainer）+ **分块注意力**（`lean_attn`，chunk 512 + checkpoint） | 标准路径 3~4GB logits vs 分块 ~0.3GB；适配 sm_120 无 SDPA flash 内核 |
| 数据采样 | **`upweight_sihua`**（四化引用上采样）+ **`score_balance`**（`nonmode`，factor=3） | 对冲 prompt/分数众数塌缩；纯数据复制，不改 label |
| 防错校验 | **K1 token 校验** | 训练前扫全量 token，任一超 `max_len` 直接拒训（防 S10 截断重演） |
| 可中断训练 | **PauseResumeCallback**（stop flag → `save_checkpoint` → `should_training_stop`） | 每 2 步完整断点；`resume` 只认“权重 + trainer_state.json”双存在的完整 checkpoint |
| 收口层 | `deterministic_fix.repair` + `refine_prose` + `REPHRASE_DEDUP_ON` + `diversify_liuzhu` | 确定性修复：别名/空段/缺因果/时辰/分数末句/套句/复述 |
| 评估 | `early_check`（80 条）+ `metrics`（N1–N14 + soft_gate）+ `report`（盘级 N2 门禁 + 三代对比） | 硬红线：结构 16/16、基础回填、分数末句、时辰零错配、token 触顶=0 |
| 导出/部署 | fp16 GPU 合并 → GGUF **F16 → Q8_0** → Modelfile → Ollama | `wh-ai-psa:<stage>` + 回退 tag；线上 `latest` 人工切换 |

### 关键指标定义（N2/N8/N10 等）
- **盘级 N2（门禁口径）**：一盘四个化星全部以「星+化X」形式出现才算命中；`N2 = 全覆盖盘数 / n × 100`，
  门禁 `>=95%`（80 条需 ≥76 盘）。*星级 N2（命中总数/n×4）仅参考，不参与门禁*。
- **N10 流注四段**：事业/健康/婚姻/财运 四段是否都含当令经络表述，`>=97%`。
- **N8 禄忌借避位**：适合方位是否含禄/忌借避表述，`>=95%`。
- **文本质量**：套句=0、复述=0、≥30% 万能句=0。

---

## 4. 项目结构

见 `README.md`；模块职责：
- `scripts/`：从历史脚本中精选的 22 个代表性脚本（按用途分类，可独立运行/引用）；详见 `scripts/README.md`
- `data/`：**不随仓库分发**（语料涉及隐私与版权）；目录约定见 README「数据目录约定」
- `configs/`：`base.yaml`（公共路径+默认超参）、`s20/s21/s22.yaml`、`stages_history.yaml`（时间线档案）、`pipeline/`（历史 pipeline 配置）
- `psa_ml_dl/schema/`：`core`（校验真源）、`s15`（方位松绑 prompt）、`loader`
- `psa_ml_dl/data/`：`text`（对话拼装）、`builders`（S20/S21/S22 数据构建与门禁）
- `psa_ml_dl/train/`：`trainer`（统一训练）、`sampling`、`callbacks`、`chunk_ce`、`lean_attn`、`control`
- `psa_ml_dl/eval/`：`early_check`、`metrics`、`report`
- `psa_ml_dl/fix/`：`deterministic_fix`、`cliche_patch`
- `psa_ml_dl/export/`：`export`（fp16 合并 / Modelfile / 上线命令链）

---

## 5. 运行方式

```bash
cd <本仓库根目录>
PY=python

# 0) 体检（配置/路径/GPU；不占 GPU）
$PY -m psa_ml_dl doctor --config configs/s22.yaml

# 1) 数据构建（dry-run 看门禁；通过后 --confirm 落盘）
$PY -m psa_ml_dl data  --config configs/s22.yaml
$PY -m psa_ml_dl data  --config configs/s22.yaml --confirm

# 2) 训练（先 dry-run 确认配置，再真跑；支持随时暂停）
$PY -m psa_ml_dl train --config configs/s22.yaml --dry-run
$PY -m psa_ml_dl train --config configs/s22.yaml
$PY -m psa_ml_dl control pause  --config configs/s22.yaml
$PY -m psa_ml_dl control resume --config configs/s22.yaml
$PY -m psa_ml_dl control status --config configs/s22.yaml

# 3) 早验（需 GPU，80 条约 2h10m）
$PY -m psa_ml_dl early-check --config configs/s22.yaml

# 4) 门禁评估（盘级 N2；FAIL 退出码 4）
$PY -m psa_ml_dl eval --config configs/s22.yaml

# 5) 上线（人工执行；只打印命令链，不改 latest）
$PY -m psa_ml_dl export --config configs/s22.yaml --plan

# 其它
$PY -m psa_ml_dl stages                           # S05→S22 时间线
$PY -m psa_ml_dl cliche-patch status|apply|revert  # S22 上线前置套句短串补丁
```

**退出码约定**：`data` 门禁 FAIL → **2**；`eval` 门禁 FAIL → **4**；`doctor` 路径缺失 → **3**。
**配置方式**：复制 `configs/s22.yaml` 为 `configs/sXX.yaml`，改 `stage.* / data.* / export.*` 即可开新阶段。
**环境变量**（历史脚本的 `PSA_*`）已全部改为配置项（`schema / lr / max_len / chunk_ce / lean_attn …`）；
仅保留 `PSA_CHUNK_CE` 给分块 CE 的运行时读取（`train/chunk_ce.py` 内部用）。

---

## 6. 输出结果

### 6.1 产物
| 产物 | 路径（默认） |
|---|---|
| 训练数据 | `<work_root>/data/jsonl/train/s22_train.jsonl`（631 条） |
| Adapter | `<work_root>/out/adapter/s22_ca/`（adapter_model.safetensors 等） |
| 断点 | `<work_root>/logs/s22_ca_ckpt/checkpoint-N/`（每 2 步） |
| 训练日志/配置快照 | `<work_root>/logs/s22_ca_train.log`、`s22_train_config.json`、`s22_pause_state.json` |
| 早验结果 | `<work_root>/logs/s22_earlycheck_final.json`（`{metrics, cases}`） |
| 门禁报告 | `<work_root>/logs/s22_eval_report.json` |
| 导出 | `out/merged_s22_ca_truefp16/` → `out/wh-ai-psa-s22-F16.gguf` → `out/wh-ai-psa-s22-Q8_0.gguf` |

### 6.2 S19 / S20 / S21 / S22 实测指标对比（80 条同一评估集、同口径）
| 指标 | S19 | S20 | S21 | S22 | 口径 |
|---|---:|---:|---:|---:|---|
| **盘级 N2 四化全覆盖** | 85.00% | 87.50% | 86.25% | **100.00%** | 门禁 ≥95% |
| REF 星级 N2（仅参考） | 96.25% | 96.88% | 96.56% | 100.00% | 不门禁 |
| N10 流注四段 | 90.00% | 98.75% | 97.50% | **98.75%** | ≥97% |
| N8 禄忌借避位 | 100.00% | 100.00% | 98.75% | **98.75%** | ≥95% |
| 套句数 | 278 | 1 | 2 | **0** | =0 |
| 复述句数 | 274 | 0 | 0 | **0** | =0 |
| 跨段重复/盘 | 1.99 | 2.10 | 2.12 | 2.10 | 参考 |
| 万能句 ≥30% 数 | 4 | 0 | 0 | **0** | =0 |
| 字数/盘 | 1224 | 1103 | 1097 | 1119 | 参考 |
| 分数取值数 | 9 | 11 | 12 | **16** | 参考 |
| 分数 std | 4.66 | 5.34 | 5.33 | 5.10 | 参考 |

### 6.3 S22 结果（`logs/s22_eval_report.json`）
- **门禁 PASS**：盘级 N2 四化全覆盖 **100%（80/80 盘）**，N10 98.75%、N8 98.75%；套句/复述/万能句均为 0，字数 1119/盘，分数取值 16 个、std 5.1。
- 硬红线全过：结构 80/80、基础字段回填 80/80、分数末句一致 400/400、时辰经络零错配、token 触顶 0；早验 80 条逐条 PASS。
- 流程：数据构建 → QLoRA 续训（约 3h20m）→ 早验（约 2h07m）→ 门禁评估；权重已按 F16 → Q8_0 → Q4_K_M 导出。
- 上线：`latest` 仍为 S19 未动，确认后按 `export --plan` 命令链人工切换，S19 保留作回退。

---

## 7. 注意事项

1. **不要动线上 `wh-ai-psa:latest`**（当前 S19；S22 已通过门禁，待切换）；切换前先备份回退 tag（`ollama cp latest <rollback>`）。
2. **显存**：训练峰值约 7.2GB（8GB 卡可跑）；`chunk_ce=0` 或关 `lean_attn` 会 OOM。
3. **断点续训只认完整检查点**（`adapter_model.safetensors`+`trainer_state.json` 同时存在），
   半写目录会被自动忽略；`attack/` kill 不会污染已有断点。
4. **暂停后 adapter 是半成品**：`train` 退出前会写 `s22_pause_state.json(paused=true)`，
   必须 `control resume` 再 `train` 继续，**不要拿暂停态产物做早验/上线**。
5. **`upweight_sihua` 建议保持 1**：S21 初启误用 2 导致全量命中 → 步数 106→211 翻倍（已即时修正）。
6. **数据门禁不过不要硬写**：`data` 命令会 exit 2；若忽略继续训会重复踩坑。
7. **schema 用 s15**：`core/s12` 是历史基线（方位免责），S15+ 训练/早验必须是 s15。
8. **评估只看盘级 N2**（≥95%）；不要再被满分 400 的星级 N2（96%+ 恒过）误导（S21 的教训）。
9. **S22 上线前置可选**：`python -m psa_ml_dl cliche-patch apply`（清除“借宫之星只作参照”短串，
   会影响所有版本输出，需人工决定）。
10. 训练数据/模型体积大（数 GB），**不要提交到 Git**；本工程只存代码与配置。

---

## 8. 重构取舍：合并、修复、废弃项与未迁移脚本

### 8.1 重复（已合并/去重）
| 现象 | 处理 | 依据 |
|---|---|---|
| `train_s14.py` / `train_s18.py` / `train_s19.py` 内容 ~99% 相同（仅 `s18_`/`s19_` 前缀与默认路径差异） | 合并为 `train/trainer.py`（配置驱动） | 三个文件 diff 只差字面量；合并后行为一致 |
| `train_ctl.py` + `train_ctl_s18..s22.py` 6 份 | 合并 `train/control.py` | 仅 tag/flag 文件名不同 |
| `early_check_s14/17/18/19.py` | 取最新 `early_check_s19.py` 逻辑 → `eval/early_check.py` | 后版是前版超集 |
| `metrics_s17/18/19.py` | 取最新 `metrics_s19.py` → `eval/metrics.py` | N1–N14 最新口径 |
| `s21_eval.py` 与 `s22_eval.py` | 取 s22（修正口径）→ `eval/report.py` | s21 的 N2 为满分 400 假阳性 |
| `build_s20/s21/s22_train.py` 大量重复 PARSE/CLICHE/REPHRASE/泄漏/validate/chars 统计 | 合并 `data/builders.py` 共享 `_*` 辅助 | 同构代码统一，减少分叉 |
| `merge_gpu_fp16.py` + `make_modelfile.py` | 合并 `export/export.py` | 同属导出链路 |
| `json_schema.py` / `json_schema_s15.py` / `schema_loader.py` 以环境变量 `PSA_SCHEMA_MODULE` 切换 | `schema/loader.py` 显式 `schema: s15` 配置 | 去掉全局环境变量隐式依赖 |

### 8.2 冲突 / 已修复的 bug（取舍依据）
| 问题 | 处理 |
|---|---|
| **S21 门禁假阳性**：`s21_eval.py` 用 `sihua_full/n` 当 N2（满分 400），门禁写 `>=95` 恒为真（S19/S20/S21 全“通过”） | 采用 s22 修正：**盘级 N2**（满分 100）≥95；评测脚本 `eval/report.py` 已固化，并用 S21 复算验证 86.25% FAIL（exit 4） |
| **build_s20 / s21 门禁失败仍 exit 0**（只打印不退出） | 统一 `run_build` 返回 `safe`，CLI 门禁 FAIL → exit 2；仅 s22 原来有 exit 2 |
| **`upweight_sihua=2` 误配**（S21 初启所有 631 盘都含四化引用 → 全量 x2 → 步数 106→211） | 默认固定 1；文档警示；配置可配 |
| **收口层套句漏网**（“借宫之星只作参照”在句中，`_CLICHE_SUBSTR` 只有带后半句的长串） | 提供 `cliche_patch`（apply/revert/status），与 S22 上线前置保持一致；不默认应用 |
| **4bit merge 舍入误差**（S11） | 导出用 GPU fp16 真合并（`export --merge-run`） |
| **S10 截断事故** | 强制 K1 校验（train/trainer 内置） |
| **pause 半成品被当成功** | 训练写 `pause_state.json(paused)`；`eval`/后续流程应确认训练“完成”非暂停 |
| **N4/N11 指标名混淆**（`score_std_mean` 实为四维极差 std） | 保留 `range_std_mean`，metrics 里加 `dim_std/dim_distinct` + N11；沿用 s19 口径 |
| **zhi_dir/方位表** 双份真源 | 统一使用 `schema/core.py` 的 `ZHI_DIRECTION`（s15 prompt拼接） |

### 8.3 废弃 / 不建议参数
| 参数/默认 | 状态 | 说明 |
|---|---|---|
| `train_jsonout.py` 默认 `lr=1e-4, epochs=2, max_len=2560, save_steps=5` | **废弃**（不用于默认） | S05 早期；S15+ 用 3e-5→2e-5→1.5e-5、1 epoch、3840、save_steps=2 |
| `--rank/--alpha`（continue 模式） | **无效** | LoRA 形状固定，只在 `mode: fresh` 生效（配置注释） |
| `--dropout`（fresh 之外） | 仅 continue 运行时覆盖有效 | 现在默认 0.10 |
| `PSA_SAVE_TOTAL_LIMIT=160` | 保留（磁盘充足） | 注意 save_steps=2 + 106 步 → 约 53 个 ckpt（不会到 160） |
| `PSA_SCHEMA_MODULE` 环境变量 | **废弃** | 改 `schema: s15` 配置 |
| `PSA_LEAN_ATTN / PSA_ATTN_CHUNK / PSA_CHUNK_CE` | 环境变量 → 配置 | 值不变（512/512） |
| `eval_strategy='no'` | 保留 | 训练中不评估，避免 OOM；早验独立 |

### 8.4 未迁移（不可复用 / 非训练核心）
| 类别 | 原因 |
|---|---|
| `build_s15/s16/s17/s19_train.py`、`build_s19_fix.py`、`deepseek_expand.py`、`s19_fetch_data.py` | 依赖 **DeepSeek API 改写**与已冻结的中间日志（`logs/deepseek_expand_sXXf.jsonl` 等），**不可在本地无网络/无密钥复现**；其产物数据 `data/s15..s19` 已保留，配置直接指向即可 |
| `build_s12_three_field.py` / `build_s13_fix.py` / `build_ziwu_train.py` / `build_s07_train.py` | 早期一次性构造（S06–S13），产物数据保留；不在当前训练链路上 |
| `s19_ab36.py / s19_ab80.py / s19_fulltest_*.py` | A/B、全量验收脚本（上线前的临时测试），非训练流程 |
| `s18_gen_eval_plates.js` / `s19_gen_eval_plates.js` | Node 脚本生成评估盘（依赖 1221 排盘服务） |
| `*_backup.py`、`*.bak_s18`、`diag_*.py`、`speed_probe.py`、`lean_attn.py` 探针等 | 备份/诊断/探针，非训练核心 |
| `run_s14..s22_*.sh`、`run_*_pipeline.sh` | 已由 CLI 子命令 + 配置替代（阶段顺序可用 shell 组合） |
| `patch_s22_cliche.py` | 逻辑复刻为 `fix/cliche_patch.py`（对工程内副本操作） |

### 8.5 路径/环境
- 历史脚本中硬编码的绝对路径已全部收口到 `configs/base.yaml: paths`，可在不改代码的情况下迁移。
- 原 `train_s19.py` 会把 `s19_pause_state.json` / `s19_train_config.json` 写死（即使跑 S21/S22），
  本工程按 `stage.tag` 命名（`s22_pause_state.json` / `s22_train_config.json`）。

---

## 9. 复现一次完整训练（以 S22 为例）

```bash
cd <本仓库根目录>
PY=python

# Step1 数据（从 data/s21 生成 data/s22，门禁必须 PASS）
$PY -m psa_ml_dl data --config configs/s22.yaml            # 期望：inject 617 / leak 0 / +3.23% / PASS
$PY -m psa_ml_dl data --config configs/s22.yaml --confirm

# Step2 训练（15:32 启动 → 约 3h20m；可 pause/resume）
$PY -m psa_ml_dl train --config configs/s22.yaml --dry-run
$PY -m psa_ml_dl train --config configs/s22.yaml

# Step3 早验（80 条 × ~100s ≈ 2h10m）
$PY -m psa_ml_dl early-check --config configs/s22.yaml

# Step4 门禁（盘级 N2≥95% + 硬红线 + 文本质量；FAIL 退出码 4）
$PY -m psa_ml_dl eval --config configs/s22.yaml

# Step5 全绿后人工上线（export --plan 打印命令链；不自动改 latest）
$PY -m psa_ml_dl export --config configs/s22.yaml --plan
```
