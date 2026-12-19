# -*- coding: utf-8 -*-
"""
    early_check.py — 小样本早验门禁（合并 early_check_s14/s17/s18/s19）。

    ~~~ 作用
        训练完抽 n 条（默认 80）逐条推理 → repair 收口 → validate 校验 → 汇总指标 → 判硬红线
        上下游 => 上游 train 产出 LoRA adapter；下游 report.py 读本文件写的 json 出结论

        关键概念
            1. 早验=80 条快速摸底，够暴露结构性错误（JSON 破、分数塌缩、模板化）

            2. 收口 repair=确定性规则修复并回填基础字段，不是模型

            3. 硬红线=结构16字段/基础字段回填/分数末句一致/token 触顶，一条不过即整体 FAIL

        注意 => token 触顶按 tokens >= max_new_tokens*0.98 计，必须为 0；门禁 FAIL 时
        CLI 退出码 4
"""

# ---- 导入：标准库 + 工程内相对导入 ----
# 标准库：os 路径、json 读写、time 计时、statistics 本文件未直接用（历史兼容）
import os          # 路径拼接 / 判存在 / 建目录
import json        # 读写 json 文本
import time        # 记录单条推理耗时
import statistics  # 未直接使用，保留以免非必要改动

# 工程内相对导入：`..` 指上一层包 psa_ml_dl
from ..config import get                      # 安全读配置，取不到给默认值
from ..schema.loader import get_validator     # 取 's15' 版 16 字段校验器
from ..fix.deterministic_fix import repair    # 确定性收口：修复 + 回填
from ..data.text import build_prompt as _build_prompt  # 拼 Qwen <|im_start|> 模板
from . import metrics as M                    # 指标模块，调用 M.compute

# ---- 常量：字段名清单 ----
# 基础字段：输入里已有确定值，必须 100% 由 repair 回填，不许模型自己编
BASE_FIELDS = ['农历生辰', '命主性别', '命主生辰', '四柱信息']
# 四化点名、流注经络、模板句式等指标都在这里找
# 六个解析段：关键词类指标都在六段拼出的文本上做匹配
SEGS = ['事业解析', '健康解析', '婚姻解析', '财运解析', '当前十年大运解析', '命格总览']
# 用户在页面上两处都看得到分数，不一致即自相矛盾
# 五个分数字段 ↔ 五个解析段，一一对应，用于「末句评 XX 分」一致性检查
SCOREK = ['事业分数', '健康分数', '婚姻分数', '财运分数', '当前十年大运分数']
SCOREP = ['事业解析', '健康解析', '婚姻解析', '财运解析', '当前十年大运解析']
# 8 个正/隅方 + 8 个偏方位，共 16 个
# 16 个方位名：本文件未直接用（方位指标在 metrics），保留与历史脚本常量表一字不差
DIRS = ['正北', '正东', '正南', '正西', '东北', '东南', '西北', '西南',
        '北偏东', '东偏北', '东偏南', '南偏东', '南偏西', '西偏南', '西偏北', '北偏西']


def load_pool(src, seed, n):
    """
    从评估集 jsonl 可复现地抽 n 条（固定 seed 才保证跨代考同一份卷子）。
    """
    import random
    # 逐行读并解析，跳过空行；必须显式 utf-8，否则 Windows 下中文按 GBK 解码报错
    # 只保留去空白后非空的行：空行会让 json.loads('') 抛异常
    rows = [json.loads(l) for l in open(src, encoding='utf-8') if l.strip()]
    # 用独立随机源，不污染全局 random 状态
    random.Random(seed).shuffle(rows)
    # 评估集不足 n 条时切片不报错，只返回更少，故下游分母一律用 len(results)
    return rows[:n]


def _get(row, k, default=''):
    """
    安全取字段，取不到返回默认值。
    """
    # 模型输出字段不齐，直接 row[k] 会抛 KeyError 打断整轮早验
    v = row.get(k, default)
    return v


def run_early_check(cfg, n=None, seed=None, adapter=None, out=None, src=None, max_new_tokens=None):
    """
    跑一次完整早验，返回指标字典 m 并落盘 {"metrics": m, "cases": results}。
    参数为 None 时依次回落到配置、代码默认值；m['gate'] 为 'FAIL' 时 CLI 以退出码 4 结束。
    """
    # ---- 模型侧全是「重家伙」：只在真正跑早验时才 import ----
    # 延迟导入「重家伙」：只跑 data/train 等轻量命令时不必加载 torch
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    # early_check 段可能被写成 null，or {} 兜底，避免 None.get 崩
    # ---- 参数解析：命令行 > 配置 > 代码默认值 ----
    ec = cfg.get('early_check', {}) or {}
    # 优先级：命令行 > 配置 > 代码默认值
    # 用 is not None 判断而非直接判真假，否则 n=0 会被误认为「没传」
    n = int(n if n is not None else ec.get('n', 80))
    seed = int(seed if seed is not None else ec.get('seed', 20261211))
    max_new_tokens = int(max_new_tokens if max_new_tokens is not None else ec.get('max_new_tokens', 3456))
    # 路径解析：从左取第一个有值的，避免写三层 if
    src = src or ec.get('src') or get(cfg, 'data.eval_file')
    # 输出默认 logs/<stage>_earlycheck_final.json，供 report.py 读取
    out = out or ec.get('out') or os.path.join(get(cfg, 'paths.log_root'),
                                               '%s_earlycheck_final.json' % get(cfg, 'stage.tag', 'run'))
    # 基座模型目录（如 Qwen2.5-7B-Instruct 本地路径）
    base = get(cfg, 'paths.base_model')
    # LoRA adapter 目录：train 那一步写入
    adapter = adapter or get(cfg, 'stage.out_dir')
    # 字段规范版本，默认 s15（历史上定下，S19/S22 都沿用）
    schema = cfg.get('schema', 's15')

    # 前置检查：peft 只认 adapter_config.json，目录在但文件缺同样加载不了
    if not adapter or not os.path.exists(os.path.join(adapter, 'adapter_config.json')):
        # 用户用错命令而非程序 bug，SystemExit 只打消息不给 traceback
        raise SystemExit('adapter 不存在（请检查 stage.out_dir 或 --adapter）: %r' % adapter)
    # ---- 前置检查：宁可早失败，不要跑到一半才崩 ----
    # 评估集缺失也直接退出，避免跑到一半才崩
    if not os.path.exists(src):
        raise SystemExit('评估集不存在: %r' % src)

    # ---- 模型加载：先 4bit 基座，再贴 adapter ----
    # QLoRA 第一步：4bit 加载基座，显存约降到 1/4
    # load_in_4bit：7B 参数从 ~14GB 降到 ~4GB，单张消费级卡可跑
    # nf4 量化 + bfloat16 反量化计算 + 双重量化，同量级里精度最好
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    # 分词器必须与基座配套，否则切出的 token 编号对不上
    # trust_remote_code：允许执行权重仓库自带代码，只对可信来源开启
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    # device_map 钉死 0 号卡：auto 会把部分层挪到 CPU，反复搬运更慢且易 OOM
    model = AutoModelForCausalLM.from_pretrained(base, quantization_config=bnb,
                                                 dtype=torch.bfloat16, device_map={'': 0},
                                                 trust_remote_code=True)
    # QLoRA 第二步：把训练好的 adapter 贴到 4bit 基座上（不 merge，省显存且与训练一致）
    model = PeftModel.from_pretrained(model, adapter)
    # 必须 eval()：Dropout 开着会让同一输入每次结果不同，指标就不可复现
    model.eval()
    # flush=True：长任务逐行可见，否则会误以为卡死
    print('早验: adapter=%s | n=%d seed=%d' % (adapter, n, seed), flush=True)

    # 固定 seed 抽样：各代考同一份卷子，分数才可比
    rows = load_pool(src, seed, n)
    # 校验器签名：validate_text(文本, base=基准) -> (ok, obj, errs)
    # 循环外取一次，避免每条样本重复查表
    validate_text = get_validator('validate_text', schema)

    # ---- 逐条推理主循环：80 条通常几分钟 ----
    # results 攒每条明细，最终整体写进 cases
    results = []
    for i, row in enumerate(rows, 1):
        # input/output 可能是已解析的字典，也可能是 JSON 字符串，两种都兼容
        compact = row['input'] if isinstance(row['input'], dict) else json.loads(row['input'])
        # exp 不是用来对答案，而是取基础字段的确定值当回填基准
        # 不同时期造数据脚本格式不完全一样，兼容两种就不必重造历史评估集
        exp = row['output'] if isinstance(row['output'], dict) else json.loads(row['output'])
        # prompt 与训练用同一 schema，保证「训练见到的格式 = 早验见到的格式」
        prompt = _build_prompt(compact, schema)
        # 张量搬到模型所在设备，跨设备会直接报错
        # 用模型第一个参数的 device 代替硬编码 'cuda:0'，换卡不用改代码
        ids = tok(prompt, return_tensors='pt').to(next(model.parameters()).device)
        # 记开始时间，用于算单条耗时（异常耗时常是触顶前兆）
        t0 = time.time()
        # no_grad：推理不需要梯度，不记录可省 30%~50% 显存
        with torch.no_grad():
            # 贪心解码保证可复现；repetition_penalty=1.1 温和压制复读，过大反而写不全四化
            # do_sample=False 是硬要求：采样噪声会把 0.5 分波动误当成变好/变坏
            gen = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                 repetition_penalty=1.1,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        # 生成结果 = 输入 + 新增，必须切掉 prompt 部分再解码，否则 JSON 解析必失败
        # skip_special_tokens 丢掉 <|im_end|> 等标记，否则会混进 JSON 里
        raw = tok.decode(gen[0][ids['input_ids'].shape[1]:], skip_special_tokens=True)
        # 回填基准 = 答案里的基础字段确定值（出生、四柱这些不该让模型猜）
        base_truth = {k: exp.get(k, '') for k in BASE_FIELDS}
        # 时辰经络是 N10/N12 的判定基准，只能取输入值
        base_truth['时辰经络'] = compact.get('时辰经络', '')
        # 收口：返回 (修复文本, 解析对象, 日志)，第三个用不上
        # 模型原文常带 markdown 围栏、缺逗号、字段缺失，repair 按固定规则修掉
        fixed_raw, fixed_obj, _ = repair(raw, base=base_truth)
        # 线上也是「生成 → repair → 返回」，早验必须同口径，否则早验漂亮线上翻车
        # base=base_truth：基础字段直接取基准值，避免写错却因格式合法被判 PASS
        # 校验才是 PASS/FAIL 的最终裁判
        ok, obj, errs = validate_text(fixed_raw, base=base_truth)
        # 兜底成 {}：下游大量 .get(...)，拿 None 会直接 AttributeError
        obj = obj or fixed_obj or {}
        # 明细字段：status/errors 供 report 复算，tokens 判触顶，sec 看耗时
        # 'i' 为序号；birth/gender 只用于打印时人工核对
        results.append({'i': i, 'birth': compact.get('出生'), 'gender': compact.get('性别'),
                        'status': 'PASS' if ok else 'FAIL', 'errors': errs,
                        'input': compact, 'output': obj,
                        'tokens': int(gen[0].shape[0] - ids['input_ids'].shape[1]),
                        'sec': round(time.time() - t0, 1)})
        # 单条进度：%2d 对齐，是判断「没卡死」的依据
        print('  %2d/%d %s %s -> %s (%ss)' % (i, n, compact.get('出生'),
              compact.get('性别'), results[-1]['status'], results[-1]['sec']), flush=True)

    # ---- 硬红线：四条生死线，口径冻结 ----
    # 四条硬红线在此手算：逻辑必须直白，不依赖 metrics 里会演进的口径
    # 分母一律用实际条数，评估集不足 80 条时用 n 会算出假的不达标
    n_actual = len(results)
    # 硬红线 1：16 字段齐且校验 PASS
    struct_ok = sum(1 for r in results if len(r['output']) == 16 and r['status'] == 'PASS')
    # 硬红线 2：只核 2 个字段（输出侧与输入侧字段名不同，故显式映射），
    # 农历生辰/命主生辰由 repair 回填 + validate 兜住，口径如此
    # str 两侧再比：3 与 '3' 应视为相同
    base_ok = sum(1 for r in results if all(
        str(r['output'].get(k, '')) == str(r['input'].get(k_map, ''))
        for k, k_map in [('四柱信息', '四柱信息'), ('命主性别', '性别')]))

    # 硬红线 3：解析段末句「评 XX 分」必须等于对应分数字段，要求 100%
    # tail_tot 只统计真写了末句的（没写的无法判一致，不能算进分母）
    tail_ok = tail_tot = 0
    for r in results:
        o = r['output']
        for sk, pk in zip(SCOREK, SCOREP):
            import re
            # $ 锚点只认最后一句，防止正文中途提过分数就误判
            m = re.search(r'评\s*([\d.]+)\s*分\s*。?\s*$', str(o.get(pk, '')))
            if m:
                tail_tot += 1
                # 字符串比：'78.0' != '78' 判不一致，因为用户看到的字面值确实不同
                if m.group(1) == str(o.get(sk)):
                    tail_ok += 1
    # 硬红线 4：>= 上限 98% 即算触顶（末 token 常是 eos，严格相等会漏检）；必须为 0
    # 0.98 是留余量抓临界：撞上限时长度常差 1~2 个 token
    tokens_hit = sum(1 for r in results if r['tokens'] >= max_new_tokens * 0.98)

    # 先放硬红线 + 元信息，再 merge metrics：两者独立，一方失败另一方仍有值
    m = {'adapter': adapter, 'n': n_actual, 'seed': seed,
         'struct_16_pass': struct_ok, 'base_fill_ok': base_ok,
         'tail_ok': tail_ok, 'tail_total': tail_tot,
         'token_hit_limit': tokens_hit}
    try:
        m.update(M.compute(results))
        # metrics 也算了同名键，硬红线以本文件为准，覆盖回去保证判定与明细同源
        m['struct_16_pass'] = struct_ok
        m['base_fill_ok'] = base_ok
        m['tail_ok'] = tail_ok
        m['tail_total'] = tail_tot
    except Exception as e:
        # 不中断：80 条推理已跑完，cases 仍会存盘，指标可事后重算
        print('⚠ metrics 计算失败:', e, flush=True)

    # ---- 打印软门槛：一行一项，未过项最后汇总 ----
    # 软门槛逐项打印，一行一项，扫一眼就能看出哪项 FAIL
    for k, v in m.get('soft_checks', {}).items():
        print('  %-30s %s' % (k, 'PASS' if v else 'FAIL'), flush=True)
    # tpl_warn 为空表示没有命中率 >30% 的模板句
    if m.get('tpl_warn'):
        print('  ⚠ tpl_hits 高频句式记警(>30%):', m['tpl_warn'], flush=True)

    # 硬红线总判定：五项同时成立才算 PASS
    # tail_tot > 0 是防止「全都没写末句 → 分母 0 → 0 == 0 也算过」的漏判
    # ① 结构全 PASS ② 基础字段回填全对
    # ③ 至少一条真写了末句 ④ 末句全一致 ⑤ 无触顶
    hard = (struct_ok == n_actual and base_ok == n_actual and tail_tot > 0 and tail_ok == tail_tot and tokens_hit == 0)
    m['gate'] = 'PASS' if hard else 'FAIL'
    # gate_detail 给人看：只看 FAIL 无法定位挂在哪条红线
    m['gate_detail'] = {
        '结构16字段': '%d/%d' % (struct_ok, n_actual),'基础字段回填': '%d/%d' % (base_ok, n_actual),
        '分数末句一致': '%d/%d' % (tail_ok, tail_tot),'token触顶': '%d 条' % tokens_hit,
    }

    # ---- 落盘：{'metrics': m, 'cases': results} ----
    # 建目录，已存在不报错，否则第二次运行会抛 FileExistsError
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # ensure_ascii=False 才写中文；indent=1 控体积（cases 含 80 条完整正文）
    # 顶层两键：metrics 给 report 快速读结论，cases 供事后复算与逐条排查
    # 'w' 会清空原内容；dump 写文件，dumps 返回字符串（差一个 s）
    json.dump({'metrics': m, 'cases': results}, open(out, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    # 人看的收尾报告
    print('\n=== 早验门禁：%s ===' % m['gate'])
    print('硬红线:', m['gate_detail'])
    # soft_gate 只有 metrics 成功算完才有这个键
    if 'soft_gate' in m:
        print('软门槛：%s  未过项=%s' % (m['soft_gate'], ','.join(m.get('soft_fail_items', [])) or '无'))
    print('结果:', out)
    # SUMMARY 行给 pipeline 用 grep 解析；ok=True 只表示脚本跑成功，门禁看 gate
    print('SUMMARY ' + json.dumps({'ok': True, 'gate': m['gate'],
                                   'soft_gate': m.get('soft_gate'),
                                   'n': n_actual, 'out': out}, ensure_ascii=False), flush=True)
    # 返回 m；CLI 读 m['gate']，FAIL 时以退出码 4 结束进程阻断上线
    return m
