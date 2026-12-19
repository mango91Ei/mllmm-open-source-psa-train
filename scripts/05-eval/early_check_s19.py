# -*- coding: utf-8 -*-
"""
early_check_s19.py — S19 小样本早验门禁（逐条推理 + 收口 + 结构校验）
=====================================================
用途：训到 checkpoint-N 时，先跑 30 条快速验收，判断"信号是否有效/是否退化"，
      再决定是否继续训练或合并部署。避免训完一整天才发现不可用。

判定口径（沿用 compare_accept.py 修正后的尺子，不用漏检的旧验收器）：
  硬红线（任何一条不满足 → 门禁 FAIL，禁止继续/合并）：
    - 基础字段逐字回填 = 100%
    - 16 字段结构 + JSON 合法 = 100%
    - 分数末句一致 = 100%
  软目标（打印实测值供人工判断，不直接 FAIL，因为小样本波动大）：
    - 开头骨架率 ≤ 60%（s12=100%）
    - 化科引用 ≥ 70%（s12=32%）· 四化全覆盖 ≥ 60%（s12=27.5%）
    - 方位落地 ≥ 30% · 盘内分数 std ≥ 1.5

用法（手动）：
  PY=python
  # 对某个 adapter 跑早验（默认从 s13 数据抽 30 条，seed 固定）
  PSA_ADAPTER_DIR=out/adapter/s14_ca "$PY" scripts/05-eval/early_check_s14.py --n 30 --seed 20261211
  # 快速烟测
  PSA_ADAPTER_DIR=out/adapter/s14_ca "$PY" scripts/05-eval/early_check_s14.py --n 8 --seed 1

输出：logs/s14_earlycheck.json + 终端门禁结论（GATE PASS / GATE FAIL）
"""

# ── 目录自举（分类整理后）：把真实 scripts 根加入模块搜索路径，
# 使原有 from/import 兄弟模块（json_schema 等）继续可按原模块名解析 ──
import os as _osb, sys as _sysb
_SCRIPTS_ROOT = _osb.path.dirname(_osb.path.dirname(_osb.path.abspath(__file__)))
if _SCRIPTS_ROOT not in _sysb.path:
    _sysb.path.insert(0, _SCRIPTS_ROOT)
# 开源版适配：scripts 下按分类分子目录存放，将各分类目录也加入搜索路径，兄弟模块按原名可 import
for _CAT in _osb.listdir(_SCRIPTS_ROOT):
    _CAT_DIR = _osb.path.join(_SCRIPTS_ROOT, _CAT)
    if _osb.path.isdir(_CAT_DIR) and _CAT_DIR not in _sysb.path:
        _sysb.path.insert(0, _CAT_DIR)

import os, sys, json, re, argparse, time, statistics
from collections import Counter

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

BASE_FIELDS = ['农历生辰', '命主性别', '命主生辰', '四柱信息']
SEGS = ['事业解析', '健康解析', '婚姻解析', '财运解析', '当前十年大运解析', '命格总览']
SCOREK = ['事业分数', '健康分数', '婚姻分数', '财运分数', '当前十年大运分数']
SCOREP = ['事业解析', '健康解析', '婚姻解析', '财运解析', '当前十年大运解析']
DIRS = ['正北','正东','正南','正西','东北','东南','西北','西南',
        '北偏东','东偏北','东偏南','南偏东','南偏西','西偏南','西偏北','北偏西']
TAIL = re.compile(r'评\s*([\d.]+)\s*分\s*。?\s*$')
SKEL = re.compile(r'化忌落[^，。]{1,8}，[^，。]{2,24}，[^，。]{1,10}上宜|此盘.{0,12}坐')
LZ = re.compile(r'[子丑寅卯辰巳午未申酉戌亥]时[^\u4e00-\u9fa5]{0,2}\w{2,4}经当令')


def build_prompt(compact):
    from schema_loader import get_prompt
    SYSTEM_PROMPT, USER_TASK = get_prompt()  # PSA_SCHEMA_MODULE 可切 s15；默认 s12 原行为
    user = USER_TASK + '\n\n' + json.dumps(compact, ensure_ascii=False, separators=(',', ':'))
    return (f'<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n'
            f'<|im_start|>user\n{user}<|im_end|>\n'
            f'<|im_start|>assistant\n')


def load_pool(src, seed, n):
    import random
    rows = [json.loads(l) for l in open(src, encoding='utf-8') if l.strip()]
    random.Random(seed).shuffle(rows)
    return rows[:n]


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--seed', type=int, default=20261211)
    ap.add_argument('--src', default='data/jsonl/eval/s19_eval.jsonl')
    ap.add_argument('--max-new-tokens', type=int, default=3456)
    ap.add_argument('--out', default='', help='结果输出路径，默认 logs/s14_earlycheck.json')
    ap.add_argument('--ckpt', default='', help='断点文件(jsonl逐条落盘)，默认 <out>.partial.jsonl；中断后重跑自动续')
    ap.add_argument('--no-resume', action='store_true', help='忽略已有断点，从头重跑')
    a = ap.parse_args()

    final_out = a.out or os.path.join(ROOT, 'logs', 's19_earlycheck.json')
    ckpt_path = a.ckpt or (final_out + '.partial.jsonl')

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    base = os.environ.get('PSA_BASE_MODEL',
                          os.path.join(ROOT, 'out', 'merged_s07_fact'))
    adapter = os.environ.get('PSA_ADAPTER_DIR', '')
    if not adapter or not os.path.exists(os.path.join(adapter, 'adapter_config.json')):
        raise SystemExit('请设置 PSA_ADAPTER_DIR 指向已训练的 adapter 目录')
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(base, quantization_config=bnb,
        dtype=torch.bfloat16, device_map={'': 0}, trust_remote_code=True)
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    print('早验: adapter=%s | n=%d seed=%d' % (adapter, a.n, a.seed), flush=True)

    rows = load_pool(os.path.join(ROOT, a.src), a.seed, a.n)

    # ---- 断点续跑：读取已完成的条目（按 i 索引），逐条落盘 ----
    done = {}
    if not a.no_resume and os.path.exists(ckpt_path):
        for line in open(ckpt_path, encoding='utf-8'):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done[int(rec['i'])] = rec
            except Exception:
                continue
        if done:
            print('断点续跑：已加载 %d/%d 条，跳过 i=%s' %
                  (len(done), a.n, sorted(done)), flush=True)

    results = []
    for i, row in enumerate(rows, 1):
        if i in done:
            results.append(done[i])
            continue
        compact = json.loads(row['input']) if isinstance(row['input'], str) else row['input']
        exp = json.loads(row['output']) if isinstance(row['output'], str) else row['output']
        prompt = build_prompt(compact)
        ids = tok(prompt, return_tensors='pt').to(next(model.parameters()).device)
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 repetition_penalty=1.1, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        raw = tok.decode(gen[0][ids['input_ids'].shape[1]:], skip_special_tokens=True)
        # 收口层（与验收同口径）
        sys.path.insert(0, HERE)
        from deterministic_fix import repair
        from schema_loader import get_validator
        validate_text = get_validator('validate_text')
        base_truth = {k: exp.get(k, '') for k in BASE_FIELDS}
        base_truth['时辰经络'] = compact.get('时辰经络', '')
        fixed_raw, fixed_obj, _ = repair(raw, base=base_truth)
        ok, obj, errs = validate_text(fixed_raw, base=base_truth)
        obj = obj or fixed_obj or {}
        results.append({'i': i, 'birth': compact.get('出生'), 'gender': compact.get('性别'),
                        'status': 'PASS' if ok else 'FAIL', 'errors': errs,
                        'input': compact, 'output': obj,
                        'tokens': int(gen[0].shape[0] - ids['input_ids'].shape[1]),
                        'sec': round(time.time()-t0, 1)})
        # 逐条落盘断点（含完整 output，可续跑且可重建指标）
        with open(ckpt_path, 'a', encoding='utf-8') as _fh:
            _fh.write(json.dumps(results[-1], ensure_ascii=False) + '\n')
        print('  %2d/%d %s %s -> %s (%ss)' % (i, a.n, compact.get('出生'),
              compact.get('性别'), results[-1]['status'], results[-1]['sec']), flush=True)

    # 指标统计
    def metric(name, fn):
        vals = [fn(r) for r in results]
        return vals

    n = len(results)
    struct_ok = sum(1 for r in results if len(r['output']) == 16 and r['status'] == 'PASS')
    base_ok = sum(1 for r in results if all(str(r['output'].get(k, '')) == str(r['input'].get(k_map, ''))
                 for k, k_map in [('四柱信息','四柱信息'),('命主性别','性别')]))
    tail_ok = 0; tail_tot = 0
    for r in results:
        o = r['output']
        for sk, pk in zip(SCOREK, SCOREP):
            m = TAIL.search(str(o.get(pk, '')))
            if m:
                tail_tot += 1
                if m.group(1) == str(o.get(sk)): tail_ok += 1
    whole = lambda o: ' '.join(str(o.get(k, '')) for k in SEGS + ['适合方位'])
    ke_hit = 0; ke_avail = 0; full_hit = 0
    for r in results:
        o = r['output']; inp = r['input']; w = whole(o); full = True
        for h in ('化禄','化权','化科','化忌'):
            star = str(inp.get(h, '') or '').strip()
            if not star: continue
            if h == '化科': ke_avail += 1
            if star + h in w:
                if h == '化科': ke_hit += 1
            else: full = False
        if full: full_hit += 1
    skel_hit = sum(1 for r in results if SKEL.search(whole(r['output'])))
    lz_hit = sum(1 for r in results if LZ.search(whole(r['output'])))
    dir_land = sum(1 for r in results if any(d in str(r['output'].get('适合方位', '')) for d in DIRS))
    stds = []
    for r in results:
        o = r['output']; v = []
        for k in ['事业分数','健康分数','婚姻分数','财运分数']:
            try: v.append(float(o.get(k)))
            except: pass
        if len(v) == 4: stds.append(statistics.pstdev(v))
    tokens_hit = sum(1 for r in results if r['tokens'] >= a.max_new_tokens * 0.98)

    m = {
        'adapter': adapter, 'n': n, 'seed': a.seed,
        'struct_16_pass': struct_ok, 'base_fill_ok': base_ok,
        'tail_ok': tail_ok, 'tail_total': tail_tot,
        'ke_hit': ke_hit, 'ke_avail': ke_avail, 'sihua_full': full_hit,
        'skel_hit_old': skel_hit, 'ke_seg_ge2': 0, 'liuzhu_hit': lz_hit, 'dir_land': dir_land,
        'score_std_mean': round(statistics.mean(stds), 2) if stds else 0,
        'token_hit_limit': tokens_hit,
    }
    # S18 口径（metrics_s19：继承 S17 + range_std_mean改名 + N11分数塌缩门槛 + tpl记警）
    try:
        import metrics_s19 as M19
        m.update(M19.compute(results))
        m['struct_16_pass'] = struct_ok; m['base_fill_ok'] = base_ok
        m['tail_ok'] = tail_ok; m['tail_total'] = tail_tot
    except Exception as _e:
        print('⚠ metrics_s19 计算失败:', _e, flush=True)
    # 打印 S18 软门槛结论
    for k, v in m.get('soft_checks', {}).items():
        print('  %-30s %s' % (k, 'PASS' if v else 'FAIL'), flush=True)
    if m.get('tpl_warn'):
        print('  ⚠ tpl_hits 高频句式记警(>30%):', m['tpl_warn'], flush=True)
    # 门禁：硬红线全过才 PASS
    hard = (struct_ok == n and base_ok == n and tail_tot > 0 and tail_ok == tail_tot and tokens_hit == 0)
    m['gate'] = 'PASS' if hard else 'FAIL'
    m['gate_detail'] = {
        '结构16字段': '%d/%d' % (struct_ok, n),
        '基础字段回填': '%d/%d' % (base_ok, n),
        '分数末句一致': '%d/%d' % (tail_ok, tail_tot),
        'token触顶': '%d 条' % tokens_hit,
    }

    outp = a.out or os.path.join(ROOT, 'logs', 's19_earlycheck.json')
    json.dump({'metrics': m, 'cases': results}, open(outp, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)  # 全部完成，清理断点
        print('断点已清理: %s' % ckpt_path, flush=True)
    print('\n=== 早验门禁：%s ===' % m['gate'])
    print('硬红线:', m['gate_detail'])
    print('软指标: 骨架旧口径 %d/%d | 骨架新口径 %d/%d(≤20%%) | 化科 %d/%d(≥90%%) | 化科段>=2 %d/%d(≥80%%) | 四化全覆盖 %d/%d(≥90%%) | 流注4/4 %s/%d | 主方位 %s/%d | 借避位 %s/%s | 落宫 %s/%s | 极差 %.1f' %
          (m.get('skel_hit_old', skel_hit), n, m.get('skel_hit', skel_hit), n, ke_hit, ke_avail,
           m.get('ke_seg_ge2', 0), n, full_hit, n, m.get('liuzhu4of4', '?'), n,
           m.get('dir_main_hit', '?'), n, m.get('dir_borrow_hit', '?'), m.get('dir_borrow_tot', '?'),
           m.get('sihua_gong_hit', '?'), m.get('sihua_gong_tot', '?'), m.get('score_range_mean', 0)))
    if 'soft_gate' in m:
        print('S17 软门槛：%s  未过项=%s' % (m['soft_gate'], ','.join(m.get('soft_fail_items', [])) or '无'))
    print('结果:', outp)
    if m['gate'] == 'FAIL':
        print('⚠ 门禁未过：禁止合并部署；按 s14 计划回炉数据或调整策略。')
    print('SUMMARY ' + json.dumps({'ok': True, 'gate': m['gate'], 'soft_gate': m.get('soft_gate'),
                                   'n': n, 'out': outp}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    run()
