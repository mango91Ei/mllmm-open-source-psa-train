# -*- coding: utf-8 -*-
"""
阶段C 推理验证：加载合并模型，严格校验 16 字段 JSON 输出
==========================================================
验证维度（全部走 json_schema.validate_text，与训练规范同一真源）：
  1. 纯 JSON（无 Markdown/前后缀/旧格式）
  2. 16 字段名、数量、顺序完全一致
  3. 所有值为字符串
  4. 分数字段为 0-100 一位小数
  5. 字数：总览/大运<=500，其余解析<=300
  6. 基础字段原样回填
  7. 事实闸门（调用 fact_guard，若有）

用法：
  PY=python
  # 目标盘（从 1221 缓存取真值）
  $PY scripts/07-inference/infer_jsonout.py "1992-03-15 10:30:00" 男
  # eval 集批量（前 N 条）
  $PY scripts/07-inference/infer_jsonout.py --batch 20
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

import os, sys, json, argparse, hashlib, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, HERE)  # 工程内自包含：外部 training-result/scripts 已并入本目录
from json_schema import (validate_text, FIELD_ORDER, BASE_FIELDS, PARSE_FIELDS)
from schema_loader import get_prompt
SYSTEM_PROMPT, USER_TASK = get_prompt()  # PSA_SCHEMA_MODULE 可切 s15 方位松绑；默认 s12 原行为
from deterministic_fix import repair
import ziwu_liuzhu as zl

# 文本质量真源：与训练样本同源的套话探针 / 因果收束词
from refine_text import FILLER_CLAUSE_PATTERNS
FILLER_PROBES = ['说白了就是', '这就是这张盘的骨架', '这些细节里就藏着贵人',
                 '用得好是锐气，用不好伤人，用得好是锐气', '所以你看', '这就好比',
                 '你细想', '顺着这条线往下看', '星是车，四化是方向盘',
                 '先把自己的底色认清', '盘是死的，人是活的', '格局先立骨架']
CAUSAL_MARKERS = ['故', '因此', '宜', '评 ']

MODEL_DIR = os.environ.get('PSA_MODEL_DIR',
                           os.path.join(ROOT, 'out', 'merged_s05_jsonout'))
CACHE = os.environ.get('PSA_CACHE_DIR', os.path.join(os.environ.get('PSA_WORK_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), 'cache', 'charts'))
SYSTEM_JSON = SYSTEM_PROMPT  # 唯一真源，与训练完全一致


def load_chart(date, gender):
    h = hashlib.md5(f'{date}|{gender}'.encode('utf-8')).hexdigest()[:18]
    cp = os.path.join(CACHE, h + '.json')
    if not os.path.exists(cp):
        return None
    d = json.load(open(cp, encoding='utf-8'))
    return d.get('result', d)


def compact_from_chart(chart, date, gender):
    """从真盘构造 compact input：1221 result → 真实入参投影（唯一数据源）
    + 流注/事实注入字段，与训练样本同函数构造、逐字同构。"""
    return zl.projection_from_chart(chart, date, gender)


def base_truth(chart, date, gender):
    sizhu = ' '.join([chart.get('四柱年', ''), chart.get('四柱月', ''),
                      chart.get('四柱日', ''), chart.get('四柱时', '')]).strip()
    return {
        '农历生辰': chart.get('农历日期', ''),
        '命主性别': gender,
        '命主生辰': date[:16],
        '四柱信息': sizhu,
    }


def gen(model, tok, compact, max_new_tokens=2000):
    import torch
    prompt = (f'<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n'
              f'<|im_start|>user\n{USER_TASK}\n\n'
              f'{json.dumps(compact, ensure_ascii=False, separators=(",", ":"))}<|im_end|>\n'
              f'<|im_start|>assistant\n')
    ids = tok(prompt, return_tensors='pt').to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                             repetition_penalty=1.1, no_repeat_ngram_size=0,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    text = tok.decode(out[0][ids['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    # 截到第一个完整 JSON 结束
    if '}' in text:
        text = text[:text.rfind('}') + 1]
    return text


def verify_one(date, gender, model, tok, sample=None):
    """sample: eval 集行 dict。给定时直接用样本自带的 compact input 与 base，
    与训练样本逐字同构，避免从 cache chart 重建导致输入分布漂移。"""
    if sample is not None:
        compact = json.loads(sample['input'])          # 训练同款 compact（含三方四正）
        out_obj = json.loads(sample['output'])         # 训练目标 JSON（含真值 base 字段）
        base = {k: out_obj.get(k, '') for k in BASE_FIELDS}
    else:
        chart = load_chart(date, gender)
        if not chart:
            return {'date': date, 'gender': gender, 'ok': False, 'errors': ['真盘缓存未命中']}
        compact = compact_from_chart(chart, date, gender)
        base = base_truth(chart, date, gender)
    t0 = time.time()
    raw = gen(model, tok, compact)
    # 确定性事实收口：字段排序 + 基础字段原样回填（解析字段/分数零改动）
    fixed_raw, _fixed_obj, fix_notes = repair(raw, base)
    ok, obj, errs = validate_text(fixed_raw, base=base)
    # 文本质量维度：套话残留 + 因果覆盖（与训练样本同一套探针）
    q = {'filler': 0, 'no_causal': 0}
    if obj:
        for f in PARSE_FIELDS:
            v = obj.get(f, '')
            if any(p in v for p in FILLER_PROBES):
                q['filler'] += 1
            if not any(m in v for m in CAUSAL_MARKERS):
                q['no_causal'] += 1
        if q['filler'] or q['no_causal']:
            errs = errs + ['文本质量: 套话字段=%d, 缺因果字段=%d' % (q['filler'], q['no_causal'])]
    return {
        'date': date, 'gender': gender, 'ok': ok and q['filler'] == 0 and q['no_causal'] == 0,
        'errors': errs, 'quality': q,
        'raw': raw, 'fixed_raw': fixed_raw, 'fix_notes': fix_notes,
        'base': base, 'seconds': round(time.time() - t0, 1),
        'fields': len(obj) if obj else 0,
    }


def run_batch(n):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    import torch
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, quantization_config=bnb,
        dtype=torch.bfloat16, device_map={'': 0}, trust_remote_code=True)
    # adapter 模式：merge_and_unload 会破坏本模型的格式改造信号，改用基座+adapter 分离加载
    ADAPTER_DIR = os.environ.get('PSA_ADAPTER_DIR', os.path.join(ROOT, 'out', 'adapter', 's05_jsonout'))
    if os.environ.get('PSA_USE_ADAPTER', '1') == '1' and os.path.exists(os.path.join(ADAPTER_DIR, 'adapter_config.json')):
        model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    model.eval()
    # 优先从 eval 集读取真实盘（input/output 与训练同构且缓存 100% 命中）
    eval_path = os.path.join(ROOT, 'data', 'jsonl', 'eval', 'base_eval.jsonl')
    samples = [json.loads(l) for l in open(eval_path, encoding='utf-8')][:n] \
        if os.path.exists(eval_path) else []
    if samples:
        results = []
        for s in samples:
            inp = json.loads(s['input'])
            results.append(verify_one(inp['出生'], inp['性别'], model, tok, sample=s))
        return results
    # 兜底：硬编码目标盘（仅当 eval 集缺失）
    cases = [('1992-03-15 10:30:00', '男'), ('1990-01-01 16:20:00', '男'),
             ('1988-11-23 08:00:00', '女'), ('1993-05-19 21:00:00', '女')]
    results = [verify_one(d, g, model, tok) for d, g in cases[:n]]
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('date', nargs='?', default=None)
    ap.add_argument('gender', nargs='?', default='男')
    ap.add_argument('--batch', type=int, default=0)
    a = ap.parse_args()
    if a.batch:
        results = run_batch(a.batch)
    elif a.date:
        # 单条：加载模型后验证
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        import torch
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                 bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        from peft import PeftModel
        tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, quantization_config=bnb,
            dtype=torch.bfloat16, device_map={'': 0}, trust_remote_code=True)
        ADAPTER_DIR = os.environ.get('PSA_ADAPTER_DIR', os.path.join(ROOT, 'out', 'adapter', 's05_jsonout'))
        if os.environ.get('PSA_USE_ADAPTER', '1') == '1' and os.path.exists(os.path.join(ADAPTER_DIR, 'adapter_config.json')):
            model = PeftModel.from_pretrained(model, ADAPTER_DIR)
        model.eval()
        results = [verify_one(a.date, a.gender, model, tok)]
    else:
        print('用法: infer_jsonout.py "YYYY-MM-DD HH:MM:SS" 男|女  或  --batch N')
        return
    ok_n = sum(1 for r in results if r['ok'])
    print('=== 阶段C JSON 出参验证 ===')
    print('模型:', MODEL_DIR)
    for r in results:
        print('\n[%s %s] %s  字段=%s  耗时=%ss' % (
            r['date'], r['gender'], '✅通过' if r['ok'] else '❌失败',
            r.get('fields'), r.get('seconds')))
        if r['errors']:
            for e in r['errors'][:6]:
                print('   -', e)
        else:
            print('  输出:', r['raw'][:300])
    print('\n汇总: %d/%d 通过' % (ok_n, len(results)))
    # 落盘
    log = os.path.join(ROOT, 'logs', 'jsonout_verify.jsonl')
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps({k: v for k, v in r.items() if k != 'base'}, ensure_ascii=False) + '\n')
    print('结果:', log)


if __name__ == '__main__':
    main()
