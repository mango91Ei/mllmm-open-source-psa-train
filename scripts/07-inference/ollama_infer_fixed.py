#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""走 Ollama API 的推理封装：训练同构 prompt + 确定性收口层 + 防截断。

不启动任何服务，只是客户端脚本。调用方式：
  # 单条（input 为训练同构 compact JSON 文件）
  python scripts/07-inference/ollama_infer_fixed.py --input input.json
  # 批量（jsonl，每行含 input 字段，可选 output 真值）
  python scripts/07-inference/ollama_infer_fixed.py --batch logs/s08_check_n40_v3_cases.jsonl --limit 2

关键参数：
  --num-predict 4096   显式覆盖 Modelfile 的 2400，避免长输出被截断；
  --stop <|im_end|>    训练时 EOS 标记，避免把结束符解码进正文。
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

import os, sys, json, argparse, urllib.request, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from json_schema import validate_text, PARSE_FIELDS, SYSTEM_PROMPT, USER_TASK
from deterministic_fix import repair, count_shichen_bad
from score_engine import score_all
YEAR = 2026
from run_model_test import FILLER_PROBES, CAUSAL_MARKERS

API = 'http://127.0.0.1:11434/api/chat'
# 默认仍为线上 latest（S16）；A/B 时可用 PSA_OLLAMA_MODEL=wh-ai-psa:s19 指定候选模型
MODEL = os.environ.get('PSA_OLLAMA_MODEL', 'wh-ai-psa:latest')


def build_base(inp):
    """与 infer_jsonout.base_truth / 训练集 out_obj 同口径。"""
    return {
        '农历生辰': inp.get('农历生辰', ''),
        '命主性别': inp.get('性别', ''),
        '命主生辰': str(inp.get('出生', ''))[:16],
        '四柱信息': inp.get('四柱信息', ''),
        '时辰经络': inp.get('时辰经络', ''),
    }


def build_prompt(inp):
    """与训练 to_text / run_model_test.build_prompt 完全一致。"""
    return (f'<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n'
            f'<|im_start|>user\n{USER_TASK}\n\n'
            f'{json.dumps(inp, ensure_ascii=False, separators=(",", ":"))}<|im_end|>\n'
            f'<|im_start|>assistant\n')


def call_ollama(inp, num_predict=4096, timeout=900):
    """走 /api/chat，让 Modelfile 的 ChatML TEMPLATE 正确渲染角色标记。"""
    user_content = USER_TASK + '\n\n' + json.dumps(inp, ensure_ascii=False, separators=(',', ':'))
    body = json.dumps({
        'model': MODEL, 'stream': False,
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': user_content},
        ],
        'options': {
            'num_predict': num_predict,
            'temperature': 0, 'top_p': 1,
            'repeat_penalty': 1.1,
        },
    }).encode('utf-8')
    req = urllib.request.Request(API, data=body, headers={'Content-Type': 'application/json'})
    resp = json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode('utf-8'))
    return resp


def quality(obj, base=None):
    q = {'filler': 0, 'no_causal': 0, 'shichen_bad': 0}
    if obj:
        for f in PARSE_FIELDS:
            v = obj.get(f, '')
            if any(p in v for p in FILLER_PROBES):
                q['filler'] += 1
            if not any(m in v for m in CAUSAL_MARKERS):
                q['no_causal'] += 1
        # 时辰/经络错配校验（有真值时才检查，向后兼容）
        if base:
            q['shichen_bad'] = count_shichen_bad(obj, base)
    return q


def process(inp, num_predict=4096, cid='T001'):
    t0 = time.time()
    base = build_base(inp)
    resp = call_ollama(inp, num_predict=num_predict)
    raw = (resp.get('message') or {}).get('content', '')
    done_reason = resp.get('done_reason')
    truncated = (done_reason == 'length')
    scores, _ = score_all(inp, YEAR)
    fixed_raw, fixed_obj, notes = repair(raw, base, scores=scores)
    ok, obj, errs = validate_text(fixed_raw, base=base)
    q = quality(obj, base=base)
    final_ok = (ok and q['filler'] == 0 and q['no_causal'] == 0
                and q['shichen_bad'] == 0 and not truncated)
    return {
        'case_id': cid, 'status': 'PASS' if final_ok else 'FAIL',
        'truncated': truncated, 'done_reason': done_reason,
        'eval_count': resp.get('eval_count'),
        'raw': raw, 'fixed_raw': fixed_raw, 'fix_notes': notes,
        'errors': errs, 'quality': q, 'seconds': round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', help='单条 compact JSON 文件')
    ap.add_argument('--batch', help='jsonl 文件，每行含 input 字段')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--num-predict', type=int, default=4096)
    ap.add_argument('--out', default=os.path.join(ROOT, 'logs', 'ollama_fixed_cases.jsonl'))
    a = ap.parse_args()

    rows = []
    if a.input:
        rows.append({'input': json.load(open(a.input, encoding='utf-8'))})
    elif a.batch:
        for line in open(a.batch, encoding='utf-8'):
            if line.strip():
                d = json.loads(line)
                rows.append({'input': d['input'], 'case_id': d.get('case_id', '')})
    else:
        ap.error('需指定 --input 或 --batch')

    if a.limit:
        rows = rows[:a.limit]
    results = []
    for i, r in enumerate(rows, 1):
        inp = r['input']
        if isinstance(inp, str):
            inp = json.loads(inp)
        cid = r.get('case_id') or ('T%03d' % i)
        print('[%d/%d] %s 推理中...' % (i, len(rows), cid), flush=True)
        res = process(inp, a.num_predict, cid)
        # 失败自动重试 1 次：解码偶发失控（漏字段/重复段/JSON破损）重生成通常能过
        if res.get('status') != 'PASS':
            print('  -> 首次未通过，重试 1 次...', flush=True)
            res2 = process(inp, a.num_predict, cid)
            if res2.get('status') == 'PASS':
                res = res2
                res['retried'] = True
        results.append(res)
        print('  -> %s truncated=%s eval=%s notes=%s errors=%s' % (
            res['status'], res['truncated'], res['eval_count'],
            res['fix_notes'], res['errors'][:2]), flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'a', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    from collections import Counter
    print('完成:', dict(Counter(r['status'] for r in results)), '输出:', a.out)


if __name__ == '__main__':
    main()
