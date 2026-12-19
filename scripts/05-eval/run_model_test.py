# -*- coding: utf-8 -*-
"""
模型随机抽样测试执行器 (run_model_test.py)
==========================================
用途：
  从指定数据集随机抽取 N 条样本，逐条调用当前交付模型（基座 merged_s03b + LoRA adapter），
  完整记录每组「入参 / 出参 / 执行状态 / 异常」，逐条落盘，供报告生成器消费。

运行（PY=python）：
  冒烟（2 条）:  $PY scripts/05-eval/run_model_test.py --n 2 --seed 20261130 --source eval
  正式（10 条）: $PY scripts/05-eval/run_model_test.py --n 10 --seed 20261130 --source eval --report
  全量混合抽样:  $PY scripts/05-eval/run_model_test.py --n 30 --seed 20261130 --source both --report

参数：
  --n            抽取样本数（默认 10）
  --seed         随机种子（默认 20261130，保证抽样可复现）
  --source       eval / train / both（默认 eval）
  --max-new-tokens  单条最大生成 token（默认 2000）
  --report       跑完自动生成 HTML 测试报告

产物：
  logs/model_test_cases.jsonl   逐条 case 记录（完整入参/出参/状态/异常）
  logs/model_test_meta.json     本轮测试元信息（抽样方式、模型、时间等）
  模型测试报告.html              由 gen_model_test_report.py 生成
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

import os, sys, json, argparse, random, time, datetime, traceback, hashlib

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from json_schema import (BASE_FIELDS, PARSE_FIELDS,
                         FIELD_ORDER, LIMITS, validate_text)
from schema_loader import get_prompt
SYSTEM_PROMPT, USER_TASK = get_prompt()  # PSA_SCHEMA_MODULE 可切 s15 方位松绑；默认 s12 原行为

LOG_DIR = os.path.join(ROOT, 'logs')
CASES_PATH = os.path.join(LOG_DIR, 'model_test_cases.jsonl')
META_PATH = os.path.join(LOG_DIR, 'model_test_meta.json')
DATA_DIR = os.environ.get('PSA_DATA_DIR', os.path.join(ROOT, 'data'))
# s07/s08 训练使用的事实前置字段；验收必须同口径，否则模型会回退到旧格式输出
FACT_REQUIRED_KEYS = ('四化落宫', '空宫借宫', '时辰经络')
MODEL_DIR = os.environ.get('PSA_MODEL_DIR', os.path.join(ROOT, 'out', 'merged_s07_fact'))
ADAPTER_DIR = os.environ.get('PSA_ADAPTER_DIR', os.path.join(ROOT, 'out', 'adapter', 's05_jsonout'))

# 文本质量探针：与训练/验证同源的 12 项套话 + 4 项因果收束词
FILLER_PROBES = ['说白了就是', '这就是这张盘的骨架', '这些细节里就藏着贵人',
                 '用得好是锐气，用不好伤人，用得好是锐气', '所以你看', '这就好比',
                 '你细想', '顺着这条线往下看', '星是车，四化是方向盘',
                 '先把自己的底色认清', '盘是死的，人是活的', '格局先立骨架']
CAUSAL_MARKERS = ['故', '因此', '宜', '评 ']
# 软观察项：口语开场白，记录但不判失败（是否清除待人工决定）
OBSERVE_PROBES = ['我跟你说句大白话', '这张盘先别急着看吉凶']

# 评估口径固化：prompt 指纹用于标识规范版本，token 告警阈值用于识别截断风险
PROMPT_FINGERPRINT = hashlib.md5(
    (SYSTEM_PROMPT + '\n---\n' + USER_TASK).encode('utf-8')).hexdigest()[:8]
TOKEN_WARN_RATIO = 0.90   # 生成 token 达到上限 90% 即记为“接近上限”告警（不判失败）


def build_prompt(compact):
    """拼装完整 ChatML prompt（入参完整留档）。"""
    return (f'<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n'
            f'<|im_start|>user\n{USER_TASK}\n\n'
            f'{json.dumps(compact, ensure_ascii=False, separators=(",", ":"))}<|im_end|>\n'
            f'<|im_start|>assistant\n')


def load_pool(source):
    """按来源加载样本池，每条附 _src 标记。PSA_DATA_DIR 可覆盖数据目录（验收 s06 用 data/ziwu）。"""
    data_dir = DATA_DIR
    names = []
    if source in ('eval', 'both'):
        names.append(('jsonl', 'eval', 'base_eval.jsonl', 'eval'))
    if source in ('train', 'both'):
        names.append(('jsonl', 'train', 'base_train.jsonl', 'train'))
    rows = []
    for sub, cat, fname, tag in names:
        p = os.path.join(data_dir, sub, cat, fname)
        if not os.path.exists(p):
            continue
        for line in open(p, encoding='utf-8'):
            if not line.strip():
                continue
            d = json.loads(line)
            d['_src'] = tag
            rows.append(d)
    return rows


def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    import torch
    from peft import PeftModel
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, quantization_config=bnb,
        dtype=torch.bfloat16, device_map={'': 0}, trust_remote_code=True)
    if os.path.exists(os.path.join(ADAPTER_DIR, 'adapter_config.json')):
        model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    model.eval()
    return model, tok


def classify_errors(errs):
    """把校验错误归类到维度，便于统计。"""
    dims = set()
    for e in errs:
        if any(k in e for k in ['Markdown', '前后缀', 'JSON 解析失败', '输出为空']):
            dims.add('format')
        if any(k in e for k in ['未知字段', '缺失字段', '字段顺序']):
            dims.add('field')
        if '不是字符串' in e:
            dims.add('type')
        if '分数' in e:
            dims.add('score')
        if '超字数' in e:
            dims.add('length')
        if '原样回填' in e:
            dims.add('base')
        if '文本质量' in e:
            dims.add('quality')
    return sorted(dims)


def run_case(model, tok, row, case_id, max_new_tokens):
    import torch
    rec = {
        'case_id': case_id,
        'source': row.get('_src', ''),
        'pool_index': row.get('_idx'),
        'birth': None, 'gender': None,
        'input': None,           # 完整结构化入参（compact）
        'prompt': None,          # 完整 ChatML prompt
        'expected': None,        # 参考输出（eval target）
        'base': None,            # 回填真值
        'output_raw': None,      # 模型原始出参
        'output_json': None,     # 校验通过后的解析对象
        'parsed_any': None,      # 不做校验的纯解析（用于问题样本诊断）
        'field_count': 0,
        'field_count_any': 0,
        'status': 'ERROR',       # PASS / FAIL / ERROR
        'errors': [], 'error_dims': [],
        'quality': {'filler': 0, 'no_causal': 0},
        'observations': [],
        'token_gen': 0,          # 实际生成 token 数
        'token_warning': None,   # 接近/触顶上限告警（不判失败）
        'elapsed_sec': 0.0, 'exception': None,
    }
    t0 = time.time()
    try:
        compact = json.loads(row['input']) if isinstance(row['input'], str) else row['input']
        rec['input'] = compact
        rec['birth'] = compact.get('出生')
        rec['gender'] = compact.get('性别')
        prompt = build_prompt(compact)
        rec['prompt'] = prompt
        out_obj = json.loads(row['output']) if isinstance(row['output'], str) else row['output']
        rec['expected'] = out_obj
        base = {k: out_obj.get(k, '') for k in BASE_FIELDS}
        rec['base'] = base

        dev = next(model.parameters()).device
        ids = tok(prompt, return_tensors='pt').to(dev)
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                 repetition_penalty=1.1, no_repeat_ngram_size=0,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        new_ids = gen[0][ids['input_ids'].shape[1]:]
        gen_tokens = int(new_ids.shape[0])
        rec['token_gen'] = gen_tokens
        ratio = (gen_tokens / float(max_new_tokens)) if max_new_tokens else 0.0
        if gen_tokens >= max_new_tokens or ratio >= TOKEN_WARN_RATIO:
            rec['token_warning'] = {
                'gen_tokens': gen_tokens,
                'limit': max_new_tokens,
                'ratio': round(ratio, 3),
                'level': 'hit_limit' if gen_tokens >= max_new_tokens else 'near_limit',
                'msg': '输出占用 %d/%d token (%.1f%%)%s' % (
                    gen_tokens, max_new_tokens, ratio * 100,
                    '，已触顶可能被截断' if gen_tokens >= max_new_tokens else '，接近上限'),
            }
        raw = tok.decode(new_ids, skip_special_tokens=True).strip()
        if '}' in raw:
            raw = raw[:raw.rfind('}') + 1]
        rec['output_raw'] = raw

        # 纯解析（诊断用）
        try:
            parsed_any = json.loads(raw) if raw.strip().startswith('{') else None
        except Exception:
            parsed_any = None
        rec['parsed_any'] = parsed_any
        rec['field_count_any'] = len(parsed_any) if isinstance(parsed_any, dict) else 0

        ok, obj, errs = validate_text(raw, base=base)
        rec['output_json'] = obj
        rec['field_count'] = len(obj) if obj else 0
        q = {'filler': 0, 'no_causal': 0}
        if obj:
            for f in PARSE_FIELDS:
                v = obj.get(f, '')
                if any(p in v for p in FILLER_PROBES):
                    q['filler'] += 1
                if not any(m in v for m in CAUSAL_MARKERS):
                    q['no_causal'] += 1
        rec['quality'] = q
        if q['filler'] or q['no_causal']:
            errs = errs + ['文本质量: 套话字段=%d, 缺因果字段=%d' % (q['filler'], q['no_causal'])]
        rec['observations'] = [p for p in OBSERVE_PROBES if p in raw]
        rec['errors'] = errs
        rec['error_dims'] = classify_errors(errs)
        rec['status'] = 'PASS' if (ok and q['filler'] == 0 and q['no_causal'] == 0) else 'FAIL'
    except Exception as e:
        rec['status'] = 'ERROR'
        rec['exception'] = traceback.format_exc()
        rec['errors'] = ['%s: %s' % (type(e).__name__, e)]
    finally:
        rec['elapsed_sec'] = round(time.time() - t0, 1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--seed', type=int, default=20261130)
    ap.add_argument('--source', choices=['eval', 'train', 'both'], default='eval')
    ap.add_argument('--max-new-tokens', type=int, default=2000)
    ap.add_argument('--report', action='store_true')
    a = ap.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    pool = load_pool(a.source)
    if not pool:
        print('样本池为空，请检查 data/ 目录: %s' % DATA_DIR)
        return 1
    # 口径硬校验：s07/s08 必须事实前置同构，防止误用 data/ 旧池导致假性退化
    if os.environ.get('PSA_REQUIRE_FACTS', '0') == '1':
        missing = []
        for i, row in enumerate(pool):
            inp = json.loads(row['input']) if isinstance(row.get('input'), str) else (row.get('input') or {})
            lack = [k for k in FACT_REQUIRED_KEYS if k not in inp]
            if lack:
                missing.append((i, lack))
        if missing:
            print('样本池口径错误: %d/%d 条缺少事实前置字段 %s；data_dir=%s；示例=%s' % (
                len(missing), len(pool), list(FACT_REQUIRED_KEYS), DATA_DIR, missing[:3]))
            return 2
    n = min(a.n, len(pool))
    rng = random.Random(a.seed)
    idxs = sorted(rng.sample(range(len(pool)), n))
    meta = {
        'run_time': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model_dir': MODEL_DIR, 'adapter_dir': ADAPTER_DIR,
        'data_dir': DATA_DIR, 'require_facts': os.environ.get('PSA_REQUIRE_FACTS', '0'),
        'source': a.source, 'pool_total': len(pool), 'n': n, 'seed': a.seed,
        'sampling': 'random.Random(seed).sample(range(pool_total), n)，无放回',
        'sampled_indices': idxs,
        'max_new_tokens': a.max_new_tokens,
        'prompt_fingerprint': PROMPT_FINGERPRINT,
        'prompt_limits': dict(LIMITS),
        'token_warn_ratio': TOKEN_WARN_RATIO,
    }
    with open(META_PATH, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(CASES_PATH, 'w', encoding='utf-8') as f:
        pass  # 清空上一轮

    print('测试元信息: %s' % json.dumps(
        {k: meta[k] for k in ['data_dir', 'source', 'pool_total', 'n', 'seed',
                              'max_new_tokens', 'prompt_fingerprint']}, ensure_ascii=False), flush=True)
    model, tok = load_model()
    print('模型加载完成（基座 + adapter）', flush=True)

    counts = {'PASS': 0, 'FAIL': 0, 'ERROR': 0}
    with open(CASES_PATH, 'a', encoding='utf-8') as f:
        for j, pi in enumerate(idxs, 1):
            row = pool[pi]
            row['_idx'] = pi
            cid = 'T%03d' % j
            print('\n[%d/%d] %s 样本#%d 开始推理...' % (j, n, cid, pi), flush=True)
            rec = run_case(model, tok, row, cid, a.max_new_tokens)
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            f.flush()
            counts[rec['status']] = counts.get(rec['status'], 0) + 1
            warn = (' ⚠token %d/%d' % (rec['token_warning']['gen_tokens'],
                                      rec['token_warning']['limit'])) if rec['token_warning'] else ''
            print('   -> %s 耗时=%ss token=%d 字段=%s(any=%s) 错误=%s%s' % (
                rec['status'], rec['elapsed_sec'], rec['token_gen'],
                rec['field_count'], rec['field_count_any'], rec['errors'][:2], warn), flush=True)

    print('\n测试完成: %s' % counts, flush=True)
    print('结构化结果: %s' % CASES_PATH, flush=True)
    if a.report:
        import gen_model_test_report
        gen_model_test_report.generate()
    return 0


if __name__ == '__main__':
    sys.exit(main())
