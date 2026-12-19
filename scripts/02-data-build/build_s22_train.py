# -*- coding: utf-8 -*-
"""build_s22_train.py — S22 训练数据：针对 S21 漏标真实根因（化星落闲宫时整段不提）做定向修复。

S21 失败诊断（s22_diagnose.py 实证）：
  - 11 处漏标中 8 处是「化星在输出中完全没出现」（几乎全是化禄落兄弟/交友/田宅/福德/迁移/子女）；
    S21 的「<星>坐守」补标规则只覆盖已出现的裸名，对「没出现」无效。
  - 训练数据 631/631 全覆盖，但四化标签分散在 5 个解析段随机出现，
    命格总览仅 14/631 盘含全部四化 → 模型没学到「每盘写全」的稳定落点。

本脚本做什么（单一变量：只在命格总览补一句权威四化总述，其余一字不动）：
  读 data/jsonl/train/s21_train.jsonl（已去套句/复述、已补坐守标签），
  在每盘「命格总览」段的末句「评 X 分」之前，插入一句由 input['四化落宫'] 权威字段派生的
  四化总述（如「四化引动：巨门化禄落子女、太阳化权落交友、文曲化科落父母、文昌化忌落兄弟。」）。
  已含全部四化的盘跳过（不重复堆砌）。基础字段/分数/四化落宫事实/其它段一字不动。

输入 : data/jsonl/train/s21_train.jsonl（631 条）
输出 : data/jsonl/train/s22_train.jsonl
报告 : logs/s22_build_report.json

门禁（不通过不写文件）：
  - validate_text 全过（16 字段 + base 真值）
  - 评估集 input MD5 交集 = 0（无泄漏）
  - 套句 = 0、复述句 = 0、空段 = 0
  - 字数增幅 < 8%（防文本膨胀/模板化）
  - 命格总览四化全覆盖盘数不退化且明显提升（>= S21）
  - 四化总述句不出现裸名（每处均为「星化X」）

用法:
  python scripts/02-data-build/build_s22_train.py            # dry-run
  python scripts/02-data-build/build_s22_train.py --confirm  # 写文件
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

import os, sys, json, re, argparse, hashlib, collections

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import deterministic_fix as DF  # noqa: F401  保持与其它 build 脚本同构
from json_schema import validate_text, FIELD_ORDER

SRC = os.path.join(ROOT, 'data', 'jsonl', 'train', 's21_train.jsonl')
EVAL = os.path.join(ROOT, 'data', 'jsonl', 'eval', 's19_eval.jsonl')
DST_DIR = os.path.join(ROOT, 'data', 'jsonl', 'train')
DST = os.path.join(DST_DIR, 's22_train.jsonl')
REPORT = os.path.join(ROOT, 'logs', 's22_build_report.json')
PARSE = ['事业解析', '健康解析', '婚姻解析', '财运解析', '当前十年大运解析', '命格总览', '适合方位']
CLICHE = ['证据支持则靠节奏对齐不逐句讲理', '方案反复两轮仍不定即换决策人',
          '遇事反复三次仍无定论即停手复核', '借宫之星只作参照']
REPHRASE = re.compile(r'^.{1,6}落.{1,6}[，,].{0,2}因[^，。]{2,12}[，,]故.{0,20}上')
FOUR = ['化禄', '化权', '化科', '化忌']
LEAD = '四化引动：'           # 固定前缀，便于模型学到稳定落点
TAIL = '。'                    # 总述句结尾
SCORE_TAIL = re.compile(r'(评\s*[\d.]+\s*分。?)\s*$')  # 命格总览末句分数


def md5(s):
    return hashlib.md5(s.encode('utf-8')).hexdigest()


def load_json_field(v):
    return json.loads(v) if isinstance(v, str) else v


def load_eval_md5():
    s = set()
    if not os.path.exists(EVAL):
        return s
    for line in open(EVAL, encoding='utf-8'):
        if not line.strip():
            continue
        r = json.loads(line)
        s.add(md5(json.dumps(load_json_field(r['input']), ensure_ascii=False, sort_keys=True)))
    return s


def sihua_full_count(io, oo, segs=PARSE):
    """该盘指定段落拼接里，四个化星各是否出现「星化X」。"""
    whole = ' '.join(str(oo.get(f, '')) for f in segs)
    n = 0
    for k in FOUR:
        star = str(io.get(k, '') or '').strip()
        if star and (star + k) in whole:
            n += 1
    return n


def build_sihua_sentence(io):
    """从权威字段 四化落宫 派生四化总述句；返回 (句子 or None, 是否含裸名)。"""
    raw = str(io.get('四化落宫', '') or '').strip()
    if not raw:
        return None, True
    # 取每个「星化X落宫(地支)」片段，去掉地支括号保留「星化X落宫」，去重保序
    parts = []
    for seg in re.split(r'[、，,；;]', raw):
        seg = seg.strip()
        if not seg:
            continue
        m = re.match(r'^([\u4e00-\u9fa5]{1,3}化[禄权科忌])落([\u4e00-\u9fa5]{1,4})', seg)
        if not m:
            continue
        phrase = m.group(1) + '落' + m.group(2)
        if phrase not in parts:
            parts.append(phrase)
    # 按 FOUR 顺序重排（禄权科忌），保证每盘句式骨架一致、只内容变化
    ordered = []
    for lab in FOUR:
        for p in parts:
            if lab in p and p not in ordered:
                ordered.append(p)
    if not ordered:
        return None, True
    sentence = LEAD + '、'.join(ordered) + TAIL
    bare = any((str(io.get(lab, '') or '').strip() + lab) not in sentence
               for lab in FOUR if str(io.get(lab, '') or '').strip())
    return sentence, bare


def inject_sentence(zong, sentence):
    """把四化总述句插到命格总览末句"评 X 分"之前（无分数句则追加末尾）。"""
    m = SCORE_TAIL.search(zong)
    if m:
        idx = m.start()
        return zong[:idx].rstrip() + sentence + zong[idx:]
    return zong.rstrip() + sentence


def count_cliche_rephrase(oo):
    cliche = rephrase = 0
    for seg in PARSE:
        t = str(oo.get(seg, ''))
        cliche += sum(1 for c in CLICHE if c in t)
        for s in re.split(r'(?<=[。；！？])', t):
            if REPHRASE.search(s.strip()):
                rephrase += 1
    return cliche, rephrase


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--confirm', action='store_true')
    a = ap.parse_args()

    rows = []
    for line in open(SRC, encoding='utf-8'):
        if not line.strip():
            continue
        r = json.loads(line)
        rows.append((load_json_field(r['input']), load_json_field(r['output'])))

    eval_md5 = load_eval_md5()
    rep = {'src_rows': len(rows), 'eval_md5_n': len(eval_md5), 'leak_n': 0,
           'zong_full_before': 0, 'zong_full_after': 0, 'full_before': 0, 'full_after': 0,
           'inject_n': 0, 'skip_already_full': 0, 'bare_sentence_n': 0,
           'cliche_after': 0, 'rephrase_after': 0, 'empty_seg_after': 0,
           'validate_fail': [], 'chars_before': 0, 'chars_after': 0}
    out_rows = []
    for i, (io, oo) in enumerate(rows):
        key = md5(json.dumps(io, ensure_ascii=False, sort_keys=True))
        if key in eval_md5:
            rep['leak_n'] += 1
        rep['full_before'] += sihua_full_count(io, oo)
        rep['zong_full_before'] += sihua_full_count(io, oo, ['命格总览'])
        for seg in PARSE:
            rep['chars_before'] += len(str(oo.get(seg, '')))

        zong = str(oo.get('命格总览', ''))
        if sihua_full_count(io, oo, ['命格总览']) == 4:
            rep['skip_already_full'] += 1
            new_zong = zong
        else:
            sentence, bare = build_sihua_sentence(io)
            if sentence is None:
                rep['bare_sentence_n'] += 1
                new_zong = zong
            else:
                if bare:
                    rep['bare_sentence_n'] += 1
                new_zong = inject_sentence(zong, sentence)
                rep['inject_n'] += 1
        new_oo = dict(oo)
        new_oo['命格总览'] = new_zong

        rep['full_after'] += sihua_full_count(io, new_oo)
        rep['zong_full_after'] += sihua_full_count(io, new_oo, ['命格总览'])
        cl, rp = count_cliche_rephrase(new_oo)
        rep['cliche_after'] += cl
        rep['rephrase_after'] += rp
        for seg in PARSE:
            rep['chars_after'] += len(str(new_oo.get(seg, '')))
            if not str(new_oo.get(seg, '')).strip():
                rep['empty_seg_after'] += 1
        base = {'农历生辰': io.get('农历生辰', ''), '命主性别': io.get('性别', ''),
                '命主生辰': str(io.get('出生', ''))[:16], '四柱信息': io.get('四柱信息', '')}
        ok, _, errs = validate_text(json.dumps(new_oo, ensure_ascii=False), base=base)
        if not ok:
            rep['validate_fail'].append({'i': i, 'errs': errs[:3]})
        ordered = {k: new_oo.get(k, '') for k in FIELD_ORDER}
        out_rows.append({'input': json.dumps(io, ensure_ascii=False),
                         'output': json.dumps(ordered, ensure_ascii=False)})

    rep['validate_fail_n'] = len(rep['validate_fail'])
    rep['chars_delta_pct'] = round((rep['chars_after'] / max(1, rep['chars_before']) - 1) * 100, 2)

    print('=== S22 数据处理 dry-run ===')
    for k in ('src_rows', 'eval_md5_n', 'leak_n', 'full_before', 'full_after',
              'zong_full_before', 'zong_full_after', 'inject_n', 'skip_already_full',
              'bare_sentence_n', 'cliche_after', 'rephrase_after', 'empty_seg_after',
              'chars_before', 'chars_after', 'chars_delta_pct', 'validate_fail_n'):
        print('  %s: %s' % (k, rep[k]))
    if rep['validate_fail']:
        print('  失败样例:', rep['validate_fail'][:2])

    safe = (rep['leak_n'] == 0 and rep['validate_fail_n'] == 0
            and rep['cliche_after'] == 0 and rep['rephrase_after'] == 0
            and rep['empty_seg_after'] == 0 and rep['bare_sentence_n'] == 0
            and rep['full_after'] >= rep['full_before']
            and rep['zong_full_after'] > rep['zong_full_before']
            and rep['chars_delta_pct'] < 8)
    print('\n门禁判定:', 'PASS ✅ 可写文件' if safe else 'FAIL ❌ 不写')
    if not safe:
        # 门禁不过：任何模式下都非零退出，杜绝 pipeline 误用旧数据 / 静默通过
        print('因门禁未过，未写文件（exit 2）')
        sys.exit(2)
    if a.confirm:
        os.makedirs(DST_DIR, exist_ok=True)
        with open(DST, 'w', encoding='utf-8') as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        json.dump(rep, open(REPORT, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
        print('已写入', DST)
    else:
        print('dry-run 门禁通过（未写文件；加 --confirm 写入）')


if __name__ == '__main__':
    main()
