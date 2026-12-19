# -*- coding: utf-8 -*-
"""s22_eval.py — S22 早验诊断与门禁判定（修正 N2 口径 + 文本质量 + 三代对比）。

【相对 s21_eval.py 的核心修正】
  - s21_eval 把 N2 算成 sihua_full/n*100（满分 400），门禁写 N2>=95 → 恒真，假阳性。
  - 本脚本改用【盘级四化全覆盖】为门禁口径：一盘四化全部以「星化X」出现才算命中，
    N2 = 全覆盖盘数/n*100（满分 100），门禁 N2>=95（需 76/80 盘写全）。
    这才是 S20 报告里 87.5%、你一直跟踪的那个口径。
  - 星级口径（命中数/(n*4)*100）降级为参考指标 REF_星级N2，不参与门禁。
  - 修正自检：用 S21 结果复算时盘级 N2 应为 86.25% 且 FAIL（证明假阳性已消除）。

门禁：
  硬红线：结构 80/80、filler=0、no_causal=0、shichen_bad=0
  软门禁：盘级N2>=95% / N10>=97% / N8>=95%
  文本：套句=0、复述=0、>=30%万能句=0
输出：logs/s22_eval_report.json + 终端 SUMMARY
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

import os, sys, json, re, collections, statistics

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

SEGS = ['事业解析', '健康解析', '婚姻解析', '财运解析', '当前十年大运解析', '命格总览', '适合方位']
FOUR = ['化禄', '化权', '化科', '化忌']
SENT = re.compile(r'(?<=[。！？；])')
CLICHE = ['证据支持则靠节奏对齐不逐句讲理', '方案反复两轮仍不定即换决策人',
          '遇事反复三次仍无定论即停手复核', '借宫之星只作参照']
REPHRASE = re.compile(r'^.{1,6}落.{1,6}[，,].{0,2}因[^，。]{2,12}[，,]故.{0,20}上')


def load(p):
    d = json.load(open(p, encoding='utf-8'))
    return d['cases'] if isinstance(d, dict) and 'cases' in d else d


def full_sihua_detail(io, oo):
    """返回 (该盘命中化星数 0~4, 漏标列表)。"""
    whole = ' '.join(str(oo.get(f, '')) for f in SEGS)
    n = 0; miss = []
    for lab in FOUR:
        star = str(io.get(lab, '') or '').strip()
        if not star:
            continue
        if (star + lab) in whole:
            n += 1
        else:
            miss.append(lab)
    return n, miss


def analyze(cases, tag, metrics=None):
    n = len(cases)
    metrics = metrics or {}
    struct = sum(1 for c in cases if len(c['output']) == 16 and c.get('status') == 'PASS')
    full_cases = 0; star_hit = 0; star_tot = 0
    miss_dist = collections.Counter()
    lz = 0; dirb_hit = dirb_tot = 0
    cliche = reph = cross = chars = 0
    hi = collections.Counter(); score_vals = []
    for c in cases:
        io, oo = c['input'], c['output']
        f, miss = full_sihua_detail(io, oo)
        if f == 4:
            full_cases += 1
        star_hit += f; star_tot += 4
        for m in miss:
            miss_dist[m] += 1
        lz_n = 0
        for seg in SEGS[:4]:
            if re.search(r'[\u4e00-\u9fa5]{1,3}经(当令|司权|主事|行令|主令)', str(oo.get(seg, ''))):
                lz_n += 1
        if lz_n == 4:
            lz += 1
        fw = str(oo.get('适合方位', ''))
        if '禄' in fw or '忌' in fw:
            dirb_hit += 1
        dirb_tot += 1
        cnt = collections.Counter(); seen = set()
        for seg in SEGS:
            t = str(oo.get(seg, '')); chars += len(t)
            for s in SENT.split(t):
                s = s.strip()
                if len(s) >= 12:
                    if any(cl in s for cl in CLICHE):
                        cliche += 1
                    if REPHRASE.search(s):
                        reph += 1
                    seen.add(s)
                    if len(s) >= 14:
                        cnt[s] += 1
        for s in seen:
            hi[s] += 1
        cross += sum(v - 1 for v in cnt.values() if v > 1)
        for sk in ['事业分数', '健康分数', '婚姻分数', '财运分数']:
            try:
                score_vals.append(float(oo.get(sk)))
            except Exception:
                pass
    universal = sum(1 for s, c in hi.items() if c >= n * 0.3)
    return {
        'tag': tag, 'n': n, 'struct': struct,
        '盘级N2_四化全覆盖': round(full_cases / n * 100, 2),
        'REF_星级N2': round(star_hit / star_tot * 100, 2),
        'N2漏标分布': dict(miss_dist),
        'N10_流注四段': round(lz / n * 100, 2),
        'N8_禄忌借避位': round(dirb_hit / dirb_tot * 100, 2),
        '套句数': cliche, '复述句数': reph, '跨段重复': cross,
        '跨段重复每盘': round(cross / n, 2),
        '万能句>=30%数': universal,
        '字数每盘': round(chars / n),
        '分数取值数': len(set(score_vals)),
        '分数std': round(statistics.pstdev(score_vals), 2) if len(score_vals) > 1 else 0,
        # 硬红线相关（取自 early_check 的 metrics，与验收同口径）
        'shichen_bad': metrics.get('shichen_bad', 0),
        'token_hit_limit': metrics.get('token_hit_limit', 0),
        'base_fill_ok': metrics.get('base_fill_ok', 0),
        'tail_ok': metrics.get('tail_ok', 0),
        'tail_total': metrics.get('tail_total', 0),
        '早验硬门禁': metrics.get('gate', ''),
    }


def gate(st):
    checks = {
        # —— 硬红线（任一不过一票否决）——
        '结构80/80': st['struct'] == st['n'] == 80,
        '基础字段回填80/80': st['base_fill_ok'] == 80,
        '分数末句一致': st['tail_total'] > 0 and st['tail_ok'] == st['tail_total'],
        '时辰经络零错配': st['shichen_bad'] == 0,
        'token触顶=0': st['token_hit_limit'] == 0,
        # —— 软门禁 ——
        '盘级N2>=95%': st['盘级N2_四化全覆盖'] >= 95,
        'N10>=97%': st['N10_流注四段'] >= 97,
        'N8>=95%': st['N8_禄忌借避位'] >= 95,
        # —— 文本质量 ——
        '套句=0': st['套句数'] == 0,
        '复述=0': st['复述句数'] == 0,
        '万能句=0': st['万能句>=30%数'] == 0,
    }
    return checks, all(checks.values())


def main():
    p = os.path.join(ROOT, 'logs', 's22_earlycheck_final.json')
    if not os.path.exists(p):
        print('早验结果不存在:', p); sys.exit(3)
    raw = json.load(open(p, encoding='utf-8'))
    cases = raw['cases'] if isinstance(raw, dict) and 'cases' in raw else raw
    st = analyze(cases, 'S22', metrics=raw.get('metrics', {}) if isinstance(raw, dict) else {})
    checks, ok = gate(st)

    comp = {}
    for tag, f in [('S19', 's19_earlycheck_final.json'),
                   ('S20', 's20_earlycheck_final.json'),
                   ('S21', 's21_earlycheck_final.json')]:
        fp = os.path.join(ROOT, 'logs', f)
        if os.path.exists(fp):
            rd = json.load(open(fp, encoding='utf-8'))
            cs = rd['cases'] if isinstance(rd, dict) and 'cases' in rd else rd
            comp[tag] = analyze(cs, tag,
                                metrics=rd.get('metrics', {}) if isinstance(rd, dict) else {})

    report = {'s22': st, 'gate': checks, 'gate_pass': ok, 'compare': comp,
              '口径说明': ('盘级N2=四化全覆盖盘数/n（满分100，门禁>=95）；星级N2仅参考不门禁。'
                       'N10/N8为本脚本正则复算口径，与 early_check 的 liuzhu4of4/dir_borrow 可能有±1盘差异，'
                       '门禁以本口径为准且历代可比。')}
    json.dump(report, open(os.path.join(ROOT, 'logs', 's22_eval_report.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)

    print('\n===== S22 早验诊断（盘级N2门禁口径）=====')
    print('指标                    S19      S20      S21      S22')
    keys = ['盘级N2_四化全覆盖', 'REF_星级N2', 'N10_流注四段', 'N8_禄忌借避位',
            '套句数', '复述句数', '跨段重复每盘', '万能句>=30%数', '字数每盘', '分数取值数', '分数std']
    for k in keys:
        row = '%-20s' % k
        for t in ['S19', 'S20', 'S21']:
            row += ' %8s' % (comp.get(t, {}).get(k, '-'))
        row += ' %8s' % st.get(k, '-')
        print(row)
    print('\nS22 漏标分布:', st['N2漏标分布'])
    print('\n===== 门禁判定 =====')
    for k, v in checks.items():
        print('  %s: %s' % (k, '✅' if v else '❌'))
    print('门禁总判定:', '✅ PASS（可进入上线决策 Stage5）' if ok else '❌ FAIL（保留 S19，不切换）')
    print('\nSUMMARY ' + json.dumps(
        {'gate_pass': ok, '盘级N2': st['盘级N2_四化全覆盖'],
         'N10': st['N10_流注四段'], 'N8': st['N8_禄忌借避位'],
         '套句': st['套句数'], '复述': st['复述句数']}, ensure_ascii=False))
    # 门禁不过非零退出，供 pipeline 阻断 Stage5（报告已落盘，便于诊断）
    if not ok:
        sys.exit(4)


if __name__ == '__main__':
    main()
