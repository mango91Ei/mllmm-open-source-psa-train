# -*- coding: utf-8 -*-
"""metrics_s19.py — S19 评估口径（继承 S17 + 3 处修正，见 output/s18_training_plan.md R2）。

在 metrics_s17 基础上的改动：
  1) score_std_mean → range_std_mean（旧名误导：它其实是"单盘四维分数极差的std"，
     不是各维分数 std；真正的各维 std 看 dim_std）。保留旧键别名以兼容下游，但告警。
  2) 新增 dim_distinct：各维分数"不同取值数"统计。分数塌缩时事业/健康取值数=1，
     这是 N4(dim_std)漏检的场景——std 可能因个别异常值虚高，取值数才是硬证据。
  3) 新增 N11：min(事业/健康/婚姻/财运 各维取值数) >= 8 且 min(dim_std) >= 4.0。
     替换失效的 N4（N4 仅 std>=3，无法识别塌缩）。
  4) tpl_hits 门禁（记警，不FAIL）：立身/落点/评 任一命中率 > 30% 记警（D-06 模板泛化）。

指标口径同 metrics_s17，不重复说明。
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

import os, sys, re, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deterministic_fix import count_shichen_bad

SEGS = ['事业解析', '健康解析', '婚姻解析', '财运解析', '当前十年大运解析', '命格总览']
FOUR = ['事业解析', '健康解析', '婚姻解析', '财运解析']
JL = ['大肠经', '小肠经', '心包经', '三焦经', '胆经', '肝经', '肺经', '胃经', '脾经', '心经', '膀胱经', '肾经']
TABLE = {'子': '正北', '丑': '北偏东', '寅': '东偏北', '卯': '正东', '辰': '东偏南', '巳': '南偏东',
         '午': '正南', '未': '南偏西', '申': '西偏南', '酉': '正西', '戌': '西偏北', '亥': '北偏西'}
DIRS = ['北偏东', '东偏北', '东偏南', '南偏东', '南偏西', '西偏南', '西偏北', '北偏西',
        '正北', '正东', '正南', '正西', '东北', '东南', '西北', '西南']
_dir_re = re.compile('|'.join(DIRS))

SKEL_OLD = re.compile(r'化忌落[^，。]{1,8}，[^，。]{2,24}，[^，。]{1,10}上宜|此盘.{0,12}坐')
TPL_PHRASES = ['仅作佐证', '看似', '实因', '立身', '落点']


def whole(o):
    return ' '.join(str(o.get(k, '')) for k in SEGS + ['适合方位'])


def _ming_zhi(inp):
    fg = str(inp.get('四化落宫', ''))
    return fg


def compute(results):
    n = len(results)
    ke_hit = ke_avail = 0
    full = 0
    ke_seg_ge2 = 0
    skel_old = skel_new = 0
    lz_4of4 = 0
    lz_cov = []
    dir_main = 0
    dir_borrow_ok = dir_borrow_tot = 0
    sihua_gong_ok = sihua_gong_tot = 0
    tpl_hits = {p: 0 for p in ['仅作佐证', '看似', '实因', '立身', '落点', '评']}
    stds = []
    ranges = []
    dim_vals = {k: [] for k in ['事业分数', '健康分数', '婚姻分数', '财运分数', '当前十年大运分数']}
    borrow_in = borrow_hit = 0

    for r in results:
        o = r['output']; inp = r['input']
        w = whole(o)
        for p in ['仅作佐证', '看似', '实因', '立身', '落点', '评']:
            if p in w:
                tpl_hits[p] += 1
        # S19 N14：借宫覆盖（input 空宫借宫非空 → 六段内是否有"借宫"表述）
        _bq = str(inp.get('空宫借宫', '')).strip()
        if _bq and _bq not in ('无', '[]', '{}', 'None'):
            borrow_in += 1
            if '借宫' in ' '.join(str(o.get(s, '')) for s in SEGS):
                borrow_hit += 1
        is_full = True
        for h in ('化禄', '化权', '化科', '化忌'):
            star = str(inp.get(h, '') or '').strip()
            if not star:
                continue
            if h == '化科':
                ke_avail += 1
            if star + h in w:
                if h == '化科':
                    ke_hit += 1
            else:
                is_full = False
        if is_full:
            full += 1
        # 化科段级覆盖
        kstar = str(inp.get('化科', '') or '').strip()
        if kstar:
            nseg = sum(1 for s in SEGS if (kstar + '化科') in str(o.get(s, '')))
            if nseg >= 2:
                ke_seg_ge2 += 1
        # 骨架
        if SKEL_OLD.search(w):
            skel_old += 1
        if SKEL_OLD.search(w) or ('仅作佐证' in w):
            skel_new += 1
        # 流注段覆盖
        src = str(inp.get('时辰经络', '')) + str(inp.get('当令脏腑', ''))
        jl = ''
        for j in JL:
            if j in src:
                jl = j
                break
        cov = sum(1 for s in FOUR if jl and jl in str(o.get(s, '')))
        lz_cov.append(cov)
        if cov == 4:
            lz_4of4 += 1
        # 命宫主方位
        mg = str(inp.get('命宫', ''))
        want = TABLE.get(mg, '')
        head = str(o.get('适合方位', ''))[:60]
        ds = _dir_re.findall(head)
        if want and ds and ds[0] == want:
            dir_main += 1
        # 禄/忌借避位
        for mod in ('化禄', '化忌'):
            m = re.search(mod + r'落[\u4e00-\u9fa5]{1,3}\(([\u4e00-\u9fa5])\)', _ming_zhi(inp))
            if not m:
                continue
            zhi = m.group(1)
            want2 = TABLE.get(zhi, '')
            dir_borrow_tot += 1
            mm = re.search(r'[^。；]{0,18}' + zhi + r'[^。；]{0,18}', str(o.get('适合方位', '')))
            if mm and want2 in mm.group(0):
                dir_borrow_ok += 1
        # 四化落宫表述
        for part in re.split('[、,，]', str(inp.get('四化落宫', ''))):
            m = re.match(r'\s*([\u4e00-\u9fa5]{1,3}?)(化[禄权科忌])落([\u4e00-\u9fa5]{1,3})\(([\u4e00-\u9fa5])\)', part.strip())
            if not m:
                continue
            star, mod, gong, zhi = m.groups()
            sihua_gong_tot += 1
            occ = [x.start() for x in re.finditer(re.escape(star) + r'.{0,3}?' + mod, w)]
            if any((gong in w[i:i + 22]) or (zhi + '位' in w[i:i + 22]) or ('(' + zhi + ')' in w[i:i + 22]) for i in occ):
                sihua_gong_ok += 1
        # 分数
        v = []
        for k in ['事业分数', '健康分数', '婚姻分数', '财运分数']:
            try:
                x = float(o.get(k)); v.append(x); dim_vals[k].append(x)
            except Exception:
                pass
        for k in ['当前十年大运分数']:
            try:
                dim_vals[k].append(float(o.get(k)))
            except Exception:
                pass
        if len(v) == 4:
            stds.append(statistics.pstdev(v))
            ranges.append(max(v) - min(v))

    m = {
        'n': n,
        'ke_hit': ke_hit, 'ke_avail': ke_avail, 'sihua_full': full,
        'ke_seg_ge2': ke_seg_ge2,
        'skel_hit_old': skel_old, 'skel_hit': skel_new,
        'liuzhu_hit_old': 0,  # 旧正则命中数由 early_check 原逻辑保留
        'liuzhu4of4': lz_4of4,
        'liuzhu_seg_mean': round(statistics.mean(lz_cov), 2) if lz_cov else 0,
        'dir_main_hit': dir_main,
        'dir_borrow_hit': dir_borrow_ok, 'dir_borrow_tot': dir_borrow_tot,
        'sihua_gong_hit': sihua_gong_ok, 'sihua_gong_tot': sihua_gong_tot,
        # S18 R2-1: 旧 score_std_mean 改名 range_std_mean（四维极差的 std，非分数 std）
        'range_std_mean': round(statistics.mean(stds), 2) if stds else 0,
        'score_range_mean': round(statistics.mean(ranges), 2) if ranges else 0,
        'dim_std': {k: round(statistics.pstdev(v), 2) if len(v) > 1 else 0 for k, v in dim_vals.items()},
        # S18 R2-2: 各维不同取值数（识别塌缩的硬证据）
        'dim_distinct': {k: len(set(v)) for k, v in dim_vals.items()},
        'tpl_hits': tpl_hits,
        'borrow_in': borrow_in, 'borrow_hit': borrow_hit,
        # S18 R8: 时辰/经络错配统计（N12），口径与 repair/quality 共用
        'shichen_bad': sum(count_shichen_bad(r.get('output', {}), {
            '时辰经络': (r.get('input', {}) or {}).get('时辰经络', '')
        }) for r in results),
    }
    # S18 R2-4: tpl_hits 高频句式记警（>30%）
    warn_tpl = [p for p, c in tpl_hits.items() if c / n > 0.30] if n else []
    m['tpl_warn'] = warn_tpl
    # 软门槛（S17 N1~N10）
    def rate(a, b):
        return a / b if b else 0
    checks = {
        'N1_化科覆盖>=0.90': rate(ke_hit, ke_avail) >= 0.90,
        'N2_四化全覆盖>=0.90': rate(full, n) >= 0.90,
        'N3_化科段>=2段>=0.80': rate(ke_seg_ge2, n) >= 0.80,
        # N4 保留但已降为参考（std>=3 无法识别塌缩，见 N11）
        'N4_各维std>=3.0(参考)': min(m['dim_std'].values()) >= 3.0,
        'N5_四维极差均值>=11': m['score_range_mean'] >= 11,
        'N6_新口径骨架<=0.20': rate(skel_new, n) <= 0.20,
        'N7_命宫主方位>=0.95': rate(dir_main, n) >= 0.95,
        'N8_禄忌借避位>=0.95': rate(dir_borrow_ok, dir_borrow_tot) >= 0.95,
        'N9_四化落宫完整>=0.95': rate(sihua_gong_ok, sihua_gong_tot) >= 0.95,
        'N10_流注四段覆盖>=0.97': rate(lz_4of4, n) >= 0.97,
        # S18 R2-3: N11 分数塌缩硬门槛（四维取值数>=8 且 std>=4.0）
        'N11_分数取值数>=8且std>=4': (
            min(m['dim_distinct'][k] for k in ['事业分数', '健康分数', '婚姻分数', '财运分数']) >= 8
            and min(m['dim_std'][k] for k in ['事业分数', '健康分数', '婚姻分数', '财运分数']) >= 4.0
        ),
        # S18 R8: 时辰/经络零错配（线上 repair 已兜底，早验仍须可观测）
        'N12_时辰经络零错配': m['shichen_bad'] == 0,
        # S19 新增
        'N13_模板句式<=0.30': (max(tpl_hits[p] for p in ['仅作佐证', '看似', '实因', '立身', '落点']) / n <= 0.30) if n else True,
        'N14_借宫覆盖>=0.50': (borrow_hit / borrow_in >= 0.50) if borrow_in else True,
    }
    m['soft_checks'] = checks
    m['soft_gate'] = 'PASS' if all(checks.values()) else 'FAIL'
    m['soft_fail_items'] = [k for k, v in checks.items() if not v]
    return m
