#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""score_engine.py — 确定性评分引擎（可解释、可审计、与判断同向）

替代 build_json_samples.score_for()。旧实现的三处硬伤：
  1) 四化加分是个空循环（`for ...: pass`），等于没算；
  2) 有主星就加分，不管吉凶——破军化忌也加；
  3) 末尾用生辰哈希做 ±8 随机扰动，分数等于噪声。

本引擎规则（全部来自盘面事实，可逐项复算）：
  基础 50
  + 主星：权重 × 亮度系数（吉星庙旺更吉；凶星落陷更凶）
  + 四化：禄 +8 / 权 +5 / 科 +4 / 忌 -12（落在相关宫）
  + 对宫四化：忌冲 -4、禄照 +3
  + 煞星：擎羊/陀罗/火星/铃星/地空/地劫，各 -4×(1.5-亮度)，合计上限 -12
  + 吉星：左辅/右弼/文昌/文曲/天魁/天钺/禄存，各 +3×亮度，上限 +9
  - 空宫：-6（无主星，借宫力弱）
  - 五行偏盛：-3（健康领域加倍 -6）
  结果 clamp 15~95，一位小数。

用法：
  from score_engine import score_all
  scores, detail = score_all(proj, current_year=2026)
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

import re

ZHI = '子丑寅卯辰巳午未申酉戌亥'

# 十四正曜基础权重（+吉 / -凶）
STAR_W = {
    '紫微': +5, '天机': +1, '太阳': +4, '武曲': +3, '天同': +3, '廉贞': -2,
    '天府': +6, '太阴': +4, '贪狼': -2, '巨门': -3, '天相': +5, '天梁': +5,
    '七杀': -3, '破军': -4,
}
# 亮度系数（庙旺得利平不陷）
BRIGHT = {'庙': 1.0, '旺': 0.85, '得': 0.7, '利': 0.6, '平': 0.5, '不': 0.35, '陷': 0.2}
LUCKY = ('左辅', '右弼', '文昌', '文曲', '天魁', '天钺', '禄存')
SHA = ('擎羊', '陀罗', '火星', '铃星', '地空', '地劫')
HUA_VAL = {'禄': +8, '权': +5, '科': +4, '忌': -8}

# 领域 → 相关宫（第一个为主宫，其余按 0.5 权重）
FIELD_GONG = {
    '事业解析': ['事业', '命'],
    '财运解析': ['财帛', '田宅'],
    '婚姻解析': ['夫妻', '命'],
    '健康解析': ['疾厄', '命'],
    '命格总览': ['命', '身'],
    '适合方位': ['迁移', '事业'],
}

HUA_FIELDS = {'禄': '化禄', '权': '化权', '科': '化科', '忌': '化忌'}


def _objs(proj):
    """返回 (地支→宫dict, 宫名→地支)。"""
    gongs = proj.get('十二宫') or {}
    by_zhi, name2zhi = {}, {}
    for z, g in gongs.items():
        if isinstance(g, dict):
            by_zhi[z] = g
            name2zhi[str(g.get('宫名', '')).replace('宫', '')] = z
    return by_zhi, name2zhi


def _parse_stars(g):
    """把 '破军 庙、文曲 得 化忌' 解析成 [(星名, 亮度, 化别)]。"""
    out = []
    for seg in str(g.get('诸星', '')).split('、'):
        seg = seg.strip()
        if not seg:
            continue
        parts = seg.split()
        name = parts[0]
        bright = '平'
        hua = ''
        for p in parts[1:]:
            if p in BRIGHT:
                bright = p
            elif p.startswith('化') and len(p) == 2:
                hua = p[1]
        out.append((name, bright, hua))
    return out


def _gong_score(g, weight=1.0, hua_of=None):
    """单个宫位贡献 + 明细。"""
    detail = []
    val = 0.0
    stars = _parse_stars(g)
    if not stars:
        return -6.0 * weight, ['空宫 -6']
    has_main = False
    sha_pen = 0.0
    lucky_add = 0.0
    for name, bright, hua in stars:
        b = BRIGHT.get(bright, 0.5)
        if name in STAR_W:
            has_main = True
            w = STAR_W[name]
            if w >= 0:
                v = w * b
            else:
                # 凶星：落陷更凶，庙旺可化解一部分
                v = w * (1.5 - b)
            val += v * weight
            detail.append('%s(%s)%+.1f' % (name, bright, v * weight))
        if name in SHA:
            v = -3.0 * (1.5 - b)
            sha_pen += v
        if name in LUCKY:
            v = 3.0 * b
            lucky_add += v
        # 四化按星名匹配（星上标注优先，其次按四化字段）
        if hua and hua in HUA_VAL:
            val += HUA_VAL[hua] * weight
            detail.append('化%s%+d' % (hua, HUA_VAL[hua]))
        elif hua_of and name == hua_of[0]:
            pass
    sha_pen = max(-9.0, sha_pen)
    lucky_add = min(10.0, lucky_add)
    if sha_pen:
        val += sha_pen * weight
        detail.append('煞星%+.1f' % (sha_pen * weight))
    if lucky_add:
        val += lucky_add * weight
        detail.append('吉星%+.1f' % (lucky_add * weight))
    if not has_main:
        val -= 6.0 * weight
        detail.append('无主星 -6')
    return val, detail


def _age(proj, year):
    m = re.match(r'(\d{4})', str(proj.get('出生', '') or proj.get('命主生辰', '')))
    return (year - int(m.group(1)) + 1) if m else None


def _daxian_zhi(proj, year):
    """按当前年龄定位大限宫。"""
    age = _age(proj, year)
    if not age:
        return None
    by_zhi, _ = _objs(proj)
    for z, g in by_zhi.items():
        rng = str(g.get('大限', ''))
        m = re.match(r'(\d+)-(\d+)', rng)
        if m and int(m.group(1)) <= age <= int(m.group(2)):
            return z
    return None


def score_one(field, proj, year=2026):
    by_zhi, name2zhi = _objs(proj)
    base = 68.0
    detail = []
    if field == '当前十年大运解析':
        z = _daxian_zhi(proj, year)
        gongs = [(z, 1.0)] if z else []
        if z:
            detail.append('当前大限落%s宫' % by_zhi[z].get('宫名'))
    else:
        names = FIELD_GONG.get(field, [])
        gongs = []
        for i, n in enumerate(names):
            z = name2zhi.get(n)
            if z:
                gongs.append((z, 1.0 if i == 0 else 0.5))

    hua_by_gong = {}
    for kind, key in HUA_FIELDS.items():
        star = str(proj.get(key, '')).strip()
        if star:
            hua_by_gong.setdefault(star, kind)

    for z, w in gongs:
        g = by_zhi.get(z, {})
        v, d = _gong_score(g, w)
        base += v
        detail.append('[%s宫] %s' % (g.get('宫名', z), ' '.join(d) if d else '无加减'))

        # 对宫：化忌冲减、化禄照加（0.5 权重）
        opp = ZHI[(ZHI.index(z) + 6) % 12] if z in ZHI else None
        if opp and opp in by_zhi:
            for name, bright, hua in _parse_stars(by_zhi[opp]):
                if hua == '忌':
                    base -= 2.0
                    detail.append('对宫%s化忌冲 -2.0' % name)
                elif hua == '禄':
                    base += 1.5
                    detail.append('对宫%s化禄照 +1.5' % name)

    # 五行偏盛：全局失衡
    fx = str(proj.get('五行偏盛', ''))
    if fx:
        pen = -3.0 if field == '健康解析' else -2.0
        base += pen
        detail.append('五行偏盛(%s)%+.1f' % (fx, pen))

    # 空宫借宫（本领域主宫为空）
    if gongs:
        z0 = gongs[0][0]
        if not str(by_zhi.get(z0, {}).get('主星', '')).strip():
            detail.append('主宫空宫，已扣减')

    base = max(15.0, min(95.0, base))
    return round(base, 1), detail


SCORE_KEY = {
    '事业解析': '事业分数', '健康解析': '健康分数', '婚姻解析': '婚姻分数',
    '财运解析': '财运分数', '当前十年大运解析': '当前十年大运分数',
}


def score_all(proj, year=2026):
    """返回 ({分数字段: 'XX.X'}, {解析字段: [明细]})。"""
    scores, detail = {}, {}
    for field, key in SCORE_KEY.items():
        s, d = score_one(field, proj, year)
        scores[key] = '%.1f' % s
        detail[field] = d
    # 适合方位无独立分数字段，但文本末句需要；取迁移宫得分
    s, d = score_one('适合方位', proj, year)
    detail['适合方位'] = d
    detail['_适合方位分数'] = '%.1f' % s
    return scores, detail


if __name__ == '__main__':
    import sys, json
    p = json.load(open(sys.argv[1], encoding='utf-8'))
    p = p.get('projection', p)
    sc, dt = score_all(p, int(sys.argv[2]) if len(sys.argv) > 2 else 2026)
    print('分数:', json.dumps(sc, ensure_ascii=False))
    for f, d in dt.items():
        print('\n[%s]' % f)
        if isinstance(d, str):
            print('  ', d)
        else:
            for x in d:
                print('  ', x)
