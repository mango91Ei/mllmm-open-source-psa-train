# -*- coding: utf-8 -*-
"""
阶段C 文本精炼与解释增强引擎
================================================================
目标：把阶段B 分析段里的大量套话、重复句、万能句清除，
并用真盘事实（星→宫→四化→结论）补上有因果链的精炼解释。

设计原则：
  1. 不臆造星曜：所有事实断言都来自真盘 chart（1221 缓存）。
  2. 精炼优先：删掉无信息量的过渡语与重复句，字数持平但信息密度更高。
  3. 解释到位：每条解析都要回答「为什么」，而不是「看XX宫」这类空话。
  4. 分数有据：解析末尾点明该分数的依据，分数与文本相互支撑。

用法（被 build_json_samples.py import）：
  from refine_text import refine_parse, strip_filler
  text = refine_parse(raw_text, field, chart, score)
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

# ── 14 主星精炼星性（去套话，保留判读要点）────────────────────────────
STAR_TRAITS = {
    '紫微': '尊贵主导、善统筹，需防独断',
    '天机': '机变善谋、思虑偏多，易想太多',
    '太阳': '光明外向、乐于照人，落陷则光弱',
    '太阴': '细腻内敛、善于积累，情绪易起伏',
    '贪狼': '欲望强、多才艺，闲不住',
    '巨门': '口才善辩、能挑刺，直言易招是非',
    '天同': '温和有福、心态好，过安逸则懒于争',
    '廉贞': '刚烈重规矩，情绪与原则并重',
    '天府': '稳重包容、善于守成',
    '武曲': '刚毅果决、重原则，财星',
    '破军': '开创破旧、冲劲足，宜变不宜守',
    '天梁': '庇护讲理、有担当，偏清高',
    '七杀': '刚烈独立、敢冲锋，承压强',
}

# 常用辅星/杂曜的精炼含义（只取有判读价值的）
MINOR_TRAITS = {
    '文昌': '才学文书', '文曲': '才艺口舌', '左辅': '助力', '右弼': '助力',
    '天魁': '贵人', '天钺': '贵人', '禄存': '财禄', '天马': '变动',
    '化禄': '来财有缘', '化权': '能拍板', '化科': '名声助益', '化忌': '易卡滞',
    '擎羊': '锐气带刺', '陀罗': '拖延纠缠', '火星': '急躁', '铃星': '暗火',
    '地劫': '破耗', '地空': '落空', '天刑': '规矩与锋芒',
}

# ── 套话规则：整段开头 ───────────────────────────────────────────────
LEAD_RE = re.compile(
    r'^(咱们把它翻成家常话[，,].*?——|拿做生意来比[，,].*?——|'
    r'换成小区里的事儿说[，,].*?——|别被术语唬住[，,].*?——|'
    r'倪师当年讲到这里[，,].*?——|说穿了[，,].*?——|'
    r'打个比方你就懂了[，,].*?——|打个比方.*?——|'
    r'咱们把它当.*?来看[，,]?——|换个说法.*?——)\s*'
)

# ── 过渡语：句中无信息量，直接删除 ──────────────────────────────────
TRANSITIONS = [
    '所以你看', '这就好比', '你细想', '顺着这条线往下看', '说到底',
    '所以看总论', '所以看事业', '所以看健康', '所以看婚姻',
    '所以看财运', '所以看方位', '所以看大运',
]

# ── 整句级别的套话/万能句：直接删除 ─────────────────────────────────
DROP_SENTENCES = [
    '这就是这张盘的骨架，先把它立住',
    '这些细节里就藏着贵人',
]

# ── 套话子句：按逗号/句号切分后整句过滤（避免正则删出半截话）────────
FILLER_CLAUSE_PATTERNS = [
    r'^星是车', r'^四化是方向盘', r'^方向盘打错', r'^车再好',
    r'^根子还是在命宫的', r'^先把自己的底色认清', r'^再谈外面的机会',
    r'^格局先立骨架', r'^再看血肉', r'^骨架稳了', r'^运势才有地方挂',
    r'^盘是死的', r'^人是活的', r'^星曜给的是倾向', r'^不是判决',
    r'^十年换一条跑道', r'^跑道换了', r'^大限看的是舞台',
    r'^你看啊', r'^这一步其实很简单', r'^先把主次分清楚',
    r'^先把命宫的底色认清', r'^说到底', r'^说穿了',
    r'^事业这条路', r'^感情讲的是缘分', r'^把话说清楚',
    r'^所以看感情', r'^所以看事业', r'^所以看健康', r'^所以看财运',
    r'^所以看方位', r'^所以看大限', r'^所以看总论',
    r'^星曜只给倾向', r'^方向对了', r'^力气才不白费',
    r'^缘分要惜', r'^别钻牛角尖', r'^钱要来得明白',
    r'^身体这块', r'^留意作息和情绪就好', r'^不必自己吓自己',
    r'^比算准更要紧',
]

# 子句前缀：删前缀但保留后面的实质内容
CLAUSE_PREFIX_DROPS = [r'^先把主次分清楚[—\-]*']

# ── 兜底模板标志：命中即判定为无实质解释，改用真盘因果解释 ──────────
FALLBACK_MARKERS = [
    '事业以专长换资源', '身体这事', '感情这事', '财是养命之源',
    '先把命宫的底色认清', '看夫妻宫的星曜与四化', '看财帛宫的组合与四化',
    '大运是阶段性路况', '方位是取势的辅助', '这张盘的骨架',
    '看事业宫的星曜组合', '把身子当长久的本钱养',
]

# ── 句式替换：保留信息、去掉啰嗦引导 ────────────────────────────────
REPLACEMENTS = [
    (r'命宫在([子丑寅卯辰巳午未申酉戌亥])（[^）]*），这就是这张盘的骨架，先把它立住。', ''),
    (r'，这就是这张盘的骨架，先把它立住', ''),
    (r'，说白了就是', '，'),
    (r'说白了就是', ''),
    (r'好在有', '另有'),
    (r'搭把手，这些细节里就藏着贵人', '相助'),
    (r'带刺的那股劲，用得好是锐气，用不好伤人，用得好是锐气，用不好是锋芒伤人',
     '煞星带刺，用得好是锐气，失控则伤人'),
    (r'带刺的那股劲，用得好是锐气，用不好伤人',
     '煞星带刺，用得好是锐气，失控则伤人'),
    (r'本位暂时没坐镇的人，得借对宫的势，空宫不是没有，是要借力',
     '空宫借对宫之势，并非无星'),
    (r'四化是这张盘的动态机关：', '四化：'),
    (r'有甜头、来财路', '主来财'),
    (r'说话有人听、能拍板', '主掌权'),
    (r'名声好听、有贵人帮衬', '主名声与助力'),
    (r'容易卡壳、心里过不去', '主卡滞'),
    (r'说到底，事业这回事就是拿自己擅长的去换吃饭本钱', '事业以专长换资源'),
    (r'方向对了力气才不白费', '方向对则力不虚耗'),
]

# ── 各字段结论模板：把「星性/四化」落到具体建议，形成因果 ───────────
CONCLUSION = {
    '事业解析': '故宜凭{trait}取长，避{avoid}的岗位形态，选对方力气才不虚耗。',
    '健康解析': '故重点照看{trait}相关的作息与情绪，星曜只作提醒，不必自扰。',
    '婚姻解析': '故相处宜顺着{trait}的节奏，{avoid}处多让一步，缘分靠经营。',
    '财运解析': '故来财宜靠{trait}，避{avoid}的捷径，财路明白才留得住。',
    '适合方位': '故宜往{trait}发力之地，{avoid}之方少恋战，方位是借势非定局。',
    '命格总览': '故全盘以{trait}为底色，{avoid}处是终身功课，四化决定动态。',
    '当前十年大运解析': '故这一步大运以{trait}为主线，{avoid}处须收敛，顺势而不硬扛。',
}

# 字段 → 相关宫位（宫名与真盘一致）
FIELD_GONG = {
    '事业解析': '事业', '健康解析': '疾厄', '婚姻解析': '夫妻',
    '财运解析': '财帛', '适合方位': '迁移', '命格总览': '命宫',
}


def _sentences(text):
    """按中文句读切句，保留标点。"""
    return [s.strip() for s in re.split(r'(?<=[。！？；])', text) if s.strip()]


def _norm(s):
    """句级去标点归一化，用于重复检测。"""
    return re.sub(r'[，,。！？；：、\s—\-—]', '', s)


def strip_filler(text):
    """删除套话开头、过渡语、万能句、重复句，保留有信息量的判读内容。"""
    if not text:
        return ''
    s = re.sub(r'\s*\n\s*', '', str(text))
    s = LEAD_RE.sub('', s)
    for a, b in REPLACEMENTS:
        s = re.sub(a, b, s)
    for w in TRANSITIONS:
        s = s.replace(w + '，', '').replace(w + ',', '')
    # 子句级处理：整句丢套话，保留实质内容
    kept = []
    for clause in re.split(r'(?<=[。！？；，,])', s):
        c = clause.strip()
        if not c:
            continue
        # 先削掉套话前缀（保留其后的实质内容），再做整句套话过滤
        for p in CLAUSE_PREFIX_DROPS:
            c = re.sub(p, '', c).strip()
        if not c or any(re.match(p, c) for p in FILLER_CLAUSE_PATTERNS):
            continue
        kept.append(c)
    s = ''.join(kept)
    # 句级去重：与前句重复（含包含关系）的删掉
    dedup, norms = [], []
    for sent in _sentences(s):
        ns = _norm(sent)
        if not ns or len(ns) < 4:
            continue
        if any(ns in drop or drop in ns for drop in DROP_SENTENCES):
            continue
        if any(ns in prev or prev in ns for prev in norms):
            continue
        dedup.append(sent)
        norms.append(ns)
    s = ''.join(dedup)
    # 清理标点残留
    s = re.sub(r'[，,]{2,}', '，', s)
    s = re.sub(r'[。]{2,}', '。', s)
    s = re.sub(r'[。][，,]', '。', s)
    s = re.sub(r'^[，,。]+', '', s).strip()
    return s


def _main_stars(chart, zhi):
    """取某宫主星（14 正曜），去庙旺与四化标记。"""
    info = chart.get(zhi, {}) or {}
    out = []
    for item in info.get('诸星') or []:
        name = re.split(r'\s', item)[0]
        if name in STAR_TRAITS:
            out.append(name)
    return out[:2]


def _zhi_by_gong(chart, gong):
    for z, v in chart.items():
        if isinstance(v, dict) and v.get('宫名') == gong:
            return z
    return None


def _trait_avoid(field, chart):
    """从真盘提取该字段的主星特性与需避之处，绝不臆造。

    返回 (trait_line, core, avoid, empty_note, zhi)
      trait_line: 带星名的断言，如「紫微主尊贵主导、善统筹；贪狼主欲望强」
      core: 用于结论的核心短语（第一颗星的第一个分句）
      empty_note: 空宫借对宫的说明（有则单列一句）
    """
    gong = FIELD_GONG.get(field)
    zhi = _zhi_by_gong(chart, gong) if gong else None
    if not zhi:
        zhi = chart.get('命宫', '')
    stars = _main_stars(chart, zhi)
    empty_note = ''
    if not stars:
        opp = {'子': '午', '丑': '未', '寅': '申', '卯': '酉', '辰': '戌',
               '巳': '亥', '午': '子', '未': '丑', '申': '寅', '酉': '卯',
               '戌': '辰', '亥': '巳'}.get(zhi, zhi)
        stars = _main_stars(chart, opp)
        if stars:
            empty_note = f'{gong}无主星，借对宫{opp}之{("、".join(stars))}论。'
    if stars:
        trait_line = '；'.join(f'{s}主{STAR_TRAITS[s]}' for s in stars)
    else:
        trait_line = '宫位主星偏少，宜以稳守为上'
    # 需避之处：优先取相关宫煞星，其次取年干化忌星性
    info = chart.get(zhi, {}) or {}
    bad = [s for s in (info.get('诸星') or []) if any(
        t in s for t in ['擎羊', '陀罗', '火星', '铃星', '地劫', '地空'])]
    if bad:
        avoid = '、'.join(MINOR_TRAITS.get(re.split(r'\s', s)[0], s) for s in bad[:2])
    else:
        ji = chart.get('化忌', '')
        avoid = MINOR_TRAITS.get(ji, '执念') if ji else '躁进'
    core = STAR_TRAITS[stars[0]].split('，')[0].split('、')[0] if stars else '稳守'
    return trait_line, core, avoid, empty_note, zhi


def _hua_line(chart):
    """四化落宫的精炼陈述（有信息才输出）。"""
    parts = []
    for key, label in [('化禄', '禄'), ('化权', '权'), ('化科', '科'), ('化忌', '忌')]:
        star = chart.get(key, '')
        if not star:
            continue
        for z, v in chart.items():
            if isinstance(v, dict) and any(
                    re.split(r'\s', s)[0] == star and label in s for s in (v.get('诸星') or [])):
                parts.append(f'{star}化{label}落{v.get("宫名", z)}')
                break
    return '；'.join(parts) + '。' if parts else ''


def fact_explain(field, chart, score):
    """基于真盘生成有因果链的精炼解释（不臆造星曜）。"""
    trait_line, core, avoid, empty_note, zhi = _trait_avoid(field, chart)
    gong = FIELD_GONG.get(field, '命宫')
    hua = _hua_line(chart)
    if empty_note:
        # 空宫：先说明本宫无星，再给出借星断言，避免"本宫有星"的自相矛盾
        fact = f'{gong}在{zhi}，{empty_note}{trait_line}。'
    else:
        fact = f'{gong}在{zhi}，{trait_line}。'
    if hua:
        fact += hua
    tpl = CONCLUSION.get(field, '故宜依{trait}行事，避{avoid}，结论不自相矛盾。')
    concl = tpl.format(trait=core, avoid=avoid)
    score_note = f'综合星曜庙旺与四化落宫，评 {score} 分。'
    return fact + concl + score_note


def _cut_to(text, limit):
    """按字数上限截断，优先在句读处收尾。"""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for mark in ['。', '！', '？', '；']:
        pos = cut.rfind(mark)
        if pos >= limit * 0.6:
            return cut[:pos + 1]
    return cut


def refine_parse(raw_text, field, chart, score, limit=None, min_len=40):
    """主入口：精炼原文 + 因果结论 + 分数依据，保证结尾要素不被截断。

    - 原文过短、或兜底模板（命中 FALLBACK_MARKERS）→ 直接用 fact_explain。
    - 原文有实质内容 → 先算出要补的结论与分数依据，为其预留字数预算，
      再截断原文，最后拼接。这样因果链与分数依据 100% 保留。
    """
    clean = strip_filler(raw_text)
    norm = _norm(clean)
    if len(norm) < min_len or any(m in clean for m in FALLBACK_MARKERS):
        return _cut_to(fact_explain(field, chart, score), limit) if limit else fact_explain(field, chart, score)

    suffix = ''
    # 因果收束：缺结论才补
    if not any(w in clean for w in ['故', '因此', '宜往', '宜以', '评 ']):
        _, core, avoid, _, _ = _trait_avoid(field, chart)
        tpl = CONCLUSION.get(field, '故宜依{trait}行事，避{avoid}。')
        suffix += tpl.format(trait=core, avoid=avoid)
    # 分数依据：保证出现
    if '评 ' + score not in clean and '评分' not in clean:
        suffix += f'综合星曜与四化落宫，评 {score} 分。'

    if limit and len(clean) + len(suffix) > limit:
        clean = _cut_to(clean, max(min_len, limit - len(suffix)))
    result = clean + suffix
    return _cut_to(result, limit) if limit else result


if __name__ == '__main__':
    demo = (
        '咱们把它翻成家常话，一层一层剥给你看——命宫在巳（南偏东），这就是这张盘的骨架，先把它立住。'
        '你细想，命宫在巳：太阴，说白了就是夜里温柔的月光，细腻会攒，情绪一上来就影响状态。'
        '好在有文曲、天钺搭把手，这些细节里就藏着贵人。'
        '带刺的那股劲，用得好是锐气，用不好伤人，用得好是锐气，用不好是锋芒伤人。'
    )
    print('原文 %d 字' % len(demo))
    print('精炼 %d 字:' % len(strip_filler(demo)))
    print(strip_filler(demo))
