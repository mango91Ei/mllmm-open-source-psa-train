# -*- coding: utf-8 -*-
"""确定性事实收口层（模型输出后处理）

职责边界：
  - 不改模型、不改训练数据、不重新排盘；
  - 只做两件规则引擎能保证正确的事：
      1) 把 16 字段重排到 FIELD_ORDER，丢弃未知字段；
      2) 把 BASE_FIELDS（农历生辰/命主性别/命主生辰/四柱信息）
         用输入侧已投影好的真值原样回填。
  - 解析字段一个字不动，分数一个字不动。

用法：
  from deterministic_fix import repair
  fixed_text, fixed_obj, notes = repair(raw_text, base)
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

import json, os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from json_schema import FIELD_ORDER, BASE_FIELDS, PARSE_FIELDS

# ── 禁用词硬兜底 ────────────────────────────────────────────────────
# 目标是"保留信息、只删出处"：把"退参李樵《紫藤心解·紫微斗数卷》：X"改写成"依据不足，按宫位取势：X"
BANNED_WORDS = ('李樵', '紫藤心解', '紫微斗数卷')
_BANNED_RES = [
    (re.compile(r'[，,；;]?\s*退参\s*李樵?\s*《?\s*紫藤心解[^》：:。；]*》?\s*[：:]\s*'), '，依据不足，按宫位取势：'),
    (re.compile(r'退参\s*李樵?\s*《?\s*紫藤心解[^》：:。；]*》?'), '依据不足'),
    (re.compile(r'李樵\s*《?\s*紫藤心解[^》]*》?'), '依据不足'),
    (re.compile(r'李樵|紫藤心解|紫微斗数卷'), ''),
]
FALLBACK_DIRECTION = ('子午流注在此处依据不足；以迁移宫与四化禄忌取势，'
                      '避忌方、就禄方，方位为借势非定局。')

# ── 套句/重复句语义净化（S20 收口层救急，可通过开关关闭）────────────────
# 背景：训练数据自带高频套句（"证据支持则靠节奏对齐…" 93%、"方案反复两轮…" 75%），
# 模型忠实复现 → 付费输出"千人一面、语义不明确"。这些句子不在 FILLER_PROBES，
# 线上 quality 管不住。此处在收口层做确定性"减法"：删纯套句 + 去跨段重复事实句，
# 只删不生成（不臆造排盘事实），末尾"评 X 分"与因果词一律保留。
# 职责边界：净化只改善可读性，不掩盖模型真实能力（早验仍看 raw）。
PROSE_REFINE_ON = True  # 关闭后 repair 行为与此版本之前完全一致（一键回退）
REPHRASE_DEDUP_ON = True  # 删除"X落Y，因…，故Z上…"同义复述句（段首已断言过星性，换壳重复）
LIUZHU_DEDUP_ON = False  # 跨段流注事实句去重：默认关——流注句是 N10 覆盖率载体，删了会破坏覆盖率；
                        # 差异化改写交由 S20 训练数据层（build_s20_train.py）用变体措辞解决

# 纯套句：无盘面事实、跨盘高频复现的决策/过渡句。
# _CLICHE_PREFIX：套句以这些固定前缀开头（尾句常被替换词），命中即删整句。
# _CLICHE_SUBSTR：可出现在句中任意位置，命中则删该子串（保留同句里的排盘事实）。
_CLICHE_PREFIX = (
    '证据支持则靠节奏对齐不逐句讲理',
    '遇事反复三次仍无定论即停手复核',
    '借宫之星只作参照',
)
_CLICHE_SUBSTR = (
    '方案反复两轮仍不定即换决策人，不在细节打转',
    '方案反复两轮仍不定即换决策人',
    '证据支持则靠节奏对齐不逐句讲理',
    '遇事反复三次仍无定论即停手复核',
    '借宫之星只作参照，仍以本宫与四化为定',
)
# 跨段重复的时辰/四柱事实句特征（如"申时膀胱经当令，四柱土偏重"）
_SHICHEN_FACT_RE = re.compile(r'时.{0,4}经(当令|司权|主事|行令|主令).{0,12}四柱|_四柱偏重')
# 同义复述句："X落Y，因（星性复述），故（场景）上（同一结论）"——星性在前文已断言，此处只是换连接词重复
_REPHRASE_RE = re.compile(r'^.{1,8}(落|在|坐|守).{0,8}[，,].{0,2}因[^，。]{2,12}[，,]故.{0,20}上')
_SENT_SPLIT = re.compile(r'(?<=[。；！？])')
_KEEP_MIN_RATIO = 0.45  # 删完不足原长 45% 则整段放弃净化（防误删导致段落过空）


def _cliche_core(s):
    return re.sub(r'[。；;！？\s]', '', str(s or ''))


# 流注事实句解析：抓「地支时 + 经络 + 当令/司权/主事 + 四柱…偏重」三要素
_LZ_PARSE = re.compile(
    r'^(?:(?P<branch1>[子丑寅卯辰巳午未申酉戌亥])时(?P<jing1>[^，,、]{2,4}经)(?P<verb1>当令|司权|主事|行令|主令)'
    r'|(?P<jing2>[^，,、]{2,4}经)(?P<verb2>当令|司权|主事|行令|主令)于(?P<branch2>[子丑寅卯辰巳午未申酉戌亥])时)'
    r'[，,、](?P<tail>四柱[^。]{1,20})。?$')
_LZ_VARIANTS = (
    '{b}时{j}{v}，{t}。',            # 正装原样
    '{j}{v}于{b}时，{t}。',           # 倒装
    '值{b}时，{j}{v}；{t}。',         # 前置时辰 + 分号
    '此盘{b}时{j}{v}，{t}。',         # 冠"此盘"
    '{t}之象，应于{b}时{j}{v}。',      # 结论前置
)


def diversify_liuzhu(fixed):
    """同盘内跨段重复的流注事实句改成差异化措辞（保留地支/经络/四柱三要素），
    返回 (改动段列表)。用于 S20 训练数据降重复且保 N10。收口层线上不调用。
    """
    changed = []
    seen = {}
    for field in _ANALYSIS_FIELDS:
        v = fixed.get(field, '')
        if not isinstance(v, str) or '经' not in v or '四柱' not in v:
            continue
        parts = _SENT_SPLIT.split(v)

        def repl(m):
            s = m.group(0).strip()
            mm = _LZ_PARSE.match(s)
            if not mm:
                return s
            b = mm.group('branch1') or mm.group('branch2') or ''
            j = mm.group('jing1') or mm.group('jing2') or ''
            v_ = mm.group('verb1') or mm.group('verb2') or '当令'
            t = (mm.group('tail') or '').rstrip('。')
            key = (b, j, t)
            idx = seen.get(key, 0)
            seen[key] = idx + 1
            if idx == 0:
                return s  # 首次出现保持原样
            tpl = _LZ_VARIANTS[idx % len(_LZ_VARIANTS)]
            if '{b}' not in tpl:  # 结论前置变体不含 {j}{v}？含，安全
                pass
            return tpl.format(b=b, j=j, v=v_, t=t)

        new_parts = [_LZ_PARSE.sub(repl, p) if _LZ_PARSE.match(p.strip()) else p for p in parts]
        nv = ''.join(new_parts)
        if nv != v:
            fixed[field] = nv
            changed.append(field)
    return changed


def refine_prose(fixed, obj=None):
    """删套句 + 去跨段重复事实句，返回 (改动段列表, 删除总数)。
    只删不生成；末句"评 X 分"、因果连接词、时辰真值句（首次出现）一律保留。
    """
    if not PROSE_REFINE_ON:
        return [], 0
    changed, deleted = [], 0
    seen_fact = set()
    for field in PARSE_FIELDS:
        v = fixed.get(field, '')
        if not isinstance(v, str) or not v.strip():
            continue
        parts = _SENT_SPLIT.split(v)
        kept, n_del = [], 0
        for p in parts:
            core = _cliche_core(p)
            # 1) 整句套话（按固定前缀）：删整句
            if any(core.startswith(x) for x in _CLICHE_PREFIX):
                n_del += 1
                continue
            # 2) 句中套话子串：删子串，保留同句排盘事实（如"化权落事业…影响，方案反复…"）
            p2 = p
            hit_sub = False
            for sub in _CLICHE_SUBSTR:
                if sub in p2:
                    p2 = p2.replace(sub, '')
                    hit_sub = True
            # 删子串后同句若只剩连接词/标点（无排盘事实），整句丢弃
            if hit_sub:
                n_del += 1
                if len(_cliche_core(p2)) < 8:
                    continue
                p = p2.rstrip('，,；;、 ') + '。'
            core = _cliche_core(p)
            if not core:
                continue
            # 3) 同义复述句：段首已断言星性，此处"因…故…上…"只是换壳重复 → 删
            if REPHRASE_DEDUP_ON and _REPHRASE_RE.search(p.strip()):
                n_del += 1
                continue
            if LIUZHU_DEDUP_ON and _SHICHEN_FACT_RE.search(p):
                key = core
                if key in seen_fact:
                    n_del += 1
                    continue
                seen_fact.add(key)
            kept.append(p)
        nv = ''.join(kept)
        if n_del and len(nv.strip()) >= len(v.strip()) * _KEEP_MIN_RATIO:
            fixed[field] = nv
            changed.append(field)
            deleted += n_del
    return changed, deleted

# ── 时辰/经络事实回填 ────────────────────────────────────────────────
# 背景：训练数据存在错误示范（164 条把当令经络写成"辰时胃经"，与实际
# 出生时辰不符），模型会在解析段照抄；repair/quality 此前均不校验，
# 错误会直接进入线上付费输出。此处按排盘真值做确定性纠正。
# 经络对应关系与 build_s13_fix.TIME_MAP / build_s15_train.TIME_MAP 一致。
_SHICHEN_BRANCHES = '子丑寅卯辰巳午未申酉戌亥'
_JING_NAMES = ('胆经', '肝经', '肺经', '大肠经', '胃经', '脾经', '心经',
               '小肠经', '膀胱经', '肾经', '心包经', '三焦经')
_JING_ALT = '|'.join(_JING_NAMES)
_SC_VERB = '当令|司权|主事|行令|主令'
# 正装：寅时肺经当令 / 值寅时，肺经主事 / 辰时胃经当令？
_RX_SC_FWD = re.compile(
    r'(?P<branch>[' + _SHICHEN_BRANCHES + r'])时(?P<sep>[，,])?'
    r'(?P<jing>' + _JING_ALT + r')(?P<verb>' + _SC_VERB + r')')
# 倒装：大肠经当令于卯时 / 三焦经司权于亥时
_RX_SC_REV = re.compile(
    r'(?P<jing>' + _JING_ALT + r')(?P<verb>' + _SC_VERB + r')'
    r'于(?P<branch>[' + _SHICHEN_BRANCHES + r'])时')
_ANALYSIS_FIELDS = ('事业解析', '健康解析', '婚姻解析', '命格总览',
                    '当前十年大运解析', '财运解析', '适合方位')


def _truth_of_shichen(base):
    """base['时辰经络'] -> (地支, 短经络名)；缺真值时返回 None。"""
    raw = str((base or {}).get('时辰经络', '') or '')
    m = re.search(r'([' + _SHICHEN_BRANCHES + r'])时(.{1,3}?)经', raw)
    if not m:
        return None
    return m.group(1), m.group(2)


def count_shichen_bad(obj, base):
    """统计 obj 各字段中与 base['时辰经络'] 真值不符的时辰/经络表述处数。

    供质检层（quality）与指标层复用，与 fix_shichen 同一套正则口径。
    base 无真值时返回 0。
    """
    truth = _truth_of_shichen(base)
    if not truth:
        return 0
    tb, tj_full = truth[0], truth[1] + '经'
    n = 0
    for field in _ANALYSIS_FIELDS:
        v = obj.get(field, '') if isinstance(obj, dict) else ''
        if not isinstance(v, str):
            continue
        for m in _RX_SC_FWD.finditer(v):
            if m.group('branch') != tb or m.group('jing') != tj_full:
                n += 1
        for m in _RX_SC_REV.finditer(v):
            if m.group('branch') != tb or m.group('jing') != tj_full:
                n += 1
    return n


def fix_shichen(fixed, base):
    """把解析字段里与真值不符的时辰/经络表述回填为权威值。

    只在 base 提供『时辰经络』真值时生效；缺失则跳过，保持既有行为不变。
    返回 (修正处数, 各字段明细)。
    """
    truth = _truth_of_shichen(base)
    if not truth:
        return 0, []
    tb, tj = truth
    tj_full = tj + '经'
    total = 0
    details = []
    for field in _ANALYSIS_FIELDS:
        v = fixed.get(field, '')
        if not isinstance(v, str) or '时' not in v or '经' not in v:
            continue
        cnt = [0]

        def fwd(m):
            if m.group('branch') == tb and m.group('jing') == tj_full:
                return m.group(0)
            cnt[0] += 1
            return '%s时%s%s%s' % (tb, m.group('sep') or '', tj_full, m.group('verb'))

        def rev(m):
            if m.group('branch') == tb and m.group('jing') == tj_full:
                return m.group(0)
            cnt[0] += 1
            return '%s%s于%s时' % (tj_full, m.group('verb'), tb)

        nv = _RX_SC_FWD.sub(fwd, v)
        nv = _RX_SC_REV.sub(rev, nv)
        if nv != v:
            fixed[field] = nv
            total += cnt[0]
            details.append('%s:%d处' % (field, cnt[0]))
    return total, details


# ── 解析段别名归一 + 因果连接词兜底 ───────────────────────────────────
# 背景（S19 线上 A/B 实证）：quality() 对 7 个解析段均要求含因果连接词
# （故/因此/宜/评 ），但出现两类"结构化方言"伪失败，非文本能力问题：
#   a) 模型偶发用别名输出解析段（疾厄解析/夫妻解析/财帛解析/大运解析/命格解析），
#      repair 只认标准字段名 → 别名段被丢弃 → 标准段变空 → no_causal；
#   b) 入参无「适合方位」字段，模型幻觉出 (入参原生)/(入参缺失)/(入参原字段，不得改写)
#      等元标注裸方位串，不含因果连接词 → no_causal。
# 此处在收口层兜底：分数不臆造（仍由 score_all 权威回填）、排盘事实不编造、
# 已有连接词不动，仅在确缺时补一个中性因果短语；每个改动写入 notes 供审计。
# 注意：early_check/metrics 仍看 raw 原始 no_causal，不掩盖模型真实能力。
_FIELD_ALIASES = {
    '疾厄解析': '健康解析', '夫妻解析': '婚姻解析', '财帛解析': '财运解析',
    '大运解析': '当前十年大运解析', '命格解析': '命格总览',
    '命格总览解析': '命格总览', '身宫解析': '命格总览',
    '命主解析': '命格总览', '命宫身宫': '命格总览', '命宫身宫解析': '命格总览',
}
_CAUSAL_MARKERS = ('故', '因此', '宜', '评 ')
_NEUTRAL_CAUSAL = '；故此处以宫位与四化取势，宜避忌就禄。'
_META_FW_PAT = re.compile(r'^\s*[\(（](?:入参|固定|原生|原字段)[^\)）]*[\)）]\s*')  # (入参原生)/(入参缺失)/(固定)正北 等元标注
_FW_FALLBACK = ('方位以迁移宫与四化禄忌取势，宜避忌方、就禄方，'
                '故仅作借势参考而非定局。')
# 空解析段兜底：16 字段付费输出不允许缺段；用中性句保证结构完整，不断言任何排盘事实
_EMPTY_PARSE_FALLBACK = {
    '事业解析': '事业走向依本宫星曜与四化取势，宜扬长避短稳步推进，故以守正为本。',
    '健康解析': '养护重点依疾厄宫星曜与本宫四化取势，宜规律作息、择要调养，故重在预防。',
    '婚姻解析': '相处节奏依夫妻宫星曜与本宫四化取势，宜坦诚沟通互为支撑，故以和为要。',
    '命格总览': '格局取势依命宫星曜与四化安顿，宜扬长补短顺势而为，故以立身为本。',
    '当前十年大运解析': '此步大运依宫位星曜与四化取势，宜把握阶段重点，故以稳进为宜。',
    '财运解析': '来财节奏依财帛宫星曜与四化取势，宜量入为出、稳健经营，故以守财为本。',
}


def normalize_aliases(fixed, obj):
    """把别名解析段的值回填到空的标准段，返回回填字段名列表。
    仅当标准段为空且别名段非空时才回填，不覆盖模型正常输出。"""
    filled = []
    for alias, std in _FIELD_ALIASES.items():
        av = obj.get(alias, '')
        if not isinstance(av, str) or not av.strip():
            continue
        if not str(fixed.get(std, '')).strip():
            fixed[std] = av
            filled.append('%s→%s' % (alias, std))
    return filled


def fix_causal(fixed):
    """对非空解析段兜底补因果连接词，返回修正段列表。
    - 已含连接词：不动；
    - 空段：不臆造内容，保持原样（避免污染结构）；
    - 仅元标注或裸文本：先剥元标注，再补中性因果短语（不编造排盘事实）。"""
    fixed_fields = []
    for field in PARSE_FIELDS:
        v = fixed.get(field, '')
        if not isinstance(v, str):
            v = str(v) if v is not None else ''
        if not v.strip():
            # 空段兜底：16 字段付费输出不允许缺段。别名归一已先尝试回填真实内容；
            # 仍为空则按字段用中性句占位（不断言排盘事实），保证结构完整。
            fb = _FW_FALLBACK if field == '适合方位' else _EMPTY_PARSE_FALLBACK.get(field)
            if fb:
                fixed[field] = fb
                fixed_fields.append(field)
            continue
        if any(m in v for m in _CAUSAL_MARKERS):
            continue
        core = _META_FW_PAT.sub('', v).strip()
        if field == '适合方位' and not core:
            # 入参无此字段，模型幻觉出纯元标注"(入参缺失)"：用保守兜底句
            fixed[field] = _FW_FALLBACK
            fixed_fields.append(field)
            continue
        if not core:
            continue  # 其他段剥完元标注为空，不臆造
        # 保留原文语义，仅追加中性因果短语，不改排盘事实、不改分数
        nv = core.rstrip('。；; ') + _NEUTRAL_CAUSAL
        if nv != fixed.get(field):
            fixed[field] = nv
            fixed_fields.append(field)
    return fixed_fields


def strip_banned(text):
    """清除书名/作者名。返回 (清洗后文本, 是否命中过)。"""
    s = str(text or '')
    hit = any(w in s for w in BANNED_WORDS)
    if not hit:
        return s, False
    for rx, rep in _BANNED_RES:
        s = rx.sub(rep, s)
    # 逐句兜底：仍含禁用词的句子整句丢弃
    if any(w in s for w in BANNED_WORDS):
        parts = re.split(r'(?<=[。；！？])', s)
        s = ''.join(p for p in parts if not any(w in p for w in BANNED_WORDS))
    # 清洗后仍残留或整段被清空 → 用保守兜底句
    if any(w in s for w in BANNED_WORDS) or len(s.strip()) < 12:
        s = FALLBACK_DIRECTION
    return s, True


def repair(raw, base, scores=None):
    """返回 (修复后JSON文本, 修复后对象, 修复说明列表)。解析失败时原样返回。

    scores 可选：传入权威分数 dict 时，把 5 个分数字段 + 各解析段末尾的"评 X 分"
    统一回填为权威值（模型漏写/写错分数时兜底）。不传则保持既有行为不变。
    """
    s = str(raw or '').strip()
    if '}' in s:
        s = s[:s.rfind('}') + 1]
    # 解码重复循环修复：字段值闭合引号后若紧跟非 JSON 分隔符的文本，
    # 说明模型重复生成了一段正文（未转义引号会破坏 JSON）。
    # 删掉"评 X 分。"闭合引号后的重复段，保留到下一个合法 JSON 分隔符。
    # 关键：负向前瞻 (?!\s*[,}\]]) 确保只在引号后不是合法 JSON 分隔符时才删，
    # 否则会误删正常字段间的 '评 X 分。","下一字段' 结构。
    s = re.sub(r'(评\s*[\d.]+\s*分。)"(?!\s*[,}\]]).*?("[,}\]])', r'\1\2', s, flags=re.DOTALL)
    tail_patched = False
    try:
        obj = json.loads(s)
    except Exception:
        # 末尾截断兜底：模型偶发在最后字段值闭合引号后提前停止（done_reason=stop），
        # 只缺对象闭合符 '}'。仅当末尾是闭合引号、且补 '}' 后能解析出 dict 时才采用，
        # 避免把破损正文硬解析成错结构。
        if s.endswith('"'):
            try:
                cand = json.loads(s + '}')
                if isinstance(cand, dict) and len(cand) >= 8:
                    obj = cand
                    tail_patched = True
                else:
                    return raw, None, ['JSON解析失败，跳过确定性收口']
            except Exception:
                return raw, None, ['JSON解析失败，跳过确定性收口']
        else:
            return raw, None, ['JSON解析失败，跳过确定性收口']
    if not isinstance(obj, dict):
        return raw, None, ['输出非JSON对象，跳过确定性收口']

    fixed = {}
    for k in FIELD_ORDER:
        v = obj.get(k, '')
        fixed[k] = v if isinstance(v, str) else str(v)

    notes = []
    if tail_patched:
        notes.append('JSON末尾闭合符补齐')
    # 别名解析段归一：模型偶发用 疾厄解析/夫妻解析 等别名，先回填到空标准段
    alias_filled = normalize_aliases(fixed, obj)
    if alias_filled:
        notes.append('别名段归一: %s' % alias_filled)
    # 禁用词硬兜底：任何字段命中书名/作者名，一律在输出前清掉
    banned_hits = []
    for k in FIELD_ORDER:
        cleaned, hit = strip_banned(fixed[k])
        if hit:
            banned_hits.append(k)
            fixed[k] = cleaned
    if banned_hits:
        notes.append('清除禁用词: %s' % banned_hits)

    extra = [k for k in obj.keys() if k not in FIELD_ORDER]
    if extra:
        notes.append('删除未知字段: %s' % extra)
    if list(obj.keys()) != FIELD_ORDER:
        notes.append('字段顺序已重排至16字段规范')

    for k in BASE_FIELDS:
        truth = base.get(k, '')
        if not truth:
            # 真值缺失时绝不清空模型输出（上游映射错误不应变成"空字段"）
            continue
        if fixed.get(k) != truth:
            notes.append('%s: %s -> %s' % (k, fixed.get(k), truth))
            fixed[k] = truth

    # 分数权威回填（可选）：分数字段 + 解析段末尾"评 X 分"统一为权威值
    if scores:
        score_map = {'事业解析': '事业分数', '健康解析': '健康分数', '婚姻解析': '婚姻分数',
                     '财运解析': '财运分数', '当前十年大运解析': '当前十年大运分数'}
        changed = []
        for field, sk in score_map.items():
            sc = scores.get(sk)
            if not sc:
                continue
            if fixed.get(sk) != sc:
                fixed[sk] = sc
                changed.append(sk)
            # 解析段末尾分数句同步（有分数句才改，不凭空补句）
            if re.search(r'评\s*[\d.]+\s*分', fixed.get(field, '')):
                newv = re.sub(r'评\s*[\d.]+\s*分', '评 %s 分' % sc, fixed[field])
                if newv != fixed[field]:
                    fixed[field] = newv
                    changed.append(field)
        fw = scores.get('_适合方位分数')
        if fw and re.search(r'评\s*[\d.]+\s*分', fixed.get('适合方位', '')):
            newv = re.sub(r'评\s*[\d.]+\s*分', '评 %s 分' % fw, fixed['适合方位'])
            if newv != fixed['适合方位']:
                fixed['适合方位'] = newv
                changed.append('适合方位')
        if changed:
            notes.append('分数权威回填: %s' % changed)

    # 时辰/经络事实回填：纠正训练数据错误示范导致的"X时Y经"错配
    sc_n, sc_detail = fix_shichen(fixed, base)
    if sc_n:
        notes.append('时辰经络回填: %d处(%s)' % (sc_n, ', '.join(sc_detail)))

    # 语义净化：删纯套句 + 去跨段重复事实句（只删不生成，不碰末句/因果词/时辰真值）
    # 放在分数回填、时辰回填之后，因果兜底之前：删句后若某段缺因果词由 fix_causal 兜底。
    prose_fields, prose_deleted = refine_prose(fixed, obj)
    if prose_fields:
        notes.append('语义净化删套句/重复: %d处(%s)' % (prose_deleted, ', '.join(prose_fields)))

    # 因果连接词兜底（放在分数回填后，避免改动权威末句"评 X 分"）
    causal_fields = fix_causal(fixed)
    if causal_fields:
        notes.append('因果连接词兜底: %s' % causal_fields)

    return json.dumps(fixed, ensure_ascii=False), fixed, notes
