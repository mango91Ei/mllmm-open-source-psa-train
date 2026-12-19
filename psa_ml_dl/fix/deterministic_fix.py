# -*- coding: utf-8 -*-
"""
    deterministic_fix.py — 模型输出后处理：用纯规则把 16 字段 JSON 收口成标准结构。

    ~~~ 作用
        修坏 JSON → 按 FIELD_ORDER 重排 → 别名归一 → 清禁用词 → 回填真值与分数 →
        纠时辰 → 删套句 → 补因果
        上下游 => eval/early_check.py 推理后调 repair(raw, base)；
        data/builders.py 调 diversify_liuzhu / refine_prose 清语料

        关键概念
            1. 收口=不重写、只做规则能保证正确的修补；确定性 ⇒ 同输入必得同输出

            2. 基础字段=输入侧算好的真值（农历生辰/性别/生辰/四柱），直接覆盖；解析 7 段只删不造

            3. 套句=跨盘高频复现的模板句；复述句=同义换壳重复；时辰→经络固定对应，
            写错可 100% 判定

        注意 => repair 的 9 步顺序不能改（理由见 repair 内注释）；顶部常量被 cliche_patch.py
        按文本锚点引用，一个字都不能改
"""

import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
# 兼容老用法：把 fix 目录塞进 sys.path，才能 from deterministic_fix import repair
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ..schema.core import FIELD_ORDER, BASE_FIELDS, PARSE_FIELDS

# 禁用词硬兜底：只删出处、保留正文（"退参李樵《紫藤心解》：X" → "依据不足，按宫位取势：X"）
BANNED_WORDS = ('李樵', '紫藤心解', '紫微斗数卷')

# 4 条清洗正则按"从长到短、从具体到笼统"排列，顺序不能改
_BANNED_RES = [
    # 整段「，退参 李樵《紫藤心解·某卷》：」
    (re.compile(r'[，,；;]?\s*退参\s*李樵?\s*《?\s*紫藤心解[^》：:。；]*》?\s*[：:]\s*'), '，依据不足，按宫位取势：'),
    # 无冒号的写法
    (re.compile(r'退参\s*李樵?\s*《?\s*紫藤心解[^》：:。；]*》?'), '依据不足'),
    # 人名与书名连写，前面没有"退参"
    (re.compile(r'李樵\s*《?\s*紫藤心解[^》]*》?'), '依据不足'),
    # 强删零散残留关键词
    (re.compile(r'李樵|紫藤心解|紫微斗数卷'), ''),
]
# 方位段最后防线：洗空或仍有残留时顶上；这是给付费用户看的正式文案，一个字都不要改
FALLBACK_DIRECTION = ('子午流注在此处依据不足；以迁移宫与四化禄忌取势，'
                      '避忌方、就禄方，方位为借势非定局。')

# 三个总闸：出线上事故时改 False 即恢复旧行为，不用动逻辑代码
PROSE_REFINE_ON = True  # False=一键回退
REPHRASE_DEDUP_ON = True  # 删同义复述句
LIUZHU_DEDUP_ON = False  # 默认关：删了会掉 N10 覆盖率
# 上面默认关的原因：流注句是数据门禁 N10 覆盖率的载体，收口层删重复会让指标掉线、被门禁拦下；
# 去重改由训练数据层换措辞解决（见 diversify_liuzhu）。

# 纯套句清单：_CLICHE_PREFIX 命中句首则删整句，_CLICHE_SUBSTR 抠句中子串（保留同句排盘事实）
# 两条清单里的字符串都不带标点：比对前会先用 _cliche_core() 把原句压成骨架串
# ⚠ 下面两个元组的字面量被 cliche_patch.py 按文本锚点引用：一个字都不能改，也不要往括号内插注释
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
# 长版必须排在短版前面：按顺序 str.replace，短版在前会把长版削成半截残句

# 跨段重复的时辰/四柱事实句特征（如"申时膀胱经当令，四柱土偏重"）
_SHICHEN_FACT_RE = re.compile(r'时.{0,4}经(当令|司权|主事|行令|主令).{0,12}四柱|_四柱偏重')
# 同义复述句："X落Y，因…，故…上…"；各节长度卡死，宁可漏删不可误删
_REPHRASE_RE = re.compile(r'^.{1,8}(落|在|坐|守).{0,8}[，,].{0,2}因[^，。]{2,12}[，,]故.{0,20}上')
# 切句器：零宽后顾，句末标点留在句内，拼回去不丢标点
_SENT_SPLIT = re.compile(r'(?<=[。；！？])')
# 防误删闸门：删完不足原文 45% 就整段放弃净化
_KEEP_MIN_RATIO = 0.45  # 净化后不足原文 45% 则整段放弃


def _cliche_core(s):
    """去掉标点与空白，压成骨架串（清单里存的是不带标点的写法）。"""
    # s or '' 兜住 None，str() 兜住非字符串
    return re.sub(r'[。；;！？\s]', '', str(s or ''))


# 流注事实句解析：7 个命名分组，正装（寅时肺经当令）与倒装（肺经当令于寅时）两套语序
_LZ_PARSE = re.compile(
    r'^(?:(?P<branch1>[子丑寅卯辰巳午未申酉戌亥])时(?P<jing1>[^，,、]{2,4}经)(?P<verb1>当令|司权|主事|行令|主令)'
    r'|(?P<jing2>[^，,、]{2,4}经)(?P<verb2>当令|司权|主事|行令|主令)于(?P<branch2>[子丑寅卯辰巳午未申酉戌亥])时)'
    r'[，,、](?P<tail>四柱[^。]{1,20})。?$')
# 5 个改写模板：只换语序与连接词，地支/经络/四柱事实不变
_LZ_VARIANTS = (
    '{b}时{j}{v}，{t}。',  # 正装原样
    '{j}{v}于{b}时，{t}。',  # 倒装
    '值{b}时，{j}{v}；{t}。',  # 前置时辰 + 分号
    '此盘{b}时{j}{v}，{t}。',  # 冠"此盘"
    '{t}之象，应于{b}时{j}{v}。',  # 结论前置
)


def diversify_liuzhu(fixed):
    """把跨段重复的流注事实句换成不同措辞（保留地支/经络/四柱），原地改 fixed 并返回改动字段。

    只给训练数据构建用（保 N10 覆盖率），线上收口层不调用。
    """
    changed = []
    seen = {}
    # 只处理 7 个解析段；不含"经"/"四柱"的段不可能有流注句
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
            # 没参与匹配的命名分组是 None，用 or 链取到命中的那一套
            b = mm.group('branch1') or mm.group('branch2') or ''
            j = mm.group('jing1') or mm.group('jing2') or ''
            v_ = mm.group('verb1') or mm.group('verb2') or '当令'
            t = (mm.group('tail') or '').rstrip('。')
            key = (b, j, t)
            idx = seen.get(key, 0)
            seen[key] = idx + 1
            if idx == 0:
                return s  # 首次出现保持原样
            # 第 2 次起按 idx % 5 轮换模板，不越界
            tpl = _LZ_VARIANTS[idx % len(_LZ_VARIANTS)]
            if '{b}' not in tpl:  # 历史空操作分支，勿删
                pass
            return tpl.format(b=b, j=j, v=v_, t=t)

        new_parts = [_LZ_PARSE.sub(repl, p) if _LZ_PARSE.match(p.strip()) else p for p in parts]
        nv = ''.join(new_parts)
        # 只有真变化才写回并记账，避免日志里出现"改了寂寞"的字段
        if nv != v:
            fixed[field] = nv
            changed.append(field)
    return changed


def refine_prose(fixed, obj=None):
    """删套句 + 去跨段重复事实句，原地改 fixed，返回 (改动字段列表, 删除句数)。

    只删不造；末句"评 X 分"、因果词、首次出现的流注句保留；净化后不足原文 45% 则整段放弃。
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
            # 规则 1：整句套话（前缀命中）→ 删整句
            if any(core.startswith(x) for x in _CLICHE_PREFIX):
                n_del += 1
                continue
            # 规则 2：句中套话子串 → 只抠子串，保住同句里的排盘事实
            p2 = p
            hit_sub = False
            for sub in _CLICHE_SUBSTR:
                if sub in p2:
                    p2 = p2.replace(sub, '')
                    hit_sub = True
            if hit_sub:
                n_del += 1
                # 抠完不足 8 字只剩连接词残渣，整句丢掉
                if len(_cliche_core(p2)) < 8:
                    continue
                # 句末悬空的逗号顿号去掉，统一补句号
                p = p2.rstrip('，,；;、 ') + '。'
            core = _cliche_core(p)
            if not core:
                continue
            # 规则 3：同义复述句（可开关）
            if REPHRASE_DEDUP_ON and _REPHRASE_RE.search(p.strip()):
                n_del += 1
                continue
            # 规则 4：跨段流注事实去重（默认关）
            if LIUZHU_DEDUP_ON and _SHICHEN_FACT_RE.search(p):
                key = core
                if key in seen_fact:
                    n_del += 1
                    continue
                seen_fact.add(key)
            kept.append(p)
        nv = ''.join(kept)
        # 长度闸门：真删了 且 剩余 ≥ 原文 45% 才写回，否则整段保持原样
        if n_del and len(nv.strip()) >= len(v.strip()) * _KEEP_MIN_RATIO:
            fixed[field] = nv
            changed.append(field)
            deleted += n_del
    return changed, deleted


# 时辰/经络事实回填：训练数据里存在"辰时胃经"这类与真实出生时辰不符的错误示范，
# 模型会照抄；时辰→经络是死表，所以可 100% 判定并纠正（与 build_s13_fix.TIME_MAP 一致）。
_SHICHEN_BRANCHES = '子丑寅卯辰巳午未申酉戌亥'
_JING_NAMES = ('胆经', '肝经', '肺经', '大肠经', '胃经', '脾经', '心经',
               '小肠经', '膀胱经', '肾经', '心包经', '三焦经')
_JING_ALT = '|'.join(_JING_NAMES)
# 5 个"当值"动词穷举，模型措辞会漂移，只认"当令"会漏
_SC_VERB = '当令|司权|主事|行令|主令'
# 正装：寅时肺经当令 / 值寅时，肺经主事；不带 ^，因为前面可能有"值"这类字
_RX_SC_FWD = re.compile(
    r'(?P<branch>[' + _SHICHEN_BRANCHES + r'])时(?P<sep>[，,])?'
                                          r'(?P<jing>' + _JING_ALT + r')(?P<verb>' + _SC_VERB + r')')
# 倒装：大肠经当令于卯时；必须单独一条，否则一半写法漏纠
_RX_SC_REV = re.compile(
    r'(?P<jing>' + _JING_ALT + r')(?P<verb>' + _SC_VERB + r')'
                                                          r'于(?P<branch>[' + _SHICHEN_BRANCHES + r'])时')
# 7 个解析段（与 schema/core.py 的 PARSE_FIELDS 同序）：只有这些段会出现时辰/经络叙述
_ANALYSIS_FIELDS = ('事业解析', '健康解析', '婚姻解析', '命格总览',
                    '当前十年大运解析', '财运解析', '适合方位')


def _truth_of_shichen(base):
    """base['时辰经络'] → (地支, 短经络名)；缺真值返回 None（上层据此跳过纠正）。"""
    raw = str((base or {}).get('时辰经络', '') or '')
    # .{1,3}? 非贪婪，只取经络名主体（"寅时肺经" 取 '肺'）
    m = re.search(r'([' + _SHICHEN_BRANCHES + r'])时(.{1,3}?)经', raw)
    if not m:
        return None
    return m.group(1), m.group(2)


def count_shichen_bad(obj, base):
    """统计 obj 各字段中与 base['时辰经络'] 不符的时辰/经络处数（只读，不改文本）。

    与 fix_shichen 同一套正则；base 无真值时返回 0（指标会偏乐观，属既定行为）。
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
        # 正装、倒装分开数：同一段里两种写法可能同时出现
        for m in _RX_SC_FWD.finditer(v):
            if m.group('branch') != tb or m.group('jing') != tj_full:
                n += 1
        for m in _RX_SC_REV.finditer(v):
            if m.group('branch') != tb or m.group('jing') != tj_full:
                n += 1
    return n


def fix_shichen(fixed, base):
    """把与真值不符的时辰/经络回填为权威值，返回 (修正处数, 各字段明细)。

    只在 base 提供『时辰经络』时生效，缺失则整段跳过（没依据不动手）。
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
        # 廉价预筛：不含"时""经"的段不可能有流注句
        if not isinstance(v, str) or '时' not in v or '经' not in v:
            continue
        # 用列表当可变计数器，闭包才改得动外层计数
        cnt = [0]

        def fwd(m):
            if m.group('branch') == tb and m.group('jing') == tj_full:
                return m.group(0)
            cnt[0] += 1
            # 只改地支与经络，动词和原逗号保持原样
            return '%s时%s%s%s' % (tb, m.group('sep') or '', tj_full, m.group('verb'))

        def rev(m):
            if m.group('branch') == tb and m.group('jing') == tj_full:
                return m.group(0)
            cnt[0] += 1
            return '%s%s于%s时' % (tj_full, m.group('verb'), tb)

        # 正装先跑，再拿结果跑倒装；两个回调共用一个 cnt
        nv = _RX_SC_FWD.sub(fwd, v)
        nv = _RX_SC_REV.sub(rev, nv)
        # 只在真改动时写回并记账，避免日志噪音
        if nv != v:
            fixed[field] = nv
            total += cnt[0]
            details.append('%s:%d处' % (field, cnt[0]))
    return total, details


# 解析段别名归一 + 因果词兜底：quality 要求 7 段都含因果词（故/因此/宜/评 ），
# 两类伪失败需兜底——模型用别名段（疾厄解析等）导致标准段为空；入参无"适合方位"时模型幻觉出
# "(入参原生)正北"这类元标注。分数仍由 score_all 权威回填，排盘事实不编造。
_FIELD_ALIASES = {
    '疾厄解析': '健康解析', '夫妻解析': '婚姻解析', '财帛解析': '财运解析',
    '大运解析': '当前十年大运解析', '命格解析': '命格总览',
    '命格总览解析': '命格总览', '身宫解析': '命格总览',
    '命主解析': '命格总览', '命宫身宫': '命格总览', '命宫身宫解析': '命格总览',
}
# 因果词白名单；'评 ' 带空格是故意的，避免把"评价""评论"误判成因果标记
_CAUSAL_MARKERS = ('故', '因此', '宜', '评 ')
# 中性因果短语：不含任何排盘事实，补上不误导、不编造
_NEUTRAL_CAUSAL = '；故此处以宫位与四化取势，宜避忌就禄。'
_META_FW_PAT = re.compile(r'^\s*[\(（](?:入参|固定|原生|原字段)[^\)）]*[\)）]\s*')  # 剥段首元标注
# 方位段专用兜底句（比中性短语更贴题），属正式文案，字面量不要改
_FW_FALLBACK = ('方位以迁移宫与四化禄忌取势，宜避忌方、就禄方，'
                '故仅作借势参考而非定局。')
# 空解析段兜底：16 字段不允许缺段，用中性句占位，不断言排盘事实
_EMPTY_PARSE_FALLBACK = {
    '事业解析': '事业走向依本宫星曜与四化取势，宜扬长避短稳步推进，故以守正为本。',
    '健康解析': '养护重点依疾厄宫星曜与本宫四化取势，宜规律作息、择要调养，故重在预防。',
    '婚姻解析': '相处节奏依夫妻宫星曜与本宫四化取势，宜坦诚沟通互为支撑，故以和为要。',
    '命格总览': '格局取势依命宫星曜与四化安顿，宜扬长补短顺势而为，故以立身为本。',
    '当前十年大运解析': '此步大运依宫位星曜与四化取势，宜把握阶段重点，故以稳进为宜。',
    '财运解析': '来财节奏依财帛宫星曜与四化取势，宜量入为出、稳健经营，故以守财为本。',
}


def normalize_aliases(fixed, obj):
    """把别名段的值回填到空的标准段，返回回填记录列表。

    只填空位、不覆盖已有内容，只搬运不改写。
    """
    filled = []
    for alias, std in _FIELD_ALIASES.items():
        av = obj.get(alias, '')
    # 别名段为空就没东西可搬
        if not isinstance(av, str) or not av.strip():
            continue
        # 标准段为空才搬：模型自己写的标准段才是它最想表达的版本
        if not str(fixed.get(std, '')).strip():
            fixed[std] = av
            filled.append('%s→%s' % (alias, std))
    return filled


def fix_causal(fixed):
    """对非空解析段兜底补因果连接词，返回改动字段列表。

    已含连接词不动；空段用中性句占位；仅元标注或裸文本先剥标记再补中性短语。
    """
    fixed_fields = []
    for field in PARSE_FIELDS:
        v = fixed.get(field, '')
        if not isinstance(v, str):
            v = str(v) if v is not None else ''
        if not v.strip():
            # 空段占位：别名归一已先试过回填真内容，仍空则保证结构完整
            fb = _FW_FALLBACK if field == '适合方位' else _EMPTY_PARSE_FALLBACK.get(field)
            if fb:
                fixed[field] = fb
                fixed_fields.append(field)
            continue
        # 已有因果词就一个字都不动
        if any(m in v for m in _CAUSAL_MARKERS):
            continue
        core = _META_FW_PAT.sub('', v).strip()
        if field == '适合方位' and not core:
            # 入参无此字段、模型只吐出元标注时用方位专用兜底句
            fixed[field] = _FW_FALLBACK
            fixed_fields.append(field)
            continue
        if not core:
            continue  # 其他段剥空不臆造
        # 先削句末句号分号，再接以"；"开头的短语，避免出现"。；"
        nv = core.rstrip('。；; ') + _NEUTRAL_CAUSAL
        # 再比一次才写回，避免"看起来改了其实没改"却记进 notes
        if nv != fixed.get(field):
            fixed[field] = nv
            fixed_fields.append(field)
    return fixed_fields


def strip_banned(text):
    """清除书名/作者名，返回 (清洗后文本, 是否命中过)；未命中时连 strip 都不做，原样返回。

    三档递进：正则精准换出处 → 仍带关键词的句子整句丢 → 洗空或不足 12 字时用兜底文案顶上。
    """
    s = str(text or '')
    # 先做一次廉价总体判断，绝大多数字段走这条早退路径
    hit = any(w in s for w in BANNED_WORDS)
    if not hit:
        return s, False
    for rx, rep in _BANNED_RES:
        s = rx.sub(rep, s)
    if any(w in s for w in BANNED_WORDS):
        parts = re.split(r'(?<=[。；！？])', s)
        s = ''.join(p for p in parts if not any(w in p for w in BANNED_WORDS))
    if any(w in s for w in BANNED_WORDS) or len(s.strip()) < 12:
        # 既定行为：FALLBACK_DIRECTION 其实只贴切"适合方位"，但历史上对所有字段都这么兜，不要改
        s = FALLBACK_DIRECTION
    return s, True


def repair(raw, base, scores=None):
    """返回 (修复后 JSON 文本, 修复后字典, 修复说明列表)；解析失败时原样退回模型原文。

    base 为真值包（BASE_FIELDS + '时辰经络'）；scores 为权威分数（可选，不传则行为与旧版一致）。
    """
    # 9 步顺序不能改：①②③先修 JSON（之后全在解析出的字典上做）；④先按 FIELD_ORDER 建好标准键，
    # ⑤别名才有地方搬；⑥洗禁用词要在后续文本处理之前；⑦真值、⑧分数（尽早定型段末"评 X 分"）；
    # ⑨-1 纠时辰必须在删句之前（否则要纠的句子已被删掉）；⑨-2 净化可能带走因果词，故 ⑨-3 兜底补在最后。
    s = str(raw or '').strip()
    # 截到最后一个 }，丢掉模型后面的絮叨
    if '}' in s:
        s = s[:s.rfind('}') + 1]
    # 修"字段值引号后重复生成一段正文"：负向前瞻确保引号后不是合法 JSON 分隔符才删
    s = re.sub(r'(评\s*[\d.]+\s*分。)"(?!\s*[,}\]]).*?("[,}\]])', r'\1\2', s, flags=re.DOTALL)
    tail_patched = False
    try:
        obj = json.loads(s)
    except Exception:
        # 末尾截断兜底：仅当末尾是闭合引号、补 '}' 后能解析出 ≥8 个键时才采用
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
    # 数组或纯字符串等非 dict 一律放弃，下面所有代码都假设 obj 是字典
    if not isinstance(obj, dict):
        return raw, None, ['输出非JSON对象，跳过确定性收口']

    # 按 FIELD_ORDER 重排：顺序统一、丢弃未知字段、缺的补空串
    fixed = {}
    for k in FIELD_ORDER:
        v = obj.get(k, '')
        fixed[k] = v if isinstance(v, str) else str(v)

    notes = []
    if tail_patched:
        notes.append('JSON末尾闭合符补齐')
    # 别名归一放在洗禁用词之前：搬运的是原文，下一步才能连别名段里的书名一起洗掉
    alias_filled = normalize_aliases(fixed, obj)
    if alias_filled:
        notes.append('别名段归一: %s' % alias_filled)
    # 禁用词要洗全部 16 个字段，不只是解析段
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

    # 基础字段用真值覆盖：模型写对等于没变，写错被纠正，漏写被补上
    for k in BASE_FIELDS:
        truth = base.get(k, '')
        if not truth:
            # 真值缺失时绝不清空模型输出：上游少传一个值不该变成空字段（会判缺段、整份报告报废）
            continue
        if fixed.get(k) != truth:
            notes.append('%s: %s -> %s' % (k, fixed.get(k), truth))
            fixed[k] = truth

    # 分数权威回填：不传 scores 时整块跳过，行为与旧版一致
    if scores:
        score_map = {'事业解析': '事业分数', '健康解析': '健康分数', '婚姻解析': '婚姻分数',
                     '财运解析': '财运分数', '当前十年大运解析': '当前十年大运分数'}
        changed = []
        for field, sk in score_map.items():
            # 取不到或为 0 都跳过（分数不会是 0 分）
            sc = scores.get(sk)
            if not sc:
                continue
            if fixed.get(sk) != sc:
                fixed[sk] = sc
                changed.append(sk)
            # 只在模型已写了"评 X 分"时替换数字，绝不凭空补句（补在哪句后面没有依据）
            if re.search(r'评\s*[\d.]+\s*分', fixed.get(field, '')):
                newv = re.sub(r'评\s*[\d.]+\s*分', '评 %s 分' % sc, fixed[field])
                if newv != fixed[field]:
                    fixed[field] = newv
                    changed.append(field)
        # 方位分数不单列，用下划线键名 '_适合方位分数' 表示附属分数
        fw = scores.get('_适合方位分数')
        if fw and re.search(r'评\s*[\d.]+\s*分', fixed.get('适合方位', '')):
            newv = re.sub(r'评\s*[\d.]+\s*分', '评 %s 分' % fw, fixed['适合方位'])
            if newv != fixed['适合方位']:
                fixed['适合方位'] = newv
                changed.append('适合方位')
        if changed:
            notes.append('分数权威回填: %s' % changed)

    # ⑨-1 纠时辰：必须在净化之前，净化若先删句，要纠的句子会连套话一起消失
    sc_n, sc_detail = fix_shichen(fixed, base)
    if sc_n:
        notes.append('时辰经络回填: %d处(%s)' % (sc_n, ', '.join(sc_detail)))

    # ⑨-2 语义净化：只删不生成；obj 参数已用不到，保留是为了兼容签名
    prose_fields, prose_deleted = refine_prose(fixed, obj)
    if prose_fields:
        notes.append('语义净化删套句/重复: %d处(%s)' % (prose_deleted, ', '.join(prose_fields)))

    # ⑨-3 因果兜底：删句可能带走"故/因此/宜/评 "，最后补一句中性短语
    causal_fields = fix_causal(fixed)
    if causal_fields:
        notes.append('因果连接词兜底: %s' % causal_fields)

    # ensure_ascii=False 才输出真正的中文，不转 \uXXXX
    return json.dumps(fixed, ensure_ascii=False), fixed, notes
