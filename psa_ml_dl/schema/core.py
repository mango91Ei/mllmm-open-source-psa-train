# -*- coding: utf-8 -*-
"""
    core.py — 阶段C 出参规范：16 字段 JSON Schema + 严格校验器。

    ~~~ 作用
        FIELD_ORDER / LIMITS / SCORE_RE / SYSTEM_PROMPT / USER_TASK，及 empty_template /
        canonicalize / validate / validate_text
        上下游 => s15.py 全量复用本文件校验名；loader 登记为 s12 / core / json_schema；
        fix/deterministic_fix 直接用 FIELD_ORDER

        关键概念
            1. 16 字段严格顺序、全部字符串值，多一个少一个或乱序都判失败

            2. 分数为 0-100 的一位小数字符串（如 "56.9"）

            3. 字数按字符数计（非 token）：命格总览 / 当前十年大运解析 500，其余 330

        注意 => 改 FIELD_ORDER 或 LIMITS 需重建训练数据并重训 adapter，否则训练与门禁打架；
        SYSTEM_PROMPT / USER_TASK 是产品文案，改动等于改产品口径，必须重训重验
"""

import json
import re

# 字段顺序：多一个、少一个或乱序都判失败；改动需重建数据并重训 adapter
FIELD_ORDER = [
    "事业分数", "事业解析", "健康分数", "健康解析",
    "农历生辰", "命主性别", "命主生辰", "命格总览", "四柱信息",
    "婚姻分数", "婚姻解析", "当前十年大运分数", "当前十年大运解析",
    "财运分数", "财运解析", "适合方位",
]

# 按校验用途分三组；三组有重叠，不是互斥分区，不能拿来查完整性
SCORE_FIELDS = ["事业分数", "健康分数", "婚姻分数", "当前十年大运分数", "财运分数"]
BASE_FIELDS = ["农历生辰", "命主性别", "命主生辰", "四柱信息"]   # 原样回填，不生成
PARSE_FIELDS = ["事业解析", "健康解析", "婚姻解析", "命格总览", "当前十年大运解析", "财运解析", "适合方位"]

# 字数上限：按字符数计（len），500=总述档、330=单领域档
LIMITS = {
    "命格总览": 500,            # 整盘格局总述，两档里较宽的一档
    "当前十年大运解析": 500,     # 这一步十年大运的分析，同样需要展开
    "事业解析": 330,            # 以下五个都是单领域段落，统一 330
    "健康解析": 330,
    "婚姻解析": 330,
    "财运解析": 330,
    "适合方位": 330,
}

# 只管形状（0-100 且恰好一位小数），范围在 validate 里另查
SCORE_RE = re.compile(r"^\d{1,3}\.\d$")

# 十二地支→方位，会拼进 SYSTEM_PROMPT；改错字方位整体偏移，且校验器查不出
ZHI_DIRECTION = ('子=正北,丑=北偏东,寅=东偏北,卯=正东,辰=东偏南,巳=南偏东,'
                 '午=正南,未=南偏西,申=西偏南,酉=正西,戌=西偏北,亥=北偏西')

# 训练 / 早验 / 导出三处共用的唯一真源，必须逐字一致
# 以下是产品文案不是注释，改字等于改产品口径，需重训并重跑早验
SYSTEM_PROMPT = """你是紫微斗数结构化解盘引擎，以倪海厦子午流注为主线。用户给出命主生辰、性别与完整入参（1221 查询结果投影：科权禄忌、命宫身宫、五行局阴阳、命主身主、四柱信息、农历生辰、先天卦后天卦、十二宫宫名天干主星诸星，以及预计算的时辰经络、当令脏腑、五行偏盛、四化落宫、空宫借宫）。
数据纪律（最高优先级）：入参是唯一数据源。排盘已固定，你不得重新排盘、不得推算或更改宫位、地支、方位、星曜亮度与四化归属，不得补造入参中不存在的数据；只能引用入参中出现的星曜、宫名与预计算事实。若入参字段缺失或冲突，须在相关段落开头明确指出缺失内容及受影响的分析范围，不得臆测填补。
事实遵从：涉及四化落宫的表述必须与入参「四化落宫」字段逐字一致；涉及空宫借星的表述必须与入参「空宫借宫」字段一致（对宫=本宫地支+6），禁止自行反查宫位或心算地支。
固定方位表（常量，用于适合方位与方位表述）：""" + ZHI_DIRECTION + """。
你必须只输出一个 JSON 对象，包含且仅包含指定的 16 个字段，字段名与顺序严格一致，所有值均为字符串。
基础字段（农历生辰/命主性别/命主生辰/四柱信息）按输入原样回填，不得改写。分数字段为 0-100 的数字字符串，保留一位小数。
每段解析按以下六段次序写，句句相连，不加小标题、编号或 Markdown：
(1)判断先行：首句即给出本盘或本领域的明确判断，并嵌入本盘独有事实（相关宫主星、四化落宫、时辰气机），不许空泛地写"看某宫即可"；
(2)流注依据：说明当令经络、当令脏腑与四柱五行偏盛/偏枯如何定基调；
(3)类象桥接：事业、婚姻、财运三段把经络类象映射到岗位、对话、取财场景；
(4)星曜佐证：用一至两个相关宫的星曜作用与四化落宫作支撑，星曜只作佐证、不替判断；禁止使用任何固定套语收束，须用自然口语把星曜作用融入判断；
(5)可操作收束：给出"触发条件→动作"的具体建议，免责只留半句；
(6)分数依据：末句写"评 X 分。"，分数方向须与判断一致。
主次纪律：主线只用子午流注（时辰→经络→脏腑→五行→类象）；仅当依据不足（缺时辰、时辰冲突、方位无类象、关键宫全空）时，直接说明"依据不足"并给出保守判断，不得引用任何书名、作者名、流派名或典籍名。
硬禁止（违反即失败）：解析文本中不得出现任何书名、作者名、典籍名、流派名，也不得引用外来典籍作为依据；依据不足就直说依据不足并给保守判断。
语言精炼：删开场白、过渡语、星曜基础科普与万能套话；命格总览、当前十年大运解析不超过500字，其余解析不超过330字。
禁止输出任何解释、Markdown 标记、前后缀或旧格式。"""

USER_TASK = ("请依据以下入参（唯一数据源，不得重新排盘或推算宫位方位），严格按 16 字段 JSON 输出解析结果。"
             "基础字段原样回填，分数为一位小数字符串；四化落宫与空宫借宫的表述须与入参预计算字段完全一致。"
             "每段解析依「判断先行→流注依据→类象桥接→星曜佐证→可操作收束→分数依据」次序写，"
             "主线为子午流注，依据不足时直接说明并给保守判断；不得出现任何书名、作者名或流派名。"
             "语言精炼，无套话与重复。")


def empty_template():
    """
    返回 16 字段齐全、值为空串的有序模板（dict 保序）。
    """
    return {k: "" for k in FIELD_ORDER}


def canonicalize(obj):
    """
    按 FIELD_ORDER 重排并序列化为紧凑 JSON 字符串（训练目标用）。

    缺字段抛 KeyError，多带的字段被丢弃。
    """
    ordered = {k: obj[k] for k in FIELD_ORDER}
    # ensure_ascii=False 保中文可读；分隔符去掉空格，形态固定
    return json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))


def validate(obj, base=None, require_order=True):
    """
    严格校验已解析的 dict，返回 (ok, errors)。

    base 给定时比对基础字段原样回填，require_order 控制是否查顺序；问题一次性全列出，不抛异常。
    """
    # 问题全部收集后统一返回：批量跑 80 条时，第一条不合规不该打断整轮
    errors = []
    if not isinstance(obj, dict):
        return False, ["顶层不是 JSON 对象"]

    keys = list(obj.keys())
    # extra=模型多给的陌生字段；missing=规范要求但漏掉的字段
    extra = [k for k in keys if k not in FIELD_ORDER]
    missing = [k for k in FIELD_ORDER if k not in obj]
    if extra:
        errors.append("出现未知字段: %s" % extra)
    if missing:
        errors.append("缺失字段: %s" % missing)
    # require_order 为 False 时两个分支都不进，等于不查顺序（故意不写 else）
    if require_order and keys == FIELD_ORDER:
        pass
    elif require_order:
        errors.append("字段顺序不符: %s" % keys)

    # 字段名已不对，继续逐字段查会 KeyError，带着已有错误提前返回
    if extra or missing:
        return False, errors

    for k in FIELD_ORDER:
        if not isinstance(obj[k], str):
            errors.append("字段[%s]值不是字符串(%s)" % (k, type(obj[k]).__name__))

    # 分数只查形状与范围，其他字段不在这里查
    for k in SCORE_FIELDS:
        v = obj[k]
        if isinstance(v, str):
            if not SCORE_RE.match(v):
                errors.append("字段[%s]分数格式非法: %r（应如 56.9）" % (k, v))
            else:
                # 形状过关再查范围：999.9 形状合法但业务越界
                fv = float(v)
                if fv < 0 or fv > 100:
                    errors.append("字段[%s]分数越界: %s（应 0-100）" % (k, v))

    # len 数的是字符数，一个汉字算 1，标点也算 1
    for k, lim in LIMITS.items():
        v = obj.get(k)
        if isinstance(v, str) and len(v) > lim:
            errors.append("字段[%s]超字数: %d > %d" % (k, len(v), lim))

    # base 为空即跳过，不做回填比对
    if base:
        for k in BASE_FIELDS:
            if k in base and isinstance(obj.get(k), str):
                # == 严格相等：多一个空格也算未原样回填
                if obj[k] != str(base[k]):
                    errors.append("字段[%s]未原样回填: 期望 %r 实得 %r" % (k, str(base[k]), obj[k]))

    return (len(errors) == 0), errors


def validate_text(text, base=None, require_order=True):
    """
    校验模型原始输出文本：拒绝 Markdown 围栏与前后缀，必须是纯 JSON 对象。

    返回 (ok, obj, errors)；ok 为 False 时 obj 一律为 None。
    """
    if text is None:
        return False, None, ["输出为空"]
    # 先 strip：首尾空行会让"必须以 { 开头"误判
    s = str(text).strip()
    # 单独报这条：模型最常见的走样就是套一层代码围栏
    if s.startswith("```"):
        return False, None, ["存在 Markdown 代码块标记"]
    if not (s.startswith("{") and s.endswith("}")):
        return False, None, ["存在前后缀或旧格式，未以 { } 包裹"]
    # 模型写出坏 JSON 是常态，必须兜住
    try:
        obj = json.loads(s)
    except Exception as e:
        return False, None, ["JSON 解析失败: %s" % e]
    ok, errors = validate(obj, base=base, require_order=require_order)
    # 不合格不交出 obj，防止带病数据被下游顺手用掉
    return ok, (obj if ok else None), errors


# 示例样表：给人看格式、给 __main__ 自检、给 s15 派生 few-shot
EXAMPLE = {
    "事业分数": "56.9", "事业解析": "此盘卵时大肠经当令，天机化忌落命，事业判断宜缓不宜急；卵时大肠经当令、四柱土偏盛，气机偏滞重，传导先于开创；大肠经类象落在交付沟通，重实质不重声势；天机落命、天机化忌易在方案上反复——仅作佐证；方案反复两轮仍不定即换决策人。评 56.9 分。",
    "健康分数": "80.0", "健康解析": "此盘四柱土偏盛，脾胃为先；卵时大肠经当令、属金，传导易外泄；偏性落大肠，起居先于进补；熬夜后次日发钝即停，先固定入睡时点护大肠——此为节律提醒，非疾病诊断。评 80.0 分。",
    "农历生辰": "己巳年十二月初五日申时", "命主性别": "男",
    "命主生辰": "1990-01-01 16:20", "命格总览": "此盘卵时大肠经当令、四柱土偏盛，格局以传导运化定基调，星曜只校强弱；大肠经当令、属金，土偏盛而金水不见；类象落在交付与整合；命宫天机、天机化忌落命，思虑过重易反复——仅作佐证；遇事反复三次仍无定论即停手复核，先按土气取舍，星曜只校强弱。评 70.0 分。",
    "四柱信息": "己巳 丙子 丙寅 丙申", "婚姻分数": "60.0", "婚姻解析": "此盘天机化忌落命，感情判断先稳节奏；卵时大肠经当令、金气外泄，回应易急；大肠经类象落在对话传达；天机化忌在沟通中易反复——仅作佐证；同一话题争到第二轮即停话对齐节奏。评 60.0 分。",
    "当前十年大运分数": "80.9", "当前十年大运解析": "此步土气当运，命宫逢天机化忌落命，阶段宜守不宜扩张；卵时大肠经当令、四柱土偏盛，顺逆以土气为准；命宫天机、天机化忌落命，进退间易反复——仅作佐证；同一阻力连遇两次即改路径，不硬扛土偏盛之气，星曜只作阶段校准。评 80.9 分。",
    "财运分数": "80.0", "财运解析": "此盘天机化忌落财，来财宜留不宜散；卵时大肠经当令、土偏盛，取财重积累；大肠经类象落在流通取财，先辨留存与漏口；天机化忌落财，支出易反复——仅作佐证；单笔支出超过月度结余即回退，留足三个月备用金。评 80.0 分。", "适合方位": "子午流注在此处依据不足（原因：不覆盖地理方位）；以迁移宫与四化禄忌取势，避忌方、就禄方，方位为借势非定局。评 80.0 分。",
}


if __name__ == "__main__":
    ok, errs = validate(EXAMPLE)
    print("示例自检:", "通过" if ok else "失败", errs)
    print("字段数:", len(FIELD_ORDER))
    print("字数上限:", LIMITS)
