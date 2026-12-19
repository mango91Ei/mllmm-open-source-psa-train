# -*- coding: utf-8 -*-
"""
ziwu_liuzhu.py — 子午流注确定性规则引擎（推理侧，不调用模型、不臆造）
=====================================================================
依据 docs/子午流注主线_输出结构优化方案.md 第二节的最小骨架：
  出生时辰 → 当令经络 → 脏腑 / 五行 → 气机偏性 → 命格判断

只做纯规则计算，输入来自 1221 真源 compact；所有输出可逐项回溯到输入字段。
项目内无倪师子午流注原始教材，本引擎仅实现公开可核查的十二时辰经络骨架；
超出骨架的领域（如地理方位）由 fallback_reason() 判定退参，不硬套。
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

# 十二时辰 → (当令经络, 脏腑, 五行, 阴阳, 性情关键词, 领域类象)
LIUZHU = {
    '子': ('胆经', '胆', '木', '阳', '决断、开创、易躁进', '开创性事务、决策岗'),
    '丑': ('肝经', '肝', '木', '阴', '疏泄、谋虑、易郁结', '策划、需要耐心的事务'),
    '寅': ('肺经', '肺', '金', '阴', '收敛、制约、易悲忧', '规则、审核、风控类事务'),
    '卯': ('大肠经', '大肠', '金', '阳', '传导、表达、易外泄', '沟通、传播、交付类事务'),
    '辰': ('胃经', '胃', '土', '阳', '承载、受纳、易滞重', '运营、资管、后勤类事务'),
    '巳': ('脾经', '脾', '土', '阴', '运化、思虑、易纠结', '筹划、整合、顾问类事务'),
    '午': ('心经', '心', '火', '阴', '清明、敏悟、易过亢', '创意、表达、公众类事务'),
    '未': ('小肠经', '小肠', '火', '阳', '分别、承接、易分散', '服务、分诊、协调类事务'),
    '申': ('膀胱经', '膀胱', '水', '阳', '承载、远行、易耗散', '外出、拓展、长途类事务'),
    '酉': ('肾经', '肾', '水', '阴', '珍藏、内敛、易恐惧', '积累、研究、守成类事务'),
    '戌': ('心包经', '心包', '火', '阴', '护卫、包容、易受扰', '支持、护卫、辅助类事务'),
    '亥': ('三焦经', '三焦', '火', '阳', '通达、气化、易涣散', '统筹、通道、跨平台事务'),
}

GAN_WUXING = dict(zip('甲乙丙丁戊己庚辛壬癸',
                      ['木', '木', '火', '火', '土', '土', '金', '金', '水', '水']))
ZHI_WUXING = {'寅': '木', '卯': '木', '巳': '火', '午': '火',
              '申': '金', '酉': '金', '亥': '水', '子': '水',
              '辰': '土', '戌': '土', '丑': '土', '未': '土'}

# 十四主星（空宫判定与主星提取的唯一依据）
MAIN_STARS = ('紫微', '天机', '太阳', '武曲', '天同', '廉贞', '天府',
              '太阴', '贪狼', '巨门', '天相', '天梁', '七杀', '破军')

# 时辰 ← 小时（含 23:00-01:00 跨日子时）
def hour_to_zhi(h):
    h = int(h) % 24
    return '子' if h >= 23 or h < 1 else '丑寅卯辰巳午未申酉戌亥'[(h - 1) // 2]


def parse_shichen(inp):
    """从 input 解析时辰，返回 (时辰, 依据说明)。公历小时优先，农历时辰交叉校验。"""
    birth = str(inp.get('出生', ''))
    m = re.search(r'\d{4}-\d{2}-\d{2}[ T](\d{1,2}):(\d{2})', birth)
    z_from_hour = hour_to_zhi(int(m.group(1))) if m else None
    nongli = str(inp.get('农历生辰', ''))
    m2 = re.search(r'([子丑寅卯辰巳午未申酉戌亥])时', nongli)
    z_from_text = m2.group(1) if m2 else None
    if z_from_hour and z_from_text and z_from_hour != z_from_text:
        # 真源冲突：不用臆断，标注冲突交由退参逻辑
        return z_from_hour, '公历时刻与农历时辰标注不一致（%s/%s）' % (z_from_hour, z_from_text)
    z = z_from_hour or z_from_text
    return z, ('公历 %s 时刻' % birth if z_from_hour else '农历生辰时辰标注') if z else None


def wuxing_bias(sizhu):
    """从四柱字符串统计五行偏盛，返回 (count dict, 偏盛列表, 偏枯列表)。"""
    cnt = {k: 0 for k in ['木', '火', '土', '金', '水']}
    for tok in re.findall(r'[甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥]', str(sizhu or '')):
        w = GAN_WUXING.get(tok) or ZHI_WUXING.get(tok)
        if w:
            cnt[w] += 1
    total = sum(cnt.values()) or 1
    high = [k for k, v in cnt.items() if v / total >= 0.3]
    low = [k for k, v in cnt.items() if v == 0]
    return cnt, high, low


def palace_of(inp, zhi):
    """返回 (宫名不含'宫', 主星列表)；空宫返回空列表。
    兼容两种十二宫格式：
      旧: '宫名:星,星'（字符串，仅主星）
      新: {'宫名':..,'主星':'贪狼化权、文曲化忌',...}（1221 真实入参投影）"""
    g = (inp.get('十二宫') or {}).get(zhi)
    if g is None:
        return '', []
    if isinstance(g, dict):
        name = str(g.get('宫名') or '').replace('宫', '')
        ms = str(g.get('主星') or '')
        if not ms:
            return name, []
        import re as _re
        return name, [s.strip() for s in _re.findall(
            '(' + '|'.join(MAIN_STARS) + ')', ms)]
    name, _, stars = str(g).partition(':')
    st = [s.strip() for s in stars.split(',') if s.strip() and s.strip() != '空']
    return name.replace('宫', ''), st


def gong_desc(inp, zhi):
    """返回该宫的完整描述文本（用于子串查星），兼容两种格式。"""
    g = (inp.get('十二宫') or {}).get(zhi)
    if g is None:
        return ''
    if isinstance(g, dict):
        return str(g.get('主星') or '') + ' ' + str(g.get('诸星') or '')
    return str(g)


def hua_luo(inp):
    """四化 → 落宫地支 + 宫名，返回 dict：{'禄': (星, 地支, 宫名)}。
    兼容 '四化':{'禄':星} 与顶层 '化禄':星 两种键。"""
    four = inp.get('四化') or {}
    if not four:
        four = {h[1:]: inp.get(h) for h in ('化禄', '化权', '化科', '化忌') if inp.get(h)}
    out = {}
    for hua, star in four.items():
        for z in ('子丑寅卯辰巳午未申酉戌亥'):
            if star in gong_desc(inp, z):
                g = (inp.get('十二宫') or {}).get(z)
                name = (g.get('宫名') if isinstance(g, dict) else str(g).split(':')[0])
                out[hua] = (star, z, str(name).replace('宫', ''))
                break
    return out


def direction_of(zhi):
    return {'子': '正北', '丑': '北偏东', '寅': '东偏北', '卯': '正东',
            '辰': '东偏南', '巳': '南偏东', '午': '正南', '未': '南偏西',
            '申': '西偏南', '酉': '正西', '戌': '西偏北', '亥': '北偏西'}.get(zhi, '')


def build(inp):
    """生成结构化流注依据对象，全部字段可回溯到 input。"""
    zhi, src = parse_shichen(inp)
    lz = LIUZHU.get(zhi)
    cnt, high, low = wuxing_bias(inp.get('四柱信息', ''))
    ming = inp.get('命宫', '')
    ming_name, ming_stars = palace_of(inp, ming)
    hua = hua_luo(inp)
    return {
        '时辰': zhi, '时辰来源': src,
        '经络': lz[0] if lz else None, '脏腑': lz[1] if lz else None,
        '五行': lz[2] if lz else None, '阴阳': lz[3] if lz else None,
        '性情': lz[4] if lz else None, '类象': lz[5] if lz else None,
        '四柱五行计数': cnt, '偏盛': high, '偏枯': low,
        '五行局': inp.get('五行局'),
        '命宫': ming, '命宫主星': ming_stars,
        '四化落宫': hua,
        '可落地': bool(lz),
    }


def fallback_reason(basis, field):
    """判定是否必须退参《紫藤心解》，返回原因字符串或 None。"""
    if not basis.get('可落地'):
        return '缺时辰或时辰无法对应十二经（%s）' % (basis.get('时辰来源') or '无时刻')
    if '不一致' in str(basis.get('时辰来源')):
        return '公历时刻与农历时辰标注冲突，气机基准不唯一'
    if field == '适合方位':
        return '子午流注覆盖时辰—经络—脏腑，不覆盖地理方位，无可靠类象桥接'
    if not basis.get('命宫主星') and not basis.get('四化落宫'):
        return '关键宫位全空且四化信息不足，无法在流注框架内定性'
    return None


def basis_sentence(basis, brief=False):
    """生成依据句。brief=True 时只留一条关键依据，避免每段重复整串。"""
    if not basis.get('可落地'):
        return ''
    if brief:
        return '%s时%s当令、四柱%s偏重。' % (
            basis['时辰'], basis['经络'], '、'.join(basis['偏盛']) or '五行')
    parts = ['%s时%s当令，属%s、性%s' % (
        basis['时辰'], basis['经络'], basis['五行'], basis['性情'].split('、')[0])]
    if basis['偏盛']:
        parts.append('四柱%s偏盛' % '、'.join(basis['偏盛']))
    else:
        parts.append('四柱五行均衡')
    if basis['偏枯']:
        parts.append('%s不见' % '、'.join(basis['偏枯']))
    if basis.get('五行局'):
        parts.append('纳%s' % basis['五行局'])
    return '，'.join(parts) + '。'


def projection_from_chart(chart, date, gender):
    """1221 真盘 result → 真实入参投影（训练/推理唯一数据源，同构）。
    保留：科权禄忌、命宫身宫、五行局阴阳、命主身主、紫微星、四柱、农历、先天卦后天卦、
    十二宫（宫名/天干/大限/主星/诸星全量）。丢弃：流年小限博士将岁前星等纯历法字段。
    最后经 add_liuzhu_fields 注入流注+事实字段。"""
    ZHI = '子丑寅卯辰巳午未申酉戌亥'
    c = {
        '出生': date, '性别': gender,
        '化禄': chart.get('化禄', ''), '化权': chart.get('化权', ''),
        '化科': chart.get('化科', ''), '化忌': chart.get('化忌', ''),
        '命宫': chart.get('命宫', ''), '身宫': chart.get('身宫', ''),
        '五行局': chart.get('五行局', ''), '阴阳': chart.get('阴阳', ''),
        '命主': chart.get('命主', ''), '身主': chart.get('身主', ''),
        '紫微星': chart.get('紫微星', ''),
        '四柱信息': ' '.join([chart.get('四柱年', ''), chart.get('四柱月', ''),
                              chart.get('四柱日', ''), chart.get('四柱时', '')]).strip(),
        '农历生辰': chart.get('农历日期', ''),
        '先天卦': str(chart.get('先天卦', '')).split(' ')[0],
        '后天卦': str(chart.get('后天卦', '')).split(' ')[0],
    }
    gongs = {}
    for z in ZHI:
        v = chart.get(z)
        if not isinstance(v, dict) or '宫名' not in v:
            continue
        all_stars = [str(s) for s in (v.get('诸星') or [])]
        # 主星 = 诸星中十四正曜（保留化耀后缀）；辅星杂曜进诸星
        mains = []
        for s in all_stars:
            head = s.split()[0] if s else ''
            if head in MAIN_STARS:
                mains.append(head + ('化' + _hua_of(c, head) if _hua_of(c, head) else ''))
        gongs[z] = {
            '宫名': str(v.get('宫名', '')).replace('宫', ''),
            '天干': v.get('天干', ''),
            '大限': v.get('大限', ''),
            '主星': '、'.join(mains),
            '诸星': '、'.join(all_stars),
        }
    c['十二宫'] = gongs
    return add_liuzhu_fields(c)


def _hua_of(c, star):
    """查 star 在本盘化禄/权/科/忌中的化别，无则 ''。"""
    for h, s in (('禄', c['化禄']), ('权', c['化权']), ('科', c['化科']), ('忌', c['化忌'])):
        if s == star:
            return h
    return ''


def add_liuzhu_fields(inp):
    """给 compact input 补确定性字段，训练侧与推理侧共用同一函数，逐字同构。
    流注字段：时辰经络 / 当令脏腑 / 五行偏盛（不可落地时留空串，交由退参逻辑）。
    事实字段（s07 前置注入，杜绝模型自查/心算）：
      四化落宫 — '武曲化禄落交友(寅)、…'（星+化+宫名+地支，与 D2 校验真源同出 zl.build）
      空宫借宫 — '命宫(酉)空，借对宫卯:太阳、天梁；…'（对宫=本宫地支+6）；无空宫写'无'"""
    c = dict(inp)
    b = build(inp)
    c['时辰经络'] = ('%s时%s当令' % (b['时辰'], b['经络'])) if b.get('可落地') else ''
    c['当令脏腑'] = b.get('脏腑') or ''
    hi = '、'.join(b.get('偏盛') or [])
    lo = '、'.join(b.get('偏枯') or [])
    c['五行偏盛'] = (hi + '偏盛' if hi else '五行均衡') + ('，%s不见' % lo if lo else '')
    hua = b.get('四化落宫') or {}
    c['四化落宫'] = '、'.join('%s化%s落%s(%s)' % (v[0], h, v[2], v[1])
                              for h, v in sorted(hua.items(),
                                                 key=lambda kv: '禄权科忌'.index(kv[0]))) if hua else ''
    zhi_order = '子丑寅卯辰巳午未申酉戌亥'
    parts = []
    for z in zhi_order:
        name, stars = palace_of(inp, z)
        if stars:
            continue
        opp = zhi_order[(zhi_order.find(z) + 6) % 12]
        oname, ostars = palace_of(inp, opp)
        if ostars:
            parts.append('%s(%s)空，借对宫%s(%s):%s' % (
                name or z, z, opp, oname or opp, '、'.join(ostars[:2])))
        else:
            parts.append('%s(%s)空，对宫%s(%s)亦空' % (name or z, z, opp, oname or opp))
    c['空宫借宫'] = '；'.join(parts) if parts else '无'
    return c


if __name__ == '__main__':
    demo = {'出生': '1978-08-04 06:00:00', '农历生辰': '戊午年七月初一日卯时',
            '四柱信息': '戊午 己未 戊戌 乙卯', '五行局': '土五局', '命宫': '巳',
            '四化': {'禄': '贪狼', '权': '太阴', '科': '右弼', '忌': '天机'},
            '十二宫': {'巳': '命宫:天机', '子': '疾厄宫:贪狼', '亥': '迁移宫:太阴'}}
    b = build(demo)
    print('时辰=%s 经络=%s 偏盛=%s' % (b['时辰'], b['经络'], b['偏盛']))
    print(basis_sentence(b))
    print('方位退参原因:', fallback_reason(b, '适合方位'))
