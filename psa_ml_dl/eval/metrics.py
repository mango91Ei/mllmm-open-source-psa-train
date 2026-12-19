# -*- coding: utf-8 -*-
"""
    metrics.py — S19 评估口径：把早验明细换算成 N1~N14 + 软门槛。

    ~~~ 作用
        纯算分，不加载模型、不落盘；输入 results 列表，输出指标字典
        上下游 => 被 early_check 用 m.update(M.compute(results)) 调用；落盘与门禁判定都不在本文件

        关键概念
            1. 盘级N2=四化全齐盘数/n（一票否决）

            2. 星级N2=命中星数/(4n)（平均会掩盖空盘）

            3. dim_distinct=各维取值数，抓分数塌缩的硬证据

            4. dim_std=跨盘 std，会被异常值虚高

            5. N11=四维取值数>=8 且 min std>=4.0，两条件同时成立才算不塌缩

        注意 => N4 已被 N11 取代，仅作参考仍打印；改口径要新增编号，改老口径则历代不可比；
        N12 shichen_bad 必须 ==0；count_shichen_bad 抛异常会中断整个 compute（有意为之）
"""

# 四个标准库：os 路径 / sys 模块搜索路径 / re 正则 / statistics 统计
import os, sys, re, statistics
# 历史路径补丁：让本文件单文件运行也能 import 同目录模块，保留不动
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# 时辰经络错配计数：与 repair 共用同一份判定，避免「修过了指标还报错」
from ..fix.deterministic_fix import count_shichen_bad

# ---- 常量与正则 ----
# 六个解析段：绝大多数指标都在六段拼出的文本里找关键词
SEGS = ['事业解析', '健康解析', '婚姻解析', '财运解析', '当前十年大运解析', '命格总览']
# 四个正文段：N10 只看这四段，大运段与总览段本不该讲时辰经络，要求它们讲会误判
FOUR = ['事业解析', '健康解析', '婚姻解析', '财运解析']
# 十二经络名：拿输入「时辰经络 + 当令脏腑」做子串匹配，首个命中即定
JL = ['大肠经', '小肠经', '心包经', '三焦经', '胆经', '肝经', '肺经', '胃经', '脾经', '心经', '膀胱经', '肾经']
# 地支 → 方位对照：模型输出方位词、输入给地支，判定前需翻译
TABLE = {'子': '正北', '丑': '北偏东', '寅': '东偏北', '卯': '正东', '辰': '东偏南', '巳': '南偏东',
         '午': '正南', '未': '南偏西', '申': '西偏南', '酉': '正西', '戌': '西偏北', '亥': '北偏西'}
# 16 方位全集：只用于拼正则可选分支，顺序不影响匹配
DIRS = ['北偏东', '东偏北', '东偏南', '南偏东', '南偏西', '西偏南', '西偏北', '北偏西',
        '正北', '正东', '正南', '正西', '东北', '东南', '西北', '西南']
# 预编译：一次编译多次复用；长词在前，避免「北偏东」被切成「正北」
_dir_re = re.compile('|'.join(DIRS))

# ---- 旧骨架 / 模板词 ----
# 旧骨架：S17 前那代模型的万能句式「化忌落X，…，Y上宜…」或「此盘…坐」
SKEL_OLD = re.compile(r'化忌落[^，。]{1,8}，[^，。]{2,24}，[^，。]{1,10}上宜|此盘.{0,12}坐')
# 五个模板词：仅作佐证/看似/实因/立身/落点，命中率 >30% 记警（本文件未引用，保留字面一致）
TPL_PHRASES = ['仅作佐证', '看似', '实因', '立身', '落点']


# ---- 小工具：拼全文 / 取四化落宫 ----
def whole(o):
    """
    把六个解析段 + 适合方位用空格拼成全文，供关键词匹配。
    """
    # 用空格分隔：否则上段结尾「化」+ 下段开头「禄」会凭空拼出关键词造成假命中
    return ' '.join(str(o.get(k, '')) for k in SEGS + ['适合方位'])


def _ming_zhi(inp):
    """
    取输入里的「四化落宫」原文（函数名为历史命名，与「命/之」无关）。
    """
    # str() 兜住 None，避免后面 re.search 收到 None 报错
    fg = str(inp.get('四化落宫', ''))
    return fg


def compute(results):
    """
    一次遍历 results 数出全部分子分母，返回指标字典（含 soft_checks / soft_gate）。
    只遍历一遍：保证所有指标看的是同一份数据，且调试时一个断点就能看全貌。
    """
    # n = 总盘数，所有「按盘」比率的分母基准
    n = len(results)
    # 计数器成对写：分子 / 分母，一眼能分清
    ke_hit = ke_avail = 0          # N1：化科命中盘数 / 有化科盘数
    full = 0                       # N2：四化全覆盖盘数
    ke_seg_ge2 = 0                 # N3：化科出现在 >=2 段的盘数
    skel_old = skel_new = 0        # N6：旧骨架 / 新口径骨架命中盘数
    lz_4of4 = 0                    # N10：流注四段全覆盖盘数
    lz_cov = []                    # 每盘流注覆盖段数 0~4，最后求均值
    dir_main = 0                   # N7：命宫主方位首位正确的盘数
    dir_borrow_ok = dir_borrow_tot = 0   # N8：命中 / 参与判定总数（盘×化星）
    sihua_gong_ok = sihua_gong_tot = 0   # N9：表述完整条数 / 条目总数
    # 先建好 6 个键，后面 tpl_hits[p] += 1 才不会 KeyError
    tpl_hits = {p: 0 for p in ['仅作佐证', '看似', '实因', '立身', '落点', '评']}
    stds = []      # 每盘四维分数的 std（盘内离散度）
    ranges = []    # 每盘四维分数极差 max-min（N5 原料）
    # dim_vals：跨盘的同一维聚合，与 stds/ranges 的「盘内」口径不同，必须分开存
    dim_vals = {k: [] for k in ['事业分数', '健康分数', '婚姻分数', '财运分数', '当前十年大运分数']}
    borrow_in = borrow_hit = 0     # N14：有空宫借宫的盘数 / 其中正文提到借宫的盘数

    # ---- 主循环：一次遍历数完全部分子分母 ----
    # 逐盘计数：每条最多给某项 +1，所以除以 n 就是「盘占比」
    for r in results:
        # o = 模型写的；inp = 这条盘本来是什么（判定基准）
        o = r['output']; inp = r['input']
        # 先拼全文，避免每项指标重复拼六七段
        w = whole(o)
        # 模板词用子串包含判定，有意从宽：抓的是整体倾向，不看上下文
        for p in ['仅作佐证', '看似', '实因', '立身', '落点', '评']:
            if p in w:
                tpl_hits[p] += 1
        # N14 分母：'无'/'[]'/'{}'/'None' 都等于「没有」，不排除会让分母虚高
        _bq = str(inp.get('空宫借宫', '')).strip()
        if _bq and _bq not in ('无', '[]', '{}', 'None'):
            borrow_in += 1
            # 只看解析正文，方位字段不算正文
            if '借宫' in ' '.join(str(o.get(s, '')) for s in SEGS):
                borrow_hit += 1
        # N2：先假定全覆盖，发现任一化星没点名就翻成 False
        is_full = True
        for h in ('化禄', '化权', '化科', '化忌'):
            # or '' 防 None：str(None)='None' 会被误判成「有这个化星」
            star = str(inp.get(h, '') or '').strip()
            # 输入里本来没有这个化星 → 不参与判定，不拿不存在的字段扣分
            if not star:
                continue
            # N1 分母：有化科的盘才计入
            if h == '化科':
                ke_avail += 1
            # 必须「星名+化X」连起来找：分开找会假命中（天机坐命 + 别处化禄）
            if star + h in w:
                if h == '化科':
                    ke_hit += 1
            else:
                # 上面 continue 过的化星不会走到这里，故不会误伤
                is_full = False
        if is_full:
            full += 1
        # N3：化科要说两遍以上才算真写进去（N1 在全文找，N3 逐段找）
        kstar = str(inp.get('化科', '') or '').strip()
        if kstar:
            nseg = sum(1 for s in SEGS if (kstar + '化科') in str(o.get(s, '')))
            # 门槛 2 段：四段全要求太苛刻，总览里再总结一次也算
            if nseg >= 2:
                ke_seg_ge2 += 1
        # N6 旧骨架命中（化忌落X…上宜 / 此盘…坐）
        if SKEL_OLD.search(w):
            skel_old += 1
        # 新口径额外并入「仅作佐证」：模型换个马甲逃检就是这个套路
        if SKEL_OLD.search(w) or ('仅作佐证' in w):
            skel_new += 1
        # N10：先定这张盘该讲哪条经络（两个字段拼起来更保险）
        src = str(inp.get('时辰经络', '')) + str(inp.get('当令脏腑', ''))
        jl = ''
        # 命中即 break：只取一条，否则「胆经」「肝经」这类共享字会被一起算上
        for j in JL:
            if j in src:
                jl = j
                break
        # `jl and` 护栏：jl='' 时空串 in 任何串都为 True，会把 cov 错算成 4
        cov = sum(1 for s in FOUR if jl and jl in str(o.get(s, '')))
        # 存每盘覆盖段数，均值用于观察「差一点点」的盘
        lz_cov.append(cov)
        if cov == 4:
            lz_4of4 += 1
        # N7：第一个说出口的方位必须是命宫方位，否则自相矛盾
        mg = str(inp.get('命宫', ''))
        want = TABLE.get(mg, '')
        # 只看前 60 字：主方位是结论性首句，之后属补充说明
        head = str(o.get('适合方位', ''))[:60]
        ds = _dir_re.findall(head)
        # `and ds` 防 IndexError：空列表取 ds[0] 会直接报错
        if want and ds and ds[0] == want:
            dir_main += 1
        # N8：化禄方位宜「借」、化忌方位宜「避」，两个方位都要讲到
        for mod in ('化禄', '化忌'):
            # 从输入「四化落宫」里解析「化X落某某(支)」的地支
            m = re.search(mod + r'落[\u4e00-\u9fa5]{1,3}\(([\u4e00-\u9fa5])\)', _ming_zhi(inp))
            if not m:
                # 这张盘没写该化星的落宫 → 该项不参与统计
                continue
            zhi = m.group(1)
            want2 = TABLE.get(zhi, '')
            # 分母是「盘×化星」维度，所以可能大于 n
            dir_borrow_tot += 1
            # 窗口匹配：同一句（不跨句号分号）内地支前后各 18 字，不必管句子怎么写
            mm = re.search(r'[^。；]{0,18}' + zhi + r'[^。；]{0,18}', str(o.get('适合方位', '')))
            if mm and want2 in mm.group(0):
                dir_borrow_ok += 1
        # N9：讲四化时有没有把落宫/地支也讲出来
        # N9 分母是条目数：一条盘可能解析出多条四化表述
        for part in re.split('[、,，]', str(inp.get('四化落宫', ''))):
            # 用 match 从条首解析「星名 + 化X + 落 + 宫位 + (地支)」
            m = re.match(r'\s*([\u4e00-\u9fa5]{1,3}?)(化[禄权科忌])落([\u4e00-\u9fa5]{1,3})\(([\u4e00-\u9fa5])\)', part.strip())
            if not m:
                continue
            star, mod, gong, zhi = m.groups()
            sihua_gong_tot += 1
            # 找出正文里每次「星名 … 化X」出现的起始下标
            occ = [x.start() for x in re.finditer(re.escape(star) + r'.{0,3}?' + mod, w)]
            # 三种写法都认（落命宫 / 落子位 / 落(子)），只认一种会造成大量假阴性
            if any((gong in w[i:i + 22]) or (zhi + '位' in w[i:i + 22]) or ('(' + zhi + ')' in w[i:i + 22]) for i in occ):
                sihua_gong_ok += 1
        # 分数：盘内离散度需要这一盘四个数放一起，故单独用 v
        v = []
        for k in ['事业分数', '健康分数', '婚姻分数', '财运分数']:
            # float 可能抛 TypeError/ValueError：拿到就收，拿不到就跳过，不中断整轮
            try:
                x = float(o.get(k)); v.append(x); dim_vals[k].append(x)
            except Exception:
                pass
        # 大运分数单独收：不参与盘内极差，但要参与 dim_std/dim_distinct
        for k in ['当前十年大运分数']:
            try:
                dim_vals[k].append(float(o.get(k)))
            except Exception:
                pass
        # 四维缺一就不算盘内离散度，否则与「四个数」的口径不一致
        if len(v) == 4:
            # 盘内 std：四维越接近越小，四个数全 78 分 → 0
            stds.append(statistics.pstdev(v))
            # 盘内极差：N5 原料，要求平均 >= 11，否则等于没区分维度
            ranges.append(max(v) - min(v))

    # ---- 组装指标字典：全部返回原始分子分母 ----
    # 只返回分子分母原始值，比率在 checks 与 report 里现算：
    # 出问题时才能看出是「分子少了」还是「分母变了」
    m = {
        # n：总盘数，按盘比率的分母基准
        'n': n,
        # N1：分子 ke_hit / 分母 ke_avail（无化科的盘不计入）
        'ke_hit': ke_hit, 'ke_avail': ke_avail,
        # N2：分子四化全齐盘数，分母 n
        'sihua_full': full,
        # N3：分子化科跨 >=2 段盘数，分母 n
        'ke_seg_ge2': ke_seg_ge2,
        # N6：旧正则与新口径命中数都留，才能分辨「变好了」还是「换个马甲」
        'skel_hit_old': skel_old, 'skel_hit': skel_new,
        # 历史遗留键，恒为 0；上游脚本会读，删了会让它们静默取值失败
        'liuzhu_hit_old': 0,  # 旧正则命中数，占位保留
        # N10：分子四段全覆盖盘数、分母 n；seg_mean 是平均覆盖段数
        'liuzhu4of4': lz_4of4,
        'liuzhu_seg_mean': round(statistics.mean(lz_cov), 2) if lz_cov else 0,
        # N7：分子命宫主方位首位正确的盘数，分母 n
        'dir_main_hit': dir_main,
        # N8：分子命中 / 分母参与判定总数（盘×化星，可能 > n）
        'dir_borrow_hit': dir_borrow_ok, 'dir_borrow_tot': dir_borrow_tot,
        # N9：分子表述完整条数 / 分母条目总数
        'sihua_gong_hit': sihua_gong_ok, 'sihua_gong_tot': sihua_gong_tot,
        # 旧名 score_std_mean 改名而来，两个都是「盘内」离散度，不是跨盘 std：
        # range_std_mean=mean(每盘四维 std)；score_range_mean=mean(每盘四维极差)，N5 用后者
        'range_std_mean': round(statistics.mean(stds), 2) if stds else 0,
        'score_range_mean': round(statistics.mean(ranges), 2) if ranges else 0,
        # dim_std：跨盘 std，看各维在不同盘之间有没有差异（N4 曾用它）
        'dim_std': {k: round(statistics.pstdev(v), 2) if len(v) > 1 else 0 for k, v in dim_vals.items()},
        # dim_distinct：不同取值个数，抓塌缩的硬证据（数出来的，不受异常值影响）
        'dim_distinct': {k: len(set(v)) for k, v in dim_vals.items()},
        # 六个模板词命中盘数，report.py 复算 N13 用
        'tpl_hits': tpl_hits,
        # N14：分母有空宫借宫盘数 / 分子正文提到借宫的盘数
        'borrow_in': borrow_in, 'borrow_hit': borrow_hit,
        # N12：全部盘的时辰↔经络错配总处数，必须 == 0
        'shichen_bad': sum(count_shichen_bad(r.get('output', {}), {
            '时辰经络': (r.get('input', {}) or {}).get('时辰经络', '')
        }) for r in results),
    }
    # N13 记警：命中率 >30% 的模板词只记警不判死（偶尔用「看似」是正常中文）
    warn_tpl = [p for p, c in tpl_hits.items() if c / n > 0.30] if n else []
    m['tpl_warn'] = warn_tpl
    # 比率工具：分母为 0 时返回 0，一次性消掉后面十几处除零风险
    def rate(a, b):
        return a / b if b else 0
    # ---- 软门槛 14 项：全部达标才 PASS ----
    # 检查名里带阈值，打印时一行就是完整结论，不用回查代码
    checks = {
        # N1 分子=化科被点名盘数 / 分母=有化科盘数，>= 0.90（分母可 < n）
        'N1_化科覆盖>=0.90': rate(ke_hit, ke_avail) >= 0.90,
        # N2 分子=四化全齐盘数 / 分母=n，>= 0.90
        'N2_四化全覆盖>=0.90': rate(full, n) >= 0.90,
        # N3 分子=化科跨 >=2 段盘数 / 分母=n，>= 0.80（比 N1 严，故门槛低）
        'N3_化科段>=2段>=0.80': rate(ke_seg_ge2, n) >= 0.80,
        # N4 已降为参考：取五维最小 std >= 3.0，无法识别塌缩（见 N11）
        'N4_各维std>=3.0(参考)': min(m['dim_std'].values()) >= 3.0,
        # N5 每盘四维极差均值 >= 11，否则等于四个分数白给
        'N5_四维极差均值>=11': m['score_range_mean'] >= 11,
        # N6 分子=新口径骨架命中盘数 / 分母=n，<= 0.20（越低越好）
        'N6_新口径骨架<=0.20': rate(skel_new, n) <= 0.20,
        # N7 分子=命宫主方位首位正确盘数 / 分母=n，>= 0.95
        'N7_命宫主方位>=0.95': rate(dir_main, n) >= 0.95,
        # N8 分子=方位命中 / 分母=参与判定总数（盘×化星，不是 n），>= 0.95
        'N8_禄忌借避位>=0.95': rate(dir_borrow_ok, dir_borrow_tot) >= 0.95,
        # N9 分子=四化落宫表述完整条数 / 分母=条目总数，>= 0.95
        'N9_四化落宫完整>=0.95': rate(sihua_gong_ok, sihua_gong_tot) >= 0.95,
        # N10 分子=流注四段全覆盖盘数 / 分母=n，>= 0.97（漏经络属硬性漏信息）
        'N10_流注四段覆盖>=0.97': rate(lz_4of4, n) >= 0.97,
        # N11 取四维最差的一维：取值数 >=8 防塌缩，std >=4.0 防全挤在 75±0.5
        'N11_分数取值数>=8且std>=4': (
            min(m['dim_distinct'][k] for k in ['事业分数', '健康分数', '婚姻分数', '财运分数']) >= 8
            and min(m['dim_std'][k] for k in ['事业分数', '健康分数', '婚姻分数', '财运分数']) >= 4.0
        ),
        # N12 错配处数必须恰好 0（线上 repair 已兜底，此处统计是为了可观测）
        'N12_时辰经络零错配': m['shichen_bad'] == 0,
        # N13 五个模板词里最泛滥的那个命中率 <= 0.30；不含「评」（正常用词）
        'N13_模板句式<=0.30': (max(tpl_hits[p] for p in ['仅作佐证', '看似', '实因', '立身', '落点']) / n <= 0.30) if n else True,
        # N14 分子=正文提借宫盘数 / 分母=有空宫借宫盘数 >= 0.50；分母为 0 时不判死
        'N14_借宫覆盖>=0.50': (borrow_hit / borrow_in >= 0.50) if borrow_in else True,
    }
    m['soft_checks'] = checks
    # 一票否决：任一项 False 即 FAIL
    m['soft_gate'] = 'PASS' if all(checks.values()) else 'FAIL'
    # 列出未过项，避免只有一个 FAIL 却不知哪项拖后腿
    m['soft_fail_items'] = [k for k, v in checks.items() if not v]
    # 返回整包；调用方 update 进自己的 m 后落盘
    return m
