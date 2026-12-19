# -*- coding: utf-8 -*-
"""
    report.py — 早验诊断 + 门禁判定（适配 s22_eval.py）。

    ~~~ 作用
        读早验 json → 复算诊断 → 判门禁 → 与历史各代并排对比 → 给「能不能上线」的结论
        上下游 => 上游 early_check 写 logs/<stage>_earlycheck_final.json；下游 CLI 读返回值决定是否 export

        关键概念
            1. 盘级N2=四化全齐盘数/n×100（门禁口径，>=95，一票否决）

            2. 星级N2=命中化星数/(4n)×100（平均会掩盖空盘，是 S21 假阳性来源，仅 REF_ 参考）

            3. 套句/复述/万能句=三类模板化文本，门禁均要求 =0

        注意 => 门禁 FAIL 时 CLI 退出码 4；阈值走 configs/<stage>.yaml 的 eval.gate，别改代码默认值；
        SUMMARY 行是 pipeline 的解析接口，格式不能改
"""

# 五个标准库：os 路径、re 正则、json 读写、collections 只用 Counter、statistics 只用 pstdev
import os            # 拼路径 / 判存在 / 建目录
import re            # 预编译正则 + search / split
import json          # 读早验 json、写报告 json
import collections   # Counter：取不存在的键自动给 0
import statistics    # pstdev：总体标准差，分数塌缩时趋 0

from ..config import get

# 注意：本文件 SEGS 有 7 项，比 metrics.py 多「适合方位」（这里还要在方位字段里找禄/忌）
SEGS = ['事业解析', '健康解析', '婚姻解析', '财运解析', '当前十年大运解析', '命格总览', '适合方位']
# 四化名（带「化」字的完整名）；metrics.py 的 FOUR 是段名，同名不同义，别看错
FOUR = ['化禄', '化权', '化科', '化忌']
# 切句正则：零宽后行断言，只在句末标点之后切开，标点留在前一句末尾
SENT = re.compile(r'(?<=[。！？；])')
# 套句清单：四句免责/模板整句，句中出现任一句即算一个套句，门禁要求 0
CLICHE = ['证据支持则靠节奏对齐不逐句讲理', '方案反复两轮仍不定即换决策人',
          '遇事反复三次仍无定论即停手复核', '借宫之星只作参照']
# 复述句式：结构完全一样、只换名词的因果模板「落X因Y故Z上」，门禁要求 0
REPHRASE = re.compile(r'^.{1,6}落.{1,6}[，,].{0,2}因[^，。]{2,12}[，,]故.{0,20}上')


def load_cases(p):
    """读早验产物，返回 (cases, metrics)，兼容 {'metrics','cases'} 与纯 cases 列表。
    老格式没有 metrics 时返回 {}，故下游读 metrics 一律带默认值。
    """
    # 兼容历史格式，才能让 S19/S20/S21 的老文件继续参与对比（不迁移历史数据）
    d = json.load(open(p, encoding='utf-8'))
    # 新格式：顶层字典且含 cases 键
    if isinstance(d, dict) and 'cases' in d:
        return d['cases'], d.get('metrics', {})
    # 老格式：整个文件就是 cases 列表
    return d, {}


def full_sihua_detail(io, oo):
    """返回 (该盘命中的化星数 0~4, 漏标列表)，是盘级 N2 的底层零件。
    分母不是固定 4，而是输入里真有几种化星：没有的化星不计命中也不计漏标。
    """
    # 拼全文（含适合方位），用空格隔开防跨段误拼出关键词
    whole = ' '.join(str(oo.get(f, '')) for f in SEGS)
    # n = 命中数，miss 收集漏掉的化星名（用于统计系统性漏哪颗）
    n = 0
    miss = []
    for lab in FOUR:
        # or '' 防 None；strip 防止输入写成 '天机 ' 导致拼出 '天机 化禄'
        star = str(io.get(lab, '') or '').strip()
        # 输入里没有这个化星 → 跳过
        if not star:
            continue
        # 必须「星名+化X」连起来找，分开找会假命中
        if (star + lab) in whole:
            n += 1
        else:
            # 记化星名而非星名，便于统计最常漏的是哪一颗
            miss.append(lab)
    return n, miss


def analyze(cases, tag, metrics=None):
    """把一批早验明细汇总成一张诊断表（终端对比表里的一列）。
    metrics 里搬来的字段（shichen_bad 等）不重算，因它们依赖 fix 模块的专用函数。
    """
    # n = 盘数，整张表所有百分比的分母基准
    n = len(cases)
    # metrics 可能是 None（老格式没 metrics 段），统一成空字典
    metrics = metrics or {}
    # 结构：16 字段齐且 status 为 PASS 的盘数
    struct = sum(1 for c in cases if len(c['output']) == 16 and c.get('status') == 'PASS')
    # full_cases=盘级N2 分子；star_hit=星级N2 分子；star_tot=星级N2 分母
    full_cases = star_hit = star_tot = 0
    # 漏标分布：Counter 免去「先判断键在不在」
    miss_dist = collections.Counter()
    # lz=流注四段全覆盖盘数；dirb_hit/dirb_tot=方位提到禄/忌的盘数 / 总盘数
    lz = dirb_hit = dirb_tot = 0
    # 套句数 / 复述句数 / 跨段重复次数 / 总字数
    cliche = reph = cross = chars = 0
    # hi：句子→出现在几张盘里（跨盘）；与下面 cnt（单盘内）不同
    hi = collections.Counter()
    # 全部盘、全部维度的分数平铺，用于算取值数与总体 std
    score_vals = []
    # 逐盘累积上面那些计数器
    for c in cases:
        # io=输入（盘面事实），oo=输出（模型写的）
        io, oo = c['input'], c['output']
        # 先判这一盘四化覆盖：(命中数, 漏标列表)
        f, miss = full_sihua_detail(io, oo)
        # 盘级 N2 分子：要求四颗全中，没有中间态
        if f == 4:
            full_cases += 1
        # 星级口径：分子累加命中数，分母固定 +4（平均会掩盖空盘，故门禁用盘级）
        star_hit += f
        star_tot += 4
        # 记录漏标：漏了哪颗就给哪颗 +1
        for m in miss:
            miss_dist[m] += 1
        # N10：数这条盘有几个解析段提到了经络
        lz_n = 0
        # 只看前 4 段：大运段/总览段/方位本不该讲时辰经络
        for seg in SEGS[:4]:
            # 认五种说法「经+当令/司权/主事/行令/主令」，只认一种会大量假阴性
            if re.search(r'[\u4e00-\u9fa5]{1,3}经(当令|司权|主事|行令|主令)', str(oo.get(seg, ''))):
                lz_n += 1
        # 四段全提到 → 分子 +1
        if lz_n == 4:
            lz += 1
        # N8：本脚本宽松口径，只查方位里有没有提禄/忌，不查方位对不对（故可能与 metrics 差±1）
        fw = str(oo.get('适合方位', ''))
        if '禄' in fw or '忌' in fw:
            dirb_hit += 1
        # 分母每盘 +1，所以这一项分母就是 n
        dirb_tot += 1
        # cnt：本盘内句子计数器，同一句出现 2 次即 cnt[句]=2
        cnt = collections.Counter()
        # seen：本盘去重句子集合，保证 hi 统计的是「多少张盘」而不是「多少次」
        seen = set()
        # 遍历全部 7 个字段（六段 + 适合方位）逐段切句
        for seg in SEGS:
            t = str(oo.get(seg, ''))
            # 累计字数
            chars += len(t)
            # 按句末标点切句，每句自带标点
            for s in SENT.split(t):
                # 去首尾空白，避免长度判断被空白污染
                s = s.strip()
                # 少于 12 字的残句（「综上。」之类）不参与统计，否则数字变脏
                if len(s) >= 12:
                    # 套句：包含 CLICHE 任一整句
                    if any(cl in s for cl in CLICHE):
                        cliche += 1
                    # 复述：符合「落X因Y故Z上」模板
                    if REPHRASE.search(s):
                        reph += 1
                    seen.add(s)
                    # 跨段重复只认 >=14 字：短句偶然重复正常，长句撞车才是复制
                    if len(s) >= 14:
                        cnt[s] += 1
        # 本盘去重后逐句记到跨盘计数器，每句只 +1
        for s in seen:
            hi[s] += 1
        # 跨段重复：出现 3 次贡献 2 次（v-1），只算 v>1 的句子
        cross += sum(v - 1 for v in cnt.values() if v > 1)
        # 分数：拿不到（None / '78分' / 空串）就跳过，不能让一条脏数据毁掉整张报告
        for sk in ['事业分数', '健康分数', '婚姻分数', '财运分数']:
            try:
                score_vals.append(float(oo.get(sk)))
            except Exception:
                pass
    # 万能句：在 >=30% 的盘里都出现的同一句话有几句（门禁要求 0）
    universal = sum(1 for s, c in hi.items() if c >= n * 0.3)
    # 百分比统一 round(x/n*100, 2)，故门禁比较时是比 95 而不是 0.95
    return {
        # 列名 / 盘数 / 结构 PASS 数
        'tag': tag, 'n': n, 'struct': struct,
        # 【门禁口径】盘级 N2：四化全齐盘数 / 盘数 × 100，满分 100，要求 >= 95
        '盘级N2_四化全覆盖': round(full_cases / n * 100, 2) if n else 0,
        # 【仅参考】星级 N2：命中化星总数 / (4×盘数) × 100，REF_ 前缀提醒不要拿它当门禁
        'REF_星级N2': round(star_hit / star_tot * 100, 2) if star_tot else 0,
        # 漏标分布：Counter 转普通 dict，json 序列化更稳、打印更干净
        'N2漏标分布': dict(miss_dist),
        # N10 流注四段覆盖率（本脚本口径）
        'N10_流注四段': round(lz / n * 100, 2) if n else 0,
        # N8 禄忌借避位覆盖率（分母 dirb_tot，每盘 +1 即 n）
        'N8_禄忌借避位': round(dirb_hit / dirb_tot * 100, 2) if dirb_tot else 0,
        # 三项文本质量原始计数
        '套句数': cliche, '复述句数': reph, '跨段重复': cross,
        # 平均每盘重复几次（次/盘，不是百分比）
        '跨段重复每盘': round(cross / n, 2) if n else 0,
        # 万能句句数
        '万能句>=30%数': universal,
        # 平均每盘字数：round 不传第二位即取整
        '字数每盘': round(chars / n) if n else 0,
        # 分数取值数：塌缩时只剩 1~3 种
        '分数取值数': len(set(score_vals)),
        # 分数总体 std：少于 2 个值算 std 没意义
        '分数std': round(statistics.pstdev(score_vals), 2) if len(score_vals) > 1 else 0,
        # 以下五项从 metrics 搬来，老格式缺键时给默认值，保证表格列不缺
        'shichen_bad': metrics.get('shichen_bad', 0),
        'token_hit_limit': metrics.get('token_hit_limit', 0),
        'base_fill_ok': metrics.get('base_fill_ok', 0),
        'tail_ok': metrics.get('tail_ok', 0),
        'tail_total': metrics.get('tail_total', 0),
        # early_check 那一步的硬红线结论，没有就给空串
        '早验硬门禁': metrics.get('gate', ''),
    }


def gate(st, thresholds=None):
    """逐项比阈值，返回 (逐项结果 checks, 总判定 ok)；ok 为 False 时 CLI 以退出码 4 结束。
    thresholds 来自 configs 的 eval.gate，传 None 表示全用默认 95/97/95。
    """
    # None 统一成空字典，后面 th.get 才能安全调用
    th = thresholds or {}
    # 三条软门禁阈值：配置优先，默认 95/97/95；float 兼容 yaml 里写成整数
    n2_min = float(th.get('plate_n2_min', 95.0))
    n10_min = float(th.get('n10_min', 97.0))
    n8_min = float(th.get('n8_min', 95.0))
    # 盘数：硬红线用「通过条数 == n」判断是否全过
    n = st['n']
    # 检查表：键名带阈值，打印一行就是完整结论
    checks = {
        # 硬红线①：结构 16 字段且 PASS 的盘数 == 总盘数
        '结构全PASS': st['struct'] == n,
        # 硬红线②：基础字段回填正确的盘数 == 总盘数（生辰/性别/四柱不许模型编）
        '基础字段回填全PASS': st['base_fill_ok'] == n,
        # 硬红线③：先要求 tail_total>0（防「全没写末句→0==0 也算过」），再要求一条不差
        '分数末句一致': st['tail_total'] > 0 and st['tail_ok'] == st['tail_total'],
        # 硬红线④：时辰↔经络错配处数必须恰好 0
        '时辰经络零错配': st['shichen_bad'] == 0,
        # 硬红线⑤：token 触顶 = 0（截断即半截话，必废）
        'token触顶=0': st['token_hit_limit'] == 0,
        # 软门禁：盘级 N2 >= 阈值（analyze 已乘 100，故与 95 比）
        '盘级N2>=%.0f%%' % n2_min: st['盘级N2_四化全覆盖'] >= n2_min,
        # 软门禁：N10 流注四段覆盖 >= 97
        'N10>=%.0f%%' % n10_min: st['N10_流注四段'] >= n10_min,
        # 软门禁：N8 禄忌借避位 >= 95
        'N8>=%.0f%%' % n8_min: st['N8_禄忌借避位'] >= n8_min,
        # 文本质量：套句必须 0
        '套句=0': st['套句数'] == 0,
        # 文本质量：复述句式必须 0
        '复述=0': st['复述句数'] == 0,
        # 文本质量：万能句（>=30% 盘里出现）必须 0
        '万能句=0': st['万能句>=30%数'] == 0,
    }
    # all 一票否决，且遇到第一个 False 即短路
    return checks, all(checks.values())


def run_report(cfg, early_path=None, out=None):
    """顶层入口：读早验结果 → 分析 → 判门禁 → 跨代对比 → 落盘 + 打印。
    返回 (report, ok, out)；ok 为 False 时 CLI 以退出码 4 结束，阻断上线。
    """
    # 两个配置段都可能被写成 null，or {} 兜底
    ec = cfg.get('early_check', {}) or {}
    ev = cfg.get('eval', {}) or {}
    # 阶段名（如 's22'）：用于标题、列名与报告文件名
    stage_name = get(cfg, 'stage.name', 'stage')
    # 早验结果路径：命令行 > 配置 early_check.out（与写盘同源，天然对得上）
    early_path = early_path or ec.get('out')
    # 用错命令/没跑上一步而非程序 bug，故 SystemExit 不给 traceback
    if not early_path or not os.path.exists(early_path):
        raise SystemExit('早验结果不存在: %r' % early_path)

    # 读明细 + 指标（兼容新旧两种格式）
    cases, metrics = load_cases(early_path)
    # 本代诊断：列名用大写阶段名，如 S22
    st = analyze(cases, stage_name.upper(), metrics=metrics)
    # 判门禁；ev.get('gate') 为 None 时 gate() 用默认阈值
    checks, ok = gate(st, ev.get('gate'))

    # 跨代对比：历史文件不存在就跳过（少一列），不能让门禁因此判不了
    comp = {}
    for tag, fp in (ev.get('compare') or {}).items():
        if os.path.exists(fp):
            cs, mt = load_cases(fp)
            # 历史列沿用配置里的代名，不做 upper()
            comp[tag] = analyze(cs, tag, metrics=mt)

    # 动态键写本代诊断（按代存档，打开 json 一眼知道是哪一代）
    report = {stage_name: st, 'gate': checks, 'gate_pass': ok, 'compare': comp,
              # 口径说明写进产物本身，半年后不必翻代码也知道盘级 N2 是什么
              '口径说明': ('盘级N2=四化全覆盖盘数/n（满分100，门禁>=95）；星级N2仅参考不门禁。'
                        'N10/N8为本脚本正则复算口径，与 early_check 的 liuzhu4of4/dir_borrow '
                        '可能有±1盘差异，门禁以本口径为准且历代可比。')}

    # 输出路径：命令行 > 配置 eval.report > 自动拼 logs/<stage>_eval_report.json（文件名不大写）
    out = out or ev.get('report') or os.path.join(get(cfg, 'paths.log_root'),
                                                   '%s_eval_report.json' % stage_name)
    # 建目录，已存在不报错
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # ensure_ascii=False 写中文；indent=2 美化（本文本件小，不含 80 条正文）
    json.dump(report, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    # 打印跨代对比表：先历史列，本代放最后一列
    tags = list(comp.keys())
    print('\n===== %s 早验诊断（盘级N2门禁口径）=====' % stage_name.upper())
    # 表头：手工对齐的指标名列 + 各代名（%8s 右对齐占 8 列）
    print('指标                    ' + ' '.join('%8s' % t for t in tags) + ' %8s' % stage_name.upper())
    # 行序刻意排序：先门禁相关，再参考，最后文本质量
    keys = ['盘级N2_四化全覆盖', 'REF_星级N2', 'N10_流注四段', 'N8_禄忌借避位',
            '套句数', '复述句数', '跨段重复每盘', '万能句>=30%数', '字数每盘', '分数取值数', '分数std']
    for k in keys:
        # 指标名左对齐占 20 列
        row = '%-20s' % k
        # 两层 get：这一代没分析成功给 {}，老版本没这个键给 '-'，缺失不会崩
        for t in tags:
            row += ' %8s' % comp.get(t, {}).get(k, '-')
        # 本代列放最后
        row += ' %8s' % st.get(k, '-')
        print(row)
    # 漏标分布单独一行：看模型是系统性漏化科还是随机漏
    print('\n%s 漏标分布:' % stage_name.upper(), st['N2漏标分布'])
    print('\n===== 门禁判定 =====')
    # 逐项明细：只看总判定 FAIL 无法定位挂在哪条
    for k, v in checks.items():
        print('  %s: %s' % (k, 'PASS' if v else 'FAIL'))
    # 结论用决策语言：PASS 只是可进入决策，FAIL 明确兜底为保留旧模型
    print('门禁总判定:', 'PASS（可进入上线决策）' if ok else 'FAIL（保留 S19，不切换）')
    # SUMMARY 行是 pipeline grep 的接口，固定前缀 + 一行紧凑 JSON
    print('\nSUMMARY ' + json.dumps(
        {'gate_pass': ok, '盘级N2': st['盘级N2_四化全覆盖'],
         'N10': st['N10_流注四段'], 'N8': st['N8_禄忌借避位'],
         '套句': st['套句数'], '复述': st['复述句数']}, ensure_ascii=False))
    # CLI 最关心第二个返回值 ok：False 就以退出码 4 结束进程
    return report, ok, out
