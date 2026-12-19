# -*- coding: utf-8 -*-
"""
模型测试报告生成器 (gen_model_test_report.py)
=============================================
从 run_model_test.py 产出的结构化记录生成 HTML 测试报告。
报告章节（完整覆盖需求）：
  1. 样本数量与抽取方式
  2. 通过 / 失败统计（状态分布 + 校验维度 + 文本质量）
  3. 典型输入 / 输出示例（PASS 样本）
  4. 问题样本（FAIL / ERROR，含异常堆栈）
  5. 总体结论

用法：
  PY=python
  $PY scripts/10-report/gen_model_test_report.py
  或在 run_model_test.py 加 --report 自动调用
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

import os, sys, json, html, datetime, collections

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from json_schema import FIELD_ORDER, LIMITS

LOG_DIR = os.path.join(ROOT, 'logs')
CASES_PATH = os.path.join(LOG_DIR, 'model_test_cases.jsonl')
META_PATH = os.path.join(LOG_DIR, 'model_test_meta.json')
REPORT_PATH = os.path.join(ROOT, '模型测试报告.html')

DIM_NAME = {'format': '格式', 'field': '字段', 'type': '类型', 'score': '分数',
            'length': '字数', 'base': '回填', 'quality': '文本质量'}


def e(s):
    return html.escape(str(s))


def pretty(obj, limit=None):
    try:
        s = json.dumps(obj, ensure_ascii=False, indent=2)
    except Exception:
        s = str(obj)
    if limit and len(s) > limit:
        s = s[:limit] + '\n... (已截断，完整内容见 logs/model_test_cases.jsonl)'
    return e(s)


def collapse(summary, content, cls=''):
    return ('<details class="%s"><summary>%s</summary><pre>%s</pre></details>'
            % (cls, e(summary), content))


def load():
    meta = json.load(open(META_PATH, encoding='utf-8')) if os.path.exists(META_PATH) else {}
    cases = []
    if os.path.exists(CASES_PATH):
        for line in open(CASES_PATH, encoding='utf-8'):
            if line.strip():
                cases.append(json.loads(line))
    return meta, cases


def conclusion(meta, cases, counts, dim_counter):
    n = len(cases)
    ok = counts.get('PASS', 0)
    fail = counts.get('FAIL', 0)
    err = counts.get('ERROR', 0)
    if n == 0:
        return '本轮未采集到任何测试样本，无法给出结论。请检查样本池与运行日志。'
    rate = 100.0 * ok / n
    parts = []
    if err:
        parts.append('本轮出现 <b class="bad">%d 条运行时异常</b>，需优先排查调用链/显存/解码环节。' % err)
    if fail:
        top = dim_counter.most_common(3)
        top_s = '、'.join('%s(%d)' % (DIM_NAME.get(k, k), v) for k, v in top) if top else ''
        parts.append('<b class="bad">%d 条校验未通过</b>%s，是下一步优化重点。' % (
            fail, ('，集中在 ' + top_s) if top_s else ''))
    if ok:
        parts.append('<b class="ok">%d 条完全通过</b>，16 字段结构、分数格式、基础字段回填与字数门禁均达标。' % ok)
    tw = sum(1 for c in cases if c.get('token_warning'))
    if tw:
        parts.append('<b class="warn">%d 条输出接近或触顶 token 上限</b>（已独立告警、不判失败）；若伴随 JSON 未闭合，应优先提高上限。' % tw)
    tail = ('总体通过率 <b>%.1f%%</b>。' % rate)
    if err == 0 and fail == 0:
        verdict = '本轮随机抽样测试<b class="ok">全部通过</b>，模型在 16 字段严格 JSON 出参、字段顺序、类型、分数格式、基础字段原样回填、字数上限、因果覆盖与套话门禁各维度表现稳定，可进入交付/发布。'
    elif rate >= 80:
        verdict = '本轮测试整体通过率 %.1f%%，主链路稳定；少量问题样本见下方明细，建议针对性修正后再复测。' % rate
    else:
        verdict = '本轮测试通过率仅 %.1f%%，存在明显质量问题，建议按问题样本明细定位后重测。' % rate
    return ''.join(parts) + tail + '<br>' + verdict


def generate():
    meta, cases = load()
    counts = collections.Counter(c.get('status') for c in cases)
    dim_counter = collections.Counter()
    for c in cases:
        for d in c.get('error_dims', []):
            dim_counter[d] += 1
    avg_t = (sum(c.get('elapsed_sec', 0) for c in cases) / len(cases)) if cases else 0
    obs_n = sum(1 for c in cases if c.get('observations'))
    token_warn_cases = [c for c in cases if c.get('token_warning')]
    pass_cases = [c for c in cases if c['status'] == 'PASS']
    problem_cases = [c for c in cases if c['status'] != 'PASS']

    # 用例清单表
    rows = ''
    for c in cases:
        st = c['status']
        color = 'ok' if st == 'PASS' else ('bad' if st == 'FAIL' else 'warn')
        err_brief = '<br><span style="color:#8b949e;font-size:11px">%s</span>' % e(c['errors'][0]) if c.get('errors') else ''
        tok_mark = '<span class="%s">%d%s</span>' % (
            'warn' if c.get('token_warning') else '', c.get('token_gen', 0),
            ' ⚠' if c.get('token_warning') else '')
        rows += ('<tr><td>%s</td><td>%s</td><td>%s %s</td><td class="%s">%s</td>'
                 '<td>%s / %s</td><td>%s</td><td>%.0fs</td><td>%s</td></tr>' % (
                     e(c.get('case_id')), e(c.get('source')),
                     e(c.get('birth') or '-'), e(c.get('gender') or '-'),
                     color, st, c.get('field_count'), c.get('field_count_any'),
                     tok_mark, c.get('elapsed_sec', 0), err_brief or '-'))

    # 维度统计表
    dim_rows = ''
    for d in ['format', 'field', 'type', 'score', 'length', 'base', 'quality']:
        v = dim_counter.get(d, 0)
        dim_rows += '<tr><td>%s</td><td class="%s">%d</td></tr>' % (
            DIM_NAME[d], 'bad' if v else 'ok', v)

    # Token 接近上限告警（独立维度，不参与 PASS/FAIL 判定）
    tok_rows = ''
    for c in token_warn_cases:
        tw = c['token_warning']
        lvl = '触顶' if tw.get('level') == 'hit_limit' else '接近'
        tok_rows += ('<tr><td>%s</td><td>%s %s</td><td class="warn">%s</td>'
                     '<td>%d / %d</td><td>%.1f%%</td></tr>' % (
                         e(c.get('case_id')), e(c.get('birth')), e(c.get('gender')),
                         lvl, tw.get('gen_tokens', 0), tw.get('limit', 0),
                         tw.get('ratio', 0) * 100))
    if not tok_rows:
        tok_rows = '<tr><td colspan="5" class="ok">本轮无用例接近 token 上限</td></tr>'

    # 典型示例（取前 2 条 PASS）
    typ = ''
    for c in pass_cases[:2]:
        out_pretty = pretty(c.get('output_json'), limit=2600)
        typ += ('<div class="case"><div class="casehd">%s ｜ %s %s ｜ 耗时 %.0fs ｜ '
                '<span class="ok">PASS</span></div>' % (
                    e(c['case_id']), e(c.get('birth')), e(c.get('gender')), c.get('elapsed_sec', 0)))
        typ += '<div class="pair"><div class="col"><h4>入参（compact，完整）</h4><pre>%s</pre></div>' % pretty(c.get('input'))
        typ += '<div class="col"><h4>出参（解析后 JSON）</h4><pre>%s</pre></div></div>' % out_pretty
        typ += collapse('展开完整 ChatML prompt', pretty(c.get('prompt')))
        typ += collapse('展开模型原始出参（raw）', e(c.get('output_raw') or ''))
        typ += collapse('展开参考输出（expected）', pretty(c.get('expected'), limit=3000))
        if c.get('token_warning'):
            typ += '<div class="obs">⚠ Token 告警：%s</div>' % e(c['token_warning']['msg'])
        if c.get('observations'):
            typ += '<div class="obs">△ 观察：含口语开场白 %s</div>' % e('、'.join(c['observations']))
        typ += '</div>'

    # 问题样本
    prob = ''
    for c in problem_cases:
        prob += ('<div class="case badcase"><div class="casehd">%s ｜ %s %s ｜ 耗时 %.0fs ｜ '
                 '<span class="%s">%s</span></div>' % (
                     e(c['case_id']), e(c.get('birth')), e(c.get('gender')), c.get('elapsed_sec', 0),
                     'bad' if c['status'] == 'FAIL' else 'warn', e(c['status'])))
        prob += '<div class="errlist"><b>执行状态 / 异常：</b><ul>%s</ul></div>' % ''.join(
            '<li>%s</li>' % e(x) for x in (c.get('errors') or ['（无错误信息）']))
        if c.get('token_warning'):
            prob += '<div class="obs">⚠ Token 告警：%s</div>' % e(c['token_warning']['msg'])
        prob += collapse('展开入参', pretty(c.get('input')))
        prob += collapse('展开出参（纯解析，%s 字段）' % c.get('field_count_any'), pretty(c.get('parsed_any'), limit=3000))
        prob += collapse('展开原始出参（raw）', e(c.get('output_raw') or ''))
        if c.get('exception'):
            prob += collapse('展开异常堆栈', e(c['exception']))
        prob += '</div>'
    if not prob:
        prob = '<div class="empty">本轮无问题样本，全部用例通过。</div>'

    idxs = meta.get('sampled_indices', [])
    now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    limits_s = '、'.join('%s≤%d' % (k, v) for k, v in LIMITS.items())

    doc = '''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>模型随机抽样测试报告</title>
<style>
:root{--bg:#0d1117;--card:#161b22;--bd:#30363d;--gold:#e0b854;--txt:#e6edf3;--mut:#8b949e;--ok:#3fb950;--bad:#f85149;--warn:#d29922;--blue:#79c0ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font-family:"Microsoft YaHei",sans-serif;padding:32px;line-height:1.75;font-size:15px}
.wrap{max-width:1180px;margin:0 auto}h1{color:var(--gold);font-size:30px;margin:0 0 6px}
h4{margin:0 0 8px;color:var(--gold);font-size:14px}
.sub{color:var(--mut);font-size:14px;margin-bottom:26px}
.card{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:24px 28px;margin-bottom:22px}
h2{color:var(--gold);font-size:19px;margin:0 0 16px;border-left:3px solid var(--gold);padding-left:11px}
.grid{display:grid;grid-template-columns:repeat(6,1fr);gap:14px}
.k{background:#0d1117;border:1px solid var(--bd);border-radius:9px;padding:16px}
.k .lab{color:var(--mut);font-size:13px}.k .val{color:var(--gold);font-size:24px;font-weight:bold;margin-top:5px}
table{width:100%%;border-collapse:collapse;font-size:14px}th,td{padding:10px 11px;border-bottom:1px solid var(--bd);text-align:left;vertical-align:top}
th{color:var(--gold);font-weight:normal;background:#0d1117}
.ok{color:var(--ok)}.bad{color:var(--bad)}.warn{color:var(--warn)}
code{color:var(--blue)}pre{background:#0d1117;border:1px solid var(--bd);border-radius:7px;padding:12px;color:#c9d1d9;font-size:12.5px;overflow:auto;white-space:pre-wrap;word-break:break-all;margin:0;max-height:520px}
.note{color:var(--mut);font-size:13px;margin-top:12px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:12px}
.col{background:#0d1117;border:1px solid var(--bd);border-radius:8px;padding:12px}
.case{background:#0d1117;border:1px solid var(--bd);border-radius:9px;padding:16px;margin-bottom:16px}
.badcase{border-color:#5a2b2b}.casehd{font-weight:bold;color:var(--gold);font-size:15px;margin-bottom:10px}
.errlist{color:var(--bad);font-size:13px;margin-bottom:10px}.errlist ul{margin:6px 0 0;padding-left:22px}
details{margin-top:9px;border-top:1px solid var(--bd);padding-top:9px}
summary{cursor:pointer;color:var(--blue);font-size:13px}
.obs{color:var(--warn);font-size:12px;margin-top:8px}
.empty{color:var(--mut);text-align:center;padding:30px}
.tag{display:inline-block;background:#1f2937;border:1px solid var(--bd);border-radius:5px;padding:2px 8px;margin:2px;font-size:12px;color:var(--blue)}
</style></head><body><div class="wrap">
<h1>模型随机抽样测试报告</h1>
<div class="sub">生成时间 %(now)s ｜ 基座 %(model)s ｜ adapter %(adapter)s ｜ 校验真源 json_schema.py ｜ 字数上限 %(limits)s<br>
评估口径：prompt 指纹 <code>%(pf)s</code> ｜ token 上限 %(toklimit)d ｜ 告警阈值 %(warnd).0f%% ｜ 解码 do_sample=False（确定性）</div>

<div class="card"><h2>一、样本数量与抽取方式</h2><div class="grid">
<div class="k"><div class="lab">样本池总数</div><div class="val">%(pool_total)s</div></div>
<div class="k"><div class="lab">抽取样本数</div><div class="val">%(n)s</div></div>
<div class="k"><div class="lab">随机种子</div><div class="val">%(seed)s</div></div>
<div class="k"><div class="lab">样本来源</div><div class="val">%(source)s</div></div>
<div class="k"><div class="lab">平均耗时</div><div class="val">%(avg).0fs</div></div>
</div><div class="note"><b>抽取方式：</b>%(sampling)s<br>
<b>命中索引：</b>%(idxs)s<br>
<b>说明：</b>固定种子后可完整复现同一批用例；每条样本均记录完整入参（compact + ChatML prompt）、原始出参（raw）、解析出参、执行状态与异常信息，逐条落盘于 <code>logs/model_test_cases.jsonl</code>。</div></div>

<div class="card"><h2>二、通过 / 失败统计</h2><div class="grid">
<div class="k"><div class="lab">PASS</div><div class="val ok">%(pass_n)d</div></div>
<div class="k"><div class="lab">FAIL</div><div class="val bad">%(fail_n)d</div></div>
<div class="k"><div class="lab">ERROR</div><div class="val warn">%(err_n)d</div></div>
<div class="k"><div class="lab">通过率</div><div class="val">%(rate).1f%%</div></div>
<div class="k"><div class="lab">口语观察项</div><div class="val warn">%(obs_n)d</div></div>
<div class="k"><div class="lab">Token 告警</div><div class="val warn">%(tokwarn_n)d</div></div>
</div>
<table style="margin-top:16px"><tr><th>校验维度（命中用例数）</th><th>数量</th></tr>%(dim_rows)s</table>
<h4 style="margin-top:18px">Token 接近上限告警（独立维度，不参与 PASS / FAIL 判定）</h4>
<table><tr><th>用例</th><th>生辰 / 性别</th><th>级别</th><th>生成 / 上限</th><th>占用率</th></tr>%(tok_rows)s</table>
<div class="note">状态定义：<span class="ok">PASS</span>=调用成功且全部校验通过；<span class="bad">FAIL</span>=调用成功但格式/字段/类型/分数/字数/回填/文本质量任一不达标；<span class="warn">ERROR</span>=调用过程抛异常（含堆栈）。口语观察项与 Token 告警均不参与判定，仅作记录；Token 触顶意味着输出可能被截断，是上一轮 3 条失败的根因，需重点监控。</div>
</div>

<div class="card"><h2>三、测试用例清单</h2>
<table><tr><th>用例</th><th>来源</th><th>生辰 / 性别</th><th>状态</th><th>字段(校验/解析)</th><th>Token</th><th>耗时</th><th>首条异常</th></tr>%(rows)s</table>
</div>

<div class="card"><h2>四、典型输入 / 输出示例（PASS 样本）</h2>%(typ)s
<div class="note">示例展示完整入参与出参；点击“展开”查看 prompt、原始出参与参考输出全文。</div></div>

<div class="card"><h2>五、问题样本（FAIL / ERROR）</h2>%(prob)s</div>

<div class="card"><h2>六、总体结论</h2><div>%(conclusion)s</div>
<div class="note">本报告由结构化记录自动生成；所有用例的完整入出参与异常堆栈可在 <code>logs/model_test_cases.jsonl</code> 逐条查阅，测试配置见 <code>logs/model_test_meta.json</code>。</div></div>

</div></body></html>
''' % {
        'now': e(now), 'model': e(meta.get('model_dir', '-')), 'adapter': e(meta.get('adapter_dir', '-')),
        'limits': e(limits_s), 'pool_total': meta.get('pool_total', len(cases)), 'n': meta.get('n', len(cases)),
        'seed': meta.get('seed', '-'), 'source': e(meta.get('source', '-')), 'avg': avg_t,
        'sampling': e(meta.get('sampling', '-')),
        'idxs': ''.join('<span class="tag">%d</span>' % i for i in idxs),
        'pass_n': counts.get('PASS', 0), 'fail_n': counts.get('FAIL', 0), 'err_n': counts.get('ERROR', 0),
        'rate': (100.0 * counts.get('PASS', 0) / len(cases)) if cases else 0,
        'obs_n': obs_n, 'dim_rows': dim_rows, 'rows': rows, 'typ': typ or '<div class="empty">无 PASS 样本</div>',
        'pf': e(meta.get('prompt_fingerprint', '-')),
        'toklimit': meta.get('max_new_tokens', 0),
        'warnd': float(meta.get('token_warn_ratio', 0.9) or 0.9) * 100,
        'tokwarn_n': len(token_warn_cases), 'tok_rows': tok_rows,
        'prob': prob, 'conclusion': conclusion(meta, cases, counts, dim_counter),
    }
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write(doc)
    print('测试报告已生成: %s' % REPORT_PATH)
    print('统计: PASS=%d FAIL=%d ERROR=%d 通过率=%.1f%%' % (
        counts.get('PASS', 0), counts.get('FAIL', 0), counts.get('ERROR', 0),
        (100.0 * counts.get('PASS', 0) / len(cases)) if cases else 0))
    return REPORT_PATH


if __name__ == '__main__':
    generate()
