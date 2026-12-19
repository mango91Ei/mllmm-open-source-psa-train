# -*- coding: utf-8 -*-
"""
    builders.py — 训练数据构建 + 门禁（合并 s20 / s21 / s22 三代逻辑）。

    ~~~ 作用
        run_build(stage, cfg, confirm) → (report, safe)，stage ∈ {'s20','s21','s22'}
        上下游 => cli 调用 run_build；产物 json_train.jsonl + report.json → data/text.py 转文本 → trainer

        关键概念
            1. safe=门禁结果，False 时一个字节都不写，CLI 据此 exit 2

            2. 三代只改 PARSE 那 7 个散文段，其余字段（盘面事实）原样透传

            3. 字数涨幅门禁 chars_delta_pct < 8。用于卡住 S21/S22 的替换失控

        注意 => 改 PARSE / FOUR / CLICHE / 正则 / 字段顺序。三代同时变。adapter 必须重训
"""

import os
import re
import json
import hashlib
import collections

from ..fix import deterministic_fix as DF
from ..schema.loader import get_schema


# 共用常量（与原三份 build 脚本逐字一致）
# 只统计这 7 个散文段：其余字段是盘面事实，属于抄写，不出文风问题
PARSE = ['事业解析', '健康解析', '婚姻解析', '财运解析', '当前十年大运解析', '命格总览', '适合方位']
# 顺序即 S22 总述句的排列顺序，别改
FOUR = ['化禄', '化权', '化科', '化忌']
# 套句黑名单，逐字匹配，改一个字就失效
CLICHE = ['证据支持则靠节奏对齐不逐句讲理', '方案反复两轮仍不定即换决策人',
          '遇事反复三次仍无定论即停手复核', '借宫之星只作参照']
# 复述句模式：「短星名落短宫名，因…，故…上」
REPHRASE = re.compile(r'^.{1,6}落.{1,6}[，,].{0,2}因[^，。]{2,12}[，,]故.{0,20}上')

# S22 专用：总述句前缀 / 句尾 / 评分尾句定位
LEAD = '四化引动：'
TAIL = '。'
SCORE_TAIL = re.compile(r'(评\s*[\d.]+\s*分。?)\s*$')


def _md5(s):
    """算 md5 十六进制指纹（32 位）。"""
    return hashlib.md5(s.encode('utf-8')).hexdigest()


def _load_json_field(v):
    """拆"套了一层字符串的 JSON"：是 str 就 parse，已是 dict 原样返回。"""
    return json.loads(v) if isinstance(v, str) else v


def _load_rows(src):
    """读源 jsonl → [(input_dict, output_dict), ...]，空行跳过。"""
    rows = []
    with open(src, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append((_load_json_field(r['input']), _load_json_field(r['output'])))
    return rows


def _load_eval_md5(eval_path):
    """读评估集盘面的 md5 集合，用于泄漏检测；路径为空或文件不存在返回空集合（不是 None）。
    指纹口径：json.dumps(..., ensure_ascii=False, sort_keys=True) 再算 md5，调用处必须同口径。
    """
    s = set()
    if not eval_path or not os.path.exists(eval_path):
        return s
    with open(eval_path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            s.add(_md5(json.dumps(_load_json_field(r['input']), ensure_ascii=False, sort_keys=True)))
    return s


def _base_of(io):
    """挑出 validate_text 要的 4 个键：性别改名命主性别，出生截前 16 位，缺字段给空串。"""
    return {'农历生辰': io.get('农历生辰', ''), '命主性别': io.get('性别', ''),
            '命主生辰': str(io.get('出生', ''))[:16], '四柱信息': io.get('四柱信息', '')}


def _sihua_full_count(io, oo, segs=PARSE):
    """数 segs 里出现了几个「星名+化X」完整写法（0~4，同词重复只算 1）。
    传 ['命格总览'] 可只看总览段；这是 S21/S22 的核心指标。
    """
    whole = ' '.join(str(oo.get(f, '')) for f in segs)
    # 用空格拼接，避免两段首尾拼出假命中
    n = 0
    for k in FOUR:
        star = str(io.get(k, '') or '').strip()
        if star and (star + k) in whole:
            n += 1
    return n


def _count_cliche_rephrase(oo):
    """返回 7 段里的 (套句命中数, 复述句条数)，S21/S22 要求两者都为 0。"""
    cliche = rephrase = 0
    for seg in PARSE:
        t = str(oo.get(seg, ''))
        cliche += sum(1 for c in CLICHE if c in t)
        # 复述句正则带 ^ 锚点，必须逐句判断
        for s in re.split(r'(?<=[。；！？])', t):
            if REPHRASE.search(s.strip()):
                rephrase += 1
    return cliche, rephrase


def _finalize(out_rows, report, dst, report_path, confirm):
    """写盘：数据 jsonl（一行一条）+ 报告 JSON（indent=2）。
    safe 由各 build_s2x 自己算，调用方只在 confirm and safe 时才进来；report_path 必须带目录，空串会让 makedirs 抛错。
    """
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, 'w', encoding='utf-8') as f:
        for r in out_rows:
            # 不能加 indent，否则一条样本跨多行
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    json.dump(report, open(report_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)


# S20：去套句 / 去复述，只删不生成（复用 deterministic_fix 的 refine_prose / diversify_liuzhu）
def build_s20(src, eval_path, dst, report_path, confirm=False):
    """S20：对源数据去套句 / 去复述，统计前后指标并过门禁。
    eval_path 未使用（只为与 s21/s22 保持同签名）。
    """
    # 改的是 deterministic_fix 的模块级开关，两个算法都在里面
    DF.PROSE_REFINE_ON = True
    DF.REPHRASE_DEDUP_ON = True
    rows = _load_rows(src)
    rep = {'src_rows': len(rows), 'parse_fields': PARSE,
           'cliche_before': 0, 'cliche_after': 0,
           'rephrase_before': 0, 'rephrase_after': 0,
           'deleted_sentences': 0, 'chars_before': 0, 'chars_after': 0,
           'validate_fail': [], 'empty_seg_after': 0}
    out_rows = []
    for i, (io, oo) in enumerate(rows):
        for seg in PARSE:
            # before 基线：字数 + 套句 + 复述句
            rep['chars_before'] += len(str(oo.get(seg, '')))
            rep['cliche_before'] += sum(1 for c in CLICHE if c in str(oo.get(seg, '')))
            for s in re.split(r'(?<=[。；！？])', str(oo.get(seg, ''))):
                if REPHRASE.search(s.strip()):
                    rep['rephrase_before'] += 1
        work = {k: str(oo.get(k, '')) for k in PARSE}
        # 两个函数都就地改 work，所以先复制成独立字典
        _changed, deleted = DF.refine_prose(work, None)
        _lz = DF.diversify_liuzhu(work)
        rep['deleted_sentences'] += deleted
        new_oo = dict(oo)
        for seg, txt in work.items():
            new_oo[seg] = txt
        for seg in PARSE:
            # after：字数、残留套句 / 复述句、空段报警
            rep['chars_after'] += len(str(new_oo.get(seg, '')))
            rep['cliche_after'] += sum(1 for c in CLICHE if c in str(new_oo.get(seg, '')))
            for s in re.split(r'(?<=[。；！？])', str(new_oo.get(seg, ''))):
                if REPHRASE.search(s.strip()):
                    rep['rephrase_after'] += 1
            if not str(new_oo.get(seg, '')).strip():
                rep['empty_seg_after'] += 1
        ok, _, errs = get_schema('s12').validate_text(json.dumps(new_oo, ensure_ascii=False),
                                                      base=_base_of(io))
        if not ok:
            rep['validate_fail'].append({'i': i, 'errs': errs[:3]})
        ordered = {k: new_oo.get(k, '') for k in get_schema('s12').FIELD_ORDER}
        out_rows.append({'input': json.dumps(io, ensure_ascii=False),
                         'output': json.dumps(ordered, ensure_ascii=False)})
    rep['validate_fail_n'] = len(rep['validate_fail'])
    # 门禁：套句归零 且 校验失败为 0 且 无空段
    safe = (rep['cliche_after'] == 0 and rep['validate_fail_n'] == 0
            and rep['empty_seg_after'] == 0)
    if confirm and safe:
        _finalize(out_rows, rep, dst, report_path, confirm)
    return rep, safe


# S21：把「紫微坐守」这类裸星名补成「紫微化权坐守」，只补每段第一次出现
def _enhance_sihua_s21(oo, io):
    """把 7 段的「<星名>坐守」补成「<星名><化X>坐守」，就地改 oo，返回 (oo, 补了几处)。
    (?<!化) 防重复补标，count=1 每段只补第一处，对已写全的数据幂等。
    """
    added = 0
    for seg in PARSE:
        t = str(oo.get(seg, ''))
        for lab in FOUR:
            star = str(io.get(lab, '') or '').strip()
            if not star:
                continue
            pat = re.compile(r'(?<!化)' + re.escape(star) + r'坐守')
            if pat.search(t):
                t2 = pat.sub(star + lab + '坐守', t, count=1)
                if t2 != t:
                    t = t2
                    added += 1
        oo[seg] = t
    return oo, added


def build_s21(src, eval_path, dst, report_path, confirm=False):
    """S21：给「裸星名坐守」补四化标签，并过门禁（含 eval 泄漏检测）。"""
    rows = _load_rows(src)
    eval_md5 = _load_eval_md5(eval_path)
    rep = {'src_rows': len(rows), 'eval_md5_n': len(eval_md5), 'leak_n': 0,
           'sihua_full_before': 0, 'sihua_full_after': 0,
           'cliche_after': 0, 'rephrase_after': 0, 'empty_seg_after': 0,
           'validate_fail': [], 'sihua_added_total': 0,
           'case_added_hist': collections.Counter(),
           'chars_before': 0, 'chars_after': 0}
    out_rows = []
    for i, (io, oo) in enumerate(rows):
        if _md5(json.dumps(io, ensure_ascii=False, sort_keys=True)) in eval_md5:
            rep['leak_n'] += 1
        rep['sihua_full_before'] += _sihua_full_count(io, oo)
        for seg in PARSE:
            rep['chars_before'] += len(str(oo.get(seg, '')))
        new_oo, added = _enhance_sihua_s21(oo, io)
        rep['sihua_added_total'] += added
        rep['case_added_hist'][added] += 1
        rep['sihua_full_after'] += _sihua_full_count(io, new_oo)
        cl, rp = _count_cliche_rephrase(new_oo)
        rep['cliche_after'] += cl
        rep['rephrase_after'] += rp
        for seg in PARSE:
            rep['chars_after'] += len(str(new_oo.get(seg, '')))
            if not str(new_oo.get(seg, '')).strip():
                rep['empty_seg_after'] += 1
        ok, _, errs = get_schema('s12').validate_text(json.dumps(new_oo, ensure_ascii=False),
                                                      base=_base_of(io))
        if not ok:
            rep['validate_fail'].append({'i': i, 'errs': errs[:3]})
        ordered = {k: new_oo.get(k, '') for k in get_schema('s12').FIELD_ORDER}
        out_rows.append({'input': json.dumps(io, ensure_ascii=False),
                         'output': json.dumps(ordered, ensure_ascii=False)})
    rep['validate_fail_n'] = len(rep['validate_fail'])
    rep['chars_delta_pct'] = round((rep['chars_after'] / max(1, rep['chars_before']) - 1) * 100, 2)
    full_total = rep['src_rows'] * len(FOUR)
    rep['sihua_full_before_pct'] = round(rep['sihua_full_before'] / full_total * 100, 2)
    rep['sihua_full_after_pct'] = round(rep['sihua_full_after'] / full_total * 100, 2)
    # Counter 转普通 dict 并按补标处数升序，报告里读起来才顺
    rep['case_added_hist'] = dict(sorted(rep['case_added_hist'].items()))
    # 门禁：泄漏 / 校验失败 / 套句 / 复述 / 空段 全为 0，完整度不倒退，字数涨幅 < 8%
    safe = (rep['leak_n'] == 0 and rep['validate_fail_n'] == 0
            and rep['cliche_after'] == 0 and rep['rephrase_after'] == 0
            and rep['empty_seg_after'] == 0
            and rep['sihua_full_after'] >= rep['sihua_full_before']
            and rep['chars_delta_pct'] < 8)
    if confirm and safe:
        _finalize(out_rows, rep, dst, report_path, confirm)
    return rep, safe


# S22：往命格总览注入「四化引动：…。」权威总述句，且「评 X 分」仍是全段最后一句
def _build_sihua_sentence_s22(io):
    """从 io['四化落宫'] 抽「N化X落Y」片段，去重后按 禄→权→科→忌 排成一句总述句。
    返回 (句子或 None, 是否漏星)；缺字段或抽不出片段一律 (None, True)，不抛异常。
    """
    raw = str(io.get('四化落宫', '') or '').strip()
    if not raw:
        return None, True
    parts = []
    for seg in re.split(r'[、，,；;]', raw):
        seg = seg.strip()
        if not seg:
            continue
        m = re.match(r'^([\u4e00-\u9fa5]{1,3}化[禄权科忌])落([\u4e00-\u9fa5]{1,4})', seg)
        # 用 match 而非 search：必须从段首开始，顺手提到的半句不算
        if not m:
            continue
        # 重拼，丢掉原段尾巴（如「、主…」）
        phrase = m.group(1) + '落' + m.group(2)
        if phrase not in parts:
            parts.append(phrase)
    ordered = []
    for lab in FOUR:
        for p in parts:
            if lab in p and p not in ordered:
                ordered.append(p)
    if not ordered:
        return None, True
    sentence = LEAD + '、'.join(ordered) + TAIL
    # 体检：盘面里有的每颗化星都必须在这句里出现，漏一颗就算 bare
    bare = any((str(io.get(lab, '') or '').strip() + lab) not in sentence
               for lab in FOUR if str(io.get(lab, '') or '').strip())
    return sentence, bare


def _inject_sentence_s22(zong, sentence):
    """把总述句插到「评 X 分」之前；找不到评分句就直接追加到段尾。"""
    m = SCORE_TAIL.search(zong)
    if m:
        idx = m.start()
        return zong[:idx].rstrip() + sentence + zong[idx:]
    return zong.rstrip() + sentence


def build_s22(src, eval_path, dst, report_path, confirm=False):
    """S22：向命格总览注入四化总述句，并过门禁（含 eval 泄漏检测）。"""
    rows = _load_rows(src)
    eval_md5 = _load_eval_md5(eval_path)
    rep = {'src_rows': len(rows), 'eval_md5_n': len(eval_md5), 'leak_n': 0,
           'zong_full_before': 0, 'zong_full_after': 0, 'full_before': 0, 'full_after': 0,
           'inject_n': 0, 'skip_already_full': 0, 'bare_sentence_n': 0,
           'cliche_after': 0, 'rephrase_after': 0, 'empty_seg_after': 0,
           'validate_fail': [], 'chars_before': 0, 'chars_after': 0}
    out_rows = []
    for i, (io, oo) in enumerate(rows):
        if _md5(json.dumps(io, ensure_ascii=False, sort_keys=True)) in eval_md5:
            rep['leak_n'] += 1
        rep['full_before'] += _sihua_full_count(io, oo)
        rep['zong_full_before'] += _sihua_full_count(io, oo, ['命格总览'])
        for seg in PARSE:
            rep['chars_before'] += len(str(oo.get(seg, '')))
        zong = str(oo.get('命格总览', ''))
        if _sihua_full_count(io, oo, ['命格总览']) == 4:
            # 总览已写全 4 个四化，再注入就是重复，跳过
            rep['skip_already_full'] += 1
            new_zong = zong
        else:
            sentence, bare = _build_sihua_sentence_s22(io)
            if sentence is None:
                # 盘面缺「四化落宫」，拼不出句子，只能计数
                rep['bare_sentence_n'] += 1
                new_zong = zong
            else:
                if bare:
                    # 漏星也照写，只计数：报告要能反映修好数据源后会是什么样
                    rep['bare_sentence_n'] += 1
                new_zong = _inject_sentence_s22(zong, sentence)
                rep['inject_n'] += 1
        new_oo = dict(oo)
        new_oo['命格总览'] = new_zong
        rep['full_after'] += _sihua_full_count(io, new_oo)
        rep['zong_full_after'] += _sihua_full_count(io, new_oo, ['命格总览'])
        cl, rp = _count_cliche_rephrase(new_oo)
        rep['cliche_after'] += cl
        rep['rephrase_after'] += rp
        for seg in PARSE:
            rep['chars_after'] += len(str(new_oo.get(seg, '')))
            if not str(new_oo.get(seg, '')).strip():
                rep['empty_seg_after'] += 1
        ok, _, errs = get_schema('s12').validate_text(json.dumps(new_oo, ensure_ascii=False),
                                                      base=_base_of(io))
        if not ok:
            rep['validate_fail'].append({'i': i, 'errs': errs[:3]})
        ordered = {k: new_oo.get(k, '') for k in get_schema('s12').FIELD_ORDER}
        out_rows.append({'input': json.dumps(io, ensure_ascii=False),
                         'output': json.dumps(ordered, ensure_ascii=False)})
    rep['validate_fail_n'] = len(rep['validate_fail'])
    rep['chars_delta_pct'] = round((rep['chars_after'] / max(1, rep['chars_before']) - 1) * 100, 2)
    # 门禁：泄漏 / 校验失败 / 套句 / 复述 / 空段 / 漏星 全为 0，整体完整度不倒退，
    # 总览完整度必须严格变多，字数涨幅 < 8%
    safe = (rep['leak_n'] == 0 and rep['validate_fail_n'] == 0
            and rep['cliche_after'] == 0 and rep['rephrase_after'] == 0
            and rep['empty_seg_after'] == 0 and rep['bare_sentence_n'] == 0
            and rep['full_after'] >= rep['full_before']
            and rep['zong_full_after'] > rep['zong_full_before']
            and rep['chars_delta_pct'] < 8)
    if confirm and safe:
        _finalize(out_rows, rep, dst, report_path, confirm)
    return rep, safe


# 分发表：stage → 构建函数（存函数对象，不加括号）
_BUILDERS = {'s20': build_s20, 's21': build_s21, 's22': build_s22}


def run_build(stage, cfg, confirm=False):
    """按配置执行数据构建，原样返回对应 build_s2x 的 (report, safe)。

    stage 优先级：入参 > cfg['data']['build']['stage'] > 's22'，大小写不敏感；
    缺 source/dst/report 或 stage 不认识 → SystemExit（非 0 退出，不打印 traceback）。
    """
    b = cfg.get('data', {}).get('build', {})
    stage = (stage or b.get('stage') or 's22').lower()
    if stage not in _BUILDERS:
        raise SystemExit('不支持的数据构建阶段: %s（可用: %s）' % (stage, ', '.join(sorted(_BUILDERS))))
    src = b.get('source')
    dst = b.get('dst') or os.path.join(b.get('dst_dir', ''), 'json_train.jsonl')
    report_path = b.get('report')
    eval_path = b.get('eval_file') or cfg.get('data', {}).get('eval_file', '')
    if not src or not dst or not report_path:
        raise SystemExit('data.build 缺 source/dst/report 配置: %r' % b)
    return _BUILDERS[stage](src, eval_path, dst, report_path, confirm=confirm)
