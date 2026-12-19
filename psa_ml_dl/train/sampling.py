# -*- coding: utf-8 -*-
"""
    sampling.py — 训练侧两类样本上采样（只改出现次数，不改内容）。

    ~~~ 作用
        四化引用样本、分数稀有取值样本各多复制几份，抬高它们在 loss 里的占比
        上下游 => 被 trainer.py 的 run_train() 在「读数据之后、K1 校验之前」调用

        关键概念
            1. 上采样=复制整条样本，factor=3 表示最终出现 3 次

            2. 众数塌缩=模型只会填最常见那个分数，靠上采样稀释

            3. 四化=化禄/化权/化科/化忌，input 点名且 output 真的引用的才算命中

        注意 => 倍数调太狠会对稀有样本过拟合；只复制不改字段，无 NaN / 错标签风险
"""

import json                        # 兼容老格式的字符串化 input/output
from collections import Counter    # 统计分数频次，用来找众数


def _as_obj(v):
    """把 input/output 安全转成字典：字符串先试 json 解析，失败返回 {}。

    下游因此可以无条件 .get()，不会因 None 崩掉。
    """
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return {}   # 不是合法 json 就当空
    return v if isinstance(v, dict) else {}   # None / 数字 / 列表都兜成 {}


def upweight_sihua(rows, factor):
    """四化引用上采样：output 真的点名引用了 input 里的四化星，就复制到 factor 份。

    返回 (新列表, 命中条数)；factor<=1 时原样返回。
    """
    if not factor or factor <= 1:
        return rows, 0   # 没开就原样返回，命中 0
    weighted = []
    n_up = 0
    for r in rows:
        inp = _as_obj(r.get('input'))
        # 四个四化键各取一颗星名，去空白，取不到给 ''
        stars = [str(inp.get(h, '') or '').strip() for h in ('化禄', '化权', '化科', '化忌')]
        stars = [s for s in stars if s]   # 丢掉没填的
        out = _as_obj(r.get('output'))
        # 解析文字拼成一串；空格防止两段边界粘连误匹配
        text = ' '.join(str(out.get(k, '')) for k in
                        ['事业解析', '健康解析', '婚姻解析', '财运解析', '命格总览',
                         '当前十年大运解析', '适合方位'])
        # 命中 = 文字里出现「星名+四化名」，如 input 紫微化科 → 找 '紫微化科'
        hit = sum(1 for s in stars if (s + '化禄' in text or s + '化权' in text or
                                       s + '化科' in text or s + '化忌' in text))
        weighted.append(r)                 # 先放基准 1 份
        if hit > 0:
            weighted.extend([r] * (factor - 1))   # 再补 factor-1 份，共 factor 份
            n_up += 1
    return weighted, n_up


def _score_of(r, key):
    """从样本 output 里取某个分数并转 float；取不到（缺失 / '暂无' / None）返回 None。

    None 不能换成 0，0 分是合法分数。
    """
    out = _as_obj(r.get('output'))
    try:
        return float(out[key])
    except Exception:
        return None


def score_balance(rows, keys=('事业分数', '健康分数'), factor=3, mode='rare'):
    """分数稀有度采样：非众数 / 稀有取值样本多复制几份，稀释众数梯度占比。

    mode='nonmode' 一律复制 factor 份；mode='rare' 越稀有复制越多。返回 (新列表, 统计)。
    """
    if factor <= 1:
        return rows, {}
    freq = {k: Counter() for k in keys}   # 每个维度一个独立计数器
    # 累计每个分数值出现几次
    for r in rows:
        for k in keys:
            v = _score_of(r, k)
            if v is not None:
                freq[k][v] += 1
    # 众数：出现最多的那个分数值；一个有效值都没有就是 None
    modes = {k: freq[k].most_common(1)[0][0] if freq[k] else None for k in keys}
    # 最高频次，算稀有度时当分母；空计数器兜底 1 防除零
    maxf = {k: max(freq[k].values()) if freq[k] else 1 for k in keys}

    weighted = []
    n_up = {k: 0 for k in keys}   # 每个维度各自统计上采样条数
    for r in rows:
        rep = 1   # 这条样本最终复制几份，默认不动
        for k in keys:
            v = _score_of(r, k)
            if v is None:
                continue   # 该维度没分数，跳过看下一个
            if mode == 'nonmode':
                if v != modes[k]:
                    # 不是众数就拉满；两个维度取要求较大者
                    rep = max(rep, factor)
                    n_up[k] += 1
            else:  # rare
                rk = factor - 1
                # 越不常见复制越多：按「比最高频次少多少」归一化后乘 rk
                # max(maxf[k]-1, 1) 兜底，避免频次全相同时除以零
                rare_w = 1 + int(round(rk * (maxf[k] - freq[k][v]) / max(maxf[k] - 1, 1)))
                rep = max(rep, max(1, rare_w))   # 至少 1 份，且取两维度较大者
                if rare_w > 1:
                    n_up[k] += 1
        weighted.extend([r] * rep)
    return weighted, {'modes': {k: modes[k] for k in keys}, 'n_up': n_up, 'total': len(weighted)}
