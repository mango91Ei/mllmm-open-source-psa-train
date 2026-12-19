# -*- coding: utf-8 -*-
"""
    fix — 确定性收口层（模型输出后处理，纯规则、无随机性）。

    ~~~ 作用
        repair() 把坏 JSON 修成 16 字段标准结构，并按真值纠正可 100% 判定的错误
        上下游 => 推理端 eval/early_check.py 生成后调 repair；数据端 data/builders.py 调
        refine_prose / diversify_liuzhu 清语料

        关键概念
            1. 收口=生成之后用固定规则再改一遍，同输入必得同输出

            2. 基础字段=输入侧已算好的标准答案（农历生辰/性别/生辰/四柱），直接覆盖

            3. 套句=不含本盘信息的高频模板句；复述句=同义换壳重复句；两者只删不造

            4. 四化=化禄/化权/化科/化忌，解析里的因果依据

            5. 出口 repair / refine_prose / diversify_liuzhu → deterministic_fix.py（实现都在子模块）

            6. 出口 status / apply / revert → cliche_patch.py（可 apply/revert 的套句短串补丁）

        注意 => 本文件刻意不 import 任何模块，调用方必须写完整路径
        （from ..fix.deterministic_fix import repair）；本层输出直接进线上付费报告——只删不造、
        真值缺失就不动、修不动就原样返回
"""
