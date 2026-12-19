# -*- coding: utf-8 -*-
"""
    __init__.py — eval 子包：早验与门禁报告。

    ~~~ 作用
        声明 eval 为包，本身不含可执行逻辑，只做结构说明
        上下游 => 上游 train 产出 LoRA adapter；下游 export 仅在门禁 PASS 后才执行

        关键概念
            1. early_check=抽 80 条逐条推理 + 收口 + 校验

            2. metrics=纯算分，出 N1~N14 与软门槛

            3. report=汇总诊断 + 门禁判定 + 跨代对比

        注意 => 门禁 FAIL 时 CLI 退出码 4，流水线不切换模型
"""

# 阅读顺序：本文件了解结构 → early_check 看数据怎么来 → metrics 看怎么算 → report 看怎么判。
# 三个模块的分工：
#   early_check.py  读基座 + adapter + 评估集，逐条推理，
#                   写 logs/<stage>_earlycheck_final.json = {"metrics": ..., "cases": [...]}
#   metrics.py      纯算分：输入 results 列表，输出 N1~N14 / soft_checks / soft_gate，不落盘
#   report.py       读 earlycheck json，用自己正则复算关键指标，判门禁，和 S19/S20/S21 并排对比，
#                   写 logs/<stage>_eval_report.json
#
# 硬红线（一条不过即整体 FAIL）：结构 16 字段全 PASS、基础字段回填 100%、
#   分数末句一致、token 触顶 = 0。
# 软门槛（质量水位线，不达标同样记 FAIL 并列 soft_fail_items）：
#   盘级 N2 >= 95%、N10 >= 97%、N8 >= 95% 等，阈值在 metrics.compute 的 checks 里。
# 盘级 N2 与星级 N2 口径不同：盘级=一票否决（每张盘必须全齐），
#   星级=平均（会被满分盘稀释，掩盖空盘），后者仅作参考。
#
# 口径铁律：老指标口径冻结，要改就新增编号（N11/N13/N14 即如此），
#   N4 被 N11 取代后降级为参考仍打印；门禁阈值改 configs/<stage>.yaml 的 eval.gate，
#   不要改代码默认值，否则历史各代的门槛被一起挪动，跨代不可比。
