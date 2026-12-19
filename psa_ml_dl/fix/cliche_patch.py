# -*- coding: utf-8 -*-
"""
    cliche_patch.py — 套句短串补丁（往 _CLICHE_SUBSTR 里补一条短串）。

    ~~~ 作用
        status 查是否已打、apply 插入短串行、revert 用备份整体还原
        上下游 => cli.py 的 cmd_cliche → run_cliche_patch(action)；改的是同目录
        deterministic_fix.py 这份线上共用源文件

        关键概念
            1. 套句短串=模型常写出的半句模板话（"借宫之星只作参照"），原清单只有完整句，
            短句会漏匹配

            2. 幂等=apply 重复执行不重复插入

            3. 文本锚点=按 ANCHOR 那行文字定位插入点

            4. 备份=TARGET + '.bak.cliche'，只备份一次，否则 revert 回不到原版

        注意 => apply 会让所有版本的输出文案立即变化，属人工决定何时应用的开关；
        退出码 0 成功 / 2 无备份 / 3 找不到锚点；未知子命令返回 0
"""

import os
import shutil

# 目标文件固定为本文件旁边的 deterministic_fix.py，用 __file__ 相对定位，换机器也不用改
TARGET = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'deterministic_fix.py')
BAK = TARGET + '.bak.cliche'
SHORT = '借宫之星只作参照'
# 锚点必须与 TARGET 里那行完全一致（含空格与左括号），格式一变补丁就失效
ANCHOR = '_CLICHE_SUBSTR = ('
# 插入行：缩进 + 引号 + 短串 + 行尾注释 + 换行，按目标文件格式手工拼成，一个字都不能改
INSERT = "    '" + SHORT + "',  # cliche_patch：句中短串也要清除（原完整串漏匹配）\n"


def status():
    """短串是否已在清单里（True=已应用）。"""
    src = open(TARGET, encoding='utf-8').read()
    # 要求带引号且整行都在，避免"文中恰好提到这几个字"被误判成已插入
    already = ("'%s'" % SHORT) in src and INSERT.strip() in src
    return already


def apply():
    """插入短串行，返回退出码 0 成功 / 3 找不到锚点。"""
    src = open(TARGET, encoding='utf-8').read()
    if status():
        print('补丁已存在，无需重复应用')
        return 0
    # 锚点不在就停手，避免"replace 没命中却照样写回并返回 0"的静默失败
    if ANCHOR not in src:
        print('未找到锚点 %r，中止' % ANCHOR)
        return 3
    # 已有备份就不覆盖，否则备份变成"已打补丁版"，revert 永远回不到原版
    if not os.path.exists(BAK):
        shutil.copy(TARGET, BAK)
        print('已备份原文件 ->', BAK)
    # 只替换第一处，保证改的是真正的定义行
    new = src.replace(ANCHOR + '\n', ANCHOR + '\n' + INSERT, 1)
    open(TARGET, 'w', encoding='utf-8').write(new)
    print('补丁已应用；请重跑早验/eval 确认套句=0')
    return 0


def revert():
    """用备份整体覆盖还原，返回 0 成功 / 2 无备份。"""
    if not os.path.exists(BAK):
        print('无备份，无法还原')
        return 2
    # 整体覆盖：幂等且彻底，但会冲掉 apply 之后别人对 TARGET 的其它手改
    shutil.copy(BAK, TARGET)
    print('已从 %s 还原' % BAK)
    return 0


def run_cliche_patch(action):
    """按 action 分发到 status / apply / revert，原样透传退出码（未知动作返回 0）。"""
    if action == 'status':
        print('套句短串补丁已应用:', status(), '| 目标:', TARGET)
        return 0
    if action == 'apply':
        return apply()
    if action == 'revert':
        return revert()
    return 0
