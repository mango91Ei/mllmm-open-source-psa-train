# -*- coding: utf-8 -*-
"""
    loader.py — 出参 schema 统一加载器。

    ~~~ 作用
        get_schema / get_prompt / get_validator / normalize_name → 按名字取 core 或 s15 模块
        上下游 => data/text、data/builders、eval/early_check、export 都经它取 prompt 与校验器

        关键概念
            1. s12=基线口径（方位可写依据不足）；s15=方位松绑口径，也是当前默认

            2. json_schema / json_schema_s15 是历史脚本里的老模块名，保留做兼容

            3. 校验常量与函数始终来自 core，s15 只覆盖三段 prompt

        注意 => 改 DEFAULT_SCHEMA 等于全流水线口径切换，已训好的 adapter 会与新 prompt 不匹配，最高危；
        往注册表指向错的模块不会报错，只会让线上 prompt 悄悄退回旧口径
"""

from . import core as _core
from . import s15 as _s15

# 名字 → 模块；键必须小写，get_schema 会先转小写再查表
_REGISTRY = {
    's12': _core,
    'core': _core,
    'json_schema': _core,
    's15': _s15,
    'json_schema_s15': _s15,
}

# 默认口径：绝大多数调用方拿的就是它；改成非 s15 等于整条流水线退回旧口径
DEFAULT_SCHEMA = 's15'


def get_schema(name=DEFAULT_SCHEMA):
    """按名称返回 schema 模块对象（含 SYSTEM_PROMPT / USER_TASK / validate_text 等）。

    name 容忍大小写与首尾空格，空值走默认口径；名字非法抛 KeyError 并列出可用名字。
    """
    key = (name or DEFAULT_SCHEMA).strip().lower()
    if key not in _REGISTRY:
        raise KeyError('未知 schema=%r，可用: %s' % (name, ', '.join(sorted(_REGISTRY))))
    return _REGISTRY[key]


def get_prompt(name=DEFAULT_SCHEMA):
    """返回 (SYSTEM_PROMPT, USER_TASK) 一对提示词。

    两者必须同源，避免系统提示与用户任务配错口径。
    """
    m = get_schema(name)
    return m.SYSTEM_PROMPT, m.USER_TASK


def get_validator(fn_name='validate_text', name=DEFAULT_SCHEMA):
    """按函数名取校验函数（默认 validate_text；core 与 s15 同源同实现）。

    口径名非法抛 KeyError，函数名不存在抛 AttributeError，都不回退默认值。
    """
    return getattr(get_schema(name), fn_name)


def normalize_name(name):
    """把 5 个口径名压成 's15' / 'core' 两个标准名（供日志、目录名、报告用）。

    无法识别时回落 'core'，不抛异常。
    """
    key = (name or DEFAULT_SCHEMA).strip().lower()
    return 's15' if key in ('s15', 'json_schema_s15') else 'core'
