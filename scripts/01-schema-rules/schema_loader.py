# -*- coding: utf-8 -*-
"""
schema_loader.py — 出参 prompt 的统一加载器（支持 s15 方位松绑切换）
===================================================================
背景：SYSTEM_PROMPT 原本是 json_schema.py 单一真源，s12 线上与训练、验收、
推理所有脚本都直接 `from json_schema import SYSTEM_PROMPT`。s15 要松绑方位
规则，但不能改 json_schema.py（否则 s12 不可复现、线上漂移）。

方案：新增本加载器，按环境变量 PSA_SCHEMA_MODULE 决定加载哪个 schema：
  - 未设置 / 'json_schema'  → json_schema.py（s12 原行为，完全不变）
  - 'json_schema_s15'       → json_schema_s15.py（方位松绑）

用法（替换原来的直接 import）：
  from schema_loader import get_prompt, get_validator
  SYSTEM_PROMPT, USER_TASK = get_prompt()
  validate_text = get_validator('validate_text')

注意：字段/字数/分数等校验常量始终来自 json_schema（两 schema 同源），
      本加载器只负责切换 prompt 与提供校验函数，不改变门禁口径。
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

import os
import importlib

_DEFAULT = 'json_schema'
KEY = 'PSA_SCHEMA_MODULE'


def _schema():
    name = os.environ.get(KEY, '').strip() or _DEFAULT
    return importlib.import_module(name)


def get_prompt():
    """返回 (SYSTEM_PROMPT, USER_TASK)，按 PSA_SCHEMA_MODULE 切换。"""
    s = _schema()
    return s.SYSTEM_PROMPT, s.USER_TASK


def get_validator(name='validate_text'):
    """返回校验函数，两个 schema 同源，默认即 json_schema 的实现。"""
    return getattr(_schema(), name)


def current_schema():
    return os.environ.get(KEY, '').strip() or _DEFAULT


if __name__ == '__main__':
    sp, ut = get_prompt()
    print('当前 schema:', current_schema())
    print('SYSTEM 字符数:', len(sp))
    print('方位松绑:', '方位是独立可落地维度' in sp)
