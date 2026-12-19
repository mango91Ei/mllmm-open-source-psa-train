# -*- coding: utf-8 -*-
"""
    config.py — 配置加载（YAML，base + 阶段覆盖 + 占位符展开）。

    ~~~ 作用
        load_config / load_yaml / get / require → 先叠同目录 base.yaml，再展开 {xxx} 占位符
        上下游 => cli.py 用它读 --config，cfg 再传给 data / train / early-check / eval / export

        关键概念
            1. 递归合并=两边都是 dict 才下钻，列表与标量整块覆盖

            2. 占位符仅支持一层单占位，取值来自 paths 与注入的 config_dir / project_root /
               stage_name / tag

            3. require 缺项直接 SystemExit（退出码非 0），get 缺项返回默认值

        注意 => PROJECT_ROOT 算错一层就找不到 configs，而 load_yaml 对缺失文件静默返回 {}，
        表现为配置全失效；_expand 展开失败只留花括号不报错，路径里见到 { 就是没展开
"""

import os
import copy

import yaml

# 工程根：靠 __file__ 反推两层，写死路径换机器就跑不起来
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 默认配置目录 <工程根>/configs，命令行不给 --config 时来这里找
CONFIG_DIR = os.path.join(PROJECT_ROOT, 'configs')


def load_yaml(path):
    """
    读一个 YAML 文件返回 dict；文件不存在或内容为空都返回 {}。

    YAML 语法错误不兜，直接抛给调用方（快速失败）。
    """
    # 不存在就静默返回空字典：某阶段没有 base.yaml 是正常情况
    if not os.path.exists(path):
        return {}
    # 必须显式 utf-8：Windows 默认 GBK，中文配置会解码失败
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def _merge(base, override):
    """
    递归合并 dict；两边都是 dict 才下钻，标量/列表整块覆盖。

    全程深拷贝，改动不落到传入的两个 dict 上。
    """
    # 递归出口：只要有一边不是 dict，就没得逐键合并
    if not isinstance(base, dict) or not isinstance(override, dict):
        return copy.deepcopy(override)
    # 先深拷贝底稿，避免改到调用方的对象
    out = copy.deepcopy(base)
    for k, v in override.items():
        # 两边都是 dict 才递归下钻，否则整块替换
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge(out[k], v)
        else:
            # 列表也整块替换，不逐项合并（逐项语义含糊）
            out[k] = copy.deepcopy(v)
    return out


def _expand(obj, env):
    """
    字符串占位符 {key} 用 env 展开（仅一层、单占位）。

    找不到值时原样保留花括号，绝不抛异常。
    """
    if isinstance(obj, dict):
        return {k: _expand(v, env) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v, env) for v in obj]
    if isinstance(obj, str):
        try:
            return obj.format(**env)
        # 占位符写坏的三种情形，一律原样返回
        except (KeyError, IndexError, ValueError):
            return obj
    return obj


def load_config(path):
    """
    加载阶段配置；自动合并同目录 base.yaml；展开 {work_root} 等占位符。

    返回的 cfg 额外带 _config_path，require 报错时用它指出来源文件。
    """
    # 先转绝对路径：后面要和 base.yaml 的绝对路径比较
    path = os.path.abspath(path)
    name = os.path.splitext(os.path.basename(path))[0]
    base_path = os.path.join(os.path.dirname(path), 'base.yaml')
    cfg = {}
    # 传进来的就是 base.yaml 时跳过，避免自己合并自己
    if os.path.exists(base_path) and os.path.abspath(base_path) != path:
        cfg = load_yaml(base_path)
    cfg = _merge(cfg, load_yaml(path))
    # setdefault 逐层补缺，配置里已写的一律不覆盖
    cfg.setdefault('stage', {}).setdefault('name', name)

    # 允许环境变量 PSA_WORK_ROOT 覆盖工作根（跨机器最常改的一项），优先级最高
    if os.environ.get('PSA_WORK_ROOT'):
        cfg.setdefault('paths', {})['work_root'] = os.environ['PSA_WORK_ROOT']

    # paths 兼作占位符表，可互相引用；再注入 config_dir / project_root / stage_name / tag
    env = dict(cfg.get('paths', {}))
    env['config_dir'] = os.path.dirname(path)
    env['project_root'] = PROJECT_ROOT
    env['stage_name'] = cfg.get('stage', {}).get('name', name)
    # 没配 tag 就拼 name + '_ca'，保证总有可用值
    env['tag'] = cfg.get('stage', {}).get('tag', name + '_ca')
    cfg = _expand(cfg, env)
    # 记下来源文件（下划线键=内部元信息），require 报错时会打出来
    cfg['_config_path'] = path
    return cfg


def get(cfg, dotted, default=None):
    """
    点路径取值：get(cfg, 'paths.work_root')，取不到返回 default。
    """
    # 游标逐层下钻，任一层不是 dict 或键不存在就返回默认值
    cur = cfg
    for part in dotted.split('.'):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def require(cfg, dotted):
    """
    按点路径取必需配置，取不到立刻 SystemExit（进程退出码非 0）。

    报错信息带缺失键与来源配置文件。
    """
    v = get(cfg, dotted)
    # 用 is None 判断：0 和 False 都是合法配置值，不能写成 if not v
    if v is None or v == '':
        raise SystemExit('配置缺项: %s（config=%s）' % (dotted, cfg.get('_config_path')))
    return v
