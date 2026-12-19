# -*- coding: utf-8 -*-
"""
    text.py — 训练文本拼装（从 train_jsonout.py 抽出、去重统一）。

    ~~~ 作用
        to_text 把一条样本拼成 Qwen 三段对话文本；load_data 读 jsonl；
        write_train_jsonl 写 _train/_eval；build_prompt 出推理 prompt
        上下游 => builders.py 产出的 json_train.jsonl → 本文件转文本 → trainer(QLoRA)；
        early-check / eval / export 用 build_prompt

        关键概念
            1. 对话模板=<|im_start|>角色名\\n内容<|im_end|>，两个标记各是一个 token，
               不能改写或加空格

            2. 口径=schema 名（默认 s15，可切 s12/core），prompt 统一由 schema.loader.get_prompt 提供

        注意 => 改拼接顺序或标记=换训练口径，已训 adapter 会退化、历史数据要重转；
            训练与推理必须逐字同源
"""

import functools
import json
import os

from ..schema.loader import get_prompt


@functools.lru_cache(maxsize=8)
def _prompts(schema):
    """
    按 schema 名取 (SYSTEM_PROMPT, USER_TASK)，带缓存。

    schema 名不认识时由 loader 抛 KeyError。
    """
    return get_prompt(schema)


def _as_text(v):
    """
    兼容 str（c2 历史数据）与 dict（c3+）：dict 走紧凑 JSON，None 变空串。
    """
    # 紧凑 + 中文不转义，保证与 build_prompt 逐字同源
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False, separators=(',', ':'))
    return str(v or '')


def load_data(path, limit=0):
    """
    读 jsonl 训练集 → list[dict]；limit=0 不限，空行跳过。
    """
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def to_text(rec, schema='s15'):
    """
    样本 → Qwen 三段对话文本（system / user / assistant，以 assistant 的 <|im_end|> 收尾）。
    """
    SYSTEM_PROMPT, USER_TASK = _prompts(schema)
    # user 段 = 任务说明 + 空行 + 盘面
    user = USER_TASK + '\n\n' + _as_text(rec.get('input'))
    ans = _as_text(rec.get('output'))
    return ('<|im_start|>system\n' + SYSTEM_PROMPT + '<|im_end|>\n'
            '<|im_start|>user\n' + user + '<|im_end|>\n'
            '<|im_start|>assistant\n' + ans + '<|im_end|>')


def build_prompt(compact, schema='s15'):
    """
    推理 prompt：与 to_text 同源，只拼到 '<|im_start|>assistant\\n' 为止。
    compact 必须是 dict（函数内自己 dumps）；schema 须与训练时一致。
    """
    SYSTEM_PROMPT, USER_TASK = _prompts(schema)
    user = USER_TASK + '\n\n' + json.dumps(compact, ensure_ascii=False, separators=(',', ':'))
    return ('<|im_start|>system\n' + SYSTEM_PROMPT + '<|im_end|>\n'
            '<|im_start|>user\n' + user + '<|im_end|>\n'
            '<|im_start|>assistant\n')


def write_train_jsonl(rows, tmp_dir, schema='s15'):
    """
    写 _train.jsonl（全量）与 _eval.jsonl（开头 max(8, 2%) 条），返回 (train_path, eval_path)。
    每行 {"text": to_text(...)}，供 datasets.load_dataset 直接吃。
    """
    os.makedirs(tmp_dir, exist_ok=True)
    tp = os.path.join(tmp_dir, '_train.jsonl')
    ep = os.path.join(tmp_dir, '_eval.jsonl')
    with open(tp, 'w', encoding='utf-8') as f:
        for r in rows:
            # 不能加 indent，否则一条记录占多行、jsonl 失效
            f.write(json.dumps({'text': to_text(r, schema)}, ensure_ascii=False) + '\n')
    n_eval = max(8, int(len(rows) * 0.02))
    with open(ep, 'w', encoding='utf-8') as f:
        # 取开头而非随机抽，保证可复现
        for r in rows[:n_eval]:
            f.write(json.dumps({'text': to_text(r, schema)}, ensure_ascii=False) + '\n')
    return tp, ep
