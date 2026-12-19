#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""make_modelfile.py — 从 json_schema.SYSTEM_PROMPT 生成 Modelfile，防止提示词漂移。

背景：`Modelfile.wh-ai-psa.*` 里的 SYSTEM 是手抄的，`json_schema.py` 改了提示词后
模型里还是旧的（曾因此让模型一直照抄"退参李樵《紫藤心解》"）。本脚本以代码为准生成。

用法：
  python scripts/08-export/make_modelfile.py --gguf out/wh-ai-psa-s10-Q8_0.gguf --out Modelfile.wh-ai-psa.s10
  # 生成后用：ollama create wh-ai-psa:latest -f Modelfile.wh-ai-psa.s10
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

import os, sys, argparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from schema_loader import get_prompt  # PSA_SCHEMA_MODULE=json_schema_s15 时改用 s15 提示词

SYSTEM_PROMPT, _ = get_prompt()

TPL = '''FROM {gguf}

TEMPLATE """{{{{ if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
<|im_start|>assistant
"""

SYSTEM """{system}"""

PARAMETER temperature {temp}
PARAMETER top_p {topp}
PARAMETER num_predict {npred}
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', required=True)
    ap.add_argument('--out', default=os.path.join(ROOT, 'Modelfile.wh-ai-psa.generated'))
    ap.add_argument('--temperature', default='0')
    ap.add_argument('--top-p', default='1')
    ap.add_argument('--num-predict', default='4096')
    a = ap.parse_args()

    if not os.path.exists(a.gguf) and not a.gguf.replace('\\', '/').startswith('D:'):
        print('[警告] GGUF 不存在:', a.gguf)
    txt = TPL.format(gguf=a.gguf.replace('\\', '/'), system=SYSTEM_PROMPT,
                     temp=a.temperature, topp=a.top_p, npred=a.num_predict)
    open(a.out, 'w', encoding='utf-8', newline='\n').write(txt)
    print('已生成:', a.out)
    print('SYSTEM 长度: %d 字' % len(SYSTEM_PROMPT))
    print('下一步: ollama create <name> -f %s' % os.path.basename(a.out))


if __name__ == '__main__':
    main()
