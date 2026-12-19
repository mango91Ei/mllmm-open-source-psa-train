# -*- coding: utf-8 -*-
"""
    export — 导出与上线子包（fp16 合并 / GGUF 命令链 / Modelfile）。

    ~~~ 作用
        让 export 子包可被 import；实现全在同目录 export.py
        上下游 => cli.py 用 from .export import export as E，
        调 E.merge_fp16 / make_modelfile / print_export_plan

        关键概念
            1. adapter=训练产出的 LoRA 补丁

            2. fp16 真合并=把补丁焊进基座，得到可交付的完整模型

            3. GGUF=llama.cpp/ollama 用的模型文件格式

            4. Modelfile=ollama 的模型描述文件

            5. 门禁=不达标返回非 0（data 2 / doctor 3 / eval 与早验 4）；本子包不设门禁，
            只产文件、打印命令

        注意 => 本文件只有 docstring、没有 import——加 torch 之类会让 --help / doctor
        也被迫加载重依赖；export 恒返回 0，改线上 latest 的动作留给人工确认
"""
