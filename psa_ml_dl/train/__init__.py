# -*- coding: utf-8 -*-
"""
    __init__.py — train 子包入口，零 import，只声明包身份。

    ~~~ 作用
        让 psa_ml_dl.train 可被 import，自身不引入任何重库
        上下游 => 上游 cli.py 按子命令分派；下游 trainer / sampling / callbacks / control /
            chunk_ce / lean_attn

        关键概念
            1. QLoRA=4bit 基座 + 只训 LoRA 外挂参数

            2. adapter=adapter_config.json + adapter_model.safetensors

            3. checkpoint=权重 + trainer_state.json，缺后者不能续训

        注意 => 保持零 import，否则每次 import 本包都会变慢甚至报错；
            重库都由各子模块内部延迟导入
"""
