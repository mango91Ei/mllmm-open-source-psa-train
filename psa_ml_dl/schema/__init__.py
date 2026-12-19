# -*- coding: utf-8 -*-
"""
    __init__.py — schema 子包门牌，纯文档零代码。

    ~~~ 作用
        无对外 API，只标志本目录是包 → 让 loader.py 能相对导入 core / s15
        上下游 => loader.py 的 from . import core 依赖它；删掉本文件则全链路 ImportError

        关键概念
            1. 包=目录下有 __init__.py 才能被 import

            2. core=字段与校验真源；s15=只换 prompt 的松绑版，校验整包复用 core

            3. 校验逻辑只有一份，两个口径不可能各说各话

        注意 => 不要在这里加 import 或执行语句，否则 import 子包会带副作用、易循环导入
"""
