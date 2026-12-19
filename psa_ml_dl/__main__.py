# -*- coding: utf-8 -*-
"""
    __main__.py — python -m psa_ml_dl 的入口，只把控制权交给 cli.main()。

    ~~~ 作用
        import sys、取 cli.main、用 sys.exit(main()) → 把返回值变成进程退出码
        上下游 => __init__.py → 本文件 → cli.main()；所有子命令都从这里进来

        关键概念
            1. python -m 包名 找的是包里的 __main__.py，不是 __init__.py

            2. __name__ == '__main__' 保证只有被直接执行时才跑，被 import 时无副作用

        注意 => 删掉 sys.exit 会让门禁失败伪装成成功（退出码 0/2/3/4 是 CI 判断依据）
"""

import sys

from .cli import main

if __name__ == '__main__':
    sys.exit(main())
