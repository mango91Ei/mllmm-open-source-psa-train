# -*- coding: utf-8 -*-
"""
    __init__.py — psa_ml_dl：紫微斗数 JSON 结构化解析模型训练工程（统一、去重、可复现）。

    ~~~ 作用
        包标记文件 + 全工程唯一版本号；入口 python -m psa_ml_dl --help
        上下游 => __init__ → __main__ → cli.main()；
        子包 schema/config/data/train/eval/fix/export 各管流水线一段

        关键概念
            1. 流水线=data 建数据+门禁 → train 训练 → early-check 早验收口 → eval 门禁 → export 上线

            2. 依赖两层：标准库（os/sys/json/re/argparse/hashlib/collections/functools/
               statistics/glob/shutil/copy/time/random）随 Python 装；第三方（torch/transformers/
               peft/trl/datasets/bitsandbytes/accelerate/safetensors/
               PyYAML）需 pip install -r requirements.txt

            3. 重依赖一律在函数内延迟导入，保证 --help / doctor 在没装 GPU 库的机器上也能跑

        注意 => 这里只放版本号，不加 import 与业务代码（避免启动变慢、循环导入）
"""
__version__ = '1.0.0'  # 唯一真相来源，cli.py 的 --version 读它
