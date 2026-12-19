# -*- coding: utf-8 -*-
"""
    cli.py — 统一入口 => 解析子命令、分派到各 cmd_xxx、把结果翻译成退出码。

    ~~~ 作用
        定义子命令与参数（build_parser）、各命令实现（cmd_*）、退出码约定
        上下游 => __main__.py → main() → cmd_* → data/train/eval/fix/export 各模块

        关键概念
            1. 子命令=data / train / early-check / eval / export / control / stages /
               cliche-patch / doctor

            2. 退出码 0 成功 / 2 data 门禁失败 / 3 doctor 缺项 / 4 eval 与早验门禁失败，
               供 CI 判断

            3. 点路径取值 get(cfg, 'paths.work_root') 等价 cfg['paths']['work_root']，
               缺键走默认值

            4. 子命令→处理函数由 set_defaults(func=...) 挂上，main 里一行 a.func(a) 完成分派

        注意 => 函数内的延迟导入不能挪到文件顶部，否则没装 torch 的机器连 --help / doctor
        都起不来；本文件只做分派与打印，业务逻辑不要写进来
"""

import argparse

import os

import sys

from .config import load_config, get, CONFIG_DIR

from . import __version__


def _load(args):
    """
    把 --config 读成合并后的配置字典，各 cmd_xxx 第一句都调它。
    """
    # 配置错就 fail fast，不 try/except
    return load_config(args.config)


def cmd_stages(args):
    """
    打印 S05→S22 训练时间线（configs/stages_history.yaml），纯展示、不写文件。
    """
    # 延迟导入 yaml：只有本命令需要，不拖慢其它命令
    try:
        import yaml
    except ImportError:
        raise SystemExit('需要 PyYAML: pip install pyyaml')

    p = os.path.join(CONFIG_DIR, 'stages_history.yaml')

    if not os.path.exists(p):
        raise SystemExit('缺少 %s' % p)

    # safe_load 不构造任意对象；空文件返回 None，用 or {} 兜住
    data = yaml.safe_load(open(p, encoding='utf-8')) or {}

    rows = data.get('stages', [])

    print('%-5s %-10s %-38s %-7s %-7s %-7s %s' %
          ('stage', 'date', 'goal', 'lr', 'epochs', 'maxlen', 'adapter'))

    for r in rows:
        print('%-5s %-10s %-38s %-7s %-7s %-7s %s' %
              (r.get('name', ''), r.get('date', ''), r.get('goal', ''),
               r.get('lr', ''), r.get('epochs', ''), r.get('max_len', ''),
               r.get('adapter', '')))

    print('\n共 %d 个阶段。详见 docs/TRAINING_OVERVIEW.md' % len(rows))


def cmd_data(args):
    """
    构建训练数据 + 门禁体检，返回 0 通过 / 2 门禁失败。

    默认 dry-run，加 --confirm 才落盘；门禁不过时一行文件都不写。
    """
    from .data.builders import run_build

    cfg = _load(args)

    # rep=各阶段统计报告，safe=门禁结论
    rep, safe = run_build(args.stage, cfg, confirm=args.confirm)

    print('=== DATA BUILD %s ===' % (args.stage or get(cfg, 'data.build.stage')))

    # 长列表只报条数，避免刷屏
    for k, v in rep.items():
        if isinstance(v, list) and len(v) > 2:
            print('  %s: %d 项' % (k, len(v)))
        elif isinstance(v, dict):
            print('  %s: %s' % (k, v))
        else:
            print('  %s: %s' % (k, v))

    print('\n门禁:', 'PASS' if safe else 'FAIL')

    if not safe:
        print('门禁未过 -> exit 2（不写文件）')
        return 2

    if not args.confirm:
        print('dry-run 通过（未写文件；加 --confirm 写入）')

    return 0


def cmd_train(args):
    """
    按配置启动 QLoRA 续训，恒返回 0；--dry-run 只校验配置与路径。

    训练失败会以异常形式让进程非 0 退出；好坏由 eval 门禁另判。
    """
    # trainer 内部要 torch/transformers/peft，故延迟导入
    from .train.trainer import run_train

    cfg = _load(args)

    run_train(cfg, dry_run=args.dry_run)
    return 0


def cmd_early_check(args):
    """
    抽样推理 + 收口 + 校验，返回 0 通过 / 4 早验门禁失败。
    """
    from .eval.early_check import run_early_check

    cfg = _load(args)

    # 六参全用关键字传；n/seed/adapter 为 None 时由下游取配置
    m = run_early_check(cfg, n=args.n, seed=args.seed, adapter=args.adapter,
                        out=args.out, src=args.src)

    # 与 eval 共用退出码 4：外层脚本看到 4 就知道模型不能上线
    return 0 if m.get('gate') == 'PASS' else 4


def cmd_eval(args):
    """
    汇总早验结果做盘级 N2 门禁，返回 0 通过 / 4 失败。
    """
    from .eval.report import run_report

    cfg = _load(args)

    # rep=报告字典，ok=门禁结论，out=实际写出的路径
    rep, ok, out = run_report(cfg, early_path=args.early, out=args.out)

    return 0 if ok else 4


def cmd_control(args):
    """
    训练进程 pause / resume / status / resume-info，恒返回 0。
    """
    from .train.control import run_control

    cfg = _load(args)

    # getattr 兜底：pid 只在 control 子命令上定义过
    run_control(args.action, cfg, pid=getattr(args, 'pid', '') or '')
    return 0


def cmd_export(args):
    """
    按开关执行 fp16 合并 / 生成 Modelfile / 打印上线链，恒返回 0。
    """
    # 包名与模块名都叫 export，只能写 from .export import export as E
    from .export import export as E

    cfg = _load(args)

    # --merge-plan 与 --merge-run 同一个函数，只差 run=
    if args.merge_run or args.merge_plan:
        E.merge_fp16(cfg, run=args.merge_run)

    # gguf/out 为 None 时用配置里的默认值兜底
    if args.modelfile:
        E.make_modelfile(cfg, gguf=args.gguf, out=args.out)

    if args.plan:
        E.print_export_plan(cfg)

    # 一个开关都没给就打印上线计划，充当说明书
    if not (args.merge_run or args.merge_plan or args.modelfile or args.plan):
        E.print_export_plan(cfg)
    return 0


def cmd_cliche(args):
    """
    套句短串补丁 status / apply / revert，原样透传下游退出码（0/2/3）。
    """
    from .fix.cliche_patch import run_cliche_patch

    # 本命令不需要配置，故不调 _load
    return run_cliche_patch(args.action)


def cmd_doctor(args):
    """
    体检配置、关键路径与 GPU，返回 0 全 OK / 3 有缺项。
    """
    cfg = _load(args)

    print('config:', cfg.get('_config_path'))
    print('schema:', cfg.get('schema'))
    print('stage :', get(cfg, 'stage.name'), '| tag:', get(cfg, 'stage.tag'))

    # 每项都要有标志文件才算目录真的存在；取值兜 '' 让 exists 返回 False 而非抛错
    checks = {
        'base_model(config.json)': os.path.exists(os.path.join(get(cfg, 'paths.base_model', ''), 'config.json')),
        'init_adapter(adapter_config.json)': os.path.exists(os.path.join(get(cfg, 'stage.init_adapter', ''), 'adapter_config.json')),
        'train_file': os.path.exists(get(cfg, 'data.train_file', '') or ''),
        'eval_file(early_check)': os.path.exists(get(cfg, 'early_check.src', '') or ''),
        'work_root': os.path.exists(get(cfg, 'paths.work_root', '') or ''),
    }

    for k, v in checks.items():
        print('  [%-34s] %s' % (k, 'OK' if v else 'MISSING'))

    # torch 是可选依赖：没装也要能看完上面几项
    try:
        import torch
        print('  torch:', torch.__version__, '| cuda:', torch.cuda.is_available())
    except Exception as e:
        print('  torch: (未安装/导入失败)', e)

    return 0 if all(checks.values()) else 3


def build_parser():
    """
    构建 argparse 解析器：只定义子命令/参数/帮助文案，不做解析。
    """
    # prog 决定帮助里的程序名（不写会被猜成难看的 __main__.py）
    p = argparse.ArgumentParser(
        prog='python -m psa_ml_dl',
        description='PSA 紫微斗数 JSON 解析模型 · 统一训练工程（S05→S22 去重合并版）')

    p.add_argument('--version', action='version', version=__version__)

    # required=True 防止"不带子命令也算成功"
    sub = p.add_subparsers(dest='cmd', required=True)

    s = sub.add_parser('stages', help='列出历史训练阶段时间线')
    s.set_defaults(func=cmd_stages)

    s = sub.add_parser('data', help='构建训练数据（默认 dry-run，--confirm 写文件）')
    s.add_argument('--config', required=True)
    s.add_argument('--stage', default=None, help='s20/s21/s22（默认取 config data.build.stage）')
    s.add_argument('--confirm', action='store_true')
    s.set_defaults(func=cmd_data)

    s = sub.add_parser('train', help='按配置启动训练（--dry-run 只校验配置与路径）')
    s.add_argument('--config', required=True)
    s.add_argument('--dry-run', action='store_true')
    s.set_defaults(func=cmd_train)

    s = sub.add_parser('early-check', help='早验：对 adapter 逐条推理 + 收口 + validate')
    s.add_argument('--config', required=True)
    # default=None 表示"没给就用配置里的默认值"
    s.add_argument('--n', type=int, default=None)
    s.add_argument('--seed', type=int, default=None)
    s.add_argument('--adapter', default=None)
    s.add_argument('--src', default=None)
    s.add_argument('--out', default=None)
    s.set_defaults(func=cmd_early_check)

    s = sub.add_parser('eval', help='早验诊断 + 门禁判定（盘级 N2）')
    s.add_argument('--config', required=True)
    s.add_argument('--early', default=None)
    s.add_argument('--out', default=None)
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser('control', help='训练暂停/继续/状态')
    s.add_argument('action', choices=['pause', 'resume', 'status', 'resume-info'])
    s.add_argument('--config', required=True)
    s.add_argument('--pid', default='')
    s.set_defaults(func=cmd_control)

    s = sub.add_parser('export', help='导出：fp16 合并 / Modelfile / 上线命令链')
    s.add_argument('--config', required=True)
    # 四个开关可自由组合；属性名是 merge_run（argparse 把 - 换成 _）
    s.add_argument('--merge-plan', action='store_true')
    s.add_argument('--merge-run', action='store_true')
    s.add_argument('--modelfile', action='store_true')
    s.add_argument('--gguf', default=None)
    s.add_argument('--out', default=None)
    s.add_argument('--plan', action='store_true')
    s.set_defaults(func=cmd_export)

    s = sub.add_parser('cliche-patch', help='套句短串补丁（S22 上线前置，可选）')
    s.add_argument('action', choices=['status', 'apply', 'revert'])
    s.set_defaults(func=cmd_cliche)

    s = sub.add_parser('doctor', help='体检：配置/路径/GPU')
    s.add_argument('--config', required=True)
    s.set_defaults(func=cmd_doctor)

    return p


def main(argv=None):
    """
    解析命令行并分派到 a.func(a)，返回退出码（0/2/3/4）。

    argv 传 None 时读真实命令行；测试可传假参数。只 return 不 sys.exit。
    """
    p = build_parser()

    # 参数写错时 argparse 自己打印用法并以退出码 2 结束
    a = p.parse_args(argv)

    # 等价于一大串 if/elif；加新命令只需加 parser + set_defaults
    return a.func(a)


if __name__ == '__main__':
    sys.exit(main())
