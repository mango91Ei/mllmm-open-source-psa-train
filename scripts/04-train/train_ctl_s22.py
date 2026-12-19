# -*- coding: utf-8 -*-
"""train_ctl_s22.py — S22 训练"随时暂停/开启"控制（与 S21 同构，独立 s22 flag）。

  pause / resume / status / resume-info
stop flag 默认 logs/s22_stop.flag（绝不影响 S19/S20/S21）。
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

import os, glob, argparse, time, json

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
LOG_DIR = os.path.join(ROOT, 'logs')
DEFAULT_FLAG = os.path.join(LOG_DIR, 's22_stop.flag')
CTL_LOG = os.path.join(LOG_DIR, 's22_control.log')
PAUSE_STATE = os.path.join(LOG_DIR, 's22_pause_state.json')
PAUSE_LOG = os.path.join(LOG_DIR, 's22_pause.log')


def flag_path():
    return os.environ.get('PSA_STOP_FLAG', DEFAULT_FLAG)


def note(action, detail=''):
    line = '[%s] %s %s' % (time.strftime('%Y-%m-%d %H:%M:%S'), action, detail)
    try:
        open(CTL_LOG, 'a', encoding='utf-8').write(line + '\n')
    except Exception:
        pass
    print(line)


def complete_ckpts(ckpt_dir):
    out = []
    for p in glob.glob(os.path.join(ckpt_dir, 'checkpoint-*')):
        if not os.path.isdir(p):
            continue
        has_w = os.path.exists(os.path.join(p, 'adapter_model.safetensors')) or \
                os.path.exists(os.path.join(p, 'adapter_model.bin'))
        has_s = os.path.exists(os.path.join(p, 'trainer_state.json'))
        if has_w and has_s:
            try:
                step = int(p.rsplit('-', 1)[-1])
            except Exception:
                step = -1
            out.append((step, p))
    return sorted(out)


def latest_ckpt():
    tag = os.environ.get('PSA_TAG', 's22_ca')
    ckpt_dir = os.environ.get('PSA_CKPT_DIR', os.path.join(LOG_DIR, '%s_ckpt' % tag))
    cks = complete_ckpts(ckpt_dir)
    return ckpt_dir, (cks[-1] if cks else None)


def cmd_pause(args):
    fp = flag_path()
    json.dump({'ts': time.strftime('%Y-%m-%d %H:%M:%S'), 'pid': args.pid or ''},
              open(fp, 'w', encoding='utf-8'), ensure_ascii=False)
    note('PAUSE', 'stop flag 已写入: %s（训练将在下一 step 保存完整断点后优雅停止）' % fp)


def cmd_resume(args):
    fp = flag_path()
    if os.path.exists(fp):
        os.remove(fp)
        note('RESUME', 'stop flag 已清除: %s' % fp)
    else:
        note('RESUME', '无 stop flag，无需清除')


def cmd_status(args):
    fp = flag_path()
    paused = os.path.exists(fp)
    note('STATUS', 'stop_flag存在=%s 路径=%s' % (paused, fp))
    if paused:
        print('  flag 内容:', open(fp, encoding='utf-8').read().strip())
    ckpt_dir, latest = latest_ckpt()
    print('  断点目录:', ckpt_dir)
    print('  完整断点:', latest[1] if latest else '无')
    if latest:
        print('  断点步数:', latest[0])
    for f in (PAUSE_STATE, PAUSE_LOG):
        if os.path.exists(f):
            lines = open(f, encoding='utf-8').read().strip().splitlines()
            print('  %s:' % os.path.basename(f), lines[-1] if lines else '(空)')


def cmd_resume_info(args):
    fp = flag_path()
    if os.path.exists(fp):
        os.remove(fp)
        note('RESUME-INFO', '已清除 stop flag')
    ckpt_dir, latest = latest_ckpt()
    if not latest:
        print('无完整断点，续训会从空 ckpt 目录从头训练')
        return
    print('续训命令（自动从最新完整断点恢复）:')
    print('  bash scripts/run_s22_train.sh')
    print('最新完整断点:', latest[1])


def main():
    ap = argparse.ArgumentParser(description='S22 训练暂停/恢复控制')
    sub = ap.add_subparsers(dest='cmd', required=True)
    pp = sub.add_parser('pause'); pp.add_argument('--pid', default='')
    sub.add_parser('resume')
    sub.add_parser('status')
    sub.add_parser('resume-info')
    args = ap.parse_args()
    {'pause': cmd_pause, 'resume': cmd_resume, 'status': cmd_status,
     'resume-info': cmd_resume_info}[args.cmd](args)


if __name__ == '__main__':
    main()
