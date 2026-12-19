# -*- coding: utf-8 -*-
"""
    control.py — 训练遥控器：pause / resume / status / resume-info，只碰文件不碰 GPU。

    ~~~ 作用
        写或删 stop flag、查最新完整断点；训练跑着也能在另一个窗口随时敲
        上下游 => flag 由 callbacks.py 的 PauseResumeCallback 读取；
            路径与 trainer.py 共用同一套配置

        关键概念
            1. stop flag=内容是 json 的普通文件，存在即要求暂停

            2. 完整检查点=adapter 权重 + trainer_state.json 同时存在

            3. 幂等=重复执行 resume 也不报错

        注意 => 路径全部由 _paths() 统一算，四处命令共用一份，避免 pause 写到别处去；
            pause 只发请求，不 kill 训练进程
"""

import os      # 判断 / 删除文件、建目录、拼路径
import glob    # 一次列出所有 checkpoint-* 目录
import time    # 日志与 flag 的时间戳
import json    # 读写 flag 与日志内容

from ..config import get   # 点路径取值，缺层不报错


def _paths(cfg):
    """把 tag / flag / ckpt_dir / 各种日志路径统一算出来，返回字典。

    配置里没写就用 log_dir 拼兜底路径，保证配置不全也能用。
    """
    stage = cfg.get('stage', {})
    log_dir = get(cfg, 'paths.log_root')
    # 与 trainer.py 同一套算法，否则两边文件名不同、信号对不上
    tag = stage.get('tag', stage.get('name', 'run') + '_ca')
    return {
        'tag': tag,
        'log_dir': log_dir,
        'flag': stage.get('stop_flag') or os.path.join(log_dir, '%s_stop.flag' % tag),
        'ckpt_dir': stage.get('ckpt_dir') or os.path.join(log_dir, '%s_ckpt' % tag),
        'control_log': stage.get('control_log') or os.path.join(log_dir, '%s_control.log' % tag),
        'pause_state': stage.get('pause_state') or os.path.join(log_dir, '%s_pause_state.json' % tag),
        'pause_log': stage.get('pause_log') or os.path.join(log_dir, '%s_pause.log' % tag),
    }


def complete_ckpts(ckpt_dir):
    """列出目录下所有完整检查点，返回按步数升序的 [(步数, 目录), ...]。

    完整=权重文件（.safetensors 或 .bin）+ trainer_state.json 都在。
    """
    out = []
    for p in glob.glob(os.path.join(ckpt_dir, 'checkpoint-*')):
        if not os.path.isdir(p):
            continue   # 同名文件不是目录，跳过
        # 新旧 peft 权重文件名不同，有其一即可
        has_w = (os.path.exists(os.path.join(p, 'adapter_model.safetensors'))
                 or os.path.exists(os.path.join(p, 'adapter_model.bin')))
        # trainer_state.json 记着步数 / 学习率进度 / 优化器状态
        has_s = os.path.exists(os.path.join(p, 'trainer_state.json'))
        if has_w and has_s:
            try:
                step = int(p.rsplit('-', 1)[-1])   # 'checkpoint-120' → 120
            except Exception:
                step = -1   # 名字不规范，永远排最前，不会被选中
            out.append((step, p))
    return sorted(out)   # 按步数升序，最后一个就是最新


def latest_ckpt(ckpt_dir):
    """取最新的完整检查点，返回 (步数, 目录)；一个都没有返回 None。"""
    cks = complete_ckpts(ckpt_dir)
    return cks[-1] if cks else None


def _note(p, action, detail=''):
    """往控制日志追加一行并打印，留痕「几点几分谁按了暂停」。

    写文件失败静默跳过，不让日志问题阻断命令本身。
    """
    line = '[%s] %s %s' % (time.strftime('%Y-%m-%d %H:%M:%S'), action, detail)
    try:
        os.makedirs(p['log_dir'], exist_ok=True)
        # 'a' 追加不覆盖历史记录，utf-8 保证中文不乱码
        open(p['control_log'], 'a', encoding='utf-8').write(line + '\n')
    except Exception:
        pass   # 日志写不进去不影响命令本身的作用
    print(line)


def cmd_pause(cfg, pid=''):
    """写 stop flag 文件，请求训练在下一个安全时刻停下。

    不 kill 进程：强杀可能正好卡在写检查点，落下半截文件。
    """
    p = _paths(cfg)
    os.makedirs(p['log_dir'], exist_ok=True)   # 否则下一步写不了文件
    # 'w' 覆盖写；内容带时间戳和发起者，方便事后追溯
    json.dump({'ts': time.strftime('%Y-%m-%d %H:%M:%S'), 'pid': pid or ''},
              open(p['flag'], 'w', encoding='utf-8'), ensure_ascii=False)
    _note(p, 'PAUSE', 'stop flag 已写入: %s（训练将在下一 step 保存完整断点后优雅停止）' % p['flag'])


def cmd_resume(cfg):
    """删掉 stop flag，解除暂停；文件不存在也算成功。

    flag 只在这里删，训练侧只读，避免两个进程抢着改同一个文件。
    """
    p = _paths(cfg)
    if os.path.exists(p['flag']):
        os.remove(p['flag'])
        _note(p, 'RESUME', 'stop flag 已清除: %s' % p['flag'])
    else:
        _note(p, 'RESUME', '无 stop flag，无需清除')


def cmd_status(cfg):
    """打印暂停状态与断点情况；全程只读，训练卡住时也能安全执行。"""
    p = _paths(cfg)
    paused = os.path.exists(p['flag'])   # 文件存在 = 正在暂停
    _note(p, 'STATUS', 'stop_flag存在=%s 路径=%s' % (paused, p['flag']))
    if paused:
        try:
            print('  flag 内容:', open(p['flag'], encoding='utf-8').read().strip())
        except Exception:
            pass   # 读不出来就跳过，不中断后续打印
    latest = latest_ckpt(p['ckpt_dir'])
    print('  断点目录:', p['ckpt_dir'])
    print('  完整断点:', latest[1] if latest else '无')
    if latest:
        print('  断点步数:', latest[0])
    # 再看训练侧写的暂停状态、回调写的暂停事件
    for f in (p['pause_state'], p['pause_log']):
        if os.path.exists(f):
            lines = open(f, encoding='utf-8').read().strip().splitlines()
            # 只取最后一行；空文件时给 '(空)'
            print('  %s:' % os.path.basename(f), lines[-1] if lines else '(空)')


def cmd_resume_info(cfg):
    """续训前体检：清旧 flag + 报最新完整断点 + 给出续训命令。

    旧 flag 不清，重启训练会一启动又被暂停。
    """
    p = _paths(cfg)
    if os.path.exists(p['flag']):
        os.remove(p['flag'])
        _note(p, 'RESUME-INFO', '已清除 stop flag')
    latest = latest_ckpt(p['ckpt_dir'])
    if not latest:
        print('无完整断点，续训会从空 ckpt 目录从头训练')
        return   # 没有断点就不打印续训命令了
    print('续训命令（自动从最新完整断点恢复）:')
    print('  python -m psa_ml_dl train --config <stage>.yaml')
    print('最新完整断点:', latest[1])


def run_control(cmd, cfg, pid=''):
    """按子命令名分派到对应 cmd_*；cmd 取值 pause / resume / status / resume-info。"""
    # 字典 + lambda 当 switch 用：先取到函数，末尾 () 才真正调用
    {'pause': lambda: cmd_pause(cfg, pid),
     'resume': lambda: cmd_resume(cfg),
     'status': lambda: cmd_status(cfg),
     'resume-info': lambda: cmd_resume_info(cfg)}[cmd]()
