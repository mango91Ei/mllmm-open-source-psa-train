# -*- coding: utf-8 -*-
"""
    callbacks.py — 训练中的暂停按钮：看到 stop flag 就存完整检查点，再优雅停机。

    ~~~ 作用
        每个 optimizer step 末查一次 flag 文件，命中则落盘并请求训练器正常收尾
        上下游 => 被 trainer.py 用 add_callback 挂上；flag 由 control.py 的 pause / resume 写和删

        关键概念
            1. 优雅停止=走完当前步再退，不会写出半截文件

            2. stop flag=一个文件，存在即要求暂停；本文件只读不删

            3. 完整检查点=adapter 权重 + trainer_state.json

        注意 => 停止靠 control.should_training_stop=True，不是 kill 进程；
            删 flag 只由 control resume 负责，避免两个进程抢着改同一个文件
"""

import os      # 判断 flag 是否存在、建日志目录、拼路径
import time    # 日志行时间戳

# 回调基类：继承后交给 trainer.add_callback，训练器会在时机到了自动调用
from transformers import TrainerCallback


class PauseResumeCallback(TrainerCallback):
    """暂停/恢复回调：查 flag 文件 → 存完整检查点 → 请求停止。

    用 trainer._save_checkpoint(..., trial=False) 才能同时存下进度。
    """

    def __init__(self, trainer, path, log_dir, check_every=1, save_checkpoint=True):
        """记下 trainer、flag 路径、检查间隔与是否存盘。

        check_every=每几步查一次 flag；save_checkpoint=False 只停不存（会丢进度）。
        """
        self.trainer = trainer    # 暂停时要调 _save_checkpoint / 读 global_step
        self.path = path          # stop flag 文件路径
        self.log_dir = log_dir    # 暂停事件写这儿
        # 兜底：转 int 且至少 1，防填 0 导致永不检查
        self.check_every = max(1, int(check_every))
        self.save_checkpoint = save_checkpoint
        # 已触发过就跳过，避免停止前重复存盘、重复写日志
        self.fired = False
        self._log = os.path.join(log_dir, 'pause.log')   # 日志路径提前拼好

    def _note(self, msg):
        """往 pause.log 追加一行，同时打印到控制台。

        写文件失败静默跳过，绝不因日志问题中断暂停。
        """
        line = '[%s] %s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), msg)
        try:
            os.makedirs(self.log_dir, exist_ok=True)  # 目录不存在就建
            # 'a' 追加，utf-8 保证中文不乱码
            with open(self._log, 'a', encoding='utf-8') as f:
                f.write(line)
        except Exception:
            pass   # 日志写不进去不算事故，训练该停还得停
        print('[PAUSE] ' + msg, flush=True)

    def on_step_end(self, args, state, control, **kwargs):
        """每步结束时被调用：检查 flag，命中就存档并请求停止。

        挂在 on_step_end 是因为此刻前向反向都已算完，状态干净，存档最安全。
        """
        # 已触发过，或还没轮到检查的步数（check_every>1 时按取余判断）
        if self.fired or state.global_step % self.check_every != 0:
            return
        if not os.path.exists(self.path):
            return   # flag 不在就继续训练
        self.fired = True   # 先置开关，后续步数不再触发
        self._note('检测到 stop flag=%s，global_step=%d，保存完整检查点并优雅停止…'
                   % (self.path, state.global_step))
        if self.save_checkpoint:
            try:
                # 私有方法，但只有它能存出「权重 + optimizer + trainer_state」
                out = self.trainer._save_checkpoint(self.trainer.model, trial=False)
                self._note('完整检查点已保存: %s' % (out or '(默认 checkpoint 目录)'))
            except Exception as e:
                # 存不了也不死跑：交给最近 save_steps 的检查点兜底
                self._note('保存检查点异常（将由最近 save_steps 检查点兜底）: %r' % e)
        # 请求训练器在本轮循环末尾正常收尾，而不是被强杀
        control.should_training_stop = True
