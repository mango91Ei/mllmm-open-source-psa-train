# -*- coding: utf-8 -*-
"""
    chunk_ce.py — 分块交叉熵 + LeanSFTTrainer：把巨大的 logits 表切开算 loss。

    ~~~ 作用
        逐块过 lm_head 再算 CE，峰值显存从 3~4GB 降到 ~0.3GB，数学结果不变
        上下游 => 被 trainer.py 的 make_lean_trainer() 调用；块大小取自环境变量 PSA_CHUNK_CE

        关键概念
            1. logits=[T, vocab] 的全量打分表，T≈3649、vocab≈151936，一次铺开就爆显存

            2. 分块=每块只产 [chunk, vocab] 的表，再靠 checkpoint 反向重算压峰值

            3. num_items_in_batch=框架给的有效 token 总数，必须与框架用同一个分母

        注意 => 错位（[:, :-1] 与 [:, 1:]）、ignore_index=-100、最后除以哪个数，
            这三点算错都不报错，只会让 loss 尺度不对、模型学歪；
            改动前后可用 PSA_DEBUG_CE=1 打印对比
"""

import os      # 只读环境变量 PSA_CHUNK_CE / PSA_DEBUG_CE

import torch
import torch.nn.functional as F   # F.cross_entropy


def chunked_ce(lm_head, hidden, labels, chunk, divide_by=None):
    """分块交叉熵；divide_by 训练时传 num_items_in_batch，以对齐 HF 内部 loss。

    逐块 reduction='sum' 累加，最后统一除一次，避免各块 token 数不同导致平均算错。
    """
    # 错开一位：位置 i 的输出预测位置 i+1 的 token
    hidden = hidden[:, :-1]
    labels = labels[:, 1:]
    T = hidden.size(1)   # 序列长度
    # fp32 累加器，放同一块卡上
    total = torch.zeros((), dtype=torch.float32, device=hidden.device)
    # 有效 token 数：-100 是填充位，不算 loss；clamp 防除零
    n = (labels != -100).sum().clamp(min=1)

    for s in range(0, T, chunk):
        e = min(s + chunk, T)   # 本块结束位置，最后一块别越界

        def _f(h, l):
            # 一块的完整计算，交给 checkpoint 做「前向不存、反向重算」
            logits = lm_head(h).float()   # 临时显存约 chunk×vocab×4B
            return F.cross_entropy(logits.view(-1, logits.size(-1)), l.reshape(-1),
                                   reduction='sum', ignore_index=-100)

        # use_reentrant=False：新版实现，官方推荐，兼容更多场景
        total = total + torch.utils.checkpoint.checkpoint(
            _f, hidden[:, s:e], labels[:, s:e], use_reentrant=False)
    if divide_by is not None:
        # 训练时用框架给的分母，否则梯度累积下 loss 会大 N 倍（等效放大学习率）
        return total / divide_by
    return total / n   # 单独调用时自己数分母


def make_lean_sft_trainer_class():
    """返回带 compute_loss 覆盖的 SFTTrainer 子类（延迟 import trl）。

    返回类而不是实例：实例化需要的 model/args/dataset 由 trainer.py 组装。
    """
    from trl import SFTTrainer

    class LeanSFTTrainer(SFTTrainer):
        """只替换「算 loss」这一环，其余取数据 / 反向 / 存盘全继承 SFTTrainer。"""

        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            """用分块 CE 算 loss；没有 labels 时回退父类实现。

            num_items_in_batch 是框架给的分母，老版本不传就自己估。
            """
            labels = inputs.get('labels')
            if labels is None:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, **kw)
            # 模型 body 只认这三个输入，多塞会报 unexpected keyword
            fwd = {k: v for k, v in inputs.items()
                   if k in ('input_ids', 'attention_mask', 'position_ids')}
            # 剥到最里层模型，才能「只算到隐藏状态」而不过 lm_head
            qwen = model.base_model.model  # PeftModel → LoraModel → Qwen2ForCausalLM
            out = qwen.model(**fwd, use_cache=False, return_dict=True)
            nib = kw.get('num_items_in_batch')   # 框架给的本次更新总 token 数
            if nib is None:
                # 老框架不给，自己估：按一次更新（含梯度累积）的有效 token 数
                n_tok = (labels[:, 1:] != -100).sum().clamp(min=1).float() * \
                        self.args.gradient_accumulation_steps
                div = n_tok
            else:
                div = nib
            # 块大小从环境变量读：compute_loss 由框架回调，没法传参
            loss = chunked_ce(qwen.lm_head, out.last_hidden_state, labels,
                              int(os.environ.get('PSA_CHUNK_CE', '512')), divide_by=div)
            if os.environ.get('PSA_DEBUG_CE') == '1':
                # 调试开关，平时完全静默
                print('[ce] loss=%.4f T=%d nib=%s' % (loss.item(), labels.shape[1], nib), flush=True)
            if return_outputs:
                # 老接口要 (loss, outputs)，这里只塞最小字典
                return loss, {'loss': loss}
            return loss

    return LeanSFTTrainer
