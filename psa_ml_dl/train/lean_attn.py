# -*- coding: utf-8 -*-
"""
    lean_attn.py — sm_120 上的分块注意力（等价替换 SDPA，省显存）。

    ~~~ 作用
        按 query 分块算 softmax(QKᵀ/√d)V，分数矩阵从 [T,T] 降到 [chunk,T]，数学等价
        上下游 => trainer.py 在加载模型前调 patch_sdpa()；
            块大小可被环境变量 PSA_ATTN_CHUNK 覆盖

        关键概念
            1. 注意力=每个 token 按相关度给其他 token 加权取信息

            2. causal mask=不许看未来，用 tril 取左下三角

            3. GQA=多个 Q 头共用一组 K/V，算前要把 K/V 复制够份数

            4. SDPA=PyTorch 融合注意力实现，sm_120 上高效内核不可用才需要本文件

        注意 => 改错不报错，只会让 loss 慢慢不收敛；
            改完用同数据同种子跑两步对比 loss
"""

import os      # 只读环境变量 PSA_ATTN_CHUNK
import torch
import torch.nn.functional as F   # F.dropout

_ORIG = None           # 原版 sdpa 函数，unpatch 时换回去
_CFG = {'chunk': 512, 'checkpoint': True, 'verbose': True}


def _repeat_kv(hidden_states, n_rep):
    """把 K/V 从 H_kv 组复制成 H_kv*n_rep 组，好和 Q 头一一对应（GQA 必备）。

    n_rep == 1 时原样返回；expand 不复制真实内存，几乎不花显存。
    """
    if n_rep == 1:
        return hidden_states   # 头数已经够，快路径
    b, h, s, d = hidden_states.shape
    # 插一维 → 虚扩 n_rep 份 → 合并头维度
    return hidden_states[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def _mask_to_additive(mask, dtype):
    """把 2D padding mask 或已有加性 mask 统一成「可加到分数上」的 mask（或 None）。

    屏蔽位置填 finfo.min 而不是 -inf，避免 NaN。
    """
    if mask is None:
        return None
    if mask.ndim == 2:                       # [B, T] 1=keep
        # 1 变 0（不惩罚），0 变 1（屏蔽）→ 再乘该类型的极小值
        m = (1.0 - mask.to(dtype))[:, None, None, :]
        return m * torch.finfo(dtype).min
    if mask.ndim == 3:
        return mask[:, None, :, :].to(dtype)   # 补一个头维好广播
    return mask.to(dtype)   # 已是加性 mask，只统一类型


def _chunk_fwd(q, k, v, mask, scale, causal, offset):
    """算一块 query 的注意力：q:[B,H,c,D] k/v:[B,H,Tk,D] → out:[B,H,c,D]。

    offset 是本块首行的全局位置，因果掩码要靠它对齐行号。
    """
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale   # Q·Kᵀ/√D
    c, tk = q.shape[2], k.shape[2]
    if causal:
        # diagonal=offset 把对角线移到本块对应的全局位置
        allow = torch.ones(c, tk, dtype=torch.bool, device=q.device).tril(diagonal=offset)
        # 不许看的位置压成极小值，softmax 后权重≈0
        scores = scores.masked_fill(~allow, torch.finfo(scores.dtype).min)
    if mask is not None:
        # 4D mask 要按本块行切片对齐；2D/3D 只截列
        m = mask[..., offset:offset + c, :tk] if mask.ndim == 4 else mask[..., :tk]
        scores = scores + m   # 相加：因果与 padding 两种屏蔽同时生效
    # softmax 用 fp32 算，再转回原精度省显存
    p = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    del scores   # 这块最大的临时表，提前释放
    return torch.matmul(p, v)   # 加权汇总 V


def chunked_sdpa_forward(module, query, key, value, attention_mask,
                         dropout=0.0, scaling=None, is_causal=None, **kwargs):
    """与 transformers 的 sdpa_attention_forward 同签名，可直接替换它。

    返回 (attn_output, None)：不返回注意力权重，否则刚省下的显存又还回去。
    """
    from transformers.integrations.sdpa_attention import repeat_kv

    # GQA：Q 头多于 K/V 头时先把 K/V 复制够
    if hasattr(module, 'num_key_value_groups') and module.num_key_value_groups > 1:
        key = repeat_kv(key, module.num_key_value_groups)
        value = repeat_kv(value, module.num_key_value_groups)

    B, H, T, D = query.shape
    if is_causal is None:
        # 没被告知就自己推断：多 token、无 mask、模块默认可因果
        is_causal = T > 1 and attention_mask is None and getattr(module, 'is_causal', True)
    mask = _mask_to_additive(attention_mask, query.dtype)
    # 已有 4D mask 时不再叠下三角，避免重复屏蔽
    causal = bool(is_causal) and mask is None

    scale = scaling if scaling is not None else D ** -0.5   # 默认 1/√D
    chunk = int(_CFG['chunk'])
    outs = []   # 收集每块输出
    # 三重条件：开关、需要梯度（训练中）、输入真带梯度
    use_ckpt = _CFG['checkpoint'] and torch.is_grad_enabled() and query.requires_grad

    for s in range(0, T, chunk):
        e = min(s + chunk, T)   # 本块结束位置
        q = query[:, :, s:e]    # 只取本块的 query 行
        # 因果时后面的 key 反正被遮住，截到前 e 个少算
        k = key[:, :, :e] if causal else key
        v = value[:, :, :e] if causal else value
        if use_ckpt:
            # 前向只留输入，反向重算；最后一个 s 是 offset
            out = torch.utils.checkpoint.checkpoint(
                _chunk_fwd, q, k, v, mask, scale, causal, s, use_reentrant=False)
        else:
            out = _chunk_fwd(q, k, v, mask, scale, causal, s)
        if dropout and dropout > 0 and module.training:
            out = F.dropout(out, dropout)   # 只在训练时丢
        outs.append(out)

    # 沿序列拼回 [B,H,T,D]，再转成上层要的 [B,T,H,D] 并整理连续内存
    attn_output = torch.cat(outs, dim=2).transpose(1, 2).contiguous()
    return attn_output, None


def patch_sdpa(chunk=512, checkpoint=True, verbose=True):
    """把 transformers 的 'sdpa' 实现整体换成上面的分块版本。

    块大小优先取环境变量 PSA_ATTN_CHUNK；重复调用不会覆盖已备份的原版。
    """
    global _ORIG
    import transformers.modeling_utils as mu
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    # 环境变量优先，方便临时试不同块大小
    _CFG.update({'chunk': int(os.environ.get('PSA_ATTN_CHUNK', chunk)),
                 'checkpoint': checkpoint, 'verbose': verbose})
    if _ORIG is None:
        # 只在第一次备份，否则会把我们的函数当成原版存下来
        _ORIG = mu.ALL_ATTENTION_FUNCTIONS.get('sdpa', sdpa_attention_forward)
    # 换表：之后全模型按名字 'sdpa' 查到的就是分块实现
    mu.ALL_ATTENTION_FUNCTIONS['sdpa'] = chunked_sdpa_forward
    if verbose:
        print('[lean_attn] 已启用分块注意力 chunk=%d checkpoint=%s'
              % (_CFG['chunk'], _CFG['checkpoint']), flush=True)


def unpatch_sdpa():
    """把 'sdpa' 换回官方实现；没打过补丁时什么都不做（幂等）。"""
    import transformers.modeling_utils as mu
    if _ORIG is not None:
        mu.ALL_ATTENTION_FUNCTIONS['sdpa'] = _ORIG
