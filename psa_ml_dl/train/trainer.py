# -*- coding: utf-8 -*-
"""
    trainer.py — 训练总调度：读配置 → 建模型 → 组 Trainer → 开训 → 存 adapter。

    ~~~ 作用
        `python -m psa_ml_dl train` 最终进 run_train()，产出 adapter 目录 + 训练快照 json
        上下游 => 上游 configs/*.yaml 与 data 阶段的训练集；
            下游 early-check / eval / export 读 out_dir 的 adapter

        关键概念
            1. QLoRA=4bit(nf4+双重量化) 基座只训 LoRA，8GB 卡可训 7B

            2. continue=接旧 adapter 续训，fresh=从基座新建 LoRA

            3. 完整 checkpoint=adapter 权重 + trainer_state.json 同时存在，缺一不可续训

        注意 => K1 校验任一 token 超 max_len 直接拒训，不自动截断；块大小走环境变量
            PSA_CHUNK_CE / PSA_ATTN_CHUNK；sm_120 需本工程自带分块注意力 + 特殊 torch
"""

import os            # 路径 / 目录 / 环境变量
import glob          # 找 checkpoint-* 目录
import json          # 写快照与暂停状态
import time          # 计时与时间戳

from ..config import get          # get：点路径取值，缺层不报错


def setup_model(model_path, init_adapter, mode, rank, alpha, dropout):
    """准备可训练模型与分词器：4bit 量化基座 + LoRA 挂载。

    rank/alpha/dropout 只在 fresh 生效；continue 的 LoRA 结构由旧 adapter 决定。
    """
    # 延迟导入：torch/transformers/peft 都很重，只在真训练时才付代价
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel

    # 4bit 量化：nf4 + 双重量化 + bf16 计算
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    # 分词器必须与基座配套，否则切出来的 token 与训练时不一致
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    # 整模型放 0 号卡；不带 quantized 的部分用 bf16
    model = AutoModelForCausalLM.from_pretrained(
        model_path, quantization_config=bnb, dtype=torch.bfloat16,
        device_map={'': 0}, trust_remote_code=True)
    # 训练必须关推理缓存，且与梯度检查点冲突
    model.config.use_cache = False
    # 冻结 4bit 主干、少数层升 fp32、打开输入梯度钩子
    model = prepare_model_for_kbit_training(model)

    if mode == 'continue':
        # 先确认旧 adapter 在，不偷偷降级成 fresh
        if not init_adapter or not os.path.exists(os.path.join(init_adapter, 'adapter_config.json')):
            raise SystemExit('continue 模式必须指定存在的 init_adapter（如 s21_ca）；'
                             '若要从零新建请用 mode=fresh')
        # is_trainable=True 才能续训，否则 LoRA 被冻结、训完权重不变
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
        print('continue：从 adapter 续训', init_adapter, flush=True)
        if dropout is not None:   # 运行时覆盖旧 adapter 的 p
            # 运行时覆盖 dropout：adapter 里记的是上一代的 p
            try:
                from peft.tuners.lora import LoraLayer
                n = 0   # 已改层片数
                for _, mod in model.named_modules():
                    if isinstance(mod, LoraLayer):   # 只处理 LoRA 层
                        for k in list(mod.lora_dropout.keys()):
                            mod.lora_dropout[k].p = dropout   # .p 即丢弃概率
                            n += 1
                print('运行时覆盖 lora_dropout=%.3f，作用层片=%d' % (dropout, n), flush=True)
            except Exception as e:
                print('[警告] dropout 覆盖失败（仅该项未生效）:', e, flush=True)
        else:
            print('dropout 未指定，沿用 adapter 原配置', flush=True)
    else:  # fresh
        # 七层全挂是社区通用配方；dropout 为空时兜底 0.05
        model = get_peft_model(model, LoraConfig(
            r=rank, lora_alpha=alpha, lora_dropout=(dropout if dropout is not None else 0.05),
            bias='none', task_type='CAUSAL_LM',
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                            'gate_proj', 'up_proj', 'down_proj']))
        print('fresh：新建 LoRA r=%d alpha=%d dropout=%s' % (rank, alpha, dropout), flush=True)
    return model, tok


def k1_check(rows, model_path, max_len, schema='s15'):
    """K1 门禁：任一 token 超 max_len 就拒训（截断会教模型说半句话）。

    建议值 = 最长样本 + 32；有超长样本直接 SystemExit。
    """
    from transformers import AutoTokenizer
    from ..data.text import to_text
    # 这里单独加载轻量分词器，此刻显存要留给后面的大模型
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    # 用训练同一套模板量长度，量出来的就是真实喂入长度
    lens = sorted(len(tok.encode(to_text(r, schema))) for r in rows)
    print('token: min=%d p50=%d p95=%d max=%d' %
          (lens[0], lens[len(lens) // 2], lens[int(len(lens) * 0.95)], lens[-1]), flush=True)
    over = sum(1 for x in lens if x > max_len)   # 超长样本条数
    print('超过 max_len=%d 的样本: %d 条' % (max_len, over), flush=True)
    if over:
        # 建议值加 32 留余量，免得刚好卡边界
        raise SystemExit('K1 失败：%d 条样本会截断，请调大 max_len（建议 >= %d）'
                         % (over, lens[-1] + 32))
    print('K1 通过', flush=True)


def run_train(cfg, dry_run=False):
    """按配置执行完整训练，返回本次快照字典（参数 + 耗时/步数）。

    dry_run=True 只打印计划并检查路径，不加载模型、不占显存。
    """
    t = cfg.get('training', {})
    stage = cfg.get('stage', {})
    schema = cfg.get('schema', 's15')

    data_path = get(cfg, 'data.train_file')          # 训练集 jsonl
    base_model = get(cfg, 'paths.base_model')         # 基座模型目录
    init_adapter = stage.get('init_adapter', '')      # 仅 continue 用，'' = 未指定
    out_dir = stage['out_dir']          # adapter 输出目录
    ckpt_dir = stage['ckpt_dir']        # 检查点目录
    stop_flag = stage['stop_flag']      # 存在 = 要求暂停
    log_dir = get(cfg, 'paths.log_root')   # 日志目录
    tmp_dir = get(cfg, 'paths.tmp_root')   # 临时 jsonl 目录
    tag = stage.get('tag', stage.get('name', 'run') + '_ca')   # 日志名前缀

    epochs = int(t.get('epochs', 1))          # 数据过几遍
    lr = float(t.get('lr', 1.5e-5))           # 学习率
    max_len = int(t.get('max_len', 3840))     # 单条最大 token 数
    mode = t.get('mode', 'continue')          # continue 续训 / fresh 新建
    rank = int(t.get('rank', 16))             # LoRA 秩，仅 fresh 生效
    alpha = int(t.get('alpha', 32))           # LoRA 缩放，仅 fresh 生效
    dropout = t.get('dropout', 0.10)          # 可能是 None，故不转类型
    upweight = int(t.get('upweight_sihua', 1))        # 四化上采样倍数，1=不采样
    score_factor = int(t.get('score_balance', 3))     # 分数稀有度上采样倍数
    score_mode = t.get('score_balance_mode', 'nonmode')  # nonmode / rare
    save_steps = int(t.get('save_steps', 2))          # 每几步存检查点
    save_total_limit = int(t.get('save_total_limit', 160))  # 最多留几个，超了删最老
    chunk_ce = int(t.get('chunk_ce', 512))    # 分块 CE 块大小，0=不分块
    lean_attn = bool(t.get('lean_attn', True))    # 分块注意力开关
    attn_chunk = int(t.get('attn_chunk', 512))    # 每块处理多少 query
    attn_ckpt = bool(t.get('attn_ckpt', True))    # attention 是否重算省显存
    resume = bool(t.get('resume_from_latest', True))  # 自动从最新完整检查点续训
    max_steps = int(t.get('max_steps', -1))   # 硬步数上限，-1=按 epochs

    # 本次参数清单，事后复盘靠它
    plan = {
        'stage': tag, 'data': data_path, 'base_model': base_model,
        'init_adapter': init_adapter, 'out_dir': out_dir, 'ckpt_dir': ckpt_dir,
        'mode': mode, 'epochs': epochs, 'lr': lr, 'max_len': max_len, 'dropout': dropout,
        'upweight_sihua': upweight, 'score_balance': score_factor,
        'score_balance_mode': score_mode, 'save_steps': save_steps,
        'chunk_ce': chunk_ce, 'lean_attn': lean_attn, 'schema': schema,
    }
    if dry_run:
        # 只体检：不加载模型、不占 GPU
        print('=== TRAIN DRY-RUN（不加载模型/不占 GPU）===')
        for k, v in plan.items():   # 逐项打印计划
            print('  %-22s %s' % (k, v))
        # 关键路径是否真的存在
        checks = {
            'data_file': os.path.exists(data_path),
            'base_model': os.path.exists(os.path.join(base_model, 'config.json')),
            'init_adapter': (mode != 'continue') or os.path.exists(
                os.path.join(init_adapter, 'adapter_config.json')),
        }
        for k, v in checks.items():
            print('  [路径] %-18s %s' % (k, 'OK' if v else 'MISSING'))
        if not all(checks.values()):
            raise SystemExit(2)   # 2 = 配置类错误
        return plan

    print('训练样本文件:', data_path, flush=True)
    from datasets import load_dataset
    from trl import SFTTrainer, SFTConfig

    if lean_attn:
        from .lean_attn import patch_sdpa
        # 必须在模型前向之前换掉 'sdpa' 实现才生效
        patch_sdpa(chunk=attn_chunk, checkpoint=attn_ckpt)

    from ..data.text import load_data, write_train_jsonl
    from .sampling import upweight_sihua, score_balance

    rows = load_data(data_path)   # 一行一条样本
    print('训练样本数:', len(rows), '| 数据:', data_path, flush=True)
    if upweight > 1:   # 先上采样，再进 K1
        # 先按四化引用上采样，再进 K1 校验
        rows, n_up = upweight_sihua(rows, upweight)
        print('四化引用上采样 x%d：命中 %d 盘，采样后 %d 条' % (upweight, n_up, len(rows)), flush=True)
    if score_factor > 1:   # 稀释众数占比
        # 稀释众数分数占比，避免模型只会填同一个分数
        rows, sb = score_balance(rows, factor=score_factor, mode=score_mode)
        print('分数稀有度采样 x%d：众数=%s 上采样命中=%s 采样后 %d 条'
              % (score_factor, sb.get('modes'), sb.get('n_up'), sb.get('total')), flush=True)
    print('模式=%s 基座=%s 初始化=%s' % (mode, base_model, init_adapter or '无'), flush=True)
    k1_check(rows, base_model, max_len, schema)

    tp, ep = write_train_jsonl(rows, tmp_dir, schema)   # 落成临时 jsonl
    # 'eval' 那份只是让 SFTConfig 结构合法，训练不评估
    ds = load_dataset('json', data_files={'train': tp, 'eval': ep})
    model, tok = setup_model(base_model, init_adapter, mode, rank, alpha, dropout)   # 吃显存

    os.makedirs(ckpt_dir, exist_ok=True)   # 已存在也不报错
    args = SFTConfig(
        output_dir=ckpt_dir, num_train_epochs=epochs,
        # 一次喂几条；默认 1，靠梯度累积补等效 batch
        per_device_train_batch_size=int(t.get('per_device_train_batch_size', 1)),
        # 攒 N 次梯度再更新一次参数
        gradient_accumulation_steps=int(t.get('gradient_accumulation_steps', 16)),
        # 学习率 + 余弦衰减曲线
        learning_rate=lr, lr_scheduler_type=t.get('lr_scheduler_type', 'cosine'),
        # 前 3% 步数预热，避免开局把模型推歪
        warmup_ratio=float(t.get('warmup_ratio', 0.03)),
        # 每几步打一次 loss
        logging_steps=int(t.get('logging_steps', 5)),
        # 存盘间隔 + 最多保留个数（超了删最老）
        save_steps=save_steps, save_total_limit=save_total_limit,
        # bf16 半精度 + 梯度检查点（用时间换显存）
        bf16=bool(t.get('bf16', True)), gradient_checkpointing=bool(t.get('gradient_checkpointing', True)),
        # 不往外部平台上报；优化器用标准 AdamW
        report_to='none', optim=t.get('optim', 'adamw_torch'),
        # 梯度裁剪阈值，防某一步梯度暴涨
        max_grad_norm=float(t.get('max_grad_norm', 0.3)),
        # 种子固定可复现；单条最大 token 数
        seed=int(t.get('seed', 42)), max_length=max_len,
        # 单进程预处理（Windows 多进程易出岔子）、训练中不评估、步数上限
        dataset_num_proc=1, eval_strategy='no', max_steps=max_steps,
    )
    # 粗估步数，仅供打印
    steps = max(1, len(rows) // int(t.get('gradient_accumulation_steps', 16))) * epochs
    print('max_length=%d epochs=%d 学习率=%s 预计步数≈%d save_steps=%d'
          % (max_len, epochs, lr, steps, save_steps), flush=True)

    if chunk_ce > 0:   # 分块 CE 省 3~4GB 显存
        # compute_loss 由框架内部回调，只能靠环境变量传块大小
        os.environ['PSA_CHUNK_CE'] = str(chunk_ce)
        LeanSFTTrainer = make_lean_trainer()
        # train_dataset 只给 train，eval 不参与
        trainer = LeanSFTTrainer(model=model, args=args, train_dataset=ds['train'],
                                 processing_class=tok)
        print('分块 CE：chunk=%d' % chunk_ce, flush=True)
    else:
        # chunk_ce=0：退回 trl 原生全量交叉熵，更吃显存
        trainer = SFTTrainer(model=model, args=args, train_dataset=ds['train'],
                             processing_class=tok)

    from .callbacks import PauseResumeCallback
    # 每步查 stop flag，命中就存完整检查点再优雅退出
    trainer.add_callback(PauseResumeCallback(trainer, stop_flag, log_dir,
                                             check_every=int(t.get('pause_check_every', 1)),
                                             save_checkpoint=True))
    print('暂停/恢复已启用：stop_flag=%s' % stop_flag, flush=True)
    if os.path.exists(stop_flag):
        print('警告：启动即发现 stop flag 存在，训练将在第1步后立即暂停；'
              '如需正常训练请先 python -m psa_ml_dl control resume', flush=True)

    resume_ckpt = None   # None = 从零开始

    def _complete(p):
        # 完整 checkpoint = adapter 权重 + trainer_state.json 同时存在
        return (os.path.isdir(p)
                and (os.path.exists(os.path.join(p, 'adapter_model.safetensors'))
                     or os.path.exists(os.path.join(p, 'adapter_model.bin')))
                and os.path.exists(os.path.join(p, 'trainer_state.json')))

    if resume:
        if mode == 'fresh':
            pass  # fresh 从基座新建，不续训
        else:
            ckpts = [p for p in glob.glob(os.path.join(ckpt_dir, 'checkpoint-*')) if _complete(p)]
            if ckpts:
                # 必须按步数比大小：按目录名排会把 checkpoint-9 排到 120 后面
                resume_ckpt = max(ckpts, key=lambda p: int(p.rsplit('-', 1)[-1]))
                print('断点续训(完整检查点):', resume_ckpt, flush=True)
            else:
                # 宁可从零开始，也不拿半截文件续训
                print('未发现完整检查点，从头开始训练', flush=True)

    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume_ckpt)
    os.makedirs(out_dir, exist_ok=True)
    # 只存 adapter + 分词器，产物几 MB，基座不动
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    elapsed = time.time() - t0   # 总耗时

    # flag 还在 = 被暂停；这里只读不删，删除交给 control resume
    was_paused = os.path.exists(stop_flag)
    pause_state = os.path.join(log_dir, '%s_pause_state.json' % tag)
    os.makedirs(log_dir, exist_ok=True)
    json.dump({'paused': was_paused, 'global_step': trainer.state.global_step,
               'elapsed_sec': round(elapsed, 1),
               'ts': time.strftime('%Y-%m-%d %H:%M:%S'), 'stop_flag': stop_flag},
              open(pause_state, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('训练%s，耗时 %.1fs，global_step=%d，adapter: %s'
          % ('暂停(已保存断点)' if was_paused else '完成', elapsed,
             trainer.state.global_step, out_dir), flush=True)

    # 快照 = 原始训练参数 + 实际结果
    snap = dict(plan, steps_est=steps, samples=len(rows), elapsed_sec=round(elapsed, 1),
                paused=was_paused, global_step=trainer.state.global_step)
    json.dump(snap, open(os.path.join(log_dir, '%s_train_config.json' % tag), 'w',
                         encoding='utf-8'), ensure_ascii=False, indent=2)
    return snap


def make_lean_trainer():
    """返回带分块 CE 的 SFTTrainer 子类（类本身，实例由调用方创建）。

    延迟导入 chunk_ce，避免不用分块 CE 时也加载 trl。
    """
    from .chunk_ce import make_lean_sft_trainer_class
    return make_lean_sft_trainer_class()
