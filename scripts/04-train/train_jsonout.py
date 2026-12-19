# -*- coding: utf-8 -*-
"""
阶段C 训练入口：严格 JSON 出参格式微调（QLoRA）
================================================
基于阶段B merged_s03b 做增量训练，让模型从「两段式文本」改为「16字段紧凑JSON」输出。

关键修正（对比阶段B）：
  - eval_strategy='no'：阶段B 教训——训练结束评估需 9.66GB 触发 OOM。本版关闭内置评估，
    改由独立 infer_jsonout.py 在合并后验证。
  - max_length 默认 2560（实测 p95≈2784 字符，2560 token 覆盖绝大多数；显存约 7.8GB）
  - 支持断点续训（PSA_RESUME）、基座/输出目录 env 覆盖。

用法（全部 D 盘）：
  PY=python
  # 冒烟（2步验证管线）
  $PY scripts/04-train/train_jsonout.py smoke
  # 训练（建议先 smoke 再 train）
  $PY scripts/04-train/train_jsonout.py train --data data/jsonl/train/base_train.jsonl --epochs 2 --max-len 2560
  # 状态 / 合并
  $PY scripts/04-train/train_jsonout.py status
  $PY scripts/04-train/train_jsonout.py merge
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

import os, sys, json, glob, argparse, time, random

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, HERE)  # 工程内自包含：外部 training-result/scripts 已并入本目录
# 提示词来源可切换：默认生产 json_schema；s12 一体化任务设 PSA_SCHEMA_MODULE=json_schema_s12
_SCHEMA_MODULE = os.environ.get('PSA_SCHEMA_MODULE', '')
if _SCHEMA_MODULE:
    _schema = __import__(_SCHEMA_MODULE)
    SYSTEM_PROMPT, USER_TASK = _schema.SYSTEM_PROMPT_S12, _schema.USER_TASK_S12
else:
    from json_schema import SYSTEM_PROMPT, USER_TASK

# 默认值均可被环境变量覆盖；默认指向本仓库 out/ 下的基座（见 configs/base.yaml: paths）
TRAIN_RESULT = os.environ.get('PSA_TRAIN_RESULT', ROOT)
BASE_MODEL = os.environ.get('PSA_BASE_MODEL', os.path.join(ROOT, 'out', 'merged_s07_fact'))
FALLBACK_MODEL = os.environ.get('PSA_FALLBACK_MODEL',
                                os.path.join(ROOT, 'training', 'models', 'Qwen2.5-3B-Instruct'))
DATA_DIR = os.path.join(ROOT, 'data')
OUT_DIR = os.environ.get('PSA_OUT_DIR', os.path.join(ROOT, 'out', 'adapter', 's05_jsonout'))
MERGED_OUT = os.environ.get('PSA_MERGED_OUT', os.path.join(ROOT, 'out', 'merged_s05_jsonout'))
LOG_DIR = os.path.join(ROOT, 'logs')
TMP_DIR = os.path.join(ROOT, 'tmp')

# system / user 指令均取自 json_schema 唯一真源，与 infer_jsonout.py 完全一致


def _as_text(v):
    """兼容 str（c2 历史数据）与 dict（c3 数据）；dict 用与 infer_jsonout.gen 同构的紧凑 JSON。"""
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False, separators=(',', ':'))
    return str(v or '')


def to_text(rec):
    """与 infer_jsonout.gen() 完全同构：system=SYSTEM_PROMPT，user=USER_TASK+盘面。"""
    user_task = USER_TASK
    user = user_task + '\n\n' + _as_text(rec.get('input'))
    ans = _as_text(rec.get('output'))
    return (f'<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n'
            f'<|im_start|>user\n{user}<|im_end|>\n'
            f'<|im_start|>assistant\n{ans}<|im_end|>')


def load_data(path, limit=0):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def write_train_jsonl(rows):
    os.makedirs(TMP_DIR, exist_ok=True)
    tp = os.path.join(TMP_DIR, '_train_jsonout.jsonl')
    ep = os.path.join(TMP_DIR, '_eval_jsonout.jsonl')
    with open(tp, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps({'text': to_text(r)}, ensure_ascii=False) + '\n')
    n_eval = max(8, int(len(rows) * 0.02))
    with open(ep, 'w', encoding='utf-8') as f:
        for r in rows[:n_eval]:
            f.write(json.dumps({'text': to_text(r)}, ensure_ascii=False) + '\n')
    return tp, ep


def _setup_model(model_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=bnb,
        dtype=torch.bfloat16, device_map={'': 0}, trust_remote_code=True)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    # PSA_INIT_ADAPTER 可指定“从哪个 adapter 初始化”，与保存目录 OUT_DIR 解耦；
    # 未指定时沿用原逻辑：从 OUT_DIR 自身续训。
    init_adapter = os.environ.get('PSA_INIT_ADAPTER', '')
    resume_path = init_adapter if init_adapter else OUT_DIR
    resume = os.path.exists(os.path.join(resume_path, 'adapter_config.json'))
    if resume and (init_adapter or os.environ.get('PSA_RESUME', '1') == '1'):
        model = PeftModel.from_pretrained(model, resume_path, is_trainable=True)
        print('从已有 adapter 续训:', resume_path)
    else:
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM',
            target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
    return model, tok


def run_smoke(max_len=2560, data_path=None):
    from trl import SFTTrainer, SFTConfig
    from datasets import load_dataset
    rows = load_data(data_path or os.path.join(DATA_DIR, 'jsonl', 'train', 'base_train.jsonl'), limit=60)
    tp, ep = write_train_jsonl(rows)
    ds = load_dataset('json', data_files={'train': tp, 'eval': ep})
    model_path = BASE_MODEL if os.path.exists(os.path.join(BASE_MODEL, 'config.json')) else FALLBACK_MODEL
    model, tok = _setup_model(model_path)
    args = SFTConfig(output_dir=os.path.join(LOG_DIR, 'smoke_json'), max_steps=2,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=1e-4, logging_steps=1, bf16=True, report_to='none',
        gradient_checkpointing=True, optim=os.environ.get('PSA_OPTIM', 'adamw_torch'),
        max_length=max_len, dataset_num_proc=1, eval_strategy='no')
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds['train'], processing_class=tok)
    trainer.train()
    import torch
    print('峰值显存: %.2f GB' % (torch.cuda.max_memory_allocated() / 1024**3))
    print('SMOKE_OK max_len=%d' % max_len)


def run_train(data_path, epochs=2, lr=1e-4, max_len=4096):
    from trl import SFTTrainer, SFTConfig
    from datasets import load_dataset
    rows = load_data(data_path)
    print('训练样本数:', len(rows))
    # 前置校验：样本 token 全部须 ≤ max_len，否则 output 会被截断，模型学不到完整输出
    # （s10 曾因 max_len=2560 < 样本 2764-3944 导致 5/5 输出格式跑偏，训完才发现）
    try:
        from transformers import AutoTokenizer
        _chk_tok = AutoTokenizer.from_pretrained(
            BASE_MODEL if os.path.exists(os.path.join(BASE_MODEL, 'config.json')) else FALLBACK_MODEL,
            trust_remote_code=True)
        _lens = [len(_chk_tok.encode(to_text(r))) for r in rows]
        _over = sum(1 for x in _lens if x > max_len)
        print('token 长度: min=%d p50=%d max=%d, 超 max_len=%d 的 %d 条'
              % (min(_lens), sorted(_lens)[len(_lens)//2], max(_lens), max_len, _over), flush=True)
        if _over:
            raise RuntimeError('有 %d 条样本 token 超过 max_len=%d 会被截断，训练必失败，'
                               '请增大 max_len（建议 ≥ %d）后重跑' % (_over, max_len, max(_lens) + 32))
    except ImportError:
        print('[警告] 无法加载 tokenizer 做长度校验，跳过', flush=True)
    tp, ep = write_train_jsonl(rows)
    ds = load_dataset('json', data_files={'train': tp, 'eval': ep})
    os.makedirs(LOG_DIR, exist_ok=True)
    model_path = BASE_MODEL if os.path.exists(os.path.join(BASE_MODEL, 'config.json')) else FALLBACK_MODEL
    print('基座:', model_path)
    model, tok = _setup_model(model_path)
    args = SFTConfig(
        output_dir=os.environ.get('PSA_CKPT_DIR', os.path.join(LOG_DIR, 's05_json_ckpt')),
        num_train_epochs=epochs, per_device_train_batch_size=1,
        gradient_accumulation_steps=16, learning_rate=lr,
        lr_scheduler_type='cosine', warmup_ratio=0.03,
        logging_steps=5,
        save_steps=int(os.environ.get('PSA_SAVE_STEPS', '5')),
        save_total_limit=None,
        bf16=True, gradient_checkpointing=True, report_to='none',
        optim=os.environ.get('PSA_OPTIM', 'adamw_torch'), max_grad_norm=0.3, seed=42,
        max_length=max_len, dataset_num_proc=1, eval_strategy='no',
    )
    steps = max(1, len(rows) // 16) * epochs
    print('max_length=%d epochs=%d 预计总步数≈%d' % (max_len, epochs, steps))
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds['train'], processing_class=tok)
    ckpts = glob.glob(os.path.join(args.output_dir, 'checkpoint-*'))
    resume_ckpt = None
    if os.environ.get('PSA_RESUME', '1') == '1' and ckpts:
        resume_ckpt = max(ckpts, key=lambda p: int(p.rsplit('-', 1)[-1]))
        print('断点续训:', resume_ckpt)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume_ckpt)
    model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    print('训练完成，耗时 %.1fs adapter:' % (time.time() - t0), OUT_DIR)


def run_merge():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    if not os.path.exists(os.path.join(OUT_DIR, 'adapter_config.json')):
        print('无可合并 adapter'); return
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb,
        dtype=torch.bfloat16, device_map={'': 0}, trust_remote_code=True)
    model = PeftModel.from_pretrained(model, OUT_DIR).merge_and_unload()
    os.makedirs(MERGED_OUT, exist_ok=True)
    model.save_pretrained(MERGED_OUT, safe_serialization=True)
    tok.save_pretrained(MERGED_OUT)
    print('合并完成:', MERGED_OUT)


def run_status():
    print('基座:', BASE_MODEL, '存在' if os.path.exists(os.path.join(BASE_MODEL,'config.json')) else '缺失')
    print('数据:', DATA_DIR)
    print('adapter:', OUT_DIR, '存在' if os.path.exists(os.path.join(OUT_DIR,'adapter_config.json')) else '未训练')
    print('merged:', MERGED_OUT, '存在' if os.path.exists(os.path.join(MERGED_OUT,'config.json')) else '未合并')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['smoke','train','merge','status'])
    ap.add_argument('--data', default=os.path.join(DATA_DIR, 'jsonl', 'train', 'base_train.jsonl'))
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--max-len', type=int, default=2560)
    a = ap.parse_args()
    {'smoke': lambda: run_smoke(a.max_len, a.data),
     'train': lambda: run_train(a.data, a.epochs, a.lr, a.max_len),
     'merge': run_merge, 'status': run_status}[a.action]()


if __name__ == '__main__':
    main()
