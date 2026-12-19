# -*- coding: utf-8 -*-
"""GPU fp16 真合并 adapter —— 绕开 4bit merge 舍入误差 + CPU 内存不足。

背景：
  - merged_s07_fact 带 bnb 量化标记，from_pretrained 自动 4bit → 4bit merge 会让
    模型退回旧格式（s10 教训）
  - 纯 CPU fp16 merge 5.8GB 模型需要 >10GB 内存，本机只剩 5.4GB → offload 失败
  - 解决：GPU fp16 加载（5.8GB < 8GB 显存），真 fp16 merge

用法：
  PSA_BASE_MODEL=out/fp16_s07_base_for_merge \
  PSA_ADAPTER=out/adapter/s11_c3 \
  PSA_MERGED_OUT=out/merged_s11_c3_truefp16 \
  python scripts/08-export/merge_gpu_fp16.py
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

import os, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
BASE = os.environ.get('PSA_BASE_MODEL', os.path.join(ROOT, 'out', 'fp16_s07_base_for_merge'))
ADAPTER = os.environ.get('PSA_ADAPTER', os.path.join(ROOT, 'out', 'adapter', 's11_c3'))
OUT = os.environ.get('PSA_MERGED_OUT', os.path.join(ROOT, 'out', 'merged_s11_truefp16'))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

t0 = time.time()
print('[1/4] GPU fp16 加载基座:', BASE, flush=True)
tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    BASE, dtype=torch.float16, device_map={'': 0}, trust_remote_code=True,
    low_cpu_mem_usage=True)
print('  加载完成 %.1fs, 显存 %.2fGB' % (time.time()-t0, torch.cuda.memory_allocated()/1e9), flush=True)

print('[2/4] 加载 adapter:', ADAPTER, flush=True)
model = PeftModel.from_pretrained(model, ADAPTER)
print('[3/4] merge_and_unload (fp16 on GPU)...', flush=True)
model = model.merge_and_unload()
print('  merge 完成 %.1fs' % (time.time()-t0), flush=True)

os.makedirs(OUT, exist_ok=True)
print('[4/4] 保存真 fp16 合并模型 ->', OUT, flush=True)
model.save_pretrained(OUT, safe_serialization=True, max_shard_size='4GB')
tok.save_pretrained(OUT)
print('GPU fp16 合并完成，耗时 %.1fs -> %s' % (time.time()-t0, OUT), flush=True)
