"""把 bitsandbytes NF4 量化模型反量化回 fp16，供 convert_hf_to_gguf 使用。
全程 CPU，不占用 GPU（避免与在跑的训练冲突）。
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

import sys, os, json, time
import torch
import torch.nn as nn
import bitsandbytes as bnb
import bitsandbytes.functional as bnbF
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SRC = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('PSA_WORK_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))) + '/out/merged_s07_fact'
DST = sys.argv[2] if len(sys.argv) > 2 else os.environ.get('PSA_WORK_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))) + '/out/fp16_s07_for_gguf'

print('源(NF4):', SRC, flush=True)
print('目标(fp16):', DST, flush=True)
t0 = time.time()

# CPU 加载 NF4 模型（llm_int8_enable_fp32_cpu_offload 允许纯 CPU 4bit）
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    llm_int8_enable_fp32_cpu_offload=True,
)
print('加载 NF4 模型到 CPU...', flush=True)
model = AutoModelForCausalLM.from_pretrained(
    SRC, quantization_config=bnb_cfg, dtype=torch.float16,
    device_map='cpu', trust_remote_code=True, low_cpu_mem_usage=True,
)
print('加载完成 %.1fs' % (time.time() - t0), flush=True)

# 递归把 Linear4bit 换成 fp16 nn.Linear
count = [0]
def dequant_recursive(module):
    for name, child in list(module.named_children()):
        if isinstance(child, bnb.nn.Linear4bit):
            # bnb 0.50.x: 用 functional.dequantize_4bit + Params4bit.quant_state
            w = bnbF.dequantize_4bit(child.weight.data, quant_state=child.weight.quant_state).to(torch.float16)
            new = nn.Linear(child.in_features, child.out_features,
                            bias=child.bias is not None, dtype=torch.float16)
            with torch.no_grad():
                new.weight.copy_(w)
                if child.bias is not None:
                    new.bias.copy_(child.bias.data.to(torch.float16))
            setattr(module, name, new)
            count[0] += 1
        else:
            dequant_recursive(child)

print('开始反量化 Linear4bit...', flush=True)
dequant_recursive(model)
print('反量化完成: %d 层, %.1fs' % (count[0], time.time() - t0), flush=True)

os.makedirs(DST, exist_ok=True)
print('保存 fp16 模型...', flush=True)
# save_pretrained 会先写 config.json（此时 model.config 仍带量化标记），
# 保存后我们再从文件里删掉 quantization_config，避免 to_dict() 崩溃。
model.save_pretrained(DST, safe_serialization=True, max_shard_size='4GB')
tok = AutoTokenizer.from_pretrained(SRC, trust_remote_code=True)
tok.save_pretrained(DST)

# 保存完成后，直接改 config.json 文件删除量化标记
cfg_path = DST + '/config.json'
c = json.load(open(cfg_path, encoding='utf-8'))
c.pop('quantization_config', None)
c['torch_dtype'] = 'float16'
c['_name_or_path'] = DST
with open(cfg_path, 'w', encoding='utf-8') as f:
    json.dump(c, f, ensure_ascii=False, indent=2)
print('保存完成，总耗时 %.1fs' % (time.time() - t0), flush=True)

# 校验：config 无量化标记
c = json.load(open(cfg_path, encoding='utf-8'))
print('校验 quantization_config:', c.get('quantization_config'), flush=True)
sz = sum(os.path.getsize(DST + '/' + f) for f in os.listdir(DST) if f.endswith('.safetensors')) / 1e9
print('fp16 大小: %.2f GB' % sz, flush=True)
