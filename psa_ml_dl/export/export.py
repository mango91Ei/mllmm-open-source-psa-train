# -*- coding: utf-8 -*-
"""
    export.py — 合并 fp16 / 生成 Modelfile / 打印 GGUF 上线命令链。

    ~~~ 作用
        merge_fp16 把 adapter 焊进基座；make_modelfile 用 schema 的 SYSTEM 生成 Modelfile；
        print_export_plan 打印 7 步命令
        上下游 => cli.py 的 cmd_export → 本文件三个函数；消费 train 产出的 adapter 与
        schema 里的唯一提示词

        关键概念
            1. fp16 真合并=把 LoRA 增量加进基座，得到独立完整模型，推理不再多算一条分支

            2. 为什么用 GPU+fp16=4bit 合并会累积舍入误差，CPU 上又慢又容易 OOM

            3. GGUF=llama.cpp/ollama 的模型格式

            4. Q8_0=8bit 量化档（体积约 F16 一半，质量损失极小）

        注意 => Modelfile 模板的四层大括号不能改（源码 4 个 → 文件 2 个 → ollama 眼里
        1 个模板语法）；本模块只打印命令、不执行；7 步链不自动改 latest，上线由人工确认
"""

import os

import time

from ..schema.loader import get_prompt


def merge_fp16(cfg, run=False):
    """把 adapter 与基座真 fp16 合并到 export.merged_dir；run=False 只打印计划。"""
    ex = cfg.get('export', {}) or {}
    base = get_path(cfg, 'paths.base_model')
    adapter = get_path(cfg, 'stage.out_dir')
    out = ex.get('merged_dir')

    # 先把三个目录打清楚：合并要跑十几分钟，路径错别等跑完才发现
    print('=== fp16 合并 ===')
    print('  基座:', base)
    print('  adapter:', adapter)
    print('  输出:', out)

    if not run:
        print('  (dry-run；加 --run 真正执行合并，需要 GPU)')
        return

    # 延迟导入：只有 --merge-run 才需要 torch 等重依赖
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    t0 = time.time()

    print('[1/4] GPU fp16 加载基座:', base, flush=True)

    # 分词器合并用不到，但保存时要一起存，否则转 GGUF 拿不到词表
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)

    # fp16 加载、整模型放 0 号卡、边加载边搬 GPU（降峰值内存）
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.float16, device_map={'': 0}, trust_remote_code=True,
        low_cpu_mem_usage=True)

    print('[2/4] 加载 adapter:', adapter, flush=True)
    model = PeftModel.from_pretrained(model, adapter)

    # merge=把 LoRA 增量加进基座权重，unload=卸掉 LoRA 外壳，得到普通模型
    print('[3/4] merge_and_unload (fp16 on GPU)...', flush=True)
    model = model.merge_and_unload()

    os.makedirs(out, exist_ok=True)

    print('[4/4] 保存真 fp16 合并模型 ->', out, flush=True)
    model.save_pretrained(out, safe_serialization=True, max_shard_size='4GB')

    tok.save_pretrained(out)

    print('合并完成 %.1fs -> %s' % (time.time() - t0, out), flush=True)


def get_path(cfg, dotted):
    """按点路径取嵌套字典的值，任一层缺失返回 None（不抛异常）。"""
    cur = cfg
    for part in dotted.split('.'):
        cur = cur.get(part) if isinstance(cur, dict) else None
    return cur


# Modelfile 模板：FROM 模型文件 / TEMPLATE 对话模板（ChatML）/ SYSTEM 系统提示词（来自 schema）/ PARAMETER 采样参数
MODELFILE_TPL = '''FROM {gguf}

TEMPLATE """{{{{ if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
<|im_start|>assistant
"""

SYSTEM """{system}"""

PARAMETER temperature {temp}
PARAMETER top_p {topp}
PARAMETER num_predict {npred}
'''


def make_modelfile(cfg, gguf=None, out=None, temperature='0', top_p='1', num_predict='4096',
                   write=True):
    """用 schema 的唯一 SYSTEM 提示词渲染 Modelfile，返回全文（write=True 时写盘）。"""
    ex = cfg.get('export', {}) or {}

    # 没写 schema 就退到 s15，保证 get_prompt 不拿到 None
    schema = cfg.get('schema', 's15')

    SYSTEM_PROMPT, _ = get_prompt(schema)

    # 三级降级取值，最后兜 '' 保证后面 replace 不炸
    gguf = gguf or ex.get('gguf_q8') or ''

    out = out or ex.get('modelfile') or 'Modelfile.generated'

    # 模板里 {{{{ }}}} 会在 format 后变成 {{ }}，交给 ollama 的 Go 模板
    txt = MODELFILE_TPL.format(gguf=str(gguf).replace('\\', '/'), system=SYSTEM_PROMPT,
                               temp=temperature, topp=top_p, npred=num_predict)

    if write:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

        # newline='\n' 强制 LF：CRLF 会让 ollama 解析出多余不可见字符，模板匹配失败
        open(out, 'w', encoding='utf-8', newline='\n').write(txt)

        print('已生成 Modelfile:', out, '| SYSTEM 长度 %d 字' % len(SYSTEM_PROMPT))

    return txt


def print_export_plan(cfg):
    """打印 7 步上线命令链（含备份/回退），脚本本身不执行、不改线上 latest。"""
    ex = cfg.get('export', {}) or {}

    # 全部带兜底默认值：配置缺项也只打出空路径/占位名，不抛异常
    tag = cfg.get('stage', {}).get('tag', 'sXX_ca')
    name = cfg.get('stage', {}).get('name', 'sXX')
    merged = ex.get('merged_dir', '')
    gguf_f16 = ex.get('gguf_f16', '')
    gguf_q8 = ex.get('gguf_q8', '')
    modelfile = ex.get('modelfile', '')
    ollama_tag = ex.get('ollama_tag', 'wh-ai-psa:%s' % name)
    rollback_tag = ex.get('rollback_tag', 'wh-ai-psa:%s-rollback' % name)

    print('=== Stage5 上线命令链（人工执行；latest 需你确认后才改）===')

    # 0 可选补丁 → 1 合并 → 2 转 GGUF → 3 量化 → 4 Modelfile → 5 建 tag → 6 切 latest（先备份旧 latest）→ 7 回退
    print('  0) 可选：套句短串补丁: python -m psa_ml_dl cliche-patch apply')
    print('  1) 合并 fp16     : python -m psa_ml_dl export --config <cfg> --merge-run')
    conv = os.environ.get('PSA_GGUF_CONVERT', 'convert_hf_to_gguf.py')
    quant = os.environ.get('PSA_GGUF_QUANT', 'llama-quantize')
    print('  2) 转 GGUF F16   : python %s %s --outfile %s --outtype f16' % (conv, merged, gguf_f16))
    print('  3) 量化 Q8_0     : %s %s %s Q8_0' % (quant, gguf_f16, gguf_q8))
    print('  4) 生成 Modelfile: python -m psa_ml_dl export --config <cfg> --modelfile --gguf %s --out %s' % (gguf_q8, modelfile))
    print('  5) 建 tag        : ollama create %s -f %s' % (ollama_tag, modelfile))
    # 第 6 步唯一会让线上换模型：先把旧 latest 备份成 rollback，再切
    print('  6) 切 latest     : ollama cp wh-ai-psa:latest %s && ollama cp %s wh-ai-psa:latest' % (rollback_tag, ollama_tag))
    print('  7) 回退          : ollama cp %s wh-ai-psa:latest' % rollback_tag)
