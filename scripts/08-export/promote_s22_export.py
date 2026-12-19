#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
promote_s22_export.py — S22 合并 + 导出 GGUF F16/Q8_0 到开源目录（只导出，不动线上 latest）

链路同 S19：NF4基座→dequant fp16→GPU真fp16 merge(S22 adapter)→GGUF F16→Q8_0→Modelfile。
产物落地：环境变量 PSA_EXPORT_DIR（默认 <work_root>/export/S22-model），中间产物仍在 work_root/out。
绝不做 ollama create / cp，线上 latest 保持不动。

用法：
  python scripts/08-export/promote_s22_export.py --dry-run
  python scripts/08-export/promote_s22_export.py --confirm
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

import os, sys, json, time, argparse, subprocess, datetime, shutil

# 工作根默认=仓库根；导出目录默认 <work_root>/export/S22-model（都可用环境变量覆盖）
WORK_ROOT = os.environ.get(
    'PSA_WORK_ROOT',
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PY = os.environ.get('PSA_PYTHON', sys.executable)
CONVERT = os.environ.get('PSA_GGUF_CONVERT', 'convert_hf_to_gguf.py')
QUANT = os.environ.get('PSA_GGUF_QUANT', 'llama-quantize')

OUT_DIR = os.environ.get('PSA_EXPORT_DIR', os.path.join(WORK_ROOT, 'export', 'S22-model'))

NF4_BASE   = WORK_ROOT + '/out/merged_s07_fact'
FP16_BASE  = WORK_ROOT + '/out/fp16_s07_base_for_merge'
ADAPTER    = WORK_ROOT + '/out/adapter/s22_ca'
MERGED     = WORK_ROOT + '/out/merged_s22_ca_truefp16'
GGUF_F16   = WORK_ROOT + '/out/wh-ai-psa-s22-F16.gguf'
GGUF_Q8    = WORK_ROOT + '/out/wh-ai-psa-s22-Q8_0.gguf'
MODELFILE  = WORK_ROOT + '/Modelfile.wh-ai-psa.s22'
LOG        = WORK_ROOT + '/logs/promote_s22_export.log'

# 开源目录最终文件名
DST_F16     = OUT_DIR + '/wh-ai-psa-s22-F16.gguf'
DST_Q8      = OUT_DIR + '/wh-ai-psa-s22-Q8_0.gguf'
DST_MODELFILE = OUT_DIR + '/Modelfile'


def log(msg):
    line = '[%s] %s' % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), msg)
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def summary(obj):
    print('SUMMARY ' + json.dumps(obj, ensure_ascii=False), flush=True)


def run(cmd, env=None, timeout=7200):
    log('RUN: ' + ' '.join(str(x) for x in cmd[:6]) + ' ...')
    t0 = time.time()
    r = subprocess.run(cmd, cwd=WORK_ROOT, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                       errors='ignore', timeout=timeout)
    log('EXIT=%d (%.1fs) | %s' % (r.returncode, time.time() - t0,
                                  (r.stdout or '').replace('\n', ' ')[-800:]))
    # 保存每步完整日志
    tag = os.path.basename(str(cmd[1])) if len(cmd) > 1 else 'step'
    os.makedirs(WORK_ROOT + '/logs', exist_ok=True)
    with open(WORK_ROOT + '/logs/promote_s22_%s.out.log' % tag, 'a', encoding='utf-8') as f:
        f.write((r.stdout or '') + '\n')
    if r.returncode != 0:
        raise RuntimeError('步骤失败: ' + ' '.join(str(x) for x in cmd[:2]))
    return r


def has_weights(d):
    return (os.path.exists(d + '/model.safetensors') or
            os.path.exists(d + '/model-00001-of-00002.safetensors') or
            os.path.exists(d + '/model-00001-of-00003.safetensors'))


def gb(p):
    return os.path.getsize(p) / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--confirm', action='store_true')
    a = ap.parse_args()
    confirm = a.confirm and not a.dry_run

    log('=== S22 合并导出（adapter=%s → %s，只导出不部署）===' % (ADAPTER, OUT_DIR))

    if not confirm:
        summary({'ok': True, 'dry_run': True,
                 'adapter_exists': os.path.exists(ADAPTER + '/adapter_model.safetensors'),
                 'fp16_base_exists': has_weights(FP16_BASE),
                 'merged_exists': has_weights(MERGED),
                 'gguf_f16_exists': os.path.exists(GGUF_F16),
                 'gguf_q8_exists': os.path.exists(GGUF_Q8),
                 'out_dir': OUT_DIR,
                 'dst_f16': DST_F16, 'dst_q8': DST_Q8, 'dst_modelfile': DST_MODELFILE})
        return

    if not os.path.exists(ADAPTER + '/adapter_model.safetensors'):
        summary({'ok': False, 'reason': 'adapter 不存在: %s' % ADAPTER})
        sys.exit(2)
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. fp16 基座（NF4 → fp16，CPU，慢；已存在则跳过）
    if has_weights(FP16_BASE):
        c = json.load(open(FP16_BASE + '/config.json', encoding='utf-8'))
        if c.get('quantization_config'):
            raise RuntimeError('fp16 基座仍带量化标记: %s' % FP16_BASE)
        log('[1/5] fp16 基座已存在，跳过反量化')
    else:
        log('[1/5] 生成 fp16 基座（NF4 dequant，CPU，可能 10-20 分钟）...')
        env_cpu = os.environ.copy(); env_cpu['CUDA_VISIBLE_DEVICES'] = ''
        run([PY, WORK_ROOT + '/scripts/dequant_to_fp16.py', NF4_BASE, FP16_BASE], env=env_cpu)

    # 2. GPU 真 fp16 merge（S22 adapter）
    if has_weights(MERGED):
        log('[2/5] 合并产物已存在，跳过 merge')
    else:
        log('[2/5] GPU 真 fp16 merge（S22 adapter）...')
        env_gpu = os.environ.copy(); env_gpu.pop('CUDA_VISIBLE_DEVICES', None)
        env_gpu.update({'PSA_BASE_MODEL': FP16_BASE, 'PSA_ADAPTER': ADAPTER,
                        'PSA_MERGED_OUT': MERGED})
        run([PY, WORK_ROOT + '/scripts/merge_gpu_fp16.py'], env=env_gpu)

    # 3. GGUF F16
    if os.path.exists(GGUF_F16) and gb(GGUF_F16) > 1:
        log('[3/5] GGUF F16 已存在，跳过转换')
    else:
        log('[3/5] 转 GGUF F16 ...')
        env_cpu = os.environ.copy(); env_cpu['CUDA_VISIBLE_DEVICES'] = ''
        run([PY, CONVERT, MERGED, '--outfile', GGUF_F16, '--outtype', 'f16'], env=env_cpu)

    # 4. Q8_0
    if os.path.exists(GGUF_Q8) and gb(GGUF_Q8) > 1:
        log('[4/5] GGUF Q8_0 已存在，跳过量化')
    else:
        log('[4/5] 量化 Q8_0 ...')
        env_cpu = os.environ.copy(); env_cpu['CUDA_VISIBLE_DEVICES'] = ''
        run([QUANT, GGUF_F16, GGUF_Q8, 'Q8_0'], env=env_cpu)

    # 5. Modelfile（s15 schema，与 S19 口径一致）
    log('[5/5] 生成 Modelfile ...')
    env_mf = os.environ.copy(); env_mf['PSA_SCHEMA_MODULE'] = 'json_schema_s15'
    run([PY, WORK_ROOT + '/scripts/make_modelfile.py', '--gguf', GGUF_Q8, '--out', MODELFILE], env=env_mf)

    # 校验 GGUF
    for p in (GGUF_F16, GGUF_Q8):
        with open(p, 'rb') as f:
            magic = f.read(4).decode('ascii', 'ignore')
        if magic != 'GGUF' or gb(p) < 1:
            raise RuntimeError('GGUF 异常: %s magic=%s %.2fGB' % (p, magic, gb(p)))
        log('校验 %s: magic=%s %.2f GB' % (os.path.basename(p), magic, gb(p)))

    # 复制到开源目录
    log('复制产物到开源目录 %s ...' % OUT_DIR)
    for src, dst in ((GGUF_F16, DST_F16), (GGUF_Q8, DST_Q8)):
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy2(src, dst)
            log('  -> %s (%.2f GB)' % (os.path.basename(dst), gb(dst)))
    shutil.copy2(MODELFILE, DST_MODELFILE)
    log('  -> %s' % os.path.basename(DST_MODELFILE))

    tpl = open(DST_MODELFILE, encoding='utf-8').read()
    if 'FROM' not in tpl:
        raise RuntimeError('Modelfile 内容异常')

    log('=== 导出完成；线上 latest 未改动 ===')
    summary({'ok': True,
             'f16': os.path.basename(DST_F16), 'f16_gb': round(gb(DST_F16), 2),
             'q8': os.path.basename(DST_Q8), 'q8_gb': round(gb(DST_Q8), 2),
             'modelfile': os.path.basename(DST_MODELFILE), 'out_dir': OUT_DIR})


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        log('异常: ' + repr(e))
        summary({'ok': False, 'reason': repr(e)})
        sys.exit(1)
