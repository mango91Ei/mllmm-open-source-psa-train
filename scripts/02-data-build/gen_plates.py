# -*- coding: utf-8 -*-
"""
gen_plates.py — 本地 Java 排盘引擎批量造真盘（s15 数据补全，手动执行）
=====================================================================
定位：解决 s15 计划里"新盘来源"缺口。本地开源工程 mllmm-open-source-psa
      含完整确定性排盘（PsaDataCal 等），历史已验证与 1221 逐字段一致。
      本脚本起本地 fat jar 服务，用 AES 封装请求，批量产出 23 字段真盘。

安全约束：
  1) 默认 dry-run：只打印请求样例与数量，不联网、不写文件。
  2) 必须 --confirm 才联网；本地服务地址可配（默认 127.0.0.1:1224）。
  3) 真盘事实由本地引擎确定性计算，不经任何大模型，事实 100% 准确。
  4) SHA256 去重（同 出生+性别 不重复造盘），事实门禁（23 字段齐全）。

前置（首次需构建 fat jar，一次性）：
  cd mllmm-open-source-psa（本地排盘后端工程根目录）
  mvn -q package -DskipTests
  # 产物 target/mllmm-open-source-psa-0.0.1-SNAPSHOT.jar
  java -jar target/mllmm-open-source-psa-0.0.1-SNAPSHOT.jar --server.port=1224
  # 服务起来后再跑本脚本 --confirm

加密口径（来自源码核对）：
  - 外层请求体：{"encryptedData": <base64>}
  - <base64> = AES/ECB/PKCS5Padding( json{"arrangeDate","gender","sysCode"}, key )
  - sysCode 本身也是密文：AES/ECB/PKCS5Padding("<sysCode 明文>", key)，经环境变量 PSA_SYS_CODE 传入
  - key = application.yml 的 crypto.aes.key（16 字节），经环境变量 PSA_AES_KEY 传入
  - 接口：POST http://127.0.0.1:1224/api/psa/arrangeInModel

用法：
  PY=python
  "$PY" scripts/02-data-build/gen_plates.py --dry-run --n 20                 # 预览
  "$PY" scripts/02-data-build/gen_plates.py --confirm --n 200 --start-date 1990-01-01 --end-date 2000-12-31
  "$PY" scripts/02-data-build/gen_plates.py --confirm --n 100 --genders 男,女 --seed 42

输出：data/jsonl/raw/s15_plates.jsonl —— 每行 {"birth":..., "gender":..., "plate":{23字段}}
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

import os, sys, json, time, hashlib, argparse, urllib.request, urllib.error, base64
from datetime import date, timedelta

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, 'data', 'jsonl', 'raw')
OUT = os.path.join(OUT_DIR, 's15_plates.jsonl')

URL = os.environ.get('PSA_PLATE_URL', 'http://127.0.0.1:1224/api/psa/arrangeInModel')
AES_KEY = os.environ.get('PSA_AES_KEY', '')  # 必填：application.yml 的 crypto.aes.key
SYS_CODE_PLAIN = os.environ.get('PSA_SYS_CODE', '')  # 必填：服务端约定的 sysCode 明文
PLATE_FIELDS = ['出生', '性别', '农历生辰', '四柱信息', '命宫', '身宫', '五行局',
                '阴阳', '命主', '身主', '紫微星', '化禄', '化权', '化科', '化忌',
                '先天卦', '后天卦', '时辰经络', '当令脏腑', '五行偏盛', '四化落宫',
                '空宫借宫', '十二宫']


def aes_ecb_b64(text):
    """AES/ECB/PKCS5Padding 加密，输出 base64 字符串。与 Java BusinessAesUtil 对齐。"""
    if not AES_KEY:
        raise SystemExit('缺少加密密钥：请设置环境变量 PSA_AES_KEY（application.yml 的 crypto.aes.key）')
    if not SYS_CODE_PLAIN:
        raise SystemExit('缺少 sysCode：请设置环境变量 PSA_SYS_CODE')
    key = AES_KEY.encode('utf-8')
    try:
        from Crypto.Cipher import AES
        from Crypto.Util.Padding import pad
        return base64.b64encode(AES.new(key, AES.MODE_ECB).encrypt(
            pad(text.encode('utf-8'), 16))).decode('ascii')
    except ImportError:
        # 回退：调用 openssl（若环境无 pycryptodome）
        import subprocess
        r = subprocess.run(['openssl', 'enc', '-aes-128-ecb', '-nosalt', '-base64',
                            '-K', key.hex()],
                           input=text.encode('utf-8'), capture_output=True)
        if r.returncode != 0:
            raise SystemExit('AES 加密失败：请 pip install pycryptodome 或确保 openssl 可用')
        # openssl base64 默认 64 字符换行，去掉所有空白以对齐 Java 单行密文
        return ''.join(r.stdout.decode('ascii').split())


def build_body(birth, gender):
    """构造加密请求体。birth 格式 'YYYY-MM-DD HH:MM:SS'。"""
    sys_code = aes_ecb_b64(SYS_CODE_PLAIN)
    plain = json.dumps({'arrangeDate': birth, 'gender': gender, 'sysCode': sys_code},
                       ensure_ascii=False, separators=(',', ':'))
    return {'encryptedData': aes_ecb_b64(plain)}


def call_plate(birth, gender, timeout=30):
    body = json.dumps(build_body(birth, gender), ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(URL, data=body,
                                 headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode('utf-8'))
    # Result<Object> 包装：{code, message, result}
    if not raw.get('ok', False) and raw.get('code') not in (0, 200, '0', '200'):
        raise RuntimeError('排盘失败: %s' % str(raw.get('message'))[:120])
    return raw.get('result')


def fact_gate(plate):
    """真盘门禁：23 字段齐全、十二宫 12 个、关键事实非空。"""
    if not isinstance(plate, dict):
        return False
    miss = [k for k in PLATE_FIELDS if k not in plate or plate[k] in (None, '')]
    if miss:
        return False
    g12 = plate.get('十二宫')
    if not isinstance(g12, dict) or len(g12) < 12:
        return False
    return True


def gen_dates(n, start, end, seed, genders):
    import random
    rnd = random.Random(seed)
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    span = (e - s).days
    out = []
    for _ in range(n):
        d = s + timedelta(days=rnd.randint(0, span))
        hh = rnd.randint(0, 23); mm = rnd.choice([0, 15, 30, 45])
        out.append(('%s %02d:%02d:00' % (d.isoformat(), hh, mm), rnd.choice(genders)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true', help='只预览不联网（默认行为也建议先看）')
    ap.add_argument('--confirm', action='store_true', help='显式联网造盘')
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--start-date', default='1985-01-01')
    ap.add_argument('--end-date', default='2000-12-31')
    ap.add_argument('--genders', default='男,女')
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    confirm = a.confirm and not a.dry_run
    genders = [g.strip() for g in a.genders.split(',') if g.strip()]

    samples = gen_dates(a.n, a.start_date, a.end_date, a.seed, genders)
    body_demo = build_body(samples[0][0], samples[0][1])
    print('模式: %s | 服务: %s | 数量: %d | 性别: %s' %
          ('联网造盘' if confirm else 'DRY-RUN(不联网)', URL, len(samples), genders))
    print('请求样例(第1条): %s %s' % (samples[0][0], samples[0][1]))
    print('加密请求体(前120字符): %s...' % json.dumps(body_demo, ensure_ascii=False)[:120])
    print('输出: %s' % OUT)
    if not confirm:
        print('\n[DRY-RUN] 未联网、未写文件。确认后加 --confirm 执行；首次需先构建并启动 fat jar。')
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    # 载入已造盘去重集合
    seen = set()
    if os.path.exists(OUT):
        for line in open(OUT, encoding='utf-8'):
            try:
                r = json.loads(line)
                seen.add(hashlib.sha256((r['birth'] + r['gender']).encode()).hexdigest())
            except Exception:
                pass
    ok = 0; fail = 0; dup = 0
    with open(OUT, 'a', encoding='utf-8') as f:
        for i, (birth, gender) in enumerate(samples, 1):
            h = hashlib.sha256((birth + gender).encode()).hexdigest()
            if h in seen:
                dup += 1; continue
            try:
                plate = call_plate(birth, gender)
                if not fact_gate(plate):
                    fail += 1
                    print('  %d/%d %s %s -> 门禁失败(字段不全)' % (i, len(samples), birth, gender))
                    continue
                f.write(json.dumps({'birth': birth, 'gender': gender, 'plate': plate,
                                    'hash': h}, ensure_ascii=False) + '\n')
                f.flush(); seen.add(h); ok += 1
                if i <= 3 or i % 20 == 0:
                    print('  %d/%d %s %s -> OK' % (i, len(samples), birth, gender), flush=True)
            except Exception as e:
                fail += 1
                print('  %d/%d %s %s -> 错误: %s' % (i, len(samples), birth, gender, str(e)[:80]), flush=True)
    print('\n=== 造盘完成 ===')
    print('成功 %d | 门禁失败 %d | 重复跳过 %d | 累计真盘 %d' % (ok, fail, dup, len(seen)))
    print('输出: %s' % OUT)
    print('下一步: 用 deepseek_expand.py 改写真盘 → build_s15_train.py 入库')


if __name__ == '__main__':
    main()
