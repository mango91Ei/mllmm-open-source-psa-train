# 02-data-build — 训练数据构建

> 英文目录名含义：`data-build` = 训练数据构建。

**目录作用**：负责"进训练前的数据准备"——把上一代数据改造成下一代训练集，
以及调用本地排盘引擎批量生成新的真盘。每代构建都内置门禁，不过门禁一字节不落盘。

## 包含脚本

| 脚本 | 作用 |
|---|---|
| `build_s22_train.py` | S22 数据构建：在命格总览注入权威四化总述句，并做涨字门禁（字数涨幅 <8%）与字段校验；默认 dry-run，`--confirm` 才写文件 |
| `gen_plates.py` | 调本地排盘引擎（1224 端口）批量造真盘：AES/ECB 封装请求、SHA256 去重、23 字段完整度门禁；默认 dry-run，`--confirm` 才联网 |

## 使用方式

```bash
# S22 数据构建（dry-run 先看门禁报告，通过后加 --confirm 落盘）
python scripts/02-data-build/build_s22_train.py
python scripts/02-data-build/build_s22_train.py --confirm

# 批量造盘（需先启动本地排盘后端；密钥/编码走环境变量）
export PSA_AES_KEY=<application.yml 的 crypto.aes.key>
export PSA_SYS_CODE=<服务端约定的 sysCode 明文>
python scripts/02-data-build/gen_plates.py --dry-run --n 20
python scripts/02-data-build/gen_plates.py --confirm --n 200 --start-date 1990-01-01 --end-date 2000-12-31
```

## 注意

- 输入/输出默认都在仓库根的 `data/`、`logs/` 下，**这些目录不随仓库分发**，需自备数据。
- `gen_plates.py` 不内置任何密钥，缺 `PSA_AES_KEY` / `PSA_SYS_CODE` 会直接报错退出。
- 造盘地址可用 `PSA_PLATE_URL` 覆盖（默认 `http://127.0.0.1:1224/api/psa/arrangeInModel`）。
