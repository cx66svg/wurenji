# Docker 容器验收包（第三轮候选版）

本目录用于在**有 Docker 的机器**上完成官方接口验收：构建镜像、导出 tar.gz、`--network none` 断网运行、核对输出。本机（Windows，i7-14650HX）没有 Docker/Podman，WSL 被安全策略拦截，构建与断网实测无法在此执行，故把全部步骤固化为可一键运行的脚本。

## 一、镜像内容与预期

- 构建上下文按 `.dockerignore` 白名单只打包三样：`Dockerfile`、`requirements.txt`、`run.py`，不含数据、虚拟环境、实验脚本。
- 基础镜像 `python:3.12-slim`；依赖 `numpy==2.3.5`、`opencv-python-headless==4.13.0.92`（PyPI 均有 cp312/manylinux x86_64 wheel，已核实）。
- 预计镜像体积 **270–310 MB**（基础镜像约 130 MB + 依赖约 145 MB），远低于官网 10 GB 上限。
- 入口 `CMD ["python", "/workspace/run.py"]`，不带参数即使用当前默认配置：`--anchor-max-count 64 --miss-shortlist 25 --full-match-fallback 1`，输入 `/input_path`、输出 `/output_path/pred.json`。

## 二、一键执行

```bash
bash build_and_test.sh
```

脚本依次完成：构建 → 记录镜像字节数 → `docker save | gzip` 导出 → `--network none` + 只读挂载运行 → 与 `expected_77_pred.json` 逐条核对。成功时最后打印 `PASS 592 records identical to baseline`。

## 三、手动命令（等价）

```bash
# 1. 构建（在项目根目录 C:\Users\Administrator\Desktop\无人机图像）
docker build -t qiyuan-drone:r5 .

# 2. 记录大小
docker image inspect qiyuan-drone:r5 --format '{{.Size}}'

# 3. 导出
docker save qiyuan-drone:r5 | gzip > qiyuan-drone-r5.tar.gz
ls -lh qiyuan-drone-r5.tar.gz

# 4. 断网运行（输入只读；296 个验证查询）
time docker run --rm --network none \
  -v /path/to/repro_20261201/local_input:/input_path:ro \
  -v /path/to/out:/output_path \
  qiyuan-drone:r5

# 5. 核对（与本地基准逐条一致，应输出 PASS 592 records identical）
python3 check_pred.py --pred /path/to/out/pred.json --expected expected_77_pred.json
```

## 四、验收标准

1. 镜像构建成功，体积记录在案（预期 <400 MB）。
2. `pred.json` 共 **592 条**（296 查询 × retrieval + grounding 各一条），与 `expected_77_pred.json` **逐条完全一致**（query_id、type、image_id、ranking、score、bbox 全等）。
3. 计分：R@1 296/296、R@5 296/296、精确坐标 296/296、估算总分 1.0。
4. 断网运行总耗时记录（本机 CPU 参考值：77 图库约 34–43 秒；容器首次运行可能因冷缓存略慢）。
5. 输入目录挂载为 `:ro`，运行结束后输入文件无任何改动。

## 五、正式规模运行（1048 图 / 836 查询）

```bash
timeout 3600 docker run --rm --network none \
  -v /data/official_input:/input_path:ro \
  -v /data/official_out:/output_path \
  qiyuan-drone:r5
```

按本机实测外推（粗筛 ∝ 图×查询、精匹配 ∝ 查询、全图匹配按失锚率）：失锚率 1% 约 10.5 分钟，10% 约 16 分钟，100% 约 71 分钟。60 分钟限时是否达标以正式机实测为准，`timeout 3600` 仅作兜底。

## 六、故障排查

| 现象 | 处理 |
| --- | --- |
| `ImportError: libGL.so.1` 或 `libglib-2.0.so.0` | 概率低（见第七节 ELF 分析），真出现时在 Dockerfile 的 `pip install` 前加 `RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*`，重建镜像 |
| 构建时 pip 超时 | 加国内镜像：`RUN pip install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt` |
| 输出与基准不一致 | 先用 `check_pred.py` 定位第一条差异；若仅耗时不同而记录全等，属正常 |

## 七、本机已完成的替代验证（无 Docker 条件下）

- **断网等价性**：`offline_guard.py` 在进程内禁用 `socket` / `create_connection` 后跑完整 CLI（77 图库 296 查询），输出与基准 **592 条逐条完全一致**。
- **只读输入**：将 `local_input` 全部 375 个文件设为只读后重跑，输出与基准一致，输入无改动。
- **静态依赖**：`run.py` / `validate.py` 无任何 `urllib` / `requests` / `socket` / HTTP 代码。
- **wheel 可用性**：opencv-python-headless 4.13.0.92 有 `cp37-abi3-manylinux_2_28_x86_64`，numpy 2.3.5 有 `cp312-manylinux_2_27/2_28_x86_64`。
- **系统库依赖（`elf_needed.py` 直读 ELF `DT_NEEDED`）**：
  - `cv2.abi3.so` 需要 `libc.so.6 / libm.so.6 / libpthread.so.0 / libdl.so.2 / libgcc_s.so.1 / libstdc++.so.6 / libz.so.1`，ffmpeg、libpng、libavif、OpenBLAS 全部以带哈希文件名的形式**随 wheel 打包**。
  - `numpy` 的 `_multiarray_umath...so` 同上，OpenBLAS 在 `numpy.libs/` 内自带。
  - 上述系统库在 `python:3.12-slim`（Debian bookworm 基础层 + apt）均已有，**不需要额外 `apt-get install`，也不需要 libgomp/libGL/libglib**。

以上五项把容器验收的剩余不确定性压缩到「Docker 引擎本身」与「容器内 Python 3.12 数值一致性」两点，后者需在有 Docker 的机器上由 `check_pred.py` 一次性确认。

## 八、平台提交口径（2026-12-01 从官网提交界面确认）

- 提交物：**Docker 镜像 `tar` / `tar.gz`，单个文件 ≤ 10 GB**（上传框文案「拖拽镜像包到此，或点击选择」「Docker 镜像 tar/tar.gz，≤10GB」）。
- 提交次数：**每日 5 次，全队共享，次日零点重置**。
- 审核：提交记录有状态列（待审核 / 已通过 / 失败 / 驳回），属人工或异步审核，出结果有延迟；驳回或失败一般附原因，可作为运行时错误的诊断渠道。
- 提交入口在赛道页「提交答案」弹窗，上传后按钮为「开始上传（可后台进行）」，不占用页面。

据此的提交步骤：

1. 有 Docker 的机器上 `bash build_and_test.sh`，确认 `PASS 592 records identical to baseline`。
2. 产出 `qiyuan-drone-r5.tar.gz`（脚本默认名），记录绝对路径、字节数、sha256。
3. 赛道页「提交答案」→ 拖入该 tar.gz → 开始上传 → 记录提交 ID 与提交时间。
4. 等状态从「待审核」变为「已通过 / 失败」，失败时按原因回修（最常见是入口或输出路径不符）。
5. 单日 5 次额度，建议首版只作探路，确认审核通过后再迭代；额度零点重置。
