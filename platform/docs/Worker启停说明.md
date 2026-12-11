# Worker 启停说明（exp17-tf900，进程级）

> 适用：`D:\AI_Management\work\qiyuan-uav` 的 8200 平台。  
> 约束：**不做系统服务、不做 watchdog**。Worker 由脚本以进程级环境变量启动；主机重启后手动拉起。

## 1. 当前模型配置

```
QIYUAN_ENGINE_RUN_PY=D:\AI_Management\work\qiyuan-uav-exp17\run.py
QIYUAN_ENGINE_TIMEOUT=3600
QIYUAN_MODEL_PROFILE=r10-base
QIYUAN_MODEL_DIR=D:\AI_Management\data\qiyuan-uav\models\r10
QIYUAN_MODEL_DEVICE=cuda
QIYUAN_SPARSE_RETRIEVAL=3
QIYUAN_SPARSE_AFFINE_REFINE=1
QIYUAN_SPARSE_RESCUE_SCALE=0.8
QIYUAN_SPARSE_WORKERS=4
QIYUAN_SPARSE_DEVICE=cuda
QIYUAN_TILE_FEATURES=900
QIYUAN_FIRST_CHOICE_MIN_INLIERS=5
TRANSFORMERS_OFFLINE=1
HF_HUB_OFFLINE=1
```

- 模型入口：`qiyuan-uav-exp17`，对应 `origin/codex/r10-gpu-retrieval @ 05ba186`。
- 运行的是 **exp17-tf900 的 RootSIFT 切块检索**；`r10-base` 表示本次不加载 DINO/LoFTR，只走 sparse。
- Worker Python：`D:\AI_Management\work\qiyuan-uav-r10\.venv-r10\Scripts\python.exe`（脚本会优先找 exp17 目录下的 `.venv-r10`，不存在则用这个共享环境）。
- Web 仍使用 `D:\qiyuan-uav-python\Scripts\python.exe`，两者互不影响。

## 2. 三个脚本

| 脚本 | 作用 |
|---|---|
| `platform\deploy\start-worker.ps1` | 先停旧 worker，再以 exp17 环境启动；等待状态文件 ready |
| `platform\deploy\stop-worker.ps1` | 只停本机 public 平台的 `worker.py`；不碰 Web、不碰 preview worker |
| `platform\deploy\status-worker.ps1` | 读 `worker_status.json` 并检查进程是否存活；不启停 |

脚本路径均在 `D:\AI_Management\work\qiyuan-uav\platform\deploy\`。

如果系统禁止直接执行 `.ps1`，改用：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\stop-worker.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\start-worker.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\status-worker.ps1
```

## 3. Web 已在运行：只重启 Worker

```powershell
cd D:\AI_Management\work\qiyuan-uav\platform\deploy
.\stop-worker.ps1
.\start-worker.ps1
.\status-worker.ps1
Invoke-RestMethod http://127.0.0.1:8200/healthz
```

`start-worker.ps1` 会先停旧 worker，避免重复消费队列；启动后写入 `data\qiyuan-uav\run\worker.pid`，状态在 `data\qiyuan-uav\logs\worker_status.json`。

## 4. 主机重启后完整顺序

```powershell
cd D:\AI_Management\work\qiyuan-uav\platform\deploy
.\start-public.ps1          # 启动 Web + 隧道 + 默认 worker
.\stop-worker.ps1           # 停掉默认 worker
.\start-worker.ps1          # 启动 exp17 worker
.\status-worker.ps1
Invoke-RestMethod http://127.0.0.1:8200/healthz
```

## 5. 日志

- `data\qiyuan-uav\logs\worker-exp17.out.log`
- `data\qiyuan-uav\logs\worker-exp17.err.log`
- `data\qiyuan-uav\logs\worker_status.json`
- `data\qiyuan-uav\jobs\<job_id>\engine.log`

## 6. 回退

- 旧 R10 启动器保留在 `platform\deploy\start-worker-legacy-r10.ps1`，仅用于回退：
  - 停当前 worker；
  - 用 legacy 脚本拉起旧的 `qiyuan-uav-r10` + `r10-both`；
  - 回退后重跑单图/批量，确认结果再决定是否恢复 exp17。
- 旧冻结版代码在 tag `v1.0-freeze-20261210`，不回退 tag 本身；模型切换是新冻结版。

## 7. 失败时

- 脚本会检查 exp17 `run.py` 和 `.venv-r10`；缺任何一项直接报路径，不会静默退回基线。
- 若 `status-worker.ps1` 显示 `Alive: False`，先看 `worker-exp17.err.log`；不要用“杀掉所有 python”的方式清理。
- `TRANSFORMERS_OFFLINE=1`、`HF_HUB_OFFLINE=1` 保留，避免运行时访问外网。
