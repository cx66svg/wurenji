# Worker 启停说明（R10，进程级）

> 适用：`D:\AI_Management\work\qiyuan-uav` 的 8200 平台。  
> 约束：**不做系统服务、不做 watchdog**。Worker 由脚本以进程级环境变量启动；主机重启后手动拉起。

## 1. 当前模型配置

```
QIYUAN_ENGINE_RUN_PY=D:\AI_Management\work\qiyuan-uav-r10\run.py
QIYUAN_ENGINE_TIMEOUT=900
QIYUAN_MODEL_PROFILE=r10-both
QIYUAN_MODEL_DIR=D:\AI_Management\data\qiyuan-uav\models\r10
QIYUAN_MODEL_DEVICE=cuda
TRANSFORMERS_OFFLINE=1
HF_HUB_OFFLINE=1
```

Worker Python：`D:\AI_Management\work\qiyuan-uav-r10\.venv-r10\Scripts\python.exe`。  
Web 仍使用 `D:\qiyuan-uav-python\Scripts\python.exe`，两者互不影响。

## 2. 三个脚本

| 脚本 | 作用 |
|---|---|
| `platform\deploy\start-worker.ps1` | 先停旧 worker，再以 R10 环境启动；等待状态文件 ready |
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
.\start-worker.ps1          # 启动 R10 worker
.\status-worker.ps1
Invoke-RestMethod http://127.0.0.1:8200/healthz
```

如果只关心本机 8200、不需要公网，可先启动 Web，再执行 `start-worker.ps1`；Web 的启动方式仍用 `start-public.ps1` 或原 `start.ps1`。

## 5. 日志

- `data\qiyuan-uav\logs\worker-r10.out.log`
- `data\qiyuan-uav\logs\worker-r10.err.log`
- `data\qiyuan-uav\logs\worker_status.json`
- `data\qiyuan-uav\jobs\<job_id>\engine.log`

## 6. 失败时

- 脚本会检查 `.venv-r10`、`run.py`、`models\r10\manifest.json`；缺任何一项直接报路径，不会静默退回基线。
- 若 `status-worker.ps1` 显示 `Alive: False`，先看 `worker-r10.err.log`；不要用“杀掉所有 python”的方式清理。
- 模型进程的 `TRANSFORMERS_OFFLINE=1`、`HF_HUB_OFFLINE=1` 必须保留，避免运行时访问外网。
