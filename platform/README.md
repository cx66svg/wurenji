# 图溯无人机航拍影像检索与区域定位平台 V1.0

航拍影像空间定位工作站：上传局部图块，检索来源大图，返回 Top-5 来源图号、Top-1 像素定位框与相似度分数。

- 当前阶段：**V1.0 正式版**（2026-12-10）
- 正式名称：图溯无人机航拍影像检索与区域定位平台 V1.0
- 本地：<http://127.0.0.1:8200>
- 公网：<https://uav.426tree.top>（Cloudflare 命名隧道 `qiyuan-uav`，源站只绑 127.0.0.1:8200）
- 代码分支：`feat/platform`（未修改 `main`、`run.py`、比赛提交包）
- 数据目录：`D:\AI_Management\data\qiyuan-uav`（仓库外，私有）

## 0. 当前改版预览（2026-12-07）

- 隔离预览：`http://127.0.0.1:8201`（独立数据根 `D:\AI_Management\data\qiyuan-uav-preview`，独立端口，不影响公网 8200）。
- 视觉：浅色编辑式框架 + 深色影像画布；岩层紫 `#765775`、暖瓷白 `#F6F4F0`；顶部文字导航，无固定侧栏。
- 素材：已接入用户生成的 10 张图片（首屏、登录、4 张场景、2 张等高线纹理、2 个 Logo 方向）；当前 UI 使用 `logo-mark-02`。`hero-02`、`logo-03` 与 4 张 UI 效果图未提供，不影响当前页面。
- 布局：总览非对称网格、资源档案馆式网格、工作区大图优先、1920/1200/1024 响应式。
- 功能补齐：图库 Web 导入（ZIP、5–500 张）、账号管理（创建/启停/重置）、操作日志、权限隔离。
- 公网 `https://uav.426tree.top`（8200）在预览验收后合并部署；部署前仍保持改版前版本。

## 1. 已实现

| 模块 | 状态 |
|---|---|
| 公开门户 `/` | 已完成，合成示意影像，不含业务数据 |
| 登录 / 退出 / 会话 / CSRF / 登录限速 | 已完成，实测 |
| 态势总览 | 真实图库数、检索数、任务数、Worker 状态、最近记录 |
| 影像定位工作站 | 真实上传 → SQLite 队列 → 独立 Worker → Top-5 + bbox + 分数；缩放/拖动/框显隐/1:1/裁剪比对 |
| 影像资源 | 缩略图网格、分页、筛选、影像详情、图库版本与可见性；管理员 ZIP 导入（5–500 张） |
| 批量作业 | ZIP 上传（路径穿越/符号链接/大小/像素校验）、队列执行、逐条状态与失败原因 |
| 定位档案 | 真实历史、筛选、详情、人工复核（确认/存疑/待复核，不覆盖算法输出） |
| 精度实验室 | 真实运行 `validate.py`（val 77 / 296），R@1/R@5/Acc@0.5/Acc@0.75，口径与边界明示 |
| 成果中心 | CSV（BOM + 防公式注入）、JSON、PDF（中文字体，真实记录排版） |
| 运行控制台 | 服务/Worker/引擎参数/限制/操作日志/账号管理（创建/启停/重置）/修改口令 |
| 公网隔离 | 经 Cloudflare 的请求只能看到 `visibility='public'` 的图库；私有 val 图库与记录 403 |

## 2. 目录

```
qiyuan-uav/
├── run.py                    原始算法入口（未修改）
├── validate.py               原始评测脚本（未修改）
└── platform/
    ├── app/                  FastAPI、SQLite、鉴权、API
    │   ├── config.py
    │   ├── db.py
    │   ├── security.py
    │   ├── main.py
    │   └── static/          原生 HTML/CSS/JS，零构建
    ├── worker.py             独立推理 Worker（固定命令调用 run.py）
    ├── tools/                数据准备、基准、联调、安全与截图脚本
    ├── deploy/               start/stop/status/backup/公网隧道脚本
    ├── docs/                 测试报告、引擎适配、数据清单、限制、软著进度
    └── requirements.txt      依赖清单（目标版本）
```

## 3. 环境

当前实际运行环境（2026-12-11，exp17-tf900）：

- Python 3.12.15：`D:\qiyuan-uav-python\Scripts\python.exe`（到现有 Python 环境的 ASCII 路径联接，规避 PowerShell 对中文路径的解析问题）
- FastAPI 0.162.2 / Starlette 1.10 / Uvicorn 0.54 / PyJWT / python-multipart
- NumPy 2.5.4 / OpenCV 5.0 / Pillow / reportlab 5.1.3 / psutil
- 模型入口：`D:\AI_Management\work\qiyuan-uav-exp17\run.py`（`codex/r10-gpu-retrieval@05ba186`）
- 推理配置：`r10-base` + RootSIFT 切块（`TILE_FEATURES=900`、sparse 3、affine refine、rescue 0.8、CUDA）
- SQLite（WAL）；端口 8200；本地 GPU/CPU 推理

> **待办**：依赖下载受阻期间复用了本机已有 Python 环境。冻结前应使用 `platform/requirements.txt` 建立平台独立 venv，并重跑本文档中的测试。此项已列入《已知限制与下一步》。

## 4. 启动 / 停止 / 状态

```powershell
# 本地（Web + Worker）
powershell -ExecutionPolicy Bypass -File platform\deploy\start.ps1
powershell -ExecutionPolicy Bypass -File platform\deploy\status.ps1
powershell -ExecutionPolicy Bypass -File platform\deploy\stop.ps1

# 公网（Web + Worker + Cloudflare 隧道）
powershell -ExecutionPolicy Bypass -File platform\deploy\start-public.ps1
powershell -ExecutionPolicy Bypass -File platform\deploy\stop-public.ps1

# 一致性备份（SQLite checkpoint + 图库/查询/结果/配置）
powershell -ExecutionPolicy Bypass -File platform\deploy\backup.ps1
```

首次启动会在 `data\config\initial_admin_password.txt` 生成管理员账号与口令（权限 600 语义）；该文件不进入仓库、不在日志或接口中输出。登录后可在「运行控制台」修改口令。

## 5. 数据与可见性

| 图库 | 内容 | 可见性 | 用途 |
|---|---|---|---|
| `gv-001` | 官方训练包 val 77 图 + 77 缩略图，296 查询图块 | private | 本地真实检索、对账、精度评测 |
| `gv-syn-001` | 程序化合成 60 图 + 60 查询图块 | public | 公网演示；真实引擎在合成输入上的推理 |

隐藏评测集（1048 图库 / 836 查询）未访问、未进入仓库或公网。公网请求通过 Cloudflare 到达，携带 `CF-Connecting-IP`，服务端据此只返回 public 图库与对应记录；私有图库、原图、缩略图、查询、历史、评测接口一律 403。

定位框为来源原图上的像素坐标 `[x, y, 128, 128]`，当前没有地理配准依据，不表示经纬度。

## 6. 引擎边界

`run.py` 原样保留。Worker 每任务在 `data/jobs/<job>/input/` 构造 `info.json + queries.json + images/ + patches/`（原图硬链接，不复制），用**固定命令与固定参数**调用：

```
python run.py --input <任务目录> --output <任务目录>/pred.json \
  --shortlist 12 --anchor-max-count 64 --miss-shortlist 8 \
  --full-match-fallback 0 --fast-top5 1 --wide-search 1 --budget-seconds 600
```

网页不能传入命令、参数或服务器路径。详细说明见 [引擎适配说明](docs/引擎适配说明.md)。

## 7. 测试与证据

- [测试报告 2026-12-07](docs/测试报告-20261207.md)
- [引擎适配说明](docs/引擎适配说明.md)
- [数据清单](docs/数据清单.md)
- [已知限制与下一步](docs/已知限制与下一步.md)
- [软著材料进度](docs/软著材料进度.md)
- 截图（真实页面）：`D:\AI_Management\data\qiyuan-uav\reports\screenshots\final2-20261207-010938`
- 公网截图：`D:\AI_Management\data\qiyuan-uav\reports\screenshots\public2-20261207-011007`
- CLI/Web 对照：`D:\AI_Management\data\qiyuan-uav\reports\cli_web_compare.json`
- 精度评测：`D:\AI_Management\data\qiyuan-uav\reports\accuracy_latest.json`

## 8. 安全模型

- 所有业务 API 需登录；Cookie `HttpOnly + SameSite=Lax`，公网/HTTPS 自动加 `Secure`。
- 状态变更需 `X-CSRF-Token`（与 Cookie 双提交比对）。
- 登录失败限速；密码 scrypt 加盐散列。
- 上传：扩展名与真实解码、大小、像素上限；ZIP 拒绝绝对路径、`..`、符号链接、超量/超大条目。
- 响应头：CSP、X-Frame-Options DENY、nosniff、Referrer-Policy。
- 报告 CSV 对 `= + - @` 开头字段加前缀防公式注入。
- 公网与本地数据由 `CF-Connecting-IP` 与 `visibility` 双重隔离；公测未访问官方验证数据。

## 9. 已知限制

见 [已知限制与下一步](docs/已知限制与下一步.md)。当前最需要处理：平台独立 venv、图库导入 UI/API、操作员账号管理、批量逐条实时进度、Windows 服务/守护、软著用户手册与源码清单定稿。
