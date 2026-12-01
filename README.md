# 无人机视角图搜图定位

用 128×128 查询图块在航拍图库中找来源图，并输出图块在来源图上的位置。基线用稀疏像素查找精确裁剪位置，同时用缩略图模板匹配和原图精匹配处理有像素变化的图块。全程在 CPU 上运行，所需依赖为 NumPy 和 OpenCV。OpenCV 采用 Apache 2.0 许可，Python wheel 及其随附组件的许可见 [PyPI 包说明](https://pypi.org/project/opencv-python-headless/4.13.0.92/#licensing)。

## 当前状态（2026-12-01）

第三轮改动已并入 `run.py`：精确锚点允许重复出现（≤64 次）并做 128×128 逐像素确认，未命中的查询回退到扩大候选加全图原尺寸匹配。556 张图库（296 查询）实测 R@1、R@5、精确坐标均为 296/296，估算总分 1.0，全流程 167.9 秒；77 图库同样 1.0。命令行默认值即此配置，`predict()` 默认仍为旧行为，`validate.py` 的基线复现不受影响。

Docker 构建与断网实测本机无法执行（没有容器引擎），操作步骤见 [云端打包指南.md](云端打包指南.md)；各轮实验记录、失败分析与交付报告在 `repro_20261201/`。

## 比赛口径

初赛时间为 2026 年 12 月 1 日至 12 月 14 日 23:59:59。官网当前列出 1,048 张评测图库大图和 836 张查询图块。每个 `query_id` 输出一条 `retrieval` 和一条 `grounding`，后者的 `image_id` 由检索预测得到。`bbox` 使用原图左上角坐标 `[x, y, 128, 128]`。页面技术指引说明判分端会绕中心放大 3 倍。

总分为 `0.1 × R@1 + 0.2 × R@5 + 0.6 × Acc@0.5 + 0.1 × Acc@0.75`。提交 `tar` 或 `tar.gz` 镜像，官网上限 10 GB，评测独占 RTX 4090 24 GB、断网、限时 60 分钟。训练包内附的 README 仍是旧版口径。 [官方赛题与提交规范](http://121.196.102.212/portal/track/1856158738000052240)

## 本地复现

使用 Python 3.12，在本目录的 PowerShell 中运行。验证脚本直接读取下载的 ZIP。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$archive = Join-Path $env:USERPROFILE 'Desktop\qiyuan_patch_train_v1.zip'
.\.venv\Scripts\python.exe validate.py $archive
.\.venv\Scripts\python.exe validate.py $archive --add-train-distractors --output val_556_metrics.json
.\.venv\Scripts\python.exe validate.py $archive --jpeg-quality 85 --output val_jpeg85_metrics.json
```

基础验证使用官方 `val` 的 77 张图和 296 条查询。扩大图库时加入 479 张训练干扰图，保留相同的 296 条查询。压缩测试只把查询图块重新编码成 JPEG，图库保持原样。脚本同时记录原尺寸 IoU 和两框中心不变、边长放大 3 倍后计算的未裁边 IoU，后者用于本地估分。

| 本地验证 | R@1 | R@5 | Acc@0.5 | Acc@0.75 | 估算总分 | CPU 用时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始验证集，77 张图库 | 294/296 | 295/296 | 293/296 | 293/296 | 0.9916 | 41.8 秒 |
| 扩大图库，556 张 | 293/296 | 294/296 | 293/296 | 293/296 | 0.9905 | 246.2 秒 |
| JPEG 质量 85，77 张图库 | 288/296 | 292/296 | 284/296 | 283/296 | 0.9659 | 41.0 秒 |

已用模拟的 `info.json` 和 `queries.json` 核对推理入口能读中文文件名并生成两类输出。Docker 构建、线上计分和正式评测规模下的耗时待验证。

## 何时训练

训练包实有 495 张训练大图和 2,180 个训练图块，验证集有 77 张大图和 296 个图块。2,476 个图块均能在对应框位置逐像素复原。两组共享 16 张字节完全相同的大图，从训练侧移除这 16 张图和对应 153 个图块，余下 479 张大图、2,027 个官方标注图块。按拍摄批次检查相邻帧后，可另留一组场景独立验证集。

1. 先交付模板匹配基线。记录真实图进入候选的比例、精确坐标命中数、四项计分指标、运行时长和镜像大小。按场景和失败原因抽查错例。
2. 若主要问题出在粗筛，训练共享权重的双分支局部描述子。用 ImageNet 预训练 ResNet-18，接 128 维归一化向量。正样本用同一位置的原图裁块及轻量 JPEG、亮度、模糊增强。负样本选同图不重叠区域及其他场景的相似纹理，并排除相邻帧中可匹配的重复区域。 [Torchvision 预训练权重](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
3. 用对比损失训练，起点可设 AdamW、学习率 `3e-4`、每批 32 对样本、10–20 轮。先训练投影层，验证确认有增益再解冻主干最后一段，用 `1e-4` 微调。保存候选召回率和最终总分高的检查点。
4. 推理时对大图局部窗口提取描述子，按图聚合最高相似度，先找候选图和候选位置。保留原图尺度模板复核。若候选召回已高而坐标仍偏，优先检查低纹理、模糊、图像边缘和相邻重复纹理，再调整精匹配。

## 按官网格式生成结果

`run.py` 读取 `/input_path/info.json`、`/input_path/queries.json`、图库和查询图块，写入 `/output_path/pred.json`。本地可用 `--input` 和 `--output` 指定路径。镜像只包含推理入口和依赖。

```powershell
docker build -t qiyuan-patch:baseline .
docker save -o qiyuan-patch-baseline.tar qiyuan-patch:baseline
```

提交前，在有 Docker 的 Linux 环境用按官网字段组织的本地验证数据跑一次断网测试。

```sh
mkdir -p local_output
docker run --rm --network none \
  -v "$PWD/local_input:/input_path:ro" \
  -v "$PWD/local_output:/output_path" \
  qiyuan-patch:baseline
```

核对每条查询的两类输出、Top 5、原图坐标和全量运行时间。评测图库和查询数据只在评测容器运行时作为输入使用。 [官方赛题与提交规范](http://121.196.102.212/portal/track/1856158738000052240)
