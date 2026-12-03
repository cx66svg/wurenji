# 第 7 轮检索与重排对照

使用官方训练包 `val` 的 77 张独立图库图。开发组 68 条查询来自 10 个来源图，留出组 55 条查询来自另外 12 个来源图。两组的查询均按固定规则加入旋转、尺度、亮度变化和压缩。正式评测分布和全规模运行耗时仍以平台结果为准。 [数据和扰动定义](../exp_round6/实验结果_20261203.md)

## 固定候选的 LightGlue 重排

每条查询沿用 `r6` 最终前五张图和已有位置。精确锚点、高置信像素匹配和已获至少 5 个 RootSIFT 几何内点的首位继续沿用。其余查询在候选位置周围取 384×384 窗口，使用官方 SIFT-LightGlue 权重计算对应点，在原图坐标拟合相似变换。至少 5 个内点通过几何检验才更新首位和框。每条查询的前五成员固定。

| 数据 | 查询 | `r6` 首位 / Acc@0.5 | 加 LightGlue 首位 / Acc@0.5 | `r6` 估分 | 加 LightGlue 估分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始 | 296 | 296 / 296 | 296 / 296 | 1.0000 | 1.0000 |
| JPEG85 | 296 | 292 / 292 | 292 / 292 | 0.9872 | 0.9872 |
| 扰动开发组 | 68 | 28 / 27 | 34 / 33 | 0.4250 | 0.4956 |
| 扰动留出组 | 55 | 18 / 18 | 29 / 29 | 0.3818 | 0.5418 |

留出组 37 条查询仍需复核。从 185 个固定图对中接受了 11 个几何匹配，均找回了正确首位、Acc@0.5 和 Acc@0.75。前五保持 33/55。Apple M1 CPU 上该阶段含图像读取与 SIFT 共 23.0 秒。开发组 210 对共 29.4 秒。回放过程中禁用网络，输出均通过格式检查，原始与 JPEG85 各 592 条输出和 `r6` 逐条一致。 [LightGlue 官方实现与权重](https://github.com/cvg/LightGlue#license)

## DINOv2 召回对照

冻结编码器，使用 123 个扰动图块共享同一图库的图块特征。候选数量为 16，分别记录独立 Recall@8、Recall@16，以及并入 `r6` 后额外覆盖的真图。并集是扩大候选后的上限，后续上线仍需指定重排数量。DINOv3-SAT 官方权重申请授权后可用，本轮使用公开的 ViT-S/14 和 ViT-L/14。 [DINOv2 ViT-L/14 发布件](https://huggingface.co/facebook/dinov2-large/tree/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c) · [DINOv3-SAT 访问入口](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)

| 编码器和图库长边上限 | 开发组 Recall@16 | 留出组 Recall@16 | 并入 `r6` 的独有命中（开发 / 留出） | 扫描 77 图 |
| --- | ---: | ---: | ---: | ---: |
| ViT-S/14，1,008 px | 18/68 | 14/55 | +7 / +3 | 44.6 秒 |
| ViT-S/14，2,016 px | 22/68 | 10/55 | +8 / +4 | 116.4 秒 |
| ViT-L/14，1,008 px | 14/68 | 16/55 | +4 / +3 | 271.5 秒 |

三次都在 Apple M1 的 MPS 上用 FP16 扫完 77 张图。`r6` 的模板与 RootSIFT 候选并集在开发组覆盖 39/68、留出组覆盖 34/55。ViT-L 在相同分辨率下提高了独立的留出 Recall@16，合并后与 ViT-S 都覆盖 37/55。ViT-S 提高分辨率后并集覆盖 38/55，多找回的 1 条用了约 2.6 倍扫描时间。

下一轮优先验证 LightGlue 和 `r6` 的单入口组合。保持原始和压缩回归，实测 4090 上全规模断网运行、总耗时及实际分项。DINOv2-L 保留为对照，本轮数据支持优先把算力给重排。[详细计数和耗时](metrics.json)

## 复现

已测试环境为 Python 3.11、Torch 2.15.0、Transformers 5.18.0、OpenCV 4.13.0、NumPy 2.3.5。训练包经 `repro_20261201/make_local_input.py` 生成 `.qiyuan/local_input`。LightGlue 固定源码提交 `5a650c444718caffc2669dc0094cde908f42dd73`，权重来自 `v0.1_arxiv`。回放入口检查源码和权重的 SHA-256。DINOv2-L 的 `model.safetensors` SHA-256 为 `399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23`。数据、权重、逐条输出和中间候选存放在 Git 忽略的 `.qiyuan/`。

```bash
mkdir -p .qiyuan/r7 .qiyuan/models/lightglue-sift
curl -fL 'https://raw.githubusercontent.com/cvg/LightGlue/5a650c444718caffc2669dc0094cde908f42dd73/lightglue/lightglue.py' \
  -o .qiyuan/models/lightglue-sift/lightglue.py
curl -fL 'https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/sift_lightglue.pth' \
  -o .qiyuan/models/lightglue-sift/sift_lightglue.pth
python tools/prepare_shifted_input.py --input .qiyuan/local_input --zip .qiyuan/official-val.zip \
  --output .qiyuan/r7/holdout --profile geometry --source-limit 12 --source-offset 10
python run.py --input .qiyuan/r7/holdout --output .qiyuan/r7/r6-holdout.json \
  --sparse-retrieval 1 --diagnostics .qiyuan/r7/r6-holdout-diag.json
python -m tools.compare_lightglue --input .qiyuan/r7/holdout \
  --baseline .qiyuan/r7/r6-holdout.json --diagnostics .qiyuan/r7/r6-holdout-diag.json \
  --source .qiyuan/models/lightglue-sift/lightglue.py \
  --weights .qiyuan/models/lightglue-sift/sift_lightglue.pth \
  --device cpu --output .qiyuan/r7/lightglue-holdout.json
python repro_20261201/score_pred.py --pred .qiyuan/r7/lightglue-holdout.json \
  --zip .qiyuan/official-val.zip --input-dir .qiyuan/r7/holdout \
  --out .qiyuan/r7/lightglue-holdout-score.json
python -m tools.compare_dino_recall --cohort .qiyuan/r7/holdout .qiyuan/r7/r6-holdout-diag.json \
  --zip .qiyuan/official-val.zip --model .qiyuan/models/dinov2-large \
  --device mps --half --max-side 1008 --output .qiyuan/r7/dino-large-recall.json
```

开发组可用参数 `--source-limit 10 --source-offset 0` 生成。给召回对照传入两次 `--cohort` 可以共享同一图库扫描。
