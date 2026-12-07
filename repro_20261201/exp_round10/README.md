# 第 10 轮局部描述子训练

公开榜首为 0.6705，前五召回约 93.3%，Acc@0.5 约 63.6%。这一轮在同一全图库上对照训练前、训练后和 R9，分别记录候选召回和坐标误差。比赛总分中的 Acc@0.5 权重为 60%。 [公开榜](http://121.196.102.212/prod-api/portal/ranking/1856158738000052240)

## 数据与训练

- 从公开训练包读取 2,180 条带标注的裁切图。训练排除与官方验证集重名的来源图，以及冻结测试的 9 个拍摄日。形如 `9月9日(26)` 的记录以共同的月日作一组，避免同一拍摄批次跨到开发集。
- 正式组按拍摄日切分为 993 条训练图块和 248 条开发图块。训练用双视图对比损失，应用旋转、尺度、镜像、颜色和 JPEG 扰动，同日其他图块从批内负例中屏蔽。
- 18 轮训练在 Apple M1 MPS 上耗时约 24 秒。按开发集前五和首位顺序选出第 14 轮。图块对图块检索的前五命中从 126/248 升至 176/248，首位从 79/248 升至 123/248。
- 常规与宽尺度两组各有 58 条来自 9 个留出拍摄日的查询，使用完整的 77 张公开验证图库。两组共享来源图和真值，施加两套扰动用于观察不同退化下的表现。查询与图库像素独立重编码。

## 复现

以下命令从仓库根目录执行。输入需要事先准备公开训练 ZIP、官方验证 ZIP 与解出的验证输入。PyTorch 设备可在 `mps`、`cpu` 和 `cuda` 之间切换。

```bash
experiment=.qiyuan/training/exp10
python -m tools.prepare_patch_train_holdout --input .qiyuan/local_input \
  --zip .qiyuan/official-val.zip --output "$experiment/full_holdout"

python -m tools.train_patch_descriptor \
  --train-zip "$experiment/train-sparse.zip" --exclude-val-zip .qiyuan/official-val.zip \
  --test-split "$experiment/full_holdout/split.json" --output "$experiment/full" \
  --device mps --epochs 18 --batch 40

for cohort in standard wide; do
  python run.py --input "$experiment/full_holdout/$cohort" \
    --output "$experiment/r9/$cohort.json" --diagnostics "$experiment/r9/$cohort-diag.json" \
    --sparse-retrieval 3 --sparse-workers 3 --lightglue-dir .qiyuan/models/lightglue-sift \
    --lightglue-candidates 8 --model-device cpu --budget-seconds 360
done

python -m tools.eval_patch_recall --fixtures "$experiment/full_holdout" \
  --zip .qiyuan/official-val.zip --checkpoint "$experiment/full/untrained.pt" \
  --checkpoint "$experiment/full/best.pt" --r9-dir "$experiment/r9" \
  --output "$experiment/full/gallery.json" --device mps
```

`--train-zip` 可直接指向完整官方训练包。实验本地使用稀疏副本，只包含训练标注及训练图块所需数据，2,181 个条目均通过 ZIP CRC 校验。

## 全图库召回

| 留出组 | 未训练前五 / 前十六 | 训练后前五 / 前十六 | R9 前五 | R9 池外新增且误差 ≤64 px |
| --- | ---: | ---: | ---: | ---: |
| 常规 | 16 / 33 | 15 / 29 | 51 | 1 |
| 宽尺度 | 13 / 32 | 14 / 33 | 44 | 1 |

每组分母均为 58。新增同时要求正确来源图在描述子前十六里、未在 R9 的粗匹配前八与 RootSIFT 前八及最终前五中出现、两个轴的坐标误差都不超过 64 像素。训练版本在前十六中找到常规组 3 个、宽尺度组 7 个 R9 池外正确来源，分别只有 1 个达到坐标要求。训练版用时 69.2 秒，一次扫描为两个测试组共 116 条查询产生候选。

## 几何复核

保持 R9 的强匹配保护。对其余查询每条选最多两张 R9 池外图，以原视图和镜像各校验一次。盲测共检查 136 对图块，几何接受 0 对。两条坐标误差合格的新增候选在补召回队列中分别排第 4 和第 13，均未进入两张预算。

另对这两条做已知正确图的离线诊断。无论用模型给出的坐标还是真值坐标，原图与镜像均未通过现有 LightGlue 几何复核。真值仅用于诊断。

| 留出组 | 首位 / 前五 | Acc@0.5 / Acc@0.75 | R9 估分 | 复核后估分 |
| --- | ---: | ---: | ---: | ---: |
| 常规 | 50 / 51 | 50 / 50 | 0.8655 | 0.8655 |
| 宽尺度 | 40 / 44 | 40 / 40 | 0.7034 | 0.7034 |

两组各 116 条输出皆通过本地格式校验。宽尺度组中，14 条大尺度扰动有 7 条命中前五和 5 条定位命中，14 条镜像加旋转有 10 条命中前五和 8 条定位命中。保留 R9 作为提交基线。本地公开验证图库有 77 张，正式 1,048 张图库下的得分和耗时还需单独验证。

```bash
for cohort in standard wide; do
  python -m tools.replay_patch_recall --input "$experiment/full_holdout/$cohort" \
    --candidates "$experiment/full/gallery-$cohort-best.json" \
    --r9-pred "$experiment/r9/$cohort.json" --r9-diagnostics "$experiment/r9/$cohort-diag.json" \
    --lightglue .qiyuan/models/lightglue-sift --output "$experiment/full/replay-$cohort.json"
  python repro_20261201/score_pred.py --pred "$experiment/full/replay-$cohort.json" \
    --zip .qiyuan/official-val.zip --input-dir "$experiment/full_holdout/$cohort" \
    --out "$experiment/full/replay-$cohort-score.json"
done
```

[完整指标](metrics.json)
