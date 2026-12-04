# 第 9 轮正式提交候选

## 提分计划

1. 先把正确来源图找回来。以 `r8` 的分块特征为基础，在每个低置信查询上同时搜索原视图和镜像视图。检验镜像、镜像加旋转和较大尺度变化下的前五、首位和定位准确率。
2. 保持定位精度。跨尺度几何允许 0.35–3.0 倍，超出原 0.5–2.0 倍范围时要求至少 5 个内点。图库声明的宽高与解码形状互换时，尝试尊重 EXIF 方向，并且只有匹配声明尺寸才采用。召回与 LightGlue 共用图库坐标系。
3. 控制正式运行时间。分块提取使用 3 个工作线程，较大图库从排序后的不同区段交错扫描。先写完整预测，再逐阶段更新。提交镜像配置 55 分钟软预算，日志给出读取、锚点、分块覆盖和复核计数。
4. 用正式分项决定下一次迭代。若前五仍接近旧提交，优先核查正式日志中的读取形状、锚点覆盖和已扫描图库数。若前五明显恢复而定位仍低，再检查首位是否选对和几何坐标误差。

同一赛道公开榜查询时最高分为 0.6705。本地压力组用于筛选模型，另需用正式评测验证实际得分和真实规模耗时。 [评分与提交规范](http://121.196.102.212/portal/track/1856158738000052240#submit-spec) · [公开榜](http://121.196.102.212/prod-api/portal/ranking/1856158738000052240)

## 复现

```bash
python tools/prepare_retrieval_stress.py --input .qiyuan/local_input \
  --zip .qiyuan/official-val.zip --output .qiyuan/r9-wide --profile wide

python run.py --input .qiyuan/r9-wide/holdout --output .qiyuan/r9-pred.json \
  --sparse-retrieval 3 --lightglue-dir .qiyuan/models/lightglue-sift \
  --lightglue-candidates 8 --model-device cpu --budget-seconds 600 \
  --diagnostics .qiyuan/r9-diag.json
python repro_20261201/score_pred.py --pred .qiyuan/r9-pred.json \
  --zip .qiyuan/official-val.zip --input-dir .qiyuan/r9-wide/holdout \
  --out .qiyuan/r9-score.json
```

用 `--sparse-retrieval 2` 作 R8 对照。复现依赖沿用 R7 的离线 LightGlue 权重与 PyTorch。镜像构建基于已加载的 Linux amd64 版本 `qiyuan-drone:r7-lightglue`。

```bash
DOCKER_BUILDKIT=0 docker build --platform linux/amd64 --network none \
  -f Dockerfile.r9 -t qiyuan-drone:r9-multiview .
docker save -o qiyuan-drone-r9-multiview.tar qiyuan-drone:r9-multiview
docker load -i qiyuan-drone-r9-multiview.tar
```

## 测量结果

| 本地测试组 | 版本 | 首位 / 前五 | Acc@0.5 / Acc@0.75 | 估分 |
| --- | --- | ---: | ---: | ---: |
| 常规压力留出组 44 条 | R8 | 34 / 37 | 34 / 34 | 0.7864 |
| 常规压力留出组 44 条 | R9 | 34 / 37 | 34 / 34 | 0.7864 |
| 镜像和大尺度组 44 条 | R8 | 13 / 15 | 12 / 12 | 0.2886 |
| 镜像和大尺度组 44 条 | R9 | 33 / 34 | 33 / 33 | 0.7545 |

宽尺度组包含 11 条色调与压缩、11 条镜像、11 条镜像加旋转和 11 条 0.40–2.55 倍尺度变化查询。它与普通留出组共用拍摄日和图库，扰动条件独立定义。原始 296 条查询生成的 592 条记录与 R7 逐条一致。 [详细指标](metrics.json)

Docker Engine 24.0.9 重新加载了导出的 Linux amd64 镜像。断网实图冒烟为 17 张图库、12 条查询和 24 条记录，日志证实修正了 1 张图库的 EXIF 方向，镜像反查贡献了 4 条几何首选。合成规模输入的正常运行和 0.01 秒预算回退均生成并校验了 1,672 条记录。合成图较小，主要验证输入输出契约与回退。正式成绩和正式全量耗时以平台复测为准。
