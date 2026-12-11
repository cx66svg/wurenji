# exp17 实验记录与当前进度

> 最后更新：2026-12-09 22:00

## 一、当前最佳成绩

| 版本 | TILE_FEATURES | R@1 | R@5 | Acc@0.5 | 总分 | 平台耗时 |
| --- | --- | --- | --- | --- | --- | --- |
| R10（基线） | 160 | 16.0% | 16.7% | 16.0% | 0.1617 | 31分3秒 |
| tf600 | 600 | 42.9% | 44.1% | 42.9% | 0.4318 | 31分6秒 |
| **tf1200** | **1200** | **48.6%** | **50.5%** | **48.6%** | **0.4886** | 31分31秒 |
| tf2400 | 2400 | 待测 | 待测 | 待测 | 待测 | 推算约 35 分钟 |

**当前最优：tf1200 = 0.4886**（已提交，待 tf2400 结果决定是否替换）

## 二、核心改动

`sparse_retrieval.py`：把 spatial（切 tile）路径的 SIFT 特征数从硬编码 160 改为可配置。

```python
TILE_FEATURES = int(os.environ.get("QIYUAN_TILE_FEATURES", "160"))
```

两处生效点：
- `index_gallery_block` 的 `tile_detector`
- `retrieve_sparse` 的 `gallery_detector`（spatial 分支）

默认值 160，不传环境变量时行为与原版完全一致（已用本机对照验证，`sift_first_choices` 均为 44）。

`Dockerfile`：新增 `ARG TILE_FEATURES=160` 并注入 `ENV QIYUAN_TILE_FEATURES`。

## 三、为什么是特征数的问题

原代码在 spatial 模式下 gallery 每块只提 160 个特征点，而查询 patch 是 128×128 的原始分辨率：

- 整图路径（spatial=False）：2800 特征点/图 ≈ 每 4300 像素 1 点
- 切 tile 路径（spatial=True）：160 点/224² tile ≈ 每 314 像素 1 点
- 提到 1200 点/tile ≈ 每 42 像素 1 点

图库有 1048 张同类航拍图，160 点/块的特征密度远不足以在这么多干扰项中把正确图排到前面。平台的 tf160→tf600→tf1200 单调上升（0.1617→0.4318→0.4886）验证了这个判断。

## 四、已排除的方向（不要再试）

| 方向 | 本机实测 | 结论 |
| --- | --- | --- |
| `sparse-retrieval=1`（整图 2800 特征，不切 tile） | 总分 0.5897 | 远劣于切 tile（0.9828），架构不可换 |
| `gallery_scale=1.0` | 总分 0.8000 | 劣于 0.65（0.8724），降采样反而更稳 |
| 三尺度融合（0.50+0.65+0.80） | 并集 87.0% vs 单 0.65 的 81.5%（+5.6pt） | 耗时 3.1 倍，超 3300s 预算，不划算 |
| 特征数 1200→2400→3600（本机 77 图） | 均 98.3%，已饱和 | 本机测不出差异，靠平台验证 |

补充：三尺度实测中各尺度独有命中——0.50 独有 0 条、0.80 独有 0 条、0.65 独有 2 条，说明多尺度信息高度冗余。

## 五、瓶颈判断

平台 tf1200 的 R@1（48.6%）与 R@5（50.5%）只差 1.9pt，说明：

**只要几何验证通过，基本就排第一；验证不通过，就完全找不到。瓶颈在召回覆盖率，不在排序。**

`count >= 5` 的门槛分析（1048 图，scale 0.65，内点分布）：中位数 7，count ≤ 4 的仅 8 条（54 条中占 15%）。放宽到 3 最多多救 8 条，但低内点误匹配风险高，可能挤掉正确的 top1。**预期收益有限。**

## 六、关键数据：合成数据与真实数据的差异

R10 提交说明中的"本机首位命中 83.6%"是在 **800×800 合成数据**（`syn_*.png`）上测的，真实数据是 4032×3024。合成数据的 patch 与图库逐像素一致，anchor 精确匹配可以命中；真实数据的 patch 与图库区域平均色差 25-35、最大差 84-237，**anchor 精确匹配 0 命中**（`anchors: 0`）。

这是 0.87 → 0.16 的断裂点。R10 在真实数据上本来就只能靠 RootSIFT，而 RootSIFT 当时只有 160 特征/块。

## 七、本机验证集

| 名称 | 图库 | 查询 | 尺寸 | 用途 |
| --- | --- | --- | --- | --- |
| `full_holdout/standard` | 77 | 58 | 4032×3024 | 真实数据，主验证集 |
| `selftest_tile` | 308 | 54 | 2016×1512 | 2×2 切块扩增，内容唯一 |
| `selftest_big` | 1048 | 54 | 混合 | 规模压力测试（含重复副本，分数不可信，仅测耗时） |

**注意**：早期的 `selftest_x4`（旋转扩增）已废弃——同一原图的 4 个旋转版本共存于图库，模型找到任一副本都判错，产生 92% 假失败。

## 八、待办

- [ ] tf2400 平台验证（包已生成，SHA `fbc49777...`）
- [ ] 若 tf2400 ≤ 0.51，判定特征数到顶，考虑低风险微调（低内点候选进 ranking 尾部）
- [ ] 若 tf2400 ≥ 0.55，继续 tf3600

## 九、提交包位置

```
~/Desktop/exp17_sweep/
├── qiyuan-tf2400.tar.gz   3.17GB  fbc49777af62616909e73c6bd01aac60253da0fbf1c062fbc69e64d4263c4cc2
├── qiyuan-tf1200.tar.gz   3.17GB  ef800cb0299ddd36a63d8353cf35a17a7f9adc4ab3495d51c8a3d4aa146f5384
├── qiyuan-tf900.tar.gz    3.17GB  4de99a71563399f68383ff1921acef3b2117855e8703f83e9619223afa0c5046
├── qiyuan-tf600.tar.gz    3.17GB  23042e6bc7d71104ad2502660dd9cf985c1178243ee69789de9ed6946d25dc27
└── qiyuan-tf600s08.tar.gz 3.17GB  a928399b2673865b6514e5e562e6e2846e6c80e18caa78f9a93177997a1feede
```

## 十、构建环境

- 打包机：`121.40.190.231`（amd64，Docker 29.10.1，2 核 4G，40GB 盘）
- 构建需给 pip 配清华源，否则 pypi.org 极慢（实测 40 分钟装不完 2 个包）
- torch cu126 源（download.pytorch.org）速度正常，约 4MB/s
- 镜像构建缓存可复用：只改 `TILE_FEATURES` 时 15 秒即可完成（仅 COPY 层变化）

## 十一、模型仓库（GitHub Release）

**当前唯一有效提交镜像 = `exp17-tf900-orig`**（平台 0.5013）

- 仓库：`cx66svg/wurenji`，分支 `codex/r10-gpu-retrieval`
- Release：`exp17-tf900-orig` → <https://github.com/cx66svg/wurenji/releases/tag/exp17-tf900-orig>
- 资产（超 2GiB 限制，拆两片）：

| 资产 | 大小 | SHA-256 |
| --- | --- | --- |
| `qiyuan-tf900.tar.gz.part0` | 1800 MB | `e26c5a13b9e4b888c7e017c0d107aee7f15788e835d80e258704ae153326b7f0` |
| `qiyuan-tf900.tar.gz.part1` | 1100 MB | `63ef571f45e6e9550ea2ae7d9dd0cf7f66f65d1ba2d923e93b25d5a4e795fa7a` |
| `SHA256SUMS` | — | 分片 + 整包校验 |

还原：

```bash
cat qiyuan-tf900.tar.gz.part0 qiyuan-tf900.tar.gz.part1 > qiyuan-tf900.tar.gz
shasum -a 256 qiyuan-tf900.tar.gz   # 4de99a71563399f68383ff1921acef3b2117855e8703f83e9619223afa0c5046
docker load -i qiyuan-tf900.tar.gz
```

**已废弃**：`exp17-tf900-inl4`（内点门槛降到 4 的试验版，平台仅 0.28），已从仓库删除。
