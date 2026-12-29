# 黑暗中，果蝇的朝向误差如何累积？

[课堂汇报 PDF（10 页）](slides/heading_noise.pdf) · [可编辑 PPT](slides/heading_noise.pptx) · [往返误差报告（6 页）](reports/return_error.pdf) · [活动峰与内部记忆（4 页）](reports/return_memory.pdf) · [全部精选表格](tables/)

果蝇固定在球上行走。我们用球的转动估计果蝇的相对转角，用椭球体环上 E-PG 群体活动的向量角（PVA）追踪神经活动峰。**球转回起始方向时，活动峰仍有约 17.6° 的平均绝对偏差。** 固定增益乘以零净转角总是零，因此仅靠调节这个增益无法解释该偏差。

![球精确返回时，8 只果蝇的活动峰偏差](figures/return.png)

## 如何核对汇报中的数字

以下数字来自本组对公开记录的再分析和模型回放。黑暗实验共有 10 只果蝇，每只 5 次记录。377、378 的球朝向通道近乎恒定，主分析使用其余 8 只。神经读数相对行为晚取 0.2 秒，角差折回 ±180°。先在每只果蝇内求平均绝对误差（MAE），再取各只的中位数。统计单位是果蝇。

| 汇报页 | 结果与筛选条件 | 核对用表 |
|---|---|---|
| 3 | 2 秒内累计转动超过 60°。每次记录分 5 段，用其中 4 段估计增益、在余下 1 段检验。大净转角（绝对值 >30°）从 51.75° 降到 20.73°，近似往返（<10°）从 16.72° 降到 16.48°。选 `split=blocks`，比较 `unit` 和 `separate`。 | [误差](tables/trial_gain_errors.csv) · [增益](tables/trial_gain_fit.csv) |
| 4 | 偏离至少 30° 后首次返回，历时 0.5–8 秒，主往返占总转量至少 70%。插值确定返回时刻。选 `dataset=angle, test=all, lag=2`，合计 3,015 次，`mae` 中位数 17.57°。 | [精确返回](tables/return_closure.csv) · [按动物重采样](tables/return_evidence.csv) |
| 5 | 返回时仍在转动（绝对转速 >5°/秒）的有 2,947 次。分别校正静态角度映射和运动瞬态后，误差为 17.28° 和 17.48°。观测峰位偏差中仍可能包含读出与成像误差。 | [端点](tables/return_endpoint_readout.csv) · [角度校准](tables/return_calibration.csv) · [瞬态](tables/return_observation.csv) · [替代读出](tables/return_readout.csv) |
| 6 | 比较 `protocol=gain` 和 `perturbed` 的 `instant_mae`。加噪后，调参双层模型从 2.46° 增至 15.37°，6、16 单元单环模型分别从 0.48°、0.06° 增至 16.77°、17.37°。多个模型都能产生类似量级，幅值本身无法定位噪声来源。 | [逐动物回放](tables/return_retention.csv) · [数值检查](tables/return_retention_checks.csv) |
| 7 | 选 `source=angle, lag=2, test=back`。1、2、4、8 秒近似往返的误差分别为 11.51°、16.26°、22.73°、32.99°。这里每 0.1 秒滑动取窗，使用逐试次增益，取样和校准方式与第 3 页不同。 | [时间曲线](tables/return_time.csv) |
| 8 | 选 `source=EPG, test=angle, gap_s=2`。955 对内外往返共享中间运动，端点各异。用内段偏差预测外段，相比预测零偏差，8 只均改善，改善量中位数 6.48°。 | [嵌套往返](tables/return_nested.csv) · [时间对照](tables/return_temporal_null.csv) |
| 9 | 独立实验 15 只果蝇。选 `method=vm, test=back, seconds=2`，按 `cue=1,2,3` 依次为黑暗 23.9°、暗路标 18.9°、亮路标 13.8°。在这批记录中，亮路标减缓了误差增长。 | [视觉条件](tables/return_cue_time.csv) · [运动与峰质量匹配](tables/return_visual_matches.csv) |

## 数据与复现

- 黑暗行走记录取自 Noorman 等（2024）。[论文](https://doi.org/10.1038/s41593-024-01766-5) · [Figshare 数据](https://doi.org/10.25378/janelia.26169355)
- 视觉对照取自 Basnak 等（2025）。[论文](https://doi.org/10.1038/s41593-024-01823-z) · [DANDI 数据](https://doi.org/10.48324/dandi.000289/0.240801.1040)
- 双层模型基于 Turner-Evans 等（2017），补充对照使用该团队 2020 年的数据。[回路论文](https://doi.org/10.7554/eLife.23496) · [补充数据](https://doi.org/10.25378/janelia.c.5179721)

在仓库根目录执行以下命令。下载步骤需要网络，额外依赖由 uv 临时加载。已有完整缓存时可跳过下载。生成中文 PDF 需要系统安装微软雅黑等中文字体。

```sh
uv sync --locked
uv run --locked --with h5py --with requests python scripts/noise_return_data.py outputs/cache
uv run --locked python scripts/noise_trial_gain.py outputs/cache/Noorman2024.mat
uv run --locked python scripts/noise_return_closure.py outputs/cache/Noorman2024.mat outputs/cache/epg_basnak
uv run --locked python scripts/noise_return_time.py outputs/cache/Noorman2024.mat outputs/cache/epg_basnak
```

以上命令生成增益、精确返回和时间曲线等表格。完整复现时，将下面两个脚本开头命令中的 `CACHE` 替换为 `outputs/cache`，在项目环境中依次执行。已完成的下载和计算可跳过。

1. [往返误差报告](../../scripts/noise_return_report.py) 包含连续轨迹回放、运动匹配、独立实验与动物级统计。
2. [活动峰与内部记忆报告](../../scripts/noise_return_memory_report.py) 包含模型加噪、嵌套往返、角度校准与读出对照。

[输出路径规则](../../scripts/noise_paths.py) 将新生成的报告、表格和仿真缓存分类写入 `outputs/noise_fly/`。本目录的 `tables/` 保存本次汇报使用的精选结果，便于核对。汇报幻灯片单独提供，复现脚本生成分析表和研究报告。
