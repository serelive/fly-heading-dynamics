# 黑暗中，果蝇的朝向误差如何累积？

[预览 19 页汇报](slides/heading_noise.pdf) · [可编辑 PPT 与逐页讲稿](slides/heading_noise.pptx) · [分析表格](tables/)

本组对公开数据的再分析，2026 年 12 月 31 日课堂汇报版。14 页正文，5 页附录。

果蝇头部固定，在球上行走。球回到起始朝向时，E-PG 荧光活动峰能否也回到原位？在 8 只果蝇的 2,945 次共同合格往返中，扣除增益和动态响应的预测后，**平均绝对残差为 17.13°**。先逐只求平均绝对误差，再取动物间中位数。

![同步读数下的精确返回](figures/return.png)

## 读数与模型

球速为 ω，模型峰位为 φ，使用 τφ″ + φ′ = gω。τ 取 0.2 秒，模拟方向向量的实部和虚部分别做 11 帧三阶 Savitzky–Golay 平滑。正文在相同的时刻比较模型与实测读数。误差折回 ±180°。增益 g 表示预测转角与输入转角的比例，短时响应的来源还可能包括神经回路和钙成像。

![真实停转与简化预测](figures/stops.png)

| 页 | 如何核对 | 数据与脚本 |
|---|---|---|
| 1 | 377、378 的球角度通道近乎恒定，主分析取其余 8 只。 | [球与峰位读数](../../scripts/noise_behavior.py) |
| 2 | 387 号第一次记录的 510 个合格两秒窗，过原点斜率 0.432。 | [读数和筛选](../../scripts/noise_return.py) |
| 3 | 389 号果蝇第 23 条记录，从索引 1645 开始，首次返回时同步峰位差 +31.76°。 | [返回事件提取](../../scripts/noise_return_closure.py) |
| 4 | 每次记录分五段，留出一段检验。同步比较 unit 和 static_mae，直接用 g 乘球净转角。两秒累计转动超过 60°，净转角绝对值大于 30° 时误差从 51.37° 降至 21.20°，小于 10° 时从 17.09° 降至 17.05°。 | [分时长误差](tables/return_observation_dynamic_time.csv) |
| 5 | 392 号第 37 条记录，索引 10575。停转前半秒净转角至少 20°，随后 1 秒内绝对转速不超过 5°/秒。前 0.2 秒同向移动 266/361 次。 | [自然停转](tables/return_observation_dynamic_stops.csv) |
| 6 | 停转曲线使用其余四次记录的增益中位数。 | [响应与读出](../../scripts/noise_simple_return.py) · [停转模型](../../scripts/noise_speed_decay.py) |
| 7 | 取 sample=shared。原先晚取两帧的 3,015 次中，70 次同步端点质量不足。raw 为同步峰位差，refit_dynamic_smooth 用同步训练窗口重估增益。block_fixed_smooth 和 block_dynamic_smooth 共用旧的分块增益。 | [同事件比较](tables/return_observation_simple.csv) |
| 8 | 净转角绝对值小于 10°，平均绝对转速大于 30°/秒为 back，低于 5°/秒为 slow。两图展示 387 号的 5 次记录。在 1–8 秒的 15 个时长对平均绝对残差和标准差逐只做双对数回归，虚线使用该个体自由拟合的系数和指数。示例的四个指数与对应中位数的绝对差之和最小。表末两行使用 8 秒时的有符号残差均值平方除以均方误差，逐只计算后取中位数。 | [逐只指数](tables/return_observation_bias_exponents.csv) · [偏移占比](tables/return_observation_bias_variance.csv) · [计算脚本](../../scripts/noise_bias_variance.py) |
| 9 | 独立等方差的端点读数误差预测标准差指数为 0，独立等方差的积分增量预测指数为 0.5。 | [逐只指数](tables/return_observation_bias_exponents.csv) |
| 10 | 三组独立回放沿用原 3,015 段轨迹，比较 gain 与 perturbed 的 instant_mae。噪声参数仅用于说明不同模型都能产生类似量级。 | [模型回放](tables/return_retention.csv) |
| 11 | 按球朝向差分连续回放，使用第 8 页相同的增益、动态预测和时间窗口。直接读取模拟峰位，每只果蝇对三次加噪回放取中位数，再跨个体取中位数。 | [模拟](../../scripts/noise_replay_exponents.py) · [逐只模拟结果](tables/return_replay_exponents.csv) |
| 12 | 使用其他 7 只果蝇少转动 1 秒的方差差值估计观测噪声。方案 A、B、C、D 共用乘性扰动，C、D 分别为 B、A 加入观测噪声。用 mae_after_1s 比较 1.5–8 秒的预测。第 12 页每帧积分 8 步，第 11 页为 40 步。 | [噪声比较](tables/return_replay_noise_ablation.csv) · [代码](../../scripts/noise_observation_ablation.py) |
| 13–14 | 另 15 只果蝇，按个体和路标条件校准增益，使用相同的动态响应作为分析基线。1 至 4 秒的增量在黑暗中比亮路标下多 11.46°，14/15 同向。这里取个体内差值的中位数。 | [条件曲线](tables/return_observation_dynamic_cues.csv) · [378 对匹配](tables/return_observation_dynamic_matches.csv) |
| 15–17 | 回路虚拟停转、钙成像滤波与原固定时间对齐的检验。原报告中的 17.57° 对应晚取两帧的 3,015 次观测。 | [虚拟停转](tables/return_same_phase.csv) · [刻度](tables/return_calibration.csv) · [瞬态](tables/return_observation.csv) |
| 18–19 | 内外段各自精确返回，分别计算同步残差。第 24 条记录内段从索引 6931 开始。948 对，8 只均改善，改善量中位数 6.56°。只取分离的 572 对，改善 7.39°。 | [事件](tables/return_observation_dynamic_events.csv) · [逐只结果](tables/return_observation_dynamic_nested.csv) |

## 复现新版分析

在仓库根目录运行。首次下载需要网络。缓存包含研究报告的补充对照，已有完整缓存可直接运行计算步骤。表格按类别写入 outputs/noise_fly/04_分析表格/ 下的读出与校正、模型与回放目录。

```sh
uv sync --locked
uv run --locked --with h5py --with requests python scripts/noise_return_data.py outputs/cache
uv run --locked python scripts/noise_return_closure.py outputs/cache/Noorman2024.mat outputs/cache/epg_basnak
uv run --locked python scripts/noise_simple_return.py outputs/cache/Noorman2024.mat
uv run --locked python scripts/noise_dynamic.py outputs/cache/Noorman2024.mat outputs/cache/epg_basnak
uv run --locked python scripts/noise_bias_variance.py outputs/cache/Noorman2024.mat
uv run --locked python scripts/noise_replay_exponents.py outputs/cache/Noorman2024.mat
uv run --locked python scripts/noise_observation_ablation.py outputs/cache/Noorman2024.mat
```

[动态分析入口](../../scripts/noise_dynamic.py) 生成停转、分时长、嵌套与视觉条件等六张表。逐页 PPT 讲稿随演示文稿提供。第 10 页和附录还使用了原报告的回放数据。

## 原报告与论文

以下两份原报告保留早期固定时间对齐方案，便于追溯不同版本中的样本数、读出和误差定义。按生成脚本开头的命令运行，CACHE 替换为 outputs/cache。

- [往返误差报告](reports/return_error.pdf) · [分析顺序](../../scripts/noise_return_report.py)
- [活动峰与内部记忆](reports/return_memory.pdf) · [分析顺序](../../scripts/noise_return_memory_report.py)
- Noorman 等（2024）黑暗行走实验。[论文](https://doi.org/10.1038/s41593-024-01766-5) · [数据](https://doi.org/10.25378/janelia.26169355)
- Basnak 等（2025）视觉对照。[论文](https://doi.org/10.1038/s41593-024-01823-z) · [DANDI](https://doi.org/10.48324/dandi.000289/0.240801.1040)
- Turner-Evans 等（2017）回路模型与 2020 年补充实验。[论文](https://doi.org/10.7554/eLife.23496) · [补充数据](https://doi.org/10.25378/janelia.c.5179721)
