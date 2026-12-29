"""Four-page Chinese note on angular readout and the retained state.

Run from the repository root. The two public data caches can be fetched
with noise_return_data.py as described in noise_return_report.py.

    python scripts/noise_return_closure.py CACHE/Noorman2024.mat CACHE/epg_basnak
    python scripts/noise_return_memory.py CACHE/Noorman2024.mat
    python scripts/noise_return_persistence.py CACHE/Noorman2024.mat CACHE/epg_basnak
    python scripts/noise_return_observation.py CACHE/Noorman2024.mat
    python scripts/noise_return_calibration.py CACHE/Noorman2024.mat
    python scripts/noise_return_readout.py CACHE/Noorman2024.mat --nested
    python scripts/noise_return_temporal_null.py CACHE/Noorman2024.mat
    python scripts/noise_return_memory_report.py CACHE/Noorman2024.mat
"""

import sys

import numpy as np
from noise_behavior import load, wrap
from noise_paths import output_path
from noise_return_memory import Tuned
from noise_return_report import (
    BLUE,
    GREY,
    HEIGHT,
    INK,
    LEFT,
    ORANGE,
    RIGHT,
    TEAL,
    WIDTH,
    PdfPages,
    axis,
    heading,
    line,
    note,
    paired_data,
    per_fly,
    plt,
    save_page,
    summary,
    table_rows,
    tabulate,
    values,
    write,
)
from noise_summary import column

OBS = {"subset": "all", "signal": "transient", "filter_s": "heldout"}
MAIN = {"source": "EPG", "test": "angle", "gap_s": 2.0}
HISTORY = {"protocol": "history", "model": "tuned"}


def sheet(number, title, subtitle):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=108)
    write(fig, LEFT, 27, "计算神经科学    /    果蝇朝向编码", 9.6, TEAL, True)
    write(
        fig, RIGHT, 27, "模型检验与公开数据再分析    ·    2026 年 12 月 28 日", 9, GREY, ha="right"
    )
    line(fig, LEFT, 49)
    write(fig, LEFT, 64, title, 20, INK, True)
    write(fig, LEFT, 103, subtitle, 10.9, GREY)
    line(fig, LEFT, 797)
    write(fig, LEFT, 807, "活动峰位置与内部朝向     /     图表数值来自本组计算", 8.9, GREY)
    write(fig, RIGHT, 807, f"{number}  /  4", 9.1, TEAL, True, ha="right")
    return fig


def source(fig, x, y, label, doi, align="left"):
    write(fig, x, y, label, 8.7, BLUE, ha=align, url="https://doi.org/" + doi)


def phase_rows(condition, sign):
    rows = table_rows("same_phase", condition=condition, speed=sign * 90)
    return column(rows, "seconds"), column(rows, "degrees")


def release_page(pdf):
    fig = sheet(
        1,
        "同一个活动峰，能留下两个不同的朝向吗？",
        "在调参模型里可以。真实果蝇的往返偏差经角度刻度校正或运动瞬态校正后，仍有约 17°。",
    )
    heading(fig, 142, "比较两个时刻的读数")
    write(
        fig,
        LEFT,
        169,
        "把整圈 E-PG 的位置按活动强度做圆周平均，得到即时角（PVA）。撤去转速，让完整网络无噪声\n"
        "演化 3 秒，此时的 PVA 称为保留角。下图从相反方向接近同一参考点，分别选取停转时刻。",
        10.4,
    )
    for panel, (condition, label) in enumerate(
        [
            ("trajectory", "即时角相同，停后分开"),
            ("matched_rest", "即时角不同，停后重合"),
        ]
    ):
        x = 72 + panel * 254
        write(fig, x, 222, label, 10.8, INK, True)
        ax = axis(fig, x, 252, 213, 113)
        ax.axhline(0, lw=0.8, color=GREY)
        for sign, color in [(1, TEAL), (-1, ORANGE)]:
            t, phi = phase_rows(condition, sign)
            ax.plot(1000 * t, phi, lw=2.3, color=color)
            ax.scatter([0], [phi[0]], s=23, color=color, zorder=5, clip_on=False)
        ax.set(xlim=(-4, 315), ylim=(-4.4, 4.4), xticks=[0, 100, 200, 300])
        ax.set_yticks([-4, -2, 0, 2, 4], ["−4°", "−2°", "0°", "2°", "4°"])
        ax.set_xlabel("撤去转速后的时间（毫秒）", color=GREY, fontsize=9, labelpad=5)
    write(fig, 74, 421, "绿色    原转速 +90°/秒", 9.7, TEAL, True)
    write(fig, 241, 421, "橙色    原转速 −90°/秒", 9.7, ORANGE, True)
    write(fig, RIGHT, 421, "纵轴为相对参考点的角度", 9.1, GREY, ha="right")
    heading(fig, 464, "把两次的 E-PG 活动逐个设成一样")
    write(
        fig,
        LEFT,
        491,
        "以左图为基础，在停转瞬间将一类细胞的活动替换成参考点的平衡值，再让整个网络自由演化。\n"
        "下表每一行的即时角都等于 0°。后两行是人为干预，用来定位两次状态差异的来源。",
        10.2,
    )
    rows = []
    for condition, label in [
        ("trajectory", "两类细胞都保留各自的活动"),
        ("identical_EPG", "统一 54 个 E-PG，保留各自的 P-EN"),
        ("equilibrium_PEN", "统一 18 个 P-EN，保留各自的 E-PG"),
    ]:
        a, b = (phase_rows(condition, sign)[1][-1] for sign in (1, -1))
        rows.append([label, f"{a:+.2f}°", f"{b:+.2f}°", f"{abs(a - b):.2f}°"])
    tabulate(
        fig,
        540,
        ["停转时的设置", "正转后", "反转后", "保留角之差"],
        rows,
        [55, 342, 430, 539],
        step=25,
        emphasis=(2,),
        size=10.1,
    )
    note(
        fig,
        663,
        "只让 P-EN 保留转向信息，两次的保留角就相差 6.90°。统一 P-EN 后，相差缩小到 0.16°。\n"
        "可见，单凭转动中某一刻的 E-PG 活动，很难判定整个回路在停止输入后会保留哪个朝向。",
    )
    write(
        fig,
        LEFT,
        738,
        "真实果蝇转动时，椭球体中的 P-EN 峰可领先 E-PG。实验还发现，扰动朝向信号会引起转向补偿。",
        9.4,
        GREY,
    )
    source(fig, LEFT, 766, "记忆定义  ·  Burak 与 Fiete（2012）", "10.1073/pnas.1117386109")
    source(fig, 225, 766, "成像  ·  Turner-Evans 等（2017）图 9", "10.7554/eLife.23496")
    source(
        fig,
        RIGHT,
        766,
        "行为  ·  Green 等（2019）",
        "10.1038/s41593-019-0444-x",
        "right",
    )
    save_page(pdf, fig)


def coordinate_page(pdf):
    fig = sheet(
        2,
        "固定的角度映射能解释往返偏差吗？",
        "设峰位始终为 F(内部角)。内部角回到同一个值时，F 的输出必然相同，哪怕映射是非线性的。",
    )
    heading(fig, 142, "在一段 40° 的重复区间内看平衡状态")
    model = Tuned()
    pva = np.linspace(0, 40, 2401)
    matrix = model.initial(pva)
    estimated = -model.read(matrix)
    np.testing.assert_allclose(estimated, pva, atol=1e-9)
    maximum = np.angle(model.vector[matrix[:, :54].argmax(axis=1)], deg=True)
    calibrated = -model.remap(-pva)
    delta = wrap(calibrated - pva)
    write(fig, 75, 180, "最高活动单元的位置（°）", 10.1, INK, True)
    write(fig, 330, 180, "平衡线段坐标减去 PVA（°）", 10.1, INK, True)
    left = axis(fig, 75, 210, 206, 111)
    left.plot(pva, pva, color=GREY, ls="--", lw=1)
    left.plot(pva, maximum, color=ORANGE, lw=2, drawstyle="steps-post")
    left.set(ylim=(-3, 43), yticks=[0, 10, 20, 30, 40])
    right = axis(fig, 330, 210, 211, 111)
    right.axhline(0, color=GREY, lw=0.75)
    right.plot(pva, delta, color=TEAL, lw=2.2)
    right.set(ylim=(-0.6, 0.6), yticks=[-0.5, 0, 0.5])
    for ax in (left, right):
        ax.set(xlim=(0, 40), xticks=[0, 10, 20, 30, 40])
        ax.set_xlabel("平衡时的 PVA（°）", fontsize=9, color=GREY, labelpad=5)
    write(
        fig,
        LEFT,
        375,
        "左图中，PVA 从 16° 变到 17°，最高活动单元就从 0° 跳到 33.33°。峰顶很平，最高点容易换位。\n"
        "右图沿模型的 18 条平衡线段均匀标角，每段 20°。所得角度与 PVA 一一对应，最大差约 0.48°。\n"
        "在单段内部、活跃细胞集合固定时，这个坐标对两个方向小转动的局部增益都约为 0.9975。",
        10.1,
    )
    heading(fig, 453, "让三个模型回放同样的 3,015 段球运动")
    write(
        fig,
        LEFT,
        480,
        "每段先回放 2 秒历史。球转回起始朝向时，净转角精确为零。分别复制去程起点和返回时的\n"
        "完整状态，让两个副本各自停稳。表中直接输入球转速，第 2 行额外按各试次的增益缩放转速。",
        10.1,
    )
    rows = []
    for model_name, protocol, label in [
        ("tuned", "history", "本组 54 个 E-PG 与 18 个 P-EN"),
        ("tuned", "gain", "本组模型，按试次增益缩放输入"),
        ("ring6", "history", "Noorman 单环，6 单元"),
        ("ring16", "history", "Noorman 单环，16 单元"),
    ]:
        fields = ["instant_mae", "after_200ms_mae", "settled_mae"]
        vals = [summary("retention", key, model=model_name, protocol=protocol) for key in fields]
        rows.append([label, *[f"{x:.2f}°" for x in vals]])
    tabulate(
        fig,
        530,
        ["模型", "即时", "两端各停 0.2 秒", "两端各停 3 秒"],
        rows,
        [56, 316, 429, 540],
        step=21,
        emphasis=(1,),
        size=10.1,
    )
    before = summary("retention", "remapped_instant_mae", **HISTORY)
    after = summary("retention", "remapped_settled_mae", **HISTORY)
    write(
        fig,
        LEFT,
        645,
        f"第 1 行若改用右图的固定换算法，即时为 {before:.2f}°，停稳为 {after:.2f}°。所有模型均未加噪声。\n"
        "输入来自 10 Hz 球朝向的逐帧差分。单环取 JE = 4。先按果蝇平均绝对角差，再取个体中位数。",
        9.8,
        GREY,
    )
    note(
        fig,
        696,
        "固定换算会改变偏差的大小。转动留下的短暂状态还会改变停后的落点，且效应依赖回路。\n"
        "例如本组模型先以 90°/秒转 1 秒、再反转 1 秒，80 次的绝对角差中位数从 3.39° 降到 0.43°。",
    )
    source(fig, LEFT, 768, "回路基础  ·  Turner-Evans 等（2017）", "10.7554/eLife.23496")
    source(
        fig, RIGHT, 768, "单环模型  ·  Noorman 等（2024）", "10.1038/s41593-024-01766-5", "right"
    )
    save_page(pdf, fig)


def measured_page(pdf):
    fig = sheet(
        3,
        "真实果蝇的 17.57° 测量了什么？",
        "球回到原朝向时，计算 E-PG 活动相对起点的绝对相位差。先在个体内平均，再取 8 只的中位数。",
    )
    heading(fig, 141, "球转回同一朝向时，几乎都还在转")
    write(
        fig,
        LEFT,
        168,
        "在黑暗中，果蝇头部固定，脚下球的转动给出虚拟朝向。取偏离至少 30°、0.5 至 8 秒内首次\n"
        "返回且去回程清楚的片段，以线性插值确定返回时刻。在 3,015 次中，有 2,947 次（97.7%）\n"
        "返回时的球转速绝对值仍超过 5°/秒。神经读数晚取 0.2 秒是为了对齐时间，果蝇仍可继续运动。",
        10.1,
    )
    heading(fig, 244, "换一种方式从 32 个扇区读出朝向")
    rows = []
    for method, name in [
        ("PVA", "整圈群体向量角（原分析）"),
        ("von_Mises", "拟合圆形峰中心"),
        ("profile", "整圈轮廓互相关"),
        ("max_ROI", "只取 ΔF/F 最高的扇区"),
    ]:
        group = table_rows("readout", group="all", method=method, fly="median")[0]
        strong = table_rows("readout", group="strong", method=method, fly="median")[0]
        agree = float(group["sign_agreement"])
        rows.append(
            [
                name,
                f"{float(group['mae_deg']):.2f}°",
                f"{float(strong['mae_deg']):.2f}°",
                "基准" if method == "PVA" else f"{100 * agree:.1f}%",
            ]
        )
    tabulate(
        fig,
        273,
        ["读出方法", "全部 3,015 次", "强峰 2,141 次", "与 PVA 同向"],
        rows,
        [55, 313, 429, 540],
        step=24,
        emphasis=(1,),
        size=10.0,
    )
    write(
        fig,
        LEFT,
        405,
        "主分析要求端点的群体向量强度大于 0.125，强峰组要求全程大于 0.2。只看离起点朝向不超过\n"
        "0.5° 的最近实测帧，共 452 次，直接读取 PVA 得 17.54°，与同一组插值结果相差不到 0.01°。",
        9.6,
        GREY,
    )
    heading(fig, 458, "用其他实验估计校正量，再回到本次实验检验")
    write(
        fig,
        LEFT,
        484,
        "第一种校正允许不同朝向的角度刻度不均匀。把一圈分成 16 段，局部斜率限制在 0.5 至 2 之间。\n"
        "对每只果蝇，用另 4 次实验的大转角片段拟合一圈仍为 360° 的递增映射，测试剩下 1 次。",
        10.0,
    )
    write(
        fig,
        LEFT,
        531,
        "第二种校正用同次实验的其他时段校准增益，用另 4 次实验选钙响应时间。模拟钙成像和 11 帧\n"
        "平滑后，以模型的成像角差减去停稳角差，得到带符号的短暂偏移，再逐次从实测角差中扣除。",
        10.0,
    )
    rows = [
        ["原分析", "17.57°", "整圈 PVA"],
        ["固定非线性映射", "17.28°", "改成 8 或 32 段均约 17.29°"],
        ["回路瞬态与成像校正", "17.48°", "响应时间在 0 至 0.5 秒内选取"],
    ]
    tabulate(
        fig,
        580,
        ["同一批往返", "残余", "计算方式"],
        rows,
        [55, 275, 539],
        step=23,
        emphasis=(3,),
        size=9.9,
    )
    note(
        fig,
        689,
        "这些校正都留下了较大的偏差。10 Hz 成像只记录了 E-PG，无法直接恢复每次的 P-EN 状态。\n"
        "因此，17.57° 适合描述可观测的相位差。果蝇停下来会保留多少、行为上偏多少，仍须另测。",
    )
    write(
        fig,
        LEFT,
        753,
        "原数据共 10 只。377、378 的球朝向记录近乎恒定，直接用角速度积分的复查纳入全部 10 只。",
        9,
        GREY,
    )
    source(fig, LEFT, 773, "黑暗实验  ·  Noorman 等（2024）", "10.1038/s41593-024-01766-5")
    source(
        fig,
        RIGHT,
        773,
        "原始数据  ·  Figshare 10.25378/janelia.26169355",
        "10.25378/janelia.26169355",
        "right",
    )
    save_page(pdf, fig)


def example(fig, path):
    row = table_rows("nested_events", record=22, start=1415)[0]
    _, _, _, p, b, _ = load(path)
    i = int(row["record"]) - 1
    points = np.array([float(row[key]) for key in ["outer_start", "start", "end", "outer_end"]])
    frames = np.unique(np.r_[np.arange(points[0], points[-1]), points])
    t = (frames - points[0]) / 10
    grid = np.arange(p.shape[1])
    x = np.interp(frames, grid, p[i]) - p[i, int(points[0])]
    y = np.interp(frames + 2, grid, b[i]) - b[i, int(points[0]) + 2]
    ix = np.searchsorted(frames, points)
    np.testing.assert_allclose(x[ix[:2]], x[ix[3:1:-1]], atol=1e-7)
    np.testing.assert_allclose(
        y[ix[3:1:-1]] - y[ix[:2]], [float(row["outer"]), float(row["inner"])], atol=1e-7
    )
    ax = axis(fig, 76, 237, 235, 115)
    ax.axvspan(t[ix[1]], t[ix[2]], color="#e3f2ee")
    for n in ix:
        ax.axvline(t[n], color=GREY, lw=0.8, ls=":")
    for a, color in [(x, BLUE), (y, ORANGE)]:
        ax.plot(t, a, lw=1.6, color=color)
        ax.scatter(t[ix], a[ix], s=19, color=color, zorder=4, edgecolors="white", linewidths=0.45)
    ax.set(xlim=(-0.12, 6.1), ylim=(-61, 61), xticks=range(7))
    ax.set_yticks([-50, 0, 50], ["−50°", "0°", "50°"])
    ax.set_xlabel("经过时间（秒）", color=GREY, fontsize=9, labelpad=4)
    write(fig, 77, 209, "球朝向", 9.7, BLUE, True)
    write(fig, 136, 209, "E-PG 相位", 9.7, ORANGE, True)
    write(fig, 215, 209, "浅绿区为内段", 9.7, TEAL, True)
    write(fig, 343, 212, "同一只果蝇的示例", 10.4, INK, True)
    write(
        fig,
        343,
        241,
        "内段从 2.00 秒到 3.10 秒，\n外段从 0 秒到 5.92 秒。\n蓝线在各自两端高度相同。",
        9.8,
        GREY,
    )
    write(fig, 343, 313, f"内段相位差    {float(row['inner']):+.2f}°", 11, TEAL, True)
    write(fig, 343, 339, f"外段相位差    {float(row['outer']):+.2f}°", 11, INK, True)
    write(fig, 343, 369, "选取相近的两次读数作示意。", 9, GREY)


def persistence_page(pdf, path):
    fig = sheet(
        4,
        "把读数移远几秒，偏差还能预测吗？",
        "如果偏差只发生在原来的两个端点，换一对相隔几秒的端点后，旧偏差的预测作用应当很弱。",
    )
    write(
        fig,
        LEFT,
        145,
        "对每次往返，向前扩 2 秒，从新的起点出发，在原返回时刻后 2 至 8 秒内寻找第一次转回新起点\n"
        "朝向的时刻。这样内外两段的净转角都为零。两段共享中间的运动，测量相位的四个时刻互异。",
        10.2,
    )
    example(fig, path)
    write(
        fig,
        LEFT,
        393,
        "1,070 次能找到外段，966 次外段端点合格，955 次另有同试次、去程同向、相隔至少 30 秒的对照。",
        9.0,
        GREY,
    )
    heading(fig, 416, "955 对往返中，8 只果蝇的预测误差都下降")
    write(
        fig,
        LEFT,
        443,
        "先预测外段相位差为 0°，再改用内段带正负号的相位差。两种预测的平均绝对误差在每只果蝇内\n"
        "相减，所得改善量的中位数为 6.48°。它衡量的是预测效果，不能当作保留了多少度的记忆。",
        10.0,
    )
    rows = [
        ["实测 E-PG 相位", "+6.48°", "8 只，个体范围 +2.77° 至 +24.66°"],
        ["改用另一次往返的偏差", "−4.28°", "保留外段，换成上文的同向对照"],
        ["只取互不重叠的外段", "+8.13°", "576 对，8 只均改善"],
        ["轮廓互相关", "+5.26°", "955 对，8 只均改善"],
        ["短时相关的读数扰动", "−5.55°", "模拟，相关时间 1 秒"],
        ["随机增量持续累积", "+5.14°", "模拟，扩散极限"],
    ]
    tabulate(
        fig,
        493,
        ["检验", "预测改善", "条件"],
        rows,
        [55, 279, 539],
        step=18.8,
        emphasis=(1,),
        size=9.7,
    )
    write(
        fig,
        LEFT,
        635,
        "模拟用同只果蝇另外 4 次实验匹配短段偏差大小，再预测外段。短时相关的高斯扰动难以重现\n"
        "实测改善量。长期相关的读出偏差、角速度输入误差、回路内噪声都可能留下这种关联。",
        9.6,
        GREY,
    )
    note(
        fig,
        686,
        "独立实验中，13 只果蝇在黑暗和明亮路标下均有记录。预测改善分别为 +9.11° 和 −3.73°。\n"
        "11 只在黑暗中改善更多。负值表示照搬旧偏差使预测变差。路标也会改变运动和峰强度。",
    )
    write(
        fig,
        LEFT,
        750,
        "配对样本含黑暗 125 对、明亮路标 295 对。两类各至少 5 对时，10 只中仍有 8 只呈相同趋势。",
        9.0,
        GREY,
    )
    source(fig, LEFT, 773, "视觉条件  ·  Basnak 等（2025）", "10.1038/s41593-024-01823-z")
    source(
        fig, RIGHT, 773, "原始数据  ·  DANDI 000289", "10.48324/dandi.000289/0.240801.1040", "right"
    )
    save_page(pdf, fig)


def verify():
    """Keep all quoted comparisons tied to their animal-level tables."""
    np.testing.assert_allclose(
        [phase_rows(c, 1)[1][-1] for c in ["trajectory", "identical_EPG", "equilibrium_PEN"]],
        [3.49, 3.45, 0.08],
        atol=0.005,
    )
    assert values("retention", "events", **HISTORY).sum() == 3015
    assert values("retention_checks", "max_abs_step_difference").max() < 0.01
    assert values("retention", "max_change_2_to_3s").max() < 0.0001
    np.testing.assert_allclose(values("coordinate", "positive_gain"), 0.9975, atol=0.00005)
    np.testing.assert_allclose(
        values("coordinate", "max_abs_pva_minus_coordinate"), 0.48, atol=0.005
    )
    np.testing.assert_allclose(
        [np.median(abs(values("symmetric", k))) for k in ("instant", "after_3s")],
        [3.39, 0.43],
        atol=0.005,
    )
    assert values("endpoint_readout", "moving_over_5_dps", method="PVA").sum() == 2947
    assert values("near_frame", "events", tolerance_deg=0.5).sum() == 452
    np.testing.assert_allclose(
        [summary("near_frame", k, tolerance_deg=0.5) for k in ("sampled_mae", "interpolated_mae")],
        17.54,
        atol=0.005,
    )
    np.testing.assert_allclose(
        [summary("calibration", "return_after", sectors=n, bound=2) for n in (8, 16, 32)],
        [17.29, 17.28, 17.29],
        atol=0.005,
    )
    np.testing.assert_allclose(
        [summary("observation", k, **OBS) for k in ("experimental_mae", "after_subtraction")],
        [17.57, 17.48],
        atol=0.005,
    )
    assert values("nested", "events", **MAIN).sum() == 955
    main = values("nested", "improvement", **MAIN)
    assert len(main) == 8 and main.min() > 0
    distant = values("nested", "distant_improvement", **MAIN)
    assert np.all(distant < 0)
    np.testing.assert_allclose(np.median(distant), -4.28, atol=0.005)
    np.testing.assert_allclose(
        [main.min(), np.median(main), main.max()], [2.77, 6.48, 24.66], atol=0.005
    )
    np.testing.assert_allclose(main, values("nested_readout", "improvement", method="PVA"))
    separate = values("nested", "improvement", test="nonoverlap")
    profile = values("nested_readout", "improvement", method="profile")
    assert min(separate.min(), profile.min()) > 0
    assert values("nested", "events", test="nonoverlap").sum() == 576
    np.testing.assert_allclose([np.median(separate), np.median(profile)], [8.13, 5.26], atol=0.005)
    np.testing.assert_allclose(
        [
            summary("temporal_null", "improvement", correlation_s=t, indicator_s="none")
            for t in (1, "inf")
        ],
        [-5.55, 5.14],
        atol=0.005,
    )

    def by_cue(field):
        return paired_data(
            *[per_fly("nested_cues", field, test="exact", cue=c, gap_s=2.0) for c in (1, 3)]
        )

    dark, bright = by_cue("improvement")
    counts = by_cue("events")
    np.testing.assert_array_equal(counts.sum(axis=1), [125, 295])
    np.testing.assert_allclose([np.median(dark), np.median(bright)], [9.11, -3.73], atol=0.005)
    assert len(dark) == 13 and (dark > bright).sum() == 11
    enough = counts.min(axis=0) >= 5
    assert enough.sum() == 10 and (dark[enough] > bright[enough]).sum() == 8


def main(path):
    verify()
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "DengXian", "Noto Sans CJK SC", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
        }
    )
    destination = output_path("return_memory.pdf")
    temp = destination.with_suffix(".part.pdf")
    with PdfPages(
        temp, metadata={"Title": "活动峰位置与内部朝向", "Author": "计算神经科学课程项目"}
    ) as pdf:
        release_page(pdf)
        coordinate_page(pdf)
        measured_page(pdf)
        persistence_page(pdf, path)
    temp.replace(destination)


if __name__ == "__main__":
    main(sys.argv[1])
