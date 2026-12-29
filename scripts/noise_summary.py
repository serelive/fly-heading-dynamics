"""Render the frozen dark-heading checks. Run after noise_verify and companion checks."""

import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from noise_paths import input_path, output_path

INK = "#15354a"
TEAL = "#007665"
RUST = "#ac4927"
MUTED = "#496274"


def select(name, **conditions):
    with input_path(name + ".csv").open() as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if all(row[k] == str(v) for k, v in conditions.items())
        ]


def column(rows, key):
    return np.array([float(row[key]) for row in rows])


def page(num, title, sub):
    fig = plt.figure(figsize=(8.3, 11.7))
    fig.text(
        0.08, 0.946, "计算神经科学  /  黑暗中的果蝇朝向编码", color=TEAL, fontsize=11, weight="bold"
    )
    fig.text(0.92, 0.946, f"复核记录    {num} / 3", ha="right", color=MUTED, fontsize=10)
    fig.text(0.08, 0.892, title, fontsize=19, color=INK, weight="bold")
    fig.text(0.08, 0.853, sub, fontsize=11, color=MUTED)
    fig.text(
        0.08,
        0.039,
        "2026 年 12 月 27 日     ·     公开数据再分析     ·     统计单位为果蝇",
        color=MUTED,
        fontsize=9,
    )
    return fig


def note(fig, y, heading, body):
    fig.text(0.08, y, heading, color=TEAL, fontsize=13, weight="bold", va="top")
    fig.text(0.08, y - 0.038, body, color=INK, fontsize=10.4, va="top", linespacing=1.65)


def paired(fig, rect, a, b, labels, caption, color):
    ax = fig.add_axes(rect)
    for x, y in zip(a, b, strict=True):
        ax.plot([0, 1], [x, y], "-o", color="#b4c5d0", lw=1, ms=3)
    mid = np.array([np.median(a), np.median(b)])
    ax.plot([0, 1], mid, "-o", color=color, ms=6, lw=2.6)
    for i, value in enumerate(mid):
        ax.text(
            i + (0.06 if i else -0.06),
            value,
            f"{value:.2f}",
            color=color,
            weight="bold",
            ha="left" if i else "right",
            va="center",
            fontsize=10,
        )
    ax.set_xticks([0, 1], labels)
    ax.set_xlim(-0.48, 1.48)
    ax.set_ylim(bottom=0)
    ax.set_title(caption, pad=12, color=INK, weight="bold", fontsize=11)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(labelsize=9, colors=MUTED, length=0, pad=6)
    ax.grid(axis="y", alpha=0.2)


def main():
    plt.rcParams.update(
        {"font.sans-serif": ["Microsoft YaHei"], "axes.unicode_minus": False, "pdf.fonttype": 42}
    )
    turn = select("verify_behavior", source="angle", test="main", group="turn")
    back = select("verify_behavior", source="angle", test="main", group="back")
    still = select("verify_behavior", source="angle", test="main", group="still")
    spec = select("verify_spectrum", source="velocity", frames=128, cut=0.125)
    other = select("independent", set="EPGboth", lag=1, cut=0, seconds=2)
    assert len(turn) == len(back) == len(still) == 8 and len(spec) == len(other) == 10
    for group in (back, still):
        np.testing.assert_array_equal(column(turn, "fly"), column(group, "fly"))
    np.testing.assert_allclose(
        [
            np.median(column(turn, "unit")),
            np.median(column(turn, "individual")),
            np.median(column(back, "individual")),
            np.median(column(still, "individual")),
        ],
        [51.74, 21.31, 16.49, 7.93],
        atol=0.005,
    )
    assert (column(spec, "low") > column(spec, "high")).sum() == 10
    assert (column(other, "low") > column(other, "high")).sum() == 8
    with PdfPages(output_path("verified.pdf")) as pdf:
        fig = page(
            1,
            "用球的转动预测神经活动峰，能预测多准？",
            "Noorman 等（2024）黑暗实验。浅线为单只果蝇，深线为个体中位数。",
        )
        paired(
            fig,
            [0.115, 0.568, 0.35, 0.213],
            column(turn, "unit"),
            column(turn, "individual"),
            ["增益固定为 1", "跨试次拟合"],
            "大净转角的预测误差（°）",
            TEAL,
        )
        paired(
            fig,
            [0.585, 0.568, 0.35, 0.213],
            column(still, "individual"),
            column(back, "individual"),
            ["静止", "往返"],
            "拟合增益后的预测误差（°）",
            RUST,
        )
        note(
            fig,
            0.483,
            "1   大净转角时，比例系数明显改善预测",
            "以球的净转角乘以增益，预测同一时段的 EPG 活动峰转角。8 只均改善。逐只计算\n"
            "误差下降量，中位数为 26.88°。改用其他果蝇的共同增益，误差也降至 23.18°，\n"
            "只有 4/8 只从个体拟合中进一步受益。单独增加 40° 周期项后误差为 21.34°。",
        )
        note(
            fig,
            0.323,
            "2   同样几乎回到原方向，往返比静止更难预测",
            "往返片段的典型累计转动为 103.37°，净转角仅 5.03°。单位增益下误差 16.81°，\n"
            "拟合增益后 16.49°，左右转分开拟合为 16.28°。8/8 只往返残差均高于静止。\n"
            "进一步匹配前进速度等行为变量时可用样本很少，因果解释受限。",
        )
        note(
            fig,
            0.164,
            "重要更正   预测神经读数和从读数反推角度是两个问题",
            "将活动峰位移直接除以拟合增益来反推球转角，大净转角误差为 46.90°，仅 3/8 只\n"
            "改善。全部 2 秒片段从 24.47° 升至 35.88°。21.31° 只能用于前向预测。",
        )
        pdf.savefig(fig)
        plt.close(fig)
        fig = page(
            2,
            "高频段的荧光峰速度与行为转速更难同步",
            "用幅值平方相干性衡量线性一致性。数值范围为 0 到 1，横轴指转速变化的频率。",
        )
        paired(
            fig,
            [0.11, 0.566, 0.36, 0.208],
            column(spec, "low"),
            column(spec, "high"),
            ["低频", "高频"],
            "2024 年椭球体 EPG（10 只）",
            TEAL,
        )
        paired(
            fig,
            [0.58, 0.566, 0.36, 0.208],
            column(other, "low"),
            column(other, "high"),
            ["低频", "高频"],
            "2020 年前脑桥 EPG（另 10 只）",
            RUST,
        )
        note(
            fig,
            0.485,
            "两个数据集只比较变化方向",
            "主数据用 12.8 秒连续片段，在每只果蝇内先平均自谱和交叉谱，再计算相干性。\n"
            "低频取大于 0 至 0.25 Hz，高频取大于 1 至 2 Hz。10/10 只低频更高。试次内\n"
            "错开片段后两频段均约 0.005。改变峰强度阈值及片段长度仍见同一趋势。",
        )
        note(
            fig,
            0.326,
            "独立复查   Turner-Evans 等（2020）",
            "另取暗环境双通道记录，按作者的球标定和同步规则处理，取前脑桥两侧各 8 个\n"
            "区域，以群体向量读出相位。每只首个试次用于确认方向，另 4 次用 12 秒分段。\n"
            "8/10 只低频更高。大转角时 8/10 只受益于增益拟合，但幅度较小。往返对少转动\n"
            "的差异方向不稳定，外部数据未验证往返效应可推广。",
        )
        note(
            fig,
            0.144,
            "为什么结论限定在观测层面",
            "主数据的 8 只中，两组交替 ROI 的相干性也从 0.95 降至 0.13。钙成像、球记录\n"
            "和回路活动共同影响结果。该实验无法定位神经噪声来源或给出回路截止频率。",
        )
        pdf.savefig(fig)
        plt.close(fig)
        fig = page(
            3,
            "分析口径、模型比较与复核边界",
            "以前的探索使用过不同窗口和评分。引用前两页时以这里的固定口径为准。",
        )
        note(
            fig,
            0.806,
            "主数据与筛选",
            "Noorman 等，Nature Neuroscience（2024），DOI 10.1038/s41593-024-01766-5。\n"
            "Figshare 10.25378/janelia.26169355。每只 5 次，10 Hz，20 分钟。377、378 的\n"
            "朝向差分与角速度记录几乎无关，故朝向分析用 8 只，直接用角速度时保留 10 只。\n"
            "第 3 秒起固定分割为 2 秒窗，峰位后移 0.2 秒，端点 BumpR > 0.125。每次留出\n"
            "完整试次，其他 4 次用展开角度过原点最小二乘拟合。误差折回 ±180° 后取绝对值，\n"
            "先按个体平均，再取中位数。各条件中位数之差与个体差值中位数会有差别。",
        )
        note(
            fig,
            0.568,
            "行为分组与稳健性",
            "累计转动 >60° 且净转角绝对值 >30° 为大净转角，<10° 为往返。静止要求从起点\n"
            "前 0.5 秒至末次峰位读出，记录的旋转和前进速度均为零。三组各 5439、1030、\n"
            "1126 个窗口。将窗口网格起点平移遍历 20 种相位，8 只均始终受益于增益拟合。\n"
            "以角速度积分作参照，10 只的大转角预测误差从 53.86° 降至 21.67°。",
        )
        note(
            fig,
            0.382,
            "同一批输入上的模型检验",
            "以 10 只的角速度积分为目标，在大净转角窗口上比较无噪声回放。2017 原模型误差\n"
            "6.53°，本组 4.52°，2024 单环 6 单元 2.80°，16 单元 0.09°。这是计算准确性。\n"
            "换成 8 只的球朝向记录，依次为 8.97°、6.48°、5.28°、6.93°。两种行为参照会\n"
            "改变排序。以此推断真实回路结构、扩散系数或噪声位置都超出数据支持范围。",
        )
        note(
            fig,
            0.191,
            "外部数据与解释限度",
            "Turner-Evans 等，Neuron（2020），DOI 10.1016/j.neuron.2020.08.006。\n"
            "Figshare 10.25378/janelia.12490274，TwoColor.zip 中 50 条 Dark 记录。各取\n"
            "108 秒，重采样到 6 Hz。跨脑区、指示剂及读出方式不同，外部检验属探索性复查。\n"
            "所有数字均来自本组再分析。重复划窗与多种阈值检验共享动物，不能扩大样本量。",
        )
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
