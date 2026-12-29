"""Make the Chinese return-error report and animal-level uncertainty summaries.

Rebuild from the repository root, replacing CACHE with the same directory
throughout. Only the data-fetch step needs h5py and requests. Use the project
environment for all other steps. The replay step can reuse its existing NPZ.

    python scripts/noise_return_data.py CACHE
    python scripts/noise_fair_replay.py CACHE/Noorman2024.mat
    python scripts/noise_return.py CACHE/Noorman2024.mat
    python scripts/noise_return_pairs.py CACHE/Noorman2024.mat
    python scripts/noise_return_time.py CACHE/Noorman2024.mat CACHE/epg_basnak
    python scripts/noise_return_closure.py CACHE/Noorman2024.mat CACHE/epg_basnak
    python scripts/noise_return_external.py CACHE/epg_basnak CACHE/fly_epg_check CACHE/epg_shi
    python scripts/noise_return_transfer.py CACHE/Noorman2024.mat
    python scripts/noise_return_report.py CACHE/Noorman2024.mat
"""

import csv
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from noise_behavior import load
from noise_mechanisms import save
from noise_paths import input_path, output_path
from noise_summary import column

WIDTH, HEIGHT = 595, 842
LEFT, RIGHT = 46, 549
INK = "#142f46"
GREY = "#486374"
LIGHT = "#d8e3e9"
TEAL = "#006e64"
FILL = "#edf7f3"
ORANGE = "#b44821"
BLUE = "#355da4"
OCHRE = "#997005"


@cache
def read_table(label):
    with input_path(f"return_{label}.csv").open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def table_rows(label, **where):
    return [
        row
        for row in read_table(label)
        if all(row[key] == str(value) for key, value in where.items())
    ]


def values(label, key="mae", **where):
    rows = table_rows(label, **where)
    assert rows, (label, key, where)
    return column(rows, key)


def summary(label, key="mae", **where):
    return np.nanmedian(values(label, key, **where))


def matrix(label, times, field="mae", **where):
    # Stable ordering is important for differences within individual flies.
    samples = []
    reference = None
    for t in times:
        rows = sorted(table_rows(label, seconds=t, **where), key=lambda r: int(r["fly"]))
        ids = [r["fly"] for r in rows]
        if reference is not None:
            assert ids == reference
        reference = ids
        samples.append(column(rows, field))
    return np.array(samples).T


def per_fly(label, key="mae", **where):
    rows = table_rows(label, **where)
    by_id = {r["fly"]: float(r[key]) for r in rows}
    assert len(by_id) == len(rows) > 0
    return by_id


def paired_data(first, second):
    keys = sorted(first.keys() & second.keys())
    z = np.array([[first[k], second[k]] for k in keys])
    return z[np.isfinite(z).all(1)].T


def dark_time(test="back", field="mae"):
    return matrix("time", [1.0, 2.0, 4.0, 8.0], field, source="angle", lag=2, test=test)


def visual_time(cue, field="mae", method="vm"):
    return matrix("cue_time", [1.0, 2.0, 4.0], field, method=method, test="back", cue=cue)


def changes(group):
    a, b = paired_data(
        *[per_fly("perturb", group=group, cue="dark", test="main", hot=k) for k in (0, 1)]
    )
    return b - a


def visual_exact(test, lag):
    return paired_data(
        *[per_fly("closure", dataset="cue", cue=c, test=test, lag=lag) for c in [1, 3]]
    )


def exponent(curves):
    return np.polyfit(np.log([1, 2, 4, 8]), np.log(curves.T), 1)[0]


def transfer_data(label, metric):
    # Within a duration and fly, weight held-out blocks by their eligible time.
    groups = defaultdict(list)
    for row in table_rows(label, source="angle", train="other"):
        groups[row["method"], row["fly"], int(row["seconds"])].append(row)
    predictions = {}
    for method in sorted({m for m, _, _ in groups}):
        flies = sorted({f for m, f, _ in groups if m == method})
        result = []
        for fly in flies:
            by_time = []
            for sec in [2, 4, 8]:
                rows = groups[method, fly, sec]
                by_time.append(np.average(column(rows, metric), weights=column(rows, "n")))
            result.append(by_time)
        predictions[method] = np.array(result)
    return predictions


def animal_statistics():
    """Descriptive percentile intervals. Resample flies or paired fly differences only."""
    results = []
    gen = np.random.default_rng(20261228)

    def add(key, data, unit="deg"):
        x = np.asarray(data)
        x = x[np.isfinite(x)]
        resampled = np.median(gen.choice(x, (50000, len(x)), replace=True), axis=1)
        lower, upper = np.quantile(resampled, [0.025, 0.975])
        results.append(
            {
                "quantity": key,
                "unit": unit,
                "animals": len(x),
                "median": np.median(x),
                "q25": np.quantile(x, 0.25),
                "q75": np.quantile(x, 0.75),
                "bootstrap_lower": lower,
                "bootstrap_upper": upper,
                "positive": int(np.sum(x > 0)),
            }
        )

    back = values("groups", group="back")
    add("fixed_return", back)
    add("fixed_return_minus_quiet", back - values("groups", group="quiet"))
    add("matched_return_minus_unidirectional", values("matched", "delta", match="straight"))
    add("first_return", values("closure", dataset="angle", test="all", lag=2))
    add("alpha_active", exponent(dark_time()), "exponent")
    add("alpha_little_turning", exponent(dark_time("slow")), "exponent")
    add("alpha_disjoint", exponent(dark_time(field="disjoint")), "exponent")
    add(
        "strength_weak_minus_strong",
        values("strength", metric="minimum", part="low")
        - values("strength", metric="minimum", part="high"),
    )
    for test in ["duration", "travel", "quiet"]:
        for t in [1.0, 2.0, 4.0]:
            add(f"matched_{test}_{int(t)}s", values("pairs", "change", test=test, short=t))
    for sec in [1.0, 2.0, 4.0, 8.0]:
        add(
            f"active_return_{int(sec)}s",
            values("time", lag=2, seconds=sec, test="back", source="angle"),
        )
    dark = visual_time(1)
    bright = visual_time(3)
    add("dark_minus_bright_2s", dark[:, 1] - bright[:, 1])
    for metric in ["mae", "disjoint"]:
        slow = [
            values("cue_time", metric, cue=c, seconds=2.0, method="vm", test="slow") for c in [1, 3]
        ]
        moving = [visual_time(c, metric)[:, 1] for c in [1, 3]]
        add("extra_cue_benefit_moving_" + metric, (moving[0] - moving[1]) - (slow[0] - slow[1]))
    add("dark_minus_bright_growth_1_4s", (dark[:, 2] - dark[:, 0]) - (bright[:, 2] - bright[:, 0]))
    add("dark_minus_bright_matched", values("visual_matches", "delta", match="quality"))
    effect, baseline = paired_data(
        *[per_fly("visual_matches", "delta", match=k) for k in ["quality", "quiet_quality"]]
    )
    add("extra_cue_benefit_matched", effect - baseline)
    for test, lag in [("all", 2), ("common_cv", "cv")]:
        dark, bright = visual_exact(test, lag)
        add("dark_minus_bright_first_return_" + test, dark - bright)
    for group in ["Delta7", "Delta7-Ctrl", "TuBu", "TuBu-Ctrl"]:
        add("hot_minus_cool_" + group, changes(group))
    for group in ["back", "quiet"]:
        add("strong_" + group, values("groups", "strong_mae", group=group))
    overlap = table_rows("persistence", group="back", extra=2.0)
    add(
        "outer_same_sign_minus_shifted",
        column(overlap, "observed") - column(overlap, "placebo"),
        "fraction",
    )
    scores = transfer_data("transfer", "mse")
    for key, score in scores.items():
        if key != "sqrt":
            add(
                f"{key}_relative_to_sqrt",
                score.mean(1) / scores["sqrt"].mean(1) - 1,
                "mse_fraction",
            )
    save("return_evidence.csv", results)


def write(fig, x, y, s, size=10.8, color=INK, bold=False, ha="left", url=None):
    return fig.text(
        x / WIDTH,
        1 - y / HEIGHT,
        s,
        ha=ha,
        va="top",
        fontsize=size,
        color=color,
        fontweight="bold" if bold else "normal",
        linespacing=1.55,
        url=url,
    )


def line(fig, x1, y, x2=RIGHT, color=LIGHT, lw=0.75):
    fig.add_artist(
        Line2D(
            [x1 / WIDTH, x2 / WIDTH],
            [1 - y / HEIGHT] * 2,
            color=color,
            lw=lw,
            transform=fig.transFigure,
        )
    )


def fill(fig, x, y, w, h, color):
    fig.add_artist(
        Rectangle(
            (x / WIDTH, 1 - (y + h) / HEIGHT),
            w / WIDTH,
            h / HEIGHT,
            facecolor=color,
            edgecolor="none",
            transform=fig.transFigure,
            zorder=-1,
        )
    )


def page(number, title, subtitle):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=108)
    write(fig, LEFT, 27, "计算神经科学    /    果蝇朝向编码", 9.6, TEAL, True)
    write(fig, RIGHT, 27, "公开数据再分析     •     2026 年 12 月 28 日", 9, GREY, ha="right")
    line(fig, LEFT, 49)
    write(fig, LEFT, 64, title, 21, INK, True)
    write(fig, LEFT, 105, subtitle, 11.2, GREY)
    line(fig, LEFT, 797)
    write(fig, LEFT, 807, "往返运动中的残余误差     /     角度单位为度，统计单位为果蝇", 8.9, GREY)
    write(fig, RIGHT, 807, f"{number}  /  6", 9.1, TEAL, True, ha="right")
    return fig


def heading(fig, y, s):
    write(fig, LEFT, y, s, 13, TEAL, True)


def note(fig, y, s, lines=2):
    fill(fig, LEFT, y, RIGHT - LEFT, 22 + lines * 17.5, FILL)
    write(fig, LEFT + 12, y + 10, s, 10.6, TEAL, True)


def axis(fig, left, top, width, height):
    ax = fig.add_axes([left / WIDTH, 1 - (top + height) / HEIGHT, width / WIDTH, height / HEIGHT])
    ax.set_axisbelow(True)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(LIGHT)
    ax.tick_params(colors=GREY, labelsize=9, length=0, pad=6)
    ax.grid(axis="y", color=LIGHT, lw=0.65)
    return ax


def tabulate(fig, top, headers, rows, x, step=24, emphasis=(), size=10.2):
    fill(fig, LEFT, top, RIGHT - LEFT, step, "#eaf0f5")
    for num, row in enumerate([headers, *rows]):
        y = top + num * step
        for j, (pos, value) in enumerate(zip(x, row, strict=True)):
            write(
                fig,
                pos,
                y + (step - size) / 2 - 1,
                str(value),
                size,
                TEAL if num in emphasis else (GREY if num == 0 else INK),
                num in emphasis or not num,
                ha="left" if not j else "right",
            )
        line(fig, LEFT, y + step)
    return top + step * (len(rows) + 1)


def save_page(pdf, fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for item in fig.texts:
        rect = item.get_window_extent(renderer)
        if rect.x0 < 0 or rect.x1 > fig.bbox.width or rect.y0 < 0:
            raise ValueError("Text off the page: " + item.get_text())
    pdf.savefig(fig)
    plt.close(fig)


def example_page(pdf, path):
    fig = page(
        1,
        "球转回原方向，活动峰为什么还会偏？",
        "果蝇头部固定，脚下球的转动给出虚拟朝向。EPG 神经元的荧光活动峰反映内部朝向。",
    )
    heading(fig, 148, "同一只果蝇的两次往返，活动峰偏向了相反的方向")
    _, _, _, position, phase, _ = load(path)
    i = 21
    for panel, start in enumerate([264, 11183]):
        row = table_rows("crossings", dataset="angle", record=i + 1, frame=start)[0]
        end = float(row["crossing_frame"])
        frames = np.r_[np.arange(start, np.ceil(end)), end]
        t = (frames - start) / 10
        grid = np.arange(position.shape[1])
        x = np.interp(frames, grid, position[i]) - position[i, start]
        y = np.interp(frames + 2, grid, phase[i]) - phase[i, start + 2]
        np.testing.assert_allclose([x[-1], y[-1]], [0, float(row["e2"])], atol=1e-7)
        ax = axis(fig, 73 + 252 * panel, 210, 210, 132)
        ax.axhline(0, color="#b5c5cd", lw=0.95)
        ax.plot(t, x, color=BLUE, lw=1.95)
        ax.plot(t, y, color=ORANGE, lw=2.35)
        ax.axvline(t[-1], ls=":", lw=1, color=GREY)
        ax.scatter([t[-1]] * 2, [0, y[-1]], color=[BLUE, ORANGE], s=19, zorder=4)
        ax.text(
            t[-1] + 0.065,
            y[-1],
            f"{y[-1]:+.1f}°",
            weight="bold",
            color=ORANGE,
            va="center",
            fontsize=9.3,
        )
        ax.set(
            xticks=[0, 0.5, 1, 1.5, 2],
            yticks=[-20, 0, 20, 40, 60, 80],
            xlim=(-0.04, 2.59),
            ylim=(-26, 85),
        )
        ax.set_xlabel("经过时间（秒）", fontsize=9, color=GREY, labelpad=4)
        write(
            fig,
            75 + 252 * panel,
            186,
            f"最大偏转 {np.max(x):.1f}°，{t[-1]:.2f} 秒返回",
            10.2,
            INK,
            True,
        )
    write(fig, LEFT, 385, "蓝线  球记录的相对角度", 9.8, BLUE, True)
    write(fig, 235, 385, "橙线  EPG 峰相对起点的角度", 9.8, ORANGE, True)
    write(fig, RIGHT, 385, "竖虚线  首次转回", 9.5, GREY, ha="right")
    write(
        fig,
        LEFT,
        408,
        "示例选自 Noorman 等（2024）果蝇 389 的第 2 次记录，起点为 26.4 秒和 1,118.3 秒。\n"
        "将起始角设为 0°，神经读数向后取 0.2 秒。两段按轨迹清晰、误差方向相反选取。",
        9.5,
        GREY,
    )
    heading(fig, 458, "让净转角精确归零，就能直接检验固定增益")
    write(
        fig,
        LEFT,
        485,
        "球先转 +60° 再转 −60°，任意固定增益 g 都预测峰回到起点。假设两段增益分别为 0.5\n"
        "和 0.3，峰就会多走 30° − 18° = 12°。这个例子说明了增益随时间变化时，偏差怎样留下来。",
        10.4,
    )
    note(
        fig,
        535,
        "在 8 只果蝇的 3,015 次首次回到原朝向的事件中，典型绝对偏差为 17.57°。\n"
        "只看持续 1.5 至 3 秒的 819 次事件，仍有 17.08°。重新拟合固定 g 无法消去它。",
    )
    tabulate(
        fig,
        611,
        ["取样方法", "片段数", "绝对偏差"],
        [
            ["首次返回原角度，时长为 0.5 至 8 秒", "3,015", "17.57°"],
            ["原分析的 2 秒往返，净转角绝对值 < 10°，累计转动 > 60°", "1,030", "16.45°"],
            ["相同 2 秒内少转动，累计转动 < 10°，净转角绝对值 < 10°", "5,598", "9.18°"],
        ],
        [54, 449, 538],
        step=25,
        emphasis=(2,),
        size=9.9,
    )
    write(
        fig,
        LEFT,
        727,
        "首次返回按球的角度轨迹插值，要求最大偏转至少 30°，去程和回程的净转幅之和占总转动量至少 70%。\n"
        "两种取样会选中不同片段。每只果蝇先算平均绝对误差，再报告个体之间的中位数。\n"
        "首次返回时个体差异较大，范围为 10.7° 至 62.6°。轮流剔除一只后，中位数为 15.9° 至 19.3°。",
        9.6,
        GREY,
    )
    save_page(pdf, fig)


def time_page(pdf):
    fig = page(
        2,
        "转过相近的总角度，用时越长偏差越大",
        "先看 1 至 8 秒的整体趋势，再把同一次实验中转动量相近的两段运动配成一对。",
    )
    active = dark_time()
    quiet = dark_time("slow")
    alpha = exponent(active)
    times = np.arange(4)
    ax = axis(fig, 78, 186, 279, 180)
    for sample, color, offset in [(active, TEAL, 2.2), (quiet, BLUE, -4.5)]:
        mid = np.median(sample, axis=0)
        low, high = np.quantile(sample, [0.25, 0.75], axis=0)
        ax.fill_between(times, low, high, alpha=0.11, color=color, linewidth=0)
        ax.plot(times, mid, color=color, lw=2.25, marker="o", ms=5)
        for x, y in zip(times, mid, strict=True):
            ax.text(
                x, y + offset, f"{y:.1f}", ha="center", color=color, fontsize=9.1, weight="bold"
            )
    ax.set(
        xticks=times,
        xticklabels=["1 秒", "2 秒", "4 秒", "8 秒"],
        ylim=(0, 41),
        yticks=np.arange(0, 41, 10),
        xlim=(-0.2, 3.25),
    )
    write(fig, LEFT, 151, "活动峰的平均绝对误差（°）", 11, INK, True)
    write(fig, 384, 181, "往返运动", 11, TEAL, True)
    write(fig, 384, 201, "平均绝对转速 > 30°/秒", 9.8, INK)
    write(fig, 384, 233, "少转动", 11, BLUE, True)
    write(fig, 384, 253, "平均绝对转速 < 5°/秒", 9.8, INK)
    write(
        fig,
        384,
        289,
        "两组净转角绝对值 < 10°。\n阴影覆盖个体中间 50%。\n每 0.1 秒取一个起点。",
        9.5,
        GREY,
    )
    write(
        fig,
        LEFT,
        404,
        "各时长分别取样，8 只果蝇的往返误差都逐级增大。拟合时间的幂函数，指数中位数 "
        f"{np.median(alpha):.2f}，\n个体范围 {alpha.min():.2f} 至 {alpha.max():.2f}。"
        "时间变为 4 倍，偏差约为 2 倍，符合误差逐步累积的表现。",
        10.4,
    )
    heading(fig, 459, "把总转动量匹配之后")
    rows = []
    for first in [1.0, 2.0, 4.0]:
        match = table_rows("pairs", test="duration", short=first)
        diff = column(match, "change")

        def med(key, rows=match):
            return np.median(column(rows, key))

        rows.append(
            [
                f"{int(first)} 秒与 {2 * int(first)} 秒",
                f"{int(sum(column(match, 'pairs'))):,}",
                f"{med('path1'):.0f}° / {med('path2'):.0f}°",
                f"{med('mae1'):.1f}° / {med('mae2'):.1f}°",
                f"{sum(diff > 0)} / {len(diff)}",
            ]
        )
    tabulate(
        fig,
        486,
        ["时长", "配对数", "累计转动", "绝对偏差", "后者更大"],
        rows,
        [54, 207, 318, 450, 539],
        step=24,
        emphasis=(1,),
        size=10,
    )
    write(
        fig,
        LEFT,
        596,
        "同一试次内匹配净转角、总转动量、前进速度、两端转速和活动峰强度，片段互不重叠。\n"
        "再比较 200 对运动量相近的片段，往返误差为 17.4°，近单向为 20.0°。8 只的往返误差均更小。",
        9.7,
        GREY,
    )
    heading(fig, 651, "能否用别的转弯估计往返误差？")
    write(
        fig,
        LEFT,
        679,
        "只用其他时间段内净转角绝对值 ≥ 10°、累计转动 > 30° 的 1 秒片段拟合增益及误差尺度。\n"
        "按时间平方根外推，2、4、8 秒分别预测 17.2°、24.4°、35.1°，实测 16.2°、22.6°、32.8°。",
        10.2,
    )
    write(
        fig,
        LEFT,
        733,
        "按动物比较误差大小的预测均方损失，8/8 只都比恒定或线性增长更准。用累计转动量的平方根\n"
        "外推也很接近。时间与转动量彼此相关，这些数据仍容许多种累积机制。",
        9.6,
        GREY,
    )
    save_page(pdf, fig)


def cue_page(pdf):
    fig = page(
        3,
        "有了视觉路标，偏差累积得更慢",
        "Basnak 等（2025）在同一批 15 只果蝇中交替呈现零、低、高对比度的视觉线索。",
    )
    heading(fig, 148, "同一只果蝇，有无路标时分别会怎样？")
    ax = axis(fig, 73, 212, 210, 166)
    for cue, color, name in [(1, ORANGE, "黑暗"), (2, OCHRE, "暗路标"), (3, TEAL, "亮路标")]:
        v = visual_time(cue)
        mid = np.median(v, axis=0)
        ax.plot([0, 1, 2], mid, color=color, lw=2.2, marker="o", ms=5)
        ax.text(2.13, mid[-1], name, color=color, weight="bold", fontsize=9.4, va="center")
    ax.set(
        xticks=[0, 1, 2],
        xticklabels=["1 秒", "2 秒", "4 秒"],
        ylim=(0, 35),
        xlim=(-0.15, 2.87),
        yticks=[0, 10, 20, 30],
    )
    write(fig, LEFT, 182, "往返绝对偏差（°）", 10.5, INK, True)
    write(fig, 314, 182, "从 1 秒到 4 秒，黑暗下多增加了多少（°）", 10.1, INK, True)
    dark = visual_time(1)
    bright = visual_time(3)
    growth = (dark[:, 2] - dark[:, 0]) - (bright[:, 2] - bright[:, 0])
    ax = axis(fig, 338, 212, 199, 166)
    order = np.argsort(growth)
    for rank, k in enumerate(order):
        val = growth[k]
        ax.hlines(rank, 0, val, color="#bdd7d4", lw=1.4)
        ax.plot(val, rank, "o", ms=4.6, color=TEAL if val > 0 else ORANGE)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.axvline(np.median(growth), color=TEAL, ls=":", lw=1.05)
    ax.text(15, 1.4, f"中位数 +{np.median(growth):.1f}°", color=TEAL, fontsize=9.4, weight="bold")
    ax.set(xticks=[0, 10, 20, 30, 40, 50], yticks=[], ylim=(-1, 15), xlim=(-5, 56))
    write(
        fig,
        LEFT,
        414,
        "左图按条件计算个体中位数。右图每个点代表一只果蝇，先算它在各条件下从 1 秒到 4 秒的\n"
        "误差增量，再用黑暗减去亮路标。14/15 只在黑暗中增加得更多。",
        9.7,
        GREY,
    )
    note(
        fig,
        461,
        "同样取 2 秒往返，黑暗、暗路标、亮路标时的绝对偏差依次为 23.9°、18.9°、13.8°。\n"
        "从 1 秒到 4 秒，黑暗下多增加 10.1°，按果蝇重采样的 95% 区间约为 5° 至 13°。",
    )
    heading(fig, 543, "三项复核")
    write(fig, LEFT, 571, "匹配运动和峰质量", 10.9, TEAL, True)
    write(
        fig,
        163,
        571,
        "匹配净转角、累计转动、峰值和端点转速、峰幅及拟合质量，\n"
        "得到 383 对不重叠片段。14/15 只改善，逐只差值中位数 7.1°。",
        10.1,
    )
    write(fig, LEFT, 625, "只看首次回到原角", 10.9, TEAL, True)
    write(
        fig,
        163,
        625,
        "直接读取返回时的活动峰，黑暗 30.5°、亮路标 17.0°。分条件用\n"
        "其他时段估计延迟后，两条件下均达标的 12 只在亮路标下更准。",
        10.1,
    )
    write(fig, LEFT, 679, "减少片段重叠", 10.9, TEAL, True)
    write(
        fig,
        163,
        679,
        "按最早起点依次选取不重叠片段，12/15 只的误差增量仍在黑暗\n"
        "中更大。要求各时长至少有 10 段时，滑窗分析仍有 10/11 只同向。",
        10.1,
    )
    write(
        fig,
        LEFT,
        740,
        "原作者按预实验的整体编码精度选择路标亮度。这里进一步检验往返误差随时间的增量。\n"
        "该实验在前脑桥成像，第 2 页的实验在椭球体成像。跨实验比较以变化趋势为主。",
        9.6,
        GREY,
    )
    save_page(pdf, fig)


def control_page(pdf):
    fig = page(
        4,
        "延迟、固定增益和模型动力学能解释多少？",
        "原来 1,030 个两秒往返中，只有 1 个首尾帧的转速都为零。因此另找了两端都停稳的运动。",
    )
    write(fig, LEFT, 150, "改变读数延迟，首次返回的偏差仍在", 10.7, INK, True)
    write(fig, 315, 150, "有明确停顿的 25 段自然运动", 10.7, INK, True)
    ax = axis(fig, 74, 189, 184, 156)
    series = []
    for lag in range(5):
        data = table_rows("closure", dataset="angle", test="all", lag=lag)
        series.append([np.median(column(data, k)) for k in ("mae", "bias")])
    series = np.asarray(series)
    ax.axhline(0, color="#aabac3", lw=1)
    ax.plot(range(5), series[:, 0], "-o", color=TEAL, lw=2, ms=4.6)
    ax.plot(range(5), series[:, 1], "-o", color=ORANGE, lw=2, ms=4.6)
    ax.set(
        xticks=range(5),
        xticklabels=["0", "0.1", "0.2", "0.3", "0.4"],
        yticks=[-10, 0, 10, 20],
        ylim=(-12, 25),
        xlim=(-0.25, 4.25),
    )
    ax.set_xlabel("神经读数延迟（秒）", fontsize=9.5, color=GREY)
    ax.text(0.08, 11, "绝对偏差（°）", color=TEAL, fontsize=9.1, weight="bold")
    ax.text(0.04, -9, "有向偏差（°）", color=ORANGE, fontsize=9.1, weight="bold")
    ax = axis(fig, 344, 189, 189, 156)
    bouts = table_rows("stops", rest_s=1.0)
    a, b = column(bouts, "early"), column(bouts, "late")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.plot([-50, 70], [-50, 70], ls="--", color="#afbdc8", lw=1)
    ax.scatter(a, b, s=20, c=np.where(a * b > 0, TEAL, ORANGE), zorder=3)
    ax.set(xticks=[-40, 0, 40], yticks=[-40, 0, 40], xlim=(-50, 70), ylim=(-50, 70))
    ax.set_xlabel("原读数的残余（°）", fontsize=9.5, color=GREY)
    ax.set_ylabel("静止中再读（°）", fontsize=9.5, color=GREY)
    write(
        fig,
        LEFT,
        399,
        "左图按最初转向定正负，延迟会改变过返或欠返的判断。右图把运动前后的读数移到各自的\n"
        "静止段内 1 秒处，24/25 段仍同号。样本为 7 只果蝇，运动时长中位 5.6 秒，作为辅助检验。",
        9.6,
        GREY,
    )
    heading(fig, 450, "行为信息能预测一部分偏差")
    write(
        fig,
        LEFT,
        474,
        "在预留的 4 分钟时段评估 2 秒往返。单独拟合每次实验的增益后，误差为 16.43°。\n"
        "左右转各拟合一个增益，得到 16.34°。加入近期轨迹、速度非线性和前进速度，得到 15.31°。\n"
        "用真实轨迹做理想积分，再叠加 0.05 至 1 秒的一阶低通及论文平滑，得到约 2.5° 至 5.3°。",
        10.1,
    )
    heading(fig, 538, "把同一批转速输入无噪声模型")
    cases = [
        ("EPG", "实际 EPG 读数"),
        ("original", "2017 年 72 单元原模型"),
        ("tuned", "调参后 72 单元模型"),
        ("ring6", "2024 年单环重建，6 单元"),
        ("ring16", "2024 年单环重建，16 单元"),
    ]
    rows = []
    for key, display in cases:
        vals = matrix("replay", [1, 2, 4, 8], source="speed", name=key)
        rows.append([display, *[f"{x:.2f}°" for x in np.median(vals, axis=0)]])
    tabulate(
        fig,
        566,
        ["转速积分参照，10 只果蝇", "1 秒", "2 秒", "4 秒", "8 秒"],
        rows,
        [54, 304, 381, 456, 538],
        step=22,
        emphasis=(1,),
        size=9.8,
    )
    write(
        fig,
        LEFT,
        714,
        "每个模型按自身增益计误差。确定性模型也能产生随时间增长的偏差，所以平方根趋势无法\n"
        "单独证明神经噪声。另将 72 单元模型初相对齐、按个体试次增益缩放输入，原版和调参版\n"
        "对 2 秒残余方向的命中率分别为 50.3% 和 52.6%，逐次预测能力有限。",
        9.6,
        GREY,
    )
    save_page(pdf, fig)


def paired_plot(fig, left, first, second, labels, color):
    ax = axis(fig, left, 190, 195, 144)
    for row in np.column_stack([first, second]):
        ax.plot([0, 1], row, "-o", lw=1, ms=3.3, color="#a9bdc5")
    mid = np.median([first, second], axis=1)
    ax.plot([0, 1], mid, "-o", lw=2.4, ms=5, color=color)
    ax.set_xticks([0, 1], labels)
    ax.set(xlim=(-0.42, 1.42), ylim=(0, 36), yticks=[0, 10, 20, 30])
    for x, val in enumerate(mid):
        ax.text(
            x + 0.085 * (2 * x - 1),
            val,
            f"{val:.1f}°",
            ha="right" if not x else "left",
            color=color,
            va="center",
            fontsize=9.8,
            weight="bold",
        )


def circuit_page(pdf):
    fig = page(
        5,
        "峰较弱时，往返误差往往更大",
        "每次实验内部按活动峰强度分成两半。浅线连接同一只果蝇，深线表示 8 只的中位数。",
    )
    for j, (metric, caption) in enumerate(
        [("minimum", "按运动中最低峰强度分组"), ("prior", "按运动前的峰强度分组")]
    ):
        left = 75 + 257 * j
        write(fig, left - 14, 151, caption, 10.9, INK, True)
        first, second = paired_data(
            *[per_fly("strength", metric=metric, part=k) for k in ["low", "high"]]
        )
        paired_plot(fig, left, first, second, ["较弱", "较强"], [ORANGE, TEAL][j])
    write(
        fig,
        LEFT,
        378,
        "两种分法下，8 只果蝇都在弱峰组误差更大。右图取神经窗口前 2.0 至 1.1 秒的平均峰强度。\n"
        "按左图分组，再匹配同一试次的运动和时间，差距缩小到 3.9°，有配对的 7 只中 5 只同向。",
        10.1,
    )
    note(
        fig,
        431,
        "弱峰可以提示误差风险。荧光峰越弱，中心角本身也越难读准。把 32 个成像区\n"
        "分成两半，各自估计角位移，两种读数之间的分歧从强峰时的 3.7° 增至弱峰时的 5.6°。\n"
        "只保留全程峰强度 R > 0.2 的片段，往返仍偏 14.5°，少转动偏 6.4°。",
        lines=3,
    )
    heading(fig, 516, "另一套实验里，两个细胞群的误差部分同步")
    write(
        fig,
        LEFT,
        544,
        "Turner-Evans 等（2020）同时记录 EPG 和 Δ7 的活动。各自扣除增益预测后，往返时\n"
        "两种读数的残余同号率为 69.6%，少转动时为 57.2%，10 只果蝇均有提高。将其中一个\n"
        "通道错开 30 秒后，同号率降至 54.2%。共享输入或成像扰动也能产生同步。该数据的 EPG\n"
        "读数较嘈杂，往返和少转动的绝对偏差分别为 51.6° 和 54.7°，这里仅取同步性作为线索。",
        9.9,
    )
    heading(fig, 617, "干预 Δ7 后，朝向编码明显变差")
    tabulate(
        fig,
        646,
        ["黑暗中的 2 秒往返", "低温", "高温", "逐只变化中位数"],
        [
            ["Δ7 温敏干预，10 只", "25.0°", "84.9°", "+58.2°"],
            ["遗传对照，10 只", "31.1°", "49.3°", "+10.9°"],
        ],
        [54, 299, 391, 537],
        step=23,
        emphasis=(1,),
    )
    write(
        fig,
        LEFT,
        730,
        "升温使 Δ7 突触传递受抑，峰也变弱。干预组的误差接近均匀随机角的 90°。这支持 Δ7 对维持\n"
        "朝向信号有作用，正常果蝇的残余究竟有多少由 Δ7 产生，仍无法从这个干预中估计。",
        9.6,
        GREY,
    )
    save_page(pdf, fig)


def methods_page(pdf):
    fig = page(
        6,
        "这些结果能把误差定位到哪一步？",
        "脑内转速估计可能与球记录的转速不同。即使输入准确，回路更新和成像也可能引入偏差。",
    )
    heading(fig, 144, "仅有随方位变化的增益，能够留下往返偏差吗？")
    write(
        fig,
        LEFT,
        171,
        "设球角度为 p，峰位置为 φ。若 dφ = h(φ) dp，且 h 是连续正函数，即使它每 40° 重复，\n"
        "往返时也有 ∫ dφ / h(φ) = Δp = 0，峰必回到起点。时变增益、滞后或漂移都可能打破这种抵消。",
        10.0,
    )
    note(
        fig,
        220,
        "观测残余  ≈  运动输入的累计偏差  ＋  回路更新的累计偏差  ＋  两端读数误差之差\n"
        "例如，运动输入中的小偏差和回路内的随机波动，都可能带来近似平方根的增长。",
    )
    heading(fig, 298, "分析口径与交叉验证")
    blocks = [
        (
            "误差怎么算",
            (
                "残余 = wrap(峰位移 − g × 球净转角)，折回到 [−180°, 180°)。每次 20 分钟实验\n"
                "单独用有效的 2 秒窗口拟合过原点的斜率 g。绝对误差衡量偏多远，正负号表示方向。"
            ),
        ),
        (
            "选哪些记录",
            (
                "主分析用 8 只、40 次黑暗实验。另两只的角度字段与转速不符。改用转速积分可纳入\n"
                "全部 10 只，时间指数中位数 0.50。主分析要求两端峰强度 R > 0.125。"
            ),
        ),
        (
            "时长怎么比",
            (
                "固定网格用于重现 16.45°。比较时长时，每 0.1 秒取一个起点，2 秒结果为 16.25°。\n"
                "只取不重叠片段时，往返时间指数中位数 0.57。滑窗数量只反映取样密度。"
            ),
        ),
        (
            "换端点读峰",
            (
                "将 2 秒窗前后各扩 2 秒，校正新增转角。新旧残余的同号率为 71.4%，错开 30 秒后\n"
                "为 53.2%。两窗共享中间运动，但读数时刻不同。独立的端点误差难以解释这种关联。"
            ),
        ),
        (
            "怎样留出数据",
            (
                "每次实验分为 5 个 4 分钟块。第 2 页外推用其余 4 块的 1 秒运动校准，留出平滑边界，\n"
                "2、4、8 秒等权评分。独立抽取 1 秒偏差直接相加，会高估 8 秒偏差（41.7° 对 32.8°）。"
            ),
        ),
        (
            "视觉实验",
            (
                "按路标条件拟合增益，去掉刺激切换边缘。用冯·米塞斯函数近似拟合峰位置，调整后\n"
                "R² > 0.5。核对作者公开实例，合格帧的 2 秒角位移与作者结果相差中位数 0.73°。"
            ),
        ),
    ]
    for k, (label, detail) in enumerate(blocks):
        y = 326 + 42 * k
        write(fig, LEFT, y, label, 10.4, TEAL, True)
        write(fig, 135, y, detail, 9.35, INK)
    heading(fig, 587, "原始资料")
    entries = [
        (
            "Noorman 等，2024  ·  黑暗行走与单环模型",
            "10.1038/s41593-024-01766-5",
            "10.25378/janelia.26169355",
        ),
        (
            "Basnak 等，2025  ·  路标对比度实验",
            "10.1038/s41593-024-01823-z",
            "10.48324/dandi.000289/0.240801.1040",
        ),
        (
            "Turner-Evans 等，2020  ·  双色成像与温敏干预",
            "10.1016/j.neuron.2020.08.006",
            "10.25378/janelia.c.5179721",
        ),
        ("Turner-Evans 等，2017  ·  EPG 与 P-EN 模型", "10.7554/eLife.23496", None),
    ]
    for k, (label, article, dataset) in enumerate(entries):
        y = 617 + k * 31
        write(fig, LEFT, y, label, 9.6, INK, True, url="https://doi.org/" + article)
        write(fig, RIGHT, y, article, 9.15, BLUE, ha="right", url="https://doi.org/" + article)
        if dataset is not None:
            write(
                fig, RIGHT, y + 13, dataset, 8.5, GREY, ha="right", url="https://doi.org/" + dataset
            )
    write(
        fig,
        RIGHT,
        723,
        "Basnak 等的拟合示例   10.5281/zenodo.15733533",
        8.5,
        GREY,
        ha="right",
        url="https://doi.org/10.5281/zenodo.15733533",
    )
    write(
        fig,
        LEFT,
        746,
        "本报告的往返定义、误差统计和预测检验均由本项目重新计算。原论文讨论了视觉校正、环路\n"
        "机制及记录局限。按果蝇重采样 50,000 次，探索性百分位区间见同目录的 return_evidence.csv。",
        9.3,
        GREY,
    )
    save_page(pdf, fig)


def verify():
    back = table_rows("groups", group="back")
    assert sum(column(back, "n")) == 1030 and len(back) == 8
    np.testing.assert_allclose(np.median(column(back, "mae")), 16.446672746983342)
    closure = table_rows("closure", dataset="angle", test="all", lag=2)
    assert sum(column(closure, "n")) == 3015
    np.testing.assert_allclose(np.median(column(closure, "mae")), 17.57, atol=0.005)
    assert (np.diff(dark_time(), axis=1) > 0).all()
    assert (
        np.diff(visual_time(1)[:, [0, 2]], axis=1) > np.diff(visual_time(3)[:, [0, 2]], axis=1)
    ).sum() == 14
    trained = transfer_data("transfer", "mse")
    for rival in ["flat", "linear"]:
        assert (trained["sqrt"].mean(1) < trained[rival].mean(1)).all()
    observed = transfer_data("transfer", "observed")["sqrt"]
    np.testing.assert_allclose(np.median(observed, axis=0), [16.2, 22.6, 32.8], atol=0.05)
    np.testing.assert_allclose(
        np.median(transfer_data("transfer", "estimate")["sqrt"], axis=0),
        [17.2, 24.4, 35.1],
        atol=0.05,
    )
    np.testing.assert_allclose(
        [np.median(changes(g)) for g in ["Delta7", "Delta7-Ctrl"]], [58.2, 10.9], atol=0.05
    )
    dark, bright = visual_exact("common_cv", "cv")
    assert len(dark) == 12 and (dark > bright).all()
    assert abs(summary("author_check", "median", seconds=2) - 0.73) < 0.005
    matches = table_rows("matched", match="straight")
    assert sum(column(matches, "n")) == 200 and (column(matches, "delta") < 0).all()
    assert sum(values("visual_matches", "n", match="quality")) == 383
    np.testing.assert_allclose(
        np.median(values("aligned", "same", drive="calibrated", model="original")),
        0.503,
        atol=0.0005,
    )
    np.testing.assert_allclose(
        np.median(values("aligned", "same", drive="calibrated", model="tuned")), 0.526, atol=0.0005
    )
    np.testing.assert_allclose(
        np.median(transfer_data("distribution", "estimate")["independent"], 0)[-1], 41.7, atol=0.05
    )


def main(path):
    verify()
    animal_statistics()
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "DengXian", "Noto Sans CJK SC", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
        }
    )
    destination = output_path("return_error.pdf")
    temp = destination.with_suffix(".part.pdf")
    with PdfPages(
        temp, metadata={"Title": "往返运动中的残余误差", "Author": "果蝇朝向编码课程项目"}
    ) as pdf:
        example_page(pdf, path)
        time_page(pdf)
        cue_page(pdf)
        control_page(pdf)
        circuit_page(pdf)
        methods_page(pdf)
    temp.replace(destination)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
