"""Plot the RQ1 code-only comparison from evaluate_encoders.py run directories."""

import argparse
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from matplotlib.transforms import blended_transform_factory
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.summarize_encoders import AGENT_NAMES, OVERALL, PER_AGENT, load_runs
from shared.encoders import BASELINE_ENCODERS


INPUT = ROOT / "results/evaluate_encoders/extended_encoder_comparison"
OUTPUT = ROOT / "results/figures"
INK, MUTED, GRID = "#152c41", "#4a6174", "#d9e3ea"
TEAL, ORANGE = "#006f72", "#b54b20"
LEFT = 0.225
MARGIN = 0.04


def configure_fonts():
    # Windows fonts are available under WSL but are not indexed by fontconfig.
    for filename in ("YuGothM.ttc", "YuGothB.ttc"):
        path = Path("/mnt/c/Windows/Fonts") / filename
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
    installed = font_manager.get_font_names()
    choices = ("Yu Gothic", "Noto Sans CJK JP", "Noto Sans JP", "Hiragino Sans",
               "Meiryo", "IPAexGothic", "IPAGothic", "BIZ UDGothic")
    jp = next((name for name in choices if name in installed), None)
    if jp is None:
        raise RuntimeError("日本語フォントが必要です。Ubuntuでは fonts-noto-cjk を利用できます。")
    mpl.rcParams.update({
        "font.family": ["DejaVu Sans", jp],
        "pdf.fonttype": 42,
        "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": INK, "figure.facecolor": "white",
    })


def canvas(names, title, subtitle, *, right=0.96, top=0.80, bottom=0.16):
    """Keep model labels and figure geometry aligned across the three pages."""
    fig = plt.figure(figsize=(11.6, 6.8))
    fig.text(MARGIN, 0.925, title, va="center", weight="bold", size=21)
    fig.text(MARGIN, 0.857, subtitle, va="center", color=MUTED, size=11.5)
    ax = fig.add_axes([LEFT, bottom, right - LEFT, top - bottom])
    ax.spines[:].set_visible(False)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=9)
    for i, name in enumerate(names):
        y = top - (i + 0.5) * (top - bottom) / len(names)
        fig.text(MARGIN, y, name, va="center", size=12.2,
                 color=TEAL if i == 0 else INK, weight="bold" if i == 0 else "normal")
    return fig, ax


def legend(fig, entries):
    handles = [Line2D([], [], color=color, marker=marker, ms=8, ls="", label=label)
               for label, color, marker in entries]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(1 - MARGIN, 0.92),
               fontsize=11.5, ncols=len(entries), frameon=False, handlelength=1.1,
               borderaxespad=0, columnspacing=1.4, handletextpad=0.45)


def rules(fig, ax, n):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=0.8)
    for y in np.arange(n + 1) - 0.5:
        line_y = ax.get_position().y1 - (y + 0.5) * ax.get_position().height / n
        fig.add_artist(Line2D([MARGIN, 1 - MARGIN], [line_y, line_y],
                              transform=fig.transFigure, lw=0.6, color=GRID))


def overall_plot(means, halfwidth, subtitle):
    fig, ax = canvas(means.index, "コード単体でのエージェント識別性能", subtitle)
    metrics = [("macro_f1", "Macro F1", ORANGE, "D", -1),
               ("weighted_f1", "Weighted F1", TEAL, "o", 1)]
    legend(fig, [(label, color, marker) for _, label, color, marker, _ in metrics])
    y = np.arange(len(means))
    rules(fig, ax, len(means))
    ax.hlines(y, means.macro_f1, means.weighted_f1, color="#bacad3", lw=1.6)
    limits = means[OVERALL]
    padding = max(0.01, 0.18 * (limits.max().max() - limits.min().min()))
    ax.set_xlim((limits - halfwidth).min().min() - padding,
                (limits + halfwidth).max().max() + padding)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=11, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    for metric, _, color, marker, side in metrics:
        ax.errorbar(means[metric], y, xerr=halfwidth[metric], color=color,
                    fmt=marker, ms=7.7, mec="white", mew=1.1, capsize=4.5,
                    ecolor=color, elinewidth=2.2, zorder=3)
        for i, (value, half) in enumerate(zip(means[metric], halfwidth[metric])):
            ax.annotate(f"{value:.3f}", (value + side * half, i),
                        xytext=(side * 7, 0), textcoords="offset points",
                        ha="left" if side == 1 else "right", va="center",
                        color=color, weight="bold", size=11.5,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    fig.text(MARGIN, 0.038, "点は平均F1、誤差線はAgenTagの計算法による95%信頼区間。"
             "行はWeighted F1の高い順。", color=MUTED, size=10.5)
    return fig


def agent_plot(means, counts, subtitle):
    fig, ax = canvas(means.index, "エージェント別の識別性能", subtitle, top=0.71, bottom=0.106)
    values = means[PER_AGENT].to_numpy()
    cmap = LinearSegmentedColormap.from_list(
        "agent_f1", ["#f6fbfb", "#d6efeb", "#76c3bb", "#086e77", "#15476d", "#102744"])
    mesh = ax.pcolormesh(values, cmap=cmap, vmin=0, vmax=1, edgecolors="white", linewidth=2)
    ax.set_ylim(len(means), 0)
    ax.set_xticks([])
    for j, (agent, label) in enumerate(AGENT_NAMES.items()):
        ax.text(j + 0.5, -0.88, label, va="center", ha="center", size=11.5, weight="bold")
        ax.text(j + 0.5, -0.35, f"{counts[agent]:,}件", va="center", ha="center",
                size=10.5, color=MUTED)
    for (i, j), value in np.ndenumerate(values):
        ax.text(j + 0.5, i + 0.5, f"{value:.4f}", ha="center", va="center",
                color="white" if value >= 0.54 else "#061f30",
                weight="bold" if value == values[:, j].max() else "normal", size=12)
    cax = fig.add_axes([0.753, 0.918, 0.20, 0.021])
    bar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=[0, 0.25, 0.5, 0.75, 1])
    bar.outline.set_visible(False)
    cax.tick_params(length=0, pad=4, labelsize=9.5)
    fig.text(0.738, 0.929, "平均F1", size=11, va="center", ha="right", color=MUTED)
    fig.text(MARGIN, 0.038, "列名の下は評価対象のPR件数。各列で平均F1が最も高い値を太字で示す。",
             color=MUTED, size=10.5)
    return fig


def paired_deltas(folds, means):
    """Align each added encoder with the strongest re-evaluated baseline by split."""
    baseline = means.loc[means.index.isin(BASELINE_ENCODERS), "weighted_f1"].idxmax()
    added = means.index[~means.index.isin(BASELINE_ENCODERS)]
    scores = folds.pivot(index="encoder", columns="split", values="weighted_f1")
    return baseline, scores.loc[added].subtract(scores.loc[baseline], axis="columns")


def dot_offsets(ax, values, spacing=7.2):
    """Stack nearby points vertically while retaining their exact horizontal positions."""
    width, height = ax.get_position().size * ax.figure.get_size_inches() * 72
    positions = values * width / np.ptp(ax.get_xlim())
    row = height / np.ptp(ax.get_ylim())
    levels = [0] + [i * sign for i in range(1, len(values)) for sign in (1, -1)]
    offsets = []
    for i, x in enumerate(positions):
        used = {level for prev, level in zip(positions[:i], offsets) if x - prev < spacing}
        offsets.append(next(level for level in levels if level not in used))
    centered = np.asarray(offsets) - (max(offsets) + min(offsets)) / 2
    return centered * min(spacing / row, 0.38 / max(1, abs(centered).max()))


def difference_plot(baseline, differences):
    n, splits = differences.shape
    fig, ax = canvas(differences.index, f"{baseline}とのWeighted F1の差",
                     f"先行研究の3モデルを再評価し、平均Weighted F1が最も高い{baseline}と同じ{splits}分割で比較。",
                     top=0.75, right=0.77, bottom=0.165)
    legend(fig, [("上回った分割", TEAL, "o"), ("下回った分割", ORANGE, "o")])
    rules(fig, ax, n)
    for x, label in [(0.835, "平均差"), (0.924, "上回った回数")]:
        fig.text(x, 0.78, label, weight="bold", size=10.5, ha="center")
    ax.axvline(0, color=INK, lw=1.25)
    low, high = differences.to_numpy().min(), differences.to_numpy().max()
    ax.set_xlim(min(0, low) - 0.004, max(0, high) + 0.004)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:+.2f}" if abs(x) > 1e-10 else "0")
    labels = blended_transform_factory(fig.transFigure, ax.transData)
    for i, values in enumerate(differences.to_numpy()):
        values = np.sort(values)
        y = i + dot_offsets(ax, values)
        colors = np.where(values > 0, TEAL, np.where(values < 0, ORANGE, MUTED))
        ax.scatter(values, y, c=colors, s=37, linewidths=0.4, edgecolors="white", zorder=3)
        for x, text in [(0.835, f"{values.mean():+.4f}"), (0.924, f"{sum(values > 0)} / {splits}")]:
            ax.text(x, i, text, transform=labels,
                    ha="center", va="center", weight="bold", size=11.5, clip_on=False)
    fig.text(MARGIN, 0.038, "点は同じ訓練・テスト分割での差（追加モデル − 基準モデル）。"
             "重なりを避けるため点を上下にずらした。", color=MUTED, size=10.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--dpi", type=int, default=240)
    args = parser.parse_args()
    configure_fonts()
    runs = sorted(p.parent for p in args.input_dir.glob("*/fold_metrics.csv"))
    folds, prs, _ = load_runs(runs)
    grouped = folds.groupby("encoder")[OVERALL + PER_AGENT]
    means = grouped.mean().sort_values("weighted_f1", ascending=False)
    halfwidth = 1.96 * grouped.sem().loc[means.index, OVERALL]
    subtitle = (f"{len(prs):,}件のPR　｜　層化{folds.fold.nunique()}分割交差検証を"
                f"{folds.repeat.nunique()}回反復　｜　入力上限 {folds.max_length.iloc[0]}トークン")
    figures = [
        ("overall_f1", overall_plot(means, halfwidth, subtitle)),
        ("agent_f1", agent_plot(means, prs.agent.value_counts(), subtitle)),
    ]
    if set(BASELINE_ENCODERS) < set(means.index):
        figures.append(("weighted_f1_difference", difference_plot(*paired_deltas(folds, means))))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with PdfPages(args.output_dir / "rq1_code.pdf", metadata={"Title": "AgenTag RQ1"}) as pdf:
        for name, fig in figures:
            fig.savefig(args.output_dir / f"{name}.png", dpi=args.dpi)
            fig.savefig(args.output_dir / f"{name}.pdf")
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Saved {len(figures)} figures and rq1_code.pdf in {args.output_dir}")


if __name__ == "__main__":
    main()
