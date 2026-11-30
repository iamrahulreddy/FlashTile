"""Plot style for every figure."""

from __future__ import annotations

SURFACE, INK, INK_2, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#cfcec9"
# point sizes for a 13 inch wide figure shown at page width
WIDTH = 13
HEAD, SUB, TITLE, TICK, LABEL, NOTE = 19, 12, 13.5, 11, 11.5, 11
FONT = "Inter"

COLORS = {
    "naive": "#e34948",
    "flashtile-triton": "#2a78d6",
    "flashtile-tiled": "#1d5aa3",
    "flashtile-atomic": "#7eade5",
    "sdpa-flash": "#eb6834",
    "sdpa-cudnn": "#1baf7a",
    "sdpa-efficient": "#6250d6",
    "eager": "#e34948",
    "sdpa": "#8a8883",
    "flashtile": "#2a78d6",
    "fp32-eager": "#BDC3C7",
}
LABELS = {
    "naive": "Naive (PyTorch math, O(N²))",
    "flashtile-triton": "FlashTile (Triton)",
    "flashtile-tiled": "FlashTile (tiled PyTorch)",
    "flashtile-atomic": "FlashTile (Triton, atomic-dQ backward)",
    "sdpa-flash": "PyTorch SDPA flash",
    "sdpa-cudnn": "PyTorch SDPA cuDNN",
    "sdpa-efficient": "PyTorch SDPA mem-efficient",
    "eager": "HF eager (naive)",
    "sdpa": "HF SDPA (PyTorch)",
    "flashtile": "FlashTile",
}
MARKERS = ["o", "s", "^", "d", "v", "P"]


def plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot
    from matplotlib import font_manager

    # Inter if installed (the Modal images have it), else matplotlib's default font
    if any(f.name == FONT for f in font_manager.fontManager.ttflist):
        pyplot.rcParams["font.family"] = FONT
    return pyplot


def log_ticks(ax, axis="y"):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    target.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    target.set_minor_locator(NullLocator())


def text_width(text, size):
    return len(text) * 0.56 * size / 72


def _line(size):
    return size / 72 * 1.3


# returns the figure, its axes and where legend_row goes
def canvas(pyplot, ncols, headline, subtitle, legend=False, right_in=0.3, gap_in=1.0, panel_h=4.3,
           widths=None):
    sub_h = (subtitle.count("\n") + 1) * _line(SUB)
    head_h = 0.25 + _line(HEAD) + 0.08 + sub_h + (0.18 + _line(LABEL) if legend else 0)
    title_h = _line(TITLE) + 0.2
    bottom = _line(TICK) + _line(LABEL) + 0.45
    height = head_h + 0.25 + title_h + panel_h + bottom
    left = 1.0
    panel_w = (WIDTH - left - right_in - (ncols - 1) * gap_in) / ncols
    fig = pyplot.figure(figsize=(WIDTH, height), facecolor=SURFACE)
    grid = fig.add_gridspec(1, ncols, left=left / WIDTH, right=1 - right_in / WIDTH,
                            top=1 - (head_h + 0.25 + title_h) / height, bottom=bottom / height,
                            wspace=gap_in / panel_w, width_ratios=widths)
    axes = [fig.add_subplot(grid[0, c]) for c in range(ncols)]
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(length=0, colors=INK_2, labelsize=TICK, pad=7)
        for label in (ax.xaxis.label, ax.yaxis.label):
            label.set_color(INK_2)
            label.set_fontsize(LABEL)
    x = 0.2 / WIDTH
    fig.text(x, 1 - 0.25 / height, headline, fontsize=HEAD, color=INK, weight="semibold", va="top")
    fig.text(x, 1 - (0.25 + _line(HEAD) + 0.08) / height, subtitle, fontsize=SUB, color=INK_2,
             va="top", linespacing=1.35)
    return fig, axes, (x, 1 - (0.25 + _line(HEAD) + 0.08 + sub_h + 0.18) / height)


def panel_title(ax, text):
    ax.set_title(text, loc="left", fontsize=TITLE, color=INK, weight="semibold", pad=12)


def end_labels(ax, items, gap_pt=15):
    # nudges the labels apart where they would overlap
    to_pt = 72 / ax.figure.dpi
    top = ax.transAxes.transform((0, 1))[1] * to_pt
    items = sorted(items, key=lambda t: t[1])
    spots = []
    for x, y, _ in items:
        here = ax.transData.transform((x, y))[1] * to_pt
        spots.append((here, max(here, spots[-1][1] + gap_pt) if spots else here))
    shift = max(0, spots[-1][1] - top) if spots else 0
    for (x, y, text), (here, spot) in zip(items, spots):
        ax.annotate(text, (x, y), xytext=(10, spot - shift - here), textcoords="offset points",
                    va="center", color=INK, fontsize=NOTE, annotation_clip=False)


def legend_row(fig, at, handles, labels):
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=at, ncol=len(handles),
               frameon=False, fontsize=LABEL, labelcolor=INK, handlelength=1.8, columnspacing=2.0,
               borderaxespad=0, borderpad=0)


def save(fig, path, dpi=170):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.25, facecolor=SURFACE)
