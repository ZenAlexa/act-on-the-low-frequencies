"""House style of the optional per-task figure: typography, the two-depth palette and a geometry gate.

Canvases are authored at ``SCALE`` times their printed size. A figure drawn at ``PAPER_WIDTH`` inches lands at
``\\textwidth``, so the ``*_PT`` constants are canvas points and each one halves on the page. ``save`` rejects text
that leaves the canvas or meets another text or a marker, then writes png and pdf at 300 dpi.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "figures"

SCALE = 2.0
PAPER_WIDTH = 5.50

INK = "#202020"
FRAME = "#4D4D4D"
GRID = "#CFCECE"
BACKGROUND = "#FFFFFF"
BLUE = "#005BAC"
GREEN = "#00561F"

BASE_PT = 16.3
TITLE_PT = 17.2
TICK_PT = 15.0
LEGEND_PT = 15.0
SPINE_LW = 1.2
GRID_LW = 0.9
DATA_LW = 2.4
MARKER_SIZE = 6.8


@dataclass(frozen=True)
class FigureStyle:
    """The rcParams a publication canvas is drawn under."""

    font_size: float = 16.3
    axes_linewidth: float = SPINE_LW
    use_tex: bool = False
    font_family: tuple[str, ...] = field(
        default=("Helvetica", "Arial", "DejaVu Sans", "sans-serif")
    )


def apply_publication_style(style: FigureStyle | None = None) -> None:
    """Install the house typography, the open spine box and the frameless legend."""
    style = style or FigureStyle()
    mpl.rcParams.update(
        {
            "font.family": list(style.font_family),
            "font.size": style.font_size,
            "text.usetex": style.use_tex,
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.titlesize": TITLE_PT,
            "axes.titleweight": "bold",
            "axes.labelsize": BASE_PT,
            "xtick.labelsize": TICK_PT,
            "ytick.labelsize": TICK_PT,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": FRAME,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": style.axes_linewidth,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": GRID_LW,
            "legend.frameon": False,
            "legend.fontsize": LEGEND_PT,
            "lines.linewidth": DATA_LW,
            "lines.markersize": MARKER_SIZE,
            "lines.scale_dashes": False,
            "figure.facecolor": BACKGROUND,
            "axes.facecolor": BACKGROUND,
            "savefig.facecolor": BACKGROUND,
            "svg.fonttype": "none",
            "hatch.linewidth": 0.8,
        }
    )


def configure() -> None:
    """The house style every generator in this directory opens with."""
    apply_publication_style()


def new_figure(size: tuple[float, float]) -> plt.Figure:
    """A canvas whose printed size is ``size`` inches, authored at ``SCALE`` times that."""
    return plt.figure(figsize=(size[0] * SCALE, size[1] * SCALE))


SAVE_FORMATS = ("png", "pdf")


def finalize_figure(
    fig: plt.Figure,
    out_path,
    formats=None,
    dpi: int = 300,
    close: bool = True,
    pad: float = 0.05,
    **kwargs,
) -> list[Path]:
    """Write the figure to every requested format and return the paths written."""
    target = Path(out_path)
    if not target.is_absolute():
        target = OUT / target
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix.lstrip(".")
    chosen = tuple(formats) if formats else ((suffix,) if suffix else SAVE_FORMATS)
    written = []
    for extension in chosen:
        path = target.with_suffix(f".{extension}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=pad, **kwargs)
        written.append(path)
    if close:
        plt.close(fig)
    return written


def _inside(inner, outer, slack: float) -> bool:
    return (
        inner.x0 >= outer.x0 - slack
        and inner.x1 <= outer.x1 + slack
        and inner.y0 >= outer.y0 - slack
        and inner.y1 <= outer.y1 + slack
    )


def _dormant_ticks(fig: plt.Figure) -> set[int]:
    """Tick labels whose location sits outside the drawn view interval."""
    dormant = set()
    for axis in fig.axes:
        for holder, limits in ((axis.xaxis, axis.get_xlim()), (axis.yaxis, axis.get_ylim())):
            low, high = sorted(limits)
            for tick, location in zip(
                holder.get_major_ticks(), holder.get_majorticklocs(), strict=False
            ):
                if not low - 1e-9 <= location <= high + 1e-9:
                    dormant.update({id(tick.label1), id(tick.label2)})
    return dormant


def _visible_texts(fig: plt.Figure) -> list[mpl.text.Text]:
    """Every text the page carries, minus empty strings and suppressed tick labels."""
    dormant = _dormant_ticks(fig)
    return [
        text
        for text in fig.findobj(mpl.text.Text)
        if text.get_visible() and text.get_text().strip() and id(text) not in dormant
    ]


def _legend_artists(fig: plt.Figure) -> set[int]:
    """The handles a legend draws, which carry no data position on the axes."""
    handles = set()
    for axis in fig.axes:
        legend = axis.get_legend()
        if legend is None:
            continue
        handles.update(id(artist) for artist in legend.legend_handles)
    for legend in fig.legends:
        handles.update(id(artist) for artist in legend.legend_handles)
    return handles


def _marker_boxes(fig: plt.Figure) -> list[tuple[str, mpl.transforms.Bbox]]:
    """The on-canvas box each plotted marker occupies, labelled by its series."""
    boxes = []
    legend_handles = _legend_artists(fig)
    for axis in fig.axes:
        for line in axis.get_lines():
            if line.get_marker() in (None, "None", "") or not line.get_visible():
                continue
            if id(line) in legend_handles:
                continue
            label = line.get_label()
            half = line.get_markersize() * fig.dpi / 144.0
            for x, y in np.atleast_2d(line.get_xydata()):
                if not np.isfinite(x) or not np.isfinite(y):
                    continue
                boxes.append((label, _square(axis.transData.transform((x, y)), half)))
        for collection in axis.collections:
            get_sizes = getattr(collection, "get_sizes", None)
            if get_sizes is None or not collection.get_visible():
                continue
            if id(collection) in legend_handles:
                continue
            sizes = get_sizes()
            half = np.sqrt(float(np.max(sizes))) * fig.dpi / 144.0 if len(sizes) else 0.0
            label = collection.get_label()
            for x, y in np.atleast_2d(collection.get_offsets()):
                if not np.isfinite(x) or not np.isfinite(y):
                    continue
                boxes.append((label, _square(axis.transData.transform((x, y)), half)))
    return boxes


def _square(pixel, half: float) -> mpl.transforms.Bbox:
    return mpl.transforms.Bbox.from_bounds(pixel[0] - half, pixel[1] - half, 2 * half, 2 * half)


def _collisions(fig: plt.Figure, renderer) -> list[str]:
    """Text boxes that meet another text box or a plotted marker."""
    boxes = [(text.get_text(), text.get_window_extent(renderer)) for text in _visible_texts(fig)]
    faults = []
    for index, (first_label, first_box) in enumerate(boxes):
        for second_label, second_box in boxes[index + 1 :]:
            overlap = first_box.intersection(first_box, second_box)
            if overlap is None or overlap.width < 1.0 or overlap.height < 1.0:
                continue
            faults.append(f"texts {first_label!r} and {second_label!r} overlap")
    for label, marker_box in _marker_boxes(fig):
        for text_label, text_box in boxes:
            if text_box.overlaps(marker_box):
                faults.append(f"text {text_label!r} covers a marker of {label!r}")
    return faults


def validate(fig: plt.Figure) -> None:
    """Reject text that leaves the canvas margin or meets another text or a plotted marker."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    millimetre = fig.dpi / 25.4
    canvas = fig.bbox
    margin = 1.0 * millimetre
    dormant = _dormant_ticks(fig)
    for text in fig.findobj(mpl.text.Text):
        if not text.get_visible() or not text.get_text().strip() or id(text) in dormant:
            continue
        box = text.get_window_extent(renderer)
        if not _inside(box, canvas, -margin):
            raise ValueError(f"text leaves the canvas margin: {text.get_text()!r}")
    faults = _collisions(fig, renderer)
    if faults:
        raise ValueError("; ".join(faults[:4]))


def save(fig: plt.Figure, name: str) -> None:
    """Pass the geometry gate, then publish the png and the pdf."""
    validate(fig)
    finalize_figure(fig, OUT / name, formats=list(SAVE_FORMATS), dpi=300, pad=0.02)
