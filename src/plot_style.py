"""One look for every chart in the project: colours, text sizes and axis style.

Colours
-------
  SERIES      categorical colours in a fixed order: the first series is always
              blue, the second orange, and so on. A series keeps its colour in
              every chart.
  SEQUENTIAL  five steps of one blue, light (little) to dark (much), for
              heatmaps and other "how much" colouring.
  diverging() red (negative) through grey (zero) to blue (positive), for
              correlations and other signed values.
  INK / INK_2 primary and secondary text; text never takes a series colour.
  GRID, BAND, NO_DATA  recessive greys for grid lines, shaded periods and
              cells without data.

The categorical order was checked for colour-blind separation of neighbours,
so charts stay readable without relying on colour alone (labels are added
where series meet).
"""
from __future__ import annotations

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE = SERIES[0], SERIES[1]
SEQUENTIAL = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

INK, INK_2 = "#191919", "#666666"
GRID = "#e5e5e5"
BAND, BAND_DARK, BAND_LIGHT = "#f2f2f2", "#c8c8c8", "#ececec"
NO_DATA = "#efefef"

NEGATIVE, ZERO, POSITIVE = "#ec4647", NO_DATA, "#1b64be"

TITLE_SIZE, LABEL_SIZE, TICK_SIZE = 11, 9, 8
DPI = 150


def diverging():
    """Colour map for signed values: red below zero, grey at zero, blue above."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("diverging", [NEGATIVE, ZERO, POSITIVE])


def style_axes(ax, grid: str | None = "y") -> None:
    """Remove the top and right frame, soften ticks, add a light grid behind the data."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=TICK_SIZE, colors=INK_2, length=0)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def bare_axes(ax) -> None:
    """No frame at all, for heatmaps and calendars."""
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(labelsize=TICK_SIZE, colors=INK_2, length=0)


def title(ax, text: str, size: int = TITLE_SIZE, **kwargs) -> None:
    ax.set_title(text, loc="left", fontsize=size, color=INK, **kwargs)
