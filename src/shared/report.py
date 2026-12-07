"""Output for people: log lines, pass/fail checks and the plot style.

    from shared.report import log, check, style_axes
"""
import time

# plot colours shared by the simulation studies' figures
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"


def log(msg):
    """Print one timestamped line, flushed at once so batch logs stay current."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check(name, ok, failed=None):
    """Print OK or FAIL for one check and return whether it passed.

    ok is a bool, or a function: then the check passes unless the function raises, and what it
    returns is printed after the name. A failed check's name is appended to the list `failed`."""
    detail = ""
    if callable(ok):
        try:
            out = ok()
            detail, ok = (f": {out}" if out else ""), True
        except Exception as e:  # a check reports every error instead of stopping
            detail, ok = f": {type(e).__name__}: {e}", False
    print(f"  {'OK  ' if ok else 'FAIL'}  {name}{detail}", flush=True)
    if not ok and failed is not None:
        failed.append(name)
    return bool(ok)


def style_axes(ax, title=None, *, labelsize=9.5, grid_lw=0.7):
    """The project's plot style: light surface, bold left title, x grid only, no box."""
    ax.set_facecolor(SURF)
    if title:
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.tick_params(colors=INK2, labelsize=labelsize, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="x", color=GRID, lw=grid_lw)
    ax.set_axisbelow(True)
