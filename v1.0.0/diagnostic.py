# =====================================================================
#      DIAGNOSTIC (~200M): THE SPIKING MODEL AND ITS DENSE CONTROL
# =====================================================================
#
#  v2.4.0/diagnostic.py of the 94M version, for the two runs of this
#  repository: the spiking model of v2.3.0 at about 200M parameters and
#  its dense control, Softmax + GELU. The control is trained on the
#  recipe of the spiking model: the same 20,000 steps, learning rate
#  and data, so their difference at equal steps is the cost of the
#  spikes under the same schedule. Every version cited below is one of
#  the 94M version:
#      https://github.com/LRMTV94/FS-SSA-LM-100M
#  Both runs are read from results/history. Each is found by the name,
#  the seed and the number of steps stored in its history, whatever the
#  name of the file: two runs of the 94M version carry the same names,
#  on 10,000 steps.
#
#  Prints the best of the two runs, the spiking model against the dense
#  control at equal steps and over three windows, those of the 94M
#  version at the same fractions of the schedule, and writes next to
#  itself:
#    figures/validation.png  the validation loss of the two runs
#    figures/difference.png  the spiking model minus the dense control
#                            at equal steps, above the learning rate of
#                            the two runs
#  Every evaluation is a point; only the learning rate, a schedule and
#  not a measure, is a line.
# =====================================================================

import glob
import json
import math
import os
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
HISTORY = os.path.join(HERE, "results", "history")
FIGURES = os.path.join(HERE, "figures")

# (key, names the history may carry, label): the names before and after the rename of the files
RUNS = [
    ("dense", ("softmax + gelu 10k", "softmax + gelu 10k 200M"), "dense control, softmax + GELU"),
    ("spike", ("ssa K=3 +/- L g var alpha app data decay width sched spike head", "ssa K=3 +/- L g var alpha app data decay width sched spike head 200mil"), "spiking model, K=3, spiking output head"),
]
LABELS = {key: label for key, _, label in RUNS}

# the schedule of the model.py of this repository, for both runs
WARMUP, MAX_ITERS, LR, MIN_LR = 500, 20000, 1.0e-3, 1.0e-4

STEPS = (1000, 2500, 5000, 7500, 10000, 12500, 15000, 17500, 20000)
WINDOWS = ((3000, 6000), (8000, 12000), (16000, 20000))   # the windows of the 94M version, at the same fractions of the schedule
TAIL_FROM = 15000                                        # start of the gain to the best, three quarters of the schedule as 7,500 of 10,000
FIRST_STEP = 1000                                        # first evaluation drawn
TICKS = range(2000, MAX_ITERS + 1, 2000)

# surfaces and text of the figures
THEME = {"surface": "#ffffff", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#c3c2b7", "axis": "#c3c2b7", "frame": "#000000", "schedule": "#2a78d6"}

# (color, marker, filled) of each run, those of the 94M diagnostic: the dense control in the grey of the text,
# the spiking model in the magenta of v2.3
SERIES = {"dense": ("#52514e", "s", True), "spike": ("#e87ba4", "^", True)}


def lr_at(it, max_iters=MAX_ITERS):
    if it < WARMUP:
        return LR * (it + 1) / WARMUP
    r = min(1.0, max(0.0, (it - WARMUP) / max(1, max_iters - WARMUP)))
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1.0 + math.cos(math.pi * r))


def find(folder, names, seed=1, max_iters=MAX_ITERS):
    ''' Validation loss per evaluated step, best loss and best step of the history in folder whose name is
    one of names, whose seed is seed and whose schedule is max_iters steps long, or None '''
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        with open(path) as f:
            d = json.load(f)
        if isinstance(d, dict) and d.get("name") in names and d.get("seed", 1) == seed and d.get("max_iters", max_iters) == max_iters:
            return {e["iter"]: e["val"] for e in d["history"]}, d["best_val"], d["best_iter"]
    return None


def mean(values):
    return sum(values) / len(values)


# =====================================================================
#                                TABLES
# =====================================================================

def report(runs):

    # ----------------------------------------------------------------
    #        The best of each run, against the dense control
    # ----------------------------------------------------------------

    ref = runs["dense"]
    print("\n" + "=" * 92)
    print(" best of each run, against the dense control on 20,000 steps")
    print("=" * 92)
    for key, (vals, best, it) in runs.items():
        row = f" {LABELS[key]:<44} {best:.4f} at {it:>5}   ppl {math.exp(best):6.2f}"
        if key != "dense":
            row += f"   {best - ref[1]:+.4f} nats   {math.exp(best) - math.exp(ref[1]):+.2f} ppl"
        print(row)

    # ----------------------------------------------------------------
    #     The spiking model against the dense control at equal
    #       steps: the same steps, learning rate and data
    # ----------------------------------------------------------------

    d = ref[0]
    s = runs["spike"][0]
    print("\n" + "=" * 92)
    print(" the spiking model against the dense control: the same 20,000 steps, learning rate and data")
    print("=" * 92)
    print(f" {'step':>6} | {'learning rate':>13} | {'dense':>7} | {'spiking':>7} | {'spiking - dense':>15}")
    for it in STEPS:
        if it in d and it in s:
            print(f" {it:>6} | {lr_at(it):13.2e} | {d[it]:7.4f} | {s[it]:7.4f} | {s[it] - d[it]:+15.4f}")

    print("\n mean difference from the dense control at equal steps")
    common = sorted(set(s) & set(d))
    cells = []
    for lo, hi in WINDOWS:
        sel = [it for it in common if lo <= it <= hi]
        if sel:
            cells.append(f"{mean([s[it] - d[it] for it in sel]):+.4f} over {lo:>5} to {hi:>5}")
    print(f"   {LABELS['spike']:<44} " + "   ".join(cells))

    if TAIL_FROM in d:
        print(f"\n gain from step {TAIL_FROM} to the best of the run")
        print("   " + "   ".join(f"{key}: {runs[key][0][TAIL_FROM] - runs[key][1]:.4f} nats" for key in ("dense", "spike") if TAIL_FROM in runs[key][0]))


# =====================================================================
#                               FIGURES
# =====================================================================

def style(ax, frame=False):
    ax.set_facecolor(THEME["surface"])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(frame or side in ("left", "bottom"))
        ax.spines[side].set_color(THEME["frame"] if frame else THEME["axis"])
        ax.spines[side].set_linewidth(1)

    ax.tick_params(colors=THEME["muted"], labelcolor=THEME["muted"], length=0, pad=6)
    ax.grid(True, axis="both", color=THEME["grid"], linewidth=0.7, linestyle="--")
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v / 1000:g}K" if v else "0"))


def points(ax, xs, ys, key, size, label=None):
    color, marker, filled = SERIES[key]
    face = color if filled else THEME["surface"]
    edge = THEME["surface"] if filled else color
    ax.plot(xs, ys, linestyle="None", marker=marker, markersize=size, color=color, markerfacecolor=face, markeredgecolor=edge, markeredgewidth=0.8 if filled else 1.3, label=label)


def legend(ax, loc):
    ''' Legend in a black box with square corners '''
    leg = ax.legend(loc=loc, frameon=True, fancybox=False, framealpha=1.0, facecolor=THEME["surface"], edgecolor=THEME["frame"], fontsize=9, handletextpad=0.3, markerscale=1.2)
    leg.get_frame().set_linewidth(1)
    for text in leg.get_texts():
        text.set_color(THEME["ink2"])


def draw(out, runs):
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=160)
    fig.patch.set_facecolor(THEME["surface"])

    style(ax, frame=True)
    lo, hi = float("inf"), 0.0

    for key, (vals, best, it) in runs.items():
        xs = [i for i in sorted(vals) if i >= FIRST_STEP]
        ys = [vals[i] for i in xs]
        lo, hi = min(lo, min(ys)), max(hi, max(ys))
        points(ax, xs, ys, key, 5, f"{LABELS[key]}, best {math.exp(best):.2f}")

    ax.set_xlim(FIRST_STEP - 300, MAX_ITERS + 300)
    ax.set_xticks(TICKS)
    ax.set_ylim(math.floor((lo - 0.01) * 20) / 20, math.ceil(hi * 20) / 20)      # the lowest point clear of the frame
    ax.set_title("Validation loss, steps 1,000 to 20,000", loc="left", color=THEME["ink"], fontsize=11, pad=10)
    ax.set_ylabel("Validation loss (nats)", color=THEME["ink2"])
    ax.set_xlabel("Training step", color=THEME["ink2"])

    legend(ax, "upper right")
    fig.subplots_adjust(left=0.1, right=0.97, top=0.91, bottom=0.11)
    fig.savefig(out, facecolor=THEME["surface"])
    plt.close(fig)


def difference(out, runs):

    fig = plt.figure(figsize=(8.5, 5.4), dpi=160)
    fig.patch.set_facecolor(THEME["surface"])

    grid = fig.add_gridspec(2, 1, height_ratios=[2.2, 1], hspace=0.42)
    ax_diff = fig.add_subplot(grid[0])
    ax_lr = fig.add_subplot(grid[1], sharex=ax_diff)

    # ----------------------------------------------------------------
    #   Top: the spiking model minus the dense control, in nats; the
    #    floor of the axis goes below zero only if a point does
    # ----------------------------------------------------------------

    d = runs["dense"][0]
    s = runs["spike"][0]
    style(ax_diff, frame=True)
    ax_diff.axhline(0.0, color=THEME["grid"], linewidth=0.7, linestyle="--")
    common = [it for it in sorted(set(s) & set(d)) if it >= FIRST_STEP]
    ys = [s[it] - d[it] for it in common]
    points(ax_diff, common, ys, "spike", 6, LABELS["spike"])
    ax_diff.set_ylim(min(0.0, math.floor(min(ys) * 20) / 20), math.ceil(max(ys) * 20) / 20)
    ax_diff.set_title("Validation loss minus the dense control at equal steps: above zero, the spiking model is behind", loc="left", color=THEME["ink"], fontsize=11, pad=10)
    ax_diff.set_ylabel("Difference (nats)", color=THEME["ink2"])
    ax_diff.tick_params(labelbottom=False)
    legend(ax_diff, "upper right")

    # ----------------------------------------------------------------
    #    Bottom: the learning rate of the two runs, the same one,
    #    which the surrogate half-width of the spiking model follows
    # ----------------------------------------------------------------

    xs = list(range(FIRST_STEP, MAX_ITERS + 1, 50))
    style(ax_lr, frame=True)
    ax_lr.plot(xs, [lr_at(it) for it in xs], color=THEME["schedule"], linewidth=2, label="20,000 steps: the dense control and the spiking model")
    ax_lr.set_ylim(0.0, 1.1e-3)
    ax_lr.set_yticks([MIN_LR, 5.0e-4, LR])
    ax_lr.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.0e}".replace("e-0", "e-")))
    ax_lr.set_title("Learning rate, cosine after 500 warmup steps; the surrogate half-width of the spiking model follows it", loc="left", color=THEME["ink2"], fontsize=9, pad=6)
    ax_lr.set_xlim(FIRST_STEP - 300, MAX_ITERS + 300)
    ax_lr.set_xticks(TICKS)
    ax_lr.set_xlabel("Training step", color=THEME["ink2"])
    legend(ax_lr, "upper right")

    fig.subplots_adjust(left=0.1, right=0.97, top=0.92, bottom=0.1)
    fig.savefig(out, facecolor=THEME["surface"])
    plt.close(fig)


def main():

    # ----------------------------------------------------------------
    #                     Find the histories
    # ----------------------------------------------------------------

    runs = {}
    for key, names, label in RUNS:
        found = find(HISTORY, names)
        if not found:
            raise SystemExit(f"history of '{names[0]}' on {MAX_ITERS:,} steps not found in {os.path.normpath(HISTORY)}")
        runs[key] = found
    report(runs)

    os.makedirs(FIGURES, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        draw(os.path.join(FIGURES, "validation.png"), runs)
        difference(os.path.join(FIGURES, "difference.png"), runs)
    print(f"\nfigures written to {os.path.normpath(FIGURES)}")


if __name__ == "__main__":
    main()
