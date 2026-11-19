"""
Cash transfers from the advanced (rich) to the developing (poor) country, in the
baseline economy of simulate_outcomes.py (one good, no satiation).

Each scenario is solved once, with no policy, at the empirical poor / rich
population POP_RATIO (rich population one, so poor-country GNI is a country
total). Transfers leave production unchanged (homothetic preferences), so every
payout is added to that run: poor consumption is GNI_P + T and rich consumption
GNI_R - T.

Endowments (what the transfer is a share of, every year):
  transfer  Broad endowment: a share of rich GNI.
  own       AI industry endowment: a share of AI output p_AI S (equivalently,
            that share of the compute stock given at t=0).

Size figure (policy_transfers_combined_common): (a) broad and (b) AI industry
endowment, each rows sigma, columns growth. x is the transfer share, y the median
C_YEARS / C_0 of the developing (orange, dashed) and advanced (blue) economies,
with C_0 the no-policy year-0 level, so the transfer's static gain is included.
Shaded where the developing economy grows less. The share at which the two median
lines meet is marked and labelled, with the 95% range across draws of the
per-draw break-even share s*, at which both economies' consumption grows by the
same factor:

    (P_YEARS + s* B_YEARS) / P_0 = (R_YEARS - s* B_YEARS) / R_0
    s* = (R_YEARS/R_0 - P_YEARS/P_0) / (B_YEARS/P_0 + B_YEARS/R_0)

with P, R the poor and rich country GNI totals and B rich GNI (broad endowment)
or AI output p_AI S (AI industry endowment).

Levels figure (policy_targeting_levels_subs_explosive_common_share0point5): who a
broad-endowment transfer of SHARE of rich GNI reaches, under substitutes and
explosive growth. One panel per payout:
  none       no transfer
  universal  equal amount to every poor-country resident
  target_S   split equally among H_S workers only
  target_L   split equally among H_L workers only
The total paid is the same in each. One row per labor type; consumption per
worker, c_j = w_j + payout_j, is in units of the same draw's year-0 low-skilled
wage w_L,0, so the figure shows where each type starts as well as how it moves:
an arrow from a tick at the year-0 wage to year-YEARS consumption (dashed lines
mark the year-0 levels across panels), on a band for its 95% range across draws.
The x-axis spans the arrows only, up to about BREAK x the largest year-0 level
(so one arrow, e.g. a payout targeted to a small type, does not squeeze the
others): an arrow running past it is cut, with a "//" break before its head and
its value printed; a band running past it ends in a chevron, with its limit
printed below.

Outputs: output/figures/policy_transfers_combined_common.{pdf,png},
output/figures/policy_targeting_levels_subs_explosive_common_share0point5.{pdf,png},
output/summaries/policy_transfers_summary.txt.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

import simulate_outcomes as so
from simulate_outcomes import (SIGMAS, SCENARIOS, YEARS, OUT, BLUE, ORANGE, PURPLE, PURPLES,
                               SKILL, INK, MUTED)

# developing / advanced population: PWT 11.0, 2023, advanced = GDP per capita (cgdpe/pop)
# at or above $20,000, just below China's (pwt_country_sizes.py)
POP_RATIO = 1.43
# endowments: kind -> panel title
CASH = {"transfer": "Broad endowment", "own": "AI industry endowment"}
X_UNITS = {"transfer": "% of advanced-economy GDP", "own": "% of AI output"}
CASH_SHARES = (0.005, 0.01, 0.05)   # transfer sizes reported in the summary

# levels figure
SHARE = 0.005           # broad-endowment transfer, share of rich GNI each year
LEVELS_SCEN = ("subs", "explosive")
LEVELS_FIG = "policy_targeting_levels_subs_explosive_common_share0point5"
# The arrows show one illustrative draw: one in which S workers lose substantially
# (near the 3rd percentile of S-wage growth) while advanced-economy growth, and so
# the size of the transfer, is close to the median. Its percentiles are printed in
# the summary. Index into so.draw_parameters.
LEVELS_DRAW = 640
# payout -> (panel title, color, index of the targeted type in so.TYPES or None)
PAYOUTS = {"none": ("No policy", ORANGE, None),
           "universal": ("Universal transfer", PURPLE, None),
           "target_L": ("Targeted to $L$", PURPLES[2], 2),
           "target_S": ("Targeted to $S$", PURPLES[0], 1)}
LEVEL_PAYOUTS = ("none", "universal", "target_S", "target_L")   # panels, left to right
# rows top to bottom, type -> (row label, index in so.TYPES, color as in so.wage_figure)
LEVEL_TYPES = {"H_S": ("$S$ workers\n(AI-substitutable)", 1, SKILL[1]),
               "H_C": ("$C$ workers\n(AI-complementary)", 0, SKILL[0]),
               "H_L": ("$L$ workers\n(low-skilled)", 2, SKILL[2])}
CHEVRON = Path([(-0.5, 1), (0.5, 0), (-0.5, -1)])  # open ">", end of a cut band
CHEVRON_L = Path([(0.5, 1), (-0.5, 0), (0.5, -1)])  # open "<", its lower end
SLASH = Path([(-0.4, -1), (0.4, 1)])                # "/", the break of a cut arrow
LABEL_BOX = dict(boxstyle="square,pad=0.15", fc="white", ec="none")  # lines pass behind
BREAK = 2               # x-axis ends near 1.6 BREAK x the largest year-0 level

# size figure: transfer shares drawn, and searched for the meeting point
COMBINED_FIG = "policy_transfers_combined_common"
COMBINED_SIZES = np.linspace(0, 0.45, 901)
MEET_SIZES = np.linspace(0, 1, 20001)
COMBINED_TICKS = (0, 10, 20, 30, 40)
COMBINED_SIZE = (7.5, 6.9)       # 6in x 5.5in at a 6in text width
COMBINED_RATIOS = (1, 1)         # heights of panels (a), (b)
SHORT_SIGMA = {s: lab.split()[0] for s, (lab, _) in SIGMAS.items()}  # "Substitutes", ...


# -------------------------------------------------------------- simulate ---

def payouts(T, N):
    """payout -> (n, 3) transfer per worker of each type, given the payout T per poor
    resident (n,) and the type shares N (n, 3)."""
    out = {}
    for key, (_, _, j) in PAYOUTS.items():
        add = np.zeros_like(N)
        if key == "universal":
            add[:] = T[:, None]
        elif j is not None:
            add[:, j] = T / N[:, j]
        out[key] = add
    return out


def run():
    """lev: "start" and each payout, (n_ok, 3) consumption per worker in units of
    w_L,0 (start: year 0, no policy; payouts: year YEARS), for LEVELS_SCEN.
    size[(sigma, growth)][kind]: P_0, P_YEARS, R_0, R_YEARS and payout base B_YEARS,
    (n_ok,) each. ids[(sigma, growth)]: (n_ok,) draw index of each row."""
    draws = so.draw_parameters(so.N_DRAWS, np.random.default_rng(so.SEED))
    N = np.exp(so.endowments(draws["share_C"])["P"])           # (n, 3), sums to one
    lev, size, ids = None, {}, {}
    for skey, (_, sigma) in SIGMAS.items():
        for gkey, (_, g) in SCENARIOS.items():
            print(f"solving sigma={sigma}, growth={g} ...", flush=True)
            b = so.simulate(sigma, g, draws, pop_ratio=POP_RATIO)
            ok = b["ok"]
            ids[(skey, gkey)] = np.flatnonzero(ok)
            P, R = np.exp(b["lnGNI_P"][ok]), np.exp(b["lnGNI_R"][ok])
            if (skey, gkey) == LEVELS_SCEN:
                w = np.exp(b["lnwP"][ok])                       # (n_ok, YEARS+1, 3)
                wL0 = w[:, 0, 2:3]
                T = SHARE * R[:, -1] / POP_RATIO                # per poor resident
                lev = {"start": w[:, 0] / wL0,
                       **{key: (w[:, -1] + add) / wL0
                          for key, add in payouts(T, N[ok]).items()}}
            base = {"transfer": R, "own": np.exp(b["lnp"] + b["lnS"])[ok]}
            size[(skey, gkey)] = {kind: dict(P0=P[:, 0], P=P[:, -1], R0=R[:, 0], R=R[:, -1],
                                             B=base[kind][:, -1]) for kind in CASH}
    return lev, size, ids


def curves(d, s):
    """Median C_YEARS / C_0 of (developing, advanced) at each transfer share in s."""
    dev = (d["P"][:, None] + s * d["B"][:, None]) / d["P0"][:, None]
    adv = (d["R"][:, None] - s * d["B"][:, None]) / d["R0"][:, None]
    return np.median(dev, 0), np.median(adv, 0)


def meet(d):
    """Share at which the median lines meet (linear between grid points), or nan."""
    dev, adv = curves(d, MEET_SIZES)
    k = np.argmax(dev >= adv)
    if dev[k] < adv[k]:
        return np.nan
    if k == 0:
        return 0.0
    gap0, gap1 = adv[k - 1] - dev[k - 1], adv[k] - dev[k]
    return MEET_SIZES[k - 1] + (MEET_SIZES[k] - MEET_SIZES[k - 1]) * gap0 / (gap0 - gap1)


def breakeven(d):
    """s* per draw; see docstring."""
    return (d["R"] / d["R0"] - d["P"] / d["P0"]) / (d["B"] / d["P0"] + d["B"] / d["R0"])


# --------------------------------------------------------- levels figure ---

def _num(v):
    return f"{v:.1f}" if v < 10 else f"{v:.0f}"


def _pct(s):
    return f"{100 * s:.1f}%" if s < 0.1 else f"{100 * s:.0f}%"


def _arrow(a, b, col, ax=None):
    """Arrow from (x, y) a to b, head at b."""
    p = FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=col, lw=1.5,
                        shrinkA=0, shrinkB=0, zorder=4)
    if ax is not None:
        ax.add_patch(p)
    return p


def _broken_arrow(ax, a, b, y, col, g):
    """Arrow from x = a to the cut b, broken by "//" before its head; g > 1 sets the gap
    (a factor, the x-axis being log)."""
    m = a * (b / a) ** 0.45                      # middle of the break
    ax.plot([a, m / g], [y, y], color=col, lw=1.5, solid_capstyle="butt", zorder=4)
    _arrow((m * g, y), (b, y), col, ax)
    ax.plot([m / g, m * g], [y, y], marker=SLASH, ms=8, mew=1.2, mec=col, ls="", zorder=5)


def _arrow_handle(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    return _arrow((-xdescent, height / 2 - ydescent), (width - xdescent, height / 2 - ydescent),
                  MUTED)


def _hs_growth(out):
    j = LEVEL_TYPES["H_S"][1]
    return out["none"][:, j] / out["start"][:, j]


def levels_row(ids):
    """Row of LEVELS_DRAW among the solved draws."""
    k = np.flatnonzero(ids == LEVELS_DRAW)
    assert k.size, f"draw {LEVELS_DRAW} not solved"
    return k[0]


def pct_rank(x, k):
    """Percentile of row k of x among all rows."""
    return 100 * np.sum(x < x[k]) / (len(x) - 1)


def figure_levels(out, k):
    start = out["start"][k]
    pct = {key: np.percentile(v, [2.5, 97.5], axis=0) for key, v in out.items()
           if key != "start"}                    # payout -> (lo, hi) x type, across draws
    # x range: the arrows only, up to BREAK x the largest year-0 level; arrows beyond it
    # are cut with a break and their value, band ends with a chevron and a label
    ends = np.concatenate([start, *(out[key][k] for key in pct)])
    lo, hi = ends.min() / 1.6, min(ends.max(), BREAK * start.max()) * 1.6
    if ends.max() > hi / 1.15:                   # a cut arrow keeps a quarter of the width
        hi = max(hi, (1.15 * start.max()) ** (4 / 3) * lo ** (-1 / 3))
    cuts = (lo * 1.15, hi / 1.15)                # band ends, chevrons and labels at cuts
    gap = (hi / lo) ** 0.03                      # of a broken arrow
    refs = []                                    # year-0 levels, near-equal ones once,
    for v in (start[LEVEL_TYPES["H_S"][1]], *np.sort(start)):    # at H_S's if near it
        if all(abs(np.log(v / r)) > np.log(1.05) for r in refs):
            refs.append(v)
    ypos = -np.arange(len(LEVEL_TYPES), dtype=float)
    fig, axes = plt.subplots(1, len(LEVEL_PAYOUTS), figsize=(7.5, 3.2), sharex=True,
                             sharey=True)
    any_broken = False
    ticks = 10.0 ** np.arange(-3, 5)
    if np.log10(hi / lo) < 2.5:                  # narrow panels: 1-3-10 only on short ranges
        ticks = np.sort(np.r_[ticks, 3 * ticks])
    ticks = [t for t in ticks if lo <= t <= hi]
    for ax, key in zip(axes, LEVEL_PAYOUTS):
        lab = PAYOUTS[key][0]
        for v in refs:
            ax.axvline(v, color=MUTED, lw=0.7, ls=(0, (3, 3)), alpha=0.6, zorder=1)
            if all(abs(np.log(v / t)) > np.log(1.05) for t in ticks):   # value, if no tick
                ax.annotate(_num(v), (v, 1), xycoords=("data", "axes fraction"),
                            xytext=(0, -1), textcoords="offset points", ha="center", va="top",
                            color=MUTED, fontsize=7, bbox=LABEL_BOX, zorder=6)
        for y, (_, j, col) in zip(ypos, LEVEL_TYPES.values()):
            blo, bhi = pct[key][:, j]
            end = out[key][k, j]
            broken = end > cuts[1]
            ax.plot([max(blo, cuts[0]), min(bhi, cuts[1])], [y, y], color=col, lw=7, alpha=0.2,
                    solid_capstyle="butt")
            for v, c, side, mark, word, ha in ((blo, cuts[0], -1, CHEVRON_L, "from", "left"),
                                               (bhi, cuts[1], 1, CHEVRON, "to", "right")):
                if side * (v - c) > 0:
                    if not (broken and side > 0):        # else the arrow head sits there
                        ax.plot(c, y, marker=mark, ms=7, mfc="none", mec=col, mew=1.2,
                                alpha=0.7)
                    ax.annotate(f"{word} {_num(v)}", (c, y), xytext=(0, -8),
                                textcoords="offset points", ha=ha, va="top", color=col,
                                fontsize=7, bbox=LABEL_BOX, zorder=6)
            ax.plot(start[j], y, "|", ms=11, mew=1.5, color=INK, zorder=3)
            if broken:
                _broken_arrow(ax, start[j], cuts[1], y, col, gap)
                end = cuts[1]
                any_broken = True
            else:
                _arrow((start[j], y), (end, y), col, ax)
            ax.annotate(_num(out[key][k, j]), (end, y), xytext=(0, 7), textcoords="offset points",
                        ha="center", va="bottom", color=col, fontsize=8, fontweight="bold",
                        bbox=LABEL_BOX, zorder=6)
        ax.set_xscale("log")
        ax.set_title(lab, color=INK)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_xlim(lo, hi)
    axes[0].xaxis.set_major_locator(FixedLocator(ticks))
    axes[0].xaxis.set_major_formatter(FuncFormatter(so._logfmt))
    axes[0].xaxis.set_minor_locator(NullLocator())
    axes[0].set_yticks(ypos, [lab for lab, _, _ in LEVEL_TYPES.values()])
    axes[0].set_ylim(ypos[-1] - 0.5, ypos[0] + 0.6)
    for t, (_, j, col) in zip(axes[0].get_yticklabels(), LEVEL_TYPES.values()):
        t.set_color(col)
    leg = 0.3 / fig.get_figheight()              # legend height, figure fraction
    arrow = _arrow((0, 0), (1, 0), MUTED)
    handles = [plt.Line2D([], [], color=INK, marker="|", ms=11, mew=1.5, ls=""),
               arrow,
               plt.Line2D([], [], color=MUTED, lw=7, alpha=0.2),
               plt.Line2D([], [], color=MUTED, marker=CHEVRON, ms=7, mfc="none", mew=1.2, ls="")]
    labels = ["Year 0, no policy", f"Year {YEARS}", f"Year {YEARS}, 95% range",
              "Range continues"]
    if any_broken:
        handles.append(plt.Line2D([], [], color=MUTED, lw=1.5, marker=SLASH, ms=8, mew=1.2))
        labels.append("Arrow cut")
    fig.legend(handles, labels,
               handler_map={arrow: HandlerPatch(patch_func=_arrow_handle)},
               loc="lower center", ncol=len(handles), frameon=False, fontsize=9,
               columnspacing=1.5)
    fig.supxlabel("Consumption per worker (year-0 low-skilled wage = 1)",
                  fontsize=10, color=INK, y=leg + 0.01)
    fig.tight_layout(rect=(0, leg, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(so.fig_path(LEVELS_FIG, ext))
    plt.close(fig)


# ----------------------------------------------------------- size figure ---

def _size_panel(ax, d):
    """Median C_YEARS / C_0 of both economies against the transfer share, the meeting
    point labelled with the 95% range across draws of the break-even share s*."""
    sizes, note = COMBINED_SIZES, MUTED
    x = 100 * sizes
    dev, adv = curves(d, sizes)
    ax.fill_between(x, dev, adv, where=dev < adv, interpolate=True, color=ORANGE,
                    alpha=0.08, lw=0)
    top = adv[-1] >= dev[-1]
    for y, col, ls, up in ((adv, BLUE, "-", top), (dev, ORANGE, "--", not top)):
        ax.plot(x, y, color=col, ls=ls, lw=2)
        ax.annotate(f"{y[-1]:.2f}", (x[-1], y[-1]), xytext=(0, 7 if up else -7),
                    textcoords="offset points", ha="center",
                    va="bottom" if up else "top", color=col, fontsize=8,
                    fontweight="bold")
    m = meet(d)
    if m <= sizes[-1]:
        ym = np.interp(100 * m, x, adv)
        ax.plot(100 * m, ym, "o", ms=5, color="white", mec=INK, mew=1, zorder=4)
        right = m > 0.6 * sizes[-1]              # near the right edge: label to the left
        dx, ha = (-5, "right") if right else (5, "left")
        box = dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85)
        ax.annotate(_pct(m), (100 * m, ym), xytext=(dx, -7),
                    textcoords="offset points", ha=ha, va="top", color=note,
                    fontsize=8, bbox=box, zorder=5)
        lo, hi = np.percentile(breakeven(d), [2.5, 97.5])
        ax.annotate(f"95%: {_pct(lo)}–{_pct(hi)}", (100 * m, ym), xytext=(dx, -18),
                    textcoords="offset points", ha=ha, va="top", color=note,
                    fontsize=7, bbox=box, zorder=5)
    else:
        xm = 0.5 * x[-1]
        ax.annotate("lines meet at " + (_pct(m) if np.isfinite(m) else "> 100%"),
                    (xm, 0.5 * (np.interp(xm, x, dev) + np.interp(xm, x, adv))),
                    ha="center", va="center", color=note, fontsize=8)
    ax.set_xlim(-0.03 * x[-1], 1.06 * x[-1])
    ax.xaxis.set_major_locator(FixedLocator([0, 0.5, 1, 2, 3, 4, 5]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _row_ylims(size, kind):
    """Per growth, y-limits covering every sigma for endowment kind, padded (5%, then 6%
    for the end labels)."""
    out = {}
    for g in SCENARIOS:
        y = np.concatenate([np.concatenate(curves(size[(s, g)][kind], COMBINED_SIZES))
                            for s in SIGMAS])
        lo, hi = y.min(), y.max()
        lo, hi = lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)
        out[g] = (lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))
    return out


def figure_combined(size):
    """(a) broad and (b) AI industry endowment, each rows sigma, columns growth, as in
    the other 2x2 figures (y shared within a growth column within each block)."""
    fig = plt.figure(figsize=COMBINED_SIZE, layout="constrained")
    fig.get_layout_engine().set(h_pad=0.03, hspace=0.02)   # space between rows
    subs = fig.subfigures(len(CASH), 1, height_ratios=COMBINED_RATIOS, hspace=0.035)
    letters = iter("ab")
    for sf, kind in zip(subs, CASH):
        ylims = _row_ylims(size, kind)           # own y-axes per endowment
        axes = sf.subplots(len(SIGMAS), len(SCENARIOS), sharex=True, sharey="col")
        for row, s in zip(axes, SIGMAS):
            for ax, g in zip(row, SCENARIOS):
                _size_panel(ax, size[(s, g)][kind])
                ax.xaxis.set_major_locator(FixedLocator(COMBINED_TICKS))
                ax.grid(axis="x", visible=False)
            row[-1].annotate(SHORT_SIGMA[s], (1.02, 0.5), xycoords="axes fraction",
                             rotation=270, ha="left", va="center", color=INK, fontsize=9,
                             annotation_clip=False)
        for ax, g in zip(axes[0], SCENARIOS):
            ax.set_title(SCENARIOS[g][0], color=INK)
            lo, hi = ylims[g]                    # extra room for the end labels,
            pad = 0.05 * (hi - lo)               # as these rows are shorter
            ax.set_ylim(lo - 5 * pad, hi + pad)  # and below for the meeting-point labels
            ax.yaxis.set_major_locator(MaxNLocator(4))
        sf.supxlabel(f"Annual transfer ({X_UNITS[kind]})", fontsize=10, color=INK)
        sf.supylabel(f"Rel. Consumption Growth at $t={YEARS}$", fontsize=10, color=INK)
        sf.suptitle(f"({next(letters)}) {CASH[kind]}", x=0.0, ha="left", fontsize=11,
                    fontweight="bold", color=INK)
    fig.legend([plt.Line2D([], [], color=ORANGE, ls="--", lw=2),
                plt.Line2D([], [], color=BLUE, lw=2),
                plt.Rectangle((0, 0), 1, 1, color=ORANGE, alpha=0.08, lw=0)],
               ["Developing", "Advanced", "Divergence"], loc="outside lower center",
               ncol=3, frameon=False, fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(so.fig_path(COMBINED_FIG, ext))
    plt.close(fig)


# --------------------------------------------------------------- summary ---

def summarize(lev, size, ids):
    q = lambda x: f"{np.median(x):9.3f}  {np.round(np.percentile(x, [2.5, 97.5]), 3)}"
    skey, gkey = LEVELS_SCEN
    k = levels_row(ids[LEVELS_SCEN])
    d = size[LEVELS_SCEN]["transfer"]
    gR, gap = d["R"] / d["R0"], d["R"] / d["P"]
    lines = [f"Levels figure: sigma={skey}, growth={gkey}; consumption per worker in units of "
             "the year-0 low-skilled wage: median [2.5%, 97.5%]",
             f"start = year 0, no policy; payouts = year {YEARS}, transfer {100 * SHARE:g}% "
             f"of rich GNI; poor / rich population {POP_RATIO:g}", ""]
    for t, (_, j, _) in LEVEL_TYPES.items():
        lines += [f"   {t}  {key:10s} {q(v[:, j])}" for key, v in lev.items()]
    lines += [f"   figure arrows: draw {LEVELS_DRAW}",
              f"      H_S wage, year {YEARS} / year 0: {_hs_growth(lev)[k]:.3f}"
              f" (percentile {pct_rank(_hs_growth(lev), k):.1f})",
              f"      advanced GNI, year {YEARS} / year 0: {gR[k]:.2f}"
              f" (percentile {pct_rank(gR, k):.1f}; median {np.median(gR):.2f})",
              f"      income gap, year {YEARS}: {gap[k]:.1f} (median {np.median(gap):.1f})"]
    lines += [f"      {key:10s} " + "  ".join(f"{t} {v[k, j]:7.3f}"
                                          for t, (_, j, _) in LEVEL_TYPES.items())
              for key, v in lev.items()]
    lines += ["", f"Median C_{YEARS} / C_0 by transfer size (developing, advanced); share at "
              "which the median lines meet; break-even share s* per draw: median [2.5%, 97.5%], "
              "share of draws with s* <= 5%", ""]
    for sg, dd in size.items():
        lines.append(f"== sigma={sg[0]}, growth={sg[1]}:  {len(ids[sg])} draws solved")
        for kind, lab in CASH.items():
            dev, adv = curves(dd[kind], np.array((0, *CASH_SHARES)))
            s = breakeven(dd[kind])
            lines += [f"   {lab}",
                      "      " + "  ".join(f"{100 * c:g}%: {a:.3f}, {b:.3f}"
                                           for c, a, b in zip((0, *CASH_SHARES), dev, adv)),
                      f"      lines meet at {100 * meet(dd[kind]):.2f}%",
                      f"      s* (%) {q(100 * s)}   s* <= 5%: {np.mean(s <= 0.05):.2f}"]
    return "\n".join(lines)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    lev, size, ids = run()
    figure_levels(lev, levels_row(ids[LEVELS_SCEN]))
    figure_combined(size)
    text = summarize(lev, size, ids)
    print(text)
    with open(os.path.join(OUT, "policy_transfers_summary.txt"), "w") as fh:
        fh.write(text + "\n")
