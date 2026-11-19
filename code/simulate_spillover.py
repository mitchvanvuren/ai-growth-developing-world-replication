"""
Productivity spillovers from AI: the baseline exercise (simulate_outcomes.py,
no satiation) with TFP that grows with AI productivity.

    Z_R,t+1 / Z_R,t = (Z_AI,t+1 / Z_AI,t)^kappa_g
    Z_P,t+1 / Z_P,t = G_t+1^(kappa_d ln(Z_AI,t+1 / Z_AI,t)),   G_t = Z_R,t / Z_P,t

Z_AI is world AI supply S_t, which grows at the scenario rate g, so with
x = ln(1+g) the TFP gap follows

    ln G_t+1 = (ln G_t + kappa_g x) / (1 + kappa_d x)  ->  kappa_g / kappa_d.

G is the whole TFP gap, G_0 = A_RATIO[sigma], so diffusion can close all of it.

The figure compares the two channels one at a time and together, each fixed
(not drawn) at a headline rate under explosive growth:
  kappa_g: kappa_g x = RATE_G, AI adds RATE_G to frontier ln TFP growth per
           year; with kappa_d = 0 the poor country's TFP stays put.
  kappa_d: kappa_d x / (1 + kappa_d x) = RATE_D, the share of the ln TFP gap
           closed per year with the frontier fixed (as for the diffusion
           policy in simulate_policy.py).
Under modest growth the same kappas give smaller rates, since both channels run
through AI progress. All other parameters are the baseline draws.

The figure uses the year-25 layout of policy_year25_common (simulate_policy.py):
each panel (sigma x growth scenario) has one x-position per case -- baseline
(kappa_g = kappa_d = 0), each channel alone, and both together -- with
rich (blue) and poor (orange) GDP in year 25 relative to year 0. The dot is the
baseline's representative draw, the bar the 2.5-97.5 percentile range over
solved draws, and a stub of the representative path (years 20-25) leads into
each dot.

Simulation results are cached in output/cache/spillover_cache.npz; run with
--replot to redraw from the cache without re-solving.

Outputs: output/figures/outcome_income_spillover.{pdf,png} and
output/summaries/outcome_summary_spillover.txt.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import simulate_outcomes as so
from simulate_outcomes import (SIGMAS, SCENARIOS, YEARS, OUT, CACHE_DIR, SEED, N_DRAWS, BLUE,
                               ORANGE, INK, MUTED, set_log)

EXPLOSIVE = np.log(1 + SCENARIOS["explosive"][1])   # kappas are stated at the explosive rate
RATE_G = 0.01                  # AI addition to frontier ln TFP growth per year (kappa_g)
RATE_D = 0.01                  # share of the ln TFP gap closed per year (kappa_d)
KG = RATE_G / EXPLOSIVE
KD = RATE_D / ((1 - RATE_D) * EXPLOSIVE)

# case: (label, kappa_g, kappa_d, x-axis label)
CASES = {
    "base": ("baseline", 0.0, 0.0, "No\nspillovers"),
    "g": (r"$\kappa_g$ only", KG, 0.0, "Frontier\n" r"growth ($\kappa_g$)"),
    "d": (r"$\kappa_d$ only", 0.0, KD, "Diffusion\n" r"($\kappa_d$)"),
    "gd": (r"$\kappa_g$ and $\kappa_d$", KG, KD, "Both\n" r"($\kappa_g$, $\kappa_d$)"),
}
XPOS = {c: float(k) for k, c in enumerate(CASES)}
CACHE = os.path.join(CACHE_DIR, "spillover_cache.npz")
CACHE_KEYS = ("lnGNI_R", "lnGNI_P", "ok")


def tfp_path(kap, growth, sigma):
    """(dlnZ_R, dlnZ_P), each (n, YEARS+1), changes in ln TFP from year 0."""
    x = np.log(1 + growth)
    kg, kd = kap["kappa_g"], kap["kappa_d"]
    lnG0 = np.log(so.A_RATIO[sigma])                 # year-0 TFP gap, ln(A_R / A_P)
    lnZR = kg[:, None] * x * np.arange(YEARS + 1)[None, :]
    lnG = np.full_like(lnZR, lnG0)
    for t in range(1, YEARS + 1):
        lnG[:, t] = (lnG[:, t - 1] + kg * x) / (1 + kd * x)
    return lnZR, lnZR - (lnG - lnG0)


def kappas(case, n):
    _, kg, kd, *_ = CASES[case]
    return dict(kappa_g=np.full(n, kg), kappa_d=np.full(n, kd))


def growth(r, key):
    """GNI relative to year 0, all draws (n, YEARS+1)."""
    return np.exp(r[key] - r[key][:, :1])


def solve():
    draws = so.draw_parameters(N_DRAWS, np.random.default_rng(SEED))
    results = {}
    for skey, (_, sigma) in SIGMAS.items():
        for gkey, (_, g) in SCENARIOS.items():
            print(f"solving sigma={sigma}, growth={g} ...", flush=True)
            runs = {c: so.simulate(sigma, g, draws, tfp_path=None if c == "base"
                                   else tfp_path(kappas(c, N_DRAWS), g, sigma)) for c in CASES}
            b = runs["base"]
            # same representative draw as the baseline figure, as a full (not solved-draw) index
            b["rep_full"] = int(np.flatnonzero(b["ok"])[so.representative_draw(b)])
            results[(skey, gkey)] = runs
    return results


def save_cache(results):
    flat = {}
    for (skey, gkey), runs in results.items():
        flat[f"{skey}|{gkey}|rep"] = runs["base"]["rep_full"]
        for c in CASES:
            for name in CACHE_KEYS:
                flat[f"{skey}|{gkey}|{c}|{name}"] = runs[c][name]
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(CACHE, **flat)


def load_cache():
    z = np.load(CACHE)
    results = {}
    for skey in SIGMAS:
        for gkey in SCENARIOS:
            runs = {c: {n: z[f"{skey}|{gkey}|{c}|{n}"] for n in CACHE_KEYS} for c in CASES}
            runs["base"]["rep_full"] = int(z[f"{skey}|{gkey}|rep"])
            results[(skey, gkey)] = runs
    return results


def panel(ax, runs):
    """One panel in the layout of policy_year25_common: per case, rich and poor dots
    (representative draw) with 95% bars and a stub of the representative path."""
    # imported here, not at the top: simulate_policy imports this module
    from simulate_policy import point_and_bar, OFFSET
    rep = runs["base"]["rep_full"]
    for key, col, dx in (("lnGNI_R", BLUE, -OFFSET), ("lnGNI_P", ORANGE, OFFSET)):
        for c in CASES:
            g = growth(runs[c], key)
            v = point_and_bar(ax, XPOS[c] + dx, g[:, -1], runs[c]["ok"], rep, col, g[rep])
            if key == "lnGNI_P":
                ax.annotate(f"{v:.2f}", (XPOS[c] + dx, v), xytext=(4, 0),
                            textcoords="offset points", va="center", ha="left",
                            fontsize=6.5, color=col, zorder=4,
                            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax.axhline(1, color=MUTED, lw=0.8, zorder=0)
    ax.axvline((XPOS["base"] + XPOS["g"]) / 2, color=MUTED, lw=0.6, alpha=0.5)
    set_log(ax)
    lo, hi = ax.get_ylim()
    if hi / lo < 3:   # set_log gives only 1 and 2 on this range; use 0.2 steps as in policy_year25_common
        from matplotlib.ticker import MultipleLocator, NullLocator
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(-0.55, XPOS["gd"] + 0.55)
    ax.set_xticks(list(XPOS.values()))
    ax.set_xticklabels([v[3] for v in CASES.values()], fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)


def figure(results, fname):
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.6))
    for i, (skey, (slab, _)) in enumerate(SIGMAS.items()):
        for j, (gkey, (glab, _)) in enumerate(SCENARIOS.items()):
            ax = axes[i, j]
            panel(ax, results[(skey, gkey)])
            ax.set_title(f"{slab}\n{glab}", color=INK)
            if j == 0:
                ax.set_ylabel(f"GDPpc in year {YEARS} relative to year 0")
    handles = [Line2D([], [], color=BLUE, marker="o", ls="", label="Advanced"),
               Line2D([], [], color=ORANGE, marker="o", ls="", label="Developing"),
               Line2D([], [], color=MUTED, lw=5, alpha=0.3, label="95% of draws")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=1.5)
    for ext in ("pdf", "png"):
        fig.savefig(so.fig_path(fname, ext))
    plt.close(fig)


def summarize(results):
    q = lambda v: f"median {np.median(v):.3g}  [2.5%,97.5%] = {np.round(np.percentile(v, [2.5, 97.5]), 3)}"
    lines = [f"year-0 TFP gap A_R/A_P = {so.A_RATIO}; GNI_{YEARS}/GNI_0 over solved draws, "
             "and at the baseline's representative draw", ""]
    for c, (lab, kg, kd, *_) in CASES.items():
        if c == "base":
            continue
        lines.append(f"{c}: kappa_g = {kg:.4f}, kappa_d = {kd:.4f}; per year, "
                     + ", ".join(f"{g}: frontier ln TFP +{100 * kg * np.log(1 + v):.2f}pp, "
                                 f"ln gap closed {100 * kd * np.log(1 + v) / (1 + kd * np.log(1 + v)):.2f}%"
                                 for g, (_, v) in SCENARIOS.items()))
    for (skey, gkey), runs in results.items():
        idx = runs["base"]["rep_full"]
        lines.append(f"== sigma={skey}, growth={gkey}:  representative draw {idx}")
        for c, r in runs.items():
            for country, key in (("rich", "lnGNI_R"), ("poor", "lnGNI_P")):
                y = growth(r, key)[:, -1]
                lines.append(f"   {c:4s} {country}: {q(y[r['ok']])}   rep {y[idx]:.3g}"
                             f"   ({r['ok'].sum()} solved, rep solved: {bool(r['ok'][idx])})")
    return "\n".join(lines)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if "--replot" in sys.argv and os.path.exists(CACHE):
        results = load_cache()
    else:
        results = solve()
        save_cache(results)
    figure(results, "outcome_income_spillover")
    text = summarize(results)
    print(text)
    with open(os.path.join(OUT, "outcome_summary_spillover.txt"), "w") as fh:
        fh.write(text + "\n")
