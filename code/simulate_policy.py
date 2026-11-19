"""
Production-side policies for the developing (poor) country: year-25 outcomes in
both countries under each policy, in the baseline economy of simulate_outcomes.py.

Each policy is applied permanently from t=0. Technology (a_j, alpha_j) and the
world AI supply path S_t stay at the baseline calibration; p_AI adjusts in
general equilibrium. Baseline and policy runs use the same parameter draws.

Policies:
  No policy        the baseline (as in outcome_income_common).
  Complementarity  enough of the poor-country population (normalized to one) is
                   moved from L to H_C to close the gap between its H_C population
                   share and the rich country's (upskill). The mass moved is
                   draw-specific, since H_C/(H_C+H_S) is drawn.
  AI subsidy       donor-funded: poor-country firms pay (1 - tau) p_AI and the rich
                   country pays tau p_AI AI_P, netted out of its GNI. tau is the
                   rate 1 - A_P/A_R: since (a_j, alpha_j) are common, the poor
                   country's unit cost becomes c_P(w, (1-tau) p) = c_R(w A_R/A_P, p),
                   so AI is exactly as cost-effective there as in the rich country.
  Diffusion        the productivity-diffusion mechanism of simulate_spillover.py
                   with the frontier fixed (kappa_g = 0): kappa_d is set so that a
                   share c in RATES of the ln TFP gap closes per year under explosive
                   growth; under modest growth the same kappa_d closes less of the
                   gap, since diffusion runs through AI progress.
  Cash transfer    no simulation: transfers move consumption, not production, so
                   this column re-plots the no-policy run (see simulate_transfers.py).

Each panel (sigma x growth scenario) shows, for each policy, GDP in year 25
relative to year 0 in both countries: the dot is the baseline's representative
draw, the bar the 2.5-97.5 percentile range over solved draws. Each run is
normalized by its own year 0. A short stub of the representative path (years
20-25) leads into each dot, to show its slope.

Simulation results are cached in output/cache/policy_year25_cache.npz; run with
--replot to redraw from the cache without re-solving.

Outputs: output/figures/policy_year25_common.{pdf,png} and
output/summaries/policy_year25_summary.txt.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import simulate_outcomes as so
from simulate_outcomes import (SIGMAS, SCENARIOS, YEARS, OUT, CACHE_DIR, BLUE, ORANGE, INK,
                               MUTED, set_log)
from simulate_spillover import EXPLOSIVE, tfp_path

FNAME = "policy_year25_common"
CACHE = os.path.join(CACHE_DIR, "policy_year25_cache.npz")

GAP_CLOSED = 1.0        # fraction of the rich-poor gap in H_C (population share) closed
RATES = (0.01, 0.03)    # diffusion: share of ln TFP gap closed per year, explosive growth


# ------------------------------------------------------------- policies ---
# Each policy is f(par0, s) -> entries of so.simulate's par at dose s in [0, 1],
# given the baseline par0; so.simulate phases it in by continuation in s.

def policy_mass(lnN):
    """Population mass moved L -> H_C: GAP_CLOSED of the gap to the rich H_C level."""
    N = np.exp(lnN)
    share_C = N[:, 0] / (N[:, 0] + N[:, 1])
    return GAP_CLOSED * (so.H_SHARE_R * share_C - N[:, 0])


def upskill(par0, s):
    """Move s * policy_mass of the population from L to H_C."""
    N = np.exp(par0["lnN_P"])
    m = s * policy_mass(par0["lnN_P"])
    N[:, 0] += m
    N[:, 2] -= m
    return {"lnN_P": np.log(N)}


def knife_edge_tau(lnA_R, lnA_P):
    """AI subsidy rate that offsets the TFP gap: 1 - tau = A_P / A_R."""
    return -np.expm1(lnA_P - lnA_R)


def subsidize_ai(par0, s):
    """Poor-country firms pay (1 - s tau) p_AI, tau = knife_edge_tau."""
    return {"lnwedge_P": np.log1p(-s * knife_edge_tau(par0["lnA_R"], par0["lnA_P"]))}


def diffusion_kappas(c, n):
    """kappa_g = 0; kappa_d closing share c of the ln TFP gap per year under explosive growth.
    With the frontier fixed and x = ln(1+g), ln G_t+1 = ln G_t / (1 + kappa_d x)."""
    return dict(kappa_g=np.zeros(n), kappa_d=np.full(n, c / ((1 - c) * EXPLOSIVE)))


# ---------------------------------------------------------------- layout ---

# simulated runs; key: label used in the summary
RUNS = {"base": "No\npolicy", "educ": "Comple-\nmentarity", "aisub": "AI\nsubsidy",
        **{f"diff{c:g}": f"{100 * c:g}%/yr" for c in RATES}}
DIFF_KEYS = [f"diff{c:g}" for c in RATES]
# plotted columns: key -> (simulated run it draws, x-axis label). Cash transfers leave
# production unchanged, so that column re-plots the no-policy run. Diffusion columns
# are grouped under a "Diffusion" bracket.
COLUMNS = {"base": ("base", RUNS["base"]), "educ": ("educ", RUNS["educ"]),
           "aisub": ("aisub", RUNS["aisub"]),
           **{k: (k, RUNS[k]) for k in DIFF_KEYS},
           "cash": ("base", "Cash\ntransfer")}
XPOS = {"base": 0.0, "educ": 1.15, "aisub": 2.15,
        **{k: 3.3 + 0.85 * i for i, k in enumerate(DIFF_KEYS)},
        "cash": 3.3 + 0.85 * (len(DIFF_KEYS) - 1) + 1.15}
OFFSET = 0.13           # horizontal offset of the two countries within a policy
TAIL_YEARS = 5          # stub of the representative path drawn into each dot: last 5 years,
TAIL_W = 0.2            # spanning this many x units, so its slope shows the growth rate at year 25
FIELDS = ("gR", "gP", "ok", "pathR", "pathP")


# ------------------------------------------------------------- simulate ---

def run_all():
    """{(skey, gkey): {run: (gR, gP, ok, pathR, pathP)}, plus 'rep'}; g = GNI_T / GNI_0 per
    draw, path = GNI_t / GNI_0 for t = 0..YEARS along the representative draw."""
    draws = so.draw_parameters(so.N_DRAWS, np.random.default_rng(so.SEED))
    out = {}
    for skey, (_, sigma) in SIGMAS.items():
        for gkey, (_, g) in SCENARIOS.items():
            print(f"solving sigma={sigma}, growth={g} ...", flush=True)
            sims = {"base": so.simulate(sigma, g, draws),
                    "educ": so.simulate(sigma, g, draws, policy=upskill),
                    "aisub": so.simulate(sigma, g, draws, policy=subsidize_ai)}
            for c in RATES:
                sims[f"diff{c:g}"] = so.simulate(
                    sigma, g, draws, tfp_path=tfp_path(diffusion_kappas(c, so.N_DRAWS), g, sigma))
            b = sims["base"]
            # the baseline's representative draw, as a full (not solved-draw) index
            rep = int(np.flatnonzero(b["ok"])[so.representative_draw(b)])
            cell = {"rep": rep}
            for k, r in sims.items():
                gR = np.exp(r["lnGNI_R"] - r["lnGNI_R"][:, :1])
                gP = np.exp(r["lnGNI_P"] - r["lnGNI_P"][:, :1])
                cell[k] = (gR[:, -1], gP[:, -1], r["ok"], gR[rep], gP[rep])
            out[(skey, gkey)] = cell
    return out


def save_cache(res):
    flat = {}
    for (skey, gkey), cell in res.items():
        flat[f"{skey}|{gkey}|rep"] = cell["rep"]
        for k in RUNS:
            for name, arr in zip(FIELDS, cell[k]):
                flat[f"{skey}|{gkey}|{k}|{name}"] = arr
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(CACHE, **flat)


def load_cache():
    z = np.load(CACHE)
    res = {}
    for skey in SIGMAS:
        for gkey in SCENARIOS:
            cell = {"rep": int(z[f"{skey}|{gkey}|rep"])}
            for k in RUNS:
                cell[k] = tuple(z[f"{skey}|{gkey}|{k}|{n}"] for n in FIELDS)
            res[(skey, gkey)] = cell
    return res


# ---------------------------------------------------------------- figure ---

def point_and_bar(ax, x, series, ok, rep, color, path):
    lo, hi = np.percentile(series[ok], [2.5, 97.5])
    ax.plot([x, x], [lo, hi], color=color, lw=5, alpha=0.2, solid_capstyle="butt", zorder=2)
    tail = path[-(TAIL_YEARS + 1):]
    ax.plot(x - TAIL_W * np.linspace(1, 0, TAIL_YEARS + 1), tail, color=color, lw=1.4,
            solid_capstyle="round", zorder=3)
    ax.plot(x, series[rep], "o", color=color, ms=5, zorder=3)
    return series[rep]


def panel(ax, cell):
    rep = cell["rep"]
    for country, (col, ci) in {"R": (BLUE, 0), "P": (ORANGE, 1)}.items():
        dx = -OFFSET if country == "R" else OFFSET
        for k, (run, _) in COLUMNS.items():
            ser, ok, path = cell[run][ci], cell[run][2], cell[run][3 + ci]
            v = point_and_bar(ax, XPOS[k] + dx, ser, ok, rep, col, path)
            if country == "P":
                ax.annotate(f"{v:.2f}", (XPOS[k] + dx, v), xytext=(4, 0),
                            textcoords="offset points", va="center", ha="left",
                            fontsize=6.5, color=col, zorder=4,
                            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax.axhline(1, color=MUTED, lw=0.8, zorder=0)
    ax.axvline((XPOS["base"] + XPOS["educ"]) / 2, color=MUTED, lw=0.6, alpha=0.5)
    set_log(ax)
    ax.set_xlim(-0.55, max(XPOS.values()) + 0.55)
    ax.set_xticks([XPOS[k] for k in COLUMNS])
    ax.set_xticklabels([lab for _, lab in COLUMNS.values()], fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    # "Diffusion" bracket under the diffusion ticks, placed in points below the axis,
    # just under the one-line tick labels
    from matplotlib.transforms import ScaledTranslation
    fig = ax.figure
    line_tr = ax.get_xaxis_transform() + ScaledTranslation(0, -16 / 72, fig.dpi_scale_trans)
    text_tr = ax.get_xaxis_transform() + ScaledTranslation(0, -18 / 72, fig.dpi_scale_trans)
    x0, x1 = XPOS[DIFF_KEYS[0]] - 0.3, XPOS[DIFF_KEYS[-1]] + 0.3
    ax.plot([x0, x1], [0, 0], color=MUTED, lw=0.7, transform=line_tr, clip_on=False)
    ax.text((x0 + x1) / 2, 0, "Diffusion", transform=text_tr, ha="center", va="top",
            fontsize=7.5, color=MUTED)


def figure(res):
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.6))
    for i, (skey, (slab, _)) in enumerate(SIGMAS.items()):
        for j, (gkey, (glab, _)) in enumerate(SCENARIOS.items()):
            ax = axes[i, j]
            panel(ax, res[(skey, gkey)])
            ax.set_title(f"{slab}\n{glab}", color=INK)
            if j == 0:
                ax.set_ylabel("GDPpc in year 25 relative to year 0")
    handles = [Line2D([], [], color=BLUE, marker="o", ls="", label="Advanced"),
               Line2D([], [], color=ORANGE, marker="o", ls="", label="Developing"),
               Line2D([], [], color=MUTED, lw=5, alpha=0.3, label="95% of draws")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=1.5)
    for ext in ("pdf", "png"):
        fig.savefig(so.fig_path(FNAME, ext))
    plt.close(fig)


def summarize(res):
    q = lambda s, ok: f"{np.median(s[ok]):.2f} [{np.percentile(s[ok], 2.5):.2f}, {np.percentile(s[ok], 97.5):.2f}]"
    lines = [f"GDP in year {YEARS} relative to year 0: representative draw; median [2.5%, 97.5%]",
             "AI subsidy rate tau = 1 - A_P/A_R: "
             + ", ".join(f"sigma={s:g}: {100 * knife_edge_tau(0.0, -np.log(A)):.1f}%"
                         for s, A in so.A_RATIO.items())]
    for (skey, gkey), cell in res.items():
        rep = cell["rep"]
        lines.append(f"== sigma={skey}, growth={gkey} (representative draw {rep})")
        for k, lab in RUNS.items():
            gR, gP, ok = cell[k][:3]
            lines.append(f"   {lab.replace(chr(10), ' ').replace('- ', ''):<16} "
                         f"Adv {gR[rep]:6.2f}  {q(gR, ok):<22} Dev {gP[rep]:6.2f}  {q(gP, ok)}"
                         f"   ({ok.sum()} solved, rep solved: {bool(ok[rep])})")
    return "\n".join(lines)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if "--replot" in sys.argv and os.path.exists(CACHE):
        res = load_cache()
    else:
        res = run_all()
        save_cache(res)
    figure(res)
    text = summarize(res)
    print(text)
    with open(os.path.join(OUT, "policy_year25_summary.txt"), "w") as fh:
        fh.write(text + "\n")
