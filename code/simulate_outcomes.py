"""
Baseline Monte Carlo simulation: income, wage, AI-share and AI-price paths for an
advanced (rich, R) and a developing (poor, P) country. This module also holds the
model solver and figure helpers that the other scripts import.

Model: single sector (a=1, b_C=0), three labor types j in {H_C, H_S, L}, two
countries (rich R, poor P) of equal population, one freely traded final good
(numeraire), and a world market for AI services with inelastic supply S_t that
grows at a constant rate. The rich country owns all compute.

    Y_c = A_c ( sum_j a_{j,c} X_j^{(s-1)/s} )^{s/(s-1)}
    X_j = ( alpha_j N_j^{(r_j-1)/r_j} + (1-alpha_j) AI_j^{(r_j-1)/r_j} )^{r_j/(r_j-1)}

Calibration at t=0 (per draw), with p_AI normalized to 1:
  * A_R/A_P = A_RATIO[sigma], set for a median year-0 income gap of 7;
    (H_C+H_S)/L is SKILL_RATIO times higher in R; populations equal.
  * Rich-country skill premium w_{H_C}/w_L = w_{H_S}/w_L = PREMIUM, matched
    with weights a_j that sum to one.
  * alpha_j chosen so the rich country's AI cost share in bundle j equals the
    drawn theta_0.
  * The poor country shares the rich country's technology (a_j, alpha_j);
    A_c is the only technology difference. Its wages and cost shares are an
    output.

Outputs (output/figures/): outcome_income_common (income paths),
outcome_ai_share (AI expenditure share of GDP by country), outcome_ai_price
(world price of AI services), outcome_wages_poor (developing-country wages);
summaries in output/summaries/.

Priors:
  rho_HS, rho_L ~ 1 + LN(0,1);   1/rho_HC ~ 1 + LN(0,1)
  H_C/(H_C+H_S) ~ U(0,1)
  ln theta_0    ~ N(ln 0.01, 1), one draw shared by all bundles, capped at 0.5

Everything is solved in logs. The within-period equilibrium (9 unknowns per
draw: ln p_AI, and ln w_j, ln Y in each country) is solved by damped Newton,
vectorized across draws, with continuation in ln S.

Although the model admits a nice "nesting" structure in it's prices, it turns
out to be substantially faster/more robust to simply solve everything
simultaneously like this via Newton. 
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ setup ---

N_DRAWS = 1000
SEED = 20260930
YEARS = 25
SCENARIOS = {"modest": ("Modest AI growth (15%/yr)", 0.15),
             "explosive": ("Explosive AI growth (50%/yr)", 0.50)}
# order = row order of the 2 x 2 figures, top to bottom (complements first, as in the text)
SIGMAS = {"comp": ("Complements ($\\sigma=0.75$)", 0.75),
          "subs": ("Substitutes ($\\sigma=2$)", 2.0)}

# A_R / A_P by sigma: median year-0 income gap of 7.00 at SKILL_RATIO = 7
A_RATIO = {2.0: 4.5666, 0.75: 3.1239}
SKILL_RATIO = 7.0       # [(H_C+H_S)/L]_R / [(H_C+H_S)/L]_P
H_SHARE_R = 0.40        # skilled share of the rich-country population
PREMIUM = 1.8           # skilled / unskilled wage, rich country, t=0
MAX_DLNS = 0.05         # continuation step in ln S
TOL = 1e-9

TYPES = ["H_C", "H_S", "L"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "output", "figures")
OUT = os.path.join(ROOT, "output", "summaries")      # summary .txt files
CACHE_DIR = os.path.join(ROOT, "output", "cache")    # solved runs, for --replot


def fig_path(fname, ext):
    """output/figures/<fname>.<ext>"""
    os.makedirs(FIG_DIR, exist_ok=True)
    return os.path.join(FIG_DIR, f"{fname}.{ext}")


def lse(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis)


def draw_parameters(n, rng):
    z = rng.standard_normal((n, 3))
    rho = np.empty((n, 3))
    rho[:, 0] = 1.0 / (1.0 + np.exp(z[:, 0]))          # H_C
    rho[:, 1] = 1.0 + np.exp(z[:, 1])                  # H_S
    rho[:, 2] = 1.0 + np.exp(z[:, 2])                  # L
    share_C = rng.uniform(0.0, 1.0, n)                 # H_C / (H_C + H_S)
    lth = np.log(0.01) + rng.standard_normal((n, 1)) * np.ones((1, 3))   # one draw, all bundles
    theta0 = np.minimum(np.exp(lth), 0.5)
    return dict(rho=rho, share_C=share_C, theta0=theta0)


def endowments(share_C):
    """Log endowments (n, 3) for R and P; populations normalized to one."""
    hl_R = H_SHARE_R / (1 - H_SHARE_R)
    hl_P = hl_R / SKILL_RATIO
    out = {}
    for c, hl in (("R", hl_R), ("P", hl_P)):
        H, L = hl / (1 + hl), 1 / (1 + hl)
        N = np.stack([share_C * H, (1 - share_C) * H, np.full_like(share_C, L)], 1)
        out[c] = np.log(np.maximum(N, 1e-12))
    return out


# ------------------------------------------------------------ primitives ---

def ln_bundle_price(lnw, lnp, la, l1a, rho):
    """ln P_j, the CES price of bundle j."""
    t1 = rho * la + (1 - rho) * lnw
    t2 = rho * l1a + (1 - rho) * lnp
    m = np.maximum(t1, t2)
    return (m + np.log(np.exp(t1 - m) + np.exp(t2 - m))) / (1 - rho)


def alpha_from_theta(theta, lnw, lnp, rho):
    """ln alpha, ln(1-alpha) that deliver AI cost share theta at (w, p)."""
    q = np.log((1 - theta) / theta) / rho + (rho - 1) / rho * (lnw - lnp)
    return -np.logaddexp(0, -q), -np.logaddexp(0, q)


# ----------------------------------------------------------- calibration ---

PREM = np.log([PREMIUM, PREMIUM, 1.0])[None, :]


def country_given_wL(lnwL, lnA, lnN, la, l1a, rho, sigma):
    """Given ln w_L, p=1 and the premium, back out ln a_j, ln Y, bundle shares."""
    lnw = lnwL[:, None] + PREM
    lnP = ln_bundle_price(lnw, 0.0, la, l1a, rho)
    theta = np.exp(rho * l1a + (1 - rho) * (0.0 - lnP))
    lncost = lnw + lnN - np.log1p(-theta)              # bundle cost = w N / (1-theta)
    lnY = lse(lncost)
    lns = lncost - lnY[:, None]                        # bundle shares of GDP
    lna = (lns + (1 - sigma) * lnA + (sigma - 1) * lnP) / sigma  # s_j = A^(s-1) a_j^s P_j^(1-s)
    return dict(lnw=lnw, lna=lna, lnY=lnY, lns=lns, theta=theta)


def calibrate_country(lnA, lnN, rho, sigma, theta0):
    """
    Rich country: find ln w_L so that sum_j a_j = 1, with alpha re-derived from
    theta0 at each trial wage.
    """
    n = lnN.shape[0]

    def f(lnwL):
        la, l1a = alpha_from_theta(theta0, lnwL[:, None] + PREM, 0.0, rho)
        c = country_given_wL(lnwL, lnA, lnN, la, l1a, rho, sigma)
        c.update(la=la, l1a=l1a)
        return lse(c["lna"]), c

    grid = np.linspace(-25, 25, 201)
    with np.errstate(all="ignore"):
        vals = np.stack([f(np.full(n, g))[0] for g in grid], 1)
    sgn = np.sign(vals)
    cross = (sgn[:, :-1] * sgn[:, 1:]) < 0
    k = np.argmax(cross, 1)
    lo, hi = grid[k], grid[k + 1]
    flo = vals[np.arange(n), k]
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        with np.errstate(all="ignore"):
            fm = f(mid)[0]
        same = np.sign(fm) == np.sign(flo)
        lo, flo = np.where(same, mid, lo), np.where(same, fm, flo)
        hi = np.where(same, hi, mid)
    _, c = f(0.5 * (lo + hi))
    c.update(ok=cross.any(1), n_roots=cross.sum(1))
    return c


def solve_country_at_p(lnA, lna, lnN, la, l1a, rho, sigma, lnw0, lnp=0.0, maxit=100):
    """Wages and output of one country at a given AI price (damped Newton)."""
    n = lnN.shape[0]
    x = np.column_stack([lnw0, np.log(np.sum(np.exp(lnw0 + lnN), 1))])
    lp = np.full(n, lnp)

    def F(x):
        zp, lm, _, _ = country_eq(x[:, :3], x[:, 3], lp, lnA, lna, lnN, la, l1a, rho, sigma)
        return np.column_stack([zp, lm])

    with np.errstate(all="ignore"):
        f = F(x)
        nrm = np.max(np.abs(f), 1)
        for _ in range(maxit):
            act = nrm > 1e-12
            if not act.any():
                break
            J = np.empty((n, 4, 4))
            for k in range(4):
                xp = x.copy(); xp[:, k] += 1e-7
                J[:, :, k] = (F(xp) - f) / 1e-7
            J[~act] = np.eye(4)
            dx = np.linalg.solve(J, -np.where(np.isfinite(f), f, 0)[:, :, None])[:, :, 0]
            dx = np.where(act[:, None] & np.isfinite(dx), dx, 0)
            step = np.ones(n)
            for _ in range(40):
                xn = x + step[:, None] * dx
                nn = np.max(np.abs(F(xn)), 1)
                bad = ~(np.isfinite(nn) & (nn < nrm)) & act
                if not bad.any():
                    break
                step = np.where(bad, step / 2, step)
            acc = act & np.isfinite(nn) & (nn < nrm)
            x = np.where(acc[:, None], xn, x)
            f = F(x)
            nrm = np.max(np.abs(f), 1)
        _, _, lnAI, theta = country_eq(x[:, :3], x[:, 3], lp, lnA, lna, lnN, la, l1a, rho, sigma)
    lns = lnAI + lnp - np.log(theta) - x[:, 3:4]               # bundle share = p AI_j / (theta_j Y)
    return dict(lnw=x[:, :3], lnY=x[:, 3], lna=lna, lns=lns, theta=theta,
                ok=nrm < 1e-9, n_roots=np.ones(n, int))


# ----------------------------------------------------------- equilibrium ---

def country_eq(lnw, lnY, lnp, lnA, lna, lnN, la, l1a, rho, sigma):
    lnP = ln_bundle_price(lnw, lnp[..., None], la, l1a, rho)
    lnA = np.asarray(lnA)                              # scalar or per-draw (time-varying TFP)
    zp = lse(sigma * lna + (1 - sigma) * lnP) - (1 - sigma) * lnA
    lnX = lnY[..., None] + (sigma - 1) * lnA[..., None] + sigma * lna - sigma * lnP
    lm = lnX + rho * la + rho * (lnP - lnw) - lnN
    lnAI = lnX + rho * l1a + rho * (lnP - lnp[..., None])
    theta = np.exp(rho * l1a + (1 - rho) * (lnp[..., None] - lnP))
    return zp, lm, lnAI, theta


def unpack(x):
    return x[..., 0], x[..., 1:4], x[..., 4], x[..., 5:8], x[..., 8]


def residuals(x, lnS, par):
    lnp, lnwR, lnYR, lnwP, lnYP = unpack(x)
    zR, lmR, aiR, _ = country_eq(lnwR, lnYR, lnp, par["lnA_R"], par["lna_R"],
                                 par["lnN_R"], par["la"], par["l1a"], par["rho"], par["sigma"])
    # poor-country firms pay p * exp(lnwedge_P); world clearing is in quantities
    zP, lmP, aiP, _ = country_eq(lnwP, lnYP, lnp + par["lnwedge_P"], par["lnA_P"], par["lna_P"],
                                 par["lnN_P"], par["la"], par["l1a"], par["rho"], par["sigma"])
    world = lse(np.concatenate([aiR, aiP], -1)) - lnS
    return np.column_stack([world, zR, lmR, zP, lmP])


def newton(x0, lnS, par, maxit=40):
    x = x0.copy()
    with np.errstate(all="ignore"):
        F = residuals(x, lnS, par)
    nrm = np.max(np.abs(F), 1)
    nrm = np.where(np.isfinite(nrm), nrm, np.inf)
    h = 1e-7
    for _ in range(maxit):
        act = nrm > TOL
        if not act.any():
            break
        J = np.empty((x.shape[0], 9, 9))
        with np.errstate(all="ignore"):
            for k in range(9):
                xp = x.copy()
                xp[:, k] += h
                J[:, :, k] = (residuals(xp, lnS, par) - F) / h
        J = np.where(np.isfinite(J), J, 0.0)
        J[~act] = np.eye(9)
        try:
            dx = np.linalg.solve(J, -np.where(np.isfinite(F), F, 0.0)[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            dx = np.stack([np.linalg.lstsq(J[i], -F[i], rcond=None)[0] for i in range(len(x))])
        dx = np.where(np.isfinite(dx) & act[:, None], dx, 0.0)
        step = np.ones(x.shape[0])
        for _ in range(30):                            # per-draw backtracking
            xn = x + step[:, None] * dx
            with np.errstate(all="ignore"):
                nn = np.max(np.abs(residuals(xn, lnS, par)), 1)
            bad = ~(np.isfinite(nn) & (nn < nrm)) & act
            if not bad.any():
                break
            step = np.where(bad, step / 2, step)
        accept = act & np.isfinite(nn) & (nn < nrm)
        x = np.where(accept[:, None], xn, x)
        with np.errstate(all="ignore"):
            F = residuals(x, lnS, par)
        nrm = np.max(np.abs(F), 1)
        nrm = np.where(np.isfinite(nrm), nrm, np.inf)
    return x, nrm


# ------------------------------------------------------------- simulation ---

def simulate(sigma, growth, draws, policy=None, policy_steps=20, tfp_path=None, pop_ratio=1.0):
    """
    pop_ratio: poor / rich population (rich population one). It scales the poor
    country's endowments before S_0 is set, so the world AI market sees the
    poor country at its size; with constant returns, per-person outcomes at t=0
    are unchanged. Poor-country outputs (lnYP, lnGNI_P, lnLab_P, lnAI_P, lnY0_P)
    are then country totals; subtract ln(pop_ratio) for per-person levels.

    policy: optional f(par0, s) -> dict of entries of par (e.g. lnN_P, lnA_P,
    lnwedge_P) at dose s in [0, 1], given the baseline par0. lnwedge_P =
    ln(1 - tau) is a donor-funded subsidy at rate tau on the poor country's AI
    purchases, paid by the rich country. Calibration and world AI
    supply S_t stay at the baseline; the policy is phased in at t=0 by
    continuation in s before the time path.

    tfp_path: optional (dlnA_R, dlnA_P), each (n, YEARS+1), the change in ln A_c
    from year 0 (e.g. AI productivity spillovers; simulate_spillover.py). Linear
    in time within each year, so the solver's continuation stays smooth.
    """
    rho, theta0 = draws["rho"], draws["theta0"]
    n = rho.shape[0]
    lnN = endowments(draws["share_C"])
    lnN["P"] = lnN["P"] + np.log(pop_ratio)
    lnA_R, lnA_P = 0.0, -np.log(A_RATIO[sigma])

    cR = calibrate_country(lnA_R, lnN["R"], rho, sigma, theta0)
    # the poor country shares the rich country's technology (a_j, alpha_j)
    cP = solve_country_at_p(lnA_P, cR["lna"], lnN["P"], cR["la"],
                            cR["l1a"], rho, sigma, cR["lnw"] + lnA_P)
    ok = cR["ok"] & cP["ok"]

    par = dict(rho=rho, sigma=sigma, la=cR["la"], l1a=cR["l1a"],
               lnA_R=lnA_R, lnA_P=lnA_P, lna_R=cR["lna"], lna_P=cP["lna"],
               lnN_R=lnN["R"], lnN_P=lnN["P"], lnwedge_P=0.0)

    # world AI supply at t=0 = AI demand at p=1:  AI_j = theta_j * s_j * Y / p
    lnAI0 = np.concatenate([np.log(c["theta"]) + c["lns"] + c["lnY"][:, None]
                            for c in (cR, cP)], 1)
    lnS0 = lse(lnAI0)

    x = np.column_stack([np.zeros(n), cR["lnw"], cR["lnY"], cP["lnw"], cP["lnY"]])
    with np.errstate(all="ignore"):
        F0 = np.max(np.abs(residuals(x, lnS0, par)), 1)
    ok &= F0 < 1e-7

    if policy is not None:
        par0 = dict(par)
        for s in np.arange(1, policy_steps + 1) / policy_steps:
            par.update(policy(par0, s))
            x, res = newton(x, lnS0, par)
            ok &= res < 1e-7

    total = YEARS * np.log(1 + growth)
    per_year = int(np.ceil(np.log(1 + growth) / MAX_DLNS))
    path = [x.copy()]
    x_prev = x.copy()
    maxres = np.zeros(n)
    lnA0 = (par["lnA_R"], par["lnA_P"])
    for i in range(1, YEARS * per_year + 1):
        lnS = lnS0 + total * i / (YEARS * per_year)
        if tfp_path is not None:
            yr, frac = divmod(i, per_year)
            for key, a0, d in zip(("lnA_R", "lnA_P"), lnA0, tfp_path):
                dt = d[:, yr] if frac == 0 else d[:, yr] + frac / per_year * (d[:, yr + 1] - d[:, yr])
                par[key] = a0 + dt
        guess = 2 * x - x_prev if i > 1 else x         # secant predictor
        x_new, res = newton(guess, lnS, par)
        x_prev, x = x, x_new
        maxres = np.maximum(maxres, res)
        if i % per_year == 0:
            path.append(x.copy())
    ok &= maxres < 1e-7
    path = np.stack(path, 1)                           # (n, YEARS+1, 9)

    if tfp_path is not None:                           # ln A_c paths, (n, YEARS+1)
        par = dict(par, lnA_R=lnA0[0] + tfp_path[0], lnA_P=lnA0[1] + tfp_path[1])
    out = outcomes(path, lnS0, total, par)
    out["ok"] = ok
    out["theta0_R"], out["theta0_P"] = cR["theta"], cP["theta"]
    out["lnY0_R"], out["lnY0_P"] = cR["lnY"], cP["lnY"]
    out["multi_root"] = (cR["n_roots"] > 1) | (cP["n_roots"] > 1)
    return out


def outcomes(path, lnS0, total, par):
    n, T, _ = path.shape
    lnp, lnwR, lnYR, lnwP, lnYP = unpack(path)
    lnS = lnS0[:, None] + total * np.arange(T)[None, :] / (T - 1)
    labR = lse(lnwR + par["lnN_R"][:, None, :])
    labP = lse(lnwP + par["lnN_P"][:, None, :])
    # AI subsidy: tau * p * AI_P, paid by the rich country (zero when no wedge)
    B = lambda a: a[:, None, :]
    lnpP = lnp + par["lnwedge_P"]
    _, _, lnAIP, _ = country_eq(lnwP, lnYP, lnpP, par["lnA_P"], B(par["lna_P"]),
                                B(par["lnN_P"]), B(par["la"]), B(par["l1a"]),
                                B(par["rho"]), par["sigma"])
    lnAI_P = lse(lnAIP)
    _, _, lnAIR, _ = country_eq(lnwR, lnYR, lnp, par["lnA_R"], B(par["lna_R"]),
                                B(par["lnN_R"]), B(par["la"]), B(par["l1a"]),
                                B(par["rho"]), par["sigma"])
    lnAI_R = lse(lnAIR)
    sub = -np.expm1(par["lnwedge_P"]) * np.exp(lnp + lnAI_P)
    lnGNI_R = np.logaddexp(labR, lnp + lnS)            # rich owns all compute
    lnGNI_R = lnGNI_R + np.log1p(-sub * np.exp(-lnGNI_R))
    # AI expenditure share of GDP (lambda_AI), at the price each country's firms pay
    lam_R = np.exp(lnp + lnAI_R - lnYR)
    lam_P = np.exp(lnpP + lnAI_P - lnYP)
    return dict(lnp=lnp, lnwR=lnwR, lnwP=lnwP, lnYR=lnYR, lnYP=lnYP,
                lnLab_R=labR, lnLab_P=labP, lnGNI_R=lnGNI_R, lnGNI_P=labP,
                lnAI_R=lnAI_R, lnAI_P=lnAI_P, lnS=lnS, sub=sub,
                lam_R=lam_R, lam_P=lam_P)


# ---------------------------------------------------------------- figures ---

# Color scheme, shared by every figure script (they import these names from here):
#   BLUE / BLUES      Advanced country, and variants of it (policy size, spillover case)
#   ORANGE            Developing country with no policy
#   PURPLE / PURPLES  Developing country under a policy (PURPLES: sizes/variants, light to dark)
#   SKILL             labor types within the developing country (H_C, H_S, H_L)
#   INK               a single world series (p_AI)
# BLUE and ORANGE only tell the two countries apart; groups or policies within one
# country take PURPLE(S) or SKILL.
# simulate_spillover.CASES follows the same rule with its own blue / orange shades.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"   # validated, all-pairs
BLUES = ("#86b6ef", "#5598e7", "#104281")   # light to dark, all distinct from BLUE
PURPLE = "#8e44ad"
PURPLES = ("#b48ac9", PURPLE, "#4a1a63")    # light to dark
SKILL = (AQUA, "#6f6e69", "#eda100")        # H_C aqua, H_S gray, H_L gold; TYPES order;
                                            # validated all-pairs. Gold + pink bands blended
                                            # to an orange, so no pink here.
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "stix", "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 10,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
})


def _logfmt(v, _):
    """At most one decimal; outside [0.1, 1000] label only powers of ten, as plain
    decimals (0.01, 10,000), never scientific notation."""
    if v <= 0:
        return ""
    k = np.log10(v)
    if 0.1 - 1e-9 <= v <= 1000:
        return f"{round(v, 1):g}"
    if abs(k - round(k)) < 1e-6:
        k = int(round(k))
        return f"{10.0 ** k:.{-k}f}" if k < 0 else f"{10 ** k:,}"
    return "" if v < 0.1 else f"{v:,.0f}"


def set_log(ax):
    from matplotlib.ticker import FuncFormatter, LogLocator, MultipleLocator, NullLocator
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    if hi / lo > 100:
        subs = (1.0,)
    elif hi / lo > 10:
        subs = (1.0, 2.0, 5.0)
    else:
        subs = (1.0, 2.0, 3.0, 4.0, 5.0)
    major = LogLocator(base=10, subs=subs, numticks=8)
    # LogLocator falls back to linear ticks at fine steps (0.025, 0.05) on narrow
    # ranges; use steps of 0.1, 0.2, 0.5, ... instead so labels keep one decimal
    k = np.arange(np.floor(np.log10(lo)) - 1, np.ceil(np.log10(hi)) + 1)
    logticks = (10.0 ** k[:, None] * np.array(subs)[None, :]).ravel()
    if np.sum((logticks >= lo) & (logticks <= hi)) <= 1:
        step = next(s for s in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)
                    if (hi - lo) / s <= 7)
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        ax.yaxis.set_major_locator(major)
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs="auto", numticks=12))
    ax.yaxis.set_major_formatter(FuncFormatter(_logfmt))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def band(ax, t, series, color, label, ls="-", idx=0):
    """Path of draw idx (the representative draw) and pointwise 95% band, with a dot
    at the final year, matching the year-25 dots of policy_year25_common."""
    lo, hi = np.percentile(series, [2.5, 97.5], axis=0)
    ax.fill_between(t, lo, hi, color=color, alpha=0.15, lw=0)
    ax.plot(t, series[idx], color=color, lw=2, ls=ls, label=label)
    end_dot(ax, t[-1], series[idx][-1], color)


def end_dot(ax, x, y, color, ms=5):
    """Dot marking the final-year (t = YEARS) value of a plotted path."""
    ax.plot(x, y, "o", color=color, ms=ms, zorder=3, clip_on=False)


def grid_figure(results, series_fn, ylabel, fname, logy=True, hline=None, legend=True,
                ymin=None, overlay=None):
    """Rows: sigma cases. Columns: growth scenarios. overlay(ax, t, key) adds extra lines."""
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6), sharex=True)
    t = np.arange(YEARS + 1)
    for i, (skey, (slab, _)) in enumerate(SIGMAS.items()):
        for j, (gkey, (glab, _)) in enumerate(SCENARIOS.items()):
            ax = axes[i, j]
            r = results[(skey, gkey)]
            for spec in series_fn(r):
                band(ax, t, *spec, idx=r["rep"])
            if overlay is not None:
                overlay(ax, t, (skey, gkey))
            if hline is not None:
                ax.axhline(hline, color=MUTED, lw=0.8, zorder=0)
            if logy:
                set_log(ax)
            if ymin is not None:
                ax.set_ylim(bottom=ymin)
            ax.set_title(f"{slab}\n{glab}", color=INK)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 1:
                ax.set_xlabel("Years")
    if legend:
        axes[0, 0].legend(loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_path(fname, ext))
    plt.close(fig)


def keep(r, key):
    return r[key][r["ok"]]


def rank_deviation(series_list):
    """
    Mean distance of each draw's percentile rank from the median, averaged
    over years and series. Returns (n,) array; ties get average ranks.
    """
    from scipy.stats import rankdata
    dev = []
    for s in series_list:
        pct = (rankdata(s, axis=0) - 0.5) / s.shape[0]
        dev.append(np.abs(pct - 0.5).mean(1))
    return np.mean(dev, 0)


def _rep_series(r):
    series = [keep(r, "lnGNI_R"), keep(r, "lnGNI_P")]
    for key in ("lnwR", "lnwP"):
        w = keep(r, key)
        series += [w[:, :, k] - w[:, :1, k] for k in range(w.shape[2])]
    return series


def representative_draw(r):
    """
    The draw whose paths stay closest to the median over the whole horizon,
    jointly for both countries' income and all wages. One economy per scenario,
    so every figure plots the same draw and lines within a panel are comparable.
    """
    return int(np.argmin(rank_deviation(_rep_series(r))))


def rank_deviation_of(r, idx):
    return rank_deviation(_rep_series(r))[idx]


def income_series(r):
    gR = np.exp(keep(r, "lnGNI_R") - keep(r, "lnGNI_R")[:, :1])
    gP = np.exp(keep(r, "lnGNI_P") - keep(r, "lnGNI_P")[:, :1])
    return [(gR, BLUE, "Advanced", "-"), (gP, ORANGE, "Developing", "--")]


def ai_share_series(r):
    return [(100 * keep(r, "lam_R"), BLUE, "Advanced", "-"),
            (100 * keep(r, "lam_P"), ORANGE, "Developing", "--")]


def ai_price_series(r):
    return [(np.exp(keep(r, "lnp")), INK, "World", "-")]    # p_AI = 1 at t=0


def wage_figure(results, fname):
    """Developing-country wages by labor type, relative to year 0."""
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6), sharex=True)
    t = np.arange(YEARS + 1)
    key = "lnwP"
    for i, (skey, (slab, _)) in enumerate(SIGMAS.items()):
        for j, (gkey, (glab, _)) in enumerate(SCENARIOS.items()):
            ax = axes[i, j]
            r = results[(skey, gkey)]
            w = keep(r, key)
            for k, (lab, col, ls) in enumerate(
                    zip(("$C$", "$S$", "$L$"), SKILL, ("-", "--", ":"))):
                band(ax, t, np.exp(w[:, :, k] - w[:, :1, k]), col, lab, ls, idx=r["rep"])
            ax.axhline(1, color=MUTED, lw=0.8, zorder=0)
            set_log(ax)
            ax.set_title(f"{slab}\n{glab}", color=INK)
            if j == 0:
                ax.set_ylabel("Wage relative to year 0")
            if i == 1:
                ax.set_xlabel("Years")
    axes[0, 0].legend(loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_path(fname, ext))
    plt.close(fig)


# ------------------------------------------------------------------- main ---

def summarize(results):
    lines = []
    for (skey, gkey), r in results.items():
        ok = r["ok"]
        gR = keep(r, "lnGNI_R")[:, -1] - keep(r, "lnGNI_R")[:, 0]
        gP = keep(r, "lnGNI_P")[:, -1] - keep(r, "lnGNI_P")[:, 0]
        gap0 = np.exp(keep(r, "lnGNI_R")[:, 0] - keep(r, "lnGNI_P")[:, 0])
        gapT = np.exp(keep(r, "lnGNI_R")[:, -1] - keep(r, "lnGNI_P")[:, -1])
        wP = keep(r, "lnwP")
        wR = keep(r, "lnwR")
        fallP = (wP[:, -1] < wP[:, 0])
        fallR = (wR[:, -1] < wR[:, 0])
        thP = r["theta0_P"][ok][:, 0] / r["theta0_R"][ok][:, 0]
        lines += [
            f"== sigma={skey}, growth={gkey}:  {ok.sum()}/{ok.size} draws solved"
            f"  ({r['multi_root'].sum()} with multiple calibration roots)",
            f"   income gap R/P, year 0: median {np.median(gap0):.1f}"
            f"  [2.5%,97.5%] = {np.percentile(gap0, [2.5, 97.5]).round(1)}",
            f"   income gap R/P, year {YEARS}: median {np.median(gapT):.1f}"
            f"  [2.5%,97.5%] = {np.percentile(gapT, [2.5, 97.5]).round(1)}",
            f"   share of draws where poor grows less than rich: {np.mean(gP < gR):.2f}",
            f"   share with year-{YEARS} wage below year 0, rich  (H_C, H_S, L): {fallR.mean(0).round(2)}",
            f"   share with year-{YEARS} wage below year 0, poor  (H_C, H_S, L): {fallP.mean(0).round(2)}",
            f"   poor/rich AI cost share in H_C bundle at t=0: median {np.median(thP):.2f}",
            f"   representative draw: mean |percentile - 50| over years and series"
            f" = {100 * rank_deviation_of(r, r['rep']):.1f} pts",
        ]
    return "\n".join(lines)


def income_growth_summary(results, header=""):
    """
    Year-YEARS income relative to year 0, by country, for each panel of the
    income grid figure: the representative (plotted) draw, the median across
    draws, and the 95% band. Growth is reported as a percent and a multiple.
    """
    def fmt(x):
        return f"{100 * (x - 1):7.0f}% (x{x:.2f})"

    lines = [header] if header else []
    lines.append(f"Average income (GNI per capita) at year {YEARS} relative to year 0")
    for (skey, gkey), r in results.items():
        gR, gP = [s for s, *_ in income_series(r)]
        i = r["rep"]
        lines.append(f"== sigma={skey}, growth={gkey}")
        for lab, g in (("developing", gP), ("advanced  ", gR)):
            lo, hi = np.percentile(g[:, -1], [2.5, 97.5])
            lines.append(f"   {lab}: representative draw {fmt(g[i, -1])}"
                         f" | median {fmt(np.median(g[:, -1]))}"
                         f" | 95% band [x{lo:.2f}, x{hi:.2f}]")
    return "\n".join(lines)


def write_income_growth(results, fname, header=""):
    text = income_growth_summary(results, header)
    print(text)
    with open(os.path.join(OUT, fname), "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    draws = draw_parameters(N_DRAWS, np.random.default_rng(SEED))
    results = {}
    for skey, (_, sigma) in SIGMAS.items():
        for gkey, (_, g) in SCENARIOS.items():
            print(f"solving sigma={sigma}, growth={g} ...", flush=True)
            results[(skey, gkey)] = r = simulate(sigma, g, draws)
            r["rep"] = representative_draw(r)

    grid_figure(results, income_series, "GDPpc relative to year 0",
                "outcome_income_common", hline=1)
    grid_figure(results, ai_share_series, "AI expenditure share of GDP (%)",
                "outcome_ai_share", logy=False, ymin=0)
    grid_figure(results, ai_price_series, "Price of AI services (year 0 = 1)",
                "outcome_ai_price", hline=1, legend=False)
    wage_figure(results, "outcome_wages_poor")

    text = summarize(results)
    print(text)
    with open(os.path.join(OUT, "outcome_summary.txt"), "w") as fh:
        fh.write(text + "\n")
    write_income_growth(results, "outcome_income_year25.txt",
                        "Baseline, no satiation (outcome_income_common)")
