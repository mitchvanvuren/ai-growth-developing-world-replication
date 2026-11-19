"""
Two-sector, satiable extension of simulate_outcomes.py. Same draws, priors,
calibration targets and continuation as the baseline; the poor country shares
the rich country's technology (a_{j,P} = a_{j,R}).

Adds the AI-incompatible sector S_U and the paper's satiable preferences

    U = [ a (C_C^k - k b_C^{1/s_U} C_C) + (1-a) C_U^k ]^{1/k},   k = (s_U-1)/s_U

(b_U = 0). Sector C is the baseline production structure. Sector U uses labor
only (alpha_{j,U} = 1) and no H_C (a_{H_C,U} = 0):

    Y_U = A_c ( sum_j a_{j,U} N_{j,U}^{(s-1)/s} )^{s/(s-1)}

Labor is mobile across sectors within a country. S_C is traded and is the
numeraire (the poor country pays for AI with it); S_U is non-traded, so each
country has its own p_U and the countries remain linked only through p_AI.

Consumer FOC:  C_C^{-1/s_U} = b_C^{1/s_U} + (1-a)/a * C_U^{-1/s_U} / p_U,
with C_U = Y_U and C_C = Y_C + p_AI (S_own - AI_own).

Satiation (b_C > 0). As C_C approaches the bliss point 1/b_C, C-goods become
worthless relative to U-goods: p_U and the C-unit wages of H_S and L diverge.
The bliss point is reached at a finite S, after which each country is in one of
these modes:
  0  interior: the equations above.
  1  satiated: C_C = 1/b_C. H_S and L have left sector C (their C-unit wage is
     unbounded), so those bundles are produced with AI alone. Sector-C output is
     capped by demand, so unit cost may fall below the price (a rent) instead of
     zero profit; the H_C wage clears the H_C market.
  2  satiated with no home C production (rich only): AI receipts from the poor
     country cover the bliss point on their own; the excess is discarded.
All compute is still sold (inelastic supply) and p_AI clears the world market,
so after the rich country satiates its surplus AI flows to the poor country.
Once both countries are satiated, real allocations are fixed (C_C at bliss, all
H_S and L in S_U) and the draw is frozen.

The path is solved in stretches that each hold a different variable fixed (see
simulate2): S far from bliss, p_U^c while country c approaches bliss (p_U^c
diverges at a finite S), and p_AI while the rich country is satiated (p_AI is
then very steep in S). The rich satiation point S* is solved directly as
mode 1 with zero rent in sector C. Results are interpolated onto the yearly grid.

Calibration (rich country at p_AI = 1, on top of the baseline targets):
  * a fraction PHI_U of H_S and of L work in S_U, all H_C in S_C. a_{j,C},
    alpha_j and wages are calibrated exactly as in the baseline, using sector-C
    employment; a_{j,U} is matched to the same wages.
  * b_C from HEADROOM: 1/b_C = HEADROOM * C_{C,R} at t=0 (inf => b_C = 0).
  * a from the rich consumer's FOC.
The rich consumer's C_C includes AI receipts from the poor country, so a, b_C
and the poor country's t=0 equilibrium are found by a short fixed point.

Income is reported in real terms: a chained Fisher index of each country's
consumption (C_C, C_U), computed on the continuation grid in U-good prices
(p_C/p_U, 1), which stay finite at satiation, and anchored at year-0 income in
C units so levels are comparable across countries. Wages are deflated by the
implied consumer price index; the satiated real H_C wage is zero.

Unknowns (13 per draw): ln p_AI, and per country ln w_j (3), ln Y_C, ln Y_U,
ln p_U. In modes 1 and 2 the unknowns that no longer matter are held fixed.

Outputs, one set per entry of SIGMA_US below (sigma_U = 0.5 and 1.5), at PHI_U
and HEADROOM below: outcome_income_sat_<tag> and outcome_wages_poor_sat_<tag>
(output/figures/) and outcome_summary_sat_<tag>.txt (output/summaries/).

Draws are dropped from the figures (and counted in the summary) if the
calibration or any solve fails, or if the poor country would reach its bliss
point before the rich country, a case the continuation does not handle.

Usage:
    python simulate_satiation.py run                # the satiation exercises
    python simulate_satiation.py check              # a -> 1, b_C = 0 vs baseline
"""

import argparse
import os
import time
import numpy as np
from scipy.optimize import root

import simulate_outcomes as so
from simulate_outcomes import lse, ln_bundle_price

PHI_U = 0.3             # share of H_S and of L employed in S_U, rich country, t=0
HEADROOM = 1.5          # 1 / (b_C C_{C,R}) at t=0; inf => insatiable (b_C = 0)
SIGMA_U = 1.5           # default elasticity of substitution across sectors in simulate2
# file tag -> sigma_U, one run each: 0.5 (main text) and 1.5 (appendix)
SIGMA_US = {"sigU15": 1.5, "sigU0point5": 0.5}
OUT = so.OUT            # summary .txt files; figures go via so.fig_path
NINF = -np.inf

SOLVED = 1e-8           # max |residual| for a solved state
RENT_TOL = 1e-6         # ln unit cost of C above which satiated mode 1 is rejected
HYBR_MAX_ROWS = 50      # rows per solve that may fall back to scipy's hybr
GAP_HANDOFF = 0.05      # bliss gap 1 - (b_C C_C)^{1/s_U} at which to step in p_U instead of S
GAP_DONE = 1e-4        # bliss gap treated as arrival if the approach stalls
PU_SPAN = 10.0          # rise in ln p_U^c that completes the approach to bliss (gap ~ 1e-6)
DLNS_TARGET = 0.02      # step in ln S aimed for when stepping in another variable
MOBILE = np.array([False, True, True])     # H_S and L can work in S_U


# ----------------------------------------------------------- equilibrium ---

def country_eq2(blk, lnp, lnS_own, c, par, mode=None, hold=None, extra=0.0):
    """
    Residuals and quantities for one country. blk = [ln w (3), ln Y_C, ln Y_U, ln p_U].
    lnp is the AI price this country's firms pay; extra is a transfer to C_C in C units.
    """
    n = blk.shape[0]
    mode = np.zeros(n, int) if mode is None else mode
    hold = blk if hold is None else hold
    lnw, lnYC, lnYU, lnpU = blk[:, :3], blk[:, 3], blk[:, 4], blk[:, 5]
    lnA, lnN = par["lnA_" + c], par["lnN_" + c]
    sigma, rho, sU = par["sigma"], par["rho"], par["sigU"]
    lnaC, lnaU, la, l1a = par["lnaC"], par["lnaU"], par["la"], par["l1a"]
    sat = mode >= 1

    lnwC = np.where(sat[:, None] & MOBILE, np.inf, lnw)     # satiated: AI-only bundles
    lnP = ln_bundle_price(lnwC, lnp[:, None], la, l1a, rho)
    zpC = lse(sigma * lnaC + (1 - sigma) * lnP) - (1 - sigma) * lnA
    zpU = lse(sigma * lnaU + (1 - sigma) * lnw) - (1 - sigma) * (lnA + lnpU)
    lnc = np.where(sat, zpC / (1 - sigma), 0.0)              # ln unit cost of C

    lnX = (lnYC[:, None] + (sigma - 1) * lnA + sigma * lnaC - sigma * lnP
           + sigma * lnc[:, None])
    lnNC = lnX + rho * la + rho * (lnP - lnwC)
    lnNU = lnYU[:, None] + (sigma - 1) * lnA + sigma * lnaU + sigma * (lnpU[:, None] - lnw)
    lm = np.logaddexp(lnNC, lnNU) - lnN
    lnAI = np.where((mode == 2)[:, None], NINF,
                    lnX + rho * l1a + rho * (lnP - lnp[:, None]))

    AI = np.where(mode == 2, 0.0, np.exp(lse(lnAI)))
    YC = np.where(mode == 2, 0.0, np.exp(lnYC))
    lnCC = np.log(YC + np.exp(lnp) * (np.exp(lnS_own) - AI) + extra)
    # FOC as the log marginal-utility gap, linear in ln p_U and finite up to bliss
    foc = (np.log(np.exp(-lnCC / sU) - par["bpow"])
           - (par["lnodds_inv"] - lnYU / sU - lnpU))

    d = blk - hold
    res = np.select(
        [mode[:, None] == 0, mode[:, None] == 1],
        [np.column_stack([zpC, zpU, lm, foc]),
         np.column_stack([lnNC[:, 0] - lnN[:, 0], lnCC - par["lnbliss"],
                          d[:, 1], d[:, 2], d[:, 4], d[:, 5]])],
        d)
    theta = np.exp(rho * l1a + (1 - rho) * (lnp[:, None] - lnP))
    return dict(res=res, lnAI=lnAI, lnCC=lnCC, lnc=lnc, theta=theta)


def countries(x, lnS, par, mR=None, mP=None, hold=None):
    """
    Both countries at x = [ln p_AI, R block, P block]. AI subsidy (lnwedge_P =
    ln(1 - tau) < 0): poor-country firms pay (1 - tau) p_AI, and the rich country
    pays sub = tau p_AI AI_P out of its C consumption. Returns R, P, sub.
    """
    hold = x if hold is None else hold
    lnp = x[:, 0]
    P = country_eq2(x[:, 7:13], lnp + par["lnwedge_P"], np.full_like(lnp, NINF), "P", par,
                    mP, hold[:, 7:13])
    sub = -np.expm1(par["lnwedge_P"]) * np.exp(lnp + lse(P["lnAI"]))
    R = country_eq2(x[:, 1:7], lnp, lnS, "R", par, mR, hold[:, 1:7], extra=-sub)
    return R, P, sub


def residuals2(x, lnS, par, mR=None, mP=None, hold=None):
    R, P, _ = countries(x, lnS, par, mR, mP, hold)
    world = lse(np.concatenate([R["lnAI"], P["lnAI"]], -1)) - lnS
    return np.column_stack([world, R["res"], P["res"]])


def sub_par(par, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) and v.ndim else v) for k, v in par.items()}


def newton_fn(F, x0, maxit=40, tol=so.TOL):
    """
    Damped Newton for F(x_rows, idx) -> (len(idx), k), vectorized across rows.
    Only rows that are neither converged nor stalled are iterated.
    """
    x = x0.copy()
    n, k = x.shape
    with np.errstate(all="ignore"):
        f = F(x, np.arange(n))
    nrm = np.max(np.abs(f), 1)
    nrm = np.where(np.isfinite(nrm), nrm, np.inf)
    live = np.ones(n, bool)
    h = 1e-7
    for _ in range(maxit):
        act = np.where(live & (nrm > tol))[0]
        if not act.size:
            break
        xa, fa, na = x[act], f[act], nrm[act]
        J = np.empty((act.size, k, k))
        with np.errstate(all="ignore"):
            for i in range(k):
                xp = xa.copy()
                xp[:, i] += h
                J[:, :, i] = (F(xp, act) - fa) / h
        J = np.where(np.isfinite(J), J, 0.0)
        rhs = -np.where(np.isfinite(fa), fa, 0.0)
        try:
            dx = np.linalg.solve(J, rhs[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            dx = np.stack([np.linalg.lstsq(J[i], rhs[i], rcond=None)[0]
                           for i in range(act.size)])
        dx = np.where(np.isfinite(dx), dx, 0.0)
        step = np.ones(act.size)
        for _ in range(30):
            xn = xa + step[:, None] * dx
            with np.errstate(all="ignore"):
                fn = F(xn, act)
            nn = np.max(np.abs(fn), 1)
            bad = ~(np.isfinite(nn) & (nn < na))
            if not bad.any():
                break
            step = np.where(bad, step / 2, step)
        acc = np.isfinite(nn) & (nn < na)
        x[act[acc]], f[act[acc]], nrm[act[acc]] = xn[acc], fn[acc], nn[acc]
        live[act[~acc]] = False
    return x, nrm


# ------------------------------------------------------------ continuation ---
#
# Path states are y = [ln S, x] (14 columns). Each stretch of the path holds one
# column fixed and solves for the other 13, so ln S is an output wherever it is
# a poor parameter: near country c's bliss point p_U^c diverges at a finite S,
# and once the rich country is satiated p_AI is very steep in S.

YS, YP, YPU_R, YPU_P, YYC_R = 0, 1, 7, 13, 5    # columns of y


def solve_fixed(rows, yg, f, par, mR, mP):
    """Solve `rows` with column f of y held at yg[:, f]; returns y and max |residual|."""
    p = sub_par(par, rows)
    hold = yg[:, 1:]

    def full(z, i):
        return np.concatenate([z[:, :f], yg[i, f][:, None], z[:, f:]], 1)

    def F(z, i):
        y = full(z, i)
        return residuals2(y[:, 1:], y[:, 0], sub_par(p, i), mR[i], mP[i], hold[i])

    free = np.delete(yg, f, 1)
    z, nrm = newton_fn(F, free)
    # Newton can stall where the system is badly conditioned; retry those rows
    # with Powell's hybrid method
    for r in np.where(nrm > SOLVED)[0][:HYBR_MAX_ROWS]:
        i = np.array([r])
        with np.errstate(all="ignore"):
            if not np.all(np.isfinite(F(free[i], i))):
                continue
            sol = root(lambda v: np.nan_to_num(F(v[None], i)[0], nan=1e6, posinf=1e6,
                                               neginf=-1e6),
                       free[r], method="hybr", options=dict(xtol=1e-13))
            nr = np.max(np.abs(F(sol.x[None], i)))
        if np.isfinite(nr) and nr < nrm[r]:
            z[r], nrm[r] = sol.x, nr
    return full(z, np.arange(len(rows))), nrm


def state_info(y, par, mR, mP):
    """Rich ln unit cost of C, and each country's bliss gap 1 - (b_C C_C)^{1/s_U}."""
    with np.errstate(all="ignore"):
        R, P, _ = countries(y[:, 1:], y[:, 0], par, mR, mP)
        gap = lambda d: -np.expm1((d["lnCC"] - par["lnbliss"]) / par["sigU"])
        return dict(lnc_R=R["lnc"], gap_R=gap(R), gap_P=gap(P))


def solve_switch(rows, yg, par):
    """
    The rich satiation point S*: mode 1 (satiated) with zero rent in sector C,
    ln c_R = 0, which adds one equation and frees ln S. Returns y and success.
    """
    p, hold = sub_par(par, rows), yg[:, 1:]
    one, zero = np.ones(len(rows), int), np.zeros(len(rows), int)

    def F(y, i):
        pi = sub_par(p, i)
        res = residuals2(y[:, 1:], y[:, 0], pi, one[i], zero[i], hold[i])
        lnc = country_eq2(y[:, 2:8], y[:, 1], y[:, 0], "R", pi, one[i])["lnc"]
        return np.column_stack([res, lnc])
    y, nrm = newton_fn(F, yg)
    return y, nrm < SOLVED


def step(rows, yg, f, par, mR, mP):
    """
    One solve at fixed column f. A satiated rich country whose home C output
    vanishes (or cannot be solved) moves to mode 2. Returns y, success, rich mode.
    """
    y, nrm = solve_fixed(rows, yg, f, par, mR, mP)
    p = sub_par(par, rows)
    ok = (nrm < SOLVED) & ~((mR == 1) & (state_info(y, p, mR, mP)["lnc_R"] > RENT_TOL))
    mR = mR.copy()
    i = np.where((mR == 1) & (~ok | (y[:, YYC_R] < p["lnbliss"] - 20)))[0]
    if i.size:
        y2, n2 = solve_fixed(rows[i], yg[i], f, par, np.full(i.size, 2), mP[i])
        lnwd = p["lnwedge_P"][i] if np.ndim(p["lnwedge_P"]) else p["lnwedge_P"]
        good = (n2 < SOLVED) & (y2[:, YP] + lnwd + y2[:, YS] >= p["lnbliss"][i] - 1e-9)
        y[i[good]], ok[i[good]], mR[i[good]] = y2[good], True, 2
    return y, ok, mR


def march(rows, y0, f, d0, dmin, dmax, target, par, mR, mP, stop, lnS_end, rec):
    """
    Step column f of y by d (adapted so ln S moves by about `target`) from y0 for
    `rows` until stop(y, mR, mP, rows) holds or ln S passes lnS_end; solved states
    are appended to rec. Status per row: 1 stopped, 2 reached the horizon, 0 failed.
    """
    n = len(y0)
    y, yprev, mR = y0.copy(), y0.copy(), mR.copy()
    d, dprev = np.zeros(n), np.zeros(n)
    d[rows] = d0
    status = np.full(n, -1)
    act = np.asarray(rows)
    while act.size:
        has = dprev[act] != 0
        ratio = np.where(has, d[act] / np.where(has, dprev[act], 1.0), 0.0)
        yg = y[act] + (y[act] - yprev[act]) * ratio[:, None]      # secant predictor
        yg[:, f] = y[act, f] + d[act]
        ys, ok, mRn = step(act, yg, f, par, mR[act], mP[act])
        bad = act[~ok]
        d[bad] /= 2
        status[bad[np.abs(d[bad]) < dmin]] = 0
        good, ys, mRn = act[ok], ys[ok], mRn[ok]
        dlnS = ys[:, YS] - y[good, YS]
        yprev[good], dprev[good] = y[good], d[good]
        y[good], mR[good] = ys, mRn
        for k, r in enumerate(good):
            rec[r].append((ys[k].copy(), mRn[k], mP[r]))
        d[good] = np.sign(d0) * np.clip(np.abs(d[good]) * target
                                        / np.maximum(np.abs(dlnS), 1e-12), dmin, dmax)
        if good.size:
            status[good[stop(ys, mRn, mP[good], good)]] = 1
        status[good[ys[:, YS] >= lnS_end[good]]] = 2
        status[good[dlnS < -1e-10]] = 0                          # S must rise
        act = act[status[act] < 0]
    return y, mR, status


# ----------------------------------------------------------- calibration ---

def calibrate2(sigma, draws, phi_U, headroom, sigU, a_ratio=None):
    rho, theta0 = draws["rho"], draws["theta0"]
    n = rho.shape[0]
    lnN = so.endowments(draws["share_C"])
    lnA_R, lnA_P = 0.0, -np.log(so.A_RATIO[sigma] if a_ratio is None else a_ratio)

    # sector employment in R: all H_C in C, a fraction phi_U of H_S and L in U
    with np.errstate(divide="ignore"):
        lnphi = np.log(np.array([0.0, phi_U, phi_U]))
        ln1mphi = np.log(np.array([1.0, 1 - phi_U, 1 - phi_U]))
    lnNC_R, lnNU_R = lnN["R"] + ln1mphi, lnN["R"] + lnphi

    cR = so.calibrate_country(lnA_R, lnNC_R, rho, sigma, theta0=theta0)
    lnw = cR["lnw"]

    # sector U weights from its wage bill shares at the same wages
    bill = lnw + lnNU_R
    raw = (bill - lse(bill)[:, None] + (sigma - 1) * lnw) / sigma
    lnaU = raw - lse(raw)[:, None]
    lnpU = lse(sigma * lnaU + (1 - sigma) * lnw) / (1 - sigma) - lnA_R
    lnYU = lse(bill) - lnpU
    lnYC = cR["lnY"]
    lnAI_R = np.log(cR["theta"]) + cR["lns"] + lnYC[:, None]   # p = 1

    par = dict(rho=rho, sigma=sigma, sigU=sigU, la=cR["la"], l1a=cR["l1a"],
               lnA_R=lnA_R, lnA_P=lnA_P, lnaC=cR["lna"], lnaU=lnaU,
               lnN_R=lnN["R"], lnN_P=lnN["P"], lnwedge_P=0.0)
    xR = np.column_stack([lnw, lnYC, lnYU, lnpU])
    xP = np.column_stack([lnw + lnA_P, lnYC + lnA_P, lnYU + lnA_P, lnpU])
    lnp0 = np.zeros(n)

    # fixed point: rich C_C includes the poor country's AI payments
    AI_P = np.zeros(n)
    for it in range(50):
        CC_R = np.exp(lnYC) + AI_P
        par["bpow"] = np.zeros(n) if np.isinf(headroom) else (headroom * CC_R) ** (-1 / sigU)
        par["lnodds_inv"] = lnpU + np.log(CC_R ** (-1 / sigU) - par["bpow"]) + lnYU / sigU
        with np.errstate(divide="ignore"):
            par["lnbliss"] = -sigU * np.log(par["bpow"])      # +inf when b_C = 0

        def FP(y, i):
            return country_eq2(y, lnp0[i], np.full(len(i), NINF), "P", sub_par(par, i))["res"]
        xP, nP = newton_fn(FP, xP, maxit=100)
        with np.errstate(all="ignore"):
            AI_P_new = np.exp(lse(country_eq2(xP, lnp0, np.full(n, NINF), "P", par)["lnAI"]))
        done = np.nanmax(np.abs(AI_P_new - AI_P) / np.maximum(AI_P_new, 1e-300)) < 1e-12
        AI_P = AI_P_new
        if done:
            break

    lnS0 = np.log(np.exp(lse(lnAI_R)) + AI_P)
    x0 = np.column_stack([lnp0, xR, xP])
    with np.errstate(all="ignore"):
        F0 = np.max(np.abs(residuals2(x0, lnS0, par)), 1)
        thetaP = country_eq2(xP, lnp0, np.full(n, NINF), "P", par)["theta"]
    ok = cR["ok"] & (nP < 1e-9) & (F0 < 1e-7)
    diag = dict(theta0_R=cR["theta"], theta0_P=thetaP, multi_root=cR["n_roots"] > 1,
                b_C=np.where(par["bpow"] > 0, par["bpow"] ** sigU, 0.0),
                a=1 / (1 + np.exp(par["lnodds_inv"])), fp_iters=it + 1, fp_done=done)
    return par, x0, lnS0, ok, diag


# ------------------------------------------------------------- simulation ---

def simulate2(sigma, growth, draws, phi_U=PHI_U, headroom=HEADROOM, sigU=SIGMA_U,
              a_ratio=None, policy=None, policy_steps=20):
    """
    a_ratio: A_R / A_P (default so.A_RATIO[sigma]). policy: optional f(par0, s) -> dict
    of entries of par (lnN_P, lnA_P, lnwedge_P) at dose s in [0, 1], as in
    so.simulate. Calibration, preferences (a, b_C) and the world AI supply path
    stay at the baseline; the policy is phased in at t=0 (interior, both
    countries unsatiated) by continuation in s before the time path.

    The path in four stretches, each holding a different column fixed:
      1. interior, stepping in ln S on the baseline grid, until the rich
         country is within GAP_HANDOFF of its bliss point;
      2. rich approaching bliss, stepping up in ln p_U^R by PU_SPAN, which ends
         at the satiation point S*;
      3. rich satiated (mode 1, then 2), stepping down in ln p_AI, until the
         poor country is within GAP_HANDOFF of its bliss point;
      4. poor approaching bliss, stepping up in ln p_U^P by PU_SPAN, which ends
         at S**, after which both countries are satiated and the draw is frozen.
    Each stretch ends early once ln S passes the horizon. Results are put on
    the yearly grid by interpolation in ln S.
    """
    par, x, lnS0, ok, diag = calibrate2(sigma, draws, phi_U, headroom, sigU, a_ratio)
    n = x.shape[0]
    total = so.YEARS * np.log(1 + growth)
    per_year = int(np.ceil(np.log(1 + growth) / so.MAX_DLNS))
    ds = total / (so.YEARS * per_year)
    lnS_end = lnS0 + total
    y = np.column_stack([lnS0, x])
    mR, mP = np.zeros(n, int), np.zeros(n, int)
    if policy is not None:
        par0 = dict(par)
        for s in np.arange(1, policy_steps + 1) / policy_steps:
            par.update(policy(par0, s))
            y, nrm = solve_fixed(np.arange(n), y, YS, par, mR, mP)
            ok &= nrm < SOLVED
    rec = [[(y[r].copy(), 0, 0)] for r in range(n)]

    def gap_below(c):
        return lambda ys, a, b, r: state_info(ys, sub_par(par, r), a, b)["gap_" + c] < GAP_HANDOFF

    def rose_by(col, start):
        return lambda ys, a, b, r: ys[:, col] >= start[r] + PU_SPAN

    rows = np.where(ok)[0]
    # 1. interior, stepping in ln S
    y, mR, st = march(rows, y, YS, ds, ds / 64, ds, ds, par, mR, mP,
                      gap_below("R"), lnS_end, rec)
    rows = rows[st[rows] != 2]           # near bliss, or stuck: approach in p_U^R
    with np.errstate(all="ignore"):
        poor_first = state_info(y[rows], sub_par(par, rows), mR[rows], mP[rows])["gap_P"] < GAP_HANDOFF
    ok[rows[poor_first]] = False         # not handled: poor satiates before rich
    n_poor_first = int(poor_first.sum())
    rows = rows[~poor_first]
    # 2. rich approaching bliss, stepping up in ln p_U^R
    y, mR, st = march(rows, y, YPU_R, 0.05, 1e-5, 1.0, DLNS_TARGET, par, mR, mP,
                      rose_by(YPU_R, y[:, YPU_R].copy()), lnS_end, rec)
    ok[rows[st[rows] == 0]] = False
    rows = rows[st[rows] == 1]
    # the switch point S* itself; drop approach states beyond it
    with np.errstate(all="ignore"):
        ysw, good = solve_switch(rows, y[rows], par)
    ok[rows[~good]] = False
    rows, ysw = rows[good], ysw[good]
    y[rows], mR[rows] = ysw, 1
    for k, r in enumerate(rows):
        rec[r] = [s_ for s_ in rec[r] if s_[0][YS] < ysw[k, YS]] + [(ysw[k].copy(), 1, 0)]
    # 3. rich satiated, stepping down in ln p_AI
    y, mR, st = march(rows, y, YP, -1e-3, 1e-7, 0.1, DLNS_TARGET, par, mR, mP,
                      gap_below("P"), lnS_end, rec)
    ok[rows[st[rows] == 0]] = False
    rows = rows[st[rows] == 1]
    # 4. poor approaching bliss, stepping up in ln p_U^P; failing within
    #    GAP_DONE of bliss counts as arriving (outcomes are frozen there anyway)
    y, mR, st = march(rows, y, YPU_P, 0.05, 1e-5, 1.0, DLNS_TARGET, par, mR, mP,
                      rose_by(YPU_P, y[:, YPU_P].copy()), lnS_end, rec)
    with np.errstate(all="ignore"):
        near = state_info(y[rows], sub_par(par, rows), mR[rows], mP[rows])["gap_P"] < GAP_DONE
    n_near = int(np.sum((st[rows] == 0) & near))
    st[rows[(st[rows] == 0) & near]] = 1
    ok[rows[st[rows] == 0]] = False
    rows = rows[st[rows] == 1]
    for r in rows:                       # both satiated: frozen
        yr = y[r].copy()
        yr[YS] += 1e-9
        rec[r].append((yr, mR[r], 1))

    grid = lnS0[:, None] + total * np.arange(so.YEARS + 1)[None, :] / so.YEARS
    out = outcomes2(rec, grid, par)
    out.update(diag, ok=ok, par=par, n_states=np.array([len(s) for s in rec]),
               n_poor_first=n_poor_first, n_near_bliss=n_near)
    return out


def fisher_real(lnCC, lnCU, lnq):
    """ln of chained Fisher quantity index of (C_C, C_U) at prices (q, 1); 0 at t=0."""
    e = lambda c, u, q: np.logaddexp(q + c, u)         # ln(q C_C + C_U)
    a, b = slice(None, -1), slice(1, None)
    lg = 0.5 * (e(lnCC[:, b], lnCU[:, b], lnq[:, a]) - e(lnCC[:, a], lnCU[:, a], lnq[:, a])
                + e(lnCC[:, b], lnCU[:, b], lnq[:, b]) - e(lnCC[:, a], lnCU[:, a], lnq[:, b]))
    return np.concatenate([np.zeros((lnCC.shape[0], 1)), np.cumsum(lg, 1)], 1)


def satiated_U(c, par):
    """ln Y_U and U-unit wages with all H_S and L in S_U (H_C wage: -inf)."""
    sigma, lnA, lnN, lnaU = par["sigma"], par["lnA_" + c], par["lnN_" + c], par["lnaU"]
    lnYU = lnA + sigma / (sigma - 1) * lse(lnaU + (sigma - 1) / sigma * lnN)
    lnwU = (lnYU[:, None] + (sigma - 1) * lnA + sigma * lnaU - lnN) / sigma
    lnwU[:, 0] = NINF
    return lnYU, lnwU


def to_grid(v, xd, xg):
    """Interpolate each row of v (on ln S points xd) to xg; -inf survives."""
    w = np.maximum(v, -1e3)
    res = np.stack([np.interp(xg[r], xd[r], w[r]) for r in range(len(v))])
    return np.where(res < -900, NINF, res)


def outcomes2(rec, grid, par):
    n, K = len(rec), max(len(s) for s in rec)
    Y = np.empty((n, K, 14))
    M = np.empty((n, K, 2), int)
    for r, seq in enumerate(rec):
        for k in range(K):
            yr, a, b = seq[min(k, len(seq) - 1)]
            Y[r, k], M[r, k] = yr, (a, b)
    pf = sub_par(par, np.repeat(np.arange(n), K))
    lnS, lnp = Y[:, :, YS], Y[:, :, YP]
    k_at = np.stack([np.searchsorted(lnS[r], grid[r], "right") - 1 for r in range(n)])
    pick = lambda a: np.take_along_axis(a, np.clip(k_at, 0, K - 1), 1)
    out = dict(lnp=to_grid(lnp, lnS, grid), modeR=pick(M[:, :, 0]), modeP=pick(M[:, :, 1]))
    with np.errstate(all="ignore"):
        eqR, eqP, sub = countries(Y[:, :, 1:].reshape(n * K, -1), lnS.reshape(-1), pf,
                                  M[:, :, 0].reshape(-1), M[:, :, 1].reshape(-1))
        out["lnsub"] = to_grid(np.log(sub).reshape(n, K), lnS, grid)    # C units
    for k, (c, sl, eq) in enumerate((("R", slice(2, 8), eqR), ("P", slice(8, 14), eqP))):
        blk, sat = Y[:, :, sl], M[:, :, k] >= 1
        lnCC = eq["lnCC"].reshape(n, K)
        lnw, lnYU, lnpU = blk[:, :, :3], blk[:, :, 4], blk[:, :, 5]
        lnYU_sat, lnwU_sat = satiated_U(c, par)
        lnCC = np.where(sat, par["lnbliss"][:, None], lnCC)
        lnCU = np.where(sat, lnYU_sat[:, None], lnYU)
        lnq = np.where(sat, NINF, -lnpU)                     # ln p_C / p_U
        lnwU = np.where(sat[:, :, None], lnwU_sat[:, None, :], lnw - lnpU[:, :, None])
        with np.errstate(invalid="ignore"):
            nomU = np.logaddexp(lnq + lnCC, lnCU)            # income in U units
            real = (nomU[:, :1] + lnpU[:, :1]) + fisher_real(lnCC, lnCU, lnq)
            lnwr = lnwU - (nomU - real)[:, :, None]
            nomC = np.where(sat, np.nan, nomU + lnpU)
        out.update({
            f"lnGNI_{c}": to_grid(real, lnS, grid),
            f"lnGNInom_{c}": to_grid(nomC, lnS, grid),
            f"lnw{c}": np.stack([to_grid(lnwr[:, :, j], lnS, grid) for j in range(3)], -1),
            f"lnCC_{c}": to_grid(lnCC, lnS, grid),
            f"shareU_{c}": to_grid(np.exp(lnCU - nomU), lnS, grid),
        })
    return out


# ------------------------------------------------------------------- main ---

def subset(draws, m):
    return {k: v[:m] for k, v in draws.items()}


def check(m=200):
    """Check: a -> 1 (PHI_U -> 0), b_C = 0 must reproduce the baseline run of
    simulate_outcomes.py."""
    draws = subset(so.draw_parameters(so.N_DRAWS, np.random.default_rng(so.SEED)), m)
    for skey, (_, sigma) in so.SIGMAS.items():
        for gkey, (_, g) in so.SCENARIOS.items():
            b = so.simulate(sigma, g, draws)
            # sigU = 0.5: at sigU > 1 the vanishing S_U still props up H_S and L
            # wages once they have collapsed (ln w < -8, comp/explosive), so
            # those wages need not match the baseline even as PHI_U -> 0
            s = simulate2(sigma, g, draws, phi_U=1e-7, headroom=np.inf, sigU=0.5)
            ok = b["ok"] & s["ok"]
            d = {k: np.max(np.abs(b[k][ok] - s[k][ok]))
                 for k in ("lnp", "lnwR", "lnwP", "lnGNI_R", "lnGNI_P")}
            d["real-nom"] = max(np.max(np.abs(s[f"lnGNI_{c}"] - s[f"lnGNInom_{c}"])[ok])
                                for c in "RP")
            print(f"{skey:5s} {gkey:9s} ok base {b['ok'].sum()}/{m}, two-sector "
                  f"{s['ok'].sum()}/{m}; max |diff|: "
                  + ", ".join(f"{k} {v:.1e}" for k, v in d.items()), flush=True)


def satiation_summary(r):
    ok = r["ok"]
    lines = []
    for c, key in (("R", "modeR"), ("P", "modeP")):
        sat = r[key][ok] >= 1
        ever = sat[:, -1]
        yr = np.argmax(sat, 1)[ever]
        lines.append(f"   {c} satiated by year {so.YEARS}: {ever.mean():.2f}"
                     + (f"; year reached: median {np.median(yr):.0f}, "
                        f"[2.5%,97.5%] = {np.percentile(yr, [2.5, 97.5]).round(0)}" if ever.any() else ""))
    lines.append(f"   rich with no home C production (mode 2) by year {so.YEARS}: "
                 f"{np.mean(r['modeR'][ok][:, -1] == 2):.2f}")
    lines.append(f"   draws dropped because the poor country satiates first: {r['n_poor_first']}")
    lines.append(f"   draws whose final approach stalled within {GAP_DONE:g} of bliss"
                 f" (treated as arrived): {r['n_near_bliss']}")
    lines.append(f"   calibration fixed point: {r['fp_iters']} iterations,"
                 f" converged: {bool(r['fp_done'])}")
    return "\n".join(lines)


def run(tag, sigU):
    os.makedirs(OUT, exist_ok=True)
    draws = so.draw_parameters(so.N_DRAWS, np.random.default_rng(so.SEED))
    results = {}
    for skey, (_, sigma) in so.SIGMAS.items():
        for gkey, (_, g) in so.SCENARIOS.items():
            t0 = time.time()
            r = simulate2(sigma, g, draws, sigU=sigU)
            r["rep"] = so.representative_draw(r)
            results[(skey, gkey)] = r
            print(f"{skey} {gkey}: {r['ok'].sum()}/{r['ok'].size} solved, "
                  f"{time.time() - t0:.0f}s", flush=True)
    so.grid_figure(results, so.income_series, "GDPpc relative to year 0",
                   f"outcome_income_sat_{tag}", hline=1)
    so.wage_figure(results, f"outcome_wages_poor_sat_{tag}")
    text = f"PHI_U={PHI_U}, HEADROOM={HEADROOM}, SIGMA_U={sigU}\n" + so.summarize(results)
    for (skey, gkey), r in results.items():
        ok = r["ok"]
        text += (f"\n-- {skey}/{gkey}: S_U expenditure share R year 0 / {so.YEARS}: "
                 f"{np.median(r['shareU_R'][ok, 0]):.2f} / {np.median(r['shareU_R'][ok, -1]):.2f}"
                 f"; P: {np.median(r['shareU_P'][ok, 0]):.2f} / {np.median(r['shareU_P'][ok, -1]):.2f}")
        for c in "RP":
            frac = np.exp(r[f"lnCC_{c}"][ok]) * r["b_C"][ok, None]
            text += (f"\n   C_C/bliss {c}, year 0 / {so.YEARS}: median "
                     f"{np.median(frac[:, 0]):.3f} / {np.median(frac[:, -1]):.3f}")
        text += "\n" + satiation_summary(r)
    print(text)
    with open(os.path.join(OUT, f"outcome_summary_sat_{tag}.txt"), "w") as fh:
        fh.write(text + "\n")
    so.write_income_growth(results, f"outcome_income_year25_sat_{tag}.txt",
                           f"Satiation, PHI_U={PHI_U}, HEADROOM={HEADROOM}, SIGMA_U={sigU}"
                           f" (outcome_income_sat_{tag})")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "run"])
    ap.add_argument("--draws", type=int, default=200, help="draws used by check")
    args = ap.parse_args()
    if args.mode == "check":
        check(args.draws)
    else:
        for tag, sigU in SIGMA_US.items():
            run(tag, sigU)
