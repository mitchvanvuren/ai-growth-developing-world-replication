# Will AI Growth Reach the Developing World? — Replication code

Code to reproduce the simulated figures in

> Daniel Björkegren, David Lagakos, and Mitchell VanVuren. "Will AI Growth Reach the
> Developing World?" NBER Working Paper 36035, 2026.
> <https://www.nber.org/papers/w36035>

The code simulates a two-country (advanced and developing) model in which AI
services, supplied on a world market, combine with three types of labor. Uncertain
parameters are drawn from the prior distributions described in Appendix A, and each
draw is solved for 25 years of AI growth.

## Quick start

Requires Python 3.13 (other recent versions should also work).

```
pip install -r requirements.txt
python run_all.py
```

This writes every figure to `output/figures/` (PDF and PNG) and a text summary of
each exercise to `output/summaries/`. A full run takes about 12 minutes on a recent
laptop. Most of that is the satiation extension; each other step takes a minute or
two.

The results are deterministic: every script uses the same 1,000 parameter draws,
generated from a fixed seed (`SEED` in `code/simulate_outcomes.py`).

## Figures

Figure numbers refer to NBER Working Paper 36035.

| Figure | File (`output/figures/`) | Script (`code/`) |
|---|---|---|
| 1 | `outcome_income_common` | `simulate_outcomes.py` |
| 2 | `outcome_income_sat_sigU0point5` | `simulate_satiation.py run` |
| 3 | `outcome_wages_poor` | `simulate_outcomes.py` |
| 4 | `outcome_wages_poor_sat_sigU0point5` | `simulate_satiation.py run` |
| 5 | `policy_year25_common` | `simulate_policy.py` |
| 6 | `policy_transfers_combined_common` | `simulate_transfers.py` |
| 7 | `policy_targeting_levels_subs_explosive_common_share0point5` | `simulate_transfers.py` |
| B1 | `outcome_income_sat_sigU15` | `simulate_satiation.py run` |
| B2 | `outcome_income_spillover` | `simulate_spillover.py` |
| B3 | `outcome_wages_poor_sat_sigU15` | `simulate_satiation.py run` |
| B4 | `outcome_ai_share` | `simulate_outcomes.py` |
| B5 | `outcome_ai_price` | `simulate_outcomes.py` |

Each script can also be run on its own from the `code/` directory, for example
`python simulate_outcomes.py`. `simulate_spillover.py` and `simulate_policy.py` cache
their solved runs in `output/cache/`; pass `--replot` to redraw a figure without
re-solving.

## Code

| File | Contents |
|---|---|
| `simulate_outcomes.py` | Model, calibration, prior draws and solver (damped Newton, vectorized across draws, with continuation in AI supply); baseline figures; plotting helpers shared by the other scripts |
| `simulate_satiation.py` | Two-sector extension with satiable preferences |
| `simulate_spillover.py` | AI productivity spillovers to TFP (frontier growth and diffusion) |
| `simulate_policy.py` | Production-side policies: complementary skills, AI subsidy, technology diffusion |
| `simulate_transfers.py` | Cash transfers: size needed to prevent divergence, and targeting by worker type |
| `pwt_country_sizes.py` | Developing/advanced population ratio used for the cash transfers (see below) |

A draw is dropped from a figure if the solver does not converge for it. The
number of solved draws in each scenario is reported in the summaries in
`output/summaries/`.

`python simulate_satiation.py check` (from `code/`) verifies that the satiation
extension reproduces the baseline when satiation is switched off: no
AI-incompatible sector and no bliss point (`PHI_U` → 0, `b_C` = 0).

### Notation

Variable names in the code differ from the paper's notation in places:

| Code | Paper | Meaning |
|---|---|---|
| `A_R`, `A_P` (`A_RATIO` = A_R/A_P) | $Z_R$, $Z_P$ | TFP of the advanced and developing country |
| `H_C`, `H_S`, `L` | $H_C$, $H_S$, $H_L$ | AI-complementary, AI-substitutable and low-skilled labor |
| `share_C` = H_C/(H_C+H_S) | — | split of skilled labor between the two skilled types |
| `rho` | $\eta_\ell$ | elasticity of substitution between labor and AI within a bundle |
| `theta` | $\theta_\ell$ | AI cost share of a bundle |
| `lna`, `lnaC`, `lnaU` (log weights $a_j$) | $\omega_{\ell}$ | weights on the equipped-labor bundles |
| `sigma` | $\sigma$ | elasticity of substitution across bundles |
| `S` | AI services ($Z_{AI}$ and compute) | world supply of AI services, growing at rate $\gamma$ |
| sectors `C`, `U` | sectors $A$, $N$ | AI-compatible and AI-incompatible goods (satiation extension) |
| `SIGMA_U` / `sigU` | $\varepsilon$ | elasticity of substitution across the two goods |
| `a` (preference weight), `b_C` | $\mu$, $b_A$ | preference parameters of the satiation extension |
| `kappa_g`, `kappa_d` | $\kappa_g$, $\kappa_d$ | spillovers to frontier TFP growth and to diffusion |
| `lnGNI_R`, `lnGNI_P` | income per capita ("GDPpc" in the figures) | labor income, plus compute income in the advanced country (real consumption in the satiation extension) |

## Country sizes (optional)

The cash-transfer exercises solve the model at the developing/advanced
population ratio of 1.43 (`POP_RATIO` in `code/simulate_transfers.py`). It is
computed by `code/pwt_country_sizes.py` from the Penn World Table, version 11.0
(Feenstra, Inklaar and Timmer, 2015, "The Next Generation of the Penn World Table,"
*American Economic Review* 105(10); <https://www.rug.nl/ggdc/productivity/pwt/>).
To rerun it, download `pwt110.dta` from the PWT website into `data/` and run

```
python code/pwt_country_sizes.py
```

Running it is not needed to reproduce the figures.

## Citation

```bibtex
@techreport{bjorkegren2026ai,
  title       = {Will {AI} Growth Reach the Developing World?},
  author      = {Bj{\"o}rkegren, Daniel and Lagakos, David and VanVuren, Mitchell},
  institution = {National Bureau of Economic Research},
  type        = {Working Paper},
  number      = {36035},
  year        = {2026}
}
```

## License

The code is released under the MIT License (see `LICENSE`).
