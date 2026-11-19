"""
Representative country sizes for the cash-transfer experiments
(simulate_transfers.POP_RATIO), from Penn World Table 11.0.

Countries are split at CUTOFF GDP per capita (cgdpe / pop): at or above is
"advanced", below is "developing". CUTOFF is set just below China's GDP per
capita, so China, at the AI frontier, is advanced.
Prints each group's population and GDP per capita, the developing / advanced
population ratio, and the same split at a few other cutoffs for comparison.

Requires the Penn World Table 11.0 Stata file pwt110.dta (see README.md); by
default it is read from data/pwt110.dta in the repository root.

Usage: python code/pwt_country_sizes.py [path to pwt110.dta] [year]
"""

import os
import sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "pwt110.dta")
YEAR = int(sys.argv[2]) if len(sys.argv) > 2 else 2023
VAR = "cgdpe"           # current-PPP GDP, for comparing countries within a year
CUTOFF = 20e3           # GDP per capita, PPP dollars


def split(y, cut):
    R, P = y[y.pc >= cut], y[y.pc < cut]
    nR, nP = R["pop"].sum(), P["pop"].sum()
    return nR, nP, R[VAR].sum() / nR, P[VAR].sum() / nP     # both in millions


if __name__ == "__main__":
    d = pd.read_stata(PATH)
    y = d[d.year == YEAR].dropna(subset=["pop", VAR])
    y = y.assign(pc=y[VAR] / y["pop"])
    china = y.loc[y.countrycode == "CHN", "pc"].item()
    print(f"PWT 11.0, {YEAR}: {len(y)} countries, population {y['pop'].sum():,.0f}m; "
          f"China GDP per capita ${china:,.0f}")
    print(f"{'cutoff':>22s} {'advanced (m)':>13s} {'developing (m)':>15s} {'dev/adv pop':>12s}"
          f" {'GDPpc adv':>10s} {'GDPpc dev':>10s} {'gap':>5s}")
    for lab, cut in ((f"${CUTOFF:,.0f} (baseline)", CUTOFF), ("China", china),
                     ("just above China", china * (1 + 1e-6)), ("$15,000", 15e3), ("$30,000", 30e3)):
        nR, nP, gR, gP = split(y, cut)
        print(f"{lab:>22s} {nR:13,.0f} {nP:15,.0f} {nP / nR:12.2f} {gR:10,.0f} {gP:10,.0f}"
              f" {gR / gP:5.1f}")
