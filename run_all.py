"""
Reproduce every simulated figure in the paper. Runs the scripts in code/ in turn;
figures go to output/figures/, summaries to output/summaries/.

Usage:
    python run_all.py
"""

import os
import subprocess
import sys
import time

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code")
STEPS = [
    ("simulate_outcomes.py",),            # baseline paths
    ("simulate_satiation.py", "run"),     # satiation extension (slowest step)
    ("simulate_spillover.py",),           # productivity spillovers
    ("simulate_policy.py",),              # production-side policies
    ("simulate_transfers.py",),           # cash transfers
]

if __name__ == "__main__":
    t_all = time.time()
    for step in STEPS:
        t0 = time.time()
        print(f"=== {' '.join(step)}", flush=True)
        subprocess.run([sys.executable, *step], cwd=CODE, check=True)
        print(f"=== {step[0]} done in {time.time() - t0:.0f}s", flush=True)
    print(f"all done in {(time.time() - t_all) / 60:.1f} min")
