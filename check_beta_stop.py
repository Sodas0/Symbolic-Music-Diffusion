"""Probe the D3PM substitution kernel strength for a chosen `beta_stop`.

Prompts for a beta_stop value, then prints two tables (one row per substitution
category, one column per t value):

  1. P(token transitions) -- probability a token lands on a DIFFERENT token
                             (= 1 - self-transition prob, averaged over tokens)
  2. Entropy [bits]        -- spread of the transition distribution
                             H(X0|Xt), i.e. how much the kernel scrambles a token

Every number comes from the LIVE kernels in mistake_sim_corruptors.py, so it
always reflects the real corruptor (schedule, timestep mapping, per-category K).

Run from anywhere:  python check_beta_stop.py
"""
import os, sys, math

# Make sure `import mistake_sim_corruptors` finds the module sitting next to us.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mistake_sim_corruptors as ms

# Columns: the t values to report. Rows: the 4 substitution categories, whose
# state counts K come straight from the corruptor's own category bounds.
T_VALS = [0.05, 0.1, 0.25, 0.5, 1.0]
CATS = ["pitch", "velocity", "duration", "time_shift"]
starts, maxs = ms._d3pm_category_bounds()
KS = [m - s + 1 for s, m in zip(starts, maxs)]          # states per category

# --- prompt for beta_stop and inject it into the live module ----------------
raw = input("beta_stop (blank = current default 0.02): ").strip()
beta_stop = float(raw) if raw else 0.02
ms._D3PM_BETA_STOP = beta_stop        # override the top of the linear beta schedule
ms._D3PM_CACHE.clear()                # cache is keyed by (device, K) NOT beta -> clear so kernels rebuild

# Map each t in [0, 1] to a diffusion timestep exactly as the corruptor does
# (match=None branch): step = round(t * (T-1)).
T = ms._D3PM_T
STEPS = [min(round(t * (T - 1)), T - 1) for t in T_VALS]

# --- fill both tables using the live kernels --------------------------------
prob = np.zeros((len(CATS), len(T_VALS)))   # P(token changes)
ent = np.zeros((len(CATS), len(T_VALS)))    # entropy in bits
for r, K in enumerate(KS):
    Qbar = ms._get_d3pm_cumulative(K, "cpu").numpy()            # [T, K, K] cumulative kernel Qbar_t
    H = ms.d3pm_entropy_curve(K, "cpu", prior=None).numpy()     # [T] per-position entropy, in nats
    for c, step in enumerate(STEPS):
        prob[r, c] = 1.0 - np.mean(np.diag(Qbar[step]))         # 1 - avg self-transition = P(transition)
        ent[r, c] = H[step] / math.log(2)                       # nats -> bits

# --- print, formatted like the beta_stop x t table from the chat ------------
def show(title, matrix, note):
    print(f"\n{title}   (beta_stop={beta_stop:g}) -- {note}")
    print(f"{'category':>11} |" + "".join(f"{'t=' + str(t):>9}" for t in T_VALS))
    for name, K, row in zip(CATS, KS, matrix):
        print(f"{name:>11} |" + "".join(f"{v:9.3f}" for v in row) + f"   (K={K})")

show("P(token transitions)", prob, "1.0 = token always changes")
show("Entropy H(X0|Xt) [bits]", ent, "max per row = log2(K)")
