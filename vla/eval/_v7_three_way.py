"""v7 three-way outcome readout, from the ablate-eval jsonl.

v7 makes the attribution trivial: all three gates sit in ONE plane, so a single
plane crossing decides everything. At that crossing the drone is either

  TARGET   inside the instructed gate's opening            -> success
  WRONG    inside another gate's opening                   -> definitely wrong gate
  NONE     inside no opening                               -> precision / execution

No attribution rule, no R1/R2/R3, no 1.5 m cutoff.

Also measures instruction following directly: for the swap arms the "requested"
colour is not the env's reward target, so P(cross the REQUESTED opening) is a
clean conditioning readout that does not depend on the reward definition.

Usage:
  python _v7_three_way.py --jsonl _ablate_episodes.jsonl
  python _v7_three_way.py --jsonl _ablate_episodes.jsonl --arms base,both,text,onehot,zero

ASCII only.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

HW, HH = 0.35, 0.275
COLORS = ["red", "green", "blue"]


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d * 100, (c + h) / d * 100)


def fmt(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k/n*100:5.1f}% [{lo:4.1f},{hi:4.1f}]"


def crossing(T: np.ndarray, gx: float):
    """Interpolate the trajectory onto the plane x == gx."""
    x = T[:, 0] - gx
    for i in range(1, len(x)):
        if x[i - 1] < 0.0 <= x[i]:
            t = -x[i - 1] / max(x[i] - x[i - 1], 1e-12)
            return (T[i - 1, 1] + t * (T[i, 1] - T[i - 1, 1]),
                    T[i - 1, 2] + t * (T[i, 2] - T[i - 1, 2]))
    return None


def classify(r, hw=HW, hh=HH):
    """-> (which openings the crossing lands in, (dy,dz) at the plane or None)."""
    T = np.asarray(r["traj"], dtype=np.float64)
    G = np.asarray(r["gates"], dtype=np.float64)
    gx = float(G[0, 0])
    c = crossing(T, gx)
    if c is None:
        # terminal step: fall back to the last recorded position (same contract
        # as the env: it decides pass/miss inside the final unrecorded step)
        c = (T[-1, 1], T[-1, 2])
    inside = []
    for g in range(G.shape[0]):
        if abs(c[0] - G[g, 1]) <= hw and abs(c[1] - G[g, 2]) <= hh:
            inside.append(g)
    return inside, c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="_ablate_episodes.jsonl")
    ap.add_argument("--arms", default="base,both,text,onehot,zero")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.jsonl, encoding="utf-8") if l.strip()]
    arms = [a for a in args.arms.split(",") if a]
    present = {r["arm"] for r in rows}
    print(f"rows={len(rows)}  arms present={sorted(present)}")
    if "req" not in rows[0]:
        print("[W] this jsonl has no 'req' field -> conditioning arms unavailable")

    for arm in arms:
        S = [r for r in rows if r["arm"] == arm]
        if not S:
            continue
        n = len(S)
        print("\n" + "=" * 74)
        print(f"ARM {arm}   n={n}")
        print("=" * 74)

        # ---- three-way outcome -------------------------------------------
        tgt_ok = wrong = none = 0
        wrong_to = [0, 0, 0]
        for r in S:
            t = int(r["env_tgt"])
            inside, _ = classify(r)
            if t in inside:
                tgt_ok += 1
            elif inside:
                wrong += 1
                for g in inside:
                    if g != t:
                        wrong_to[g] += 1
            else:
                none += 1
        print("  outcome at the single gate plane:")
        print(f"    TARGET opening   {fmt(tgt_ok, n)}")
        print(f"    WRONG opening    {fmt(wrong, n)}   "
              f"(went to red {wrong_to[0]}, green {wrong_to[1]}, blue {wrong_to[2]})")
        print(f"    NONE             {fmt(none, n)}")
        print(f"    checksum         {tgt_ok + wrong + none} / {n}"
              f"   (env said success {sum(1 for r in S if r['reason'] == 3)})")

        # ---- per instructed colour ---------------------------------------
        print("  per instructed colour:")
        for c in range(3):
            Sc = [r for r in S if int(r["env_tgt"]) == c]
            if not Sc:
                continue
            ok = sum(1 for r in Sc if classify(r)[0] and int(r["env_tgt"]) in classify(r)[0])
            print(f"    {COLORS[c]:6s} target-opening {fmt(ok, len(Sc))}")

        # ---- conditioning: crossing the REQUESTED opening ----------------
        if "req" in rows[0]:
            k = 0
            per = [0, 0, 0]
            pern = [0, 0, 0]
            for r in S:
                q = int(r["req"])
                pern[q] += 1
                inside, _ = classify(r)
                if q in inside:
                    k += 1
                    per[q] += 1
            print("  conditioning (crossing the REQUESTED colour's opening):")
            print(f"    all arms {fmt(k, n)}")
            for c in range(3):
                if pern[c]:
                    print(f"    req={COLORS[c]:6s} {fmt(per[c], pern[c])}")

        # ---- where NONE episodes ended up --------------------------------
        dist = []
        for r in S:
            inside, c = classify(r)
            if inside:
                continue
            G = np.asarray(r["gates"], dtype=np.float64)
            d = min(math.hypot(c[0] - G[g, 1], c[1] - G[g, 2]) for g in range(3))
            dist.append(d)
        if dist:
            d = np.array(dist)
            print(f"  NONE episodes: dist to nearest opening centre "
                  f"p50={np.median(d):.2f} m  p90={np.percentile(d,90):.2f} m  "
                  f"(need <= {math.hypot(HW, HH):.2f} m)")

    # ---- paired change in conditioning between arms -----------------------
    if all("req" in rows[0:1][0] for _ in [0]):
        by = {(r["arm"], r["ep"]): r for r in rows}
        print("\n" + "=" * 74)
        print("CONDITIONING per arm (crossing the requested opening)")
        print("=" * 74)
        for arm in arms:
            S = [r for r in rows if r["arm"] == arm]
            if not S:
                continue
            k = sum(1 for r in S if int(r["req"]) in classify(r)[0])
            print(f"  {arm:7s} {fmt(k, len(S))}")
        print("\n  reading: 'base' vs 'onehot' isolates the one-hot channel;")
        print("           'base' vs 'text' isolates the language channel.")

    print("[V7] DONE")


if __name__ == "__main__":
    main()