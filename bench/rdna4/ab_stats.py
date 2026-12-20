#!/usr/bin/env python3
"""Paired statistics for bench-suite A/B results (results/ab7_<w>_<tag>.json).

For each workload: paired differences (cand - base) by run index for
decode_tok_s / verify_ms / ttft / tpot, with median + mean diff, sign test
(exact binomial, two-sided) and an exact sign-flip permutation test on the
mean difference (2^n). Usage: python bench/rdna4/ab_stats.py [prefix=ab7]
"""
import json
import math
import statistics
import sys
from itertools import product

PREFIX = sys.argv[1] if len(sys.argv) > 1 else "ab7"
WORKLOADS = ["edit", "prose", "mario"]


def perm_pvalue(diffs):
    n = len(diffs)
    obs = abs(sum(diffs) / n)
    extreme = 0
    for signs in product([-1, 1], repeat=n):
        m = abs(sum(s * d for s, d in zip(signs, diffs)) / n)
        if m >= obs - 1e-12:
            extreme += 1
    return extreme / (2 ** n)


def sign_pvalue(diffs):
    nz = [d for d in diffs if d != 0]
    n = len(nz)
    pos = sum(1 for d in nz if d > 0)
    k = max(pos, n - pos)
    p = sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)
    return min(1.0, 2 * p), pos, n


def paired(b, c, key, sub=None):
    def get(d):
        if sub == "verify":
            return (d.get('x_engine_stats') or {}).get('last_req', {}).get('verify_ms')
        if sub == "tokstep":
            return (d.get('x_engine_stats') or {}).get('last_req', {}).get('tokens_per_step')
        return d.get(key)
    bv = [get(r) for r in b['raw']]
    cv = [get(r) for r in c['raw']]
    pairs = [(x, y) for x, y in zip(bv, cv) if x is not None and y is not None]
    return pairs


def report(w, b, c):
    print(f"\n== {w} ==")
    for label, key, sub in [
        ("decode tok/s", "decode_tok_s", None),
        ("verify ms", None, "verify"),
        ("ttft ms", "ttft_ms", None),
        ("tpot ms", "tpot_ms", None),
        ("tok/step", None, "tokstep"),
    ]:
        pairs = paired(b, c, key, sub)
        diffs = [y - x for x, y in pairs]
        if not diffs:
            continue
        med_b = statistics.median([x for x, _ in pairs])
        med_c = statistics.median([y for _, y in pairs])
        med_d = statistics.median(diffs)
        mean_d = statistics.fmean(diffs)
        sp, pos, n = sign_pvalue(diffs)
        pp = perm_pvalue(diffs)
        pct = 100.0 * med_d / med_b if med_b else float('nan')
        print(f" {label:<12} base_med={med_b:.2f} cand_med={med_c:.2f} "
              f"med_diff={med_d:+.2f} ({pct:+.1f}%) mean_diff={mean_d:+.2f} "
              f"signs={pos}/{n} sign_p={sp:.3f} perm_p={pp:.3f}")
        print(f"   diffs={[round(d, 2) for d in diffs]}")


def main():
    for w in WORKLOADS:
        try:
            b = json.load(open(f"results/{PREFIX}_{w}_base.json"))
            c = json.load(open(f"results/{PREFIX}_{w}_cand.json"))
        except FileNotFoundError:
            print(f"\n== {w}: missing {PREFIX} results, skipped")
            continue
        report(w, b, c)


if __name__ == "__main__":
    main()
