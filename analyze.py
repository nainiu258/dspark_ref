"""Analyze acceptance length and DSpark confidence-head calibration."""

import json
import math

import numpy as np

BASE = "/data/workspace/chenpengfei/dspark_longbench/results_baseline.jsonl"
ADAPT = "/data/workspace/chenpengfei/dspark_longbench/results_adaptive.jsonl"


def load(path):
    return [json.loads(line) for line in open(path)]


def el(row):
    s = row["per_step_accepted"]
    return 1.0 + sum(s) / len(s)


def summarize(rows, name):
    steps = sum(len(r["per_step_accepted"]) for r in rows)
    acc = sum(sum(r["per_step_accepted"]) for r in rows)
    drafted = sum(sum(r["per_step_drafted"]) for r in rows)
    els = np.array([el(r) for r in rows])
    hist = np.zeros(8, dtype=np.int64)
    for r in rows:
        hist += np.array(r["histogram"])
    print(f"\n=== {name} ===")
    print(f"prompts={len(rows)} steps={steps} accepted={acc} drafted={drafted}")
    print(f"weighted mean acceptance length = {1 + acc / steps:.4f}")
    print(f"draft acceptance rate           = {acc / drafted:.4f}")
    print(
        f"per-prompt EL: mean={els.mean():.3f} median={np.median(els):.3f} "
        f"min={els.min():.3f} max={els.max():.3f} std={els.std():.3f}"
    )
    print("accepted-per-step histogram (0..7):", hist.tolist(),
          " shares:", [round(x / hist.sum(), 3) for x in hist])
    # domain breakdown
    doms = sorted({r["domain"] for r in rows})
    print("by domain:")
    for d in doms:
        sub = [r for r in rows if r["domain"] == d]
        s = sum(len(r["per_step_accepted"]) for r in sub)
        a = sum(sum(r["per_step_accepted"]) for r in sub)
        print(
            f"  {d:<36} n={len(sub):<3} steps={s:<5} "
            f"EL={1 + a / s:.3f} prompt-mean={np.mean([el(r) for r in sub]):.3f}"
        )


def per_position(rows):
    confs = [[] for _ in range(8)]
    for r in rows:
        for st in r.get("steps", []):
            a, v = st["accepted"], min(st["verified"], len(st["conf"]))
            for j in range(v):
                if j < a:
                    confs[j].append((st["conf"][j], 1))
                elif j == a:
                    confs[j].append((st["conf"][j], 0))
    print("\nper-position calibration (conditional acceptance):")
    print(f"  {'pos':<4}{'n':>7}{'mean_conf':>11}{'emp_rate':>10}{'gap':>8}{'brier':>8}")
    total_brier = []
    for j, pairs in enumerate(confs):
        if not pairs:
            continue
        c = np.array([p[0] for p in pairs])
        y = np.array([p[1] for p in pairs])
        brier = np.mean((c - y) ** 2)
        total_brier.extend((c - y) ** 2)
        print(
            f"  {j:<4}{len(pairs):>7}{c.mean():>11.3f}{y.mean():>10.3f}"
            f"{c.mean() - y.mean():>+8.3f}{brier:>8.4f}"
        )
    print(f"  overall Brier = {np.mean(total_brier):.4f}")
    return confs


def ece(pairs, nbins=10):
    c = np.array([p[0] for p in pairs])
    y = np.array([p[1] for p in pairs])
    bins = np.linspace(0, 1, nbins + 1)
    idx = np.clip(np.digitize(c, bins) - 1, 0, nbins - 1)
    e = 0.0
    rows = []
    for b in range(nbins):
        m = idx == b
        if not m.any():
            continue
        cm, ym, n = c[m].mean(), y[m].mean(), int(m.sum())
        e += n / len(c) * abs(cm - ym)
        rows.append((bins[b], bins[b + 1], n, cm, ym))
    return e, rows


def calibration(rows):
    pairs = []
    for r in rows:
        for st in r.get("steps", []):
            a, v = st["accepted"], min(st["verified"], len(st["conf"]))
            for j in range(v):
                if j < a:
                    pairs.append((st["conf"][j], 1))
                elif j == a:
                    pairs.append((st["conf"][j], 0))
    confs = np.array([p[0] for p in pairs])
    ys = np.array([p[1] for p in pairs])
    print("\n=== confidence-head calibration (all positions) ===")
    print(
        f"n={len(pairs)} mean_conf={confs.mean():.4f} emp_accept={ys.mean():.4f} "
        f"bias={confs.mean() - ys.mean():+.4f}"
    )
    print(
        f"Brier={np.mean((confs - ys) ** 2):.4f} "
        f"logloss={-np.mean(ys * np.log(np.clip(confs, 1e-6, 1)) + (1 - ys) * np.log(np.clip(1 - confs, 1e-6, 1))):.4f}"
    )
    e, bins = ece(pairs)
    print(f"ECE(10 bins)={e:.4f}")
    print(f"  {'bin':<14}{'n':>7}{'mean_conf':>11}{'emp_rate':>10}")
    for lo, hi, n, cm, ym in bins:
        print(f"  [{lo:.1f},{hi:.1f}){'':<4}{n:>7}{cm:>11.3f}{ym:>10.3f}")
    print(f"confidence percentiles: "
          f"p1={np.percentile(confs, 1):.3f} p10={np.percentile(confs, 10):.3f} "
          f"p50={np.percentile(confs, 50):.3f} p90={np.percentile(confs, 90):.3f} "
          f"p99={np.percentile(confs, 99):.3f} max={confs.max():.3f}")


def predicted_vs_actual(rows):
    pred, act = [], []
    per_prompt = []
    for r in rows:
        ps, as_ = [], []
        for st in r.get("steps", []):
            p = 1.0 + float(np.cumprod(np.asarray(st["conf"], dtype=np.float64)).sum())
            ps.append(p)
            as_.append(1.0 + st["accepted"])
        if ps:
            pred.extend(ps)
            act.extend(as_)
            per_prompt.append((np.mean(ps), np.mean(as_)))
    pred = np.array(pred)
    act = np.array(act)
    err = pred - act
    print("\n=== predicted vs actual acceptance length ===")
    print(f"steps={len(pred)}")
    print(
        f"mean predicted EL={pred.mean():.4f} actual EL={act.mean():.4f} "
        f"bias={err.mean():+.4f} MAE={np.abs(err).mean():.4f} "
        f"RMSE={math.sqrt(np.mean(err ** 2)):.4f}"
    )
    print(f"Pearson r={np.corrcoef(pred, act)[0, 1]:.4f}")
    pp = np.array(per_prompt)
    print(
        f"per-prompt means: Pearson r={np.corrcoef(pp[:, 0], pp[:, 1])[0, 1]:.4f} "
        f"MAE={np.abs(pp[:, 0] - pp[:, 1]).mean():.4f}"
    )
    return per_prompt


def main():
    base = load(BASE)
    adapt = load(ADAPT)
    summarize(base, "DSpark baseline (no adaptive verification)")
    summarize(adapt, "DSpark + adaptive verification (confidence head on)")

    same_accept = all(
        b["per_step_accepted"] == a["per_step_accepted"] for b, a in zip(base, adapt)
    )
    same_verify = all(
        b["per_step_verified"] == a["per_step_verified"] for b, a in zip(base, adapt)
    )
    print(f"\nbaseline vs adaptive per-step accepted identical: {same_accept}")
    print(f"baseline vs adaptive per-step verified identical: {same_verify}")
    verified = [v for r in adapt for v in r["per_step_verified"]]
    drafted = [v for r in adapt for v in r["per_step_drafted"]]
    print(
        "adaptive run verified-token distribution:",
        {int(k): int(v) for k, v in zip(*np.unique(verified, return_counts=True))},
        f"(drafted mean {np.mean(drafted):.2f})",
    )

    print("\nacceptance length by context-length bucket:")
    for lo, hi in [(0, 15000), (15000, 25000), (25000, 999999)]:
        sub = [r for r in base if lo <= r["context_tokens"] < hi]
        if not sub:
            continue
        s = sum(len(r["per_step_accepted"]) for r in sub)
        a = sum(sum(r["per_step_accepted"]) for r in sub)
        print(
            f"  ctx [{lo / 1000:.0f}k,{hi / 1000:.0f}k): n={len(sub):<3} "
            f"steps={s:<5} EL={1 + a / s:.3f}"
        )

    per_position(adapt)
    calibration(adapt)
    predicted_vs_actual(adapt)

    print("\n=== per-prompt ===")
    print(
        f"  {'id':<26}{'domain':<22}{'ctx':>7}{'steps':>7}{'EL':>7}"
        f"{'predEL':>8}{'diff':>8}"
    )
    for r in adapt:
        p = r.get("pred_mean_acceptance_length")
        print(
            f"  {r['id']:<26}{r['domain']:<22}{r['context_tokens']:>7}"
            f"{r['num_steps']:>7}{el(r):>7.3f}"
            + (f"{p:>8.3f}{p - el(r):>+8.3f}" if p else f"{'-':>16}")
        )


if __name__ == "__main__":
    main()
