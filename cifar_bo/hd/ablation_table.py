"""The 2x2 ablation on the locked CIFAR-100 setting (user, 2026-12-26/27): reasoning on/off x prior knowledge on/off for gpt-6-luna,
DeepSeek V4.1 Flash, Kimi K3.1-Pro and Qwen3.5-9B; seeds 46-53, 11 knobs, 10 evaluations of 10 epochs. Reasoning on + knowledge on
are the main result's runs; the other cells are cifar_bo/hd/ablation_c100.sh. GP-hedge (warm-started at the ResNet-18 recipe) is the
reference. Prints the tables and writes cifar_bo/results/ablation_c100_runs.csv (one row per run) and ablation_c100_summary.csv.

  /home/jli199/boptim-agent/.venv/bin/python cifar_bo/hd/ablation_table.py
"""
import csv
import glob
import json
import math
import os
import statistics as st

LOCKED = "/home/jli199/boptim_scratch/cifar100_arch_locked_1202"
ABL = "/home/jli199/boptim_scratch/cifar100_ablation_1227"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SEEDS = list(range(46, 54))
MODELS = [("luna", "gpt-6-luna"), ("deepseek", "DeepSeek V4.1 Flash"), ("kimi", "Kimi K3.1-Pro"), ("qwen9b", "Qwen3.5-9B")]
CONDS = [("informed", "reasoning on, knowledge on", LOCKED), ("informed_noreason", "reasoning off, knowledge on", ABL),
         ("blackbox", "reasoning on, knowledge off", ABL), ("blackbox_noreason", "reasoning off, knowledge off", ABL)]
# USD per million input / output tokens (OpenRouter list prices of 2026-12-13, as on the progress page; gpt-6-luna OpenAI's)
PRICE = {"luna": (0.1, 0.5), "deepseek": (0.05, 0.48), "kimi": (0.23, 8.1), "qwen9b": (0.083, 0.122)}


def runs(root, arm):
    out = {}
    for f in glob.glob(f"{root}/trajectories/{arm}/*/*.json"):
        d = json.load(open(f))
        if d["status"] == "complete" and len(d["observations"]) == 10:
            v = [100 * o["value"] for o in d["observations"]]
            out[int(d["objective_seed"])] = {"best": max(v), "first": v[0], "values": v}
    return out


def tokens(root, arm, seed):
    """Prompt, completion and reasoning tokens of a run's calls (OpenRouter log or gpt-6-luna usage log), None if not logged."""
    fs = glob.glob(f"{root}/reasoning/{arm}/seed{seed}.jsonl") + glob.glob(f"{root}/usage/{arm}/seed{seed}.jsonl")
    calls = [json.loads(l) for f in fs for l in open(f) if '"event"' not in l]
    if not calls:
        return None
    return {k: sum(c.get(k) or 0 for c in calls) for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens")} | {"calls": len(calls)}


def sign_p(w, l):
    n = w + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)


def paired(a, b):
    d = [a[s] - b[s] for s in SEEDS if s in a and s in b]
    w, l = sum(x > 0 for x in d), sum(x < 0 for x in d)
    t = st.mean(d) / (st.stdev(d) / math.sqrt(len(d))) if len(d) > 1 and st.stdev(d) > 0 else float("nan")
    return {"mean": st.mean(d), "wins": w, "losses": l, "n": len(d), "sign_p": sign_p(w, l), "t": t}


def main():
    gp = {s: r["best"] for s, r in runs(LOCKED, "gp_warm").items()}
    gp_first = {s: r["first"] for s, r in runs(LOCKED, "gp_warm").items()}
    best, first, rows = {}, {}, []
    for m, mname in MODELS:
        for c, cname, root in CONDS:
            arm = f"{m}_{c}"
            R = runs(root, arm)
            assert sorted(R) == SEEDS, (arm, sorted(R))
            best[m, c] = {s: R[s]["best"] for s in SEEDS}
            first[m, c] = {s: R[s]["first"] for s in SEEDS}
            for s in SEEDS:
                tk = tokens(root, arm, s)
                usd = None
                if tk:
                    pi, po = PRICE[m]
                    usd = (tk["prompt_tokens"] * pi + tk["completion_tokens"] * po) / 1e6
                rows.append({"model": mname, "condition": cname, "arm": arm, "seed": s, "best_pct": round(R[s]["best"], 2), "first_pct": round(R[s]["first"], 2),
                             "gp_hedge_best_pct": round(gp[s], 2), "calls": tk and tk["calls"], "reasoning_tokens": tk and tk["reasoning_tokens"],
                             "completion_tokens": tk and tk["completion_tokens"], "usd_list": usd and round(usd, 4)})
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/ablation_c100_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    gp_mean = st.mean(gp.values())
    print(f"GP-hedge (warm start): mean best {gp_mean:.2f}%, first evaluation {st.mean(gp_first.values()):.2f}%\n")
    print("Mean best accuracy over seeds 46-53 (%); in brackets: seeds ahead of GP-hedge of 8")
    print(f"{'model':22s}" + "".join(f"{cname:>32s}" for _, cname, _ in CONDS))
    summ = []
    for m, mname in MODELS:
        cells = []
        for c, cname, _ in CONDS:
            p = paired(best[m, c], gp)
            cells.append(f"{st.mean(best[m, c].values()):.2f} ({p['wins']}/8, {p['mean']:+.2f})")
            summ.append({"model": mname, "condition": cname, "mean_best_pct": round(st.mean(best[m, c].values()), 2),
                         "mean_first_pct": round(st.mean(first[m, c].values()), 2), "lead_over_gp": round(p["mean"], 2), "seeds_ahead_of_gp": p["wins"],
                         "sign_p_vs_gp": round(p["sign_p"], 4)})
        print(f"{mname:22s}" + "".join(f"{x:>32s}" for x in cells))
    pooled = {c: st.mean(st.mean(best[m, c].values()) for m, _ in MODELS) for c, _, _ in CONDS}
    print(f"{'mean of the 4 models':22s}" + "".join(f"{pooled[c]:>32.2f}" for c, _, _ in CONDS))
    print("\nFirst evaluation (%), mean over seeds")
    for m, mname in MODELS:
        print(f"{mname:22s}" + "".join(f"{st.mean(first[m, c].values()):>32.2f}" for c, _, _ in CONDS))
    print("\nEffects, paired by seed (points; wins/8; sign test p; paired t)")
    eff = []
    for m, mname in MODELS:
        for label, a, b in (("knowledge (reasoning on)", "informed", "blackbox"), ("knowledge (reasoning off)", "informed_noreason", "blackbox_noreason"),
                            ("reasoning (knowledge on)", "informed", "informed_noreason"), ("reasoning (knowledge off)", "blackbox", "blackbox_noreason")):
            p = paired(best[m, a], best[m, b])
            eff.append({"model": mname, "effect": label, **{k: round(v, 4) for k, v in p.items()}})
            print(f"  {mname:20s} {label:28s} {p['mean']:+6.2f}  {p['wins']}/{p['n']}  p {p['sign_p']:.3f}  t {p['t']:+.2f}")
    # pooled over the 4 models (32 seed pairs)
    for label, a, b in (("knowledge (reasoning on)", "informed", "blackbox"), ("knowledge (reasoning off)", "informed_noreason", "blackbox_noreason"),
                        ("reasoning (knowledge on)", "informed", "informed_noreason"), ("reasoning (knowledge off)", "blackbox", "blackbox_noreason")):
        d = [best[m, a][s] - best[m, b][s] for m, _ in MODELS for s in SEEDS]
        w, l = sum(x > 0 for x in d), sum(x < 0 for x in d)
        print(f"  {'all 4 models':20s} {label:28s} {st.mean(d):+6.2f}  {w}/{len(d)}  p {sign_p(w, l):.4f}")
        eff.append({"model": "all 4 models", "effect": label, "mean": round(st.mean(d), 4), "wins": w, "losses": l, "n": len(d), "sign_p": round(sign_p(w, l), 6), "t": None})
    with open(f"{OUT}/ablation_c100_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    with open(f"{OUT}/ablation_c100_effects.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "effect", "mean", "wins", "losses", "n", "sign_p", "t"])
        w.writeheader()
        w.writerows(eff)
    print("\nTokens and list-price cost per run (new cells only: the main result's gpt-6-luna calls were not logged)")
    for m, mname in MODELS:
        for c, cname, _ in CONDS:
            rs = [r for r in rows if r["arm"] == f"{m}_{c}" and r["usd_list"] is not None]
            if rs:
                print(f"  {mname:20s} {cname:30s} reasoning tokens/run {st.mean(r['reasoning_tokens'] for r in rs):9.0f}   ${st.mean(r['usd_list'] for r in rs):.4f}/run")


if __name__ == "__main__":
    main()
