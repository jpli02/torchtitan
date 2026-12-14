"""Case study of the 11 settings on the locked CIFAR-100 run (user, 2026-12-13: "解释为什么能提升: 给11个超参, 哪些重要, 哪些不重要;
哪些搜到, 哪些没被搜到"). Data files of the report's case-study section, from every evaluation of the locked run:

  data/knobs.csv        per setting: importance over the whole search box and inside the region where the strong LLMs work
                        (Sobol total index of a random-forest surrogate, in % of its variance), the one-knob comparisons inside
                        LLM trajectories (accuracy change when the setting goes up, with a 95 % bootstrap interval), and the
                        range within 1 point of its best
  data/knob_curves.csv  the surrogate's response curve of each setting, the others drawn from the LLM region
  data/knob_found.csv   per optimizer and setting: median first guess and best point, on how many of the 8 seeds they fall in
                        the good range, how often the setting was changed, and the verdict

  /home/jli199/boptim-agent/.venv/bin/python reports/cifar_progress_1205/build_knobs.py   (about 2 min, 8 cores)
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/home/jli199/boptim-agent/.claude/worktrees/cifar-save-trajectory")
sys.path.insert(0, "/home/jli199/torchtitan/.claude/worktrees/ouro-terminal-sft/cifar_bo/hd")
from cifar_arch import decode  # noqa: E402

ROOT = "/home/jli199/boptim_scratch/cifar100_arch_locked_1202/trajectories"
KN = ["lr", "momentum", "weight_decay", "batch_size", "label_smoothing", "warmup_epochs", "nesterov", "mixup_alpha",
      "base_width", "blocks_per_stage", "kernel_size"]
LABEL = {"lr": "Learning rate", "momentum": "Momentum", "weight_decay": "Weight decay", "batch_size": "Batch size",
         "label_smoothing": "Label smoothing", "warmup_epochs": "Warm-up (epochs)", "nesterov": "Nesterov",
         "mixup_alpha": "Mixup α", "base_width": "Width", "blocks_per_stage": "Blocks per stage", "kernel_size": "Kernel size"}
AXIS = {"lr": (0, 0.5), "momentum": (0, 1), "weight_decay": (0, 0.01), "batch_size": (64, 512), "label_smoothing": (0, 0.3),
        "warmup_epochs": (0, 3), "nesterov": (0, 1), "mixup_alpha": (0, 1), "base_width": (16, 96), "blocks_per_stage": (1, 3),
        "kernel_size": (3, 5)}
# arms of the surrogate: every optimizer of the locked run; LLM arms added later are picked up by name
ARMS = [("gp10", "gp10"), ("gp5", "gp5"), ("gp_warm", "gp_warm"), ("luna_informed", "llm_informed"),
        ("deepseek_informed", "llm_deepseek"), ("qwen9b_informed", "llm_qwen9b"), ("glm_informed", "llm_glm"),
        ("minimax_informed", "llm_minimax"), ("kimi_informed", "llm_kimi")]
SHOW = {"gp_warm": "GP-hedge", "llm_informed": "gpt-6-luna, informed", "llm_deepseek": "DeepSeek V4.1 Flash, informed",
        "llm_glm": "GLM, informed", "llm_minimax": "MiniMax, informed", "llm_kimi": "Kimi, informed", "llm_qwen9b": "Qwen3.5-9B, informed"}
SHORT = {"gp_warm": "GP-hedge", "llm_informed": "gpt-6-luna", "llm_deepseek": "DeepSeek", "llm_qwen9b": "Qwen3.5-9B", "llm_glm": "GLM",
         "llm_minimax": "MiniMax", "llm_kimi": "Kimi"}
REGION = {"weight_decay": (1e-4, 1e-3), "momentum": (0.85, 0.95)}  # where the LLMs that beat GP-hedge on every seed stay (share of their evaluations: region_min_pct)
MATTERS = 3.0  # a response curve that swings by at least this many points counts as a setting worth finding

rows = []
for folder, aid in ARMS:
    for p in sorted(glob.glob(f"{ROOT}/{folder}/*/*.json")):
        d = json.load(open(p))
        if len(d.get("observations", [])) < 10:
            continue
        for k, o in enumerate(d["observations"][:10], 1):
            x = decode(o["point"])
            rows.append({"arm": aid, "seed": d["objective_seed"], "k": k, **{n: float(x[n]) for n in KN}, "acc": 100 * float(o["value"])})
X = np.array([[r[n] for n in KN] for r in rows])
y = np.array([r["acc"] for r in rows])
seed, arm = np.array([r["seed"] for r in rows]), np.array([r["arm"] for r in rows])
adj = y - np.array([y[seed == s].mean() for s in seed]) + y.mean()  # every arm ran every seed, so seed means are comparable
group = np.array([f"{a}|{s}" for a, s in zip(arm, seed)])
new_forest = lambda s: RandomForestRegressor(500, min_samples_leaf=2, max_features=0.5, random_state=s, n_jobs=8)  # noqa: E731
oof = np.zeros(len(adj))
for tr, te in GroupKFold(n_splits=8).split(X, adj, group):
    oof[te] = new_forest(0).fit(X[tr], adj[tr]).predict(X[te])
r2 = 1 - ((adj - oof) ** 2).sum() / ((adj - adj.mean()) ** 2).sum()
err = float(np.median(abs(adj - oof)))
forests = [new_forest(s).fit(X, adj) for s in range(3)]
predict = lambda Z: np.mean([m.predict(Z) for m in forests], axis=0)  # noqa: E731
print(f"{len(rows)} evaluations, {len(set(group))} trajectories; held-out trajectories: R2 {r2:.2f}, median error {err:.2f} pts")


def decode_unit(U, region=None):
    lim = {"lr": (1e-3, 0.5), "momentum": (0, 0.99), "weight_decay": (0, 1e-2), **(region or {})}
    Z = np.zeros_like(U)
    for j, n in enumerate(KN):
        u = U[:, j]
        if n in lim:
            Z[:, j] = lim[n][0] + u * (lim[n][1] - lim[n][0])
        else:
            Z[:, j] = {"batch_size": np.round(2 ** (6 + 3 * u)), "label_smoothing": 0.3 * u, "warmup_epochs": 3 * u,
                       "nesterov": (u >= 0.5).astype(float), "mixup_alpha": np.where(u < 0.05, 0, u),
                       "base_width": 8 * np.maximum(2, np.floor((16 + 80 * u) / 8 + 0.5)),
                       "blocks_per_stage": np.clip(np.floor(1 + 2 * u + 0.5), 1, 3), "kernel_size": np.where(3 + 2 * u < 4, 3, 5)}[n]
    return Z


def total_index(region=None, n=6000):
    """Sobol total index (Jansen): the share of the variance that the setting carries, interactions included."""
    rng = np.random.default_rng(0)
    A, B = rng.random((n, len(KN))), rng.random((n, len(KN)))
    fA = predict(decode_unit(A, region))
    var = np.concatenate([fA, predict(decode_unit(B, region))]).var()
    out = {}
    for j, nm in enumerate(KN):
        AB = A.copy()
        AB[:, j] = B[:, j]
        out[nm] = 100 * float(0.5 * np.mean((fA - predict(decode_unit(AB, region))) ** 2) / var)
    return out


box, local = total_index(), total_index(REGION)

GRID = {"lr": np.linspace(0.01, 0.5, 50), "momentum": np.linspace(0, 0.99, 50), "weight_decay": np.linspace(0, 0.01, 51),
        "batch_size": np.round(2 ** np.linspace(6, 9, 13)), "label_smoothing": np.linspace(0, 0.3, 31),
        "warmup_epochs": np.linspace(0, 3, 31), "nesterov": np.array([0.0, 1.0]), "mixup_alpha": np.r_[0, np.linspace(0.05, 1, 39)],
        "base_width": np.arange(16, 97, 8.0), "blocks_per_stage": np.array([1.0, 2, 3]), "kernel_size": np.array([3.0, 5])}
bg = decode_unit(np.random.default_rng(3).random((2000, len(KN))), REGION)
curves, good = [], {}
for j, n in enumerate(KN):
    v = np.array([predict(np.where(np.arange(len(KN)) == j, g, bg)).mean() for g in GRID[n]])
    ok = GRID[n][v >= v.max() - 1.0]
    good[n] = {"lo": float(ok.min()), "hi": float(ok.max()), "best": float(GRID[n][int(v.argmax())]), "swing": float(v.max() - v.min())}
    curves += [{"key": f"{n}|{i}", "knob_id": n, "x": float(g), "acc": round(float(a), 2)} for i, (g, a) in enumerate(zip(GRID[n], v))]

# one-knob comparisons: two evaluations of one LLM trajectory that differ in exactly one setting (same seed, same noise)
pairs = defaultdict(list)
traj = defaultdict(list)
for r in rows:
    traj[(r["arm"], r["seed"])].append(r)
for (a, s), rs in traj.items():
    rs.sort(key=lambda r: r["k"])
    if not a.startswith("llm_"):
        continue
    for j in range(1, len(rs)):
        for i in range(j):
            diff = [n for n in KN if abs(rs[i][n] - rs[j][n]) > 1e-9]
            if len(diff) == 1:
                n = diff[0]
                lo, hi = sorted((rs[i], rs[j]), key=lambda r: r[n])
                pairs[n].append(hi["acc"] - lo["acc"])
rng = np.random.default_rng(1)
knobs = []
for n in KN:
    d = np.array(pairs[n])
    ci = (np.percentile([rng.choice(d, len(d)).mean() for _ in range(5000)], [2.5, 97.5]) if len(d) >= 3 else (np.nan, np.nan))
    knobs.append({"knob_id": n, "knob": LABEL[n], "box_pct": round(box[n], 1), "local_pct": round(local[n], 1),
                  "pair_n": len(d), "pair_up": round(float(d.mean()), 2) if len(d) else "",
                  "pair_lo": round(float(ci[0]), 2) if len(d) >= 3 else "", "pair_hi": round(float(ci[1]), 2) if len(d) >= 3 else "",
                  "good_lo": good[n]["lo"], "good_hi": good[n]["hi"], "best": good[n]["best"], "swing": round(good[n]["swing"], 1),
                  "matters": "yes" if good[n]["swing"] >= MATTERS else "no", "axis_lo": AXIS[n][0], "axis_hi": AXIS[n][1]})

found = []
for aid, name in SHOW.items():
    seeds = sorted({s for a, s in traj if a == aid})
    if not seeds:
        continue
    for n in KN:
        first, best, changed = [], [], []
        for s in seeds:
            rs = traj[(aid, s)]
            first.append(rs[0][n])
            best.append(max(rs, key=lambda r: r["acc"])[n])
            for k in range(1, len(rs)):
                inc = max(rs[:k], key=lambda r: r["acc"])
                changed.append(abs(rs[k][n] - inc[n]) > 1e-9)
        ok = lambda v: good[n]["lo"] - 1e-9 <= v <= good[n]["hi"] + 1e-9  # noqa: E731
        fi, bi, N = sum(map(ok, first)), sum(map(ok, best)), len(seeds)
        if good[n]["swing"] < MATTERS:
            verdict = "little effect"
        elif bi >= 0.75 * N:
            verdict = "right from the start" if fi >= 0.75 * N else "found by the search"
        elif bi <= 0.25 * N:
            verdict = "missed"
        else:
            verdict = "found on some seeds"
        found.append({"key": f"{n}|{aid}", "knob_id": n, "knob": LABEL[n], "arm_id": aid, "arm": name, "short": SHORT[aid],
                      "first_med": round(float(np.median(first)), 6), "best_med": round(float(np.median(best)), 6),
                      "first_in": fi, "best_in": bi, "best_out": N - bi, "best_above": sum(v > good[n]["hi"] + 1e-9 for v in best), "n": N,
                      "changed_pct": round(100 * float(np.mean(changed)), 1), "verdict": verdict})

# raw averages, no surrogate: GP-hedge points with high momentum, by weight decay; and the combined pull of the best points,
# learning rate x weight decay / (1 - momentum)
gp = np.array([a.startswith("gp") for a in arm])
hi_m = gp & (X[:, 1] >= 0.8)
raw = []
for key, mask in (("hi_mom_low_wd", hi_m & (X[:, 2] < 1e-3)), ("hi_mom_high_wd", hi_m & (X[:, 2] >= 3.4e-3))):
    raw.append({"key": key, "n": int(mask.sum()), "mean_acc": round(float(y[mask].mean()), 1), "value": ""})
for aid in SHOW:
    seeds = sorted({s for a, s in traj if a == aid})
    if seeds:
        b = [max(traj[(aid, s)], key=lambda r: r["acc"]) for s in seeds]
        pull = [r["lr"] * r["weight_decay"] / (1 - r["momentum"]) for r in b]
        raw.append({"key": f"pull|{aid}", "n": len(b), "mean_acc": "", "value": round(1000 * float(np.median(pull)), 2)})


def write(name, data):
    with open(os.path.join(HERE, "data", name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print(f"{name}: {len(data)} rows")


meta = [{"key": "surrogate", "n_evals": len(rows), "n_traj": len(set(group)), "r2_pct": round(100 * r2), "median_err": round(err, 1),
         "minor_max_swing": max(k["swing"] for k in knobs if k["matters"] == "no"),
         "n_minor": sum(k["matters"] == "no" for k in knobs), "n_major": sum(k["matters"] == "yes" for k in knobs)}]
write("knobs.csv", knobs)
write("knob_curves.csv", curves)
write("knob_found.csv", found)
# Grouping by tendency (user, 2026-12-13: "按照11维度的倾向性上分个类"): each LLM's profile over the 11 settings is its median
# first guess and best point (position on the setting's axis, batch size on a log scale) and how often it changes the setting;
# Ward clustering of the profiles, and how stable the groups are when the 8 seeds are resampled (the same seeds for every LLM)
from scipy.cluster.hierarchy import fcluster, linkage, optimal_leaf_ordering  # noqa: E402
from scipy.spatial.distance import pdist  # noqa: E402

LLMS = [a for a in SHOW if a.startswith("llm_") and any(t == a for t, _ in traj)]
SEEDS = sorted({s for a, s in traj if a in LLMS})


def position(n, v):
    lo, hi = AXIS[n]
    return (np.log2(v) - 6) / 3 if n == "batch_size" else (v - lo) / (hi - lo)


per_seed = {}
for a in LLMS:
    firsts, bests, chg = [], [], []
    for s in SEEDS:
        rs = traj[(a, s)]
        firsts.append([position(n, rs[0][n]) for n in KN])
        bests.append([position(n, max(rs, key=lambda r: r["acc"])[n]) for n in KN])
        ch = []
        for k in range(1, len(rs)):
            inc = max(rs[:k], key=lambda r: r["acc"])
            ch.append([abs(rs[k][n] - inc[n]) > 1e-9 for n in KN])
        chg.append(np.mean(ch, axis=0))
    per_seed[a] = (np.array(firsts), np.array(bests), np.array(chg))


def profile(a, idx):
    f_, b_, c_ = per_seed[a]
    return np.concatenate([np.median(f_[idx], 0), np.median(b_[idx], 0), c_[idx].mean(0)])


ALL = np.arange(len(SEEDS))
V = np.array([profile(a, ALL) for a in LLMS])
Z = optimal_leaf_ordering(linkage(V, "ward"), V)
k3, k2 = fcluster(Z, 3, "maxclust"), fcluster(Z, 2, "maxclust")
order = list(dict.fromkeys(int(i) for i in np.concatenate([Z[:, :2].ravel()]).astype(int) if i < len(LLMS)))
from scipy.cluster.hierarchy import leaves_list  # noqa: E402
order = [int(i) for i in leaves_list(Z)]
co3, alone = np.zeros((len(LLMS), len(LLMS))), 0
rng, B = np.random.default_rng(5), 1000
for _ in range(B):
    idx = rng.choice(len(SEEDS), len(SEEDS))
    W = np.array([profile(a, idx) for a in LLMS])
    c3, c2 = fcluster(linkage(W, "ward"), 3, "maxclust"), fcluster(linkage(W, "ward"), 2, "maxclust")
    co3 += c3[:, None] == c3[None, :]
    q = LLMS.index("llm_qwen9b")
    alone += int((c2 == c2[q]).sum() == 1)
co3 = 100 * co3 / B
print("leaf order:", [SHORT[LLMS[i]] for i in order], "| k3:", dict(zip([SHORT[a] for a in LLMS], k3)), "| k2:", dict(zip([SHORT[a] for a in LLMS], k2)))
print("Qwen alone at two groups in", round(100 * alone / B), "% of seed resamples; same group at three groups (%):")
for i, a in enumerate(LLMS):
    print(f"  {SHORT[a]:11s}", " ".join(f"{SHORT[b]}:{co3[i, j]:.0f}" for j, b in enumerate(LLMS) if j != i))

# the profile of every optimizer (GP-hedge for reference, not clustered) and the cluster tree, for the page
med = {f["key"]: f for f in found}
prof = []
for rank, a in enumerate([LLMS[i] for i in order] + ["gp_warm"]):
    for n in KN:
        f = med[f"{n}|{a}"]
        prof.append({"key": f"{a}|{n}", "arm_id": a, "arm": SHOW[a], "short": SHORT[a], "row": rank, "knob_id": n,
                     "knob": LABEL[n], "first_med": f["first_med"], "best_med": f["best_med"], "changed_pct": f["changed_pct"],
                     "best_pos": round(float(position(n, f["best_med"])), 3)})
tree, where = [], {i: (float(order.index(i)), 0.0) for i in range(len(LLMS))}
for m, (a, b, h, _) in enumerate(Z):
    (ya, ha), (yb, hb) = where[int(a)], where[int(b)]
    tree.append({"key": f"m{m}", "y1": round(ya, 3), "y2": round(yb, 3), "h1": round(ha, 4), "h2": round(hb, 4), "h": round(float(h), 4)})
    where[len(LLMS) + m] = ((ya + yb) / 2, float(h))
bests = {a: {s: max(r["acc"] for r in traj[(a, s)]) for s in SEEDS} for a in LLMS + ["gp_warm"]}
strong = [a for a in LLMS if all(bests[a][s] > bests["gp_warm"][s] for s in SEEDS)]
tops = [max((f for f in found if f["arm_id"] == a), key=lambda f: f["changed_pct"])["knob_id"] for a in strong]
g, mx = LLMS.index("llm_glm"), LLMS.index("llm_minimax")
in_region = lambda a: 100 * float(np.mean([all(lo - 1e-9 <= r[n] <= hi + 1e-9 for n, (lo, hi) in REGION.items()) for r in rows if r["arm"] == a]))  # noqa: E731
group_meta = {"n_strong": len(strong), "region_min_pct": int(min(in_region(a) for a in strong)), "qwen_alone_pct": round(100 * alone / B), "glm_minimax_pct": round(float(co3[g, mx])),
              "other_pair_max_pct": round(float(max(co3[i, j] for i in range(len(LLMS)) for j in range(len(LLMS)) if i < j and {i, j} != {g, mx}))),
              "lr_top_n": tops.count("lr"),
              "width_llm_min": min(med[f"base_width|{a}"]["best_in"] for a in LLMS), "width_llm_max": max(med[f"base_width|{a}"]["best_in"] for a in LLMS),
              "wd_strong_min": min(med[f"weight_decay|{a}"]["best_in"] for a in strong), "mixup_strong_min": min(med[f"mixup_alpha|{a}"]["best_in"] for a in strong)}
print("strong LLMs (beat GP-hedge on every seed):", [SHORT[a] for a in strong], "| most changed:", tops, "|", group_meta)
write("knob_profile.csv", prof)
write("knob_tree.csv", tree)

# robustness of the ranking: three model types, on all points and on GP-hedge's points alone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor  # noqa: E402

KINDS = {"random forest": lambda: RandomForestRegressor(400, min_samples_leaf=2, max_features=0.5, random_state=0, n_jobs=8),
         "extra trees": lambda: ExtraTreesRegressor(400, min_samples_leaf=2, max_features=0.7, random_state=0, n_jobs=8),
         "gradient boosting": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=5, random_state=0)}
robust = []
for kind, make in KINDS.items():
    for sub, mask in (("all points", np.ones(len(adj), bool)), ("GP-hedge points", gp)):
        Xs, ys, gs, pred = X[mask], adj[mask], group[mask], np.zeros(int(mask.sum()))
        for tr, te in GroupKFold(n_splits=8).split(Xs, ys, gs):
            pred[te] = make().fit(Xs[tr], ys[tr]).predict(Xs[te])
        m = make().fit(Xs, ys)
        saved, predict = predict, m.predict
        st = total_index(n=2048)
        predict = saved
        rank = sorted(KN, key=lambda k: -st[k])
        robust.append({"key": f"{kind}|{sub}", "model": kind, "points": sub, "r2_pct": round(100 * (1 - ((ys - pred) ** 2).sum() / ((ys - ys.mean()) ** 2).sum())),
                       "first": LABEL[rank[0]], "second": LABEL[rank[1]], "wd_pct": round(st["weight_decay"], 1),
                       "momentum_pct": round(st["momentum"], 1), "nesterov_pct": round(st["nesterov"], 1)})
meta[0].update(group_meta)
meta[0].update({"n_checks": len(robust), "wd_first": sum(r["first"] == "Weight decay" for r in robust),
                "mom_second": sum(r["second"] == "Momentum" for r in robust), "nesterov_max": max(r["nesterov_pct"] for r in robust)})
write("knob_robust.csv", robust)
for r in robust:
    print(r)

arms_rows = []
for aid in SHOW:
    v = [f["changed_pct"] for f in found if f["arm_id"] == aid]
    if v:
        arms_rows.append({"arm_id": aid, "arm": SHOW[aid], "short": SHORT[aid], "n_ge75": sum(x >= 75 for x in v), "n_ge10": sum(x >= 10 for x in v)})
write("knob_meta.csv", meta)
write("knob_raw.csv", raw)
write("knob_arms.csv", arms_rows)
print([(a["short"], a["n_ge75"], a["n_ge10"]) for a in arms_rows])
for k in sorted(knobs, key=lambda k: -k["box_pct"]):
    print(f'{k["knob"]:17s} box {k["box_pct"]:5.1f}% local {k["local_pct"]:5.1f}% swing {k["swing"]:5.1f}  good {k["good_lo"]:.4g}..{k["good_hi"]:.4g}  pairs n={k["pair_n"]} {k["pair_up"]} [{k["pair_lo"]}, {k["pair_hi"]}]')
for f in found:
    if f["verdict"] != "little effect":
        print(f'{f["arm"]:30s} {f["knob"]:14s} {f["verdict"]:22s} first {f["first_med"]:.4g} ({f["first_in"]}/{f["n"]})  best {f["best_med"]:.4g} ({f["best_in"]}/{f["n"]})  changed {f["changed_pct"]}%')
