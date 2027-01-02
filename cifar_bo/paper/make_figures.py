"""Paper figures (user, 2027-01-02: "我们要开始写论文了 ... 饼状图 ... 柱状图（任务mean score 不要rank）"; Experiment 2: bars merged per task
(mean over its networks), the large per-setting figure in the appendix with colour = absolute score in green; Method: a pie chart of
the dataset's diversity). Reads the staged Hugging Face exports (after the GLM-5.4 regeneration of 2026-12-28/29), the locked
CIFAR-100 comparison (reports/cifar_progress_1205/data/runs.csv) and the ablation table (cifar_bo/results/ablation_c100_runs.csv).

  /home/jli199/boptim_scratch/envs/dataprep/bin/python cifar_bo/paper/make_figures.py

Writes cifar_bo/paper/figures/*.pdf (vector, for LaTeX) and *.png (preview), and the plotted numbers as CSV next to them.
"""
import csv
import json
import math
import os
import statistics as st
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "figures")
DIVERSE = "/home/jli199/boptim_scratch/distill_1220/hf_staging/data/trajectories.jsonl"
C100 = "/home/jli199/boptim_scratch/cifar100_datagen_1217/hf_staging/data/trajectories.jsonl"
LOCKED = os.path.join(WT, "reports/cifar_progress_1205/data/runs.csv")
ABLATION = os.path.join(WT, "cifar_bo/results/ablation_c100_runs.csv")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300})
FULL, COL = 6.75, 3.25  # ICML text and column widths, inches

# optimizers: arm -> (label, colour); the progress page's palette, GP-hedge neutral grey
OPT = [("gp_warm", "GP-hedge", "#8c8c8c"), ("luna_informed", "gpt-6-luna", "#288de5"), ("deepseek_informed", "DeepSeek-V4.1-Flash", "#ac8b26"),
       ("glm_informed", "GLM-5.4", "#b25083"), ("minimax_informed", "MiniMax-M3.1-Flash", "#2b641d"), ("kimi_informed", "Kimi-K3.1-Pro", "#5431a9"),
       ("qwen9b_informed", "Qwen3.5-9B", "#ba0d01")]
LOCKED_ARM = {"gp_warm": "gp_warm", "llm_informed": "luna_informed", "llm_deepseek": "deepseek_informed", "llm_glm": "glm_informed",
              "llm_minimax": "minimax_informed", "llm_kimi": "kimi_informed", "llm_qwen9b": "qwen9b_informed"}
FAMILY = [("vision", "Image classification"), ("lm", "Language modelling"), ("glue", "GLUE"), ("superglue", "SuperGLUE")]
FAMILY_CMAP = {"vision": "Greens", "lm": "Blues", "glue": "Oranges", "superglue": "Purples"}
TASK = {"cifar100": "CIFAR-100", "cifar10": "CIFAR-10", "mnist": "MNIST", "ptb": "PTB (word)", "ptbchar": "PTB (char)", "wt2": "WikiText-2",
        "wt103": "WikiText-103", "cola": "CoLA", "sst2": "SST-2", "mrpc": "MRPC", "qqp": "QQP", "stsb": "STS-B", "mnli": "MNLI", "qnli": "QNLI",
        "rte": "RTE", "boolq": "BoolQ", "cb": "CB", "wic": "WiC", "multirc": "MultiRC"}
NET = {"resnet18": "ResNet-18", "vgg16_bn": "VGG-16", "googlenet": "GoogLeNet", "mobilenet_v2": "MobileNetV2", "densenet121": "DenseNet-121",
       "shufflenet_v2_x1_0": "ShuffleNetV2", "efficientnet_b0": "EfficientNet-B0", "regnet_x_400mf": "RegNetX-400MF", "lstm": "LSTM",
       "transformer": "Transformer", "bilstm": "BiLSTM", "bert_uncased_L-2_H-128_A-2": "BERT L2/H128", "bert_uncased_L-4_H-128_A-2": "BERT L4/H128",
       "bert_uncased_L-2_H-256_A-4": "BERT L2/H256"}


def unit(row):
    """How a cell's metric is shown: (kind, transform of the stored value, label, higher is better)."""
    m = row["metric"]
    if "accuracy" in m:
        return "acc", lambda v: 100 * v, "accuracy (%)", True
    if "Matthews" in m:
        return "corr", lambda v: 100 * v, "MCC ×100", True
    if "Pearson" in m:
        return "corr", lambda v: 100 * v, "Pearson ×100", True
    if "bits per character" in m:
        return "bpc", lambda v: v, "bits/char ↓", False
    return "ppl", lambda v: math.exp(v), "perplexity ↓", False


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def write_csv(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load():
    div = [json.loads(l) for l in open(DIVERSE)]
    c100 = [json.loads(l) for l in open(C100)]
    locked = [r for r in csv.DictReader(open(LOCKED)) if r["setting_id"] == "c100L" and r["arm_id"] in LOCKED_ARM]
    abl = list(csv.DictReader(open(ABLATION)))
    assert len(div) == 231 and len(c100) == 102 and len(locked) == 56, (len(div), len(c100), len(locked))
    return div, c100, locked, abl


# ---------- Method: the dataset's diversity ----------
def fig_dataset(div, c100, by="trajectories"):
    llm = [r for r in div if r["arm"] != "gp_warm"]
    tasks = defaultdict(lambda: {"n": 0, "nets": set(), "settings": set(), "family": None})
    tasks["cifar100"].update(family="vision")
    tasks["cifar100"]["n"] = len(c100)
    tasks["cifar100"]["nets"].add("ResNet (width, depth, kernel searched)")
    tasks["cifar100"]["settings"].add("cifar100")
    for r in llm:
        t = tasks[r["dataset"]]
        t["family"] = r["family"]
        t["n"] += 1
        t["nets"].add(NET[r["backbone"]])
        t["settings"].add(r["cell"])
    order = ["cifar100", "cifar10", "mnist", "ptb", "ptbchar", "wt2", "wt103", "cola", "sst2", "mrpc", "qqp", "stsb", "mnli", "qnli", "rte",
             "boolq", "cb", "wic", "multirc"]
    size = {k: (tasks[k]["n"] if by == "trajectories" else len(tasks[k]["settings"])) for k in order}
    fam_of = {k: tasks[k]["family"] for k in order}
    fam_size = [sum(size[k] for k in order if fam_of[k] == f) for f, _ in FAMILY]
    colours, fam_col = {}, {}
    for f, _ in FAMILY:
        ks = [k for k in order if fam_of[k] == f]
        cm = plt.get_cmap(FAMILY_CMAP[f])
        fam_col[f] = cm(0.78)
        for i, k in enumerate(ks):
            colours[k] = cm(0.72 - 0.42 * i / max(1, len(ks) - 1)) if len(ks) > 1 else cm(0.6)
    fig = plt.figure(figsize=(FULL, 2.75))
    ax = fig.add_axes([0.0, 0.02, 0.36, 0.96])
    w = dict(edgecolor="white", linewidth=0.8)
    ax.pie(fam_size, radius=0.62, colors=[fam_col[f] for f, _ in FAMILY], startangle=90, counterclock=False, wedgeprops=dict(width=0.3, **w))
    ax.pie([size[k] for k in order], radius=1.0, colors=[colours[k] for k in order], startangle=90, counterclock=False, wedgeprops=dict(width=0.36, **w))
    # family shares on the inner ring
    tot = sum(fam_size)
    ang = 90.0
    for (f, fname), s in zip(FAMILY, fam_size):
        th = math.radians(ang - 360 * s / tot / 2)
        ax.text(0.47 * math.cos(th), 0.47 * math.sin(th), f"{100 * s / tot:.0f}%", ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
        ang -= 360 * s / tot
    # task names on the outer ring where the slice is wide enough, the rest in the table
    ang = 90.0
    for k in order:
        frac = size[k] / tot
        th = math.radians(ang - 360 * frac / 2)
        if frac >= 0.06:
            ax.text(0.79 * math.cos(th), 0.79 * math.sin(th), TASK[k], ha="center", va="center", fontsize=5.6, color="white" if frac > 0.1 else "black",
                    rotation=0)
        ang -= 360 * frac
    n_llm_steps = 10 * (len(c100) + len(llm))
    centre = f"{len(c100) + len(llm)}\nLLM runs" if by == "trajectories" else f"{sum(len(tasks[k]['settings']) for k in order)}\nsettings"
    ax.text(0, 0, centre, ha="center", va="center", fontsize=7, fontweight="bold")
    ax.set(aspect="equal")
    # the table: family, task, networks, count
    tx = fig.add_axes([0.38, 0.0, 0.62, 1.0])
    tx.axis("off")
    y, dy = 0.965, 0.047
    head = "LLM runs" if by == "trajectories" else "Settings"
    tx.text(0.0, y, "Task", fontweight="bold", fontsize=6.8, transform=tx.transAxes)
    tx.text(0.265, y, head, fontweight="bold", fontsize=6.8, ha="right", transform=tx.transAxes)
    tx.text(0.30, y, "Networks", fontweight="bold", fontsize=6.8, transform=tx.transAxes)
    rows_csv = []
    for f, fname in FAMILY:
        y -= dy * 0.95
        tx.text(0.0, y, fname, fontsize=6.8, fontweight="bold", color=fam_col[f], transform=tx.transAxes)
        for k in [k for k in order if fam_of[k] == f]:
            y -= dy * 0.82
            tx.add_patch(plt.Rectangle((0.0, y - 0.006), 0.018, 0.03, color=colours[k], transform=tx.transAxes, clip_on=False))
            tx.text(0.027, y, TASK[k], fontsize=6.3, transform=tx.transAxes, va="bottom")
            nets = sorted(tasks[k]["nets"])
            tx.text(0.265, y, str(size[k]), fontsize=6.3, ha="right", transform=tx.transAxes, va="bottom")
            tx.text(0.30, y, ", ".join(nets), fontsize=5.9, transform=tx.transAxes, va="bottom", color="#333333")
            rows_csv.append({"family": fname, "task": TASK[k], "networks": "; ".join(nets), "llm_runs": tasks[k]["n"], "settings": len(tasks[k]["settings"])})
    n_settings = sum(len(tasks[k]["settings"]) for k in order)
    n_nets = len({n for k in order for n in tasks[k]["nets"]})
    tx.text(0.0, y - dy * 1.15, f"{len(order)} tasks · {n_settings} task–network settings · {n_nets} network types · 6 LLM optimizers · "
            f"{len(c100) + len(llm)} LLM runs ({n_llm_steps:,} optimizer steps) + {len(div) - len(llm)} GP-hedge runs",
            fontsize=6.0, color="#333333", transform=tx.transAxes)
    save(fig, "dataset_diversity" + ("" if by == "trajectories" else "_by_setting"))
    if by == "trajectories":
        write_csv("dataset_diversity.csv", rows_csv)


# ---------- Experiment 2: mean best score per task ----------
def task_means(div, locked):
    """{task: {arm: value}} in display units: mean over the task's networks of each run's best value (perplexity: exp of the mean nats)."""
    per = defaultdict(lambda: defaultdict(list))
    info = {}
    for r in div:
        kind, f, label, hib = unit(r)
        per[r["dataset"]][r["arm"]].append(r["best_value"])
        info[r["dataset"]] = (kind, f, label, hib, r["family"])
    out = {}
    for t, arms in per.items():
        kind, f, label, hib, fam = info[t]
        out[t] = {"label": label, "hib": hib, "family": fam, "n_nets": len(next(iter(arms.values()))),
                  "vals": {a: (math.exp(st.mean(v)) if kind == "ppl" else st.mean(f(x) for x in v)) for a, v in arms.items()}}
    c = defaultdict(list)
    for r in locked:
        c[LOCKED_ARM[r["arm_id"]]].append(float(r["best_pct"]))
    out["cifar100"] = {"label": "accuracy (%)", "hib": True, "family": "vision", "n_nets": None, "vals": {a: st.mean(v) for a, v in c.items()}}
    return out


def fig_task_bars(div, locked):
    means = task_means(div, locked)
    order = ["cifar100", "cifar10", "mnist", "ptb", "ptbchar", "wt2", "wt103", "cola", "sst2", "mrpc", "qqp", "stsb", "mnli", "qnli", "rte",
             "boolq", "cb", "wic", "multirc"]
    fig, axes = plt.subplots(4, 5, figsize=(FULL, 5.3))
    rows_csv = []
    for ax, t in zip(axes.flat, order):
        m = means[t]
        vals = [m["vals"][a] for a, _, _ in OPT]
        lo, hi = min(vals), max(vals)
        span = max(hi - lo, 1e-9)
        best = max(vals) if m["hib"] else min(vals)
        x = np.arange(len(OPT))
        bars = ax.bar(x, vals, width=0.78, color=[c for _, _, c in OPT], edgecolor=["black" if v == best else "none" for v in vals], linewidth=0.8)
        bars[0].set_hatch("////")
        bars[0].set_edgecolor("white" if vals[0] != best else "black")
        ax.set_ylim(lo - 0.45 * span, hi + 0.2 * span)
        ax.set_xticks([])
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        ax.tick_params(axis="y", length=2, pad=1)
        nets = "8 seeds" if t == "cifar100" else (f"{m['n_nets']} networks" if m["n_nets"] > 1 else NET[[r for r in div if r["dataset"] == t][0]["backbone"]])
        ax.set_title(f"{TASK[t]}  ·  {m['label']}\n{nets}", fontsize=6.3, pad=2, linespacing=1.1)
        rows_csv.append({"task": TASK[t], "metric": m["label"], "higher_is_better": m["hib"], "networks": m["n_nets"] or "ResNet (searched), 8 seeds",
                         **{lab: round(m["vals"][a], 3) for a, lab, _ in OPT}})
    leg = axes.flat[len(order)]
    leg.axis("off")
    hs = [plt.Rectangle((0, 0), 1, 1, color=c, hatch="////" if a == "gp_warm" else None, ec="white" if a == "gp_warm" else "none") for a, _, c in OPT]
    leg.legend(hs, [lab for _, lab, _ in OPT], loc="center", frameon=False, fontsize=6.5, handlelength=1.3, borderaxespad=0)
    fig.tight_layout(h_pad=0.6, w_pad=0.5)
    save(fig, "exp2_task_bars")
    write_csv("exp2_task_means.csv", rows_csv)


# ---------- Appendix: every setting, colour = absolute score ----------
def fig_heatmap(div, locked):
    by = defaultdict(dict)
    info = {}
    for r in div:
        kind, f, label, hib = unit(r)
        by[r["cell"]][r["arm"]] = f(r["best_value"])
        info[r["cell"]] = (kind, label, hib, r["family"], r["dataset"], r["backbone"])
    c = defaultdict(list)
    for r in locked:
        c[LOCKED_ARM[r["arm_id"]]].append(float(r["best_pct"]))
    by["cifar100"] = {a: st.mean(v) for a, v in c.items()}
    info["cifar100"] = ("acc", "accuracy (%)", True, "vision", "cifar100", None)
    fam_rank = {f: i for i, (f, _) in enumerate(FAMILY)}
    task_rank = {t: i for i, t in enumerate(TASK)}
    cells = sorted(by, key=lambda k: (fam_rank[info[k][3]], task_rank[info[k][4]], info[k][5] or ""))
    panels = [("acc", "Accuracy (%) — darker is higher"), ("mcc", "CoLA: Matthews correlation ×100 — darker is higher"),
              ("pearson", "STS-B: Pearson correlation ×100 — darker is higher"),
              ("ppl", "Validation perplexity (log colour scale) — darker is lower (better)"), ("bpc", "Bits per character — darker is lower (better)")]
    sub_kind = lambda c_: ("mcc" if "MCC" in info[c_][1] else "pearson") if info[c_][0] == "corr" else info[c_][0]  # noqa: E731
    groups = [(k, t, [c_ for c_ in cells if sub_kind(c_) == k]) for k, t in panels]
    two_line = {"DeepSeek-V4.1-Flash": "DeepSeek-\nV4.1-Flash", "MiniMax-M3.1-Flash": "MiniMax-\nM3.1-Flash", "Kimi-K3.1-Pro": "Kimi-\nK3.1-Pro",
                "gpt-6-luna": "gpt-6-\nluna", "Qwen3.5-9B": "Qwen3.5-\n9B", "GLM-5.4": "GLM-\n5.4", "GP-hedge": "GP-\nhedge"}
    heights = [len(g) + 1.6 for _, _, g in groups]
    fig = plt.figure(figsize=(FULL, 0.17 * sum(heights) + 0.3))
    gs = GridSpec(len(groups), 2, figure=fig, height_ratios=heights, width_ratios=[40, 1], hspace=0.35, wspace=0.03)
    rows_csv = []
    for gi, (kind, title, cs) in enumerate(groups):
        ax, cax = fig.add_subplot(gs[gi, 0]), fig.add_subplot(gs[gi, 1])
        M = np.array([[by[c_][a] for a, _, _ in OPT] for c_ in cs])
        hib = info[cs[0]][2]
        cmap = plt.get_cmap("Greens" if hib else "Greens_r")
        if kind == "acc":
            norm = mcolors.Normalize(vmin=50.0, vmax=100.0)
        elif kind == "ppl":
            norm = mcolors.LogNorm(vmin=M.min() * 0.95, vmax=M.max() * 1.05)
        else:
            norm = mcolors.Normalize(vmin=M.min() - 0.05 * np.ptp(M), vmax=M.max() + 0.05 * np.ptp(M))
        ax.imshow(M, aspect="auto", cmap=cmap, norm=norm)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                dark = (norm(v) > 0.55) if hib else (norm(v) < 0.45)
                ax.text(j, i, f"{v:.2f}" if kind == "bpc" else f"{v:.1f}", ha="center", va="center", fontsize=5.6, color="white" if dark else "black")
        labels = []
        for c_ in cs:
            _, _, _, fam, t, bb = info[c_]
            labels.append(f"{TASK[t]} · {NET[bb]}" if bb else "CIFAR-100 · ResNet (8 seeds)")
            rows_csv.append({"setting": labels[-1], "metric": info[c_][1], **{lab: round(by[c_][a], 3) for a, lab, _ in OPT}})
        ax.set_yticks(range(len(cs)), labels, fontsize=5.8)
        ax.set_xticks(range(len(OPT)), [two_line[lab] for _, lab, _ in OPT] if gi == 0 else [""] * len(OPT), fontsize=6.0, rotation=0, linespacing=1.0)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=2)
        ax.set_title(title, fontsize=6.8, loc="left", pad=22 if gi == 0 else 3)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.ax.tick_params(labelsize=5.5, length=1.5)
        cb.outline.set_linewidth(0.4)
    save(fig, "appendix_heatmap")
    write_csv("appendix_setting_values.csv", rows_csv)


# ---------- CIFAR-100 ablation: reasoning x prior knowledge ----------
def fig_ablation(abl, locked):
    conds = [("reasoning on, knowledge on", "knowledge on, reasoning on", "#1b7a3a"), ("reasoning off, knowledge on", "knowledge on, reasoning off", "#8fd19e"),
             ("reasoning on, knowledge off", "knowledge off, reasoning on", "#5a5a5a"), ("reasoning off, knowledge off", "knowledge off, reasoning off", "#bdbdbd")]
    models = ["gpt-6-luna", "DeepSeek V4.1 Flash", "Kimi K3.1-Pro", "Qwen3.5-9B"]
    gp = st.mean(float(r["best_pct"]) for r in locked if r["arm_id"] == "gp_warm")
    fig, ax = plt.subplots(figsize=(COL, 2.15))
    w = 0.2
    rows_csv = []
    for i, m in enumerate(models):
        for j, (c, lab, col) in enumerate(conds):
            v = [float(r["best_pct"]) for r in abl if r["model"] == m and r["condition"] == c]
            mu, se = st.mean(v), st.stdev(v) / math.sqrt(len(v))
            ax.bar(i + (j - 1.5) * w, mu, w * 0.92, color=col, yerr=se, error_kw=dict(lw=0.6, capsize=1.2, capthick=0.6), label=lab if i == 0 else None)
            rows_csv.append({"model": m, "condition": lab, "mean_best_pct": round(mu, 2), "sem": round(se, 2), "n_seeds": len(v)})
    ax.axhline(gp, color="black", lw=0.7, ls="--", label=f"GP-hedge ({gp:.1f}%)")
    ax.set_xticks(range(len(models)), ["gpt-6-luna", "DeepSeek-\nV4.1-Flash", "Kimi-\nK3.1-Pro", "Qwen3.5-\n9B"], fontsize=6.5, linespacing=1.0)
    ax.set_ylim(60, 73)
    ax.set_ylabel("best accuracy after 10 evaluations (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.33), ncol=2, frameon=False, fontsize=6, handlelength=1.4, columnspacing=1.0)
    save(fig, "ablation_c100")
    write_csv("ablation_c100_plot.csv", rows_csv)


if __name__ == "__main__":
    div, c100, locked, abl = load()
    fig_dataset(div, c100)
    fig_dataset(div, c100, by="settings")
    fig_task_bars(div, locked)
    fig_heatmap(div, locked)
    fig_ablation(abl, locked)
