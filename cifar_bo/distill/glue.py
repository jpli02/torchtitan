"""GLUE and SuperGLUE cells: fine-tuning a BERT miniature (Turc et al. 2019, under 10M parameters) or, for SST-2, training a
BiLSTM from scratch, with AdamW on a fixed number of training examples per evaluation. Score: the task's metric on the
official development set (accuracy; Matthews correlation for CoLA; Pearson correlation for STS-B)."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import DATA, DistillObjective, autocast, curve_points, device, n_params, seed_all, warm_then

CLS, SEP, PAD = 101, 102, 0


class BiLSTMClassifier(nn.Module):
    """GLUE's baseline shape: word-piece embeddings, a bidirectional LSTM, max-pooling over time and a linear classifier."""

    def __init__(self, vocab, emb, hidden, layers, dropout, n_out):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.rnn = nn.LSTM(emb, hidden, layers, batch_first=True, bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.drop, self.head = nn.Dropout(dropout), nn.Linear(2 * hidden, n_out)

    def forward(self, ids, segs, mask):
        h, _ = self.rnn(self.drop(self.emb(ids)))
        h = h.masked_fill(~mask[:, :, None], -1e4).max(1).values
        return self.head(self.drop(h))


class BertClassifier(nn.Module):
    def __init__(self, path, n_out, hidden_dropout, attention_dropout):
        super().__init__()
        from transformers import BertConfig, BertModel
        cfg = BertConfig.from_pretrained(path, hidden_dropout_prob=hidden_dropout, attention_probs_dropout_prob=attention_dropout)
        self.bert = BertModel.from_pretrained(path, config=cfg, attn_implementation="sdpa")
        self.drop, self.head = nn.Dropout(hidden_dropout), nn.Linear(cfg.hidden_size, n_out)

    def forward(self, ids, segs, mask):
        return self.head(self.drop(self.bert(input_ids=ids, token_type_ids=segs, attention_mask=mask.long()).pooler_output))

    def groups(self, lr, decay, wd):
        """AdamW groups: no weight decay on biases and layer norms; learning rate times decay per layer below the top."""
        n = self.bert.config.num_hidden_layers
        out = {}
        for name, p in self.named_parameters():
            if name.startswith("bert.embeddings"):
                scale = decay ** (n + 1)
            elif name.startswith("bert.encoder.layer."):
                scale = decay ** (n - int(name.split(".")[3]))
            else:
                scale = 1.0
            key = (lr * scale, 0.0 if p.dim() < 2 or "LayerNorm" in name else wd)
            out.setdefault(key, {"params": [], "lr": key[0], "base": key[0], "weight_decay": key[1]})["params"].append(p)
        return list(out.values())


class GlueObjective(DistillObjective):
    _data = {}

    def split(self, which):
        c = self.cell
        key = (c.dataset, which)
        if key not in GlueObjective._data:
            z = np.load(f"{DATA}/glue/{c.dataset}_{which}.npz")
            dev = device()
            GlueObjective._data[key] = {"ids": torch.from_numpy(z["ids"].astype(np.int64)).to(dev), "segs": torch.from_numpy(z["segs"].astype(np.int64)).to(dev),
                                        "offs": torch.from_numpy(z["offs"]).to(dev), "labels": torch.from_numpy(z["labels"]).to(dev)}
        return GlueObjective._data[key]

    @staticmethod
    def batch(D, idx, max_len):
        """Padded word pieces of the examples idx; longer ones are cut and keep their final separator."""
        off, end = D["offs"][idx], D["offs"][idx + 1]
        length = (end - off).clamp(max=max_len)
        L = int(length.max())
        pos = torch.arange(L, device=idx.device)[None, :].expand(len(idx), L)
        mask = pos < length[:, None]
        src = torch.minimum(off[:, None] + pos, end[:, None] - 1)
        ids = torch.where(mask, D["ids"][src], PAD)
        segs = torch.where(mask, D["segs"][src], 0)
        cut = (end - off) > max_len  # an example was cut only if the batch is max_len wide, so L - 1 is its last position
        ids[cut, L - 1] = SEP
        return ids, segs, mask, D["labels"][idx]

    def run(self, s):
        """One training, or the mean over cell.repeats trainings with different seeds where the development set is small."""
        runs = []
        for k in range(self.cell.repeats):
            if k:
                seed_all(self.seed + 1000 * k)
            runs.append(self.train_once(s))
        if len(runs) == 1:
            return runs[0]
        mean = {m: round(float(np.mean([r["val"][m] for r in runs])), 5) for m in runs[0]["val"]}
        return {**runs[0], "score": mean[self.cell.metric_key], "val": mean, "val_per_seed": [r["val"] for r in runs]}

    def train_once(self, s):
        c, dev = self.cell, device()
        T, V = self.split("train"), self.split("dev")
        regression = c.dataset == "stsb"
        n_out = 1 if regression else c.n_classes
        if c.backbone == "bilstm":
            net = BiLSTMClassifier(30522, s["emb_dim"], s["hidden"], s["n_layers"], s["dropout"], n_out).to(dev)
            groups = [{"params": [p for p in net.parameters() if p.dim() >= 2], "lr": s["lr"], "base": s["lr"], "weight_decay": s["weight_decay"]},
                      {"params": [p for p in net.parameters() if p.dim() < 2], "lr": s["lr"], "base": s["lr"], "weight_decay": 0.0}]
        else:
            net = BertClassifier(f"{DATA}/models/{c.backbone}", n_out, s["hidden_dropout"], s["attention_dropout"]).to(dev)
            groups = net.groups(s["lr"], s["layer_decay"], s["weight_decay"])
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-6)
        N, bs, max_len = len(T["labels"]), s["batch_size"], s["max_len"]
        examples = min(c.train_units, int(round(s["epochs"] * N)))
        total = max(1, examples // bs)
        warm = min(int(round(s["warmup_frac"] * total)), total - 1)
        crit = nn.MSELoss() if regression else nn.CrossEntropyLoss(label_smoothing=s.get("label_smoothing", 0.0))
        spots, curve, running, count = curve_points(total), [], 0.0, 0
        net.train()
        order, used = torch.randperm(N, device=dev), 0
        for step in range(total):
            if used + bs > N:
                order, used = torch.randperm(N, device=dev), 0
            idx = order[used:used + bs]
            used += bs
            for g in opt.param_groups:
                g["lr"] = g["base"] * warm_then(step, total, warm, "linear")
            with autocast(dev):
                ids, segs, mask, y = self.batch(T, idx, max_len)
                out = net(ids, segs, mask).float()
                loss = crit(out[:, 0], y.float()) if regression else crit(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            running, count = running + loss.detach(), count + 1
            if step + 1 in spots:
                v = float(running) / count
                if not math.isfinite(v):
                    raise FloatingPointError("the training loss is not finite")
                curve.append([step + 1, round(v, 4)])
                running, count = 0.0, 0
        val = self.metrics(net, V, max_len, regression)
        return {"score": val[c.metric_key], "val": val, "train_loss_curve": curve, "steps": total, "examples": total * bs, "n_params": n_params(net)}

    @torch.no_grad()
    def metrics(self, net, D, max_len, regression):
        from scipy.stats import pearsonr, spearmanr
        net.eval()
        n, outs = len(D["labels"]), []
        for i in range(0, n, 512):
            idx = torch.arange(i, min(n, i + 512), device=D["labels"].device)
            ids, segs, mask, _ = self.batch(D, idx, max_len)
            with autocast(idx.device):
                outs.append(net(ids, segs, mask).float())
        out = torch.cat(outs).cpu().numpy()
        y = D["labels"].cpu().numpy()
        if regression:
            p = out[:, 0]
            if np.std(p) < 1e-8:
                return {"pearson": 0.0, "spearman": 0.0}
            return {"pearson": round(float(pearsonr(p, y)[0]), 5), "spearman": round(float(spearmanr(p, y)[0]), 5)}
        pred = out.argmax(1)
        r = {"accuracy": round(float((pred == y).mean()), 5)}
        if self.cell.n_classes == 2:
            tp, fp, fn, tn = (int(((pred == a) & (y == b)).sum()) for a, b in ((1, 1), (1, 0), (0, 1), (0, 0)))
            r["f1"] = round(2 * tp / max(1, 2 * tp + fp + fn), 5)
            den = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            r["mcc"] = round((tp * tn - fp * fn) / den, 5) if den > 0 else 0.0
        return r
