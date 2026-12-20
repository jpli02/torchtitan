"""Language-model cells: an LSTM or a small transformer (under 10M parameters) on Penn Treebank (words or characters),
WikiText-2 (words) or WikiText-103 (8k BPE), trained from scratch with AdamW on a fixed number of training units per
evaluation. Score: validation cross-entropy, in nats per word (perplexity = exp) or bits per character; test is recorded."""
import json
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from common import DATA, DistillObjective, autocast, curve_points, device, n_params, warm_then


def locked_dropout(x, p, training):
    """One dropout mask per sequence and feature, shared over time (x: time, batch, features)."""
    if not training or p <= 0:
        return x
    return x * (torch.rand(1, x.size(1), x.size(2), device=x.device) >= p).to(x.dtype) / (1 - p)


class LSTMLM(nn.Module):
    def __init__(self, vocab, hidden, layers, dropout):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        nn.init.uniform_(self.emb.weight, -0.1, 0.1)
        self.rnn = nn.LSTM(hidden, hidden, layers, dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Linear(hidden, vocab)
        self.out.weight = self.emb.weight  # tied input and output embeddings
        nn.init.zeros_(self.out.bias)
        self.p = dropout

    def forward(self, x, state=None):
        h, state = self.rnn(locked_dropout(self.emb(x), self.p, self.training), state)
        return locked_dropout(h, self.p, self.training), state


class Block(nn.Module):
    def __init__(self, d, heads, mlp, p):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp), nn.GELU(), nn.Linear(mlp, d))
        self.heads, self.p = heads, p

    def forward(self, x):  # batch, time, d
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0)
        x = x + F.dropout(self.proj(a.transpose(1, 2).reshape(B, T, d)), self.p, self.training)
        return x + F.dropout(self.mlp(self.n2(x)), self.p, self.training)


class TransformerLM(nn.Module):
    def __init__(self, vocab, d, layers, heads, mlp, dropout, max_len):
        super().__init__()
        self.emb, self.pos = nn.Embedding(vocab, d), nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList(Block(d, heads, mlp, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab, bias=False)
        self.out.weight = self.emb.weight
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
        for b in self.blocks:  # GPT-2's scaled init of the residual projections
            nn.init.normal_(b.proj.weight, 0.0, 0.02 / math.sqrt(2 * layers))
            nn.init.normal_(b.mlp[2].weight, 0.0, 0.02 / math.sqrt(2 * layers))
        self.p = dropout

    def forward(self, x, state=None):  # time, batch, like the LSTM
        x = x.t()
        h = F.dropout(self.emb(x) + self.pos(torch.arange(x.size(1), device=x.device)), self.p, self.training)
        for b in self.blocks:
            h = b(h)
        return self.norm(h).transpose(0, 1), None


def total_ce(net, h, y, limit=1.5e8):
    """Summed cross-entropy of hidden states h against y. The output layer (tokens x vocabulary values) runs in pieces that are
    recomputed in the backward pass, so a large batch does not need tens of gigabytes."""
    h, y = h.reshape(-1, h.size(-1)), y.reshape(-1)
    piece = lambda a, b: F.cross_entropy(net.out(a).float(), b, reduction="sum")  # noqa: E731
    k = max(1, math.ceil(len(y) * net.out.out_features / limit))
    if k == 1:
        return piece(h, y)
    if not torch.is_grad_enabled():
        return sum(piece(a, b) for a, b in zip(h.chunk(k), y.chunk(k)))
    return sum(checkpoint(piece, a, b, use_reentrant=False) for a, b in zip(h.chunk(k), y.chunk(k)))


class LMObjective(DistillObjective):
    _data = {}

    def corpus(self):
        c = self.cell
        if c.dataset not in LMObjective._data:
            z, meta = np.load(f"{DATA}/lm/{c.dataset}.npz"), json.load(open(f"{DATA}/lm/{c.dataset}.json"))
            LMObjective._data = {c.dataset: ({s: torch.from_numpy(z[s].astype(np.int64)).to(device()) for s in ("train", "valid", "test")}, meta)}
        return LMObjective._data[c.dataset]

    def run(self, s):
        c, dev = self.cell, device()
        D, meta = self.corpus()
        V, seq, bs = meta["vocab_size"], s["seq_len"], s["batch_size"]
        if c.backbone == "lstm":
            net = LSTMLM(V, s["hidden"], s["n_layers"], s["dropout"]).to(dev)
        else:
            net = TransformerLM(V, s["d_model"], s["n_layers"], s["n_heads"], s["mlp_hidden"], s["dropout"], seq).to(dev)
        params = n_params(net)  # parameters() lists the tied embedding once
        decay = [p for p in net.parameters() if p.dim() >= 2 and p is not net.emb.weight]
        rest = [p for p in net.parameters() if p.dim() < 2 or p is net.emb.weight]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": s["weight_decay"]}, {"params": rest, "weight_decay": 0.0}],
                                lr=s["lr"], betas=(0.9, 0.99))
        ids = D["train"]
        n = len(ids) // bs
        data = ids[:n * bs].view(bs, n).t()  # time, batch: each column is a contiguous stretch of text
        total = max(1, int(c.train_units // (bs * seq)))
        warm = min(int(round(s["warmup_frac"] * total)), total - 1)
        spots = curve_points(total)
        curve, running, count, state, pos = [], 0.0, 0, None, 0
        net.train()
        for step in range(total):
            if pos + seq + 1 > n:
                pos, state = 0, None
            x, y = data[pos:pos + seq], data[pos + 1:pos + seq + 1]
            pos += seq
            for g in opt.param_groups:
                g["lr"] = s["lr"] * warm_then(step, total, warm, "cosine")
            if state is not None:
                state = tuple(h.detach() for h in state)
            with autocast(dev, on=c.backbone != "lstm"):
                h, state = net(x, state)
                loss = total_ce(net, h, y) / y.numel()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), s["clip"])
            opt.step()
            running, count = running + loss.detach(), count + 1
            if step + 1 in spots:
                v = float(running) / count
                if not math.isfinite(v):
                    raise FloatingPointError("the training loss is not finite")
                curve.append([step + 1, round(v, 4)])
                running, count = 0.0, 0
        val, test = self.score(net, D["valid"], meta, "valid", seq), self.score(net, D["test"], meta, "test", seq)
        return {"score": val["score"], "val": val, "test": test, "train_loss_curve": curve, "steps": total, "n_params": params}

    @torch.no_grad()
    def score(self, net, ids, meta, split, seq):
        """Cross-entropy of a split: nats per word (with BPE: total nats divided by the words) or bits per character."""
        dev = ids.device
        net.eval()
        bs = 16
        n = len(ids) // bs
        data = ids[:n * bs].view(bs, n).t()
        seq = seq if self.cell.backbone == "transformer" else 128  # the transformer has positions only up to its training length
        tot, cnt, state = 0.0, 0, None
        for pos in range(0, n - 1, seq):
            L = min(seq, n - 1 - pos)
            with autocast(dev, on=self.cell.backbone != "lstm"):
                h, state = net(data[pos:pos + L], state)
                tot += total_ce(net, h, data[pos + 1:pos + L + 1]).item()
            cnt += L * bs
        nats = tot / cnt  # per unit
        if meta["unit"] == "character":
            return {"score": round(nats / math.log(2), 5), "bits_per_char": round(nats / math.log(2), 5)}
        per_word = nats * meta["tokens"][split] / meta["words"][split]
        return {"score": round(per_word, 5), "nats_per_word": round(per_word, 5), "perplexity": round(math.exp(min(per_word, 20)), 3)}
