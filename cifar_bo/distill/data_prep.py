"""Data for the diverse BO trajectories (user, 2026-12-20: "Distilled data: Diversity优先 ... BO x backbone x task"): every
dataset the new objectives train on, downloaded once and stored as plain arrays, so a training job needs only torch and numpy.

  python cifar_bo/distill/data_prep.py download     (boptim-agent venv: huggingface_hub, torchvision)
  <dataprep venv>/bin/python cifar_bo/distill/data_prep.py convert      (needs pyarrow: parquet -> jsonl / txt)
  python cifar_bo/distill/data_prep.py tokenize     (boptim-agent venv: tokenizers, transformers' BERT tokenizer)

Output under DATA:
  mnist/, cifar10/            torchvision MNIST and CIFAR-10
  lm/<set>.npz                ptb, ptbchar, wt2, wt103: train / valid / test ids (int32) and n_words_* (words incl. <eos>)
  lm/<set>.json               vocabulary size and what a unit is
  glue/<task>_<split>.npz     input ids (uint16), segment ids (uint8), offsets, labels; pairs cut to 256 word pieces
  models/<name>/              the BERT miniatures (Turc et al. 2019) with fewer than 10M parameters
"""
import json
import os
import shutil
import sys

DATA = "/home/jli199/boptim_scratch/data/distill"
GLUE = {"cola": ("sentence", None), "sst2": ("sentence", None), "mrpc": ("sentence1", "sentence2"), "qqp": ("question1", "question2"),
        "stsb": ("sentence1", "sentence2"), "mnli": ("premise", "hypothesis"), "qnli": ("question", "sentence"), "rte": ("sentence1", "sentence2")}
SUPERGLUE = ("boolq", "cb", "wic", "multirc")
MODELS = ("google/bert_uncased_L-2_H-128_A-2", "google/bert_uncased_L-4_H-128_A-2", "google/bert_uncased_L-2_H-256_A-4")


def dev_split(task):
    return "validation_matched" if task == "mnli" else "validation"


def download():
    from huggingface_hub import hf_hub_download
    import torchvision
    raw = f"{DATA}/raw"
    for repo, files in (("Salesforce/wikitext", [f"wikitext-2-v1/{s}-00000-of-00001.parquet" for s in ("train", "validation", "test")]
                         + [f"wikitext-103-v1/{s}" for s in ("train-00000-of-00002.parquet", "train-00001-of-00002.parquet",
                                                             "validation-00000-of-00001.parquet", "test-00000-of-00001.parquet")]),
                        ("nyu-mll/glue", [f"{t}/{s}-00000-of-00001.parquet" for t in GLUE for s in ("train", dev_split(t))]),
                        ("aps/super_glue", [f"{t}/{s}-00000-of-00001.parquet" for t in SUPERGLUE for s in ("train", "validation")])):
        for f in files:
            p = hf_hub_download(repo, f, repo_type="dataset", local_dir=f"{raw}/{repo.split('/')[1]}")
            print("got", p, flush=True)
    for m in MODELS:
        d = f"{DATA}/models/{m.split('/')[1]}"
        for f in ("config.json", "vocab.txt", "model.safetensors" if m.endswith("L-2_H-128_A-2") else "pytorch_model.bin"):
            hf_hub_download(m, f, local_dir=d)
        print("model", d, flush=True)
    torchvision.datasets.CIFAR10(f"{DATA}/cifar10", train=True, download=True)
    torchvision.datasets.MNIST(f"{DATA}/mnist", train=True, download=True)
    torchvision.datasets.MNIST(f"{DATA}/mnist", train=False, download=True)
    import urllib.request
    os.makedirs(f"{raw}/ptb", exist_ok=True)
    for s in ("train", "valid", "test"):
        urllib.request.urlretrieve(f"https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.{s}.txt", f"{raw}/ptb/ptb.{s}.txt")
    print("download done", flush=True)


def convert():
    """Runs in the environment that has pyarrow."""
    import glob
    import pyarrow.parquet as pq
    raw, txt = f"{DATA}/raw", f"{DATA}/txt"
    os.makedirs(txt, exist_ok=True)
    for ds, name in (("wikitext-2-v1", "wt2"), ("wikitext-103-v1", "wt103")):
        for split, out in (("train", "train"), ("validation", "valid"), ("test", "test")):
            with open(f"{txt}/{name}.{out}.txt", "w") as fh:
                for p in sorted(glob.glob(f"{raw}/wikitext/{ds}/{split}-*.parquet")):
                    for batch in pq.ParquetFile(p).iter_batches(columns=["text"]):
                        for t in batch.column(0).to_pylist():
                            fh.write((t or "").strip("\n") + "\n")
            print("wrote", name, out, flush=True)
    for repo, tasks in (("glue", GLUE), ("super_glue", SUPERGLUE)):
        for t in tasks:
            for split in ("train", dev_split(t) if repo == "glue" else "validation"):
                rows = pq.read_table(f"{raw}/{repo}/{t}/{split}-00000-of-00001.parquet").to_pylist()
                with open(f"{txt}/{t}.{'train' if split == 'train' else 'dev'}.jsonl", "w") as fh:
                    for r in rows:
                        fh.write(json.dumps(r) + "\n")
                print("wrote", t, split, len(rows), flush=True)
    print("convert done", flush=True)


def lm_lines(path):
    return [l.rstrip("\n") for l in open(path, encoding="utf-8")]


def tokenize():
    import numpy as np
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import BertTokenizerFast
    out, txt, raw = f"{DATA}/lm", f"{DATA}/txt", f"{DATA}/raw"
    os.makedirs(out, exist_ok=True)

    def save(name, enc, words, vocab, unit):
        np.savez(f"{out}/{name}.npz", **{s: np.asarray(v, dtype=np.int32) for s, v in enc.items()},
                 **{f"n_words_{s}": np.int64(words[s]) for s in words})
        json.dump({"vocab_size": vocab, "unit": unit, "tokens": {s: len(v) for s, v in enc.items()}, "words": words}, open(f"{out}/{name}.json", "w"))
        print(name, "vocab", vocab, {s: len(v) for s, v in enc.items()}, flush=True)

    # word level, as in the benchmarks: words split on spaces, <eos> at every line end, vocabulary of the training split
    for name, files in (("ptb", {s: f"{raw}/ptb/ptb.{s}.txt" for s in ("train", "valid", "test")}),
                        ("wt2", {s: f"{txt}/wt2.{s}.txt" for s in ("train", "valid", "test")})):
        words = {s: [w for l in lm_lines(p) for w in l.split() + ["<eos>"]] for s, p in files.items()}
        vocab = {w: i for i, w in enumerate(sorted(set(words["train"]) | {"<unk>"}))}
        enc = {s: [vocab.get(w, vocab["<unk>"]) for w in ws] for s, ws in words.items()}
        save(name, enc, {s: len(ws) for s, ws in words.items()}, len(vocab), "word")
    # character level (the PTB character benchmark): the same text as characters, words joined by a space, newline at line end
    chars = {s: "".join(" ".join(l.split()) + "\n" for l in lm_lines(f"{raw}/ptb/ptb.{s}.txt")) for s in ("train", "valid", "test")}
    cv = {c: i for i, c in enumerate(sorted(set(chars["train"])))}
    enc = {s: [cv[c] for c in t if c in cv] for s, t in chars.items()}
    save("ptbchar", enc, {s: sum(len(l.split()) + 1 for l in lm_lines(f"{raw}/ptb/ptb.{s}.txt")) for s in ("train", "valid", "test")}, len(cv), "character")
    # WikiText-103: its 267k-word vocabulary alone would exceed 10M parameters, so an 8k BPE trained on its training text
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    tok.train([f"{txt}/wt103.train.txt"], trainers.BpeTrainer(vocab_size=8192, special_tokens=["<unk>", "<eos>"], show_progress=False))
    tok.save(f"{out}/wt103_bpe8k.json")
    eos = tok.token_to_id("<eos>")
    enc, words = {}, {}
    for s in ("train", "valid", "test"):
        ids, n = [], 0
        lines = lm_lines(f"{txt}/wt103.{s}.txt")
        for i in range(0, len(lines), 50000):
            chunk = lines[i:i + 50000]
            for l, e in zip(chunk, tok.encode_batch(chunk)):
                ids.extend(e.ids)
                ids.append(eos)
                n += len(l.split()) + 1
        enc[s], words[s] = ids, n
    save("wt103", enc, words, tok.get_vocab_size(), "BPE piece (perplexity per word uses the word count)")

    # GLUE / SuperGLUE with the word pieces of the BERT miniatures (they share BERT-base's uncased vocabulary)
    bt = BertTokenizerFast(f"{DATA}/models/{MODELS[0].split('/')[1]}/vocab.txt", do_lower_case=True)
    gl = f"{DATA}/glue"
    os.makedirs(gl, exist_ok=True)

    def pairs(task, r):
        """(text a, text b or None, label) of one row; MultiRC gives one pair per answer option."""
        if task == "boolq":
            return [(r["question"], r["passage"], r["label"])]
        if task == "cb":
            return [(r["premise"], r["hypothesis"], r["label"])]
        if task == "wic":  # the word first, then the two sentences
            return [(r["word"] + " : " + r["sentence1"], r["sentence2"], r["label"])]
        if task == "multirc":
            return [(r["paragraph"], r["question"] + " " + r["answer"], r["label"])]
        a, b = GLUE[task]
        return [(r[a], r[b] if b else None, r["label"])]

    for task in list(GLUE) + list(SUPERGLUE):
        for split in ("train", "dev"):
            rows = [json.loads(l) for l in open(f"{txt}/{task}.{split}.jsonl")]
            ps = [p for r in rows for p in pairs(task, r)]
            ids, segs, offs, labels = [], [], [0], []
            for i in range(0, len(ps), 10000):
                part = ps[i:i + 10000]
                a, b = [p[0] for p in part], [p[1] for p in part]
                e = bt(a, b if b[0] is not None else None, truncation="longest_first", max_length=256)
                for x, t in zip(e["input_ids"], e["token_type_ids"]):
                    ids.extend(x)
                    segs.extend(t)
                    offs.append(len(ids))
                labels.extend(float(p[2]) if task == "stsb" else int(p[2]) for p in part)
            np.savez(f"{gl}/{task}_{split}.npz", ids=np.asarray(ids, dtype=np.uint16), segs=np.asarray(segs, dtype=np.uint8),
                     offs=np.asarray(offs, dtype=np.int64), labels=np.asarray(labels, dtype=np.float32 if task == "stsb" else np.int64))
            print(task, split, len(labels), "examples,", len(ids), "pieces", flush=True)
    shutil.rmtree(f"{DATA}/txt", ignore_errors=True)
    print("tokenize done", flush=True)


if __name__ == "__main__":
    {"download": download, "convert": convert, "tokenize": tokenize}[sys.argv[1]]()
