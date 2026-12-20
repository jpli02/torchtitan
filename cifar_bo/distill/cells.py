"""The cells of the diverse BO data (user, 2026-12-20): task x backbone, each with its search space, its textbook default (the
first evaluation of the warm-started GP-hedge, "每条同时跑gpHedge"), its training budget per evaluation, and the informed prompt
every LLM gets (what each knob means and its bounds, no recommended values, like the CIFAR-100 runs).

  python cells.py list | python cells.py prompts     (writes cifar_bo/prompts/distill/<cell>.txt)
"""
import json
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Callable

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(os.path.dirname(HERE), "prompts", "distill")
DATA = "/home/jli199/boptim_scratch/data/distill"
EVALS = 10


@dataclass
class Cell:
    name: str
    family: str
    dataset: str
    backbone: str
    metric: str            # what the optimizer's number is, in words
    maximize: bool
    worst: float           # recorded when a training diverges
    knobs: list            # (name, (lo, hi))
    texts: list            # one prompt line per knob
    default: list          # textbook configuration: the warm start of GP-hedge
    decode: Callable
    budget_text: str
    objective_text: str    # the prompt's description of one evaluation
    title: str
    epochs: int = 0
    train_units: int = 0   # LM: training units read per evaluation; GLUE: cap on training examples per evaluation
    n_classes: int = 2
    repeats: int = 1       # GLUE: trainings per evaluation with different seeds, averaged (small development sets)
    metric_key: str = ""
    extra: dict = field(default_factory=dict)


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---------- vision ----------
VISION = {  # dropout default = torchvision's own; None where the network has no dropout to set
    "resnet18": ("ResNet-18 (4 stages of 2 basic residual blocks)", None, "a 3x3 stride-1 first convolution and no max-pooling after it"),
    "vgg16_bn": ("VGG-16 with batch normalisation (13 convolutions, 5 max-poolings)", 0.5, "its classifier is two fully connected layers of 512 units with dropout between them"),
    "googlenet": ("GoogLeNet (9 Inception modules, no auxiliary classifiers)", 0.2, "a 3x3 stride-1 first convolution and no max-pooling after it"),
    "mobilenet_v2": ("MobileNetV2 (inverted residual blocks with depthwise convolutions)", 0.2, "stride 1 in its first convolution and in its first downsampling block"),
    "densenet121": ("DenseNet-121 (4 dense blocks with growth rate 32)", 0.0, "a 3x3 stride-1 first convolution and no max-pooling after it"),
    "shufflenet_v2_x1_0": ("ShuffleNet V2 (width 1.0, channel shuffling with grouped and depthwise convolutions)", None, "a 3x3 stride-1 first convolution and no max-pooling after it"),
    "efficientnet_b0": ("EfficientNet-B0 (mobile inverted bottlenecks with squeeze-and-excitation)", 0.2, "stride 1 in its first convolution; stochastic depth off"),
    "squeezenet1_1": ("SqueezeNet 1.1 (fire modules of 1x1 and 3x3 convolutions)", 0.5, "a 3x3 stride-1 first convolution"),
    "regnet_x_400mf": ("RegNetX-400MF (residual blocks with grouped convolutions, stage widths from the RegNet design rule)", None, "stride 1 in its first convolution"),
}
DROP_WHERE = {"vgg16_bn": "between the two fully connected layers of the classifier", "googlenet": "before the final linear layer",
              "mobilenet_v2": "before the final linear layer", "densenet121": "after the convolutions inside every dense layer",
              "efficientnet_b0": "before the final linear layer", "squeezenet1_1": "before the final 1x1 convolution that gives the class scores"}


def vision_cell(dataset, net, epochs):
    desc, drop, stem = VISION[net]
    knobs = [("lr", (1e-3, 5e-1)), ("momentum", (0.0, 0.99)), ("weight_decay", (0.0, 1e-2)), ("log2_batch_size", (6.0, 9.0)),
             ("label_smoothing", (0.0, 0.3)), ("warmup_epochs", (0.0, round(min(3.0, epochs / 2), 1))), ("nesterov", (0.0, 1.0)), ("mixup_alpha", (0.0, 1.0))]
    texts = ["peak SGD learning rate", "SGD momentum", "weight decay (L2)", "log2 of the batch size (the batch size is round(2 ** x3): 6 gives 64, 9 gives 512)",
             "label smoothing of the cross-entropy loss", "warm-up length in epochs: the learning rate rises linearly from 0 to x0 over x5 epochs, then follows a cosine decay to 0 over the remaining steps",
             "Nesterov momentum switch: on when x6 >= 0.5 (and momentum > 0), off below",
             "mixup alpha: inputs and labels of each batch are mixed with a Beta(x7, x7) weight when x7 >= 0.05; no mixup below 0.05"]
    default = [0.01 if net == "squeezenet1_1" else 0.1, 0.9, 5e-4, 7.0, 0.0, 0.0, 0.0, 0.0]  # the CIFAR recipe; without batch norm lr 0.01
    if drop is not None:
        knobs.append(("dropout", (0.0, 0.6)))
        texts.append(f"dropout probability {DROP_WHERE[net]}")
        default.append(drop)

    def decode(p):
        s = {"lr": p[0], "momentum": p[1], "weight_decay": p[2], "batch_size": int(round(2.0 ** p[3])), "label_smoothing": p[4],
             "warmup_epochs": p[5], "nesterov": bool(p[6] >= 0.5 and p[1] > 0), "mixup_alpha": p[7] if p[7] >= 0.05 else 0.0}
        if drop is not None:
            s["dropout"] = p[8]
        return s
    data = ("CIFAR-10 (10 classes, 45,000 training images of 32x32 pixels)" if dataset == "cifar10"
            else "MNIST handwritten digits (10 classes, 50,000 training images, padded to 32x32 pixels)")
    aug = "random-crop and horizontal-flip augmentation" if dataset == "cifar10" else "random shifts of up to 2 pixels"
    text = [f"Each evaluation trains {desc} from scratch on {data} for {epochs} epochs with SGD ({aug}) and returns the NEGATIVE accuracy on "
            f"{'5,000' if dataset == 'cifar10' else '10,000'} held-out validation images, so lower is better (-0.90 would mean 90 % accuracy).",
            f"The network is torchvision's implementation, adapted to 32x32 inputs: {stem}.",
            "A training that diverges is scored as random guessing (-0.10)."]
    label = {"cifar10": "CIFAR-10", "mnist": "MNIST"}[dataset]
    return Cell(f"{dataset}_{net}", "vision", dataset, net, "validation accuracy", True, 0.1, knobs, texts, default, decode, f"{epochs} training epochs per evaluation",
                "\n".join("- " + t for t in text), f"{label} {desc.split(' (')[0]} validation accuracy ({epochs} epochs per evaluation)", epochs=epochs, metric_key="accuracy")


# ---------- language models ----------
LM_SETS = {"ptb": ("the Penn Treebank (word level, 10,000-word vocabulary, 929,589 training words)", "word", "nats per word"),
           "ptbchar": ("the Penn Treebank at character level (50 characters, 5,017,482 training characters)", "character", "bits per character"),
           "wt2": ("WikiText-2 (word level, 33,278-word vocabulary, 2,088,628 training words)", "word", "nats per word"),
           "wt103": ("WikiText-103 (103 million words, cut into 8,192 byte-pair-encoding pieces)", "BPE piece", "nats per word")}
# loss of a uniform guess, per word or character (WikiText-103: 1.3307 pieces per word); a diverged training scores this
UNIFORM = {"ptb": round(math.log(10000), 2), "ptbchar": round(math.log2(50), 2), "wt2": round(math.log(33278), 2), "wt103": round(math.log(8192) * 137361065 / 103227021, 2)}


def lm_objective_text(dataset, arch_text, units):
    data, unit, value = LM_SETS[dataset]
    passes = units / {"ptb": 929589, "ptbchar": 5017482, "wt2": 2088628}.get(dataset, 1) if dataset != "wt103" else None
    read = f"{units / 1e6:.1f} million {unit}s of training text in total" + (f" (about {passes:.1f} passes over it)" if passes else " (a small part of it)")
    how = ("bits per character (lower is better; 1.5 would mean 1.5 bits)" if dataset == "ptbchar" else
           "nats per word (lower is better; 5.0 would be a perplexity of 148)" + ("; the loss over pieces is converted to the loss per word" if dataset == "wt103" else ""))
    return "\n".join(["- " + f"Each evaluation trains a language model from scratch on {data} with the AdamW optimizer, reads {read}, and returns the cross-entropy on the validation text in {how}.",
                      "- " + arch_text,
                      f"- A training that diverges or ends worse than a uniform guess over the vocabulary is scored as that guess ({UNIFORM[dataset]:g})."])


def lstm_cell(dataset, units):
    hid = {"ptb": (128, 384, 256), "ptbchar": (128, 512, 512), "wt2": (96, 240, 240), "wt103": (128, 384, 320)}[dataset]
    # at least 32 x 32 tokens per step: below that the per-step overhead makes one evaluation take ten minutes (pilot 2026-12-20)
    knobs = [("log10_lr", (-4.0, -1.5)), ("weight_decay", (0.0, 0.3)), ("dropout", (0.0, 0.7)), ("log2_batch_size", (5.0, 8.0)), ("log2_seq_len", (5.0, 8.0)),
             ("n_layers", (1.0, 3.0)), ("hidden", (float(hid[0]), float(hid[1]))), ("clip", (0.1, 5.0)), ("warmup_frac", (0.0, 0.2))]
    texts = ["log10 of AdamW's peak learning rate (-3 means 0.001)", "AdamW's decoupled weight decay (not on embeddings, biases and norms)",
             "dropout on the embeddings, between LSTM layers and on the output (one mask per sequence)", "log2 of the batch size (batch size round(2 ** x3))",
             "log2 of the back-propagation length in " + LM_SETS[dataset][1] + "s (length round(2 ** x4)); the hidden state is carried over between stretches",
             "number of LSTM layers (rounded to 1, 2 or 3)", "hidden size and embedding size, the same (rounded to a multiple of 8)",
             "gradient clipping: the gradient is scaled down when its norm exceeds x7", "warm-up as a fraction of the training steps; then a cosine decay to 0"]
    default = [-2.7, 0.0, 0.4 if dataset in ("ptb", "wt2") else (0.2 if dataset == "ptbchar" else 0.1), 6.0, 6.13 if dataset != "ptbchar" else 6.64, 2.0, float(hid[2]), 0.25, 0.0]

    def decode(p):
        return {"lr": 10.0 ** p[0], "weight_decay": p[1], "dropout": p[2], "batch_size": int(round(2.0 ** p[3])), "seq_len": int(round(2.0 ** p[4])),
                "n_layers": int(_clamp(round(p[5]), 1, 3)), "hidden": int(_clamp(8 * round(p[6] / 8), hid[0], hid[1])), "clip": p[7], "warmup_frac": p[8]}
    arch = ("The model is a stacked LSTM: an embedding layer, 1 to 3 LSTM layers of the same width, and an output layer that shares its weights with the embedding "
            f"(under 10 million parameters). The text is read as parallel streams, one per batch element.")
    return Cell(f"{dataset}_lstm", "lm", dataset, "lstm", "validation cross-entropy, " + LM_SETS[dataset][2], False, UNIFORM[dataset], knobs, texts, default, decode,
                f"{units / 1e6:.1f}M training units per evaluation", lm_objective_text(dataset, arch, units), f"{dataset} LSTM language model, validation cross-entropy ({LM_SETS[dataset][2]})",
                train_units=units, metric_key="score")


def transformer_cell(dataset, units):
    dmax = {"ptb": 320, "ptbchar": 384, "wt2": 224, "wt103": 320}[dataset]
    knobs = [("log10_lr", (-4.0, -2.0)), ("weight_decay", (0.0, 0.3)), ("dropout", (0.0, 0.5)), ("log2_batch_size", (4.0, 7.0)), ("log2_seq_len", (6.0, 9.0)),
             ("n_layers", (1.0, 4.0)), ("d_model", (96.0, float(dmax))), ("log2_heads", (1.0, 3.0)), ("mlp_ratio", (2.0, 4.0)), ("warmup_frac", (0.0, 0.3))]
    texts = ["log10 of AdamW's peak learning rate (-3 means 0.001)", "AdamW's decoupled weight decay (not on embeddings, biases and norms)",
             "dropout on the embeddings, the attention weights and every block's outputs", "log2 of the batch size (batch size round(2 ** x3))",
             "log2 of the context length in " + LM_SETS[dataset][1] + "s (length round(2 ** x4))", "number of transformer blocks (rounded to 1, 2, 3 or 4)",
             "model width (rounded to a multiple of 8 times the number of heads)", "log2 of the number of attention heads (rounded: 2, 4 or 8 heads)",
             "width of each block's feed-forward layer divided by the model width", "warm-up as a fraction of the training steps; then a cosine decay to 0"]
    default = [-3.0, 0.1, 0.1, 5.0, 7.0, 4.0, 256.0 if dmax >= 256 else 224.0, 2.0, 4.0, 0.05]

    def decode(p):
        heads = 2 ** int(_clamp(round(p[7]), 1, 3))
        unit = 8 * heads
        d = int(_clamp(unit * round(p[6] / unit), unit * math.ceil(96 / unit), unit * (dmax // unit)))
        return {"lr": 10.0 ** p[0], "weight_decay": p[1], "dropout": p[2], "batch_size": int(round(2.0 ** p[3])), "seq_len": int(round(2.0 ** p[4])),
                "n_layers": int(_clamp(round(p[5]), 1, 4)), "d_model": d, "n_heads": heads, "mlp_hidden": int(round(p[8] * d)), "clip": 1.0, "warmup_frac": p[9]}
    arch = ("The model is a GPT-style transformer: learned token and position embeddings, 1 to 4 pre-norm blocks of causal self-attention and a GELU feed-forward layer, "
            "and an output layer that shares its weights with the embedding (under 10 million parameters). Gradients are clipped to norm 1; every window of text is processed on its own, with no state carried over.")
    return Cell(f"{dataset}_transformer", "lm", dataset, "transformer", "validation cross-entropy, " + LM_SETS[dataset][2], False, UNIFORM[dataset], knobs, texts, default, decode,
                f"{units / 1e6:.1f}M training units per evaluation", lm_objective_text(dataset, arch, units), f"{dataset} transformer language model, validation cross-entropy ({LM_SETS[dataset][2]})",
                train_units=units, metric_key="score")


# ---------- GLUE / SuperGLUE ----------
TASKS = {  # description, classes, metric key, metric in words, training examples, dev examples
    "cola": ("CoLA: is the sentence grammatically acceptable?", 2, "mcc", "Matthews correlation", 8551, 1043),
    "sst2": ("SST-2: is the movie-review sentence positive or negative?", 2, "accuracy", "accuracy", 67349, 872),
    "mrpc": ("MRPC: do the two sentences mean the same?", 2, "accuracy", "accuracy", 3668, 408),
    "qqp": ("QQP: are the two questions duplicates?", 2, "accuracy", "accuracy", 363846, 40430),
    "stsb": ("STS-B: how similar are the two sentences, on a scale from 0 to 5?", 1, "pearson", "Pearson correlation", 5749, 1500),
    "mnli": ("MNLI: does the premise entail, contradict or say nothing about the hypothesis?", 3, "accuracy", "accuracy", 392702, 9815),
    "qnli": ("QNLI: does the sentence contain the answer to the question?", 2, "accuracy", "accuracy", 104743, 5463),
    "rte": ("RTE: does the first sentence entail the second?", 2, "accuracy", "accuracy", 2490, 277),
    "boolq": ("BoolQ (SuperGLUE): is the answer to the question about the passage yes or no?", 2, "accuracy", "accuracy", 9427, 3270),
    "cb": ("CB (SuperGLUE): does the text entail, contradict or say nothing about the hypothesis?", 3, "accuracy", "accuracy", 250, 56),
    "wic": ("WiC (SuperGLUE): is the word used in the same sense in both sentences? (the word is prefixed to the first sentence)", 2, "accuracy", "accuracy", 5428, 638),
    "multirc": ("MultiRC (SuperGLUE): is this answer option correct for the question about the paragraph?", 2, "accuracy", "accuracy", 27243, 4848),
}
BERTS = {"bert_uncased_L-2_H-128_A-2": ("a 2-layer BERT with hidden size 128 and 2 attention heads", "4.4"),
         "bert_uncased_L-4_H-128_A-2": ("a 4-layer BERT with hidden size 128 and 2 attention heads", "4.8"),
         "bert_uncased_L-2_H-256_A-4": ("a 2-layer BERT with hidden size 256 and 4 attention heads", "9.6")}


REPEATS = {"cb": 5, "rte": 3, "mrpc": 3, "wic": 3}


def glue_cell(task, net, cap=200_000):
    desc, n_cls, key, metric, n_train, n_dev = TASKS[task]
    bench = "SuperGLUE" if "SuperGLUE" in desc else "GLUE"
    reg = task == "stsb"
    # training length: passes over the training set, up to the example cap; a fixed number of examples where one pass exceeds it
    lo_e, hi_e, def_e = {"cb": (2.0, 40.0, 10.0), "rte": (1.0, 12.0, 4.0), "mrpc": (1.0, 12.0, 4.0), "wic": (1.0, 12.0, 4.0), "cola": (1.0, 12.0, 4.0),
                         "stsb": (1.0, 12.0, 4.0), "boolq": (1.0, 8.0, 4.0), "multirc": (1.0, 5.0, 3.0)}.get(task, (0.5, math.floor(10 * cap / n_train) / 10, 0.0))
    def_e = def_e or min(4.0, hi_e)
    fixed_length = hi_e < 1.0
    passes = cap / n_train
    chance = {"accuracy": 1.0 / max(2, n_cls), "mcc": 0.0, "pearson": 0.0}[key]
    if net == "bilstm":
        knobs = [("log10_lr", (-4.0, -2.0)), ("weight_decay", (0.0, 0.3)), ("log2_batch_size", (4.0, 8.0)), ("epochs", (lo_e, hi_e)), ("warmup_frac", (0.0, 0.2)), ("dropout", (0.0, 0.7)),
                 ("emb_dim", (50.0, 200.0)), ("hidden", (64.0, 200.0)), ("n_layers", (1.0, 2.0)), ("label_smoothing", (0.0, 0.2))]
        texts = ["log10 of AdamW's peak learning rate (-3 means 0.001)", "AdamW's decoupled weight decay (not on biases)", "log2 of the batch size (batch size round(2 ** x2))",
                 "training length in passes over the training set", "warm-up as a fraction of the steps; then a linear decay to 0",
                 "dropout on the embeddings, between LSTM layers and before the classifier", "word-piece embedding size (rounded to a multiple of 2)",
                 "LSTM hidden size per direction (rounded to a multiple of 8)", "number of bidirectional LSTM layers (rounded to 1 or 2)", "label smoothing of the cross-entropy loss"]
        default = [-3.0, 0.0, 6.0, def_e, 0.0, 0.2, 128.0, 128.0, 1.0, 0.0]

        def decode(p):
            return {"lr": 10.0 ** p[0], "weight_decay": p[1], "batch_size": int(round(2.0 ** p[2])), "epochs": p[3], "warmup_frac": p[4], "dropout": p[5],
                    "emb_dim": int(2 * round(p[6] / 2)), "hidden": int(8 * round(p[7] / 8)), "n_layers": int(_clamp(round(p[8]), 1, 2)), "label_smoothing": p[9], "max_len": 64}
        model = ("The model is trained from scratch: word-piece embeddings (30,522 pieces), a bidirectional LSTM over the whole input, max-pooling over time and a linear classifier "
                 "(under 10 million parameters).")
    else:
        size, params = BERTS[net]
        knobs = [("log10_lr", (-5.0, -2.5)), ("weight_decay", (0.0, 0.3)), ("log2_batch_size", (3.0, 7.0)), ("epochs", (lo_e, hi_e)), ("warmup_frac", (0.0, 0.3)),
                 ("hidden_dropout", (0.0, 0.4)), ("attention_dropout", (0.0, 0.4)), ("layer_decay", (0.6, 1.0)), ("log2_max_len", (5.0, 8.0))]
        texts = ["log10 of AdamW's peak learning rate (-4 means 0.0001)", "AdamW's decoupled weight decay (not on biases and layer norms)", "log2 of the batch size (batch size round(2 ** x2))",
                 "training length in passes over the training set", "warm-up as a fraction of the steps; then a linear decay to 0",
                 "dropout inside BERT and before the classifier", "dropout on the attention weights",
                 "learning-rate decay per layer: a layer k layers below the classifier gets the learning rate times x7 ** k (the embeddings lowest)",
                 "log2 of the maximum input length in word pieces (longer inputs are cut)"]
        default = [-4.0, 0.01, 5.0, def_e, 0.1, 0.1, 0.1, 1.0, 7.0]  # lr 1e-4, batch 32, 4 epochs: the miniatures' own README
        if not reg:
            knobs.append(("label_smoothing", (0.0, 0.2)))
            texts.append("label smoothing of the cross-entropy loss")
            default.append(0.0)
        if fixed_length:
            del knobs[3], texts[3], default[3]
        names = [k for k, _ in knobs]

        def decode(p):
            v = dict(zip(names, p))
            s = {"lr": 10.0 ** v["log10_lr"], "weight_decay": v["weight_decay"], "batch_size": int(round(2.0 ** v["log2_batch_size"])), "epochs": v.get("epochs", passes),
                 "warmup_frac": v["warmup_frac"], "hidden_dropout": v["hidden_dropout"], "attention_dropout": v["attention_dropout"], "layer_decay": v["layer_decay"],
                 "max_len": int(round(2.0 ** v["log2_max_len"]))}
            if not reg:
                s["label_smoothing"] = v["label_smoothing"]
            return s
        model = f"The model is {size} ({params} million parameters), pretrained by Google on books and Wikipedia; a linear classifier on its pooled output is added and everything is fine-tuned with AdamW."
    cut = f" Every evaluation trains on {cap:,} of them, sampled at random." if fixed_length else ""
    noise = f"The development set has only {n_dev} examples, so the {metric} is noisy." if n_dev < 1000 else f"The development set has {n_dev:,} examples."
    reps = REPEATS.get(task, 1)
    often = f" {reps} times with different random seeds" if reps > 1 else ""
    text = [f"Each evaluation {'trains' if net == 'bilstm' else 'fine-tunes'} a small text model{often} on {desc} It has {n_train:,} training examples.{cut} It returns the NEGATIVE {'mean ' if reps > 1 else ''}{metric} on the official development set, "
            f"so lower is better (-0.80 would mean {'a correlation of 0.80' if key != 'accuracy' else '80 % accuracy'}). {noise}", model,
            f"A training that diverges is scored as guessing ({-chance:.2f})." if chance else "A training that diverges is scored as no correlation (0)."]
    short = net.replace("bert_uncased_", "bert_") if net != "bilstm" else "bilstm"
    return Cell(f"{task}_{short}".replace("-", ""), "superglue" if bench == "SuperGLUE" else "glue", task, net, f"development-set {metric}", True, round(chance, 4), knobs, texts, default, decode,
                f"{cap:,} training examples per evaluation" if fixed_length else f"{lo_e:g} to {hi_e:g} passes over {n_train:,} training examples per evaluation", "\n".join("- " + t for t in text), f"{bench} {task} with {short}, development-set {metric}",
                train_units=cap, n_classes=n_cls, metric_key=key, repeats=reps)


L2, L4, L2W = "bert_uncased_L-2_H-128_A-2", "bert_uncased_L-4_H-128_A-2", "bert_uncased_L-2_H-256_A-4"
CELLS = {c.name: c for c in (
    # budgets per evaluation from the GPU pilot of 2026-12-20 (pilot.py): about 1 to 4 minutes on an A6000 shared with one other job;
    # SqueezeNet 1.1 (no batch norm) was replaced on MNIST by RegNetX-400MF: its default configuration stayed at chance (10.6 %)
    vision_cell("cifar10", "resnet18", 8), vision_cell("cifar10", "vgg16_bn", 10), vision_cell("cifar10", "googlenet", 4), vision_cell("cifar10", "mobilenet_v2", 5),
    vision_cell("cifar10", "densenet121", 3), vision_cell("cifar10", "shufflenet_v2_x1_0", 6),
    vision_cell("mnist", "resnet18", 2), vision_cell("mnist", "vgg16_bn", 2), vision_cell("mnist", "googlenet", 2), vision_cell("mnist", "mobilenet_v2", 2),
    vision_cell("mnist", "efficientnet_b0", 2), vision_cell("mnist", "regnet_x_400mf", 2),
    lstm_cell("ptb", 12_000_000), transformer_cell("ptb", 12_000_000), lstm_cell("ptbchar", 12_000_000), transformer_cell("ptbchar", 12_000_000),
    lstm_cell("wt2", 6_300_000), transformer_cell("wt2", 6_300_000), lstm_cell("wt103", 16_000_000), transformer_cell("wt103", 16_000_000),
    glue_cell("cola", L2W), glue_cell("sst2", L2), glue_cell("sst2", "bilstm"), glue_cell("mrpc", L4), glue_cell("qqp", L2), glue_cell("stsb", L2W), glue_cell("mnli", L2),
    glue_cell("qnli", L4), glue_cell("rte", L2W), glue_cell("boolq", L2), glue_cell("cb", L2W), glue_cell("wic", L4), glue_cell("multirc", L2))}


TEMPLATE = """You are an expert in Bayesian optimization and in training neural networks. Choose the next {{points_desc}} to evaluate in order to find the minimum of an expensive, noisy objective over a bounded box.

THE OBJECTIVE:
{objective}
{knobs}
- Use what you know about how these settings behave for this kind of training, and correct it with the history.

BUDGET:
- The whole run has {evals} evaluations. The evaluations used so far are the points in the history below. Plan so that the remaining evaluations find the lowest value you can, and use all of them.

HOW TO SEARCH:
- Model all coordinates jointly (main effects and interactions) from every point in the history, not only the best one; do not tune one coordinate at a time while the others stay fixed.
- Observations are noisy: points whose values differ only slightly may differ by noise alone. Prefer a region where several points are good over a single lucky point, and do not spend evaluations on moves too small to beat the noise.
- Late (the last 2 or 3 evaluations): exploit the best region found, at points the history has not tried.

TERMINATION:
Keep "is_complete" false until the budget is used.

RESPONSE FORMAT:
Return valid JSON only, with this structure:
{{json_format}}

REQUIREMENTS:
- Return exactly {{points_desc}}, with {n} coordinates.
- Every coordinate must lie inside its bounds: {bounds} (the list below is rounded to two decimals; values outside the true bounds are clipped).
- Do not repeat a previous point.

SEARCH SPACE:
{{bounds}}

OPTIMIZATION STATE:
{{history_section}}

{{best_info}}"""


def _num(v):
    return f"{v:g}"


def prompt(c):
    knobs = "\n".join(f"- x{i} = {t}." for i, t in enumerate(c.texts))
    bounds = ", ".join(f"x{i} in [{_num(lo)}, {_num(hi)}]" for i, (_, (lo, hi)) in enumerate(c.knobs))
    return TEMPLATE.format(objective=c.objective_text, knobs=knobs, evals=EVALS, n=len(c.knobs), bounds=bounds)


# one seed per cell ("每个轨迹只有一条"): the same for all seven optimizers, so they face the same training noise
SEEDS = {name: 100 + i for i, name in enumerate(CELLS)}
ARMS = ("luna_informed", "deepseek_informed", "glm_informed", "minimax_informed", "kimi_informed", "qwen9b_informed", "gp_warm")


# peak GPU memory to ask the queue for, in MB (pilot.py's largest corner plus a margin)
# pilot peaks: language models 6.4 GB, GLUE/SuperGLUE 1.7 GB, vision 5 GB (DenseNet-121 at batch 512: 10 GB)
NEED_MB = {name: {"lm": 9000, "vision": 8000}.get(c.family, 4000) for name, c in CELLS.items()}
NEED_MB["cifar10_densenet121"] = 13000


def order():
    """Cells with the families, and inside a family the datasets and networks, spread evenly, so that a generation stopped
    halfway is already diverse."""
    fam = {}
    for c in CELLS.values():
        fam.setdefault("glue" if "glue" in c.family else c.family, {}).setdefault(c.dataset, []).append(c.name)
    out = []
    for sets in fam.values():
        lists = [names[i % len(names):] + names[:i % len(names)] for i, names in enumerate(sets.values())]  # start each dataset at another network
        names = [l[k] for k in range(max(map(len, lists))) for l in lists if k < len(l)]
        out += [((i + 0.5) / len(names), n) for i, n in enumerate(names)]
    return [n for _, n in sorted(out)]


def check(c):
    assert len(c.knobs) == len(c.texts) == len(c.default), c.name
    for (n, (lo, hi)), v in zip(c.knobs, c.default):
        assert lo <= v <= hi, (c.name, n, v, lo, hi)
    c.decode(c.default)


for _c in CELLS.values():
    check(_c)

if __name__ == "__main__":
    if sys.argv[1] == "prompts":
        os.makedirs(PROMPTS, exist_ok=True)
        for c in CELLS.values():
            with open(os.path.join(PROMPTS, c.name + ".txt"), "w") as fh:
                fh.write(prompt(c) + "\n")
        print(len(CELLS), "prompts in", PROMPTS)
    elif sys.argv[1] == "order":
        for n in order():
            print(n, NEED_MB[n])
    elif sys.argv[1] == "seed":
        print(SEEDS[sys.argv[2]])
    elif sys.argv[1] == "json":
        print(json.dumps([{"name": c.name, "family": c.family, "dataset": c.dataset, "backbone": c.backbone, "metric": c.metric, "maximize": c.maximize} for c in CELLS.values()]))
    else:
        for c in CELLS.values():
            print(f"{c.name:32s} {c.family:9s} {len(c.knobs):2d} knobs  {c.budget_text:38s} {c.metric}")
