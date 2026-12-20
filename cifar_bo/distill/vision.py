"""Image classification cells: CIFAR-10 and MNIST with a torchvision backbone adapted to 32x32 inputs (3x3 stride-1 stem, no
initial pooling; MNIST images padded to 32x32 and repeated over 3 channels). Data and augmentation live on the GPU; mixed
precision. The last 5,000 (MNIST: 10,000) training images of a fixed shuffle are the validation split the optimizer sees; test
accuracy is recorded."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import DATA, DistillObjective, autocast, device, n_params, warm_then

N_VAL = {"cifar10": 5000, "mnist": 10000}  # MNIST scores lie close together, so it gets the larger validation split
STATS = {"cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)), "mnist": ((0.1307,) * 3, (0.3081,) * 3)}


def backbone(name, n_classes, dropout):
    """The torchvision network with a stem for 32x32 images; `dropout` goes to the network's own dropout where it has one."""
    import torchvision.models as M
    from torchvision.models.googlenet import BasicConv2d
    if name == "resnet18":
        net = M.resnet18(num_classes=n_classes)
        net.conv1, net.maxpool = nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.Identity()
    elif name == "vgg16_bn":
        net = M.vgg16_bn(num_classes=n_classes)
        net.avgpool = nn.Identity()  # 5 poolings take 32x32 to 1x1
        net.classifier = nn.Sequential(nn.Linear(512, 512), nn.ReLU(True), nn.Dropout(dropout), nn.Linear(512, n_classes))
    elif name == "googlenet":
        net = M.googlenet(num_classes=n_classes, aux_logits=False, transform_input=False, init_weights=True, dropout=dropout)
        net.conv1, net.maxpool1 = BasicConv2d(3, 64, kernel_size=3, stride=1, padding=1), nn.Identity()
    elif name == "mobilenet_v2":
        net = M.mobilenet_v2(num_classes=n_classes, dropout=dropout)
        net.features[0][0].stride = (1, 1)
        net.features[2].conv[1][0].stride = (1, 1)
    elif name == "densenet121":
        net = M.densenet121(num_classes=n_classes, drop_rate=dropout)
        net.features.conv0, net.features.pool0 = nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.Identity()
    elif name == "shufflenet_v2_x1_0":
        net = M.shufflenet_v2_x1_0(num_classes=n_classes)
        net.conv1[0], net.maxpool = nn.Conv2d(3, 24, 3, 1, 1, bias=False), nn.Identity()
    elif name == "efficientnet_b0":
        net = M.efficientnet_b0(num_classes=n_classes, dropout=dropout, stochastic_depth_prob=0.0)
        net.features[0][0].stride = (1, 1)
    elif name == "regnet_x_400mf":
        net = M.regnet_x_400mf(num_classes=n_classes)
        net.stem[0].stride = (1, 1)
    elif name == "squeezenet1_1":
        net = M.squeezenet1_1(num_classes=n_classes, dropout=dropout)
        net.features[0] = nn.Conv2d(3, 64, 3, 1, 1)
    else:
        raise ValueError(name)
    return net


def load_images(name):
    """uint8 train / validation / test images (N, 3, 32, 32) and labels on the device."""
    import torchvision
    if name == "cifar10":
        tr, te = (torchvision.datasets.CIFAR10(f"{DATA}/cifar10", train=t, download=False) for t in (True, False))
        xtr, xte = (torch.from_numpy(d.data).permute(0, 3, 1, 2) for d in (tr, te))
        ytr, yte = torch.tensor(tr.targets), torch.tensor(te.targets)
    else:
        tr, te = (torchvision.datasets.MNIST(f"{DATA}/mnist", train=t, download=False) for t in (True, False))
        xtr, xte = (F.pad(d.data[:, None], (2, 2, 2, 2)).repeat(1, 3, 1, 1) for d in (tr, te))
        ytr, yte = tr.targets, te.targets
    perm = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(0))
    n_val = N_VAL[name]
    va, tr_idx = perm[-n_val:], perm[:-n_val]
    dev = device()
    return {k: v.to(dev) for k, v in {"xtr": xtr[tr_idx], "ytr": ytr[tr_idx], "xva": xtr[va], "yva": ytr[va], "xte": xte, "yte": yte}.items()}


def augment(x, pad, flip):
    """Per-image random crop of uint8 images after padding with black, and a random horizontal flip."""
    B, _, H, W = x.shape
    xp = F.pad(x, (pad,) * 4)
    ys = torch.randint(0, 2 * pad + 1, (B, 1), device=x.device) + torch.arange(H, device=x.device)
    xs = torch.randint(0, 2 * pad + 1, (B, 1), device=x.device) + torch.arange(W, device=x.device)
    b = torch.arange(B, device=x.device)[:, None, None]
    out = xp[b, :, ys[:, :, None], xs[:, None, :]].permute(0, 3, 1, 2)
    if flip:
        f = torch.rand(B, device=x.device) < 0.5
        out[f] = out[f].flip(-1)
    return out


class VisionObjective(DistillObjective):
    _data = None

    def run(self, s):
        c, dev = self.cell, device()
        torch.backends.cudnn.benchmark = True
        if VisionObjective._data is None or VisionObjective._data[0] != c.dataset:
            VisionObjective._data = (c.dataset, load_images(c.dataset))
        D = VisionObjective._data[1]
        mean, std = (torch.tensor(v, device=dev)[:, None, None] for v in STATS[c.dataset])
        norm = lambda x: (x.float() / 255.0 - mean) / std  # noqa: E731
        net = backbone(c.backbone, 10, s.get("dropout", 0.0)).to(dev, memory_format=torch.channels_last)
        opt = torch.optim.SGD(net.parameters(), lr=s["lr"], momentum=s["momentum"], weight_decay=s["weight_decay"], nesterov=s["nesterov"])
        crit = nn.CrossEntropyLoss(label_smoothing=s["label_smoothing"])
        n, bs = len(D["xtr"]), s["batch_size"]
        per_epoch = n // bs
        total = c.epochs * per_epoch
        warm = min(int(round(s["warmup_epochs"] * per_epoch)), total - 1)
        beta = torch.distributions.Beta(s["mixup_alpha"], s["mixup_alpha"]) if s["mixup_alpha"] > 0 else None

        def accuracy(x, y):
            net.eval()
            hit = 0
            with torch.no_grad(), autocast(dev):
                for i in range(0, len(x), 1000):
                    hit += (net(norm(x[i:i + 1000]).to(memory_format=torch.channels_last)).argmax(1) == y[i:i + 1000]).sum().item()
            return hit / len(x)

        step, curve, val_curve = 0, [], []
        for ep in range(c.epochs):
            net.train()
            order, running = torch.randperm(n, device=dev), 0.0
            for i in range(per_epoch):
                idx = order[i * bs:(i + 1) * bs]
                x = norm(augment(D["xtr"][idx], 4 if c.dataset == "cifar10" else 2, c.dataset == "cifar10")).to(memory_format=torch.channels_last)
                y = D["ytr"][idx]
                for g in opt.param_groups:
                    g["lr"] = s["lr"] * warm_then(step, total, warm, "cosine")
                with autocast(dev):
                    if beta is not None:
                        lam, perm = float(beta.sample()), torch.randperm(bs, device=dev)
                        out = net(lam * x + (1.0 - lam) * x[perm])
                        loss = lam * crit(out, y) + (1.0 - lam) * crit(out, y[perm])
                    else:
                        loss = crit(net(x), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                running += loss.detach()
                step += 1
            train_loss = float(running) / per_epoch
            curve.append([step, round(train_loss, 4)])
            val_curve.append([step, round(accuracy(D["xva"], D["yva"]), 5)])
            if not train_loss < float("inf"):
                raise FloatingPointError("the training loss is not finite")
        return {"score": val_curve[-1][1], "val": {"accuracy": val_curve[-1][1]}, "test": {"accuracy": round(accuracy(D["xte"], D["yte"]), 5)},
                "train_loss_curve": curve, "val_curve": val_curve, "steps": step, "n_params": n_params(net)}
