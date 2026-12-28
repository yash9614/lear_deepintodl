# Demonstrates: SGD, Momentum, RMSprop, Adam and AdamW, plus StepLR, cosine, warmup, OneCycle and ReduceLROnPlateau.
# Related note: docs/DL_CONCEPTS_CHEATSHEET.md sections 5 and 16 | docs/DL_MATH.md section 7 | docs/DL_DIAGRAMS.md diagram 24
# Related interview Qs: A2.1-A2.9 (optimizers), B3.13-B3.16 (schedules, warmup, batch size, LR range test), C1.6 (Adam bias correction) (docs/DL_INTERVIEW_QUESTIONS.md)
"""
03 - Optimizers (SGD, Momentum, RMSprop, Adam, AdamW) and learning-rate schedules.

Concepts: optimizer comparison on the same model and data, StepLR,
CosineAnnealingLR, linear warmup + cosine, OneCycleLR, ReduceLROnPlateau,
and where scheduler.step() goes.

Run:     python 03_optimizers_and_lr_schedules.py   (~5 s on CPU)
Expect:  validation accuracy for each optimizer and the LR trace of each schedule.
Docs:    cheat sheet §5, §16 | DL_MATH §7 | diagram 24 (see docs/README.md)
"""
import math
import torch
import torch.nn as nn

torch.manual_seed(0)

# Synthetic 3-class data with a mildly non-linear decision boundary
N, D, K = 1500, 10, 3
X = torch.randn(N, D)
W_true = torch.randn(D, K)
y = (X @ W_true + 0.5 * torch.sin(3 * X[:, :K])).argmax(dim=1)
Xtr, ytr, Xva, yva = X[:1200], y[:1200], X[1200:], y[1200:]


def make_model():
    torch.manual_seed(1)                       # same init for every optimizer -> fair comparison
    return nn.Sequential(nn.Linear(D, 64), nn.ReLU(), nn.Linear(64, K))


def train(opt_fn, sched_fn=None, epochs=30, bs=64):
    model = make_model()
    opt = opt_fn(model.parameters())
    steps_per_epoch = math.ceil(len(Xtr) / bs)
    sched = sched_fn(opt, epochs, steps_per_epoch) if sched_fn else None
    loss_fn = nn.CrossEntropyLoss()
    lrs = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            if sched is not None and getattr(sched, "per_batch", False):
                sched.step()                     # OneCycle / warmup schedules step per batch
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva), yva).item()
            acc = (model(Xva).argmax(1) == yva).float().mean().item()
        if sched is not None and not getattr(sched, "per_batch", False):
            if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                sched.step(val_loss)             # needs the monitored metric
            else:
                sched.step()                     # epoch-based schedules step once per epoch
        lrs.append(opt.param_groups[0]["lr"])
    return val_loss, acc, lrs


print("== Optimizers (no schedule, 30 epochs) ==")
optimizers = {
    "SGD lr=0.05": lambda p: torch.optim.SGD(p, lr=0.05),
    "SGD+Momentum 0.9": lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9),
    "RMSprop lr=1e-3": lambda p: torch.optim.RMSprop(p, lr=1e-3),
    "Adam lr=1e-3": lambda p: torch.optim.Adam(p, lr=1e-3),
    "AdamW lr=1e-3 wd=0.01": lambda p: torch.optim.AdamW(p, lr=1e-3, weight_decay=0.01),
}
for name, fn in optimizers.items():
    vl, acc, _ = train(fn)
    print(f"{name:24s} val_loss {vl:.3f}  val_acc {acc:.3f}")


def warmup_cosine(opt, epochs, spb, warmup_frac=0.1):
    total = epochs * spb
    warm = int(total * warmup_frac)

    def f(step):
        if step < warm:
            return (step + 1) / warm                         # linear warmup
        prog = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * prog))          # cosine decay to 0
    s = torch.optim.lr_scheduler.LambdaLR(opt, f)
    s.per_batch = True
    return s


def one_cycle(opt, epochs, spb):
    s = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, epochs=epochs, steps_per_epoch=spb)
    s.per_batch = True
    return s


schedules = {
    "constant": None,
    "StepLR (x0.5 every 10 ep)": lambda o, e, s: torch.optim.lr_scheduler.StepLR(o, step_size=10, gamma=0.5),
    "CosineAnnealingLR": lambda o, e, s: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=e),
    "Warmup + cosine": warmup_cosine,
    "OneCycleLR": one_cycle,
    "ReduceLROnPlateau": lambda o, e, s: torch.optim.lr_scheduler.ReduceLROnPlateau(o, factor=0.5, patience=2),
}
print("\n== LR schedules with SGD+Momentum (lr=0.05) ==")
for name, sfn in schedules.items():
    vl, acc, lrs = train(lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9), sfn)
    trace = " ".join(f"{lr:.3f}" for lr in lrs[::6])
    print(f"{name:26s} val_acc {acc:.3f} | lr at epochs 0,6,12,...: {trace}")

print("\nRule: epoch schedulers -> scheduler.step() after each epoch; OneCycle/warmup -> after each optimizer.step().")
