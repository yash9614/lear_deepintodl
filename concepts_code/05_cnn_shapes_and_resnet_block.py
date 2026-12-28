# Demonstrates: convolution output sizes, parameter counts, receptive field, a residual block and global average pooling.
# Related note: docs/DL_CONCEPTS_CHEATSHEET.md sections 8 and 18 | docs/DL_MATH.md section 9 | docs/DL_DIAGRAMS.md diagrams 7 and 17
# Related interview Qs: A5.1-A5.8 (kernels, pooling, receptive field, residual connections), B5.24 (conv output size), C1.7 (conv size and parameters) (docs/DL_INTERVIEW_QUESTIONS.md)
"""
05 - Convolution arithmetic, parameter counts, receptive field, and a residual block.

Concepts: output size formula, padding/stride/dilation, parameter count of
Conv2d, receptive field growth, 1x1 convolutions, global average pooling,
BasicBlock (ResNet) with a projection shortcut, and a tiny ResNet trained on
synthetic images.

Run:     python 05_cnn_shapes_and_resnet_block.py   (~3 s on CPU)
Expect:  the size formula matches nn.Conv2d for every setting; a tiny ResNet learns the synthetic task (test acc ~1.0).
Docs:    cheat sheet §8, §18 | DL_MATH §9 | diagrams 7, 17 (see docs/README.md)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


def conv_out(n, k, p=0, s=1, d=1):
    """floor((n + 2p - d*(k-1) - 1) / s) + 1, the PyTorch formula."""
    return (n + 2 * p - d * (k - 1) - 1) // s + 1


# --- 1) Verify the formula against nn.Conv2d --------------------------------
for (k, p, s, d) in [(3, 1, 1, 1), (3, 0, 1, 1), (5, 2, 2, 1), (3, 2, 1, 2), (7, 3, 2, 1)]:
    conv = nn.Conv2d(3, 8, kernel_size=k, padding=p, stride=s, dilation=d)
    real = conv(torch.zeros(1, 3, 32, 32)).shape[-1]
    print(f"k={k} p={p} s={s} d={d}: formula {conv_out(32, k, p, s, d):2d}  real {real:2d}")

# --- 2) Parameter counts ----------------------------------------------------
conv = nn.Conv2d(32, 64, 3)
print(f"\nConv2d(32->64, 3x3) params = 64*32*3*3 + 64 = {sum(p.numel() for p in conv.parameters())}")
fc = nn.Linear(32 * 28 * 28, 64)
print(f"Linear on a flattened 32x28x28 map -> 64 params = {sum(p.numel() for p in fc.parameters()):,}  "
      "(weight sharing is why convs are cheap)")

# --- 3) Receptive field of stacked 3x3 convs (stride 1) ---------------------
rf, jump = 1, 1
for layer, (k, s) in enumerate([(3, 1), (3, 1), (2, 2), (3, 1), (3, 1), (2, 2), (3, 1)], 1):
    rf += (k - 1) * jump
    jump *= s
    print(f"after layer {layer} (k={k}, s={s}): receptive field = {rf}x{rf}")


# --- 4) Residual block -------------------------------------------------------
class BasicBlock(nn.Module):
    """out = ReLU( F(x) + shortcut(x) ). Gradient can flow through the identity path."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut = nn.Identity()
        if stride != 1 or c_in != c_out:                     # 1x1 projection to match shapes
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class TinyResNet(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
        self.layer1 = BasicBlock(16, 16)
        self.layer2 = BasicBlock(16, 32, stride=2)           # 28 -> 14
        self.layer3 = BasicBlock(32, 64, stride=2)           # 14 -> 7
        self.pool = nn.AdaptiveAvgPool2d(1)                  # global average pooling -> any input size
        self.fc = nn.Linear(64, n_classes)

    def forward(self, x):
        x = self.layer3(self.layer2(self.layer1(self.stem(x))))
        return self.fc(torch.flatten(self.pool(x), 1))


# Synthetic 28x28 images: class = which quadrant holds a bright square (+ noise)
def make_images(n):
    X = torch.randn(n, 1, 28, 28) * 0.3
    y = torch.randint(0, 4, (n,))
    for i, c in enumerate(y):
        r, col = (c // 2) * 14 + 3, (c % 2) * 14 + 3
        X[i, 0, r:r + 8, col:col + 8] += 1.5
    return X, y


Xtr, ytr = make_images(1200)
Xte, yte = make_images(300)
model = TinyResNet()
print(f"\nTinyResNet params: {sum(p.numel() for p in model.parameters()):,}")
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(3):
    model.train()
    for i in range(0, len(Xtr), 64):
        opt.zero_grad()
        loss = F.cross_entropy(model(Xtr[i:i + 64]), ytr[i:i + 64])
        loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        acc = (model(Xte).argmax(1) == yte).float().mean().item()
    print(f"epoch {epoch + 1}: loss {loss.item():.3f}  test acc {acc:.3f}")
