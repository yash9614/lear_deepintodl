# Demonstrates: autoencoder, denoising autoencoder, VAE (reparameterization, KL, ELBO) and autoencoder anomaly detection.
# Related note: docs/DL_CONCEPTS_CHEATSHEET.md section 19 | docs/DL_MATH.md section 14 | docs/DL_DIAGRAMS.md diagrams 18 and 37
# Related interview Qs: A9.3, A9.4, A9.10 (autoencoders and VAEs), B8.41-B8.42 (reparameterization, VAE loss), C1.9 (ELBO) (docs/DL_INTERVIEW_QUESTIONS.md)
"""
09 - Autoencoder, denoising autoencoder, and Variational Autoencoder (VAE).

Concepts: encoder -> bottleneck -> decoder, reconstruction loss, denoising,
latent space, reparameterization trick z = mu + sigma * eps, KL divergence to
N(0, I), ELBO, sampling new data, and AE-based anomaly detection.

Data: synthetic 20-D vectors that really live on a 2-D manifold, so a 2-D
bottleneck is enough.

Run:     python 09_autoencoder_and_vae.py   (~4 s on CPU)
Expect:  denoising cuts MSE ~6x; VAE samples have the data scale; anomalies are flagged.
Docs:    cheat sheet §19 | DL_MATH §14 | diagrams 18, 37 (see docs/README.md)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
D, LATENT = 20, 2
A = torch.randn(2, D)


def make(n):
    z = torch.randn(n, 2)
    return torch.tanh(z @ A) + 0.05 * torch.randn(n, D)         # non-linear 2-D manifold in 20-D


Xtr, Xte = make(4000), make(1000)


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 64), nn.ReLU(), nn.Linear(64, o))


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc, self.dec = mlp(D, LATENT), mlp(LATENT, D)

    def forward(self, x):
        return self.dec(self.enc(x))


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = mlp(D, 2 * LATENT)                           # outputs mu and log-variance
        self.dec = mlp(LATENT, D)

    def forward(self, x):
        mu, logvar = self.enc(x).chunk(2, dim=-1)
        eps = torch.randn_like(mu)
        z = mu + torch.exp(0.5 * logvar) * eps                   # reparameterization: gradients flow to mu, sigma
        return self.dec(z), mu, logvar


def vae_loss(x_hat, x, mu, logvar, beta=1.0):
    recon = F.mse_loss(x_hat, x, reduction="sum") / x.size(0)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)   # KL(q(z|x) || N(0,I))
    return recon + beta * kl, recon, kl


def train(model, kind, epochs=30):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for i in range(0, len(Xtr), 128):
            x = Xtr[i:i + 128]
            opt.zero_grad()
            if kind == "vae":
                x_hat, mu, logvar = model(x)
                loss = vae_loss(x_hat, x, mu, logvar)[0]
            elif kind == "denoise":
                loss = F.mse_loss(model(x + 0.3 * torch.randn_like(x)), x)   # corrupt input, reconstruct clean
            else:
                loss = F.mse_loss(model(x), x)
            loss.backward(); opt.step()
    return model


ae = train(AE(), "ae")
dae = train(AE(), "denoise")
vae = train(VAE(), "vae")
with torch.no_grad():
    print(f"AE   test reconstruction MSE: {F.mse_loss(ae(Xte), Xte):.4f}")
    noisy = Xte + 0.3 * torch.randn_like(Xte)
    print(f"Denoising: MSE(noisy, clean) {F.mse_loss(noisy, Xte):.4f} -> MSE(DAE(noisy), clean) {F.mse_loss(dae(noisy), Xte):.4f}")
    x_hat, mu, logvar = vae(Xte)
    total, recon, kl = vae_loss(x_hat, Xte, mu, logvar)
    print(f"VAE  per-sample recon {recon:.3f} + KL {kl:.3f} = -ELBO {total:.3f}")
    samples = vae.dec(torch.randn(1000, LATENT))                 # generate: sample the prior, decode
    print(f"VAE samples: mean |x| {samples.abs().mean():.3f} vs real data {Xte.abs().mean():.3f} (similar scale = sensible generations)")

    # Anomaly detection: off-manifold points reconstruct badly
    anomalies = torch.randn(200, D) * 0.7
    err_normal = ((ae(Xte) - Xte) ** 2).mean(1)
    err_anom = ((ae(anomalies) - anomalies) ** 2).mean(1)
    thr = err_normal.quantile(0.99)
    print(f"AE anomaly detection: threshold = 99th pct of normal error ({thr:.3f}); "
          f"flags {(err_anom > thr).float().mean():.0%} of anomalies, {(err_normal > thr).float().mean():.0%} of normals")
