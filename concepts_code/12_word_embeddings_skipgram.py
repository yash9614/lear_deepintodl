# Demonstrates: one-hot vs dense embeddings, skip-gram with negative sampling, and cosine similarity.
# Related note: docs/DL_CONCEPTS_CHEATSHEET.md sections 9 and 22 | docs/DL_DIAGRAMS.md diagram 38
# Related interview Qs: D3.25 (skip-gram with NCE), D6.226 (static vs contextual embeddings) (docs/DL_INTERVIEW_QUESTIONS.md)
"""
12 - Word embeddings: one-hot vs dense vectors, and a tiny skip-gram (word2vec) model.

Concepts: vocabulary, one-hot sparsity, nn.Embedding as a lookup table,
skip-gram with negative sampling, cosine similarity, and how words that share
contexts end up close together.

Run:     python 12_word_embeddings_skipgram.py   (~3 s on CPU)
Expect:  animals cluster with animals and vehicles with vehicles (nearest neighbours and cosine similarities).
Docs:    cheat sheet §9, §22 | diagram 38 (see docs/README.md)
"""
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0); torch.manual_seed(0)

# A toy corpus with two clear "topics" (animals vs vehicles) sharing sentence frames
animals, vehicles = ["cat", "dog", "horse", "cow"], ["car", "bus", "truck", "train"]
frames_a = ["the {} eats grass", "a {} runs in the field", "my {} sleeps at home", "the {} drinks water"]
frames_v = ["the {} needs fuel", "a {} drives on the road", "my {} parks in the garage", "the {} has wheels"]
sentences = []
for _ in range(400):
    sentences.append(random.choice(frames_a).format(random.choice(animals)).split())
    sentences.append(random.choice(frames_v).format(random.choice(vehicles)).split())

vocab = sorted({w for s in sentences for w in s})
idx = {w: i for i, w in enumerate(vocab)}
V = len(vocab)
print(f"vocab size {V}. One-hot vector for 'cat' has {V} dims with a single 1; "
      f"every pair of different one-hot words has cosine similarity 0 (no notion of meaning).")

# Skip-gram pairs: (center word, context word) within a window of 2
pairs = []
for s in sentences:
    for i, w in enumerate(s):
        for j in range(max(0, i - 2), min(len(s), i + 3)):
            if j != i:
                pairs.append((idx[w], idx[s[j]]))
pairs = torch.tensor(pairs)


class SkipGram(nn.Module):
    def __init__(self, V, d=16):
        super().__init__()
        self.center = nn.Embedding(V, d)      # the vectors we keep
        self.context = nn.Embedding(V, d)

    def forward(self, c, o, neg):
        vc = self.center(c)                                        # (B, d)
        pos = (vc * self.context(o)).sum(-1)                       # score of the true context
        negs = torch.bmm(self.context(neg), vc.unsqueeze(-1)).squeeze(-1)   # (B, k) random "noise" words
        # maximize log sigma(pos) + sum log sigma(-neg)
        return -(F.logsigmoid(pos) + F.logsigmoid(-negs).sum(-1)).mean()


model = SkipGram(V)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for epoch in range(15):
    perm = pairs[torch.randperm(len(pairs))]
    for i in range(0, len(perm), 256):
        b = perm[i:i + 256]
        neg = torch.randint(0, V, (len(b), 5))
        opt.zero_grad(); loss = model(b[:, 0], b[:, 1], neg); loss.backward(); opt.step()
print(f"final skip-gram loss {loss.item():.3f}")

E = F.normalize(model.center.weight.detach(), dim=1)


def nearest(word, k=3):
    sims = E @ E[idx[word]]
    best = sims.argsort(descending=True)[1:k + 1]
    return ", ".join(f"{vocab[i]} ({sims[i]:.2f})" for i in best)


for w in ["cat", "truck"]:
    print(f"nearest to '{w}': {nearest(w)}")
in_group = (E[idx["cat"]] @ E[idx["dog"]]).item()
cross = (E[idx["cat"]] @ E[idx["car"]]).item()
print(f"cos(cat, dog) = {in_group:.2f}  vs  cos(cat, car) = {cross:.2f}  -> shared contexts give similar vectors")
print("In a real model you would use nn.Embedding.from_pretrained(...) for GloVe/word2vec, or a Transformer's contextual embeddings.")
