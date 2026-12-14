# 05. Implementing neural networks in PyTorch

<!-- nav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 04](./04_training_feedforward_networks.md) · Next: [Ch. 06](./06_beyond_gradient_descent.md) →
<!-- /nav -->

> **Source:** *Fundamentals of Deep Learning*, 2nd ed. (Nithin Buduma, Nikhil Buduma, Joe Papa; O'Reilly, 2022), chapter 5. These are paraphrased study notes with added formulas, code pointers and exam angles, not a reproduction of the book. Index: [README](./README.md).

**Repo sections:** [Cheat sheet §1, §23](../../DL_CONCEPTS_CHEATSHEET.md#23-saving-loading-and-deployment-basics) · [Interview Part D (PyTorch)](../../DL_INTERVIEW_QUESTIONS.md#d1-fundamentals-and-pytorch-practice) · notebooks: `PyTorch_Exercise/`, `NeuralNetworks_PyTorch_Exercise/`

## The five building blocks the chapter walks through

| Block | Key facts | Typical use |
|---|---|---|
| **Tensors** | Create with `torch.zeros/ones/rand/tensor`; attributes `shape, dtype, device`; ops follow **broadcasting** rules when shapes are compatible | all data and parameters |
| **Autograd** | `requires_grad=True` stores gradients in `.grad`; `loss.backward()` fills them; gradients **accumulate** across calls | training |
| **`nn.Module`** | subclass, define layers in `__init__`, computation in `forward`; `model.parameters()` feeds the optimizer | every model |
| **`Dataset` / `DataLoader`** | implement `__len__` and `__getitem__`; the loader batches, shuffles each epoch and loads in parallel workers | input pipeline |
| **Training loop** | forward → loss → `optimizer.zero_grad()` → `backward()` → `optimizer.step()` | the MNIST classifier of the chapter |

## Notes worth remembering

- **Broadcasting:** two tensors are broadcastable if, aligning trailing dimensions, each pair is equal or one of them is 1. Silent broadcasting is a classic source of wrong-but-running code (e.g. $(B,1)$ minus $(B,)$ gives $(B,B)$).
- **`model.parameters()` yields references, but `state_dict()` is the clean way to save, load and edit weights** (use `copy.deepcopy(model.state_dict())` if you need an independent snapshot; plain assignment is only a reference).
- A Dataset should return one sample; **shuffle the training loader, not the validation loader**.
- The MNIST model in the chapter: flatten 784 → hidden (ReLU) → hidden (ReLU) → 10 logits, trained with cross-entropy and an SGD-family optimizer. It outputs logits, as it should.

## Gotchas and interview angles

- Forgetting `zero_grad()` makes gradients add up across batches.
- `model.eval()` + `torch.no_grad()` for evaluation; `model.train()` restores dropout/BatchNorm training behavior.
- Mismatch of dtype (float32 vs int64 labels) and device (CPU vs GPU) are the two most common runtime errors.

**Practice:** [13_save_load_and_deploy_basics.py](../../../concepts_code/13_save_load_and_deploy_basics.py); the interpolation experiment in [14_loss_landscape_and_momentum.py](../../../concepts_code/14_loss_landscape_and_momentum.py) uses `state_dict` editing exactly as the book does.

---

<!-- footnav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 04](./04_training_feedforward_networks.md) · Next: [Ch. 06](./06_beyond_gradient_descent.md) →
<!-- /footnav -->
