# Large-Scale Training Systems

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Roadmap Phase 2 & 9](../ROADMAP.md)
<!-- /nav -->

Practical notes on techniques used when models or datasets no longer fit on a single GPU. For memory math, ZeRO/FSDP communication, tensor and pipeline parallelism, and interview questions, see the [Advanced topics overview](./ADVANCED_TOPICS_OVERVIEW.md#1-large-scale-distributed-training).

## Mixed Precision

Store and compute most operations in FP16 or BF16 while keeping a master copy of weights in FP32.

- Speeds up training and reduces memory.
- PyTorch: `torch.cuda.amp.autocast` + `GradScaler` (or the newer `torch.amp`).
- BF16 is often more stable than FP16 on modern hardware.

**Gotcha**: some operations (loss, reductions) should stay in higher precision.

## Gradient Accumulation

Simulate a larger batch size by accumulating gradients over several micro-batches before calling `optimizer.step()`.

Useful when the desired batch size does not fit in GPU memory.

```python
optimizer.zero_grad()
for micro_batch in micro_batches:
    loss = model(micro_batch) / accumulation_steps
    loss.backward()
optimizer.step()
```

## Data Parallelism

- **DistributedDataParallel (DDP)**: each GPU holds a full model replica; gradients are averaged after the backward pass. Standard for multi-GPU training on one node or across nodes.
- **Fully Sharded Data Parallel (FSDP)**: shards parameters, gradients, and optimizer states across GPUs. Dramatically reduces per-GPU memory for large models. Similar in spirit to ZeRO.

**When to use**
- DDP: models that fit on one GPU but you want speed.
- FSDP / ZeRO: models that do not fit on one GPU.

## Other Practical Techniques

| Technique | Purpose |
|-----------|---------|
| Gradient checkpointing | Trade compute for memory by recomputing activations |
| Activation offloading | Move activations to CPU |
| Tensor parallelism | Split individual layers across GPUs (common in large language models) |
| Pipeline parallelism | Split layers across GPUs and pipeline micro-batches |

## Minimal Mental Model

1. Start with mixed precision + gradient accumulation on one GPU.
2. Move to DDP when you have multiple GPUs and the model still fits.
3. Move to FSDP (or DeepSpeed ZeRO) when the model itself does not fit.
4. Add tensor/pipeline parallelism only for very large models.

## Diagram: scaling training across GPUs

```mermaid
flowchart TD
    ONE["One GPU:<br/>mixed precision +
 gradient accumulation"] --> FIT{"Model states fit<br/>on one GPU?"}
    FIT -- yes --> DDP["DDP: replicate model,<br/>all-reduce gradients"]
    FIT -- no --> FSDP["FSDP / ZeRO-3:<br/>shard parameters,<br/>gradients, optimizer"]
    FSDP --> BIG{"Still too large?"}
    BIG -- "wide layers" --> TP["Tensor parallelism<br/>within a node"]
    BIG -- "deep model" --> PP["Pipeline parallelism<br/>across stages"]
    BIG -- no --> OK["Train"]
```

Details and memory math: [Advanced topics overview](./ADVANCED_TOPICS_OVERVIEW.md#1-large-scale-distributed-training).

## Interview angles

- Why does mixed precision need a loss scaler with FP16?
- What is the difference between DDP and FSDP in terms of memory?
- How does gradient accumulation affect the effective batch size and learning rate?
- When would you use gradient checkpointing?

## Related material

- [Cheat sheet §24](./DL_CONCEPTS_CHEATSHEET.md#24-practical-training-tricks-reference)
- [concepts_code/03_optimizers_and_lr_schedules.py](../concepts_code/03_optimizers_and_lr_schedules.py)
- [concepts_code/13_save_load_and_deploy_basics.py](../concepts_code/13_save_load_and_deploy_basics.py)

Last updated: 2026-12-21
