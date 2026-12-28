# 07. Convolutional neural networks

<!-- nav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 06](./06_beyond_gradient_descent.md) · Next: [Ch. 08](./08_embeddings_and_representation_learning.md) →
<!-- /nav -->

> **Source:** *Fundamentals of Deep Learning*, 2nd ed. (Nithin Buduma, Nikhil Buduma, Joe Papa; O'Reilly, 2022), chapter 7. These are paraphrased study notes with added formulas, code pointers and exam angles, not a reproduction of the book. Index: [README](./README.md).

**Repo sections:** [Cheat sheet §8, §17–18](../../DL_CONCEPTS_CHEATSHEET.md#8-convolutional-networks-and-transfer-learning) · [DL_MATH §8–9, §18](../../DL_MATH.md#18-gram-matrices-and-neural-style-transfer) · [Diagrams 7, 8, 17, 26, 36](../../DL_DIAGRAMS.md#36-neural-style-transfer-gram-matrix-losses) · [Must-know #16, #23–26](../../MUST_KNOW_CONCEPTS.md#architectures-2332) · notebooks: `CNN_Exercise/`

## Why convolutions

- **Biology:** Hubel and Wiesel (1959) found cat visual-cortex neurons that fire for oriented edges, organized in layers that build from lines to shapes to objects, with the same detector replicated across the visual field. CNNs copy this: local detectors, shared weights, hierarchy.
- **Hand-made features do not scale** (the "shortcomings of feature selection"), and a **vanilla fully connected net does not scale** to images: a $256\times256\times3$ image fed to a layer of just 1,000 units needs about 200 million weights, with no notion of locality.

## Filters and feature maps

- A **filter** is a small feature detector slid over the input; the grid of match scores is a **feature map**. Seen as a network, a filter is a set of connections **tied to the same weights** and replicated over positions (the gradient for a shared weight is the sum of the gradients at all positions).
- A **convolutional layer** has several filters (output depth = number of filters) and each filter spans the full input depth. Hyperparameters: filter size, number of filters, **stride**, **zero padding**. Output size: $\lfloor(n+2p-k)/s\rfloor+1$ ([DL_MATH §9](../../DL_MATH.md#9-convolution-arithmetic)).
- **Max pooling** keeps the largest value in each window: shrinks maps, adds small-shift tolerance, no parameters.
- **Overall architecture:** repeated [conv → ReLU → (pool)] blocks, then flatten → dense → softmax. The book builds this for MNIST and then CIFAR-10.

## Practical ingredients

- **Preprocessing pipelines for robustness:** image **augmentation** (random crops, flips, brightness/contrast jitter) and **per-image standardization** make models more robust and act as regularization.
- **Batch normalization:** per-channel standardization over the batch, then learned scale and shift. In the book's MNIST experiment, reaching 90% accuracy took more than 80,000 minibatches without BN and just over 14,000 with it, a vivid ~6x convergence speed-up. Caveats: needs reasonably large batches; train and inference behavior differ (running statistics).
- **Group normalization** (for memory-constrained / small-batch training): split channels into groups and normalize within each group **per sample**, so it does not depend on batch size. **LayerNorm = GroupNorm with one group.** ([Diagram 26](../../DL_DIAGRAMS.md#26-batchnorm-vs-layernorm-axes).)
- **Visualizing learning:** plot loss/validation curves; inspect **first-layer filters** (edges, color blobs; not noise means it is learning); and embed the penultimate-layer activations with **t-SNE** to see that images of the same class cluster together.

## Residual learning

- **Degradation problem:** very deep plain networks get *higher training error* than shallower ones. That is an optimization failure, not overfitting, because stacking identity layers on a trained shallow net would match its performance.
- **Skip connection:** output $=F(x)+x$ (or skip two layers). The identity path adds **no parameters**, needs matching dimensions, and gives gradients a direct route, so each block only has to learn a *residual*. ResNets with 30+ layers (He et al. 2015) won image classification; much deeper variants (over 100 layers) have been trained. ([Diagram 17](../../DL_DIAGRAMS.md#17-residual-block-resnet-basicblock), [05_cnn_shapes_and_resnet_block.py](../../../concepts_code/05_cnn_shapes_and_resnet_block.py).)

## Diagram: a residual block

```mermaid
flowchart LR
    X["Input x"] --> C1["Conv 3x3<br/>+ BatchNorm + ReLU"]
    C1 --> C2["Conv 3x3<br/>+ BatchNorm"]
    X -- "identity shortcut" --> ADD(("+"))
    C2 -- "residual F(x)" --> ADD
    ADD --> R["ReLU"]
    R --> Y["Output F(x) + x"]
```

The shortcut adds no parameters and gives gradients a direct path back, so very deep networks can still be optimized.

## Neural style transfer (Gatys et al.)

Use a pretrained VGG and optimize the **pixels** of a new image $x$ to match the **content** of photo $p$ and the **style** of artwork $a$:
content loss $\sum_{ij}(P_{ij}^{(l)}-X_{ij}^{(l)})^2$ on a deep layer; style loss on **Gram matrices** $G^{(l)}_{ij}=\sum_c F^{(l)}_{ic}F^{(l)}_{jc}$ (correlations between feature maps) over several layers. See [DL_MATH §18](../../DL_MATH.md#18-gram-matrices-and-neural-style-transfer) and [Diagram 36](../../DL_DIAGRAMS.md#36-neural-style-transfer-gram-matrix-losses).

## Other domains

3D convolutions on 5D tensors (time as a dimension) for **video**, 1D convolutions on **audiograms** for phoneme prediction, and convolutions for some **NLP** tasks.

## Group Normalization & Visualizing CNN Learning

- **Group Normalization (GroupNorm):** BatchNorm estimates channel-wise mean and variance across the batch dimension $N$, so its error spikes when memory constraints force small batches ($N = 1$ or $2$, common in object detection and 3-D medical imaging). GroupNorm splits the $C$ channels of **each single image** into $G$ groups of $C/G$ channels and normalizes over $(C/G, H, W)$:
  $$\mu_{n,g} = \frac{1}{(C/G)HW}\sum_{c \in g,\, h,\, w} x_{n,c,h,w}, \qquad \hat x_{n,c,h,w} = \frac{x_{n,c,h,w} - \mu_{n,g}}{\sqrt{\sigma_{n,g}^2 + \epsilon}}$$
  Two edge cases: $G=1$ is **LayerNorm**; $G=C$ is **InstanceNorm**. Verified at $N=1$ in [18_book_and_ref_notebooks_verified.py](../../../concepts_code/18_book_and_ref_notebooks_verified.py) and pictured in [Diagram 43](../../DL_DIAGRAMS.md#43-normalization-axes-batchnorm-vs-layernorm-vs-groupnorm).
- **Visualizing what a CNN learned:** the book highlights four checks beyond loss curves (where BatchNorm cuts CIFAR/MNIST 90%-accuracy training from >80,000 minibatches to ~14,000): (1) inspect first-layer filters directly (edges, color blobs), (2) find input patches that **maximally activate** a deeper neuron, (3) **occlusion sensitivity** (slide a grey mask across the image and plot the drop in class probability to see what the model relies on), and (4) project penultimate-layer embeddings with t-SNE.

## Gotchas and interview angles

- *"Why is weight sharing a good prior for images?"* Translation equivariance and far fewer parameters.
- *"BatchNorm vs GroupNorm vs LayerNorm?"* Axis of normalization and dependence on batch size.
- *"Why do skip connections help if they are 'just' an addition?"* Easier optimization: identity is the default, gradients flow through the shortcut.
- *"What does the Gram matrix capture?"* Which features co-occur, discarding where they occur: texture/style.

---

<!-- footnav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 06](./06_beyond_gradient_descent.md) · Next: [Ch. 08](./08_embeddings_and_representation_learning.md) →
<!-- /footnav -->
