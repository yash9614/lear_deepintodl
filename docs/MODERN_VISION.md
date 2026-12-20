# Modern Computer Vision

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Roadmap Phase 4–5](../ROADMAP.md#phase-4-convolutional-neural-networks)
<!-- /nav -->

Beyond the CNN + transfer-learning path in this repo. High-level practical notes on detection, segmentation, and Vision Transformers.

## Object Detection

**Goal**: localize objects with bounding boxes + class labels.

| Approach | Idea | When to use |
|----------|------|-------------|
| Two-stage (Faster R-CNN) | Propose regions, then classify & refine | High accuracy, offline |
| One-stage (YOLO, RetinaNet) | Predict boxes and classes in one pass | Real-time, edge devices |
| Anchor-free (FCOS, CenterNet) | Predict center + size directly | Simpler, competitive |

**Key ideas**
- Non-maximum suppression (NMS) removes duplicate boxes.
- IoU (Intersection over Union) measures box quality.
- Multi-scale feature pyramids (FPN) help with small objects.

**Practical starting point**: Ultralytics YOLOv8 / YOLOv11 or torchvision detection models. Fine-tune on your own images with a small labeled set.

## Semantic & Instance Segmentation

- **Semantic segmentation**: every pixel gets a class (U-Net, DeepLab).
- **Instance segmentation**: separate object instances (Mask R-CNN).

U-Net’s skip connections from encoder to decoder preserve spatial detail. Common in medical imaging and satellite imagery.

**Practical note**: Start with a pretrained U-Net or Mask R-CNN from torchvision / Hugging Face. Data augmentation (elastic transforms, copy-paste) is especially important.

## Vision Transformers (ViT)

Split an image into patches, treat them as tokens, and run a standard Transformer encoder.

- Needs large pretraining data or strong regularization (DeiT, MAE).
- Often competitive with or better than CNNs at scale.
- Hybrid models (CNN stem + Transformer) are common in practice.

**When to prefer**
- Large-scale classification or when you already have a strong pretrained ViT.
- Detection/segmentation heads can sit on top of a ViT backbone (DETR-style detectors).

## Quick Comparison

| Task | Typical first model | Strength |
|------|---------------------|----------|
| Classification | ResNet / EfficientNet / ViT | Transfer learning is mature |
| Detection | YOLOv8 / Faster R-CNN | Real-time vs accuracy trade-off |
| Segmentation | U-Net / Mask R-CNN | Pixel-level understanding |

## Interview angles

- Why is NMS needed in detection?
- How do residual connections and skip connections differ in purpose?
- When would you choose a one-stage over a two-stage detector?
- What problem do Vision Transformers solve that pure CNNs struggle with at very large scale?

## Where to go next

- Experiment with `torchvision.models.detection` or Ultralytics on a small custom dataset.
- For segmentation, try a pretrained U-Net on a public medical or satellite dataset.
- Related repo material: [CNN notebook](../CNN_Exercise/CNNs_Solutions_Clean.ipynb), [Transfer learning notebook](../CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb), [cheat sheet §8](./DL_CONCEPTS_CHEATSHEET.md#8-convolutional-networks-and-transfer-learning).

Last updated: 2026-12-21
