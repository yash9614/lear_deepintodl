# Free Deep Learning Resources

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · ← Prev: [Interview Q&A](./DL_INTERVIEW_QUESTIONS.md) · Next: [Gap analysis](./GAP_ANALYSIS.md) →
<!-- /nav -->

Well-known, free resources that match this repo's [roadmap](../ROADMAP.md). Every link was checked to resolve on 2026-12-14. Papers link to arXiv abstract pages (free PDFs).

> Related: [Roadmap](../ROADMAP.md) · [Must-know concepts](./MUST_KNOW_CONCEPTS.md) · [Math for DL](./DL_MATH.md)

## Contents

- [Books](#books)
- [Courses and video series](#courses-and-video-series)
- [Math refreshers](#math-refreshers)
- [Visual explainers and blog posts](#visual-explainers-and-blog-posts)
- [Key papers by roadmap phase](#key-papers-by-roadmap-phase)
- [Libraries and documentation](#libraries-and-documentation)
- [Free compute and model access](#free-compute-and-model-access)
- [Deployment and MLOps](#deployment-and-mlops)

## Books

| Resource | Why use it | Roadmap phase |
|---|---|---|
| [Dive into Deep Learning (d2l.ai)](https://d2l.ai/) | Interactive book with PyTorch code for every chapter | All |
| [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/) | The standard theory reference | 1–3, 8 |
| [Neural Networks and Deep Learning (Nielsen)](http://neuralnetworksanddeeplearning.com/) | Gentle, intuitive backprop and training chapters | 1–2 |
| [Mathematics for Machine Learning](https://mml-book.github.io/) | Linear algebra, calculus and probability for ML | 0 |

## Courses and video series

| Resource | Why use it | Roadmap phase |
|---|---|---|
| [Karpathy: Neural Networks Zero to Hero](https://karpathy.ai/zero-to-hero.html) | Build backprop, an MLP and GPT from scratch | 1, 7 |
| [3Blue1Brown: Neural networks](https://www.3blue1brown.com/topics/neural-networks) | Visual intuition for gradient descent, backprop and Transformers | 1, 7 |
| [fast.ai Practical Deep Learning](https://course.fast.ai/) | Top-down, practical training of real models | 4–5 |
| [Stanford CS231n notes](https://cs231n.github.io/) | CNNs, optimization and backprop notes | 2–5 |
| [Stanford CS224n](https://web.stanford.edu/class/cs224n/) | NLP: embeddings, RNNs, attention, Transformers | 6–7 |
| [Hugging Face LLM course](https://huggingface.co/learn/llm-course) | Tokenizers, fine-tuning and using Transformers | 7 |
| [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course) | Short refresher on ML basics | 0–1 |
| [Kaggle Learn](https://www.kaggle.com/learn) | Short hands-on micro-courses, free notebooks | 0–4 |
| [Krish Naik (YouTube)](https://www.youtube.com/@krishnaik06) | The bootcamp this repo's Krish_Naik_Bootcamp_DL folder follows | All |

## Math refreshers

| Resource | Why use it |
|---|---|
| [The Matrix Calculus You Need for Deep Learning](https://explained.ai/matrix-calculus/) | Gradients and Jacobians of layer operations |
| [Mathematics for Machine Learning](https://mml-book.github.io/) | Full background text |
| This repo: [DL_MATH.md](./DL_MATH.md) | Derivations for every formula used here |

## Visual explainers and blog posts

| Resource | Topic |
|---|---|
| [Understanding LSTM Networks (colah)](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) | LSTM gates |
| [The Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/) | Attention and Transformer blocks |
| [The Annotated Transformer (Harvard NLP)](https://nlp.seas.harvard.edu/annotated-transformer/) | Line-by-line PyTorch implementation of the paper |
| [Attention? Attention! (Lilian Weng)](https://lilianweng.github.io/posts/2018-06-24-attention/) | Survey of attention mechanisms |
| [A Recipe for Training Neural Networks (Karpathy)](http://karpathy.github.io/2019/04/25/recipe/) | Practical debugging and training process |
| [Feature Visualization (Distill)](https://distill.pub/2017/feature-visualization/) | What CNN neurons respond to |

## Key papers by roadmap phase

| Phase | Paper |
|---|---|
| 2 Optimization | [Adam (Kingma and Ba, 2014)](https://arxiv.org/abs/1412.6980) |
| 2 Optimization | [Kaiming/He initialization (He et al., 2015)](https://arxiv.org/abs/1502.01852) |
| 3 Regularization | [Dropout (Srivastava et al., 2014)](https://jmlr.org/papers/v15/srivastava14a.html) |
| 3 Regularization | [Batch Normalization (Ioffe and Szegedy, 2015)](https://arxiv.org/abs/1502.03167) |
| 4–5 CNNs | [ResNet (He et al., 2015)](https://arxiv.org/abs/1512.03385) |
| 7 Transformers | [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762) |
| 7 Transformers | [BERT (Devlin et al., 2018)](https://arxiv.org/abs/1810.04805) |
| 7 Transformers | [FlashAttention (Dao et al., 2022)](https://arxiv.org/abs/2205.14135) |
| 8 Generative | [VAE: Auto-Encoding Variational Bayes (2013)](https://arxiv.org/abs/1312.6114) |
| 8 Generative | [Generative Adversarial Nets (2014)](https://arxiv.org/abs/1406.2661) |
| 9 Modern LLM practice | [LoRA (Hu et al., 2021)](https://arxiv.org/abs/2106.09685) |
| 9 Modern LLM practice | [QLoRA (Dettmers et al., 2023)](https://arxiv.org/abs/2305.14314) |
| 9 Modern LLM practice | [RAG (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401) |

## Libraries and documentation

| Resource | Use |
|---|---|
| [PyTorch tutorials](https://pytorch.org/tutorials/) | Official tutorials, used throughout this repo |
| [Hugging Face Transformers docs](https://huggingface.co/docs/transformers) | Pretrained models, tokenizers, Trainer |
| [Hugging Face PEFT docs](https://huggingface.co/docs/peft) | LoRA, QLoRA and other adapters |

## Free compute and model access

| Resource | Use |
|---|---|
| [Google Colab](https://colab.research.google.com/) | Free GPU notebooks for the exercises |
| [Kaggle Learn and notebooks](https://www.kaggle.com/learn) | Free GPU/TPU notebooks and datasets |
| [Groq quickstart](https://console.groq.com/docs/quickstart) | Free-tier API for open-weight LLMs (useful for RAG mini-projects) |

## Deployment and MLOps

| Resource | Use |
|---|---|
| [Made With ML](https://madewithml.com/) | End-to-end MLOps course: testing, serving, monitoring |
| [Full Stack Deep Learning (2022)](https://fullstackdeeplearning.com/course/2022/) | Shipping DL systems: data, deployment, monitoring |

*Last updated: 2026-12-14*

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · ← Prev: [Interview Q&A](./DL_INTERVIEW_QUESTIONS.md) · Next: [Gap analysis](./GAP_ANALYSIS.md) →
<!-- /footnav -->
