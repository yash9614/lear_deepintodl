# How the Pieces Fit Together

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Roadmap](../ROADMAP.md) · [Recommended tracks](../ROADMAP.md#recommended-learning-tracks)
<!-- /nav -->

One page that shows how the repo's **tracks** connect its notes, scripts, notebooks, case studies and interview prep. The phase-by-phase order is in the [ROADMAP](../ROADMAP.md); this page is about choosing a route through it.

## Tracks, materials and interview prep

```mermaid
flowchart LR
    CORE["Core track<br/>Phases 0-3 + basic CNN"]
    VIS["Vision track<br/>Phases 4-5"]
    SEQ["Sequence / LLM track<br/>Phases 6-7 + LoRA"]
    GEN["Generative track<br/>Phase 8"]
    PROD["Production track<br/>Phase 9 + MLOps"]

    CORE --> VIS
    CORE --> SEQ
    VIS --> GEN
    SEQ --> GEN
    CORE --> PROD
    VIS --> PROD
    SEQ --> PROD
    GEN --> PROD

    NOTES["Notes: cheat sheet,<br/>math, diagrams"]
    CODE["Scripts and<br/>notebooks"]
    CASES["Case studies and<br/>capstone"]
    PREP["Interview prep:<br/>shortlist, mocks,<br/>coding drills"]

    NOTES -.-> CORE
    CODE -.-> CORE
    NOTES -.-> VIS
    CODE -.-> VIS
    NOTES -.-> SEQ
    CODE -.-> SEQ
    NOTES -.-> GEN
    CODE -.-> GEN
    PROD -.-> CASES
    CORE -.-> PREP
    SEQ -.-> PREP
    PROD -.-> PREP
    CASES -.-> PREP
```

Solid arrows show the suggested order between tracks: finish the **Core track** first, then take Vision, Sequence / LLM, Generative or Production in any order that suits your goal. Dotted arrows show which kinds of material support each track and feed interview prep.

## What each track uses

| Track | Phases | Notes | Scripts | Notebooks and projects | Interview prep |
|---|---|---|---|---|---|
| **Core** | 0–3, basic CNN | [Cheat sheet §1–7](./DL_CONCEPTS_CHEATSHEET.md#1-neuron-layer-network), [Math §1–8](./DL_MATH.md#1-vectors-matrices-and-shapes) | [01](../concepts_code/01_mlp_from_scratch_numpy.py)–[04](../concepts_code/04_batchnorm_layernorm_dropout.py), [14](../concepts_code/14_loss_landscape_and_momentum.py) | [Neural networks](../NeuralNetworks_PyTorch_Exercise/Neural_Networks_PyTorch_Solutions_Clean.ipynb), [optimizers](../Model_Optimization_Training_Exercises/Training_Algorithms_Solutions_Clean.ipynb), [regularization](../Model_Optimization_Regularization_Exercise/Regularization_Solutions_Clean.ipynb) | [Shortlist Days 1–4](./INTERVIEW_2WEEK_SHORTLIST.md#day-1-neural-networks-and-losses), [Mock 1](./MOCK_INTERVIEWS_30MIN.md#mock-1-core-dl-foundations) |
| **Vision** | 4–5 | [Cheat sheet §8, §18](./DL_CONCEPTS_CHEATSHEET.md#8-convolutional-networks-and-transfer-learning), [Modern vision](./MODERN_VISION.md) | [05](../concepts_code/05_cnn_shapes_and_resnet_block.py) | [CNNs](../CNN_Exercise/CNNs_Solutions_Clean.ipynb), [transfer learning](../CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb), [Visual Sort](../SelfStudy_IndustryCV_VisualSort/README.md) | [Shortlist Day 5](./INTERVIEW_2WEEK_SHORTLIST.md#day-5-cnns-and-transfer-learning), [Mock 2](./MOCK_INTERVIEWS_30MIN.md#mock-2-vision-and-architectures) |
| **Sequence / LLM** | 6–7 + LoRA/PEFT | [Cheat sheet §9–11](./DL_CONCEPTS_CHEATSHEET.md#9-embeddings-and-sequence-models-rnn-lstm-gru), [Transformers in depth](../Krish_Naik_Bootcamp_DL/TRANSFORMERS_IN_DEPTH.md), [Advanced topics](./ADVANCED_TOPICS_OVERVIEW.md) | [06](../concepts_code/06_rnn_lstm_gru_pytorch.py)–[08](../concepts_code/08_transformer_from_scratch.py), [12](../concepts_code/12_word_embeddings_skipgram.py), [21](../concepts_code/21_from_scratch_interview_drills.py) | [Transformers](../Transformers_Exercise/Transformers_Solutions_Clean.ipynb), [LoRA lab](../LLM_PEFT_Exercise/README.md) | [Shortlist Days 6–8](./INTERVIEW_2WEEK_SHORTLIST.md#day-6-sequence-models), [Mock 3](./MOCK_INTERVIEWS_30MIN.md#mock-3-transformers-and-modern-llms), [Coding drills](./CODING_DRILLS_FROM_SCRATCH.md) |
| **Generative** | 8 | [Cheat sheet §19–20](./DL_CONCEPTS_CHEATSHEET.md#19-autoencoders-and-vaes), [Diffusion models](./DIFFUSION_MODELS.md) | [09](../concepts_code/09_autoencoder_and_vae.py), [10](../concepts_code/10_gan_1d.py), [16](../concepts_code/16_score_matching_and_langevin.py), [20](../concepts_code/20_ddpm_toy.py) | [Generative and interpretability notes](../Krish_Naik_Bootcamp_DL/GENERATIVE_AND_INTERPRETABILITY.md) | [Shortlist Day 9](./INTERVIEW_2WEEK_SHORTLIST.md#day-9-generative-models) |
| **Production** | 9 + MLOps | [Production MLOps](./PRODUCTION_MLOPS.md), [Production checklist](./PRODUCTION_CHECKLIST.md), [Evaluation beyond accuracy](./EVALUATION_BEYOND_ACCURACY.md), [Experiment tracking](./EXPERIMENT_TRACKING.md) | [11](../concepts_code/11_metrics_and_overfitting.py), [13](../concepts_code/13_save_load_and_deploy_basics.py), [15](../concepts_code/15_interpretability_permutation_and_pdp.py) | [Case studies](./END_TO_END_CASE_STUDIES.md), [Capstone](../Capstone_Spam_LoRA/README.md) | [Shortlist Days 10, 12–13](./INTERVIEW_2WEEK_SHORTLIST.md#day-10-evaluation-beyond-accuracy), [Mock 4](./MOCK_INTERVIEWS_30MIN.md#mock-4-production-dl-and-evaluation) |

Phase 10 (capstone and interview prep) draws on every track: build one project, then work through the [2-week shortlist](./INTERVIEW_2WEEK_SHORTLIST.md) and the [mock interviews](./MOCK_INTERVIEWS_30MIN.md).

## Choosing a route

| Your goal | Route |
|---|---|
| Interviews for general ML/DL roles | Core → shortlist Week 1 → Mock 1 → Vision or Sequence / LLM |
| LLM / NLP roles | Core → Sequence / LLM → Production → Mock 3 |
| Computer vision roles | Core → Vision → Production → Mock 2 → [Case study 1](./END_TO_END_CASE_STUDIES.md#case-study-1-fine-tune-calibrate-and-monitor-a-defect-classifier) |
| Deploying models | Core → Production → case studies → Mock 4 |
| Generative modelling | Core → Vision or Sequence / LLM → Generative |

Not sure whether deep learning is the right tool at all? See [Classical ML vs deep learning](./CLASSICAL_ML_VS_DL.md).

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Roadmap](../ROADMAP.md) · [Recommended tracks](../ROADMAP.md#recommended-learning-tracks) →
<!-- /footnav -->
