# lear_deepintodl

**A hands-on deep learning study repo:** one roadmap, concept notes with formulas and diagrams, solved PyTorch notebooks, 21 runnable concept scripts, and 243 interview questions with answers. It combines Krish Naik bootcamp material (from [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience)), Codebasics Deep Learning exercises and takeaway PDFs, and notes on *Fundamentals of Deep Learning* (Buduma, Buduma and Papa).

**Last updated:** 2027-01-02 · See the [changelog](CHANGELOG.md).

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20demos-EE4C2C?logo=pytorch&logoColor=white)
![Roadmap](https://img.shields.io/badge/roadmap-11%20phases-blueviolet)
![Cheat sheet](https://img.shields.io/badge/cheat%20sheet-28%20sections-informational)
![Diagrams](https://img.shields.io/badge/diagrams-52-informational)
![Interview Q&A](https://img.shields.io/badge/interview%20Q%26A-243-success)
![Concept scripts](https://img.shields.io/badge/concept%20scripts-21-success)

## Quick Start (5 minutes)

```bash
git clone https://github.com/yash9614/lear_deepintodl.git
cd lear_deepintodl

uv sync                                  # Python 3.12+, installs locked CPU dependencies
uv run python concepts_code/run_all.py   # all 21 concept scripts, about a minute on CPU
```

Without uv, use pip (Linux or Windows; the concept scripts also support Python 3.10+):

```bash
python -m venv .venv
source .venv/bin/activate                # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r concepts_code/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python concepts_code/run_all.py
```

On macOS, use the same pip install command without the extra index URL.

Next, pick a study plan in [START_HERE.md](START_HERE.md) or follow the full course in [ROADMAP.md](ROADMAP.md). For notebooks and additional packages, see [Setup](docs/README_DETAILED.md#setup).

## Choose a time-boxed path

| 2 weeks | 4 weeks | 8 weeks |
|---|---|---|
| [Core interview sprint](START_HERE.md#2-week-core-interview-sprint-28-hours): 28 hours | [Core + one track](START_HERE.md#4-week-core--one-track-40-hours): 40 hours | [Fuller path](START_HERE.md#8-week-fuller-path-64-hours): 64 hours |

[START_HERE.md](START_HERE.md) lists the minimum reading, code and questions for each week. The longer, complete course is in the [ROADMAP](ROADMAP.md).

## Convenience commands

If you have GNU Make and uv, run `make help` for the available shortcuts. Without make, including on Windows PowerShell, use the plain commands:

| Make | Equivalent command |
|---|---|
| `make setup` | `uv sync --locked` |
| `make run-concepts` | `uv run --locked python concepts_code/run_all.py` |
| `make run-concepts-subset SCRIPTS="03 08"` | `uv run --locked python concepts_code/run_all.py 03 08` |
| `make links` | `python tools/check_links.py` and `python tools/check_math.py` |
| `make test` | Run the checks above and the MLOps tests; see [Makefile](Makefile) |

With pip, activate your virtual environment and run `python concepts_code/run_all.py`, optionally adding script numbers or names.

## Companion repositories

| Before this repo | After this repo |
|---|---|
| [st_aats1](https://github.com/yash9614/st_aats1): statistics and probability foundations · [ml-core-notes](https://github.com/yash9614/ml-core-notes): classical machine learning ([Classical ML vs deep learning](docs/CLASSICAL_ML_VS_DL.md)) | [generative-ai-learning-path](https://github.com/yash9614/generative-ai-learning-path): LangChain, RAG, Hugging Face · [agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path): LangGraph, agents, MCP |

## Detailed guide

The full learning tracks, complete contents and setup options are in [docs/README_DETAILED.md](docs/README_DETAILED.md):

- **Learn:** [Start here](docs/README_DETAILED.md#start-here) · [Recommended learning tracks](docs/README_DETAILED.md#recommended-learning-tracks) · [What is in this repo](docs/README_DETAILED.md#what-is-in-this-repo) · [Learning path](docs/README_DETAILED.md#learning-path) · [How to use this repo](docs/README_DETAILED.md#how-to-use-this-repo)
- **Browse:** [Docs map](docs/README_DETAILED.md#docs-map) · [Practice notebooks](docs/README_DETAILED.md#practice-notebooks) · [Concept code](docs/README_DETAILED.md#concept-code) · [MLOps example](docs/README_DETAILED.md#mlops-example) · [Streamlit apps](docs/README_DETAILED.md#streamlit-apps) · [Repository structure](docs/README_DETAILED.md#repository-structure)
- **Set up and maintain:** [Setup](docs/README_DETAILED.md#setup) · [Reference repository](docs/README_DETAILED.md#reference-repository) · [Related repositories](docs/README_DETAILED.md#related-repositories) · [Maintenance](docs/README_DETAILED.md#maintenance)

Conventions and checks: [CONTRIBUTING.md](CONTRIBUTING.md) · History: [CHANGELOG.md](CHANGELOG.md)
