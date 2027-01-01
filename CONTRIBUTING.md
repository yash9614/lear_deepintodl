# Contributing and maintenance notes

This is a personal study repo, so "contributing" mostly means **keeping it consistent when you add to it**. These notes capture the conventions and the checks so a future update does not drift.

[← Back to README](./README.md) · [Docs map](./docs/README.md) · [CHANGELOG](./CHANGELOG.md)

## Contents

- [Where things go](#where-things-go)
- [Writing conventions](#writing-conventions)
- [Adding a concept end to end](#adding-a-concept-end-to-end)
- [Keeping notes, concept scripts and verification scripts consistent](#keeping-notes-concept-scripts-and-verification-scripts-consistent)
- [Checks to run before committing](#checks-to-run-before-committing)
- [Turning on CI](#turning-on-ci)
- [Cleanup candidates](#cleanup-candidates)

## Where things go

| You are adding… | Put it in | Also update |
|---|---|---|
| A short explanation, formula and gotcha | [Cheat sheet](./docs/DL_CONCEPTS_CHEATSHEET.md) (append a numbered section) | Its table of contents; link from the matching [roadmap](./ROADMAP.md) phase |
| A derivation | [DL_MATH](./docs/DL_MATH.md) (append a numbered section) | The cheat sheet section links to it |
| A tick-box concept | [Must-know](./docs/MUST_KNOW_CONCEPTS.md) | Counts in README, [detailed guide](./docs/README_DETAILED.md) and [docs map](./docs/README.md) |
| A picture | [Diagrams](./docs/DL_DIAGRAMS.md) (append; never renumber) | Table of contents and the cheat sheet section |
| A question and answer | [Interview Q&A](./docs/DL_INTERVIEW_QUESTIONS.md) | The counts table at the top |
| A runnable demo | `concepts_code/NN_name.py` | [concepts_code README](./concepts_code/README.md) table; cheat sheet `Where to practice` line |
| A book chapter | [`docs/pdf_notes/`](./docs/pdf_notes/fundamentals_of_dl/README.md) | Chapter nav bar (top and bottom) |
| A round of changes | [CHANGELOG](./CHANGELOG.md) | Counts anywhere they are quoted |

Original course material (`Krish_Naik_Bootcamp_DL/`, exercise folders, notebooks) is the user's own work: **only append** (for example a "See also" line) and never delete or rewrite it unless asked.

## Writing conventions

- **One owner per idea.** Explain it in one place and link to it elsewhere; do not paste the same paragraph into two docs.
- **Notation** follows the [notation box in DL_MATH](./docs/DL_MATH.md#notation-used-in-this-repo): $\eta$ learning rate, $\beta$ momentum, $p$ dropout drop probability.
- **Math:** GitHub syntax only: `$...$` inline and `$$...$$` display. `\( \)` and `\[ \]` do not render on GitHub.
- **Numbering is stable.** Sections and diagrams are appended; links such as `DL_DIAGRAMS.md#25-...` and "diagram 25" must keep working.
- **Headings:** sentence case, numbered where the doc already numbers them. GitHub anchors drop punctuation (an en dash in a heading is removed), so test links after renaming a heading.
- **Nav bars:** every doc has `<!-- nav -->` at the top and `<!-- footnav -->` at the bottom (Back to README, Docs map, Prev, Next). Keep them when editing.
- **Diagrams:** Mermaid, labels under about 35 characters per line (use `<br/>`), decisions as diamonds with the yellow `decision` class, no more than about 15 nodes.
- **Scripts:** CPU-only, seeded, no downloads, a few seconds each, docstring with the concept, `Run:`, `Expect:` and `Docs:` lines.
- **No large files** (PDFs, datasets, model weights): `.gitignore` already blocks the usual model formats.

## Adding a concept end to end

1. Cheat sheet section (formula, gotcha, "Where to practice").
2. Derivation in DL_MATH if there is one.
3. A script in `concepts_code/` if it can be shown in a few seconds on CPU.
4. A diagram if there is a flow or a decision.
5. A Must-know item and two or three interview questions.
6. Update counts (README, docs map, CHANGELOG) and run the checks below.

## Keeping notes, concept scripts and verification scripts consistent

- When you change a number, formula or code result in the notes, cheat sheet, quiz or interview answers, update the matching script in [concepts_code](./concepts_code/README.md) or the matching verification script at the same time. Use the script headers (`Demonstrates:` and `Related note:`) and the `Docs:` line of its docstring to find the related files.
- Run the affected script, then update its expected values and assertions, its `Expect:` line, and any recorded output in the notes or the concepts_code table. Use only values measured by the actual run, and label illustrative examples as such.
- If you add or remove a dependency, update `pyproject.toml`, any matching `requirements.txt` or `requirements-notebooks.txt`, run `uv lock`, and check with `uv lock --check`. Keep `concepts_code/requirements.txt` limited to what the concept scripts import. Rename files with `git mv` and update every reference to them.
- Before committing, run `python concepts_code/run_all.py` and `python tools/check_links.py` (or `make run-concepts` and `make links`).
- Write math only as `$...$` for inline math and `$$...$$` for display math, and run `python tools/check_math.py`.

## Checks to run before committing

From the repo root:

```bash
python tools/check_links.py        # relative links and #anchors in every .md
python tools/check_math.py         # GitHub-math lint (delimiters, braces, \begin/\end)
cd tools && npm ci && node check_mermaid.mjs && cd ..   # parses every Mermaid diagram (Node 22.22+ or 24)
pip install -r concepts_code/requirements.txt           # CPU build: add --extra-index-url https://download.pytorch.org/whl/cpu
python concepts_code/run_all.py    # all 21 concept scripts, about a minute
```

With GNU Make, `make help` lists equivalent shortcuts, including `make test`, which runs the link and math checks, all concept scripts and the MLOps tests.

The link check follows GitHub's anchor rules (lowercase, punctuation removed, spaces to hyphens, `-1` suffix for repeated headings). The math check is a lint, not a renderer: it catches the mistakes that make a whole paragraph show raw TeX.

## Turning on CI

[`tools/ci/checks.yml`](./tools/ci/checks.yml) runs the three doc checks and all 21 concept scripts on every push and pull request. It sits in `tools/ci/` because the token that prepared it could not create workflow files. To enable it:

```bash
mkdir -p .github/workflows
cp tools/ci/checks.yml .github/workflows/checks.yml
git add .github && git commit -m "ci: enable checks" && git push
```

## Cleanup candidates

Listed, not deleted (nothing here was touched by the polish pass):

| Path | Why it is a candidate |
|---|---|
| `~$epLearning.docx` (repo root) | Microsoft Office lock file (162 bytes) left behind by an open document; not a real document |
| `PyTorch_Exercise/Getting_Started_with_PyTorch_Exercise (2).ipynb` | Byte-identical to `Getting_Started_with_PyTorch_Exercise.ipynb` (same checksum) |
| `PyTorch_Exercise/Getting_Started_with_PyTorch_Exercise_Solutions (2).ipynb` | Byte-identical to `..._Solutions.ipynb` (same checksum) |
| [DeepLearning.docx](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DeepLearning.docx) (42 MB), [document.pdf](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/document.pdf) (18 MB, formerly `random_files/document.pdf`), [machine-learning-crash-course.zip](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/machine-learning-crash-course.zip) (3 MB, formerly `random_files/`) | Moved to the [Course assets release](https://github.com/yash9614/lear_deepintodl/releases/tag/assets-v1); older copies remain in git history |
