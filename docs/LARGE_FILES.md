# Large Files: Inventory and Options

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Cleanup candidates](../CONTRIBUTING.md#cleanup-candidates)
<!-- /nav -->

This is a decision list, not a change. **Nothing in this table was removed, moved or converted to Git LFS.** The only file removed in this round is the Office lock file `~$epLearning.docx` (162 bytes), which the review named.

Sizes are from the working tree. "Referenced" means a Markdown file in the repo mentions the file by name or as part of a range such as `DL_Takeaways_CH7.pdf ... CH13.pdf`.

| File | Size | Referenced from | Options |
|---|---|---|---|
| `DeepLearning.docx` | 41 MB | README repository structure, CONTRIBUTING, GAP_ANALYSIS | Keep; move to a GitHub Release asset and link it; Git LFS; external link (for example Drive) |
| `random_files/document.pdf` | 18 MB | CONTRIBUTING, GAP_ANALYSIS | Keep; Release asset; Git LFS; remove later if it is not needed (your call) |
| `DL_Takeaways_CH7.pdf` | 4.7 MB | README, Krish NOTES and README (as the CH7–CH13 range) | Keep; Release assets; Git LFS |
| `DL_Takeaways_CH8.pdf` | 5.3 MB | Same range references | Keep; Release assets; Git LFS |
| `DL_Takeaways_CH9.pdf` | 5.3 MB | Same range references | Keep; Release assets; Git LFS |
| `DL_Takeaways_CH10.pdf` | 4.2 MB | Same range references | Keep; Release assets; Git LFS |
| `DL_Takeaways_CH11.pdf` | 4.7 MB | Same range references | Keep; Release assets; Git LFS |
| `DL_Takeaways_CH12.pdf` | 5.8 MB | Same range references; ROADMAP and cheat sheet link the range | Keep; Release assets; Git LFS |
| `DL_Takeaways_CH13.pdf` | 5.8 MB | Same range references | Keep; Release assets; Git LFS |
| `random_files/machine-learning-crash-course.zip` | 3.0 MB | CONTRIBUTING | Keep; Release asset; Git LFS; remove later if not needed (your call) |
| `Telusko_Agentic_AI_Python_Playbook.pdf` | 36 KB | README | Keep (small) |
| `random_files/First_App_Notes (1).pdf` | 16 KB | Not referenced | Keep; remove later if not needed (your call) |
| `PyTorch_Exercise/Getting_Started_with_PyTorch_Exercise (2).ipynb` | 12 KB | CONTRIBUTING (cleanup candidates) | Byte-identical duplicate of the file without `(2)`; keep or delete (your call) |
| `PyTorch_Exercise/Getting_Started_with_PyTorch_Exercise_Solutions (2).ipynb` | 24 KB | CONTRIBUTING (cleanup candidates) | Byte-identical duplicate of the file without `(2)`; keep or delete (your call) |

## What the options mean

- **Keep:** simplest. The packed git history is about 66 MB, so clones are slower but nothing breaks.
- **GitHub Release asset:** upload the file to a release and replace it in the repo with a link. Old commits still contain the file unless history is rewritten, which is not proposed here.
- **Git LFS:** keeps a pointer in git and stores the content separately. Cloning needs `git lfs`, and GitHub LFS has storage and bandwidth quotas.
- **External link:** host the file elsewhere and link it. Links can rot.

Changing history (for example `git lfs migrate` or filter-repo) rewrites commits and needs a force-push, so it should only happen if you decide to.

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md)
<!-- /footnav -->
