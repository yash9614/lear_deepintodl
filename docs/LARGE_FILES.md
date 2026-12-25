# Large Files

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Cleanup candidates](../CONTRIBUTING.md#cleanup-candidates)
<!-- /nav -->

The large course files now live in the GitHub Release [Course assets (large files)](https://github.com/yash9614/lear_deepintodl/releases/tag/assets-v1) (tag `assets-v1`) and were removed from this branch. Links elsewhere in the repo point at the release assets.

Sizes are the uploaded asset sizes.

| Former path in the repo | Size | Now | Download |
|---|---|---|---|
| `DeepLearning.docx` | 41 MB | Release asset | [DeepLearning.docx](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DeepLearning.docx) |
| `random_files/document.pdf` | 18 MB | Release asset | [document.pdf](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/document.pdf) |
| `DL_Takeaways_CH7.pdf` | 4.7 MB | Release asset | [DL_Takeaways_CH7.pdf](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH7.pdf) |
| `DL_Takeaways_CH8.pdf` | 5.3 MB | Release asset | [DL_Takeaways_CH8.pdf](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH8.pdf) |
| `DL_Takeaways_CH9.pdf` | 5.3 MB | Release asset | [DL_Takeaways_CH9.pdf](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH9.pdf) |
| `DL_Takeaways_CH10.pdf` | 4.2 MB | Release asset | [DL_Takeaways_CH10.pdf](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH10.pdf) |
| `DL_Takeaways_CH11.pdf` | 4.7 MB | Release asset | [DL_Takeaways_CH11.pdf](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH11.pdf) |
| `DL_Takeaways_CH12.pdf` | 5.8 MB | Release asset | [DL_Takeaways_CH12.pdf](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH12.pdf) |
| `DL_Takeaways_CH13.pdf` | 5.8 MB | Release asset | [DL_Takeaways_CH13.pdf](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH13.pdf) |
| `random_files/machine-learning-crash-course.zip` | 3.0 MB | Release asset | [machine-learning-crash-course.zip](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/machine-learning-crash-course.zip) |

## Left in the repository

These were not part of the move and are unchanged.

| File | Size | Note |
|---|---|---|
| `Telusko_Agentic_AI_Python_Playbook.pdf` | 36 KB | Small; referenced from the README |
| `random_files/First_App_Notes (1).pdf` | 16 KB | Small; not referenced |
| `PyTorch_Exercise/Getting_Started_with_PyTorch_Exercise (2).ipynb` | 12 KB | Byte-identical duplicate of the file without `(2)` |
| `PyTorch_Exercise/Getting_Started_with_PyTorch_Exercise_Solutions (2).ipynb` | 24 KB | Byte-identical duplicate of the file without `(2)` |

## Git history

Removing the files from the branch stops new clones of this branch from checking them out, but the old copies remain in earlier commits. Git history was not rewritten, and no force-push was done. Shrinking history would need a rewrite (for example filter-repo) and a force-push, which is not proposed here.

The moved filenames are listed in `.gitignore` so a local copy placed back in the working tree is not committed again by accident.

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md)
<!-- /footnav -->
