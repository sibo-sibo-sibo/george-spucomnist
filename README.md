# GEORGE on SpuCoMNIST — Mitigating Spurious Correlations

Coding assignment: implement the **GEORGE** method ([Sohoni et al., NeurIPS 2020 — *No Subclass Left Behind*](https://arxiv.org/abs/2011.12945)) to remedy spurious correlations on **SpuCoMNIST**, using the [SpuCo package](https://spuco.readthedocs.io/).

**Notebook (code + outputs): [`george_spucomnist.ipynb`](george_spucomnist.ipynb)**

## Method

SpuCoMNIST pairs each of 5 digit classes with a background color that is spuriously correlated with the label (correlation strength 0.995 in the training split). A standard ERM model learns the color shortcut and gets **0% worst-group accuracy** on the uncorrelated test set. GEORGE fixes this **without ground-truth group labels**, in 3 steps:

1. **ERM training** — train a LeNet with standard empirical risk minimization (`spuco.robust_train.ERM`), deliberately **underfit** (1 epoch) so the model still misclassifies minority examples by their background color.
2. **Cluster inputs by their ERM outputs** — collect the ERM model's output logits for every training example and cluster them per class with KMeans, k=2 (`spuco.group_inference.Cluster`). Minority examples get logits pointing at the wrong class, so they separate into near-pure clusters — the *inferred groups*.
3. **Group-balanced retraining** — retrain a fresh model with `spuco.robust_train.GroupBalanceBatchERM`, sampling each inferred group equally in every batch.

## Results (worst-group accuracy on ground-truth test groups)

| Model | Average acc | Worst-group acc |
|---|---|---|
| ERM | ~99.5% | 0% |
| **GEORGE** | ~99.6% | **~31%** |
| Oracle (ground-truth groups, upper bound for step 3) | ~99.2% | ~47% |

Two findings from this hard setting, documented in the notebook:
- **The clustered model must be underfit.** A 3-epoch ERM model reaches 100% train accuracy by memorizing the ~240 minority training examples; their logits then stop encoding the spurious grouping and the pipeline collapses to 0% worst-group accuracy.
- **Cluster-size heuristics can silently discard the minority.** SpuCo's `GeorgeInference` (UMAP + GMM) prunes clusters below 25 examples / 0.5% of a class — larger than the minority subgroups themselves at correlation 0.995 — so direct KMeans on the logits is used instead.

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install spuco jupyter "matplotlib<3.9"  # SpuCo uses matplotlib.cm.get_cmap, removed in 3.9
jupyter nbconvert --to notebook --execute --inplace george_spucomnist.ipynb
```

MNIST downloads automatically to `./data/mnist/`. Runs on CUDA, Apple MPS, or CPU (auto-detected). Total runtime is ~20 minutes on an Apple-silicon Mac.
