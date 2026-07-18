# GEORGE on SpuCoMNIST

Implementation of the GEORGE method ([Sohoni et al., NeurIPS 2020](https://arxiv.org/abs/2011.12945)) for mitigating spurious correlations on SpuCoMNIST, using the [SpuCo package](https://spuco.readthedocs.io/).

All code and outputs are in `george_spucomnist.ipynb`.

## Setup

SpuCoMNIST groups the MNIST digits into 5 classes and colors the background so that it matches the class for 99.5% of training images. The test split is uncorrelated. A LeNet trained normally just learns to read the background color: it gets 99.5% average test accuracy but 0% on every group where the color disagrees with the class.

GEORGE tries to fix this without access to group labels:

1. Train a model with plain ERM. I only train it for 1 epoch, which matters (see notes below).
2. Get the ERM model's output logits for every training example and cluster them within each class (KMeans, k=2). Since the ERM model classifies by color, minority examples get logits pointing at the wrong class, so they end up in their own cluster. These clusters are used as inferred groups.
3. Train a fresh model with SpuCo's GroupBalanceBatchERM, which samples each inferred group equally in every batch.

## Results

Worst-group accuracy on the ground-truth test groups:

| | avg acc | worst-group acc |
|---|---|---|
| ERM | 99.49 | 0.00 |
| GEORGE | 99.65 | 30.75 |

For comparison, balancing with the ground-truth groups instead of the inferred ones (oracle) gets to about 47% worst-group under the same training budget, so the inferred groups recover a decent fraction of that. The clustering itself works essentially perfectly here: every inferred minority cluster is 100% minority, and together they contain all 243 minority training examples (there's a sanity-check cell in the notebook that verifies this against the true spurious labels, analysis only).

## Notes

Two things I ran into that seem worth writing down:

- The ERM model used for clustering has to be underfit. With 3 epochs it reaches 100% train accuracy, i.e. it memorizes the ~240 minority training examples, and once it predicts them correctly their logits no longer look any different from majority logits. Clustering then finds nothing and the whole pipeline collapses back to 0% worst-group. With 1 epoch the model is still a pure color classifier (train accuracy lands at 99.49%, basically the majority fraction) and the minorities separate cleanly.
- SpuCo ships a GeorgeInference class (UMAP + GMM with automatic cluster count) for step 2, but it silently drops clusters smaller than 25 examples / 0.5% of a class. At correlation 0.995 the minority subgroups are ~10-50 examples each, so it prunes exactly the clusters we care about and reassigns those points to majority clusters. Plain KMeans on the logits doesn't have this problem.

## Running it

```
python3 -m venv .venv && source .venv/bin/activate
pip install spuco jupyter "matplotlib<3.9"
jupyter nbconvert --to notebook --execute --inplace george_spucomnist.ipynb
```

matplotlib is pinned because spuco still calls matplotlib.cm.get_cmap, which was removed in 3.9. MNIST downloads to ./data/mnist/ on first run. Takes about 20 minutes on an M-series Mac (uses MPS if available, otherwise CUDA/CPU).
