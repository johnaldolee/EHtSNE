# EH t-SNE: early hierarchization for t-SNE and UMAP

Early hierarchization replaces the initialization *and* the early exaggeration
of t-SNE, in **Python** and **Matlab/Octave**. This is the companion repository
of our papers:

- J.A. Lee *et al.* Forget early exaggeration in t-SNE: early hierarchization
  preserves global structure. ESANN 2024.
  [PDF](https://www.esann.org/sites/default/files/proceedings/2024/ES2024-146.pdf)
- J.A. Lee *et al.* Improving on early exaggeration in t-SNE: early
  hierarchization better preserves global structure. Neurocomputing, 131882.
  [doi:10.1016/j.neucom.2025.131882](https://doi.org/10.1016/j.neucom.2025.131882)

## Principle

1. Hierarchize the data in a space-partitioning binary tree. Each branch is
   summarized by its prototype, the point closest to the branch average.
2. Run t-SNE **without early exaggeration** on the prototypes of the successive
   tree levels (4, 8, 16, ... points), then on all N points. The perplexity is
   the target one, limited to half the number of points.
3. Between two runs, each point splits into its two children, at the same
   location, and the embedding shrinks by a factor of 4.

The first runs see the data from afar and lay out the global structure; the next
ones refine it. The complexity of t-SNE is unchanged, up to a constant factor.

Early hierarchization only *leads*; any method of neighbor embedding can be the
*workhorse*, provided that it accepts initial coordinates and that its early
exaggeration can be disabled.

## Python

```bash
pip install "ehtsne[opentsne,umap] @ git+https://github.com/johnaldolee/EHtSNE.git"
```

scikit-learn is the default workhorse; the others are optional (extras
`opentsne`, `umap`, `torchdr`).

```python
from ehtsne import EHTSNE, ehtsne

Y = EHTSNE(perplexity=30).fit_transform(X)                  # scikit-learn
Y = EHTSNE(perplexity=30, backend="opentsne").fit_transform(X)
Y = EHTSNE(perplexity=15, backend="umap").fit_transform(X)  # 15 neighbors

res = ehtsne(X, perplexity=30)
res.embedding, res.loss, res.tree
res.levels      # indices, perplexity, loss, and embedding on each level
```

| `backend` | Method | Notes |
|---|---|---|
| `"sklearn"` | `sklearn.manifold.TSNE` | at least 250 iterations per level |
| `"opentsne"` | `openTSNE.TSNE` | Barnes-Hut or interpolation (large N) |
| `"torchdr"` | `torchdr.TSNE`, or another class with `method=` | CPU or GPU with `device=` |
| `"umap"` | `umap.UMAP` | umap-learn 0.6 or later; see below |
| `"basic"` | exact t-SNE, port of `basictsne.m` | O(N²); the only one that inherits momenta |
| a function | `f(X, Y0, perplexity, n_iter)` | returns `Y`, or `(Y, loss)` |

Options of a backend go in `backend_params`, for instance
`backend_params={"angle": 0.3}` with scikit-learn.

**UMAP.** `perplexity` is the number of neighbors. UMAP always rescales its
initialization, so that the shrinkage between levels has no effect. The adapter
selects the "adam" optimizer, which at least preserves the aspect ratio, and adds
a tiny noise, since UMAP expects distinct initial locations.

**TorchDR and UMAP together.** On macOS, using both in the same Python process can
crash or hang (conflict between OpenMP runtimes). Setting the environment variable
`NUMBA_THREADING_LAYER=workqueue` before starting Python avoids it.

## Matlab / Octave

```matlab
addpath('matlab', 'data')
Y = ehtsne(X, 30);                        % Matlab's tsne, or basictsne in Octave
Y = ehtsne(X, 30, 1000, 1, false, true);  % basictsne (exact, inherits momenta)

% any other method, through a function handle
own = @(X, Y0, pxt, itr) my_embedding(X, Y0, pxt, itr);  % returns [Y, E]
Y = ehtsne(X, 30, 1000, 1, false, own);
```

`build_mex` compiles an optional MEX file that speeds up the tree. Type
`help ehtsne` for all arguments. The folder also holds `basictsne.m` (exact
t-SNE), `sbdr_abd_ms.m` (multi-scale SNE, Lee *et al.* Neurocomputing 2015) and
`nx_scores.m` (quality assessment).

With `basictsne`, Python and Octave build the same tree and give the same
embedding up to rounding errors (`tests/test_octave.py`). The regularization
argument `reg` of `basictsne.m` is not available in Python.

**Tree type.** The papers present a vantage-point tree. The Matlab code splits
branches along the coordinate with the largest variance (`"kd"`), which is the
default here; `tree="vp"` uses all coordinates (Python).

## Results

R_NX(K) measures the preservation of K-ary neighborhoods, from local (left) to
global (right); higher is better.

![R_NX curves with scikit-learn](docs/rnx_sklearn.png)

Area under the curves (%, log scale in K), after PCA to 32 dimensions:

| Data | Workhorse | Random | PCA | EH |
|---|---|---|---|---|
| COIL-20 | scikit-learn | 62.6 | 63.6 | **65.0** |
| | openTSNE | 62.9 | **64.4** | 64.2 |
| | UMAP | 38.1 | **47.0** | 46.0 |
| Frey faces | scikit-learn | 56.2 | 56.0 | **56.7** |
| | openTSNE | 56.9 | **57.0** | **57.0** |
| | UMAP | 38.6 | **42.9** | 41.9 |
| Phoneme | scikit-learn | 46.5 | 48.2 | **48.6** |
| | openTSNE | 47.0 | **49.2** | 48.3 |
| | UMAP | 34.1 | **36.9** | 35.6 |

These are single runs with default settings, not a benchmark; see the paper for
repeated experiments with the Matlab code. Reproduce them with
[`examples/compare.py`](examples/compare.py), which needs
[coranking](https://github.com/johnaldolee/coranking).

## Repository

- `src/ehtsne`, `tests`: Python package and its tests (`pytest`)
- `matlab`: Matlab/Octave code; `matlab/experiments` reproduces the second paper
  (`EHtsne_runallexp.m`); `matlab/tests` holds the tests (`test_ehtsne`)
- `data`: a selection of data sets
- `examples`: comparison of initializations
