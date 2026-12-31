"""Early hierarchization versus the usual initializations, on the repo data.

    pip install "ehtsne[opentsne,umap]" matplotlib
    pip install git+https://github.com/johnaldolee/coranking.git
    python examples/compare.py coil20 frey phoneme --backends sklearn opentsne umap

Prints the AUC of R_NX(K) (log scale in K, higher is better).
Option --save stores the curves, to be drawn by plot_rnx.py.
"""

import argparse
import pathlib
import time

import numpy as np
from coranking import coranking_matrix, quality_criteria
from scipy.io import loadmat

from ehtsne import ehtsne
from ehtsne.core import _pca

DATA = pathlib.Path(__file__).parents[1] / "data"


def load(name):
    if name == "coil20":
        return loadmat(DATA / "coil_1440.mat")["X"].astype(float), 24
    if name == "frey":
        return loadmat(DATA / "frey_rawface.mat")["ff"].T.astype(float), 32
    if name == "phoneme":
        return loadmat(DATA / "phoneme.mat")["X"].astype(float), 32
    raise ValueError(name)


def baseline(backend, X, perplexity, init, seed):
    """Regular method: its own optimizer, with early exaggeration for t-SNE."""
    if backend == "sklearn":
        from sklearn.manifold import TSNE

        return TSNE(perplexity=perplexity, init=init, random_state=seed).fit_transform(X)
    if backend == "opentsne":
        from openTSNE import TSNE

        return np.asarray(TSNE(perplexity=perplexity, initialization=init, random_state=seed).fit(X))
    if backend == "umap":
        from umap import UMAP

        return UMAP(n_neighbors=perplexity, init=init, optimizer="adam", n_jobs=1,
                    random_state=seed).fit_transform(X)
    raise ValueError(backend)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("datasets", nargs="+", choices=["coil20", "frey", "phoneme"])
    p.add_argument("--backends", nargs="+", default=["sklearn"], choices=["sklearn", "opentsne", "umap"])
    p.add_argument("--save", type=pathlib.Path, help="folder for the curves (.npz)")
    args = p.parse_args()

    for name in args.datasets:
        X, perplexity = load(name)
        X = _pca(X, 32)
        for backend in args.backends:
            runs = {
                "random": lambda: baseline(backend, X, perplexity, "random", 0),
                "pca": lambda: baseline(backend, X, perplexity, "pca", 0),
                "eh": lambda: ehtsne(X, perplexity, backend=backend).embedding,
            }
            curves = {}
            for label, run in runs.items():
                t = time.time()
                Y = run()
                t = time.time() - t
                crit = quality_criteria(coranking_matrix(X, np.asarray(Y, dtype=float)))
                curves[label] = crit["RNX"]
                print(f"{name:8s} {backend:9s} {label:7s} AUC = {100 * crit['AUC']:5.1f}   {t:5.1f} s", flush=True)
            if args.save:
                args.save.mkdir(parents=True, exist_ok=True)
                np.savez(args.save / f"{name}_{backend}.npz", K=crit["K"], **curves)


if __name__ == "__main__":
    main()
