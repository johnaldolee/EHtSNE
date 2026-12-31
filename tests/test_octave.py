"""Python and Matlab/Octave codes must agree (skipped without Octave)."""

import pathlib
import shutil
import subprocess

import numpy as np
import pytest
from scipy.io import loadmat, savemat

from ehtsne import ehtsne

MATLAB = pathlib.Path(__file__).parents[1] / "matlab"
OCTAVE = shutil.which("octave")


@pytest.mark.skipif(OCTAVE is None, reason="Octave is not installed")
def test_same_tree_and_embedding(tmp_path):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(100, 6)) * [5, 4, 3, 2, 1, 0.5]
    savemat(tmp_path / "in.mat", {"X": X})
    code = (
        f"addpath('{MATLAB}'); load in.mat; evalc('[Y,T,E]=ehtsne(X,10,20,1,false,true);');"
        "ptt=T.B(:,2); leaf=T.I; save('-v7','out.mat','Y','ptt','leaf','E');"
    )
    subprocess.run(
        [OCTAVE, "--no-gui", "--norc", "-q", "--eval", code],
        cwd=tmp_path, check=True, timeout=100, stdin=subprocess.DEVNULL,
    )
    out = loadmat(tmp_path / "out.mat")
    res = ehtsne(X, 10, 20, "basic")

    prototypes = np.concatenate([lv.prototypes for lv in res.tree.levels])
    np.testing.assert_array_equal(out["ptt"].ravel()[1:] - 1, prototypes)
    leaves = np.empty(100, dtype=int)
    leaves[res.tree.leaves.order] = np.repeat(np.arange(64), np.diff(res.tree.leaves.offsets))
    np.testing.assert_array_equal(out["leaf"].ravel() - 1, leaves)

    np.testing.assert_allclose(res.loss, out["E"][-1, -1], rtol=1e-4)
    np.testing.assert_allclose(res.embedding, out["Y"], atol=1e-3 * np.abs(out["Y"]).max())
