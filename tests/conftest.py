import os

# On macOS, the OpenMP runtimes of PyTorch and Numba (UMAP) crash or hang when
# they are used in the same process
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
