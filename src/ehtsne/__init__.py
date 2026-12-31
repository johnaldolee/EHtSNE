"""Early hierarchization for t-SNE, UMAP, and other neighbor embeddings."""

from .backends import (
    Backend,
    BasicBackend,
    OpenTSNEBackend,
    SklearnBackend,
    TorchDRBackend,
    UMAPBackend,
    get_backend,
)
from .basic import basictsne
from .core import EHTSNE, EHResult, ehtsne
from .tree import BinaryTree, binatree

__version__ = "0.1.0"

__all__ = [
    "EHTSNE",
    "EHResult",
    "ehtsne",
    "basictsne",
    "binatree",
    "BinaryTree",
    "Backend",
    "BasicBackend",
    "SklearnBackend",
    "OpenTSNEBackend",
    "TorchDRBackend",
    "UMAPBackend",
    "get_backend",
]
