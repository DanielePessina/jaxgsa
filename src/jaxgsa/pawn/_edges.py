"""The edges of PAWN's equal-width classes, shared by the engines."""

from __future__ import annotations

import numpy as np
from numpy.typing import DTypeLike


def class_edges(n_classes: int, dtype: DTypeLike) -> np.ndarray:
    """Return the ``n_classes + 1`` edges of equal-width classes on ``[0, 1]``.

    The interior edges are the correctly rounded quotients ``k / n_classes``
    lowered by one ulp. The unit map multiplies by the reciprocal width, so an
    input on an edge can land one ulp below the quotient. Without the lower
    edge it would go to the class below.
    """
    edges = (np.arange(n_classes + 1) / n_classes).astype(dtype)
    edges[1:-1] = np.nextafter(edges[1:-1], np.zeros((), dtype))
    return edges
