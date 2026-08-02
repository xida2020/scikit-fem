r"""Conforming Hu-Zhang stress elements on affine triangles.

The local space is ``P_p(K; S)``, ``p >= 3``, where ``S`` denotes symmetric
2-by-2 matrices.  Vertex and cell-interior directions use a Cartesian
Frobenius-orthonormal frame; facet directions use ``nn``, ``sym(nt)`` and
``tt`` in the canonical global-facet frame.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import numpy as np
from numpy import ndarray

from ..discrete_field import DiscreteField
from ..element import Element
from ...refdom import RefTri


__all__ = ["ElementTriHZ", "ElementTriHZ3", "ElementTriHZ4"]

_FACETS = ((0, 1), (1, 2), (0, 2))
_SQRT2 = np.sqrt(2.0)
_CARTESIAN = np.array(
    [
        [[1.0, 0.0], [0.0, 0.0]],
        [[0.0, 1.0 / _SQRT2], [1.0 / _SQRT2, 0.0]],
        [[0.0, 0.0], [0.0, 1.0]],
    ]
)


class _Basis(NamedTuple):
    """Scalar Lagrange index and its matrix direction.

    ``facet is None`` selects Cartesian direction ``0, 1, 2``; otherwise the
    direction is ``0 = nn``, ``1 = sym(nt)``, or ``2 = tt``.
    """

    alpha: tuple[int, int, int]
    facet: Optional[int]
    direction: int


def _edge_index(p: int, facet: int, slot: int) -> tuple[int, int, int]:
    alpha = [0, 0, 0]
    a, b = _FACETS[facet]
    alpha[a], alpha[b] = p - slot, slot
    return tuple(alpha)


def _basis_data(p: int) -> list[_Basis]:
    vertices = [tuple(p if j == i else 0 for j in range(3)) for i in range(3)]
    edges = [[_edge_index(p, f, k) for k in range(1, p)] for f in range(3)]
    interior = [
        (a, b, p - a - b)
        for a in range(1, p - 1)
        for b in range(1, p - a)
    ]

    data = (
        [_Basis(a, None, d) for a in vertices for d in range(3)]
        + [_Basis(a, f, d) for f, edge in enumerate(edges) for a in edge for d in range(2)]
        + [_Basis(a, f, 2) for f, edge in enumerate(edges) for a in edge]
        + [_Basis(a, None, d) for a in interior for d in range(3)]
    )
    expected = 3 * (p + 1) * (p + 2) // 2
    if len(data) != expected:
        raise RuntimeError(f"Hu-Zhang dimension error: {len(data)} != {expected}.")
    return data


def _factor(p: int, degree: int, coordinate: ndarray) -> tuple[ndarray, ndarray]:
    """One normalized barycentric Lagrange factor and its derivative."""
    value = np.ones_like(coordinate, dtype=float)
    derivative = np.zeros_like(coordinate, dtype=float)
    for j in range(degree):
        factor = (p * coordinate - j) / (j + 1)
        derivative = derivative * factor + value * p / (j + 1)
        value *= factor
    return value, derivative


def _lagrange(p: int, alpha: tuple[int, int, int], X: ndarray) -> tuple[ndarray, ndarray]:
    """Equidistant nodal ``P_p`` basis value and reference gradient."""
    X = np.asarray(X, dtype=float)
    if X.ndim not in (2, 3) or X.shape[0] != 2:
        raise ValueError("X must have shape (2, nq) or (2, ne, nq).")

    bary = np.stack((1.0 - X[0] - X[1], X[0], X[1]))
    pairs = [_factor(p, degree, coordinate) for degree, coordinate in zip(alpha, bary)]
    values, derivatives = (np.stack(items) for items in zip(*pairs))
    partial = np.stack(
        (
            derivatives[0] * values[1] * values[2],
            values[0] * derivatives[1] * values[2],
            values[0] * values[1] * derivatives[2],
        )
    )
    return np.prod(values, axis=0), np.stack((partial[1] - partial[0], partial[2] - partial[0]))


class ElementTriHZ(Element):
    """Two-dimensional conforming Hu-Zhang element of degree ``p >= 3``."""

    refdom = RefTri
    edge_dofs = 0

    def __init__(self, p: int = 3):
        if not isinstance(p, (int, np.integer)):
            raise TypeError("p must be an integer.")
        if (p := int(p)) < 3:
            raise ValueError("ElementTriHZ requires p >= 3.")

        self.p = self.maxdeg = p
        self.nodal_dofs = 3
        self.facet_dofs = 2 * (p - 1)
        self.interior_dofs = 3 * p * (p - 1) // 2
        self._basis = _basis_data(p)
        self.doflocs = np.array([(b.alpha[1] / p, b.alpha[2] / p) for b in self._basis])
        self.dofnames = (
            ["sigma_11", "sigma_12", "sigma_22"]
            + ["sigma_nn", "sigma_nt"] * (p - 1)
            + ["sigma_tt"] * (3 * (p - 1))
            + ["sigma_11", "sigma_12", "sigma_22"] * ((p - 1) * (p - 2) // 2)
        )

    @staticmethod
    def _cells(mesh, tind) -> ndarray:
        cells = np.arange(mesh.t.shape[1], dtype=np.int32)
        return np.atleast_1d(cells[slice(None) if tind is None else tind])

    @staticmethod
    def _check_mesh(mesh, cells: ndarray) -> None:
        if not bool(getattr(mesh, "affine", False)):
            raise NotImplementedError("ElementTriHZ supports affine MeshTri1 meshes only.")
        if np.any(np.diff(mesh.t[:, cells], axis=0) < 0):
            raise ValueError(
                "ElementTriHZ requires sorted triangle vertex indices; "
                "use MeshTri1(sort_t=True) and do not call mesh.oriented()."
            )

    @staticmethod
    def _matrix(mesh, basis: _Basis, cells: ndarray) -> ndarray:
        if basis.facet is None:
            return np.broadcast_to(_CARTESIAN[basis.direction, :, :, None], (2, 2, len(cells)))

        facets = mesh.t2f[basis.facet, cells]
        endpoints = mesh.facets[:, facets]
        tangent = mesh.p[:, endpoints[1]] - mesh.p[:, endpoints[0]]
        length = np.linalg.norm(tangent, axis=0)
        if np.any(length <= np.finfo(float).eps):
            raise ValueError("Degenerate facet in ElementTriHZ.")
        tangent /= length
        normal = np.stack((-tangent[1], tangent[0]))

        if basis.direction == 1:
            nt = np.einsum("i...,j...->ij...", normal, tangent)
            return (nt + nt.swapaxes(0, 1)) / _SQRT2
        vector = normal if basis.direction == 0 else tangent
        return np.einsum("i...,j...->ij...", vector, vector)

    def gbasis(
        self,
        mapping,
        X: ndarray,
        i: int,
        tind: Optional[ndarray] = None,
    ):
        """Evaluate the matrix value and its row-wise divergence."""
        if not 0 <= i < len(self._basis):
            self._index_error()

        cells = self._cells(mapping.mesh, tind)
        self._check_mesh(mapping.mesh, cells)
        value_ref, gradient_ref = _lagrange(self.p, self._basis[i].alpha, X)
        invDF = mapping.invDF(X, cells)
        nelements, npoints = invDF.shape[2:]

        value_ref = np.broadcast_to(value_ref, (nelements, npoints))
        if gradient_ref.ndim == 2:
            gradient_ref = gradient_ref[:, None, :]
        gradient_ref = np.broadcast_to(gradient_ref, (2, nelements, npoints))
        gradient = np.einsum("ijkl,ikl->jkl", invDF, gradient_ref)
        matrix = self._matrix(mapping.mesh, self._basis[i], cells)

        return (
            DiscreteField(
                value=np.einsum("ije,eq->ijeq", matrix, value_ref),
                div=np.einsum("ije,jeq->ieq", matrix, gradient),
            ),
        )


class ElementTriHZ3(ElementTriHZ):
    """Cubic Hu-Zhang element."""

    def __init__(self):
        super().__init__(3)


class ElementTriHZ4(ElementTriHZ):
    """Quartic Hu-Zhang element."""

    def __init__(self):
        super().__init__(4)
