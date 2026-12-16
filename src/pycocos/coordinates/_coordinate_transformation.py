r"""Harmonic transformation between different kinds of magnetic coordinates.

A perturbation is represented on a flux surface by

``f = sum_m f_nm(psi) exp(i*(m*theta - n*zeta))``.

Two coordinate systems share the surfaces but not the angles, so the same
``f`` has different coefficients in each of them. Axisymmetry keeps ``n`` a
good quantum number, and the poloidal coefficients are related by one matrix
per surface, ``f_target[m2] = sum_m M[m2, m] f_origin[m]``.

A system is identified by the exponents ``(i, j, k)`` of its Jacobian,
``J ~ R^i / (|grad(psi)|^j B^k)``, and by its toroidal angle: ``straight``
systems use ``zeta = phi + nu`` with straight field lines (every system built
by pycocos), the others use the geometric angle, ``zeta = phi``. All the
angles share their origin, ``theta = 0`` and ``nu = 0`` at the same point.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Sequence, Tuple, Union

import numpy as np

from .jacobian_builders import JACOBIAN_EXPONENTS

if TYPE_CHECKING:
    from ..core.magnetic_coordinates import (
        magnetic_coordinates as MagneticCoordinates,
    )


CoordinateSystem = Union[str, Sequence[float]]

_MINIMUM_THETA_POINTS = 512


def _resolve_exponents(system: CoordinateSystem) -> Tuple[float, float, float]:
    """Return ``(i, j, k)`` for a system name or an explicit triplet."""
    if isinstance(system, str):
        name = system.lower()
        if name not in JACOBIAN_EXPONENTS:
            available = ", ".join(sorted(JACOBIAN_EXPONENTS))
            raise ValueError(
                f"Coordinate system '{system}' has no known Jacobian "
                f"exponents. Use one of {available}, or pass (i, j, k)."
            )
        return JACOBIAN_EXPONENTS[name]

    exponents = tuple(float(value) for value in system)
    if len(exponents) != 3 or not np.all(np.isfinite(exponents)):
        raise ValueError("Jacobian exponents must be three finite numbers.")
    return exponents


def _as_mode_numbers(values: Any, name: str) -> np.ndarray:
    modes = np.atleast_1d(np.asarray(values))
    if modes.ndim != 1 or modes.size == 0:
        raise ValueError(f"{name} must be a nonempty vector of mode numbers.")
    if not np.all(modes == np.round(modes)):
        raise ValueError(f"{name} must contain only integers.")
    return modes.astype(np.int64)


def _angle_shift(weight: np.ndarray) -> np.ndarray:
    """Return the periodic ``theta_new - theta`` from ``d(theta_new)/d(theta)``.

    The weight may carry any constant factor. It is integrated spectrally
    along the last axis, and the shift vanishes at the first point.
    """
    ntheta = weight.shape[-1]
    harmonics = np.fft.rfft(weight, axis=-1)
    modes = np.arange(harmonics.shape[-1])
    shift = np.zeros_like(harmonics)
    shift[..., 1:] = harmonics[..., 1:] / (1j * modes[1:] * harmonics[..., :1])
    if ntheta % 2 == 0:
        # The integral of the Nyquist harmonic vanishes on the grid.
        shift[..., -1] = 0.0
    values = np.fft.irfft(shift, n=ntheta, axis=-1) * ntheta
    return values - values[..., :1]


def harmonic_transformation_matrix(
    R: np.ndarray,
    grad_psi: np.ndarray,
    B: np.ndarray,
    q: Union[float, np.ndarray],
    *,
    origin: CoordinateSystem,
    target: CoordinateSystem,
    n: int,
    m_origin: Sequence[int],
    m_target: Optional[Sequence[int]] = None,
    straight_origin: bool = True,
    straight_target: bool = True,
) -> np.ndarray:
    """Matrix taking poloidal harmonics from one coordinate system to another.

    Parameters
    ----------
    R, grad_psi, B : np.ndarray
        Major radius, ``|grad(psi)|`` and ``|B|``, with shape
        ``(..., ntheta)``. The last axis is uniform in the **origin** angle,
        ``theta[s] = 2*pi*s/ntheta``, without the periodic endpoint. Constant
        factors in ``grad_psi`` and ``B`` are irrelevant.
    q : float or np.ndarray
        Signed safety factor, scalar or with the leading shape of ``R``.
    origin, target : str or (i, j, k)
        Systems as a name in ``JACOBIAN_EXPONENTS`` or as the exponents of
        ``J ~ R^i / (|grad(psi)|^j B^k)``.
    n : int
        Toroidal mode number in ``exp(i*(m*theta - n*zeta))``.
    m_origin, m_target : sequence of int
        Poloidal mode numbers on each side. ``m_target`` defaults to
        ``m_origin``; it usually needs to be wider to hold the whole
        perturbation.
    straight_origin, straight_target : bool
        True for the straight-field-line toroidal angle, False for the
        geometric one.

    Returns
    -------
    np.ndarray
        Complex array with shape ``(..., m_target.size, m_origin.size)``.
    """
    i1, j1, k1 = _resolve_exponents(origin)
    i2, j2, k2 = _resolve_exponents(target)
    modes_in = _as_mode_numbers(m_origin, "m_origin")
    modes_out = (
        modes_in if m_target is None else _as_mode_numbers(m_target, "m_target")
    )
    toroidal_mode = int(_as_mode_numbers(n, "n").item())

    R, grad_psi, B = (
        np.asarray(values, dtype=np.float64) for values in (R, grad_psi, B)
    )
    if R.ndim == 0 or grad_psi.shape != R.shape or B.shape != R.shape:
        raise ValueError(
            "R, grad_psi and B must have matching (..., ntheta) shapes, got "
            f"{R.shape}/{grad_psi.shape}/{B.shape}."
        )
    for name, values in (("R", R), ("grad_psi", grad_psi), ("B", B)):
        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError(f"{name} must be finite and positive.")
    safety_factor = np.asarray(q, dtype=np.float64)
    if not np.all(np.isfinite(safety_factor)):
        raise ValueError("q must be finite.")
    safety_factor = np.broadcast_to(safety_factor, R.shape[:-1])[..., None]

    ntheta = R.shape[-1]
    coupling = modes_out[:, None] - modes_in[None, :]
    if 2 * np.max(np.abs(coupling)) >= ntheta:
        raise ValueError(
            f"{ntheta} poloidal points cannot resolve a coupling of "
            f"|m_target - m_origin| = {np.max(np.abs(coupling))}."
        )

    # Poloidal angle of the target: theta_target = theta + shift.
    weight = R ** (i1 - i2) * grad_psi ** (j2 - j1) * B ** (k2 - k1)
    weight = weight / np.mean(weight, axis=-1, keepdims=True)
    shift = _angle_shift(weight)

    # The PEST angle is the one for which the geometric phi is straight, so it
    # is the reference for both gauges: nu = q*(theta - theta_PEST).
    shift_pest = _angle_shift(R ** (i1 - 2) * grad_psi ** (-j1) * B ** (-k1))
    nu_difference = np.zeros_like(R)
    if straight_origin:
        nu_difference -= safety_factor * shift_pest
    if straight_target:
        nu_difference -= safety_factor * (shift - shift_pest)

    kernel = weight * np.exp(-1j * toroidal_mode * nu_difference)
    matrix = np.empty(R.shape[:-1] + coupling.shape, dtype=np.complex128)
    for row, mode in enumerate(modes_out):
        spectrum = np.fft.fft(kernel * np.exp(-1j * mode * shift), axis=-1)
        matrix[..., row, :] = spectrum[..., coupling[row] % ntheta] / ntheta
    return matrix


def _sample_surfaces(
    coordinates: MagneticCoordinates,
    psi: Optional[np.ndarray],
    ntheta: int,
    normalized_psi: bool=True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample ``R, |grad(psi)|, |B|, q`` uniformly in the fitted angle.
    
    Parameters
    ----------
    coordinates: MagneticCoordinats
        Input magnetic coordinates object with the transformation.
    psi: float array, optional
        Where to evaluate the radial positions of the elements.
    ntheta: int
        Number of elements to sample the equidistant points in theta.
    normalized_psi: bool
        Whether the input psi is considered as normalized flux, instead
        of the raw value.
    """
    coordinate_map = coordinates.coordinate_map
    if coordinate_map is None:
        raise ValueError(
            "The coordinates carry no fitted map. Build them with "
            "Equilibrium.compute_coordinates."
        )
    nodes = coordinates.coords["psi0"].values
    profiles = coordinates.deriv

    if psi is None:
        # In this case, the user provided no elements in the
        # radial direction, so we take the internal points in 
        # psi. The keyword `normalized_psi` is ignored here, 
        # as the internal values are already raw poloidal flux.
        surfaces = nodes
    else:
        psi = np.atleast_1d(np.asarray(psi, dtype=float))
        psiax = coordinates.coords.psi0.psi_axis
        psiedge = coordinates.coords.psi0.psi_boundary
        psi_normalization = psiedge - psiax
        if normalized_psi:
            # The input is normalized flux.
            psi_normalized = psi_normalization * psi + psiax
        else:
            psi_normalized = psi
        surfaces = psi_normalized

    if surfaces.ndim != 1:
        raise ValueError("psi must be a vector of flux surfaces.")
    if np.any((surfaces < np.min(nodes)) | (surfaces > np.max(nodes))):
        flags = (surfaces < np.min(nodes)) + (surfaces > np.max(nodes))
        elements_out = surfaces[flags]
        raise ValueError("psi lies outside of the fitted magnetic " +
                         f"coordinates: {elements_out} " + 
                         f"at indices {np.where(flags)[0]}")
    q, F, I = (
        np.interp(surfaces, nodes, values.values)
        for values in (profiles.q, profiles.F, profiles.I)
    )

    theta = np.linspace(0.0, 2.0 * np.pi, ntheta, endpoint=False)
    mapped = coordinate_map.differentials(
        *np.meshgrid(surfaces, theta, indexing="ij")
    )
    R = mapped.values["R"]
    grad_psi = np.sqrt(mapped.metric_contravariant[..., 0, 0])

    # Bpol = |grad(psi)|/R up to the flux normalization (Wb or Wb/rad), which
    # follows from the current: I = (1/2pi) * closed integral of Bpol dl.
    Bpol = grad_psi / R
    dl_dtheta = np.hypot(mapped.direct[..., 0, 1], mapped.direct[..., 2, 1])
    circulation = np.mean(Bpol * dl_dtheta, axis=-1)
    Bpol = Bpol * (np.abs(I) / circulation)[:, None]
    B = np.hypot(Bpol, F[:, None] / R)
    return R, grad_psi, B, q


def transformation_matrix(
    coordinates: MagneticCoordinates,
    *,
    m: Sequence[int],
    n: int,
    target: CoordinateSystem,
    m_target: Optional[Sequence[int]] = None,
    psi: Optional[np.ndarray] = None,
    straight_target: bool = True,
    ntheta: Optional[int] = None,
    normalized_psi: bool = True
) -> np.ndarray:
    """Matrix taking the harmonics of ``coordinates`` to another system.

    Parameters
    ----------
    coordinates : MagneticCoordinates
        Result of ``Equilibrium.compute_coordinates`` for the origin system.
        The target system does not need to be computed.
    m, n : sequence of int, int
        Origin poloidal mode numbers and the toroidal mode number in
        ``exp(i*(m*theta - n*zeta))``.
    target : str or (i, j, k)
        Target system, see :func:`harmonic_transformation_matrix`.
    m_target : sequence of int, optional
        Target poloidal mode numbers. Defaults to ``m``.
    psi : np.ndarray, optional
        Flux surfaces, normalized or physical according to
        ``normalized_psi``. Defaults to the radial grid of ``coordinates``.
    straight_target : bool, optional
        Whether to use the straight magnetic field line coordinates.
        False to use the geometric toroidal angle in the target.
    ntheta : int, optional
        Poloidal quadrature points. By default, at least 512 and sixteen per
        poloidal mode.
    normalized_psi : bool, optional
        Whether to consider the input psi as normalized flux.

    Returns
    -------
    np.ndarray
        Complex array with shape ``(psi.size, m_target.size, m.size)``.
    """
    origin = getattr(coordinates, "coordinate_system", None)
    if origin is None:
        raise ValueError(
            "The coordinates do not identify their coordinate system. Build "
            "them with Equilibrium.compute_coordinates."
        )
    modes_in = _as_mode_numbers(m, "m")
    modes_out = (
        modes_in if m_target is None else _as_mode_numbers(m_target, "m_target")
    )
    if ntheta is None:
        highest = int(max(np.max(np.abs(modes_in)), np.max(np.abs(modes_out))))
        ntheta = max(_MINIMUM_THETA_POINTS, 16 * highest)

    R, grad_psi, B, q = _sample_surfaces(coordinates, psi, int(ntheta), 
                                         normalized_psi=normalized_psi)
    return harmonic_transformation_matrix(
        R,
        grad_psi,
        B,
        q,
        origin=origin,
        target=target,
        n=n,
        m_origin=modes_in,
        m_target=modes_out,
        straight_target=straight_target,
    )


def transform_harmonics(
    coordinates: MagneticCoordinates,
    f: np.ndarray,
    *,
    m: Sequence[int],
    n: int,
    target: CoordinateSystem,
    m_target: Optional[Sequence[int]] = None,
    psi: Optional[np.ndarray] = None,
    straight_target: bool = True,
    ntheta: Optional[int] = None,
    normalized_psi: bool = True
) -> np.ndarray:
    """Express the harmonics ``f_nm(psi)`` in another coordinate system.

    Parameters
    ----------
    coordinates : MagneticCoordinates
        Result of ``Equilibrium.compute_coordinates`` for the system in which
        ``f`` is given. The target system does not need to be computed.
    f : np.ndarray
        Coefficients of ``exp(i*(m*theta - n*zeta))``, shape
        ``(psi.size, m.size)``.
    m, n : sequence of int, int
        Poloidal mode numbers of ``f`` and its toroidal mode number.
    target : str or (i, j, k)
        Target system, see :func:`harmonic_transformation_matrix`.
    m_target : sequence of int, optional
        Poloidal mode numbers to return. Defaults to ``m``.
    psi : np.ndarray, optional
        Poloidal flux of each row of ``f``, normalized or physical according
        to ``normalized_psi``. Defaults to the radial grid of ``coordinates``.
    straight_target : bool, optional
        Whether to use the straight magnetic field line coordinates.
        False to use the geometric toroidal angle in the target.
    ntheta : int, optional
        Poloidal quadrature points. By default, at least 512 and sixteen per
        poloidal mode.
    normalized_psi: bool
        Whether to consider the input psi as normalized flux.
    Returns
    -------
    np.ndarray
        Complex coefficients with shape ``(psi.size, m_target.size)``.
    """
    matrix = transformation_matrix(
        coordinates,
        m=m,
        n=n,
        target=target,
        m_target=m_target,
        psi=psi,
        straight_target=straight_target,
        ntheta=ntheta,
        normalized_psi=normalized_psi,
    )
    coefficients = np.asarray(f)
    expected = (matrix.shape[0], matrix.shape[2])
    if coefficients.shape != expected:
        raise ValueError(
            f"f has shape {coefficients.shape}; expected (psi, m) = {expected}."
        )
    return np.einsum("...ab,...b->...a", matrix, coefficients)


__all__ = [
    "harmonic_transformation_matrix",
    "transform_harmonics",
    "transformation_matrix",
]
