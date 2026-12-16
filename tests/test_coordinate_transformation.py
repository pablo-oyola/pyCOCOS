"""Harmonic transformation between magnetic coordinate systems."""

from pathlib import Path
import runpy

import numpy as np
import pytest
from scipy.special import jv

from pycocos.coordinates import (
    harmonic_transformation_matrix,
    transform_harmonics,
)


EPSILON = 0.3
SOLOVEV_SCRIPT = (
    Path(__file__).parents[1] / "examples" / "solovev_equilibrium.py"
)


def _hamada_surface(ntheta=256):
    """A surface with 1/R^2 = 1 + eps*cos(theta) in the Hamada angle.

    The PEST angle is then theta + eps*sin(theta) exactly.
    """
    theta = 2.0 * np.pi * np.arange(ntheta) / ntheta
    R = (1.0 + EPSILON * np.cos(theta)) ** -0.5
    grad_psi = 1.0 + 0.2 * np.cos(theta - 0.4)
    B = 2.0 / R
    return R, grad_psi, B


def _bessel_matrix(argument, m_target, m_origin):
    k = m_origin[None, :] - m_target[:, None]
    a = argument[:, None]
    return jv(k, a) + 0.5 * EPSILON * (jv(k + 1, a) + jv(k - 1, a))


@pytest.mark.parametrize("q", [1.7, -1.7])
@pytest.mark.parametrize("straight_origin", [True, False])
@pytest.mark.parametrize("straight_target", [True, False])
def test_hamada_to_pest_matches_bessel_functions(
    q, straight_origin, straight_target
):
    n = 3
    m_origin, m_target = np.arange(-4, 7), np.arange(-12, 15)
    matrix = harmonic_transformation_matrix(
        *_hamada_surface(),
        q,
        origin="hamada",
        target="pest",
        n=n,
        m_origin=m_origin,
        m_target=m_target,
        straight_origin=straight_origin,
        straight_target=straight_target,
    )
    # zeta_PEST = phi with or without straight field lines, so only the
    # origin gauge enters.
    argument = EPSILON * (m_target - (n * q if straight_origin else 0.0))
    np.testing.assert_allclose(
        matrix,
        _bessel_matrix(argument, m_target, m_origin),
        rtol=0.0,
        atol=1.0e-13,
    )


def test_identity_and_exponent_triplets():
    surface = _hamada_surface()
    modes = np.arange(-3, 4)
    options = dict(n=2, m_origin=modes)
    identity = harmonic_transformation_matrix(
        *surface, 1.3, origin="boozer", target=(0, 0, 2), **options
    )
    np.testing.assert_allclose(identity, np.eye(modes.size), atol=1.0e-13)


def test_surfaces_are_independent():
    R, grad_psi, B = _hamada_surface()
    q = np.array([1.2, -2.4])
    options = dict(
        origin="equal_arc", target="boozer", n=2, m_origin=np.arange(5)
    )
    stacked = harmonic_transformation_matrix(
        np.stack([R, R**2]),
        np.stack([grad_psi, grad_psi]),
        np.stack([B, B]),
        q,
        **options,
    )
    for index, radius in enumerate((R, R**2)):
        single = harmonic_transformation_matrix(
            radius, grad_psi, B, q[index], **options
        )
        np.testing.assert_allclose(stacked[index], single, atol=1.0e-14)


def test_invalid_input_is_rejected():
    surface = _hamada_surface(ntheta=16)
    options = dict(n=1, m_origin=[0, 1])
    with pytest.raises(ValueError, match="exponents"):
        harmonic_transformation_matrix(
            *surface, 1.0, origin="unknown", target="pest", **options
        )
    with pytest.raises(ValueError, match="cannot resolve"):
        harmonic_transformation_matrix(
            *surface,
            1.0,
            origin="hamada",
            target="pest",
            m_target=[8],
            **options,
        )


def test_transformed_field_matches_independent_coordinate_maps(tmp_path):
    from pycocos import EQDSK

    # The g-EQDSK is a generated, untracked file: write a fresh one.
    write_solovev = runpy.run_path(str(SOLOVEV_SCRIPT))["write_solovev"]
    path = write_solovev(tmp_path / "solovev.geqdsk")
    equilibrium = EQDSK(str(path), cocos_in=1)
    origin, target = (
        equilibrium.compute_coordinates(
            system,
            lpsi=9,
            ltheta=128,
            dr_hr=5.0e-3,
            dz_hz=5.0e-3,
            rhopol_min=0.3,
            rhopol_max=0.8,
            spectral_max_mode=24,
        )
        for system in ("boozer", "hamada")
    )
    n, m, m_target = 2, np.arange(1, 4), np.arange(-25, 30)
    f = np.outer(1.0 + np.arange(9), [1.0, 0.5j, -0.3])
    g = transform_harmonics(
        origin, f, m=m, n=n, target="hamada", m_target=m_target
    )

    # Same physical points, located independently by each fitted map.
    psi, theta = np.meshgrid(
        origin.coords.psi0.values,
        np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False),
        indexing="ij",
    )
    point = target.coordinate_map.values(psi, theta)
    theta_origin = origin.coordinate_map.solve_theta(
        psi=psi, R=point["R"], z=point["z"], initial_theta=theta
    )
    nu_origin = origin.coordinate_map.values(psi, theta_origin)["nu"]

    def field(coefficients, modes, angle, nu):
        phase = np.exp(1j * (modes[:, None] * angle[:, None, :]))
        return np.einsum("pm,pmt->pt", coefficients, phase) * np.exp(
            -1j * n * nu
        )

    expected = field(f, m, theta_origin, nu_origin)
    np.testing.assert_allclose(
        field(g, m_target, theta, point["nu"]),
        expected,
        rtol=0.0,
        atol=1.0e-3 * np.max(np.abs(expected)),
    )
