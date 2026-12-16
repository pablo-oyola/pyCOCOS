"""
Library for the magnetic coordinates class handler that
eases the access and control of the magnetic coordinates.
"""

import numpy as np
import xarray as xr
import os
import hashlib
from typing import Union, Optional, Tuple, Dict, Any, Mapping, List
from scipy.interpolate import RectBivariateSpline
from scipy.interpolate import RegularGridInterpolator
from copy import copy

from ..coordinates.coordinate_map import SpectralCoordinateMap

import logging
logger = logging.getLogger('magneticcoords')


def _require_matplotlib_pyplot():
    """
    Import matplotlib pyplot lazily for plotting helpers.
    """
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is required for magnetic coordinate plotting. "
            "Install pyCOCOS with plotting extras: pip install 'pyCOCOS[plot]'."
        ) from exc
    return plt

class magnetic_coordinates:
    """
    Container for magnetic coordinates and transformation routines.

    This class stores magnetic coordinate transformations and provides
    methods to transform between cylindrical (R, z, phi) and magnetic
    (psi, theta, zeta) coordinate systems. ``coords['nu']`` stores the
    axisymmetric gauge shift in ``zeta = phi + nu(psi, theta)``.

    Parameters
    ----------
    coords : xr.Dataset
        Dataset containing ``psi``, ``theta``, and the ``nu`` gauge table.
    deriv : xr.Dataset
        Dataset containing derivatives of coordinate transformations
    Raxis : float
        Radial position of the magnetic axis
    zaxis : float
        Vertical position of the magnetic axis
    pad : int, optional
        Number of padding points for periodic boundary conditions. Default is 0

    Attributes
    ----------
    coords : xr.Dataset
        Magnetic coordinate data
    deriv : xr.Dataset
        Derivative data
    lame_mag : xr.Dataset
        Lamé factors for magnetic coordinates
    metric_covariant : xr.Dataset
        Covariant metric coefficients in magnetic coordinates (`g_ij`)
    metric_contravariant : xr.Dataset
        Contravariant metric coefficients in magnetic coordinates (`g^ij`)
    Raxis : float
        Radial position of magnetic axis
    zaxis : float
        Vertical position of magnetic axis
    nthtpad : int
        Number of theta padding points

    Examples
    --------
    >>> coords = mag_coords(R=2.0, z=0.0)  # Transform to magnetic coords
    >>> cyl_coords = mag_coords.transform_inverse(psi=0.5, thetamag=0.0)
    """
    _METRIC_INDEX_ORDER = ("psi", "theta", "zeta")

    def __init__(
        self,
        coords: xr.Dataset,
        deriv: xr.Dataset,
        Raxis: float,
        zaxis: float,
        pad: int = 0,
        build_metric_cache: bool = True,
    ) -> None:
        """
        Initialize the magnetic coordinate object.

        Parameters
        ----------
        coords : xr.Dataset
            Dataset containing the magnetic coordinates and the toroidal
            gauge shift as ``nu``.
        deriv : xr.Dataset
            Dataset containing the derivatives of the magnetic coordinates
        Raxis : float
            R position of the magnetic axis
        zaxis : float
            z position of the magnetic axis
        pad : int, optional
            Number of padding points for periodic boundaries. Default is 0
        build_metric_cache : bool, optional
            Build Lamé factors and both metric tensors eagerly. Set to
            ``False`` to defer these derived R-z arrays until first access.
            Default is ``True`` for backward compatibility.
        """
        if "nu" not in coords:
            raise ValueError("coords must contain the toroidal gauge shift 'nu'.")

        self.coords = coords.copy()
        self.deriv = deriv
        if not isinstance(build_metric_cache, (bool, np.bool_)):
            raise TypeError("build_metric_cache must be boolean.")

        # Lamé factors and metric tensors duplicate several full R-z arrays.
        # Preserve historical eager construction by default while allowing the
        # coordinate builder to defer that cost until these products are used.
        self._lame_mag_cache: Optional[xr.Dataset] = None
        self._metric_covariant_cache: Optional[xr.Dataset] = None
        self._metric_contravariant_cache: Optional[xr.Dataset] = None
        self._metric_missing_terms: List[str] = []
        self._cyl2mag_sampling_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._cyl2mag_sampling_cache_hits = 0
        self._cyl2mag_sampling_cache_misses = 0
        if build_metric_cache:
            self._ensure_lame_cache()
            self._ensure_metric_cache()
        
        # Storing the axis position.
        self.Raxis = Raxis
        self.zaxis = zaxis

        # and the padding introduced to the geometrical poloidal angle.
        self.nthtpad = pad

    def _build_lame_cache(self) -> xr.Dataset:
        """Build Lamé factors from the cylindrical coordinate tangents."""
        required = (
            "dR_dpsi", "dz_dpsi", "dphi_dpsi",
            "dR_dtheta", "dz_dtheta", "dphi_dtheta",
            "dR_dzeta", "dz_dzeta", "dphi_dzeta", "R",
        )
        if any(name not in self.deriv for name in required):
            return xr.Dataset()
        lame = xr.Dataset()
        lame['h_psi'] = np.sqrt(self.deriv.dR_dpsi**2 +
                                self.deriv.dz_dpsi**2 +
                                self.deriv.R**2 * self.deriv.dphi_dpsi**2)
        lame['h_theta'] = np.sqrt(self.deriv.dR_dtheta**2 +
                                  self.deriv.dz_dtheta**2 +
                                  self.deriv.R**2 * self.deriv.dphi_dtheta**2)
        lame['h_zeta'] = np.sqrt(self.deriv.dR_dzeta**2 +
                                 self.deriv.dz_dzeta**2 +
                                 self.deriv.R**2 * self.deriv.dphi_dzeta**2)
        return lame

    def _ensure_lame_cache(self) -> None:
        if self._lame_mag_cache is None:
            self._lame_mag_cache = self._build_lame_cache()

    def _ensure_metric_cache(self) -> None:
        if (
            self._metric_covariant_cache is None
            or self._metric_contravariant_cache is None
        ):
            (
                self._metric_covariant_cache,
                self._metric_contravariant_cache,
            ) = self._build_metric_cache()

    @property
    def lame_mag(self) -> xr.Dataset:
        """Lamé factors, constructed on first access when deferred."""
        self._ensure_lame_cache()
        assert self._lame_mag_cache is not None
        return self._lame_mag_cache

    @property
    def metric_covariant(self) -> xr.Dataset:
        """Covariant metric cache, constructed on first access when deferred."""
        self._ensure_metric_cache()
        assert self._metric_covariant_cache is not None
        return self._metric_covariant_cache

    @property
    def metric_contravariant(self) -> xr.Dataset:
        """Contravariant metric cache, constructed on first access when deferred."""
        self._ensure_metric_cache()
        assert self._metric_contravariant_cache is not None
        return self._metric_contravariant_cache

    @property
    def metric_cache_built(self) -> bool:
        """Whether both full R-z metric caches have been materialized."""
        return (
            self._metric_covariant_cache is not None
            and self._metric_contravariant_cache is not None
        )

    @property
    def coordinate_map(self) -> Optional[SpectralCoordinateMap]:
        """Fitted map behind these coordinates.

        It evaluates ``R``, ``z``, ``nu`` and the coordinate basis at any
        ``(psi, theta)``. It is None for objects that were not built by
        ``Equilibrium.compute_coordinates``, such as the ``rescale`` output.
        """
        return getattr(self, "_coordinate_map", None)

    @staticmethod
    def _sampling_array_signature(values: np.ndarray) -> Tuple[Any, ...]:
        """Return a deterministic, compact signature for a sampling grid."""
        array = np.ascontiguousarray(values)
        digest = hashlib.blake2b(
            memoryview(array).cast("B"),
            digest_size=16,
        ).hexdigest()
        return array.shape, array.dtype.str, digest

    @property
    def sampling_cache_info(self) -> Dict[str, int]:
        """Return cylindrical-to-magnetic sampling-cache statistics."""
        return {
            "size": len(self._cyl2mag_sampling_cache),
            "hits": self._cyl2mag_sampling_cache_hits,
            "misses": self._cyl2mag_sampling_cache_misses,
        }

    @staticmethod
    def _metric_component_name(i: str, j: str, tensor: str) -> str:
        """
        Return the internal metric-component variable name.
        """
        if tensor == "covariant":
            return f"g_{i}_{j}"
        return f"g_contra_{i}_{j}"

    def _normalize_metric_index(self, name: str) -> str:
        """
        Validate and return a canonical metric index name.
        """
        key = str(name).strip().lower()
        if key not in self._METRIC_INDEX_ORDER:
            valid = ", ".join(self._METRIC_INDEX_ORDER)
            raise ValueError(
                f"Invalid metric index '{name}'. Allowed names are: {valid}"
            )
        return key

    @staticmethod
    def _normalize_metric_tensor(tensor: str) -> str:
        """
        Validate tensor-kind selector for metric access.
        """
        key = str(tensor).strip().lower()
        if key not in ("covariant", "contravariant"):
            raise ValueError(
                "Invalid tensor kind. Use 'covariant' or 'contravariant'."
            )
        return key

    @staticmethod
    def _normalize_metric_return_space(return_in: str) -> str:
        """
        Validate output coordinate-space selector.
        """
        key = str(return_in).strip().lower()
        if key == "rzphi":
            return "Rzphi"
        if key == "magnetic_coordinates":
            return "magnetic_coordinates"
        raise ValueError(
            "Invalid return_in value. Use 'Rzphi' or 'magnetic_coordinates'."
        )

    @staticmethod
    def _close_periodic_angle_grid(
        angle: np.ndarray,
        values: np.ndarray,
        axis: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Close a periodic angular grid at one full turn when needed."""
        angle = np.asarray(angle, dtype=np.float64)
        values = np.asarray(values)
        if angle.ndim != 1 or angle.size == 0:
            raise ValueError(
                "Angular coordinate grids must be non-empty and one-dimensional."
            )
        if values.shape[axis] != angle.size:
            raise ValueError("Angular coordinate size does not match the field data.")
        if not np.all(np.isfinite(angle)):
            raise ValueError("Angular coordinate grids must contain finite values.")
        if angle.size == 1:
            return angle, values
        if not np.all(np.diff(angle) > 0.0):
            raise ValueError("Angular coordinate grids must be strictly increasing.")

        period = 2.0 * np.pi
        span = angle[-1] - angle[0]
        closes_period = np.isclose(span, period, rtol=1.0e-10, atol=1.0e-12)
        if span > period and not closes_period:
            raise ValueError("Angular coordinate grids cannot span more than 2*pi.")
        if closes_period:
            closed_values = values.copy()
            last_slice = [slice(None)] * closed_values.ndim
            last_slice[axis] = -1
            closed_values[tuple(last_slice)] = np.take(values, 0, axis=axis)
            return angle, closed_values

        closed_angle = np.append(angle, angle[0] + period)
        first_slice = np.take(values, [0], axis=axis)
        closed_values = np.concatenate((values, first_slice), axis=axis)
        return closed_angle, closed_values

    @staticmethod
    def _wrap_periodic_angle(angle: np.ndarray, origin: float) -> np.ndarray:
        """Wrap angular values into one full turn starting at ``origin``."""
        return np.mod(angle - origin, 2.0 * np.pi) + origin

    def _build_radial_metric_factor(self) -> xr.DataArray:
        """
        Return R as a 2D DataArray defined on (R, z).
        """
        if "R" in self.deriv:
            radial_field = self.deriv["R"]
            if radial_field.ndim == 2:
                return radial_field

        if ("R" in self.coords.coords) and ("z" in self.coords.coords):
            R1d = np.asarray(self.coords["R"].values)
            z1d = np.asarray(self.coords["z"].values)
            RR = np.broadcast_to(R1d[:, None], (R1d.size, z1d.size))
            return xr.DataArray(RR, dims=("R", "z"), coords={"R": R1d, "z": z1d})

        raise ValueError(
            "Unable to build metric coefficients: missing 2D radial factor R(R,z)."
        )

    def _physical_psi_endpoints(self) -> Tuple[float, float]:
        """Return physical axis and boundary fluxes for normalized mappings."""
        attrs = self.coords.psi0.attrs
        missing = [
            name
            for name in ("psi_axis", "psi_boundary")
            if name not in attrs
        ]
        if missing:
            raise ValueError(
                "coords.psi0 must define physical flux metadata: "
                + ", ".join(missing)
            )
        psi_axis = float(attrs["psi_axis"])
        psi_boundary = float(attrs["psi_boundary"])
        if not np.isfinite(psi_axis) or not np.isfinite(psi_boundary):
            raise ValueError("Physical axis and boundary psi values must be finite.")
        if np.isclose(psi_axis, psi_boundary):
            raise ValueError("Physical axis and boundary psi values must be distinct.")
        return psi_axis, psi_boundary

    def _build_metric_cache(self) -> Tuple[xr.Dataset, xr.Dataset]:
        """
        Pre-compute covariant and contravariant metric coefficients on (R, z).
        """
        inverse_terms = (
            "dR_dpsi", "dR_dtheta", "dR_dzeta",
            "dz_dpsi", "dz_dtheta", "dz_dzeta",
            "dphi_dpsi", "dphi_dtheta", "dphi_dzeta",
        )
        direct_terms = (
            "dPsi_dr", "dPsi_dphi", "dPsi_dz",
            "dTheta_dr", "dTheta_dphi", "dTheta_dz",
            "dzeta_dr", "dzeta_dphi", "dzeta_dz",
        )
        required_terms = inverse_terms + direct_terms
        missing = [name for name in required_terms if name not in self.deriv]
        if missing:
            self._metric_missing_terms = missing
            return xr.Dataset(), xr.Dataset()

        Rfac = self._build_radial_metric_factor()
        radius = np.asarray(Rfac.values)

        # Cylindrical physical components of the coordinate gradients. Angular
        # derivatives contribute (1/R) partial_phi, so their dot products are
        # the contravariant metric g^{ij} = grad(x^i) . grad(x^j).
        gradient_vectors = {
            'psi': np.array([
                self.deriv.dPsi_dr.values,
                self.deriv.dPsi_dphi.values / radius,
                self.deriv.dPsi_dz.values,
            ]),
            'theta': np.array([
                self.deriv.dTheta_dr.values,
                self.deriv.dTheta_dphi.values / radius,
                self.deriv.dTheta_dz.values,
            ]),
            'zeta': np.array([
                self.deriv.dzeta_dr.values,
                self.deriv.dzeta_dphi.values / radius,
                self.deriv.dzeta_dz.values,
            ]),
        }

        # Cylindrical physical components of the coordinate tangents. Angular
        # tangent components contribute R partial_i(phi), so their dot products
        # are the covariant metric g_ij = partial_i(r) . partial_j(r).
        tangent_vectors = {
            'psi': np.array([
                self.deriv.dR_dpsi.values,
                radius * self.deriv.dphi_dpsi.values,
                self.deriv.dz_dpsi.values,
            ]),
            'theta': np.array([
                self.deriv.dR_dtheta.values,
                radius * self.deriv.dphi_dtheta.values,
                self.deriv.dz_dtheta.values,
            ]),
            'zeta': np.array([
                self.deriv.dR_dzeta.values,
                radius * self.deriv.dphi_dzeta.values,
                self.deriv.dz_dzeta.values,
            ]),
        }

        metric_covariant = xr.Dataset()
        for i in self._METRIC_INDEX_ORDER:
            for j in self._METRIC_INDEX_ORDER:
                name = self._metric_component_name(i, j, "covariant")
                gij = np.sum(tangent_vectors[i] * tangent_vectors[j], axis=0)
                gij = xr.DataArray(gij, dims=('R', 'z'), 
                                   coords={'R': self.coords.R.values, 
                                           'z': self.coords.z.values}) 
                gij.attrs = {'name': name, 'units': '', 
                            'desc': f'Covariant metric coefficient g_{i}_{j}', 
                            'short_name': f'$g_{{{i}{j}}}$'}
                metric_covariant[name] = gij

        metric_contravariant = xr.Dataset()
        for i in self._METRIC_INDEX_ORDER:
            for j in self._METRIC_INDEX_ORDER:
                name = self._metric_component_name(i, j, "contravariant")
                gij_contra = np.sum(gradient_vectors[i] * gradient_vectors[j], axis=0)
                gij_contra = xr.DataArray(gij_contra, dims=('R', 'z'), 
                                           coords={'R': self.coords.R.values, 
                                                   'z': self.coords.z.values}) 
                gij_contra.attrs = {'name': name, 'units': '', 
                            'desc': f'Contravariant metric coefficient g^{{{i}}}^{{{j}}}', 
                            'short_name': f'$g^{{{i}{j}}}$'}
                metric_contravariant[name] = gij_contra

        return metric_covariant, metric_contravariant

    def _project_metric_output(
        self,
        field: xr.DataArray,
        return_in: str,
        return_psi_norm: bool,
        return_rhopol: bool
    ) -> xr.DataArray:
        """
        Return metric/Jacobian data in requested coordinate representation.
        """
        if return_in == "Rzphi":
            return field
        return self.cyl2mag_scalar(
            field=field,
            return_psi_norm=return_psi_norm,
            return_rhopol=return_rhopol,
        )

    def metric(
        self,
        i: str,
        j: str,
        tensor: str = "covariant",
        return_in: str = "Rzphi",
        return_psi_norm: bool = False,
        return_rhopol: bool = False
    ) -> xr.DataArray:
        """
        Return a metric coefficient selected by magnetic-coordinate indices.

        Parameters
        ----------
        i, j : str
            Metric indices. Allowed names: ``psi``, ``theta``, ``zeta``.
        tensor : str, optional
            Metric tensor kind: ``covariant`` (``g_ij``) or
            ``contravariant`` (``g^ij``). Default is ``covariant``.
        return_in : str, optional
            Return space selector: ``Rzphi`` or ``magnetic_coordinates``.
            Default is ``Rzphi``.
        return_psi_norm : bool, optional
            Passed to ``cyl2mag_scalar`` when ``return_in='magnetic_coordinates'``.
            Default is False.
        return_rhopol : bool, optional
            Passed to ``cyl2mag_scalar`` when ``return_in='magnetic_coordinates'``.
            Default is False.
        """
        if return_psi_norm and return_rhopol:
            raise ValueError("Only one of return_psi_norm or return_rhopol can be True")

        i_name = self._normalize_metric_index(i)
        j_name = self._normalize_metric_index(j)
        tensor_name = self._normalize_metric_tensor(tensor)
        return_space = self._normalize_metric_return_space(return_in)
        index_order = {name: idx for idx, name in enumerate(self._METRIC_INDEX_ORDER)}
        if index_order[i_name] <= index_order[j_name]:
            i_lookup, j_lookup = i_name, j_name
        else:
            i_lookup, j_lookup = j_name, i_name

        dataset = self.metric_covariant if tensor_name == "covariant" else self.metric_contravariant
        if len(dataset.data_vars) == 0:
            if self._metric_missing_terms:
                missing = ", ".join(self._metric_missing_terms)
                raise ValueError(
                    "Metric coefficients are unavailable because required "
                    f"derivatives are missing: {missing}"
                )
            raise ValueError("Metric coefficients are unavailable in this object.")

        name = self._metric_component_name(i_lookup, j_lookup, tensor_name)
        if name not in dataset:
            alt_name = self._metric_component_name(j_lookup, i_lookup, tensor_name)
            if alt_name in dataset:
                name = alt_name
            else:
                raise ValueError(
                    f"Metric coefficient '{name}' is not available."
                )

        return self._project_metric_output(
            field=dataset[name],
            return_in=return_space,
            return_psi_norm=return_psi_norm,
            return_rhopol=return_rhopol,
        )

    def jacobian(
        self,
        return_in: str = "Rzphi",
        inverse: bool = False,
        return_psi_norm: bool = False,
        return_rhopol: bool = False
    ) -> xr.DataArray:
        """
        Return the coordinate-transformation Jacobian.

        Parameters
        ----------
        return_in : str, optional
            Return space selector: ``Rzphi`` or ``magnetic_coordinates``.
            Default is ``Rzphi``.
        inverse : bool, optional
            If True, return inverse Jacobian ``1/J``. Default is False.
        return_psi_norm : bool, optional
            Passed to ``cyl2mag_scalar`` when ``return_in='magnetic_coordinates'``.
            Default is False.
        return_rhopol : bool, optional
            Passed to ``cyl2mag_scalar`` when ``return_in='magnetic_coordinates'``.
            Default is False.
        """
        if return_psi_norm and return_rhopol:
            raise ValueError("Only one of return_psi_norm or return_rhopol can be True")

        return_space = self._normalize_metric_return_space(return_in)
        if "jacobian" not in self.deriv:
            raise ValueError("Jacobian is unavailable: deriv['jacobian'] was not found.")

        jac = self.deriv["jacobian"]
        if inverse:
            jac_out = xr.where(np.isclose(jac, 0.0), np.nan, 1.0 / jac)
            jac_out.attrs = jac.attrs.copy()
            jac_out.attrs.update(
                {
                    "name": "jacobian_inverse",
                    "desc": "Inverse Jacobian of the transformation",
                    "short_name": "$\\mathcal{J}^{-1}$",
                }
            )
        else:
            jac_out = jac

        return self._project_metric_output(
            field=jac_out,
            return_in=return_space,
            return_psi_norm=return_psi_norm,
            return_rhopol=return_rhopol,
        )
        
    def __call__(
        self,
        R: Union[float, np.ndarray],
        z: Union[float, np.ndarray],
        df: int = 0,
        grid: bool = False,
        only: Optional[str] = None,
        fill_nan: bool = True
    ) -> Union[xr.Dataset, Tuple[xr.Dataset, xr.Dataset]]:
        """
        Transform cylindrical coordinates at ``phi=0`` to magnetic data.

        The returned ``nu`` field is the gauge shift ``nu(psi, theta)`` in
        ``zeta = phi + nu``.

        Parameters
        ----------
        R : float or np.ndarray
            Radial coordinate(s)
        z : float or np.ndarray
            Vertical coordinate(s)
        df : int, optional
            If 0, return only coordinates. If 1, return coordinates and derivatives.
            Default is 0
        grid : bool, optional
            If True, create a grid from R and z. Default is False
        only : str, optional
            If df=1, return only this derivative. Default is None
        fill_nan : bool, optional
            If True, fill values outside the fitted psi0 table interval with
            NaN. Default is True

        Returns
        -------
        xr.Dataset or tuple of xr.Dataset
            If df=0: Dataset with ``psi``, ``theta``, and ``nu``.
            If df=1: Tuple of (coordinates Dataset, derivatives Dataset)

        Examples
        --------
        >>> coords = mag_coords(R=2.0, z=0.0)  # Single point
        >>> coords, derivs = mag_coords(R, z, df=1)  # With derivatives
        """
        if df == 0:
            return self._transform(R=R, z=z, grid=grid,
                                    fill_nan=fill_nan)
        elif df == 1:
            coords = self._transform(R=R, z=z, grid=grid, 
                                     fill_nan=False)
            derivs = self._transform_deriv(R=R, z=z, grid=grid,
                                           only=only)
            if fill_nan:
                flags  = (coords.psi < self.coords.psi0.min()) | \
                         (coords.psi > self.coords.psi0.max())
                for name in derivs:
                    derivs[name].values[flags] = np.nan
                for name in coords:
                    coords[name].values[flags] = np.nan
            
            return coords, derivs
        else:
            raise ValueError("df must be 0 or 1")
    
    def _transform(self, R: float, z: float, grid: bool=False,
                   fill_nan: bool=True):
        """
        Transform the input coordinates to the output coordinates.

        :param R: Radial values to evaluate the transformation.
        :param z: Vertical values to evaluate the transformation.
        :param grid: True to return the coordinates in a grid.
        :param fill_nan: when True the values outside the fitted psi0 table
                            interval are filled with NaN. Otherwise, the simple
                            internal extrapolation is kept.
        """
        output = xr.Dataset()
        R = np.atleast_1d(np.asarray(R, dtype=np.float64))
        z = np.atleast_1d(np.asarray(z, dtype=np.float64))

        if grid:
            grr, gzz = np.meshgrid(R, z, indexing='ij')
        else:
            assert R.shape == z.shape, "R and z must have the same shape"
            grr = R
            gzz = z

        # Interpolating the psi coordinate.
        interpolation_order_R = int(
            self.coords.psi.attrs.get('interpolation_order_R', 1)
        )
        interpolation_order_z = int(
            self.coords.psi.attrs.get('interpolation_order_z', 1)
        )
        intrp = RectBivariateSpline(
            self.coords.R.values,
            self.coords.z.values,
            self.coords.psi.values,
            kx=min(interpolation_order_R, self.coords.R.size - 1),
            ky=min(interpolation_order_z, self.coords.z.size - 1),
        )
        name = 'psi'
        tmp = xr.DataArray(intrp(R, z, grid=grid))
        if grid:
            output[name] = xr.DataArray(tmp, dims=('R', 'z'),
                                        coords={'R': R, 'z': z})
        else:
            output[name] = xr.DataArray(tmp)
        output[name].attrs = {'desc': self.coords[name].desc,
                              'units': self.coords[name].units,
                              'short_name': self.coords[name].short_name,
                              'name': self.coords[name].name}

        # For the input R and z we compute the values of the
        # poloial geometrical angle.
        thetageom = np.arctan2(gzz - self.zaxis, 
                               grr - self.Raxis)
        thetageom = np.mod(thetageom + 2*np.pi, 2.0*np.pi)

        coordinate_map = getattr(self, "_coordinate_map", None)
        if coordinate_map is not None:
            psi_values = np.asarray(output.psi.values, dtype=np.float64)
            theta_values = np.full(psi_values.shape, np.nan, dtype=np.float64)
            nu_values = np.full(psi_values.shape, np.nan, dtype=np.float64)
            valid = np.isfinite(psi_values)
            if fill_nan:
                valid &= (
                    (psi_values >= np.min(coordinate_map.psi))
                    & (psi_values <= np.max(coordinate_map.psi))
                )
            flat_valid = np.flatnonzero(valid.ravel())
            for start in range(0, flat_valid.size, 20_000):
                selected = flat_valid[start:start + 20_000]
                theta_chunk = coordinate_map.solve_theta(
                    psi=psi_values.ravel()[selected],
                    R=np.asarray(grr).ravel()[selected],
                    z=np.asarray(gzz).ravel()[selected],
                    initial_theta=np.asarray(thetageom).ravel()[selected],
                    tolerance=float(
                        getattr(self, "_theta_tolerance", 5.0e-11)
                    ),
                    max_iterations=30,
                )
                theta_values.ravel()[selected] = theta_chunk
                nu_values.ravel()[selected] = coordinate_map.evaluate(
                    "nu",
                    psi_values.ravel()[selected],
                    theta_chunk,
                )
            mapped_values = {
                "theta": theta_values,
                "nu": nu_values,
            }
            for name, values in mapped_values.items():
                if grid:
                    output[name] = xr.DataArray(
                        values,
                        dims=('R', 'z'),
                        coords={'R': R, 'z': z},
                    )
                else:
                    output[name] = xr.DataArray(values)
                output[name].attrs = {
                    'desc': self.coords[name].desc,
                    'units': self.coords[name].units,
                    'short_name': self.coords[name].short_name,
                    'name': self.coords[name].name,
                }
        else:
            for name in ('theta', 'nu'):
                # Datasets constructed outside Equilibrium retain their
                # explicit direct tables as the public transform definition.
                intrp = RectBivariateSpline(self.coords.psi0.values,
                                            self.coords.thetageom.values,
                                            self.coords[name].values, kx=3, ky=5)
                tmp = xr.DataArray(intrp(output.psi.values,
                                         thetageom, grid=False))
                if grid:
                    output[name] = xr.DataArray(tmp, dims=('R', 'z'),
                                                coords={'R': R, 'z': z})
                else:
                    output[name] = xr.DataArray(tmp)

                # Adding the corresponding metadata.
                output[name].attrs = {'desc': self.coords[name].desc,
                                      'units': self.coords[name].units,
                                      'short_name': self.coords[name].short_name,
                                      'name': self.coords[name].name}

        # Check whether Psi lies in the domain of the theta and nu tables.
        if fill_nan:
            flags = (output.psi < self.coords.psi0.min()) | \
                    (output.psi > self.coords.psi0.max())
            for ikey in output:
                output[ikey].values[flags.values] = np.nan

        # Storing the points where the magnetic coordinates are evaluated
        # as additional elements in the dataset.
        if not grid:
            output['R'] = R
            output['z'] = z

        # Adding the attributes to the coordinates.
        output.R.attrs = {'desc': 'Major radius',
                          'units': self.coords.R.units if 'units' in self.coords.R.attrs else 'm',
                          'short_name': self.coords.R.short_name if 'short_name' in self.coords.R.attrs else 'R',
                          'name': self.coords.R.name if 'name' in self.coords.R.attrs else 'R'}
        output.z.attrs = {'desc': 'Vertical position',
                          'units': self.coords.z.units if 'units' in self.coords.z.attrs else 'm',
                          'short_name': self.coords.z.short_name if 'short_name' in self.coords.z.attrs else 'z',
                          'name': self.coords.z.name if 'name' in self.coords.z.attrs else 'z'}

        return output

    def _transform_deriv(self, R: float, z: float, grid: bool=False,
                         only: str=None):
        """
        Transform the input coordinates to the output coordinates.

        :param R: Radial values to evaluate the transformation.
        :param z: Vertical values to evaluate the transformation.
        :param grid: True to return the coordinates in a grid.
        :param only: returns only the variable provided.
        """
        output = xr.Dataset()

        if (only is not None) and (only not in self.deriv):
            raise ValueError("The coordinate %s does not exist" % only)

        if grid:
            grr, gzz = np.meshgrid(R, z, indexing='ij')
        else:
            assert R.shape == z.shape, "R and z must have the same shape"
            grr = R
            gzz = z

        name_set = self.deriv
        if only is not None:
            name_set = [only,]

        for name in name_set:
            intrp = RectBivariateSpline(self.coords.R.values,
                                        self.coords.z.values,
                                        self.deriv[name].values)
            tmp = intrp(grr, gzz, grid=False)

            if grid:
                output[name] = xr.DataArray(tmp, dims=('R', 'z'),
                                            coords={'R': R, 'z': z})
            else:
                output[name] = xr.DataArray(tmp)

            # Adding the metadata.
            output[name].attrs = {'desc': self.deriv[name].desc,
                                  'units': self.deriv[name].units,
                                  'short_name': self.deriv[name].short_name,
                                  'name': self.deriv[name].name}
        
        return output

    def _transform_covariant_cyl_to_mag(self, r: float, vec: float, axis: int=0):
        """
        Transform the input coordinates to the output coordinates.

        :param r: values where the field is defined onto.
        :param vec: vector to transform.
        :param axis: axis where the vector is defined.
        :return rmag: magnetic coordinates vector.
        :return output: transformed vector into magnetic coordinates.
        """
        # Checking that the vector and the position vector have the same
        # shape and along the axis given it has 3 components.
        if vec.shape[axis] != 3:
            raise ValueError("The vector must have 3 components")
        
        # Moving the axis to the first position.
        vec = np.moveaxis(vec, axis, 0)
        pos = np.moveaxis(r, axis, 0)
        
        # Getting the transformed vector and the Jacobian matrix.
        pos = {iname: pos[i] for i, iname in enumerate(self.coords)}
        rmag, df = self(df=1, **pos)
        # Since we are using the covariant transformation we need to
        # include the Lamé factor in the phi derivative.
        df['dPsi_dphi'] /= df.R
        df['dTheta_dphi'] /= df.R
        df['dzeta_dphi'] /= df.R

        # With the derivatives we compute the covariant transformation.
        # Withing df we have all the derivatives we may need for 
        # transformation.
        output = np.zeros_like(vec)
        output[0] = vec[0]*df['dPsi_dr'] + vec[1]*df['dPsi_dphi'] + vec[2]*df['dPsi_dz']
        output[1] = vec[0]*df['dTheta_dr'] + vec[1]*df['dTheta_dphi'] + vec[2]*df['dTheta_dz']
        output[2] = vec[0]*df['dzeta_dr'] + vec[1]*df['dzeta_dphi'] + vec[2]*df['dzeta_dz']

        # Setting back the axis to the original position.
        output = np.moveaxis(output, 0, axis)
        rmag   = np.moveaxis(rmag, 0, axis)
        r      = np.moveaxis(r, 0, axis)
        vec    = np.moveaxis(vec, 0, axis)

        return rmag, output
    
    def _transform_covariant_mag_to_cyl(self, r: float, vec: float, axis: int=0):
        """
        Transform the input coordinates to the output coordinates.

        :param r: values where the field is defined onto.
        :param vec: vector to transform.
        :param axis: axis where the vector is defined.
        :return rmag: magnetic coordinates vector.
        :return output: transformed vector into magnetic coordinates.
        """
        # Checking that the vector and the position vector have the same
        # shape and along the axis given it has 3 components.
        if vec.shape[axis] != 3:
            raise ValueError("The vector must have 3 components")
        
        # Moving the axis to the first position.
        vec = np.moveaxis(vec, axis, 0)
        pos = np.moveaxis(r, axis, 0)
        
        # Getting the transformed vector and the Jacobian matrix.
        pos = {iname: pos[i] for i, iname in enumerate(self.coords)}
        rmag, df = self(df=1, **pos)

        output = np.zeros_like(vec)
        output[0] = vec[0]*df['dR_dpsi'] * self.lame_mag.h_psi + \
                    vec[1]*df['dR_dtheta'] * self.lame_mag.h_theta+ \
                    vec[2]*df['dR_dzeta'] * self.lame_mag.h_zeta
        output[1] = vec[0]*df['dZ_dpsi'] * self.lame_mag.h_psi + \
                    vec[1]*df['dZ_dtheta'] * self.lame_mag.h_theta+ \
                    vec[2]*df['dZ_dzeta'] * self.lame_mag.h_zeta
        output[2] = vec[0]*df['dPhi_dpsi'] * self.lame_mag.h_psi + \
                    vec[1]*df['dPhi_dtheta'] * self.lame_mag.h_theta+ \
                    vec[2]*df['dPhi_dzeta'] * self.lame_mag.h_zeta
        
        # Setting back the axis to the original position.
        output = np.moveaxis(output, 0, axis)
        rmag   = np.moveaxis(rmag, 0, axis)
        r      = np.moveaxis(r, 0, axis)
        vec    = np.moveaxis(vec, 0, axis)
        return rmag, output
    
    # --------------------------------------------------------------
    # Inverse transformation: magnetics -> cylindrical.
    # --------------------------------------------------------------
    def transform_inverse(
        self,
        psi: Union[float, np.ndarray],
        thetamag: Union[float, np.ndarray],
        grid: bool = False,
        psi_is_norm: bool = False
    ) -> xr.Dataset:
        """
        Transform from magnetic to cylindrical coordinates.

        Parameters
        ----------
        psi : float or np.ndarray
            Poloidal flux values
        thetamag : float or np.ndarray
            Magnetic poloidal angle values
        grid : bool, optional
            If True, create a grid from psi and thetamag. Default is False
        psi_is_norm : bool, optional
            If True, psi is normalized between 0 and 1. Default is False

        Returns
        -------
        xr.Dataset
            Dataset containing R_inv, z_inv coordinates

        Examples
        --------
        >>> cyl = mag_coords.transform_inverse(psi=0.5, thetamag=0.0)
        >>> R = cyl.R_inv.values
        >>> z = cyl.z_inv.values
        """
        output = xr.Dataset()

        # Transforming the inputs into a numpy array.
        psi = np.atleast_1d(psi)
        thetamag = np.atleast_1d(thetamag)

        if grid:
            gpsi, gtht = np.meshgrid(psi, thetamag, indexing='ij')
        else:
            assert psi.shape == thetamag.shape, "Psi and Theta must have the same shape"
            gpsi = psi
            gtht = thetamag
        
        # Interpolating the R and z coordinates.
        psi0_values = np.asarray(self.coords.psi0.values, dtype=np.float64)
        psi_order = np.argsort(psi0_values)
        psi0_spline = psi0_values[psi_order]
        if np.any(np.diff(psi0_spline) <= 0.0):
            raise ValueError("psi0 must contain distinct physical flux values.")
        if psi_is_norm:
            psi_axis, psi_boundary = self._physical_psi_endpoints()
            psi_eval = psi_axis + gpsi * (psi_boundary - psi_axis)
        else:
            psi_eval = gpsi

        coordinate_map = getattr(self, "_coordinate_map", None)
        mapped_values = None
        if coordinate_map is not None:
            mapped_values = coordinate_map.values(psi_eval, gtht)
        for ivar in ('R_inv', 'z_inv'):
            if mapped_values is not None:
                mapped_name = "R" if ivar == "R_inv" else "z"
                tmp = mapped_values[mapped_name]
            else:
                inverse_values = np.asarray(self.coords[ivar].values)[psi_order]
                intrp = RectBivariateSpline(psi0_spline,
                                            self.coords.theta_star.values,
                                            inverse_values)
                tmp = intrp(psi_eval, gtht, grid=False)
            if grid:
                output[ivar] = xr.DataArray(tmp, dims=('psi', 'thetamag'),
                                            coords={'psi': psi, 'thetamag': thetamag})
            else:
                output[ivar] = xr.DataArray(tmp, dims=('id',),
                                            coords={'id': np.arange(psi.size)})
                output['psi'] = xr.DataArray(psi, dims=('id',),
                                            coords={'id': np.arange(psi.size)})
                output['thetamag'] = xr.DataArray(thetamag, dims=('id',),
                                                  coords={'id': np.arange(psi.size)})
                
            output[ivar].attrs = {'desc': self.coords[ivar].desc,
                                    'units': self.coords[ivar].units,
                                    'short_name': self.coords[ivar].short_name,
                                    'name': self.coords[ivar].name}
            
        # Adding the attributes to the coordinates.
        output.psi.attrs.update(self.coords.psi.attrs)
        output.thetamag.attrs.update(self.coords.theta_star.attrs)
        
        return output

    def mag2cyl_scalar(
        self,
        field: Union[np.ndarray, xr.DataArray],
        psi: Optional[np.ndarray] = None,
        theta: Optional[np.ndarray] = None,
        zeta: Optional[np.ndarray] = None,
        R: Optional[np.ndarray] = None,
        z: Optional[np.ndarray] = None,
        phi: Optional[np.ndarray] = None
    ) -> xr.DataArray:
        """
        Transform a scalar field from magnetic coordinates to cylindrical.

        Parameters
        ----------
        field : np.ndarray or xr.DataArray
            Field defined in magnetic coordinates (psi, theta, zeta)
            If DataArray, must have dims ('psi', 'theta', 'zeta')
        psi : np.ndarray, optional
            Psi coordinate grid. Required if field is not a DataArray
        theta : np.ndarray, optional
            Theta coordinate grid. Required if field is not a DataArray
        zeta : np.ndarray, optional
            Full magnetic toroidal-coordinate grid. Required if field is not a
            DataArray.
        R : np.ndarray, optional
            Radial grid for output. If None, uses internal grid
        z : np.ndarray, optional
            Vertical grid for output. If None, uses internal grid
        phi : np.ndarray, optional
            Toroidal angle grid for output. If None, uses a copy of the zeta
            grid.

        Returns
        -------
        xr.DataArray
            Field transformed to cylindrical coordinates (phi, R, z)

        Raises
        ------
        ValueError
            If field shape doesn't match coordinate grids
        """
        # Checking that the field is consistent with the 
        # input magnetic coordinate shape.
        if not isinstance(field, xr.DataArray):
            if (psi is None) or (theta is None) or (zeta is None):
                raise ValueError("The field must be a xarray.DataArray or " +
                                    "the coordinates must be provided")
            expected_shape = (psi.size, theta.size, zeta.size)
            if field.shape != expected_shape:
                raise ValueError(
                    f"The field shape must be {expected_shape}; got {field.shape}."
                )
        else:
            # Checking if the coordinates of the input array are
            # defined and are labelled as (psi, theta, zeta).
            expected_dims = ('psi', 'theta', 'zeta')
            if field.dims != expected_dims:
                raise ValueError(
                    f"The field dimensions must be {expected_dims}; got {field.dims}."
                )
            logger.warning('The input field is a xarray.DataArray. ' +
                           'Ignoring the input coordinates.')
            # We make a shortcut for the coordinates.
            psi = field.psi.values
            theta = field.theta.values
            zeta = field.zeta.values

        field_values = np.asarray(field.values if isinstance(field, xr.DataArray) else field)
        theta_interp, field_values = self._close_periodic_angle_grid(
            angle=theta,
            values=field_values,
            axis=1,
        )
        zeta_interp, field_values = self._close_periodic_angle_grid(
            angle=zeta,
            values=field_values,
            axis=2,
        )
        
        # We have a consistent input, building the output array.
        if R is None:
            print('Generating R coordinates')
            R = np.linspace(float(self.coords.R.min().values), 
                            float(self.coords.R.max().values), 
                            self.coords.R.size)
        if z is None:
            z = np.linspace(float(self.coords.z.min().values), 
                            float(self.coords.z.max().values), 
                            self.coords.z.size)
        if phi is None:
            phi = np.asarray(zeta).copy()

        # We obtain the magnetic coordinates for the grid (R, z, phi),
        # and interpolate onto that grid the input field.
        new_coords = self._transform(R=R, z=z, grid=True)
        psi_out = new_coords.psi.values
        theta_out = new_coords.theta.values
        zeta_out = new_coords.nu.values

        # Points outside the valid magnetic-domain are discarded.
        valid_mask = (
            np.isfinite(psi_out)
            & np.isfinite(theta_out)
            & np.isfinite(zeta_out)
        )

        if theta.size > 1:
            theta_out = self._wrap_periodic_angle(theta_out, theta_interp[0])

        # The stored table is the phi=0 gauge shift nu(psi, theta). For a
        # cylindrical phi grid the full magnetic coordinate is zeta=phi+nu.
        if phi.size >= 1:
            psi_out = np.tile(psi_out, (phi.size, 1, 1))
            theta_out = np.tile(theta_out, (phi.size, 1, 1))
            zeta_out = np.tile(zeta_out, (phi.size, 1, 1))
            valid_mask = np.tile(valid_mask, (phi.size, 1, 1))
            zeta_out += phi[:, np.newaxis, np.newaxis]

        if zeta.size > 1:
            zeta_out = self._wrap_periodic_angle(zeta_out, zeta_interp[0])

        # We interpolate the field onto the new grid.
        intrp = RegularGridInterpolator((psi, theta_interp, zeta_interp), field_values,
                                        method='nearest',
                                        fill_value=0.0, bounds_error=False)

        # We build the new grid.
        psi_out_shape = copy(psi_out.shape)
        field_cyl = np.zeros_like(psi_out) + np.nan
        psi_out = psi_out.ravel()
        theta_out = theta_out.ravel()
        zeta_out = zeta_out.ravel()
        valid_mask = valid_mask.ravel()

        # Before we continue, we need to purge some dimensions before we
        # make the interpolation in the case there is only a single
        # point for the evaluation of the field.
        if psi.size == 1:
            psi_out[:] = psi[0]
        if theta.size == 1:
            theta_out[:] = theta[0]
        if zeta.size == 1:
            zeta_out[:] = zeta[0]
        
        field_cyl = np.zeros_like(psi_out) + np.nan
        if np.any(valid_mask):
            points = np.array((psi_out[valid_mask],
                               theta_out[valid_mask],
                               zeta_out[valid_mask])).T
            field_cyl[valid_mask] = intrp(points)

        field_cyl = field_cyl.reshape(psi_out_shape)

        # Building the output array as xarray.
        output = xr.DataArray(field_cyl, dims=('phi', 'R', 'z'),
                              coords={'R': R, 'z': z, 'phi': phi},
                              attrs=(field.attrs.copy()
                                     if isinstance(field, xr.DataArray)
                                     else {}))
        
        return output

    def _cyl2mag_build_flux_grid(
        self,
        return_psi_norm: bool,
        return_rhopol: bool
    ) -> Dict[str, Any]:
        """
        Build output flux coordinates and the physical psi evaluation grid.
        """
        psi_axis, psi_boundary = self._physical_psi_endpoints()
        psi_span = psi_boundary - psi_axis
        psi_table = np.asarray(self.coords.psi0.values, dtype=np.float64)
        if psi_table.ndim != 1 or psi_table.size < 2:
            raise ValueError(
                "coords.psi0 must be a one-dimensional grid with at least two points."
            )
        if not np.all(np.isfinite(psi_table)):
            raise ValueError(
                "coords.psi0 must contain only finite physical flux values."
            )

        # The fitted magnetic-coordinate table usually excludes the exact axis
        # and LCFS.  Order its physical fluxes by outward normalized flux so the
        # returned coordinate is convention-independent even when physical psi
        # decreases from axis to boundary.
        psi_norm_table = (psi_table - psi_axis) / psi_span
        outward_order = np.argsort(psi_norm_table)
        psi_norm_eval = psi_norm_table[outward_order]
        psi_eval = psi_table[outward_order]
        if np.any(np.diff(psi_norm_eval) <= 0.0):
            raise ValueError("coords.psi0 must define distinct outward flux surfaces.")
        tolerance = 100.0 * np.finfo(np.float64).eps
        if psi_norm_eval[0] < -tolerance or psi_norm_eval[-1] > 1.0 + tolerance:
            raise ValueError(
                "coords.psi0 lies outside the physical axis-to-boundary flux interval."
            )
        psi_norm_eval = np.clip(psi_norm_eval, 0.0, 1.0)

        if return_rhopol:
            Psi = np.sqrt(psi_norm_eval)
        elif return_psi_norm:
            Psi = psi_norm_eval
        else:
            Psi = psi_eval.copy()

        Theta = np.linspace(0.0, 2.0*np.pi, self.coords.thetageom.size)

        return {
            'psi_axis': psi_axis,
            'psi_boundary': psi_boundary,
            'psi_span': psi_span,
            'Psi': Psi,
            'psi_eval': psi_eval,
            'Theta': Theta,
            'psi_is_norm_eval': False,
        }

    def _cyl2mag_build_sampling_map(
        self,
        R: np.ndarray,
        z: np.ndarray,
        Zeta: np.ndarray,
        flux_grid: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Build reusable sampling arrays for cylindrical -> magnetic interpolation.
        """
        Psi = flux_grid['Psi']
        Theta = flux_grid['Theta']
        psi_eval = flux_grid['psi_eval']

        cache_key = (
            self._sampling_array_signature(R),
            self._sampling_array_signature(z),
            int(np.asarray(Zeta).size),
            self._sampling_array_signature(Psi),
            self._sampling_array_signature(Theta),
            self._sampling_array_signature(psi_eval),
        )
        cached = self._cyl2mag_sampling_cache.get(cache_key)
        if cached is not None:
            self._cyl2mag_sampling_cache_hits += 1
            return dict(cached)
        self._cyl2mag_sampling_cache_misses += 1

        coordinate_map = getattr(self, "_coordinate_map", None)
        if coordinate_map is not None:
            psi_mesh, theta_mesh = np.meshgrid(
                psi_eval,
                Theta,
                indexing="ij",
            )
            mapped = coordinate_map.values(psi_mesh, theta_mesh)
            R_out = np.asarray(mapped["R"], dtype=np.float64)
            z_out = np.asarray(mapped["z"], dtype=np.float64)
            nu = np.asarray(mapped["nu"], dtype=np.float64)
            psi_out = psi_mesh
        else:
            inv = self.transform_inverse(psi=psi_eval,
                                         thetamag=Theta,
                                         grid=True,
                                         psi_is_norm=False)
            R_out = inv.R_inv.values
            z_out = inv.z_inv.values
            psi_out = np.broadcast_to(psi_eval[:, None], R_out.shape)
            thetageom_out = np.arctan2(z_out - self.zaxis, R_out - self.Raxis)
            thetageom_out = np.mod(thetageom_out + 2.0*np.pi, 2.0*np.pi)

            psi0_values = np.asarray(self.coords.psi0.values, dtype=np.float64)
            psi_order = np.argsort(psi0_values)
            intrp_nu = RectBivariateSpline(psi0_values[psi_order],
                                           self.coords.thetageom.values,
                                           self.coords.nu.values[psi_order],
                                           kx=3, ky=5)
            nu = intrp_nu(psi_out, thetageom_out, grid=False)

        output_shape = (Psi.size, Theta.size, Zeta.size)
        Rout = np.broadcast_to(R_out[:, :, None], output_shape)
        zout = np.broadcast_to(z_out[:, :, None], output_shape)
        Rout = np.clip(Rout, R.min(), R.max())
        zout = np.clip(zout, z.min(), z.max())

        axis_mask = np.isclose(
            psi_eval,
            flux_grid['psi_axis'],
            rtol=0.0,
            atol=max(1.0e-12, 1.0e-12 * abs(flux_grid['psi_span']))
        )

        sampling = {
            'output_shape': output_shape,
            'Rout': Rout,
            'zout': zout,
            'nu': nu,
            'axis_mask': axis_mask,
        }
        # A small bounded cache captures the common case where many fields use
        # the same cylindrical and magnetic grids without retaining arbitrary
        # user grids indefinitely.
        if len(self._cyl2mag_sampling_cache) >= 4:
            oldest_key = next(iter(self._cyl2mag_sampling_cache))
            self._cyl2mag_sampling_cache.pop(oldest_key)
        self._cyl2mag_sampling_cache[cache_key] = dict(sampling)
        return sampling

    @staticmethod
    def _cyl2mag_phi_eval(
        Zeta: np.ndarray,
        nu: np.ndarray,
        output_shape: Tuple[int, int, int],
        phi_grid: np.ndarray
    ) -> np.ndarray:
        """
        Build wrapped cylindrical ``phi = zeta - nu`` evaluation points.
        """
        if phi_grid.size > 1:
            phi_eval = Zeta[None, None, :] - nu[:, :, None]
            phi_eval = magnetic_coordinates._wrap_periodic_angle(
                phi_eval,
                phi_grid[0],
            )
        else:
            phi_eval = np.full(output_shape, phi_grid[0])
        return phi_eval

    @staticmethod
    def _cyl2mag_interp_batch(
        field_values: np.ndarray,
        R: np.ndarray,
        z: np.ndarray,
        sampling: Dict[str, Any],
        phi_grid: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Interpolate one or multiple fields from cylindrical to magnetic grid.

        Parameters
        ----------
        field_values : np.ndarray
            Shape (nfield, nR, nZ) or (nfield, nR, nZ, nPhi)
        """
        output_shape = sampling['output_shape']

        if field_values.ndim == 4:
            if phi_grid is None:
                phi_grid = np.array([0.0])
            phi_interp, field_values_interp = (
                magnetic_coordinates._close_periodic_angle_grid(
                    angle=phi_grid,
                    values=field_values,
                    axis=3,
                )
            )
            phi_eval = magnetic_coordinates._cyl2mag_phi_eval(
                Zeta=sampling['Zeta'],
                nu=sampling['nu'],
                output_shape=output_shape,
                phi_grid=phi_interp,
            )

            values_rg = np.moveaxis(field_values_interp, 0, -1)
            interpolation_grid = (R, z, phi_interp)
            points = np.column_stack((sampling['Rout'].ravel(),
                                      sampling['zout'].ravel(),
                                      phi_eval.ravel()))
        else:
            values_rg = np.moveaxis(field_values, 0, -1)
            interpolation_grid = (R, z)
            points = np.column_stack((sampling['Rout'].ravel(),
                                      sampling['zout'].ravel()))

        if not np.any(np.isnan(values_rg)):
            intrp = RegularGridInterpolator(interpolation_grid,
                                             values_rg,
                                             method='linear',
                                             fill_value=0.0,
                                             bounds_error=False)
            values = intrp(points)
        else:
            # Metric and Jacobian fields are intentionally NaN outside the
            # LCFS.  For an interpolation cell cut by that mask, interpolate
            # the finite vertices and renormalize their weights independently
            # for every batched field.  This never invents a value when the
            # complete stencil is missing.
            finite = ~np.isnan(values_rg)
            numerator_intrp = RegularGridInterpolator(
                interpolation_grid,
                np.where(finite, values_rg, 0.0),
                method='linear',
                fill_value=0.0,
                bounds_error=False,
            )
            denominator_intrp = RegularGridInterpolator(
                interpolation_grid,
                finite.astype(np.float64),
                method='linear',
                fill_value=0.0,
                bounds_error=False,
            )
            numerator = numerator_intrp(points)
            denominator = denominator_intrp(points)
            values = np.full(
                numerator.shape,
                np.nan,
                dtype=np.result_type(numerator.dtype, np.float64),
            )
            np.divide(
                numerator,
                denominator,
                out=values,
                where=denominator > 0.0,
            )
        values = values.reshape(output_shape + (field_values.shape[0],))
        return np.moveaxis(values, -1, 0)

    @staticmethod
    def _cyl2mag_regularize_axis(field_mag: np.ndarray,
                                 axis_mask: np.ndarray) -> np.ndarray:
        """
        Enforce theta-constant behavior at the magnetic axis for all fields.
        """
        if np.any(axis_mask):
            axis_idx = np.where(axis_mask)[0]
            axis_values = np.nanmean(field_mag[:, axis_idx, :, :], axis=2, keepdims=True)
            field_mag[:, axis_idx, :, :] = axis_values
        return field_mag

    def _cyl2mag_pack_dataarray(
        self,
        field: xr.DataArray
    ) -> Dict[str, Any]:
        """
        Pack a DataArray into a batched ndarray shape (field, R, z[, phi]).
        """
        dims = list(field.dims)
        for dim in ('R', 'z'):
            if dim not in dims:
                raise ValueError(f"The field must have a '{dim}' dimension")

        has_phi = 'phi' in dims
        spatial_dims = ['R', 'z'] + (['phi'] if has_phi else [])
        extra_dims = [d for d in dims if d not in spatial_dims]

        if has_phi:
            phi = np.asarray(field.coords['phi'].values)
        else:
            phi = None

        R = np.asarray(field.coords['R'].values)
        z = np.asarray(field.coords['z'].values)

        if len(extra_dims) == 0:
            arr = field.transpose(*spatial_dims).values
            packed = arr[np.newaxis, ...]
            specs = [{
                'name': None,
                'extra_dims': [],
                'extra_sizes': [],
                'extra_coords': {},
                'ncomp': 1,
                'attrs': field.attrs.copy(),
            }]
            input_kind = 'scalar_dataarray'
            field_coord = np.array([0])
        else:
            # xarray forbids stack(new_dim=...) when new_dim already exists on the array
            # (e.g. a dimension literally named 'field').
            stack_dim = '_pycocos_mag_batch'
            while stack_dim in field.dims:
                stack_dim = stack_dim + '_'
            stacked = field.stack({stack_dim: extra_dims})
            stacked = stacked.transpose(stack_dim, *spatial_dims)
            packed = stacked.values
            specs = [{
                'name': None,
                'extra_dims': extra_dims,
                'extra_sizes': [field.sizes[d] for d in extra_dims],
                'extra_coords': {d: np.asarray(field.coords[d].values) for d in extra_dims},
                'ncomp': packed.shape[0],
                'attrs': field.attrs.copy(),
            }]
            input_kind = 'batch_dataarray'
            field_coord = np.asarray(stacked.coords[stack_dim].values)

        return {
            'R': R,
            'z': z,
            'phi': phi,
            'packed': packed,
            'specs': specs,
            'input_kind': input_kind,
            'field_coord': field_coord,
        }

    def _cyl2mag_pack_ndarray(
        self,
        field: np.ndarray,
        R: Optional[np.ndarray],
        z: Optional[np.ndarray],
        phi: Optional[np.ndarray]
    ) -> Dict[str, Any]:
        """
        Pack an ndarray into a batched ndarray shape (field, R, z[, phi]).
        """
        field_values = np.asarray(field)
        if (R is None) or (z is None):
            raise ValueError("The field must be a xarray.DataArray or the coordinates must be provided")

        R = np.asarray(R)
        z = np.asarray(z)
        phi_arr = None if phi is None else np.asarray(phi)

        if field_values.ndim == 2:
            if field_values.shape != (R.size, z.size):
                raise ValueError(
                    f"The field must have shape (R, z) = ({R.size}, {z.size}), got {field_values.shape}"
                )
            packed = field_values[np.newaxis, ...]
            input_kind = 'scalar_ndarray'
            has_phi = False
        elif field_values.ndim == 3:
            if field_values.shape[:2] == (R.size, z.size):
                if phi_arr is None:
                    if field_values.shape[2] == 1:
                        phi_arr = np.array([0.0])
                    else:
                        raise ValueError(
                            "The field has a phi dimension but no phi grid was provided"
                        )
                elif field_values.shape[2] != phi_arr.size:
                    raise ValueError(
                        f"The field phi dimension ({field_values.shape[2]}) does not match phi grid size ({phi_arr.size})"
                    )
                packed = field_values[np.newaxis, ...]
                input_kind = 'scalar_ndarray'
                has_phi = True
            elif field_values.shape[1:] == (R.size, z.size):
                packed = field_values
                input_kind = 'batch_ndarray'
                has_phi = False
            else:
                raise ValueError(
                    f"Unsupported 3D field shape {field_values.shape}. Expected (R,z,phi) or (field,R,z)."
                )
        elif field_values.ndim == 4:
            if field_values.shape[1:3] != (R.size, z.size):
                raise ValueError(
                    f"For batched 4D input expected shape (field, R, z, phi) with R,z=({R.size},{z.size}), got {field_values.shape}"
                )
            if phi_arr is None:
                if field_values.shape[3] == 1:
                    phi_arr = np.array([0.0])
                else:
                    raise ValueError(
                        "The batched field has a phi dimension but no phi grid was provided"
                    )
            elif field_values.shape[3] != phi_arr.size:
                raise ValueError(
                    f"The field phi dimension ({field_values.shape[3]}) does not match phi grid size ({phi_arr.size})"
                )
            packed = field_values
            input_kind = 'batch_ndarray'
            has_phi = True
        else:
            raise ValueError(
                f"The input field must have 2, 3 or 4 dimensions, got {field_values.ndim}"
            )

        specs = [{
            'name': None,
            'extra_dims': ['field'] if input_kind == 'batch_ndarray' else [],
            'extra_sizes': [packed.shape[0]] if input_kind == 'batch_ndarray' else [],
            'extra_coords': {'field': np.arange(packed.shape[0])} if input_kind == 'batch_ndarray' else {},
            'ncomp': packed.shape[0],
            'attrs': dict(),
        }]

        if not has_phi:
            phi_arr = None

        return {
            'R': R,
            'z': z,
            'phi': phi_arr,
            'packed': packed,
            'specs': specs,
            'input_kind': input_kind,
            'field_coord': np.arange(packed.shape[0]),
        }

    def _cyl2mag_pack_multi(
        self,
        fields: Union[xr.Dataset, Mapping[str, Any]],
        R: Optional[np.ndarray],
        z: Optional[np.ndarray],
        phi: Optional[np.ndarray]
    ) -> Dict[str, Any]:
        """
        Pack a Dataset/dict of fields into one batched ndarray.
        """
        if isinstance(fields, xr.Dataset):
            items = list(fields.data_vars.items())
            input_kind = 'dataset'
        else:
            items = list(fields.items())
            input_kind = 'dict'

        if len(items) == 0:
            raise ValueError("No input fields were provided")

        packed_list: List[np.ndarray] = []
        specs: List[Dict[str, Any]] = []

        R_ref = None if R is None else np.asarray(R)
        z_ref = None if z is None else np.asarray(z)
        phi_ref = None if phi is None else np.asarray(phi)

        for name, value in items:
            if isinstance(value, xr.DataArray):
                packed = self._cyl2mag_pack_dataarray(value)
            else:
                packed = self._cyl2mag_pack_ndarray(np.asarray(value), R_ref, z_ref, phi_ref)

            if R_ref is None:
                R_ref = packed['R']
                z_ref = packed['z']
                phi_ref = packed['phi']

            if not np.array_equal(R_ref, packed['R']) or not np.array_equal(z_ref, packed['z']):
                raise ValueError("All fields must be defined on the same R and z grids")

            if (phi_ref is None) != (packed['phi'] is None):
                raise ValueError("All fields must consistently include or exclude the phi dimension")

            if (phi_ref is not None) and (not np.array_equal(phi_ref, packed['phi'])):
                raise ValueError("All fields must use the same phi grid")

            for spec in packed['specs']:
                spec = spec.copy()
                spec['name'] = name
                specs.append(spec)

            packed_list.append(packed['packed'])

        packed_values = np.concatenate(packed_list, axis=0)
        field_coord = np.arange(packed_values.shape[0])

        return {
            'R': R_ref,
            'z': z_ref,
            'phi': phi_ref,
            'packed': packed_values,
            'specs': specs,
            'input_kind': input_kind,
            'field_coord': field_coord,
            'keys': [name for name, _ in items],
        }

    def _cyl2mag_format_output(
        self,
        field_mag: np.ndarray,
        flux_grid: Dict[str, Any],
        packed: Dict[str, Any],
        return_psi_norm: bool,
        return_rhopol: bool
    ) -> Union[xr.DataArray, xr.Dataset, Dict[str, xr.DataArray]]:
        """
        Format transformed batched data according to the input type.
        """
        Psi = flux_grid['Psi']
        Theta = flux_grid['Theta']
        Zeta = packed['phi'] if packed['phi'] is not None else np.array([0.0])

        coords_base = {'psi': Psi, 'theta': Theta, 'zeta': Zeta}

        def _decorate_coords(out: xr.DataArray) -> xr.DataArray:
            out.psi.attrs.update(self.coords.psi0.attrs)
            if 'theta_star' in self.coords.coords:
                out.theta.attrs.update(self.coords.theta_star.attrs)
            else:
                out.theta.attrs.update(self.coords.theta.attrs)
            out.zeta.attrs = {
                'name': 'zeta',
                'units': 'rad',
                'desc': 'Full magnetic toroidal coordinate zeta',
                'short_name': '$\\zeta$',
                'gauge_relation': 'zeta = phi + nu',
            }

            if return_rhopol:
                out.psi.attrs = {
                    'name': 'rhopol',
                    'units': '',
                    'desc': (
                        'Sqrt normalized poloidal flux on the fitted psi0 interval'
                    ),
                    'short_name': '$\\rho_{pol}$'
                }
            elif return_psi_norm:
                out.psi.attrs = {
                    'name': 'psi_norm',
                    'units': '',
                    'desc': (
                        'Physical normalized poloidal flux on the fitted psi0 interval'
                    ),
                    'short_name': '$\\Psi_N$'
                }
            return out

        if packed['input_kind'] in ('scalar_dataarray', 'scalar_ndarray'):
            attrs = packed['specs'][0]['attrs']
            out = xr.DataArray(field_mag[0],
                               dims=('psi', 'theta', 'zeta'),
                               coords=coords_base,
                               attrs=attrs)
            return _decorate_coords(out)

        if packed['input_kind'] in ('batch_dataarray', 'batch_ndarray'):
            out = xr.DataArray(field_mag,
                               dims=('field', 'psi', 'theta', 'zeta'),
                               coords={
                                   'field': packed['field_coord'],
                                   'psi': Psi,
                                   'theta': Theta,
                                   'zeta': Zeta,
                               },
                               attrs=packed['specs'][0]['attrs'])
            return _decorate_coords(out)

        output = xr.Dataset()
        idx0 = 0
        for spec in packed['specs']:
            ncomp = spec['ncomp']
            vals = field_mag[idx0:idx0+ncomp]
            idx0 += ncomp

            if len(spec['extra_dims']) == 0:
                arr = xr.DataArray(vals[0],
                                   dims=('psi', 'theta', 'zeta'),
                                   coords=coords_base,
                                   attrs=spec['attrs'])
            else:
                arr_vals = vals.reshape(
                    tuple(spec['extra_sizes'])
                    + (Psi.size, Theta.size, Zeta.size)
                )
                arr_coords = dict(spec['extra_coords'])
                arr_coords.update(coords_base)
                arr = xr.DataArray(arr_vals,
                                   dims=tuple(spec['extra_dims']) + ('psi', 'theta', 'zeta'),
                                   coords=arr_coords,
                                   attrs=spec['attrs'])

            arr = _decorate_coords(arr)
            output[spec['name']] = arr

        if packed['input_kind'] == 'dataset':
            return output

        return {name: output[name] for name in output.data_vars}

    def cyl2mag_scalar(
        self,
        field: Union[np.ndarray, xr.DataArray, xr.Dataset, Mapping[str, Any]],
        R: Optional[np.ndarray] = None,
        z: Optional[np.ndarray] = None,
        phi: Optional[np.ndarray] = None,
        return_psi_norm: bool = False,
        return_rhopol: bool = False
    ) -> Union[xr.DataArray, xr.Dataset, Dict[str, xr.DataArray]]:
        """
        Transform a scalar field from cylindrical coordinates to magnetic.

        Parameters
        ----------
        field : np.ndarray or xr.DataArray
            Field defined in cylindrical coordinates (R, z, phi)
            If DataArray, must have dims ('R', 'z', 'phi')
        R : np.ndarray, optional
            Radial grid for input. Required if field is not a DataArray
        z : np.ndarray, optional
            Vertical grid for input. Required if field is not a DataArray
        phi : np.ndarray, optional
            Toroidal angle grid for input. Required if field is not a DataArray
        return_psi_norm : bool, optional
            If True, return the first coordinate as normalized flux
            psi_N = (psi - psi_axis) / (psi_boundary - psi_axis).
            Default is False
        return_rhopol : bool, optional
            If True, return the first coordinate as rhopol = sqrt(psi_N).
            Default is False

        Returns
        -------
        xr.DataArray
            Field transformed to magnetic coordinates (psi, theta, zeta)

        Raises
        ------
        ValueError
            If field shape doesn't match coordinate grids
        """
        if return_psi_norm and return_rhopol:
            raise ValueError("Only one of return_psi_norm or return_rhopol can be True")

        if isinstance(field, xr.DataArray):
            if (R is not None) or (z is not None) or (phi is not None):
                logger.warning('The input field is a xarray.DataArray. Ignoring the input coordinates.')
            packed = self._cyl2mag_pack_dataarray(field)
        elif isinstance(field, xr.Dataset) or isinstance(field, Mapping):
            packed = self._cyl2mag_pack_multi(field, R, z, phi)
        else:
            packed = self._cyl2mag_pack_ndarray(np.asarray(field), R, z, phi)

        R_eval = packed['R']
        z_eval = packed['z']
        Zeta = packed['phi'] if packed['phi'] is not None else np.array([0.0])

        flux_grid = self._cyl2mag_build_flux_grid(return_psi_norm=return_psi_norm,
                                                  return_rhopol=return_rhopol)
        sampling = self._cyl2mag_build_sampling_map(R=R_eval,
                                                    z=z_eval,
                                                    Zeta=Zeta,
                                                    flux_grid=flux_grid)
        sampling['Zeta'] = Zeta

        field_mag = self._cyl2mag_interp_batch(field_values=packed['packed'],
                                               R=R_eval,
                                               z=z_eval,
                                               sampling=sampling,
                                               phi_grid=packed['phi'])
        field_mag = self._cyl2mag_regularize_axis(field_mag,
                                                  sampling['axis_mask'])

        return self._cyl2mag_format_output(field_mag=field_mag,
                                           flux_grid=flux_grid,
                                           packed=packed,
                                           return_psi_norm=return_psi_norm,
                                           return_rhopol=return_rhopol)

    def to_hdf5_as_xarray(self, fn: str, group_name: str=None):
        """
        Save to file HDF5 using the xarray package.

        We use this function to save the magnetic coordinates
        using the xarray package. This is useful to save the
        magnetic coordinates with the corresponding coordinates.
        """
         # Checking that the file does not exist previously.
        if (group_name is None) and (not os.path.isfile(fn)):
            raise ValueError("The file already exists")
        
        mode = 'w'
        if group_name is not None:
            mode = 'a'

        encoding = dict()
        
        # We create a temporal dataset to write all the data.
        tmp = xr.Dataset()
        for name in self.coords:
            if self.coords[name].dims[0] == 'psi0':
                tmp[name.lower()] = self.coords[name].astype(np.float64).transpose('thetageom', 'psi0')
            else:
                tmp[name.lower()] = self.coords[name].astype(np.float64).transpose('z', 'R')

            encoding[name.lower()] = {'dtype': 'float64'}

            # Transforming all the string attributes to numpy arrays.
            for ikey in tmp[name.lower()].attrs:
                if isinstance(tmp[name.lower()].attrs[ikey], str):
                    tmp[name.lower()].attrs[ikey] = np.array(tmp[name.lower()].attrs[ikey].encode(), dtype='S')

        # Saving the derivatives.
        for name in self.deriv:
            tmp[name.lower()] = self.deriv[name].astype(np.float64).transpose('z', 'R')
            encoding[name.lower()] = {'dtype': 'float64'}
            # Transforming all the string attributes to numpy arrays.
            for ikey in tmp[name.lower()].attrs:
                if isinstance(tmp[name.lower()].attrs[ikey], str):
                    tmp[name.lower()].attrs[ikey] = np.array(tmp[name.lower()].attrs[ikey].encode(), dtype='S')


        # We add the rest of the elements as attributes.
        tmp.attrs['rpsimin'] = np.float64(self.coords.psi0.min())
        tmp.attrs['rpsimax'] = np.float64(self.coords.psi0.max())
        tmp.attrs['npad'] = np.int32(self.nthtpad)
        tmp.attrs['ntht'] = np.int32(self.coords.thetageom.size - 2*self.nthtpad)

        # Dumping to the file.
        tmp.to_netcdf(fn, mode=mode,
                      group=group_name, 
                      engine='h5netcdf', 
                      encoding=encoding)
          
    def to_netcdf4(self, fn: str, group_name: str=None):
        """
        Save the magnetic coordinates object to a netcdf4 file.

        :param fn: filename where to save the magnetic coordinates.
        """
        # Checking that the file does not exist previously.
        if (group_name is None) and (not os.path.isfile(fn)):
            raise ValueError("The file already exists")
        
        mode = 'w'
        if group_name is not None:
            mode = 'a'

        # Creating the file.
        f = xr.Dataset()

        # Saving the coordinates.
        for name in self.coords:
            f[name] = self.coords[name]
        
        # Saving the derivatives.
        for name in self.deriv:
            f[name] = self.deriv[name]
        
        # Closing the file.
        f.to_netcdf(fn, group=group_name,
                    mode=mode, format='NETCDF4')

    def plot(self, coord_name=None, ax=None, 
             nr: int=256, nz: int=512, **kwargs):
        """
        Plot magnetic coordinates.

        If no coord_name is provided, lists available plottable coordinates.
        Otherwise, plots the specified coordinate.

        Parameters
        ----------
        coord_name : str, optional
            Name of the coordinate to plot. If None, lists available coordinates.
        ax : matplotlib.axes.Axes, optional
            Axes to plot on. If None, creates new figure.
        nr : int, optional
            Number of radial points for plot grid. Default is 256
        nz : int, optional
            Number of vertical points for plot grid. Default is 512
        **kwargs
            Arguments passed to matplotlib contour

        Returns
        -------
        ax : matplotlib.axes.Axes
            Axes object
        im : matplotlib ContourSet
            Contour plot object
        cbar : matplotlib Colorbar, optional
            Colorbar (if created)

        Examples
        --------
        >>> mag.plot()  # List available coordinates
        >>> ax, im, cbar = mag.plot('psi')  # Plot psi coordinate
        >>> ax, im, cbar = mag.plot('theta')  # Plot theta coordinate
        """
        plt = _require_matplotlib_pyplot()
        if coord_name is None:
            # List available plottable coordinates
            print("Plottable coordinates:")
            print("  From coords:")
            for name in self.coords.data_vars:
                if self.coords[name].ndim == 2:
                    print(f"    - {name}")
            print("  From deriv:")
            for name in self.deriv.data_vars:
                if self.deriv[name].ndim == 2:
                    print(f"    - {name}")
            return None, None, None
        
        # Checking that the coordinate exists.
        if (coord_name not in self.coords) and (coord_name not in self.deriv):
            raise ValueError(f"The coordinate '{coord_name}' does not exist. "
                           f"Use mag.plot() to list available coordinates.")

        ax_is_none = ax is None
        if ax_is_none:
            fig, ax = plt.subplots()

        # Building the grid for the plot.
        r = np.linspace(self.coords.R.min().values, self.coords.R.max().values, nr)
        z = np.linspace(self.coords.z.min().values, self.coords.z.max().values, nz)
        extent = [r.min(), r.max(), z.min(), z.max()]
        
        if coord_name in self.coords:
            data = self(R=r, z=z, grid=True, df=0)[coord_name]
        else:
            data = self(R=r, z=z, grid=True, 
                        df=1, only=coord_name)[1][coord_name]
        
        im = ax.contour(r, z, data.values.T, extent=extent, origin='lower', **kwargs)

        cbar = None
        if ax_is_none:
            xlabel = data.coords['R'].attrs.get('short_name', 'R')
            xunits = data.coords['R'].attrs.get('units', 'm')
            ylabel = data.coords['z'].attrs.get('short_name', 'z')
            yunits = data.coords['z'].attrs.get('units', 'm')

            ax.set_xlabel(f'{xlabel} [{xunits}]')
            ax.set_ylabel(f'{ylabel} [{yunits}]')
            cbar = fig.colorbar(im, ax=ax)

            ax.set_aspect('equal')

            zlabel = data.attrs.get('short_name', coord_name)
            zunits = data.attrs.get('units', '')
            cbar.set_label(f'{zlabel} [{zunits}]' if zunits else zlabel)
        
        return ax, im, cbar
    
    def rescale(self, nr: int, nz: int,
                ntht: int=None, npsi: int=None,
                rmin: float=None, rmax: float=None,
                zmin: float=None, zmax: float=None):
        """
        Rescale the magnetic coordinates to the input grid.

        :param nr: number of points in the radial direction.
        :param nz: number of points in the vertical direction.
        :param ntht: number of points in the poloidal angle.
        :param npsi: number of points in the poloidal-flux grid.
        :param rmin: minimum value of the radial coordinate.
        :param rmax: maximum value of the radial coordinate.
        :param zmin: minimum value of the vertical coordinate.
        :param zmax: maximum value of the vertical coordinate.
        """
        # Building the new grid.
        if rmin is None:
            rmin = float(self.coords.R.min().values)
        if rmax is None:
            rmax = float(self.coords.R.max().values)
        if zmin is None:
            zmin = float(self.coords.z.min().values)
        if zmax is None:
            zmax = float(self.coords.z.max().values)

        # Checking the input size of the grid.
        if nr <= 0:
            raise ValueError("nr must be greater than 0")
        if nz <= 0:
            raise ValueError("nz must be greater than 0")
        
        # Building the new grid.
        r = np.linspace(rmin, rmax, nr)
        z = np.linspace(zmin, zmax, nz)

        # We evaluate the data on the new grid grid.
        coords, devs = self(R=r, z=z, grid=True, df=1,
                            fill_nan=False)
    

        # For the theta and nu we use a linear interpolator
        # directly on the (psi0, thetageom) grid.
        if ntht is None:
            ntht = self.coords.thetageom.size
        if npsi is None:
            npsi = self.coords.psi0.size
        
        # Building the new grid.
        psi0 = np.linspace(float(self.coords.psi0.min().values), 
                   float(self.coords.psi0.max().values), 
                           npsi)
        thetageom = np.linspace(0, 2*np.pi, ntht)

        # Building the interpolator.
        theta = self.coords.theta.interp(psi0=psi0, 
                                         thetageom=thetageom,
                                         method='cubic')
        theta.attrs = self.coords.theta.attrs
        nu = self.coords.nu.interp(psi0=psi0,
                                   thetageom=thetageom,
                                   method='cubic')
        nu.attrs = self.coords.nu.attrs

        # We append to the edges of theta and nu 
        # the shifted values to fake a periodic
        # boundary condition using a linear interpolator.
        dtheta    = thetageom[1] - thetageom[0]

        thetagrid = np.linspace(-self.nthtpad * dtheta, 
                                2*np.pi + self.nthtpad * dtheta, 
                                ntht + 2*self.nthtpad)
        leftside  = theta.values[:, -self.nthtpad:] - 2*np.pi
        rightside = theta.values[:,  :self.nthtpad] + 2*np.pi
        theta     = np.concatenate((leftside, theta.values, rightside), axis=1)
        theta = xr.DataArray(theta, dims=('psi0', 'thetageom'),
                                coords={'psi0': psi0, 'thetageom': thetagrid},
                                attrs=self.coords.theta.attrs.copy())
        
        # Same for nu.
        leftside  = nu.values[:, -self.nthtpad:]
        rightside = nu.values[:,  :self.nthtpad]
        nu = np.concatenate((leftside, nu.values, rightside), axis=1)
        nu = xr.DataArray(nu, dims=('psi0', 'thetageom'),
                            coords={'psi0': psi0, 'thetageom': thetagrid},
                            attrs=self.coords.nu.attrs.copy())
        
        coords['theta'] = theta
        coords['nu'] = nu

        # Building the new class instance.
        return magnetic_coordinates(coords, devs, 
                                    self.Raxis, self.zaxis,
                                    self.nthtpad)
    
    @property
    def coordnames(self):
        """
        Return the names of the coordinates.

        """

        return np.array(list(self.coords.keys()))
