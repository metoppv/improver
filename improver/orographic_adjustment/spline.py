# (C) Crown Copyright, Met Office. All rights reserved.
#
# This file is part of 'IMPROVER' and is released under the BSD 3-Clause license.
# See LICENSE in the root of the repository for full licensing details.
"""Module containing orographic spline fitting calculation plugins."""

import functools
import warnings

import cf_units
import numpy as np
from iris.analysis import Nearest
from iris.cube import Cube, CubeList
from numpy import ndarray
from pygam import LinearGAM, s

from improver import BasePlugin
from improver.nbhood.nbhood import circular_kernel
from improver.utilities import neighbourhood_tools


class OrographyCorrectionSpline(BasePlugin):
    """
    Plugin to calculate data on a new orography using a spline fit.

    PyGAM is used to fit a spline function to the diagnostic data from a specified neighbourhood
    relative to the source orography. The spline functions are used to calculate the expected value
    of the diagnostic at each point in the new orography.

    Where a spline cannot be fitted, such as where the orography has no variation, the plugin will
    return the value of the diagnostic at the nearest source grid point.
    """

    diagnostic_windows = None
    orography_windows = None
    weighted = False
    _local_functions = None
    _pygam_object = None

    def __init__(self, nbhood_radius: int = 7, weighted: bool = True):
        """
        Initialise the plugin.

        Args:
            nbhood_radius:
                Radius of neighbourhood around each point. The neighbourhood
                will be a square array with side length 2*nbhood_radius + 1.
                The default value of 7 is from the referenced paper.
            weighted:
                If True, the points in the neighbourhood will be weighted by a circular kernel.
                If False, all points will be weighted equally. The default value is True.
        """
        self.nbhood_radius = nbhood_radius
        self.weighted = weighted

        if self.nbhood_radius < 0:
            msg = "Neighbourhood radius is less than zero"
            raise ValueError(msg)

        # nbhood_size=3 corresponds to a 3x3 array centred on the
        # central point.
        self.nbhood_size = int((2 * nbhood_radius) + 1)

        # Used in the neighbourhood checks, ensures that the centre
        # of the array is non NaN and allows us to find the centre
        # of the flattened window arrays.
        self.ind_central_point = self.nbhood_size // 2
        self.central_idx = 2 * self.nbhood_radius**2 + 2 * self.nbhood_radius

        self._pygam_terms = s(0, n_splines=20, lam=0.6)
        self._pygam_object = LinearGAM

        if self.weighted:
            self.weights = circular_kernel(self.nbhood_radius, True).flatten()
        else:
            self.weights = np.ones(self.nbhood_size * self.nbhood_size)

    def _create_windows(self, data: ndarray) -> ndarray:
        """Uses neighbourhood tools to pad and generate rolling windows
        of the given dataset. Data from outside the bounds of the original
        dataset is padded with NaNs, and the resulting windows are reshaped
        so that the innermost dimension contains each point in the neighbourhood.

        Args:
            data:
                2D array of the source diagnostic data

        Returns:
            Rolling windows of the padded dataset where innermost dimension.
            contains each point in the neighbourhood.
        """
        window_shape = (self.nbhood_size, self.nbhood_size)
        resulting_shape = [*data.shape, self.nbhood_size * self.nbhood_size]
        return neighbourhood_tools.pad_and_roll(
            data, window_shape, mode="constant", constant_values=np.nan
        ).reshape(resulting_shape)

    def _adjust_duplicate_orography_points(self):
        """If there are any duplicate orography points in the window, adjust them within the max_adjustment limit
        to satisfy the requirement of unique orography points for the spline fit."""
        vectorized_function = np.vectorize(
            self._adjust_duplicate_points, signature="(n)->(n)"
        )
        self.orography_windows = np.apply_along_axis(
            vectorized_function, -1, self.orography_windows
        )

    def _adjust_duplicate_points(
        self, orog_window: ndarray, max_adjustment: float = 0.0625
    ) -> ndarray:
        """If there are any duplicate orography points in the window, adjust them within the max_adjustment limit
        to satisfy the requirement of unique orography points for the spline fit."""
        unique_orog_points = np.unique(orog_window)
        if len(unique_orog_points) == len(orog_window):
            return orog_window
        orog_window = orog_window.copy()
        for orog_point in unique_orog_points:
            duplicate_indices = np.where(orog_window == orog_point)[0]
            for i, idx in enumerate(duplicate_indices):
                adjustment = (i - (len(duplicate_indices) - 1) / 2) * max_adjustment
                orog_window[idx] += adjustment
        return orog_window

    @staticmethod
    def _constant_function(value: float):
        """Return a function that always returns value."""
        return functools.partial(lambda v, _: v, value)

    def _create_local_functions(self):
        """Calculates the local lapse rate function for each point in the dataset.
        The resulting array of functions is stored as an attribute of the class.
        """

        def _fit_function(diag_window: ndarray, orog_window: ndarray) -> callable:
            """Fits a spline to the diagnostic data in the neighbourhood of the point."""
            if np.allclose(diag_window, 0.0, atol=1e-5):
                return self._constant_function(0.0)
            if np.allclose(orog_window, 0.0, atol=1e-5):
                return self._constant_function(diag_window[self.central_idx])
            sort_idx = np.argsort(orog_window)
            sort_idx = sort_idx[np.isfinite(diag_window[sort_idx])]
            sort_idx = sort_idx[self.weights[sort_idx] > 0]
            if len(sort_idx) < 5:
                return lambda x: diag_window[self.central_idx]
            weights_kwarg = (
                {"weights" if self._pygam_object else "w": self.weights[sort_idx]}
                if self.weighted
                else {}
            )
            fitter = self._pygam_object(self._pygam_terms)
            try:
                fitter.fit(
                    orog_window[sort_idx],
                    diag_window[sort_idx],
                    **weights_kwarg,
                )
            except Exception as e:
                warnings.warn(f"{e}")
                # Central point of the flattened window array is n + n(2n+1) where n is the neighbourhood radius.
                result = self._constant_function(diag_window[self.central_idx])
            else:
                result = fitter.predict
            return result

        vectorized_fit = np.vectorize(_fit_function, signature="(n),(n)->()")
        self._local_functions = vectorized_fit(
            self.diagnostic_windows, self.orography_windows
        )

    @staticmethod
    def _map_to_target_grid(
        array: np.ndarray, source_orography: Cube, new_orography: Cube
    ) -> ndarray:
        """If the new orography is not on the same grid as the source orography, map the new orography grid points to the nearest of self._local_functions."""
        if source_orography.shape == new_orography.shape:
            return array
        else:
            source_indices_x = np.arange(source_orography.coord(axis="X").points.size)
            source_indices_x_array = np.tile(
                source_indices_x, (source_orography.coord(axis="Y").points.size, 1)
            )
            source_indices_y = np.arange(source_orography.coord(axis="Y").points.size)
            source_indices_y_array = np.tile(
                source_indices_y[:, np.newaxis],
                (1, source_orography.coord(axis="X").points.size),
            )
            x_cube = source_orography.copy(data=source_indices_x_array)
            x_cube = x_cube.regrid(new_orography, Nearest())
            y_cube = source_orography.copy(data=source_indices_y_array)
            y_cube = y_cube.regrid(new_orography, Nearest())
            return array[y_cube.data, x_cube.data]

    def _apply_new_orography_to_functions(self, new_orography: ndarray) -> ndarray:
        """Applies the new orography to the spline functions to calculate the expected value of the variable.

        Args:
            new_orography:
                2D array of orographies to apply the local functions to, in metres

        Returns:
            2D array of the same shape as new_orography, containing the expected value of the variable at each point.
        """
        vectorized_apply = np.vectorize(lambda func, orog: func(orog)[0])
        return vectorized_apply(self._local_functions, new_orography)

    def _clip_to_local_range(self, adjusted_data: ndarray) -> ndarray:
        """Clips the adjusted data to the local range of the diagnostic data in the neighbourhood.

        Args:
            adjusted_data:
                2D array of the same shape as new_orography, containing the expected value of the variable at each point.

        Returns:
            2D array of the same shape as adjusted_data, containing the clipped expected value of the variable at each point.
        """
        max_in_area = np.nanmax(self.diagnostic_windows, axis=-1)
        min_in_area = np.nanmin(self.diagnostic_windows, axis=-1)
        return np.clip(adjusted_data, min_in_area, max_in_area)

    def process(self, diagnostic: Cube, orography: Cube, new_orography: Cube) -> Cube:
        """Main processing method for the plugin.

        Takes in the diagnostic and orography datasets, calculates the spline functions,
        and applies them to a new orography.

        Args:
            diagnostic:
                The source diagnostic data
            orography:
                Source orography data
            new_orography:
                Target orography data

        Returns:
            Cube of the diagnostic data adjusted to the new orography, with the same metadata as the input diagnostic cube.
        """
        orography.convert_units(new_orography.units)
        # Add random noise to orography to avoid duplicate points which cause issues for the spline fit.
        # The noise is small enough to not impact the results but ensures that all points are unique.
        scale = cf_units.Unit("m").convert(1e-6, new_orography.units)
        orography.data = orography.data + np.random.normal(
            0, scale, size=orography.data.shape
        )

        # Compute once - orography doesn't change between slices
        self.orography_windows = self._create_windows(orography.data)
        self._adjust_duplicate_orography_points()
        self._local_functions = self._map_to_target_grid(
            self._local_functions, orography, new_orography
        )

        yx_coords = [orography.coord(axis="Y"), orography.coord(axis="X")]
        adjusted_slices = CubeList()

        for diagnostic_slice in diagnostic.slices(yx_coords):
            self.diagnostic_windows = self._create_windows(
                diagnostic_slice.data
            )  # Fix: was diagnostic.data
            self._create_local_functions()
            self.diagnostic_windows = self._map_to_target_grid(
                self.diagnostic_windows, orography, new_orography
            )
            adjusted_data = self._apply_new_orography_to_functions(new_orography.data)
            adjusted_data = self._clip_to_local_range(adjusted_data)
            adjusted_cube = diagnostic_slice.regrid(new_orography, Nearest()).copy(
                data=adjusted_data
            )
            adjusted_slices.append(adjusted_cube)

        return adjusted_slices.merge_cube()
