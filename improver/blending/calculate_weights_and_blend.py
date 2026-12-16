# (C) Crown Copyright, Met Office. All rights reserved.
#
# This file is part of 'IMPROVER' and is released under the BSD 3-Clause license.
# See LICENSE in the root of the repository for full licensing details.
"""Plugin to calculate blend weights and blend data across a dimension"""

import warnings
from copy import copy
from typing import Any, Dict, Optional, Tuple, Union

import iris
import numpy as np
from iris.cube import Cube, CubeList

from improver import PostProcessingPlugin
from improver.blending import MODEL_BLEND_COORD, MODEL_NAME_COORD
from improver.blending.spatial_weights import SpatiallyVaryingWeightsFromMask
from improver.blending.utilities import (
    get_coords_to_remove,
    record_run_coord_to_attr,
    update_blended_metadata,
    update_record_run_weights,
)
from improver.blending.weighted_blend import (
    MergeCubesForWeightedBlending,
    WeightedBlendAcrossWholeDimension,
)
from improver.blending.weights import (
    ChooseDefaultWeightsLinear,
    ChooseDefaultWeightsNonLinear,
    ChooseWeightsLinear,
)
from improver.utilities.common_input_handle import as_cubelist
from improver.utilities.cube_manipulation import sort_coord_in_cube
from improver.utilities.spatial import (
    check_if_grid_is_equal_area,
    distance_to_number_of_grid_cells,
)


class WeightAndBlend(PostProcessingPlugin):
    """
    Wrapper class to calculate weights and blend data across cycles or models
    """

    def __init__(
        self,
        blend_coord: str,
        wts_calc_method: str,
        weighting_coord: Optional[str] = None,
        wts_dict: Optional[Dict[str, Dict[str, Any]]] = None,
        y0val: Optional[float] = None,
        ynval: Optional[float] = None,
        cval: Optional[float] = None,
        inverse_ordering: bool = False,
    ) -> None:
        """
        Initialise central parameters

        Args:
            blend_coord:
                Coordinate over which blending will be performed (eg "model"
                for grid blending)
            wts_calc_method:
                Method to use to calculate weights used in blending.
                "linear" (default): calculate linearly varying blending weights.
                "nonlinear": calculate blending weights that decrease
                exponentially with increasing blending coordinates.
                "dict": calculate weights using a dictionary passed in.
            weighting_coord:
                Name of coordinate over which linear weights should be scaled.
                This coordinate must be available in the weights dictionary.
            wts_dict:
                Dictionary from which to calculate blending weights. Dictionary
                format is as specified in
                improver.blending.weights.ChooseWeightsLinear
            y0val:
                The relative value of the weighting start point (lowest value of
                blend coord) for choosing default linear weights.
                If used this must be a positive float or 0.
            ynval:
                The relative value of the weighting end point (highest value of
                blend coord) for choosing default linear weights. This must be a
                positive float or 0.
                Note that if blending over forecast reference time, ynval >= y0val
                would normally be expected (to give greater weight to the more
                recent forecast).
            cval:
                Factor used to determine how skewed the non-linear weights will be.
                A value of 1 implies equal weighting.
            inverse_ordering:
                Option to invert weighting order for non-linear weights plugin
                so that higher blend coordinate values get higher weights (eg
                if cycle blending over forecast reference time).
        """
        self.blend_coord = blend_coord
        self.wts_calc_method = wts_calc_method
        self.weighting_coord = None

        if self.wts_calc_method == "dict":
            self.weighting_coord = weighting_coord
            self.wts_dict = wts_dict
        elif self.wts_calc_method == "linear":
            self.y0val = y0val
            self.ynval = ynval
        elif self.wts_calc_method == "nonlinear":
            self.cval = cval
            self.inverse_ordering = inverse_ordering
        else:
            raise ValueError(
                "Weights calculation method '{}' unrecognised".format(
                    self.wts_calc_method
                )
            )

    def _calculate_blending_weights(self, cube: Cube) -> Cube:
        """
        Wrapper for plugins to calculate blending weights by the appropriate
        method.

        Args:
            cube:
                Cube of input data to be blended

        Returns:
            Cube containing 1D array of weights for blending
        """
        if self.wts_calc_method == "dict":
            if "model" in self.blend_coord:
                config_coord = MODEL_NAME_COORD
            else:
                config_coord = self.blend_coord

            weights = ChooseWeightsLinear(
                self.weighting_coord, self.wts_dict, config_coord_name=config_coord
            )(cube)

        elif self.wts_calc_method == "linear":
            weights = ChooseDefaultWeightsLinear(y0val=self.y0val, ynval=self.ynval)(
                cube, self.blend_coord
            )

        elif self.wts_calc_method == "nonlinear":
            weights = ChooseDefaultWeightsNonLinear(self.cval)(
                cube, self.blend_coord, inverse_ordering=self.inverse_ordering
            )

        return weights

    def _update_spatial_weights(
        self, cube: Cube, weights: Cube, fuzzy_length: float
    ) -> Cube:
        """
        Adjust blend weights for missing data and smooth across mask boundaries.

        For a model blend with a realization dimension, use one set of spatial
        weights for all members if their masks match. If the masks differ,
        compute weights separately for each member so masked points and nearby
        valid points are weighted using that member's own mask.

        Args:
            cube:
                Cube of input data to be blended
            weights:
                Initial 1D cube of weights scaled by self.weighting_coord
            fuzzy_length:
                Distance (in metres) over which to smooth weights at domain
                boundaries

        Returns:
            Updated cube of spatially varying weights over the blend and grid
            dimensions, plus realization if model masks differ between members.
        """
        check_if_grid_is_equal_area(cube)
        grid_cells = distance_to_number_of_grid_cells(
            cube, fuzzy_length, return_int=False
        )
        plugin = SpatiallyVaryingWeightsFromMask(
            self.blend_coord, fuzzy_length=grid_cells
        )
        if self.blend_coord == MODEL_BLEND_COORD and cube.coords(
            "realization", dim_coords=True
        ):
            realization = cube.coord("realization")
            (axis,) = cube.coord_dims(realization)
            mask = np.ma.getmask(cube.data)
            if mask.ndim:
                member_masks = np.moveaxis(mask, axis, 0)
                if any(
                    not np.array_equal(member_mask, member_masks[0])
                    for member_mask in member_masks[1:]
                ):
                    member_weights = CubeList(
                        plugin(member, weights)
                        for member in cube.slices_over(realization)
                    ).merge_cube()
                    # Iris merge can reorder realization points. Restore the
                    # data cube's member order because weights are applied by
                    # array position, not by realization ID.
                    if not np.array_equal(
                        member_weights.coord("realization").points, realization.points
                    ):
                        member_weights = sort_coord_in_cube(
                            member_weights,
                            "realization",
                            descending=realization.points[0] > realization.points[-1],
                        )
                    return member_weights

        return plugin(cube, weights)

    def _remove_zero_weighted_slices(
        self, cube: Cube, weights: Cube
    ) -> Tuple[Cube, Cube]:
        """Removes any cube and weights slices where the 1D weighting factor
        is zero

        Args:
            cube:
                The data cube to be blended
            weights:
                1D cube of weights varying along self.blend_coord

        Returns:
            - Data cube without zero-weighted slices
            - Weights without zeroes
        """
        slice_out_vals = []
        for wslice in weights.slices_over(self.blend_coord):
            if np.sum(wslice.data) == 0:
                slice_out_vals.append(wslice.coord(self.blend_coord).points[0])

        if not slice_out_vals:
            return cube, weights

        constraint = iris.Constraint(
            coord_values={self.blend_coord: lambda x: x not in slice_out_vals}
        )
        cube = cube.extract(constraint)
        weights = weights.extract(constraint)
        return cube, weights

    def process(
        self,
        *cubes: Union[Cube, CubeList],
        cycletime: Optional[str] = None,
        model_id_attr: Optional[str] = None,
        record_run_attr: Optional[str] = None,
        spatial_weights: bool = False,
        fuzzy_length: float = 20000,
        attributes_dict: Optional[Dict[str, str]] = None,
        pair_realizations_by_position: bool = False,
    ) -> Cube:
        """
        Merge a cubelist, calculate appropriate blend weights and compute the
        weighted mean. Returns a single cube collapsed over the dimension
        given by self.blend_coord.

        Args:
            *cubes: One or more Iris Cubes or CubeLists.
            cycletime:
                The forecast reference time to be used after blending has been
                applied, in the format YYYYMMDDTHHMMZ. If not provided, the
                blended file takes the latest available forecast reference time
                from the input datasets supplied.
            model_id_attr:
                The name of the dataset attribute to be used to identify the source
                model when blending data from different models.
            record_run_attr:
                The name of the dataset attribute to be used to store model and
                cycle sources in metadata, e.g. when blending data from different
                models. Requires model_id_attr.
            spatial_weights:
                If True, this option will result in the generation of spatially
                varying weights based on the masks of the data we are blending.
                The one dimensional weights are first calculated using the chosen
                weights calculation method, but the weights will then be adjusted
                spatially based on where there is masked data in the data we are
                blending. The spatial weights are calculated using the
                SpatiallyVaryingWeightsFromMask plugin.
                Model blends use separate spatial weights for each realization
                when the masks differ between members.
            fuzzy_length:
                When calculating spatially varying weights we can smooth the
                weights so that areas close to areas that are masked have lower
                weights than those further away. This fuzzy length controls the
                scale over which the weights are smoothed. The fuzzy length is in
                terms of m, the default is 20km. This distance is then converted
                into a number of grid squares, which does not have to be an
                integer. Assumes the grid spacing is the same in the x and y
                directions and raises an error if this is not true. See
                SpatiallyVaryingWeightsFromMask for more details.
            attributes_dict:
                Dictionary describing required changes to attributes after blending
            pair_realizations_by_position:
                For a model blend of two equal-sized ensembles, pair members in
                input order using the first ensemble's realization IDs.

        Returns:
            Cube of blended data.

        Raises:
            ValueError:
                If attempting to use record_run_attr without providing model_id_attr.

        Warns:
            UserWarning: If blending masked data without spatial weights.
                         This has not been fully tested.
        """
        if record_run_attr is not None and model_id_attr is None:
            raise ValueError(
                "record_run_attr can only be used with model_id_attr, which "
                "has not been provided."
            )

        cubelist = as_cubelist(*cubes)

        # Prepare cubes for weighted blending, including creating custom metadata
        # for multi-model blending. The merged cube has a monotonically ascending
        # blend coordinate. Plugin raises an error if blend_coord is not present on
        # all input cubes.
        merger = MergeCubesForWeightedBlending(
            self.blend_coord,
            weighting_coord=self.weighting_coord,
            model_id_attr=model_id_attr,
            record_run_attr=record_run_attr,
        )
        cube = merger(
            cubelist,
            cycletime=cycletime,
            pair_realizations_by_position=pair_realizations_by_position,
        )

        if "model" in self.blend_coord:
            self.blend_coord = copy(MODEL_BLEND_COORD)

        # Record coordinates associated with the blend coord that will be removed
        # later once the blend coord has been collapsed.
        coords_to_remove = get_coords_to_remove(cube, self.blend_coord)

        weights = None
        if len(cube.coord(self.blend_coord).points) > 1:
            weights = self._calculate_blending_weights(cube)
            cube, weights = self._remove_zero_weighted_slices(cube, weights)

        if record_run_attr is not None and weights is not None:
            cube = update_record_run_weights(cube, weights, self.blend_coord)

        # Deal with case of only one input cube or non-zero-weighted slice
        if len(cube.coord(self.blend_coord).points) == 1:
            result = cube
        else:
            if spatial_weights:
                weights = self._update_spatial_weights(cube, weights, fuzzy_length)
            elif np.ma.is_masked(cube.data):
                # Raise warning if blending masked arrays using non-spatial weights.
                warnings.warn(
                    "Blending masked data without spatial weights has not been"
                    " fully tested."
                )

            # Blend across specified dimension
            BlendingPlugin = WeightedBlendAcrossWholeDimension(self.blend_coord)
            result = BlendingPlugin(cube, weights=weights)

        if record_run_attr is not None:
            record_run_coord_to_attr(result, cube, record_run_attr)

        # Remove custom metadata and and update time-type coordinates.  Remove
        # non-time-type coordinate that were previously associated with the blend
        # dimension (coords_to_remove).  Add user-specified and standard blend
        # attributes.
        update_blended_metadata(
            result,
            self.blend_coord,
            coords_to_remove=coords_to_remove,
            cycletime=cycletime,
            attributes_dict=attributes_dict,
            model_id_attr=model_id_attr,
        )

        return result
