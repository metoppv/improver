# (C) Crown Copyright, Met Office. All rights reserved.
#
# This file is part of 'IMPROVER' and is released under the BSD 3-Clause license.
# See LICENSE in the root of the repository for full licensing details.
"""Tests for the weighted-blending CLI."""

import numpy as np

from improver.cli.weighted_blending import process
from improver.synthetic_data.set_up_test_cubes import set_up_variable_cube

MODEL_ID_ATTR = "mosg__model_configuration"


def test_blend_with_member_specific_masks():
    """Each member uses its own mask for fallback and edge smoothing."""
    data = np.full((2, 2, 5), 10, dtype=np.float32)
    forecast = set_up_variable_cube(
        data,
        spatial_grid="equalarea",
        realizations=[11, 7],
        attributes={MODEL_ID_ATTR: "model_a"},
    )
    masked_data = np.ma.array(
        data + np.array([10, 20], dtype=np.float32)[:, None, None]
    )
    masked_data[0, :, 0] = np.ma.masked
    masked_data[1, :, -1] = np.ma.masked
    other_forecast = set_up_variable_cube(
        masked_data,
        spatial_grid="equalarea",
        realizations=[11, 7],
        attributes={MODEL_ID_ATTR: "model_b"},
    )
    x_spacing = np.diff(forecast.coord(axis="x").points)[0]

    result = process(
        forecast,
        other_forecast,
        coordinate="model_configuration",
        model_id_attr=MODEL_ID_ATTR,
        record_run_attr="mosg__model_run",
        cycletime="20171110T0000Z",
        y0val=1,
        ynval=1,
        spatial_weights_from_mask=True,
        fuzzy_length=2 * x_spacing,
    )

    expected = [[10, 12.5, 15, 15, 15], [20, 20, 20, 15, 10]]
    np.testing.assert_array_equal(result.coord("realization").points, [11, 7])
    assert not np.ma.is_masked(result.data)
    np.testing.assert_allclose(
        result.data, np.repeat(np.array(expected)[:, None], 2, 1)
    )
