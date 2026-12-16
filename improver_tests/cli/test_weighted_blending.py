# (C) Crown Copyright, Met Office. All rights reserved.
#
# This file is part of 'IMPROVER' and is released under the BSD 3-Clause license.
# See LICENSE in the root of the repository for full licensing details.
"""Tests for the weighted-blending CLI."""

import numpy as np
import pytest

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

    expected = {11: [10, 12.5, 15, 15, 15], 7: [20, 20, 20, 15, 10]}
    assert set(result.coord("realization").points) == expected.keys()
    assert not np.ma.is_masked(result.data)
    for member in result.slices_over("realization"):
        member_id = member.coord("realization").points[0]
        np.testing.assert_allclose(member.data, [expected[member_id]] * 2)


@pytest.mark.parametrize("second_ids", [[41, 31], [41, 31, 21]])
def test_pair_realizations_by_position(second_ids):
    """Keep the first ensemble's IDs and pair members without sorting."""
    data = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    first = set_up_variable_cube(
        data, realizations=[7, 11], attributes={MODEL_ID_ATTR: "model_a"}
    )
    first.transpose([1, 0, 2])
    second = set_up_variable_cube(
        np.resize(data, (len(second_ids), 2, 2)) + 2,
        realizations=second_ids,
        attributes={MODEL_ID_ATTR: "model_b"},
    )
    kwargs = dict(
        coordinate="model_configuration",
        model_id_attr=MODEL_ID_ATTR,
        cycletime="20171110T0000Z",
        y0val=1,
        ynval=1,
        pair_realizations_by_position=True,
    )

    if len(second_ids) != 2:
        with pytest.raises(ValueError, match="requires equal ensemble sizes"):
            process(first, second, **kwargs)
    else:
        result = process(first, second, **kwargs)
        np.testing.assert_array_equal(result.coord("realization").points, [7, 11])
        assert result.coord_dims("realization") == (1,)
        np.testing.assert_allclose(result.data, first.data + 1)
        np.testing.assert_array_equal(second.coord("realization").points, second_ids)
