# (C) Crown Copyright, Met Office. All rights reserved.
#
# This file is part of 'IMPROVER' and is released under the BSD 3-Clause license.
# See LICENSE in the root of the repository for full licensing details.
"""Unit tests for the OrogLapseRate plugin."""

import cf_units
import numpy as np
import pytest
from iris.cube import Cube

from improver.orographic_adjustment.spline import OrographyCorrectionSpline
from improver.synthetic_data.set_up_test_cubes import set_up_variable_cube


@pytest.fixture()
def snow_depth():
    """Sets up an array of snow depths in Liquid-water-equivalent metres."""
    snow_depth = np.array(
        [
            [0.14, 0.33, 0.57, 0.48, 0.43, 0.47, 0.31],
            [0.07, 0.17, 0.40, 0.52, 0.62, 0.59, 0.39],
            [0.03, 0.04, 0.15, 0.37, 0.58, 0.54, 0.37],
            [0.01, 0.01, 0.03, 0.13, 0.32, 0.41, 0.34],
            [0.00, 0.00, 0.00, 0.01, 0.08, 0.17, 0.23],
            [0.00, 0.00, 0.00, 0.00, 0.00, 0.03, 0.06],
            [0.00, 0.00, 0.00, 0.00, 0.00, 0.01, 0.02],
        ],
        dtype=np.float32,
    )
    return snow_depth


@pytest.fixture()
def orography():
    """Sets up an array of orography altitudes in metres."""
    orography = np.array(
        [
            [836, 922, 1022, 944, 897, 928, 822],
            [756, 805, 959, 1010, 1040, 1016, 884],
            [686, 642, 771, 955, 1052, 997, 894],
            [604, 557, 609, 779, 924, 957, 902],
            [458, 456, 482, 562, 676, 807, 858],
            [310, 330, 356, 392, 460, 591, 706],
            [248, 275, 318, 383, 454, 485, 536],
        ],
        dtype=np.float32,
    )
    return orography


@pytest.fixture()
def new_orography():
    """Sets up an array of orography altitudes in metres."""
    new_orography = np.array(
        [
            [826, 1106, 860, 895, 997, 881, 727],
            [644, 1058, 1010, 1091, 1044, 889, 861],
            [526, 729, 923, 1106, 922, 935, 827],
            [493, 634, 738, 824, 1062, 814, 796],
            [415, 466, 606, 584, 836, 727, 901],
            [302, 343, 390, 425, 561, 579, 776],
            [276, 317, 358, 443, 478, 489, 657],
        ],
        dtype=np.float32,
    )
    return new_orography


@pytest.fixture()
def expected_data_unweighted():
    """Sets up an array of expected snow depths in Liquid-water-equivalent metres."""
    expected_data_unweighted = np.array(
        [
            (
                [
                    0.2012,
                    0.6200,
                    0.2816,
                    0.3480,
                    0.5138,
                    0.3313,
                    0.0887,
                ]
            ),
            ([0.0324, 0.6200, 0.5368, 0.6200, 0.6017, 0.3420, 0.2991]),
            (
                [
                    0.0057,
                    0.0779,
                    0.3842,
                    0.6200,
                    0.3873,
                    0.4075,
                    0.2353,
                ]
            ),
            (
                [
                    0.0026,
                    0.0320,
                    0.0878,
                    0.2132,
                    0.6200,
                    0.2045,
                    0.1794,
                ]
            ),
            (
                [
                    0.0,
                    0.0014,
                    0.0247,
                    0.0197,
                    0.2385,
                    0.0851,
                    0.3567,
                ]
            ),
            ([0.0, 0.0, 0.0, 0.0, 0.0156, 0.0203, 0.1475]),
            (
                [
                    5.2139e-05,
                    0.0000,
                    0.0000,
                    0.0005,
                    0.0035,
                    0.0050,
                    0.0499,
                ]
            ),
        ],
        dtype=np.float32,
    )
    return expected_data_unweighted


@pytest.fixture()
def expected_data_weighted():
    """Sets up an array of expected snow depths in Liquid-water-equivalent metres."""
    expected_data_weighted = np.array(
        [
            [0.2175, 0.6200, 0.2822, 0.3447, 0.5127, 0.3206, 0.0770],
            [0.0359, 0.6200, 0.5379, 0.6200, 0.6020, 0.3345, 0.2841],
            [0.0095, 0.0787, 0.3881, 0.6200, 0.3867, 0.4056, 0.2194],
            [0.0050, 0.0328, 0.0869, 0.2137, 0.6200, 0.1953, 0.1640],
            [0.0000, 0.0021, 0.0250, 0.0197, 0.2364, 0.0770, 0.3545],
            [0.0000, 0.0000, 0.0000, 0.0004, 0.0151, 0.0186, 0.1328],
            [0.0001, 0.0004, 0.0004, 0.0033, 0.0033, 0.0045, 0.0403],
        ],
        dtype=np.float32,
    )
    return expected_data_weighted


@pytest.mark.parametrize("weighted", [False, True])
def test_pygam(
    snow_depth,
    orography,
    new_orography,
    weighted,
    expected_data_weighted,
    expected_data_unweighted,
):
    """Test that the plugin can be run and produces expected results."""
    snow_depth_cube = set_up_variable_cube(
        snow_depth, name="snow_depth", units="m", spatial_grid="equalarea"
    )
    orography_cube = set_up_variable_cube(
        orography, name="orography", units="m", spatial_grid="equalarea"
    )
    new_orography_cube = set_up_variable_cube(
        new_orography, name="orography", units="m", spatial_grid="equalarea"
    )
    expected_data = expected_data_weighted if weighted else expected_data_unweighted
    lapse_rate_plugin = OrographyCorrectionSpline(weighted=weighted)
    lapse_rate_plugin.orography_windows = lapse_rate_plugin._create_windows(
        orography_cube.data
    )
    lapse_rate_plugin.diagnostic_windows = lapse_rate_plugin._create_windows(
        snow_depth_cube.data
    )
    result = lapse_rate_plugin.process(
        snow_depth_cube, orography_cube, new_orography_cube
    )
    assert isinstance(result, Cube)
    assert result.units == cf_units.Unit("m")
    np.testing.assert_allclose(result.data, expected_data, equal_nan=True, atol=1e-4)


def test__adjust_duplicate_orography_points(orography):
    """Test that the method for adjusting duplicate orography points works as expected
    by creating some duplicate orography points, creating the windows and adjusting them,
    then proving that there are no duplicated finite values."""
    orography[0, 0] = orography[0, 1]
    orography[1, 0] = orography[2, 0]
    lapse_rate_plugin = OrographyCorrectionSpline()
    lapse_rate_plugin.orography_windows = lapse_rate_plugin._create_windows(orography)
    lapse_rate_plugin._adjust_duplicate_orography_points()
    for window in [x for y in lapse_rate_plugin.orography_windows for x in y]:
        if np.any(np.isnan(window)):
            assert len(np.unique(window)) - 1 == sum(np.isfinite(window))
        else:
            assert len(np.unique(window)) == len(window)
