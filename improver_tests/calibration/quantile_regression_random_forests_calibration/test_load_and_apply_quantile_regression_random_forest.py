# (C) Crown Copyright, Met Office. All rights reserved.
#
# This file is part of 'IMPROVER' and is released under the BSD 3-Clause license.
# See LICENSE in the root of the repository for full licensing details.
"""Unit tests for the PrepareAndApplyQRF plugin."""

from unittest.mock import Mock

import iris.analysis
import numpy as np
import pandas as pd
import pytest
from iris.coords import AuxCoord
from iris.cube import Cube, CubeList

from improver.calibration.load_and_apply_quantile_regression_random_forest import (
    PrepareAndApplyQRF,
)
from improver.calibration.quantile_regression_random_forest import QRFFeatures
from improver.ensemble_copula_coupling.ensemble_copula_coupling import (
    RebadgeRealizationsAsPercentiles,
)
from improver_tests.calibration.quantile_regression_random_forests_calibration.test_quantile_regression_random_forest import (
    _create_ancil_file,
    _create_forecasts,
    _run_train_qrf,
)

pytest.importorskip("quantile_forest")


def _add_day_of_training_period_to_cube(cube, day_of_training_period, secondary_coord):
    """Add day of training period coordinate to the cube.
    Args:
        cube: Cube to which the day of training period coordinate will be added.
        day_of_training_period: Day of training period to be added.
        secondary_coord: Coordinate to associate the day of training period with.
    Returns:
        Cube with the day of training period coordinate added.
    """
    dims = cube.coord_dims(secondary_coord)
    day_of_training_period_coord = AuxCoord(
        np.array(day_of_training_period, dtype=np.int32),
        long_name="day_of_training_period",
        units="1",
    )
    cube.add_aux_coord(day_of_training_period_coord, data_dims=dims)
    return cube


@pytest.fixture
def set_up_for_unexpected():
    """Set up common elements for the unexpected tests."""
    feature_config = {"wind_speed_at_10m": ["mean", "std", "latitude", "longitude"]}

    n_estimators = 2
    max_depth = 2
    random_state = 55
    transformation = None
    pre_transform_addition = 0
    extra_kwargs = {}
    include_static = False
    quantiles = [0.5]

    qrf_model = _run_train_qrf(
        feature_config,
        n_estimators,
        max_depth,
        random_state,
        transformation,
        pre_transform_addition,
        extra_kwargs,
        include_static,
        forecast_reference_times=[
            "20170101T0000Z",
            "20170102T0000Z",
        ],
        validity_times=[
            "20170101T1200Z",
            "20170102T1200Z",
        ],
        realization_data=[2, 6, 10],
        truth_data=[4.2, 6.2, 4.1, 5.1],
    )

    frt = "20170103T0000Z"
    vt = "20170103T1200Z"
    data = np.arange(6, (len(quantiles) * 6) + 1, 6)
    day_of_training_period = 2
    forecast_cube = _create_forecasts(frt, vt, data, return_cube=True)
    forecast_cube = _add_day_of_training_period_to_cube(
        forecast_cube, day_of_training_period, "forecast_reference_time"
    )
    cube_inputs = CubeList([forecast_cube])
    ancil_cube = _create_ancil_file(return_cube=True)
    cube_inputs.append(ancil_cube)

    plugin = PrepareAndApplyQRF(
        feature_config,
        "wind_speed_at_10m",
    )
    return (
        qrf_model,
        transformation,
        pre_transform_addition,
        cube_inputs,
        forecast_cube,
        ancil_cube,
        plugin,
    )


def set_up_for_expected(
    feature_config,
    n_estimators,
    max_depth,
    random_state,
    transformation,
    pre_transform_addition,
    extra_kwargs,
    include_dynamic,
    include_static,
    include_nans,
    include_latlon_nans,
    percentile_input,
    site_id,
    quantiles,
    alt_cycletime=None,
):
    """Set up common elements for the tests where the expected test result will be
    checked.

    Args:
        feature_config: Feature configuration dictionary.
        n_estimators: Number of trees for the random forest.
        max_depth: Maximum depth of each tree.
        random_state: Random seed for reproducibility.
        transformation: Transformation to be applied to the data before fitting.
        pre_transform_addition: Value to be added before transformation.
        extra_kwargs: Extra keyword arguments for the random forest.
        include_dynamic: Whether to include an additional dynamic feature.
        include_static: Whether to include an additional static feature.
        include_nans: Whether to include NaNs in the input data.
        include_latlon_nans: Whether to include NaNs in the latitude and longitude.
        percentile_input: Whether the input forecast cube uses percentiles.
        site_id: List of strings defining the unique site ID keys.
        quantiles: List of quantiles to be predicted.
        alt_cycletime: Alternative cycletime to be used for the dynamic feature.
    """
    if not alt_cycletime:
        alt_cycletime = "20170103T0000Z"

    qrf_model = _run_train_qrf(
        feature_config,
        n_estimators,
        max_depth,
        random_state,
        transformation,
        pre_transform_addition,
        extra_kwargs,
        include_static,
        forecast_reference_times=[
            "20170101T0000Z",
            "20170102T0000Z",
        ],
        validity_times=[
            "20170101T1200Z",
            "20170102T1200Z",
        ],
        realization_data=[2, 6, 10],
        truth_data=[4.2, 6.2, 4.1, 5.1],
        site_id=site_id,
    )

    frt = "20170103T0000Z"
    vt = "20170103T1200Z"
    data = np.arange(6, (len(quantiles) * 6) + 1, 6)
    day_of_training_period = 2
    cube_inputs = CubeList()
    forecast_cube = _create_forecasts(frt, vt, data, return_cube=True)

    forecast_cube = _add_day_of_training_period_to_cube(
        forecast_cube, day_of_training_period, "forecast_reference_time"
    )

    if percentile_input:
        forecast_cube = RebadgeRealizationsAsPercentiles()(forecast_cube)

    cube_inputs.append(forecast_cube)
    if include_dynamic:
        dynamic_cube = _create_forecasts(
            alt_cycletime,
            vt,
            data + 0.5,  # Slightly different data to the target feature
            return_cube=True,
        )
        dynamic_cube.rename("air_temperature")
        dynamic_cube = _add_day_of_training_period_to_cube(
            dynamic_cube, day_of_training_period, "forecast_reference_time"
        )
        if percentile_input:
            dynamic_cube = RebadgeRealizationsAsPercentiles()(dynamic_cube)
        cube_inputs.append(dynamic_cube)

    if include_static:
        ancil_cube = _create_ancil_file(return_cube=True)
        cube_inputs.append(ancil_cube)

    if include_nans:
        # Add some NaNs to the input data to check that they are handled
        for cube in cube_inputs:
            if cube.name() == "distance_to_water":
                cube.data[0] = np.nan
            else:
                cube.data[0, 0] = np.nan

    if include_latlon_nans:
        # Add some NaNs to the latitude and longitude to check that they are handled
        for cube in cube_inputs:
            cube.coord("latitude").points[1] = np.nan
            cube.coord("longitude").points[1] = np.nan
    return (
        qrf_model,
        cube_inputs,
    )


@pytest.mark.parametrize("representation", ["realization", "percentile"])
@pytest.mark.parametrize("target_is_predictor", [True, False])
def test_cube_diagnostics_reduce_before_joining(representation, target_is_predictor):
    """Cube diagnostics use their own members and retain target row order."""
    target = _create_forecasts(
        "20170103T0000Z",
        "20170103T1200Z",
        np.array([2, 6, 100]),
        return_cube=True,
    )
    target.remove_coord("realization")
    members = (
        [0, 1, 0] if representation == "realization" else [100 / 3, 200 / 3, 100 / 3]
    )
    target.add_aux_coord(
        AuxCoord(members, long_name=representation, units="1"), data_dims=0
    )
    dynamic = _create_forecasts(
        "20170103T0000Z",
        "20170103T1200Z",
        np.array([3, 5, 7, 9]),
        representation=representation,
        return_cube=True,
    )
    dynamic.rename("air_temperature")
    config = {
        "air_temperature": ["mean", "members_above_6"],
        "distance_to_water": ["static"],
    }
    cubes = CubeList([dynamic, _create_ancil_file(return_cube=True)])
    if target_is_predictor:
        config["wind_speed_at_10m"] = ["mean", "std"]
        cubes.insert(0, target)
    plugin = PrepareAndApplyQRF(config, "wind_speed_at_10m")
    with pytest.warns(UserWarning, match=r"wind_speed_at_10m.*count: 2\b"):
        result = plugin._cube_to_dataframe(cubes, forecast_cube=target)
    assert len(result) == 2
    assert result["wmo_id"].tolist() == ["00001", "00002"]
    np.testing.assert_allclose(result["air_temperature_mean"], [6, 8])
    np.testing.assert_allclose(result["air_temperature_members_above_6"], [2, 3])
    assert "distance_to_water" in result.columns
    assert not {representation, "wind_speed_at_10m"}.intersection(result.columns)
    if target_is_predictor:
        np.testing.assert_allclose(result["wind_speed_at_10m_mean"], [4, 6])
        np.testing.assert_allclose(result["wind_speed_at_10m_std"], np.sqrt(8))


def test_nonpredictor_target_is_rebadged_for_case_alignment():
    """A target used only for forecast metadata must receive the same cycle override."""
    target = _create_forecasts(
        "20170103T0000Z", "20170103T1200Z", np.array([2, 4]), return_cube=True
    )
    dynamic = _create_forecasts(
        "20170102T0000Z", "20170103T1200Z", np.array([2, 6, 10]), return_cube=True
    )
    dynamic.rename("air_temperature")
    model = Mock()
    model.predict.return_value = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = PrepareAndApplyQRF(
        {"air_temperature": ["mean"]},
        "wind_speed_at_10m",
        cycletime="20170104T0000Z",
        forecast_period=3600,
    )(CubeList([target, dynamic]), (model, None, 0))
    np.testing.assert_allclose(model.predict.call_args.args[0], [[6], [8]])
    np.testing.assert_allclose(result.data, [[1, 3], [2, 4]])
    assert result.shape == target.shape


def _mean_feature_model(n_quantiles):
    """Mock model predicting the first feature for every quantile."""
    model = Mock()
    model.predict.side_effect = lambda features, **_: np.repeat(
        features[:, :1], n_quantiles, axis=1
    )
    return model


@pytest.mark.parametrize("layout", ["descending_sites", "site_first"])
def test_calibrated_values_placed_by_site(layout):
    """Calibrated values are written to the site they were computed for, even when
    the DataFrame rows are not in the cube's site order or the member dimension
    is not leading."""
    target = _create_forecasts(
        "20170103T0000Z", "20170103T1200Z", np.array([2, 6, 10]), return_cube=True
    )
    if layout == "descending_sites":
        target = target[:, ::-1]
        target.coord("spot_index").points = [1, 0]
    else:
        target.transpose([1, 0])
    site_means = target.collapsed("realization", iris.analysis.MEAN).data
    result = PrepareAndApplyQRF({"wind_speed_at_10m": ["mean"]}, "wind_speed_at_10m")(
        CubeList([target]), (_mean_feature_model(3), None, 0)
    )
    assert result.shape == target.shape
    member_dim = result.coord_dims("realization")[0]
    np.testing.assert_allclose(
        result.data, np.moveaxis(np.broadcast_to(site_means, (3, 2)), 0, member_dim)
    )


def test_target_without_member_coordinate():
    """A clear error is raised if the target has no realization or percentile."""
    target = _create_forecasts(
        "20170103T0000Z", "20170103T1200Z", np.array([2, 6, 10]), return_cube=True
    )
    target.remove_coord("realization")
    with pytest.raises(ValueError, match="must have a realization or percentile"):
        PrepareAndApplyQRF({"wind_speed_at_10m": ["mean"]}, "wind_speed_at_10m")(
            CubeList([target]), (_mean_feature_model(3), None, 0)
        )


# Disable ruff formatting to keep the parameter combinations aligned for readability.
# fmt: off
@pytest.mark.parametrize("percentile_input", [True, False])
@pytest.mark.parametrize(
    "site_id", [["wmo_id"], ["station_id"], ["latitude", "longitude", "altitude"]]
)
@pytest.mark.parametrize(
    "n_estimators,max_depth,random_state,transformation,pre_transform_addition,extra_kwargs,include_dynamic,include_static,include_nans,include_latlon_nans,quantiles,expected",
    [
        (2, 2, 55, None, 0, {}, False, False, False, False, [0.5], [4.1, 5.65]),  # Basic test case
        (100, 2, 55, None, 0, {}, False, False, False, False, [1 / 3, 2 / 3], [[4.1, 5.1], [5.1, 5.1]]),  # Multiple quantiles
        (1, 1, 55, None, 0, {}, False, False, False, False, [0.5], [4.1, 6.2]),  # Fewer estimators and reduced depth
        (1, 1, 73, None, 0, {}, False, False, False, False, [0.5], [4.2, 6.2]),  # Different random state
        (2, 2, 55, "log", 10, {}, False, False, False, False, [0.5], [4.1, 5.1]),  # Log transformation
        (2, 2, 55, "log10", 10, {}, False, False, False, False, [0.5], [4.1, 5.1]),  # Log10 transformation
        (2, 2, 55, "sqrt", 10, {}, False, False, False, False, [0.5], [4.1, 5.1]),  # Square root transformation
        (2, 2, 55, "cbrt", 10, {}, False, False, False, False, [0.5], [4.1, 5.1]),  # Cube root transformation
        (2, 2, 55, None, 0, {"max_samples_leaf": 0.5}, False, False, False, False, [0.5], [4.1, 6.2]),  # Different criterion
        (2, 5, 55, None, 0, {}, True, False, False, False, [0.5], [4.1, 4.6]),  # Include an additional dynamic feature
        (2, 5, 55, None, 0, {}, False, True, False, False, [0.5], [4.1, 5.65]),  # Include an additional static feature
        (2, 5, 55, None, 0, {}, True, True, False, False, [0.5], [4.1, 4.6]),  # Include an additional dynamic and static feature
        (2, 2, 55, None, 0, {}, False, False, True, False, [0.5], [4.1, 5.65]),  # NaNs in input data
        (2, 2, 55, None, 0, {}, False, False, False, True, [0.5], [4.1]),  # NaNs in lat/lon
        (2, 2, 55, None, 0, {}, True, False, False, True, [0.5], [4.1]),  # NaNs in lat/lon and dynamic feature
        (2, 2, 55, None, 0, {}, False, True, False, True, [0.5], [4.1]),  # NaNs in lat/lon and static feature
        (2, 2, 55, None, 0, {}, True, True, False, True, [0.5], [4.1]),  # NaNs in lat/lon, dynamic and static feature
        (2, 2, 55, None, 0, {}, True, True, True, True, [0.5], []),  # NaNs in lat/lon, dynamic and static feature and input data
    ],
)
# fmt: on
def test_prepare_and_apply_qrf(
    percentile_input,
    site_id,
    n_estimators,
    max_depth,
    random_state,
    transformation,
    pre_transform_addition,
    extra_kwargs,
    include_dynamic,
    include_static,
    include_nans,
    include_latlon_nans,
    quantiles,
    expected
):
    """Test the PrepareAndApplyQRF plugin."""
    feature_config = {"wind_speed_at_10m": ["mean", "std", "latitude", "longitude"]}

    if include_dynamic:
        feature_config["air_temperature"] = ["mean", "std"]
    if include_static:
        feature_config["distance_to_water"] = ["static"]

    qrf_model, cube_inputs = set_up_for_expected(
        feature_config, n_estimators, max_depth, random_state,
        transformation, pre_transform_addition, extra_kwargs,
        include_dynamic, include_static, include_nans, include_latlon_nans,
        percentile_input, site_id, quantiles)

    if include_latlon_nans and site_id == ["latitude", "longitude", "altitude"]:
        with pytest.raises(
            ValueError, match="null forecast keys.*latitude.*longitude"):
            PrepareAndApplyQRF(
                feature_config,
                "wind_speed_at_10m",
                unique_site_id_keys=site_id,
            )(cube_inputs, (qrf_model, transformation, pre_transform_addition))
        return

    result = PrepareAndApplyQRF(
        feature_config,
        "wind_speed_at_10m",
        unique_site_id_keys=site_id,
    )(cube_inputs, (qrf_model, transformation, pre_transform_addition))

    assert isinstance(result, Cube)
    assert result.data.shape == (len(quantiles), 2)

    if include_latlon_nans:
        # Only consider the first point which does not have a NaN in the
        # latitude and longitude.
        assert np.allclose(result.data[0, 0], expected, rtol=1e-2)
    else:
        assert np.allclose(result.data, expected, rtol=1e-2)

    # Check that the metadata is as expected
    assert result.name() == "wind_speed_at_10m"
    assert result.units == "m s-1"

    if percentile_input:
        percentiles = np.array(quantiles, dtype=np.float32) * 100
        assert result.coords("percentile")
        assert result.coord("percentile").units == "%"
        assert np.allclose(result.coord("percentile").points, percentiles)
    else:
        assert result.coords("realization")
        assert result.coord("realization").units == "1"
        assert np.allclose(result.coord("realization").points, range(len(quantiles)))

@pytest.mark.parametrize("forecast_period", [None, 13])
@pytest.mark.parametrize(
    "n_estimators,max_depth,random_state,cycletime,include_dynamic,include_static,add_fp_bounds,expected",
    [
        (2, 2, 55, None, False, False, False, [4.1, 5.65]),  # Basic test case
        (2, 2, 55, "20170103T0000Z", False, False, False, [4.1, 5.65]),  # Specify cycletime
        (2, 2, 55, "20170102T2300Z", True, False, False, [4.1, 4.6]),  # Cycletime with dynamic feature
        (2, 2, 55, "20170102T2300Z", False, True, False, [4.1, 5.65]),  # Cycletime with static feature
        (2, 2, 55, "20170102T2300Z", True, True, False, [4.1, 4.6]),  # Cycletime with dynamic and static feature
        (2, 2, 55, "20170102T2300Z", True, False, True, [4.1, 4.6]),  # Cycletime with dynamic feature and forecast period bounds
    ],
)
def test_mismatching_temporal_coordinates(
    forecast_period,
    n_estimators,
    max_depth,
    random_state,
    cycletime,
    include_dynamic,
    include_static,
    add_fp_bounds,
    expected
):
    """Test the PrepareAndApplyQRF plugin where the temporal coordinates i.e.
    forecast_period or forecast_reference_time do not match between the different
    features. In these tests, if a dynamic feature is present, the
    cycletime of this feature will be different to that of the target feature.
    This test modifies the cycletime (forecast_reference_time) and forecast period,
    but these values are only used for merging the DataFrames within the plugin.
    The forecast reference time and forecast period on the resulting cube,
    are however, unchanged, because these are taken from the input target feature cube
    without modification."""
    feature_config = {"wind_speed_at_10m": ["mean", "std", "latitude", "longitude"]}
    transformation = None
    pre_transform_addition = 0
    extra_kwargs = {}
    include_nans = False
    include_latlon_nans = False
    percentile_input = False
    site_id = ["wmo_id"]
    quantiles = [0.5]
    if not cycletime or cycletime == "20170103T0000Z":
        forecast_period = 12 * 3600
    elif forecast_period is not None:
        forecast_period = forecast_period * 3600

    if include_dynamic:
        feature_config["air_temperature"] = ["mean", "std"]
    if include_static:
        feature_config["distance_to_water"] = ["static"]

    qrf_model, cube_inputs = set_up_for_expected(
        feature_config, n_estimators, max_depth, random_state,
        transformation, pre_transform_addition, extra_kwargs,
        include_dynamic, include_static, include_nans, include_latlon_nans,
        percentile_input, site_id, quantiles, alt_cycletime=cycletime)

    if add_fp_bounds:
        fp_point = cube_inputs[0].coord("forecast_period").points[0]
        cube_inputs[0].coord("forecast_period").bounds = [[fp_point - 3600, fp_point]]

    result = PrepareAndApplyQRF(
        feature_config,
        "wind_speed_at_10m",
        unique_site_id_keys=site_id,
        cycletime=cycletime,
        forecast_period=forecast_period,
    )(cube_inputs, (qrf_model, transformation, pre_transform_addition))

    assert isinstance(result, Cube)
    assert result.data.shape == (len(quantiles), 2)
    assert np.allclose(result.data, expected, rtol=1e-2)

    # Check that the metadata is as expected
    assert result.name() == "wind_speed_at_10m"
    assert result.units == "m s-1"
    assert result.coords("realization")
    assert result.coord("realization").units == "1"
    assert np.allclose(result.coord("realization").points, range(len(quantiles)))
    assert result.coord("forecast_reference_time").cell(0) == pd.Timestamp("20170103T0000Z")
    assert result.coord("forecast_period").points[0] == 12 * 3600


@pytest.mark.parametrize(
    "quantiles,max_allowed_difference,expected",
    [
        ([0.5], 0.0, [6.0, 8.0]), # No difference allowed, so the calibrated forecast is clipped to be equal to the uncalibrated forecast.
        ([0.5], 2.0, [4.1, 6.0]), # Second value is outside bound, so should be clipped to 8.0 - 2.0 = 6.0.
        ([0.5], 100.0, [4.1, 5.65]), # Calibrated forecast is within bounds so it is returned unmodified.
        ([1/3, 2/3], 0.0, [[6.0, 8.0], [12.0, 14.0]]), # No difference allowed, so the calibrated forecast is clipped to be equal to the uncalibrated forecast.
        ([1/3, 2/3], 3.0, [[4.1, 5.1], [9.0, 11.0]]), # Calibrated forecasts at second site should be clipped to 12.0 - 3.0 = 9.0 and 14.0 - 3.0 = 11.0.
        ([1/3, 2/3], 100.0, [[4.1, 5.1], [4.1, 5.1]]), # Multiple quantiles, calibrated forecast is within bounds so it is returned unmodified.
    ]
)
def test_max_allowed_difference(quantiles, max_allowed_difference, expected):
    """Test the PrepareAndApplyQRF plugin with a maximum allowed difference between
    the uncalibrated and calibrated forecast. If the difference exceeds this value,
    the calibrated forecast is clipped to be within this value of the uncalibrated.

    The uncalibrated forecasts are manually created such that each contains two sites
    and the selected quantiles. The 50th percentile (0.5) uncalibrated forecast is
    [6.0, 8.0] and the 33rd and 66th percentiles (1/3, 2/3) are [6.0, 8.0] and
    [12.0, 14.0] respectively.
    """

    feature_config = {"wind_speed_at_10m": ["mean", "std", "latitude", "longitude"]}
    n_estimators = 2
    max_depth = 2
    random_state = 55
    transformation = None
    pre_transform_addition = 0
    extra_kwargs = {}
    include_dynamic = False
    include_static = False
    include_nans = False
    include_latlon_nans = False
    percentile_input = False
    site_id = ["wmo_id"]

    qrf_model, cube_inputs = set_up_for_expected(
        feature_config, n_estimators, max_depth, random_state,
        transformation, pre_transform_addition, extra_kwargs,
        include_dynamic, include_static, include_nans, include_latlon_nans,
        percentile_input, site_id, quantiles)

    result = PrepareAndApplyQRF(
        feature_config,
        "wind_speed_at_10m",
        unique_site_id_keys=site_id,
        max_allowed_difference=max_allowed_difference,
    )(cube_inputs, (qrf_model, transformation, pre_transform_addition))

    print("Result: ", result.data)
    print("Expected: ", expected)
    assert isinstance(result, Cube)
    assert result.name() == "wind_speed_at_10m"
    assert result.units == "m s-1"
    assert result.data.shape == (len(quantiles), 2)
    assert np.allclose(result.data, expected, rtol=1e-2)

@pytest.mark.parametrize("max_allowed_difference", [-2, -1.0, -1000.0, "bananas", [-1.0]])
def test_bad_max_allowed_difference(max_allowed_difference):
    """Test that the correct exception is raised when max_allowed_difference is not a non-negative float."""
    feature_config = {"wind_speed_at_10m": ["mean", "std", "latitude", "longitude"]}
    site_id = ["wmo_id"]

    with pytest.raises(ValueError, match="max_allowed_difference must be a non-negative float."):
        PrepareAndApplyQRF(
            feature_config,
            "wind_speed_at_10m",
            unique_site_id_keys=site_id,
            max_allowed_difference=max_allowed_difference,
        )


def test_no_model_output(set_up_for_unexpected):
    """Test PrepareAndApplyQRF plugin behaviour when no model is provided."""
    (
        qrf_model,
        transformation,
        pre_transform_addition,
        cube_inputs,
        forecast_cube,
        ancil_cube,
        plugin,
    ) = set_up_for_unexpected

    with pytest.warns(UserWarning, match="Unable to apply Quantile Regression Random Forest model."):
        result = plugin(cube_inputs, qrf_descriptors=None)
    assert isinstance(result, Cube)
    assert result.name() == "wind_speed_at_10m"
    assert result.units == "m s-1"
    assert result.data.shape == forecast_cube.data.shape
    assert np.allclose(result.data, forecast_cube.data)


def test_no_features(set_up_for_unexpected):
    """Test PrepareAndApplyQRF plugin behaviour when no features are provided."""
    (
        qrf_model,
        transformation,
        pre_transform_addition,
        cube_inputs,
        forecast_cube,
        ancil_cube,
        plugin,
    ) = set_up_for_unexpected

    qrf_descriptors = (qrf_model, transformation, pre_transform_addition)
    with pytest.raises(ValueError, match="No target forecast provided."):
        plugin(CubeList(), qrf_descriptors=qrf_descriptors)

def test_missing_target_feature(set_up_for_unexpected):
    """Test PrepareAndApplyQRF plugin behaviour when the target feature is missing."""
    (
        qrf_model,
        transformation,
        pre_transform_addition,
        cube_inputs,
        forecast_cube,
        ancil_cube,
        plugin,
    ) = set_up_for_unexpected

    qrf_descriptors = (qrf_model, transformation, pre_transform_addition)
    with pytest.raises(ValueError, match="No target forecast provided."):
        plugin(
            CubeList([ancil_cube]),
            qrf_descriptors=qrf_descriptors,
        )

@pytest.mark.parametrize("target_is_predictor", [True, False])
def test_get_inputs_ignores_time_location_only_variables(target_is_predictor):
    config = {"unused_diagnostic": ["latitude", "hour_of_day"]}
    if target_is_predictor:
        config["wind_speed_at_10m"] = ["mean"]
    plugin = PrepareAndApplyQRF(config, "wind_speed_at_10m")
    cube = _create_forecasts(
        "20170103T0000Z", "20170103T1200Z", np.array([1, 2, 3]), return_cube=True
    )
    inputs, target = plugin._get_inputs(CubeList([cube]), qrf_model=object())
    assert target is cube
    assert len(inputs) == int(target_is_predictor)


def test_get_inputs_does_not_modify_caller_cubelist():
    """Excluding a non-predictor target does not remove it from the caller's list."""
    plugin = PrepareAndApplyQRF({"air_temperature": ["mean"]}, "wind_speed_at_10m")
    target = _create_forecasts(
        "20170103T0000Z", "20170103T1200Z", np.array([1, 2, 3]), return_cube=True
    )
    dynamic = target.copy()
    dynamic.rename("air_temperature")
    cubes = CubeList([target, dynamic])
    inputs, _ = plugin._get_inputs(cubes, qrf_model=object())
    assert list(inputs) == [dynamic]
    assert len(cubes) == 2 and cubes[0] is target


def test_missing_static_feature(set_up_for_unexpected):
    """Test PrepareAndApplyQRF plugin behaviour when a static feature is missing."""
    (
        qrf_model,
        transformation,
        pre_transform_addition,
        cube_inputs,
        forecast_cube,
        ancil_cube,
        plugin,
    ) = set_up_for_unexpected

    qrf_descriptors = (qrf_model, transformation, pre_transform_addition)
    feature_config = {
        "wind_speed_at_10m": ["mean", "std"],
        "distance_to_water": ["static"],
    }
    plugin.features = QRFFeatures.from_dict(feature_config)
    with pytest.raises(ValueError, match="The number of cubes loaded."):
        plugin(CubeList([forecast_cube]), qrf_descriptors=qrf_descriptors)


def test_unused_static_feature(set_up_for_unexpected):
    """Test PrepareAndApplyQRF plugin behaviour when a static feature is unused.
    This test is to show that the plugin will ignore features that are provided
    but not specified in the feature_config."""
    (
        qrf_model,
        transformation,
        pre_transform_addition,
        cube_inputs,
        forecast_cube,
        ancil_cube,
        plugin,
    ) = set_up_for_unexpected

    qrf_descriptors = (qrf_model, transformation, pre_transform_addition)
    feature_config = {
        "wind_speed_at_10m": ["mean", "std", "latitude", "longitude"],
    }
    plugin.features = QRFFeatures.from_dict(feature_config)
    result = plugin(CubeList([forecast_cube, ancil_cube]), qrf_descriptors=qrf_descriptors)
    assert isinstance(result, Cube)
    assert result.name() == "wind_speed_at_10m"
    assert result.units == "m s-1"
    assert result.data.shape == forecast_cube.data.shape


def test_missing_dynamic_feature(set_up_for_unexpected):
    """Test PrepareAndApplyQRF plugin behaviour when a dynamic feature is missing."""
    (
        qrf_model,
        transformation,
        pre_transform_addition,
        cube_inputs,
        forecast_cube,
        ancil_cube,
        plugin,
    ) = set_up_for_unexpected

    qrf_descriptors = (qrf_model, transformation, pre_transform_addition)
    feature_config = {
        "wind_speed_at_10m": ["mean", "std"],
        "air_temperature": ["mean", "std"],
    }
    plugin.features = QRFFeatures.from_dict(feature_config)
    with pytest.raises(ValueError, match="The number of cubes loaded."):
        plugin(CubeList([forecast_cube]), qrf_descriptors=qrf_descriptors)


def test_nonmatching_representation(set_up_for_unexpected):
    """Test PrepareAndApplyQRF plugin behaviour when the input cubes contain a mix
    of realization and percentile coordinates."""
    (
        qrf_model,
        transformation,
        pre_transform_addition,
        cube_inputs,
        forecast_cube,
        ancil_cube,
        plugin,
    ) = set_up_for_unexpected

    qrf_descriptors = (qrf_model, transformation, pre_transform_addition)
    feature_config = {
        "wind_speed_at_10m": ["mean", "std", "latitude", "longitude"],
        "air_temperature": ["mean", "std"],
    }
    plugin.features = QRFFeatures.from_dict(feature_config)
    dynamic_cube = _create_forecasts(
        "20170103T0000Z",
        "20170103T1200Z",
        np.arange(6.5, 12.5, 6),
        return_cube=True,
    )
    dynamic_cube.rename("air_temperature")
    dynamic_cube = _add_day_of_training_period_to_cube(
        dynamic_cube, 2, "forecast_reference_time"
    )
    dynamic_cube = RebadgeRealizationsAsPercentiles()(dynamic_cube)
    with pytest.raises(ValueError, match="The input cubes contain a mix of realization"):
        plugin(CubeList([forecast_cube, dynamic_cube, ancil_cube]), qrf_descriptors=qrf_descriptors)


def test_no_quantile_forest_package(set_up_for_unexpected):
    """Test PrepareAndApplyQRF plugin behaviour when the quantile_forest package is not installed."""
    (
        qrf_model,
        transformation,
        pre_transform_addition,
        cube_inputs,
        forecast_cube,
        ancil_cube,
        plugin,
    ) = set_up_for_unexpected

    qrf_descriptors = (qrf_model, transformation, pre_transform_addition)
    plugin.quantile_forest_installed = False
    with pytest.warns(UserWarning, match="Unable to apply Quantile Regression Random Forest model."):
        result = plugin(CubeList([forecast_cube]), qrf_descriptors=qrf_descriptors)
    assert isinstance(result, Cube)
    assert result.name() == "wind_speed_at_10m"
    assert result.units == "m s-1"
    assert result.data.shape == forecast_cube.data.shape
    assert np.allclose(result.data, forecast_cube.data)
