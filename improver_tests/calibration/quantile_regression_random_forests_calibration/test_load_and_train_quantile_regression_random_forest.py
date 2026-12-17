# (C) Crown Copyright, Met Office. All rights reserved.
#
# This file is part of 'IMPROVER' and is released under the BSD 3-Clause license.
# See LICENSE in the root of the repository for full licensing details.
"""Unit tests for the LoadForTrainQRF and PrepareAndTrain QRF plugins."""

from unittest.mock import Mock

import iris
import numpy as np
import pandas as pd
import pytest

from improver.calibration import get_training_period_cycles
from improver.calibration.load_and_train_quantile_regression_random_forest import (
    LoadForTrainQRF,
    PrepareAndTrainQRF,
    valid_observations,
)
from improver.calibration.quantile_regression_random_forest import (
    QRFFeatures,
    TrainQuantileRegressionRandomForests,
)
from improver.synthetic_data.set_up_test_cubes import set_up_spot_variable_cube
from improver_tests.calibration.quantile_regression_random_forests_calibration.helper_functions import (
    reduce_member_frame,
)

pytest.importorskip("quantile_forest")


ALTITUDE = [10, 20]
LATITUDE = [50, 60]
LONGITUDE = [0, 10]
SITE_ID = ["03001", "03002", "03003", "03004", "03005"]
LATITUDE_LOOKUP = {
    "03001": 60.1,
    "03002": 59.9,
    "03003": 59.7,
    "03004": 58.0,
    "03005": 57.0,
}
LONGITUDE_LOOKUP = {
    "03001": 1.0,
    "03002": 2.0,
    "03003": -1.0,
    "03004": -2.0,
    "03005": -3.0,
}
ALTITUDE_LOOKUP = {
    "03001": 10.0,
    "03002": 83.0,
    "03003": 56.0,
    "03004": 23.0,
    "03005": 2.0,
}


def write_to_parquet(df, tmp_path, dirname, filename):
    """Write a DataFrame to a parquet file.

    Args:
        df: DataFrame to write to a parquet file.
        tmp_path: Temporary path to save the parquet file.
        dirname: Directory name.
        filename: Name of parquet file.

    Returns:
        Output directory containing the parquet file.
    """
    output_dir = tmp_path / dirname
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename
    df.to_parquet(output_path, index=False, engine="pyarrow")
    return output_dir


def add_wind_data_to_forecasts(
    data_dict, wind_speed_values, wind_dir_values, representation=None
):
    """Add wind speed and direction data to a data dictionary. Set experiment to
    "recentblend". Note that this experiment is different to the default experiment
    in the data dictionary which is "latestblend".

    Args:
        data_dict: Dictionary containing the data.
        wind_speed_values: List of wind speed values to add.
        wind_dir_values: List of wind direction values to add.
        representation: The type of ensemble representation to use. Options are:
            "percentile", "realization" or "kittens. "kittens" is just used for testing.
    Returns:
        A DataFrame containing the original data along with wind speed and
        direction data.
    """
    # Add wind speed to demonstrate filtering.
    wind_speed_dict = data_dict.copy()
    wind_speed_dict["forecast"] = np.asarray(wind_speed_values, dtype=np.float32)
    wind_speed_dict["cf_name"] = "wind_speed"
    wind_speed_dict["units"] = "m s-1"
    wind_speed_dict["diagnostic"] = "wind_speed_at_10m"
    wind_speed_dict["experiment"] = "recentblend"
    wind_dir_dict = data_dict.copy()
    wind_dir_dict["forecast"] = np.asarray(wind_dir_values, dtype=np.float32)
    wind_dir_dict["cf_name"] = "wind_from_direction"
    wind_dir_dict["units"] = "degrees"
    wind_dir_dict["diagnostic"] = "wind_direction_at_10m"
    wind_dir_dict["experiment"] = "recentblend"
    wind_dir_dict[representation] = np.nan
    data_df = pd.DataFrame(data_dict)
    wind_speed_df = pd.DataFrame(wind_speed_dict)
    wind_dir_df = pd.DataFrame(wind_dir_dict)
    return pd.concat([data_df, wind_speed_df, wind_dir_df], ignore_index=True)


def add_wind_data_to_truth(data_dict, wind_speed_values):
    """Add wind speed data to a data dictionary.

    Args:
        data_dict: Dictionary containing the data.
        wind_speed_values: List of wind speed values to add.

    Returns:
        A DataFrame containing the original data along with wind speed data.
    """
    wind_speed_dict = data_dict.copy()
    wind_speed_dict["ob_value"] = np.asarray(wind_speed_values, dtype=np.float32)
    wind_speed_dict["diagnostic"] = "wind_speed_at_10m"
    data_df = pd.DataFrame(data_dict)
    wind_speed_df = pd.DataFrame(wind_speed_dict)
    return pd.concat([data_df, wind_speed_df], ignore_index=True)


def modify_representation(data_dict, representation, values):
    """Modify the ensemble representation in a data dictionary.

    Args:
        data_dict: Dictionary containing the data.
        representation: The type of ensemble representation to use. Options are
            "percentile", "realization" or "kittens". "kittens" is just used for testing
            that the code works with a non-standard name.
        values: List of values to use for the new representation.

    Returns:
        Amended dictionary.
    """
    if representation == "realization":
        data_dict["realization"] = np.array(values, dtype=np.int64)
        data_dict.pop("percentile")
    elif representation == "kittens":
        data_dict["kittens"] = values
        data_dict.pop("percentile")
    return data_dict


def _create_multi_site_forecast_parquet_file(tmp_path, representation=None):
    """Create a parquet file with multi-site forecast data.

    Args:
        tmp_path: Temporary path to save the parquet file.
        representation: The type of ensemble representation to use. Options are
            "percentile", "realization" or "kittens". "kittens" is just
            used for testing that the code works with a non-standard name.
    """
    wmo_ids = ["03001", "03002", "03003", "03004", "03005"]
    data_dict = {
        "percentile": np.repeat(50.0, 5).astype(np.float64),
        "forecast": np.array([281.0, 272.0, 287.0, 280.0, 290.0], dtype=np.float32),
        "altitude": np.array(
            [ALTITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "blend_time": [pd.Timestamp("2017-01-02 00:00:00", tz="utc")] * 5,
        "forecast_period": [int(6 * 3600)] * 5,
        "forecast_reference_time": [pd.Timestamp("2017-01-02 00:00:00", tz="utc")] * 5,
        "latitude": np.array(
            [LATITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "longitude": np.array(
            [LONGITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "time": [pd.Timestamp("2017-01-02 06:00:00", tz="utc")] * 5,
        "wmo_id": wmo_ids,
        "station_id": [f"{int(_id):08}" for _id in wmo_ids],
        "cf_name": ["air_temperature"] * 5,
        "units": ["K"] * 5,
        "experiment": ["latestblend"] * 5,
        "period": [pd.NA] * 5,
        "height": np.repeat(np.float32(1.5), 5),
        "diagnostic": ["temperature_at_screen_level"] * 5,
    }
    # Other representations used for testing.
    data_dict = modify_representation(
        data_dict, representation, list(range(len(data_dict["percentile"])))
    )
    joined_df = add_wind_data_to_forecasts(
        data_dict,
        [8, 19, 16, 12, 10],
        [90, 100, 110, 120, 130],
        representation=representation,
    )
    output_dir = write_to_parquet(
        joined_df, tmp_path, "forecast_parquet_files", "forecast.parquet"
    )
    return output_dir, joined_df, data_dict["wmo_id"]


def _create_multi_percentile_forecast_parquet_file(tmp_path, representation=None):
    """Create a parquet file with multi-percentile forecast data.

    Args:
        tmp_path: Temporary path to save the parquet file.
        representation: The type of ensemble representation to use. Options are
            "percentile" (default), "realization" or "kittens". "kittens" is just
            used for testing that the code works with a non-standard name.
    """
    wmo_ids = ["03001"] * 5
    data_dict = {
        "percentile": np.array(
            [16 + 2 / 3, 33 + 1 / 3, 50, 66 + 2 / 3, 83 + 1 / 3], dtype=np.float64
        ),
        "forecast": np.array([272.0, 274.0, 275.0, 277.0, 280.0], dtype=np.float32),
        "altitude": np.array(
            [ALTITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "blend_time": [pd.Timestamp("2017-01-02 00:00:00", tz="utc")] * 5,
        "forecast_period": [int(6 * 3600)] * 5,
        "forecast_reference_time": [pd.Timestamp("2017-01-02 00:00:00", tz="utc")] * 5,
        "latitude": np.array(
            [LATITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "longitude": np.array(
            [LONGITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "time": [pd.Timestamp("2017-01-02 06:00:00", tz="utc")] * 5,
        "wmo_id": wmo_ids,
        "station_id": [f"{int(_id):08}" for _id in wmo_ids],
        "cf_name": ["air_temperature"] * 5,
        "units": ["K"] * 5,
        "experiment": ["latestblend"] * 5,
        "period": [pd.NA] * 5,
        "height": np.repeat(np.float32(1.5), 5),
        "diagnostic": ["temperature_at_screen_level"] * 5,
    }
    # Other representations used for testing.
    data_dict = modify_representation(
        data_dict, representation, list(range(len(data_dict["percentile"])))
    )
    joined_df = add_wind_data_to_forecasts(
        data_dict,
        [6, 10, 11, 12, 15],
        [90, 100, 110, 120, 130],
        representation=representation,
    )
    output_dir = write_to_parquet(
        joined_df, tmp_path, "forecast_parquet_files", "forecast.parquet"
    )
    return output_dir, joined_df, data_dict["wmo_id"]


def _create_multi_forecast_period_forecast_parquet_file(tmp_path, representation=None):
    """Create a parquet file with multi-forecast period forecast data.

    Args:
        tmp_path: Temporary path to save the parquet file.
        representation: The type of ensemble representation to use. Options are
            "percentile", "realization" or "kittens". "kittens" is just
            used for testing that the code works with a non-standard name.
    """
    wmo_ids = ["03001", "03002", "03001", "03002"]
    data_dict = {
        "percentile": np.array([50.0, 50.0, 50.0, 50.0], dtype=np.float64),
        "forecast": np.array([277.0, 270.0, 280.0, 269.0], dtype=np.float32),
        "altitude": np.array(
            [ALTITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "blend_time": [pd.Timestamp("2017-01-02 00:00:00")] * 4,
        "forecast_period": np.repeat([[6 * 3600], [12 * 3600]], 2),
        "forecast_reference_time": [pd.Timestamp("2017-01-02 00:00:00")] * 4,
        "latitude": np.array(
            [LATITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "longitude": np.array(
            [LONGITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "time": np.repeat(
            [pd.Timestamp("2017-01-02 06:00:00"), pd.Timestamp("2017-01-02 12:00:00")],
            2,
        ),
        "wmo_id": wmo_ids,
        "station_id": [f"{int(_id):08}" for _id in wmo_ids],
        "cf_name": ["air_temperature"] * 4,
        "units": ["K"] * 4,
        "experiment": ["latestblend"] * 4,
        "period": [pd.NA] * 4,
        "height": np.repeat(np.float32(1.5), 4),
        "diagnostic": ["temperature_at_screen_level"] * 4,
    }
    data_dict = modify_representation(data_dict, representation, [0, 1, 0, 1])
    joined_df = add_wind_data_to_forecasts(
        data_dict, [6, 16, 12, 15], [180, 190, 200, 210], representation=representation
    )
    output_dir = write_to_parquet(
        joined_df, tmp_path, "forecast_parquet_files", "forecast.parquet"
    )
    return output_dir, joined_df, data_dict["wmo_id"]


def _create_multi_site_truth_parquet_file(tmp_path):
    """Create a parquet file with multi-site truth data."""
    wmo_ids = ["03001", "03002", "03003", "03004", "03005"]
    data_dict = {
        "diagnostic": ["temperature_at_screen_level"] * 5,
        "latitude": np.array(
            [LATITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "longitude": np.array(
            [LONGITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "altitude": np.array(
            [ALTITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "time": [pd.Timestamp("2017-01-02 06:00:00")] * 5,
        "wmo_id": wmo_ids,
        "station_id": [f"{int(_id):08}" for _id in wmo_ids],
        "ob_value": np.array([276.0, 270.0, 289.0, 290.0, 301.0], dtype=np.float32),
    }
    joined_df = add_wind_data_to_truth(data_dict, [3, 22, 24, 11, 9])
    output_dir = write_to_parquet(
        joined_df, tmp_path, "truth_parquet_files", "truth.parquet"
    )
    return output_dir, joined_df


def _create_multi_percentile_truth_parquet_file(tmp_path):
    """Create a parquet file with multi-percentile truth data."""
    data_dict = {
        "diagnostic": ["temperature_at_screen_level"],
        "latitude": np.array([60.1], dtype=np.float32),
        "longitude": np.array([1.0], dtype=np.float32),
        "altitude": np.array([10.0], dtype=np.float32),
        "time": [pd.Timestamp("2017-01-02 06:00:00")],
        "wmo_id": ["03001"],
        "station_id": ["00003001"],
        "ob_value": np.array([276.0], dtype=np.float32),
    }
    joined_df = add_wind_data_to_truth(data_dict, [9])
    output_dir = write_to_parquet(
        joined_df, tmp_path, "truth_parquet_files", "truth.parquet"
    )
    return output_dir, joined_df


def _create_multi_forecast_period_truth_parquet_file(tmp_path):
    """Create a parquet file with multi-forecast period truth data."""
    wmo_ids = ["03001", "03002", "03001", "03002"]
    data_dict = {
        "diagnostic": ["temperature_at_screen_level"] * 4,
        "latitude": np.array(
            [LATITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "longitude": np.array(
            [LONGITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "altitude": np.array(
            [ALTITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "time": np.repeat(
            [pd.Timestamp("2017-01-02 06:00:00"), pd.Timestamp("2017-01-02 12:00:00")],
            2,
        ),
        "wmo_id": wmo_ids,
        "station_id": [f"{int(_id):08}" for _id in wmo_ids],
        "ob_value": np.array([280, 273, 284, 275], dtype=np.float32),
    }
    joined_df = add_wind_data_to_truth(data_dict, [2.0, 11.0, 10.0, 14.0])
    output_dir = write_to_parquet(
        joined_df, tmp_path, "truth_parquet_files", "truth.parquet"
    )
    return output_dir, joined_df


def _create_multi_site_truth_parquet_file_alt(tmp_path, site_id="wmo_id"):
    """Create a parquet file with multi-site truth data for wind speed."""
    wmo_ids = ["03001", "03002", "03003", "03004", "03005"]
    data_dict = {
        "diagnostic": ["wind_speed_at_10m"] * 5,
        "latitude": np.array(
            [LATITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "longitude": np.array(
            [LONGITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "altitude": np.array(
            [ALTITUDE_LOOKUP[_id] for _id in wmo_ids], dtype=np.float32
        ),
        "time": [pd.Timestamp("2017-01-02 06:00:00")] * 5,
        "wmo_id": wmo_ids,
        "station_id": [f"{int(_id):08}" for _id in wmo_ids],
        "ob_value": np.array([10.0, 25.0, 4.0, 3.0, 11.0], dtype=np.float32),
    }
    joined_df = add_wind_data_to_truth(data_dict, [3.0, 22.0, 24.0, 11.0, 9.0])
    output_dir = write_to_parquet(
        joined_df, tmp_path, "truth_parquet_files", "truth.parquet"
    )
    return output_dir, joined_df


def _create_ancil_file(tmp_path, site_ids):
    """Create an ancillary file for testing.

    Returns:
        An ancillary cube with a single value.
    """
    data = np.array(range(len(site_ids)), dtype=np.float32)
    latitudes = np.array([LATITUDE_LOOKUP[_id] for _id in site_ids], dtype=np.float32)
    longitudes = np.array([LONGITUDE_LOOKUP[_id] for _id in site_ids], dtype=np.float32)
    altitudes = np.array([ALTITUDE_LOOKUP[_id] for _id in site_ids], dtype=np.float32)
    template_cube = set_up_spot_variable_cube(
        data,
        latitudes=latitudes,
        longitudes=longitudes,
        altitudes=altitudes,
        wmo_ids=site_ids,
        unique_site_id=site_ids,
        unique_site_id_key="station_id",
        name="distance_to_water",
        units="m",
    )

    cube = template_cube.copy()
    for coord in ["time", "forecast_reference_time", "forecast_period"]:
        cube.remove_coord(coord)
    output_dir = tmp_path / "ancil_files"
    output_dir.mkdir(parents=True)
    output_path = output_dir / "ancil.nc"
    iris.save(cube, str(output_path))
    return output_path, cube


@pytest.mark.parametrize(
    "cube_source", ["matching", "unrelated", "deterministic", "empty", "none"]
)
def test_add_static_features_uses_parsed_features(tmp_path, cube_source):
    plugin = PrepareAndTrainQRF(
        feature_config={
            "air_temperature": ["mean"],
            "distance_to_water": ["static"],
            "wind_from_direction": ["static"],
        },
        target_cf_name="air_temperature",
    )
    plugin.features = QRFFeatures(
        ancillaries=("distance_to_water",),
        deterministic_diagnostics=("wind_from_direction",),
    )
    forecast_df = pd.DataFrame(
        {"wmo_id": SITE_ID, "wind_from_direction": np.full(len(SITE_ID), 90.0)}
    )
    expected = forecast_df.copy()
    if cube_source in ["matching", "unrelated", "deterministic"]:
        _, cube = _create_ancil_file(tmp_path, SITE_ID)
        if cube_source == "matching":
            expected["distance_to_water"] = cube.data
        elif cube_source == "unrelated":
            cube.rename("air_temperature")
        else:
            cube.rename("wind_from_direction")
        cubes = iris.cube.CubeList([cube])
    else:
        cubes = None if cube_source == "none" else iris.cube.CubeList()

    result = plugin._add_static_features_from_cubes_to_df(forecast_df, cubes)

    pd.testing.assert_frame_equal(result, expected)


def test_loading_ignores_time_location_only_variables(monkeypatch):
    plugin = LoadForTrainQRF(
        feature_config={
            "air_temperature": ["mean"],
            "unused_diagnostic": ["latitude", "hour_of_day"],
        },
        parquet_diagnostic_names=["temperature_at_screen_level"],
        cf_names=["air_temperature"],
        forecast_periods="6",
        cycletime="20170103T0000Z",
        training_length=1,
        experiments=["latestblend"],
    )
    module = "improver.calibration.load_and_train_quantile_regression_random_forest"
    monkeypatch.setattr(
        f"{module}.split_netcdf_parquet_pickle",
        lambda paths: (None, ["forecast.parquet", "truth.parquet"], None),
    )
    monkeypatch.setattr(
        f"{module}.identify_parquet_type",
        lambda paths: ("forecast.parquet", "truth.parquet"),
    )
    forecast = pd.DataFrame({"air_temperature_mean": [280.0], "latitude": [50.0]})
    truth = pd.DataFrame({"ob_value": [281.0]})
    monkeypatch.setattr(plugin, "_read_parquet_files", lambda *args: (forecast, truth))

    result_forecast, result_truth, _ = plugin.process([])

    assert result_forecast is forecast
    assert result_truth is truth


def filter_forecast_periods(forecast_df, forecast_periods):
    """Filter the forecast DataFrame to only include the requested forecast periods.

    Supports both single ranges (e.g. "6:18:6") and multi-range syntax with
    semicolon separation (e.g. "6:12:6;12:18:6").
    """
    all_periods = []

    # Support semicolon-separated ranges
    tokens = forecast_periods.split(";")

    for token in tokens:
        token = token.strip()
        if ":" in token:
            all_periods.extend(range(*map(int, token.split(":"))))
        else:
            all_periods.append(int(token))

    # Convert to seconds and deduplicate.
    forecast_periods_s = [fp * 3600 for fp in sorted(set(all_periods))]
    target_periods = pd.to_timedelta(np.array(forecast_periods_s), unit="s")

    forecast_df = forecast_df.copy()
    forecast_df["forecast_period"] = pd.to_timedelta(
        forecast_df["forecast_period"], unit="s"
    )

    return forecast_df[forecast_df["forecast_period"].isin(target_periods)].reset_index(
        drop=True
    )


def amend_expected_forecast_df(
    forecast_df,
    forecast_periods,
    parquet_diagnostic_names,
    cf_names,
    representation,
    site_id,
    feature_config=None,
):
    """Amend the expected forecast DataFrame to match the output of the plugin."""
    forecast_df = filter_forecast_periods(forecast_df, forecast_periods)
    for column in ["time", "forecast_reference_time", "blend_time"]:
        forecast_df[column] = pd.to_datetime(forecast_df[column], utc=True)
        forecast_df[column] = forecast_df[column].astype("datetime64[s, UTC]")
    for column in ["forecast_period", "period"]:
        forecast_df[column] = pd.to_timedelta(forecast_df[column], unit="s")
        forecast_df[column] = forecast_df[column].astype("timedelta64[s]")

    if feature_config is not None:
        forecast_key_columns = [*site_id, "forecast_reference_time", "forecast_period"]
        features = QRFFeatures.from_dict(feature_config)
        expected = None
        for parquet_name, cf_name in zip(parquet_diagnostic_names, cf_names):
            diagnostic = forecast_df.loc[
                forecast_df["diagnostic"] == parquet_name
            ].copy()
            diagnostic.rename(columns={"forecast": cf_name}, inplace=True)
            columns = forecast_key_columns.copy()
            if expected is None:
                columns += ["time", *features.location_feature_names]
            if cf_name in features.deterministic_diagnostics:
                columns.append(cf_name)
            grouped = diagnostic.groupby(forecast_key_columns)[cf_name]
            for spec in features.ensemble_diagnostics:
                if spec.name == cf_name:
                    for aggregation in spec.aggregations:
                        name = f"{cf_name}_{aggregation}"
                        diagnostic[name] = grouped.transform(str(aggregation))
                        if str(aggregation) == "mean":
                            diagnostic[name] = diagnostic[name].astype(np.float32)
                        if str(aggregation) == "std":
                            diagnostic[name] = diagnostic[name].fillna(0)
                        columns.append(name)
            diagnostic = diagnostic.drop_duplicates(forecast_key_columns)[
                list(dict.fromkeys(columns))
            ]
            expected = (
                diagnostic
                if expected is None
                else expected.merge(diagnostic, on=forecast_key_columns, how="left")
            )
        return expected.reset_index(drop=True)

    base_df = forecast_df[forecast_df["diagnostic"] == parquet_diagnostic_names[0]]
    for parquet_diagnostic_name, cf_name in zip(
        parquet_diagnostic_names[1:], cf_names[1:]
    ):
        additional_df = forecast_df[
            forecast_df["diagnostic"] == parquet_diagnostic_name
        ]
        merge_on = [
            *site_id,
            "forecast_reference_time",
            "forecast_period",
            representation,
        ]
        if additional_df[representation].isna().all():
            merge_on.remove(representation)
        base_df = pd.merge(
            base_df,
            additional_df[merge_on + ["forecast"]].rename(
                columns={"forecast": cf_name}
            ),
            on=merge_on,
            how="left",
        )
    forecast_df = base_df

    if representation == "realization" and "realization" in forecast_df.columns:
        # In the test source data this column can be upcast to float64 when rows
        # from diagnostics without a realization are concatenated. Cast back to
        # match parquet schema output (int64).
        forecast_df["realization"] = forecast_df["realization"].astype(np.int64)

    forecast_df.rename(columns={"forecast": "air_temperature"}, inplace=True)
    if feature_config is not None:
        location_features = QRFFeatures.from_dict(feature_config).location_features
        columns = [
            *site_id,
            "forecast_reference_time",
            "forecast_period",
            representation,
            cf_names[0],
            "time",
            *map(str, location_features),
            *cf_names[1:],
        ]
        forecast_df = forecast_df.loc[:, list(dict.fromkeys(columns))]
    return forecast_df


def amend_expected_truth_df(truth_df, parquet_diagnostic_name, site_id=None):
    """Amend the expected truth DataFrame to match the output of the plugin."""
    truth_df = truth_df[truth_df["diagnostic"] == parquet_diagnostic_name]
    truth_df["time"] = pd.to_datetime(truth_df["time"], utc=True)
    truth_df["time"] = truth_df["time"].astype("datetime64[s, UTC]")
    if site_id is not None:
        if isinstance(site_id, str):
            site_id = [site_id]
        columns = [*site_id, "time", "ob_value"]
        truth_df = truth_df.loc[:, list(dict.fromkeys(columns))]
    return truth_df


@pytest.mark.parametrize("representation", ["percentile", "realization"])
@pytest.mark.parametrize("include_dynamic", [True, False])
@pytest.mark.parametrize("include_static", [True, False])
@pytest.mark.parametrize("include_noncube_static", [True, False])
@pytest.mark.parametrize("remove_target", [True, False])
@pytest.mark.parametrize(
    "site_id", ["wmo_id", "station_id", ["wmo_id"], ["latitude", "longitude"]]
)
@pytest.mark.parametrize(
    "forecast_creation,truth_creation,forecast_periods",
    [
        (
            _create_multi_site_forecast_parquet_file,
            _create_multi_site_truth_parquet_file,
            "6:18:6",
        ),
        (
            _create_multi_percentile_forecast_parquet_file,
            _create_multi_percentile_truth_parquet_file,
            "6:18:6",
        ),
        (
            _create_multi_forecast_period_forecast_parquet_file,
            _create_multi_forecast_period_truth_parquet_file,
            "6:18:6",
        ),
        (
            _create_multi_forecast_period_forecast_parquet_file,
            _create_multi_forecast_period_truth_parquet_file,
            "12",
        ),
        (
            _create_multi_forecast_period_forecast_parquet_file,
            _create_multi_forecast_period_truth_parquet_file,
            "6:12:6;12:18:6",
        ),
        (
            _create_multi_forecast_period_forecast_parquet_file,
            _create_multi_forecast_period_truth_parquet_file,
            "6:12:3;12:18:6",
        ),
        (
            _create_multi_forecast_period_forecast_parquet_file,
            _create_multi_forecast_period_truth_parquet_file,
            "6:12:6;6:18:6",
        ),
    ],
)
def test_load_for_qrf(
    tmp_path,
    representation,
    include_dynamic,
    include_static,
    include_noncube_static,
    remove_target,
    site_id,
    forecast_creation,
    truth_creation,
    forecast_periods,
):
    """Test the LoadForTrainQRF plugin."""
    feature_config = {"air_temperature": ["mean", "std", "altitude"]}
    parquet_diagnostic_names = ["temperature_at_screen_level"]
    cf_names = ["air_temperature"]
    experiments = ["latestblend"]

    if isinstance(site_id, str):
        site_id = [site_id]

    forecast_path, base_expected_forecast_df, site_ids = forecast_creation(
        tmp_path, representation
    )
    truth_path, expected_truth_df = truth_creation(tmp_path)

    file_paths = [forecast_path, truth_path]

    if include_dynamic:
        feature_config["wind_speed"] = ["mean", "std"]
        parquet_diagnostic_names.append("wind_speed_at_10m")
        cf_names.append("wind_speed")
        experiments.append("recentblend")

    if include_static:
        ancil_path, expected_cube = _create_ancil_file(
            tmp_path, sorted(list(set(site_ids)))
        )
        file_paths.append(ancil_path)
        feature_config["distance_to_water"] = ["static"]

    if include_noncube_static:
        feature_config["wind_from_direction"] = ["static"]
        parquet_diagnostic_names.append("wind_direction_at_10m")
        cf_names.append("wind_from_direction")
        experiments.append("recentblend")

    if remove_target:
        feature_config.pop("air_temperature")

    expected_forecast_df = amend_expected_forecast_df(
        base_expected_forecast_df.copy(),
        forecast_periods,
        parquet_diagnostic_names,
        cf_names,
        representation,
        site_id,
        feature_config,
    )
    expected_truth_df = amend_expected_truth_df(
        expected_truth_df, "temperature_at_screen_level", site_id
    )

    # Create an instance of LoadForTrainQRF with the required parameters
    plugin = LoadForTrainQRF(
        experiments=experiments,
        feature_config=feature_config,
        parquet_diagnostic_names=parquet_diagnostic_names,
        cf_names=cf_names,
        forecast_periods=forecast_periods,
        cycletime="20170103T0000Z",
        training_length=2,
        unique_site_id_keys=site_id,
    )
    forecast_df, truth_df, cube_inputs = plugin(file_paths)
    assert isinstance(forecast_df, pd.DataFrame)
    assert isinstance(truth_df, pd.DataFrame)

    pd.testing.assert_frame_equal(
        forecast_df,
        expected_forecast_df,
        check_dtype=True,
        check_datetimelike_compat=True,
    )
    pd.testing.assert_frame_equal(
        truth_df, expected_truth_df, check_dtype=True, check_datetimelike_compat=True
    )
    if include_static:
        assert isinstance(cube_inputs, iris.cube.CubeList)
        assert len(cube_inputs) == 1
        assert cube_inputs[0].name() == "distance_to_water"
        np.testing.assert_almost_equal(cube_inputs[0].data, expected_cube.data)


def test_load_for_qrf_projects_columns_and_pushes_filters(tmp_path, monkeypatch):
    """Test that parquet reads project required columns and push down filters."""
    forecast_path, _, _ = _create_multi_site_forecast_parquet_file(
        tmp_path, representation="percentile"
    )
    truth_path, _ = _create_multi_site_truth_parquet_file(tmp_path)
    feature_config = {
        "air_temperature": ["mean", "std", "altitude"],
        "wind_speed": ["mean", "std"],
    }
    plugin = LoadForTrainQRF(
        experiments=["latestblend", "recentblend"],
        feature_config=feature_config,
        parquet_diagnostic_names=[
            "temperature_at_screen_level",
            "wind_speed_at_10m",
        ],
        cf_names=["air_temperature", "wind_speed"],
        forecast_periods="6",
        cycletime="20170103T0000Z",
        training_length=2,
        unique_site_id_keys=["wmo_id"],
    )

    read_calls = []
    original_read = plugin._read_dataset

    def read_table_spy(path, *args, **kwargs):
        read_calls.append((path, kwargs.copy()))
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(plugin, "_read_dataset", read_table_spy)
    plugin([forecast_path, truth_path])

    assert [path for path, _ in read_calls] == [
        truth_path,
        forecast_path,
        forecast_path,
    ]
    forecast_calls = [kwargs for path, kwargs in read_calls if path == forecast_path]
    truth_calls = [kwargs for path, kwargs in read_calls if path == truth_path]

    assert len(forecast_calls) == 2
    assert len(truth_calls) == 1
    assert forecast_calls[0]["columns"] == [
        "wmo_id",
        "forecast_reference_time",
        "forecast_period",
        "percentile",
        "forecast",
        "time",
        "altitude",
    ]
    assert forecast_calls[1]["columns"] == [
        "wmo_id",
        "forecast_reference_time",
        "forecast_period",
        "percentile",
        "forecast",
    ]
    assert truth_calls[0]["columns"] == ["wmo_id", "time", "ob_value"]

    expected_forecast_reference_times = set(
        get_training_period_cycles("20170103T0000Z", 6 * 3600, 2)
    )
    for filters, diagnostic, experiment in zip(
        (call["filters"] for call in forecast_calls),
        ("temperature_at_screen_level", "wind_speed_at_10m"),
        ("latestblend", "recentblend"),
    ):
        (predicates,) = filters
        assert predicates[0] == ("diagnostic", "==", diagnostic)
        assert predicates[1][:2] == ("forecast_reference_time", "in")
        assert set(predicates[1][2]) == expected_forecast_reference_times
        assert predicates[2:] == [
            ("forecast_period", "in", [6 * 3600]),
            ("experiment", "==", experiment),
        ]
    assert truth_calls[0]["filters"] == [
        [("diagnostic", "==", "temperature_at_screen_level")]
    ]
    assert all(call["observation_filter"] is not None for call in forecast_calls)
    assert truth_calls[0].get("observation_filter") is None


def test_valid_observations():
    """Rows without an observation or without a site identifier are removed."""
    truth = pd.DataFrame(
        {
            "wmo_id": ["03001", "03002", None, "03004"],
            "latitude": [50.0, 51.0, 52.0, np.nan],
            "ob_value": [1.0, np.nan, 3.0, 4.0],
        }
    )
    assert valid_observations(truth, ["wmo_id"]).index.tolist() == [0, 3]
    assert valid_observations(truth, ["wmo_id", "latitude"]).index.tolist() == [0]


def test_load_for_qrf_retains_null_times(tmp_path):
    """Forecast rows with a null time are not discarded by the observation filter,
    in the same way as rows with null site identifiers."""
    forecast_path, source, _ = _create_multi_site_forecast_parquet_file(
        tmp_path, representation="percentile"
    )
    truth_path, _ = _create_multi_site_truth_parquet_file(tmp_path)
    is_null_time = (source["diagnostic"] == "temperature_at_screen_level") & (
        source["wmo_id"] == "03001"
    )
    source.loc[is_null_time, "time"] = pd.NaT
    source.to_parquet(forecast_path / "forecast.parquet", index=False)
    plugin = LoadForTrainQRF(
        experiments=["latestblend"],
        feature_config={"air_temperature": ["mean"]},
        parquet_diagnostic_names=["temperature_at_screen_level"],
        cf_names=["air_temperature"],
        forecast_periods="6",
        cycletime="20170103T0000Z",
        training_length=2,
    )
    forecast, _, _ = plugin([forecast_path, truth_path])
    assert forecast.loc[forecast["time"].isna(), "wmo_id"].tolist() == ["03001"]


def test_load_for_qrf_absent_forecast_with_empty_truth(tmp_path):
    """An absent target forecast skips training even when the truth is also empty,
    whereas existing forecasts with empty truth raise."""
    forecast_path, _, _ = _create_multi_site_forecast_parquet_file(
        tmp_path, representation="percentile"
    )
    truth_path, truth_df = _create_multi_site_truth_parquet_file(tmp_path)
    truth_df.loc[
        truth_df["diagnostic"] == "temperature_at_screen_level", "diagnostic"
    ] = "other_diagnostic"
    truth_df.to_parquet(truth_path / "truth.parquet", index=False)

    def loader(experiment):
        return LoadForTrainQRF(
            experiments=[experiment],
            feature_config={"air_temperature": ["mean"]},
            parquet_diagnostic_names=["temperature_at_screen_level"],
            cf_names=["air_temperature"],
            forecast_periods="6",
            cycletime="20170103T0000Z",
            training_length=2,
        )

    with pytest.warns(UserWarning, match="The forecast parquet files are empty"):
        assert loader("absent_experiment")([forecast_path, truth_path]) == (
            None,
            None,
            None,
        )
    with pytest.raises(IOError, match="The requested filepath"):
        loader("latestblend")([forecast_path, truth_path])


def test_load_for_qrf_non_matching_later_diagnostic(tmp_path):
    """A later diagnostic with no rows at the truth sites and times raises a
    specific error, rather than reporting the diagnostic as absent."""
    forecast_path, forecast_df, _ = _create_multi_site_forecast_parquet_file(
        tmp_path, representation="percentile"
    )
    truth_path, _ = _create_multi_site_truth_parquet_file(tmp_path)
    is_wind = forecast_df["diagnostic"] == "wind_speed_at_10m"
    forecast_df.loc[is_wind, "time"] += pd.Timedelta(days=365)
    forecast_df.to_parquet(forecast_path / "forecast.parquet", index=False)

    plugin = LoadForTrainQRF(
        experiments=["latestblend", "recentblend"],
        feature_config={"air_temperature": ["mean"], "wind_speed": ["mean"]},
        parquet_diagnostic_names=["temperature_at_screen_level", "wind_speed_at_10m"],
        cf_names=["air_temperature", "wind_speed"],
        forecast_periods="6",
        cycletime="20170103T0000Z",
        training_length=2,
    )
    with pytest.raises(
        ValueError, match="No rows of the parquet diagnostic wind_speed"
    ):
        plugin([forecast_path, truth_path])


@pytest.mark.parametrize("site_keys", [["wmo_id"], ["wmo_id", "latitude"]])
def test_load_prefilters_target_using_normalised_truth_keys(
    tmp_path, monkeypatch, site_keys
):
    forecast_path, source, _ = _create_multi_site_forecast_parquet_file(
        tmp_path, "percentile"
    )
    truth_path, truth = _create_multi_site_truth_parquet_file(tmp_path)
    target = source.loc[source["diagnostic"] == "temperature_at_screen_level"].copy()
    target.loc[0, "wmo_id"] = " 03001 "
    later = target.copy()
    for column in ("forecast_reference_time", "time"):
        later[column] -= pd.Timedelta(days=1)
    if "latitude" in site_keys:
        # Float site keys are checked during exact matching, not at read time.
        target.loc[1, "wmo_id"] = "03001"
    pd.concat([target, later]).to_parquet(
        forecast_path / "forecast.parquet", index=False
    )
    valid = truth.loc[
        (truth["diagnostic"] == "temperature_at_screen_level")
        & (truth["wmo_id"] == "03001")
    ].copy()
    valid["wmo_id"] = "03001  "
    invalid = valid.assign(wmo_id="03002", ob_value=np.nan)
    pd.concat([valid, valid, invalid]).to_parquet(
        truth_path / "truth.parquet", index=False
    )
    loader = LoadForTrainQRF(
        feature_config={"air_temperature": ["mean"]},
        parquet_diagnostic_names=["temperature_at_screen_level"],
        cf_names=["air_temperature"],
        forecast_periods="6",
        cycletime="20170103T0000Z",
        training_length=2,
        experiments=["latestblend"],
        unique_site_id_keys=site_keys,
    )

    forecast, truth, _ = loader([forecast_path, truth_path])

    means = [281.0, 272.0] if "latitude" in site_keys else [281.0]
    assert forecast["wmo_id"].tolist() == ["03001"] * len(means)
    assert forecast["time"].tolist() == (
        pd.to_datetime(valid["time"], utc=True).tolist() * len(means)
    )
    assert forecast["air_temperature_mean"].tolist() == means
    assert truth["wmo_id"].tolist() == ["03001", "03001", "03002"]

    monkeypatch.setattr(loader, "_observation_filter", lambda *_: None)
    unfiltered, unfiltered_truth, _ = loader([forecast_path, truth_path])
    prepare = PrepareAndTrainQRF(
        {"air_temperature": ["mean"]}, "air_temperature", unique_site_id_keys=site_keys
    )
    expected = prepare.filter_bad_sites(unfiltered, unfiltered_truth)
    actual = prepare.filter_bad_sites(forecast, truth)
    for result, baseline in zip(actual, expected):
        pd.testing.assert_frame_equal(
            result.reset_index(drop=True), baseline.reset_index(drop=True)
        )


@pytest.mark.parametrize("representation", ["percentile", "realization"])
def test_load_reduces_independent_members_and_duplicates(tmp_path, representation):
    """Members and duplicates in one diagnostic cannot reweight another diagnostic."""
    forecast_path, source, _ = _create_multi_percentile_forecast_parquet_file(
        tmp_path, representation
    )
    truth_path, _ = _create_multi_percentile_truth_parquet_file(tmp_path)
    target = source.loc[source["diagnostic"] == "temperature_at_screen_level"].copy()
    wind = source.loc[source["diagnostic"] == "wind_speed_at_10m"].iloc[:3].copy()
    wind[representation] = [25, 50, 75] if representation == "percentile" else [0, 2, 9]
    deterministic = source.loc[source["diagnostic"] == "wind_direction_at_10m"].copy()
    deterministic[representation] = np.nan
    duplicate = target.iloc[[0]].copy()
    duplicate["forecast"] = 999.0
    pd.concat([target, wind, deterministic, duplicate], ignore_index=True).to_parquet(
        forecast_path / "forecast.parquet", index=False
    )
    loader = LoadForTrainQRF(
        feature_config={
            "air_temperature": ["mean", "std", "members_above_273"],
            "wind_speed": ["mean"],
            "wind_from_direction": ["static"],
        },
        parquet_diagnostic_names=[
            "temperature_at_screen_level",
            "wind_speed_at_10m",
            "wind_direction_at_10m",
        ],
        cf_names=["air_temperature", "wind_speed", "wind_from_direction"],
        forecast_periods="6",
        cycletime="20170103T0000Z",
        training_length=2,
        experiments=["latestblend", "recentblend", "recentblend"],
    )
    duplicate_warning = "duplicate forecast/member keys"
    with pytest.warns(UserWarning, match=duplicate_warning) as warnings:
        forecast, _, _ = loader([forecast_path, truth_path])
    duplicate_count = sum(
        issubclass(warning.category, UserWarning)
        and duplicate_warning in str(warning.message)
        for warning in warnings
    )
    assert duplicate_count == 2
    assert len(forecast) == 1
    np.testing.assert_allclose(
        forecast[
            [
                "air_temperature_mean",
                "air_temperature_std",
                "air_temperature_members_above_273",
                "wind_speed_mean",
                "wind_from_direction",
            ]
        ],
        [[275.6, np.std([272, 274, 275, 277, 280], ddof=1), 4, 9, 90]],
    )
    assert not {"percentile", "realization", "air_temperature"}.intersection(
        forecast.columns
    )


@pytest.mark.parametrize(
    "column", ["forecast_reference_time", "forecast_period", "wmo_id"]
)
@pytest.mark.parametrize("invalid", ["missing", "null"])
def test_load_validates_forecast_keys_after_filtering(tmp_path, column, invalid):
    """Null cycle or lead-time rows can be excluded by normal Parquet filters."""
    forecast_path, source, _ = _create_multi_site_forecast_parquet_file(
        tmp_path, "percentile"
    )
    truth_path, _ = _create_multi_site_truth_parquet_file(tmp_path)
    if invalid == "missing":
        source = source.drop(columns=column)
    else:
        if column == "forecast_period":
            source[column] = source[column].astype("Int64")
        source.loc[0, column] = None
    source.to_parquet(forecast_path / "forecast.parquet", index=False)
    loader = LoadForTrainQRF(
        feature_config={"air_temperature": ["mean"]},
        parquet_diagnostic_names=["temperature_at_screen_level"],
        cf_names=["air_temperature"],
        forecast_periods="6",
        cycletime="20170103T0000Z",
        training_length=2,
        experiments=["latestblend"],
    )
    if column == "wmo_id":
        with pytest.raises(ValueError, match=f"Diagnostic 'air_temperature'.*{column}"):
            loader._read_parquet_files(forecast_path, truth_path)
    else:
        forecast, truth = loader._read_parquet_files(forecast_path, truth_path)
        if invalid == "missing":
            assert forecast is truth is None
        else:
            assert forecast["wmo_id"].tolist() == SITE_ID[1:]


def test_load_then_train_transforms_before_reduction(tmp_path, monkeypatch):
    """Loading and training compose without repeating the forecast transformation."""
    forecast_path, _, _ = _create_multi_percentile_forecast_parquet_file(
        tmp_path, "percentile"
    )
    truth_path, _ = _create_multi_percentile_truth_parquet_file(tmp_path)
    config = {"air_temperature": ["mean", "std", "members_above_273"]}
    forecast, truth, cubes = LoadForTrainQRF(
        feature_config=config,
        parquet_diagnostic_names=["temperature_at_screen_level"],
        cf_names=["air_temperature"],
        forecast_periods="6",
        cycletime="20170103T0000Z",
        training_length=2,
        experiments=["latestblend"],
        transformation="log",
        pre_transform_addition=1,
    )([forecast_path, truth_path])
    fit = Mock()
    monkeypatch.setattr(TrainQuantileRegressionRandomForests, "fit_qrf", fit)
    PrepareAndTrainQRF(
        config, "air_temperature", transformation="log", pre_transform_addition=1
    )(forecast, truth, cubes)
    values = np.log(np.array([272, 274, 275, 277, 280], dtype=np.float32) + 1)
    np.testing.assert_allclose(
        fit.call_args.args[0],
        [[values.mean(), values.std(ddof=1), 4]],
        rtol=1e-5,
    )
    np.testing.assert_allclose(fit.call_args.args[1], [np.log(277)])

    from improver.cli.train_quantile_regression_random_forest import process

    fit.reset_mock()
    process(
        forecast_path,
        truth_path,
        feature_config=config,
        parquet_diagnostic_names=["temperature_at_screen_level"],
        cf_names=["air_temperature"],
        forecast_periods="6",
        cycletime="20170103T0000Z",
        training_length=2,
        experiments=["latestblend"],
        transformation="log",
        pre_transform_addition=1,
    )
    np.testing.assert_allclose(
        fit.call_args.args[0],
        [[values.mean(), values.std(ddof=1), 4]],
        rtol=1e-5,
    )
    np.testing.assert_allclose(fit.call_args.args[1], [np.log(277)])


def test_load_for_qrf_ignores_initial_deterministic_file_for_schema_detection(
    tmp_path,
):
    """Test that schema detection skips deterministic parquet files and finds the
    later percentile file.

    The first candidate parquet file in the directory intentionally has no
    percentile/realization coordinate, representing a deterministic diagnostic such
    as wind direction. The real forecast file is written later in the directory and
    does contain the ensemble representation field; the loader should keep scanning
    until it finds a valid representation file rather than assuming the first file
    is representative.
    """
    forecast_path, base_expected_forecast_df, _ = (
        _create_multi_site_forecast_parquet_file(tmp_path, representation="percentile")
    )
    truth_path, expected_truth_df = _create_multi_site_truth_parquet_file(tmp_path)

    deterministic_df = base_expected_forecast_df[
        base_expected_forecast_df["diagnostic"] == "wind_direction_at_10m"
    ].copy()
    deterministic_df = deterministic_df.drop(columns=["percentile"], errors="ignore")
    deterministic_df.to_parquet(
        forecast_path / "a_deterministic_wind_direction.parquet",
        index=False,
        engine="pyarrow",
    )

    feature_config = {
        "air_temperature": ["mean", "std", "altitude"],
        "wind_speed": ["mean", "std"],
    }
    plugin = LoadForTrainQRF(
        experiments=["latestblend", "recentblend"],
        feature_config=feature_config,
        parquet_diagnostic_names=[
            "temperature_at_screen_level",
            "wind_speed_at_10m",
        ],
        cf_names=["air_temperature", "wind_speed"],
        forecast_periods="6:18:6",
        cycletime="20170103T0000Z",
        training_length=2,
        unique_site_id_keys=["wmo_id"],
    )

    expected_forecast_df = amend_expected_forecast_df(
        base_expected_forecast_df.copy(),
        "6:18:6",
        ["temperature_at_screen_level", "wind_speed_at_10m"],
        ["air_temperature", "wind_speed"],
        "percentile",
        ["wmo_id"],
        feature_config,
    )
    expected_truth_df = amend_expected_truth_df(
        expected_truth_df, "temperature_at_screen_level", ["wmo_id"]
    )

    forecast_df, truth_df, _ = plugin([forecast_path, truth_path])

    pd.testing.assert_frame_equal(
        forecast_df,
        expected_forecast_df,
        check_dtype=True,
        check_datetimelike_compat=True,
    )
    pd.testing.assert_frame_equal(
        truth_df,
        expected_truth_df,
        check_dtype=True,
        check_datetimelike_compat=True,
    )


def test_load_for_qrf_with_mixed_whitespace_padding_in_forecast_inputs(tmp_path):
    """Test that dynamic forecast diagnostics merge when site IDs have
    different whitespace padding across inputs."""

    forecast_path, base_expected_forecast_df, _ = (
        _create_multi_site_forecast_parquet_file(tmp_path, representation="percentile")
    )
    truth_path, expected_truth_df = _create_multi_site_truth_parquet_file(tmp_path)

    padded_forecast_df = base_expected_forecast_df.copy()
    wind_mask = padded_forecast_df["diagnostic"] == "wind_speed_at_10m"
    wind_site_ids = padded_forecast_df.loc[wind_mask, "wmo_id"].astype(str)
    padded_forecast_df.loc[wind_mask, "wmo_id"] = [
        f"{site_id}{' ' * (index % 3 + 1)}"
        for index, site_id in enumerate(wind_site_ids)
    ]
    padded_forecast_df.to_parquet(
        forecast_path / "forecast.parquet", index=False, engine="pyarrow"
    )

    feature_config = {
        "air_temperature": ["mean", "std", "altitude"],
        "wind_speed": ["mean", "std"],
    }
    plugin = LoadForTrainQRF(
        experiments=["latestblend", "recentblend"],
        feature_config=feature_config,
        parquet_diagnostic_names=["temperature_at_screen_level", "wind_speed_at_10m"],
        cf_names=["air_temperature", "wind_speed"],
        forecast_periods="6:18:6",
        cycletime="20170103T0000Z",
        training_length=2,
        unique_site_id_keys="wmo_id",
    )

    forecast_df, truth_df, _ = plugin([forecast_path, truth_path])

    expected_forecast_df = amend_expected_forecast_df(
        base_expected_forecast_df.copy(),
        "6:18:6",
        ["temperature_at_screen_level", "wind_speed_at_10m"],
        ["air_temperature", "wind_speed"],
        "percentile",
        ["wmo_id"],
        feature_config,
    )
    expected_truth_df = amend_expected_truth_df(
        expected_truth_df, "temperature_at_screen_level", ["wmo_id"]
    )
    pd.testing.assert_frame_equal(
        forecast_df,
        expected_forecast_df,
        check_dtype=True,
        check_datetimelike_compat=True,
    )
    pd.testing.assert_frame_equal(
        truth_df, expected_truth_df, check_dtype=True, check_datetimelike_compat=True
    )


@pytest.mark.parametrize("make_files", [False, True])
def test_load_for_qrf_no_paths(tmp_path, make_files):
    """Test the LoadForTrainQRF plugin when the no valid file paths are provided.
    Either the paths do not exist, or the paths exist but the directories are empty."""
    feature_config = {"air_temperature": ["mean", "std", "altitude"]}

    file_paths = [
        tmp_path / "partition" / "forecast_table/",
        tmp_path / "partition" / "truth_table/",
    ]
    if make_files:
        for file_path in file_paths:
            (tmp_path / file_path).mkdir(parents=True, exist_ok=True)

    plugin = LoadForTrainQRF(
        experiments=["latestblend"],
        feature_config=feature_config,
        parquet_diagnostic_names=["temperature_at_screen_level"],
        cf_names=["air_temperature"],
        forecast_periods="6:12:6",
        cycletime="20170102T0000Z",
        training_length=2,
    )
    if make_files:
        msg = "Both forecast and truth parquet files must be provided."
    else:
        msg = "No parquet files have been provided."

    with pytest.warns(UserWarning, match=msg):
        result = plugin(file_paths)
    # Expecting None since no valid paths are provided
    assert result == (None, None, None)


@pytest.mark.parametrize(
    "forecast_creation,truth_creation,cycletime,forecast_periods",
    [
        (
            _create_multi_site_forecast_parquet_file,
            _create_multi_site_truth_parquet_file,
            "20200102T0000Z",
            "6:12:6",
        ),
        (
            _create_multi_site_forecast_parquet_file,
            _create_multi_site_truth_parquet_file,
            "20170102T0000Z",
            "30:36:6",
        ),
    ],
)
def test_load_for_qrf_mismatches(
    tmp_path,
    forecast_creation,
    truth_creation,
    cycletime,
    forecast_periods,
):
    """Test the LoadForTrainQRF plugin when the cycletime or forecast_periods
    requested are not present in the provided files."""
    feature_config = {"air_temperature": ["mean", "std", "altitude"]}
    representation = "percentile"

    forecast_path, expected_forecast_df, _ = forecast_creation(tmp_path, representation)
    expected_forecast_df = amend_expected_forecast_df(
        expected_forecast_df,
        forecast_periods,
        ["temperature_at_screen_level"],
        ["air_temperature"],
        "percentile",
        "wmo_id",
    )

    truth_path, expected_truth_df = truth_creation(tmp_path)
    expected_truth_df = amend_expected_truth_df(
        expected_truth_df, "temperature_at_screen_level"
    )

    file_paths = [forecast_path, truth_path]

    plugin = LoadForTrainQRF(
        experiments=["latestblend"],
        feature_config=feature_config,
        parquet_diagnostic_names=["temperature_at_screen_level"],
        cf_names=["air_temperature"],
        forecast_periods=forecast_periods,
        cycletime=cycletime,
        training_length=2,
    )
    with pytest.warns(
        UserWarning, match="The forecast parquet files are empty after filtering."
    ):
        forecast_df, _, _ = plugin(file_paths)
    # Expecting an empty DataFrame since the cycletime or forecast_periods
    # requested are not present in the provided file.
    assert forecast_df is None


@pytest.mark.parametrize(
    "exception,forecast_creation,truth_creation,forecast_periods,representation",
    [
        (
            "non_matching_truth",
            _create_multi_site_forecast_parquet_file,
            _create_multi_site_truth_parquet_file_alt,
            "6:18:6",
            "percentile",
        ),
        (
            "non_overlapping_truth_time",
            _create_multi_site_forecast_parquet_file,
            _create_multi_site_truth_parquet_file,
            "6:18:6",
            "percentile",
        ),
        (
            "missing_static_feature",
            _create_multi_site_forecast_parquet_file,
            _create_multi_site_truth_parquet_file,
            "6:18:6",
            "percentile",
        ),
        (
            "missing_dynamic_feature",
            _create_multi_site_forecast_parquet_file,
            _create_multi_site_truth_parquet_file,
            "6:18:6",
            "percentile",
        ),
        (
            "incorrect_dynamic_feature_experiment",
            _create_multi_site_forecast_parquet_file,
            _create_multi_site_truth_parquet_file,
            "6:18:6",
            "percentile",
        ),
        (
            "mismatching_lists",
            _create_multi_site_forecast_parquet_file,
            _create_multi_site_truth_parquet_file,
            "6:18:6",
            "percentile",
        ),
        (
            "no_percentile_realization",
            _create_multi_site_forecast_parquet_file,
            _create_multi_site_truth_parquet_file,
            "6:18:6",
            "kittens",
        ),
        (
            "alternative_forecast_period",
            _create_multi_site_forecast_parquet_file,
            _create_multi_site_truth_parquet_file,
            "6,12",
            "percentile",
        ),
        (
            "forecast_period_range_too_few_parts",
            _create_multi_site_forecast_parquet_file,
            _create_multi_site_truth_parquet_file,
            "1:2",
            "percentile",
        ),
        (
            "forecast_period_range_too_many_parts",
            _create_multi_site_forecast_parquet_file,
            _create_multi_site_truth_parquet_file,
            "1:2:3:4",
            "percentile",
        ),
        (
            "no_quantile_forest_package",
            _create_multi_site_forecast_parquet_file,
            _create_multi_site_truth_parquet_file,
            "6:18:6",
            "percentile",
        ),
    ],
)
def test_unexpected_loading(
    tmp_path,
    exception,
    forecast_creation,
    truth_creation,
    forecast_periods,
    representation,
):
    """Test LoadForTrainQRF plugin behaviour in atypical situations."""
    feature_config = {"air_temperature": ["mean", "std", "altitude"]}

    forecast_path, _, _ = forecast_creation(tmp_path, representation)
    truth_path, truth_source = truth_creation(tmp_path)
    if exception == "non_overlapping_truth_time":
        truth_source["time"] += pd.Timedelta(days=365)
        truth_source.to_parquet(truth_path / "truth.parquet", index=False)
    file_paths = [forecast_path, truth_path]

    experiments = ["latestblend"]
    parquet_diagnostic_names = ["temperature_at_screen_level"]
    cf_names = ["air_temperature"]

    if exception == "incorrect_dynamic_feature_experiment":
        parquet_diagnostic_names.append("wind_speed_at_10m")
        cf_names.append("wind_speed")
        experiments.append("latestblend")

    if exception == "mismatching_lists":
        parquet_diagnostic_names.append("wind_speed_at_10m")
        cf_names.append("wind_speed")
        # Intentionally not appending to experiments to create a mismatch
        with pytest.raises(ValueError, match="The length of the"):
            LoadForTrainQRF(
                experiments=experiments,
                feature_config=feature_config,
                parquet_diagnostic_names=parquet_diagnostic_names,
                cf_names=cf_names,
                forecast_periods=forecast_periods,
                cycletime="20170103T0000Z",
                training_length=2,
            )
        return

    def create_plugin():
        return LoadForTrainQRF(
            experiments=experiments,
            feature_config=feature_config,
            parquet_diagnostic_names=parquet_diagnostic_names,
            cf_names=cf_names,
            forecast_periods=forecast_periods,
            cycletime="20170103T0000Z",
            training_length=2,
        )

    # Invalid forecast periods are rejected when the plugin is created.
    invalid_periods_messages = {
        "alternative_forecast_period": "The forecast_periods argument",
        "forecast_period_range_too_few_parts": "exactly 3 parts",
        "forecast_period_range_too_many_parts": "exactly 3 parts",
    }
    if exception in invalid_periods_messages:
        with pytest.raises(ValueError, match=invalid_periods_messages[exception]):
            create_plugin()
        return

    plugin = create_plugin()

    if exception == "non_matching_truth":
        with pytest.raises(IOError, match="The requested filepath"):
            plugin(file_paths)
    elif exception == "non_overlapping_truth_time":
        with pytest.warns(UserWarning, match="matching the truth data"):
            assert plugin(file_paths) == (None, None, None)
    elif exception == "missing_static_feature":
        feature_config = {
            "wind_speed": ["mean", "std"],
            "distance_to_water": ["static"],
        }
        plugin.features = QRFFeatures.from_dict(feature_config)
        with pytest.raises(ValueError, match="The features requested in the"):
            plugin.process(file_paths=file_paths)
    elif exception == "missing_dynamic_feature":
        feature_config = {
            "wind_speed": ["mean", "std"],
            "air_temperature": ["mean", "std"],
        }
        plugin.features = QRFFeatures.from_dict(feature_config)
        with pytest.raises(ValueError, match="The features requested in the"):
            plugin.process(file_paths=file_paths)
    elif exception == "incorrect_dynamic_feature_experiment":
        feature_config = {
            "wind_speed": ["mean", "std"],
            "air_temperature": ["mean", "std", "altitude"],
        }
        plugin.features = QRFFeatures.from_dict(feature_config)
        with pytest.raises(ValueError, match="The requested parquet diagnostic"):
            plugin(file_paths)
    elif exception == "no_percentile_realization":
        with pytest.raises(
            ValueError, match="contain neither 'percentile' nor 'realization' fields"
        ):
            plugin(file_paths)
    elif exception == "no_quantile_forest_package":
        plugin.quantile_forest_installed = False
        result = plugin(file_paths)
        assert result == (None, None, None)
    else:
        raise ValueError(f"Unknown exception type: {exception}")


@pytest.mark.parametrize("representation", ["percentile", "realization"])
@pytest.mark.parametrize("include_dynamic", [True, False])
@pytest.mark.parametrize("include_static", [True, False])
@pytest.mark.parametrize("include_noncube_static", [True, False])
@pytest.mark.parametrize("remove_target", [True, False])
@pytest.mark.parametrize("include_nans", [True, False])
@pytest.mark.parametrize("include_site_id_nans", [True, False])
@pytest.mark.parametrize("add_kwargs", [True, False])
@pytest.mark.parametrize(
    "site_id", ["wmo_id", "station_id", ["wmo_id"], ["latitude", "longitude"]]
)
@pytest.mark.parametrize(
    "forecast_creation,truth_creation,forecast_periods",
    [
        (
            _create_multi_site_forecast_parquet_file,
            _create_multi_site_truth_parquet_file,
            "6:18:6",
        ),
        (
            _create_multi_percentile_forecast_parquet_file,
            _create_multi_percentile_truth_parquet_file,
            "6:18:6",
        ),
        (
            _create_multi_forecast_period_forecast_parquet_file,
            _create_multi_forecast_period_truth_parquet_file,
            "6:18:6",
        ),
        (
            _create_multi_forecast_period_forecast_parquet_file,
            _create_multi_forecast_period_truth_parquet_file,
            "6",
        ),
    ],
)
def test_prepare_and_train_qrf(
    tmp_path,
    representation,
    include_dynamic,
    include_static,
    include_noncube_static,
    remove_target,
    include_nans,
    include_site_id_nans,
    add_kwargs,
    site_id,
    forecast_creation,
    truth_creation,
    forecast_periods,
):
    """Test the PrepareAndTrainQRF plugin."""
    feature_config = {"air_temperature": ["mean", "std", "altitude"]}
    n_estimators = 2
    max_depth = 5
    random_state = 46
    target_cf_name = "air_temperature"

    if isinstance(site_id, str):
        site_id = [site_id]

    _, forecast_df, site_ids = forecast_creation(tmp_path, representation)
    forecast_df = amend_expected_forecast_df(
        forecast_df,
        forecast_periods,
        ["temperature_at_screen_level"],
        ["air_temperature"],
        representation,
        site_id,
    )
    _, truth_df = truth_creation(tmp_path)

    truth_df = amend_expected_truth_df(truth_df, "temperature_at_screen_level")

    if include_dynamic:
        forecast_df["wind_speed"] = [10.0, 20.0, 15.0, 12.0, 11.0][: len(forecast_df)]
        feature_config["wind_speed"] = ["mean", "std"]

    if include_static:
        _, ancil_cube = _create_ancil_file(
            tmp_path,
            sorted(list(set(site_ids))),
        )
        feature_config["distance_to_water"] = ["static"]

    if include_noncube_static:
        forecast_df["wind_from_direction"] = [90.0, 100.0, 110.0, 120.0, 130.0][
            : len(forecast_df)
        ]
        feature_config["wind_from_direction"] = ["static"]

    if remove_target:
        feature_config.pop("air_temperature")

    if include_nans:
        # Insert a NaN will result in this row being dropped.
        truth_df.loc[0, "ob_value"] = pd.NA

    if include_site_id_nans:
        for key in site_id:
            if len(truth_df) == 1:
                truth_df.loc[0, key] = pd.NA
            else:
                truth_df.loc[1, key] = pd.NA

    if add_kwargs:
        kwargs = {"min_samples_leaf": 2}

    if feature_config == {}:
        pytest.skip("No features to train on")

    forecast_df = reduce_member_frame(
        forecast_df,
        QRFFeatures.from_dict(feature_config),
        target_cf_name,
        "log",
        1,
        site_id,
    )
    plugin_inputs = {"forecast_df": forecast_df, "truth_df": truth_df}
    if include_static:
        plugin_inputs["cube_inputs"] = iris.cube.CubeList([ancil_cube])

    # Create an instance of PrepareAndTrainQRF with the required parameters
    plugin = PrepareAndTrainQRF(
        feature_config=feature_config,
        target_cf_name=target_cf_name,
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        transformation="log",
        pre_transform_addition=1,
        unique_site_id_keys=site_id,
        **(kwargs if add_kwargs else {}),
    )

    truth_subset_df = truth_df.dropna(subset=["ob_value"] + site_id)
    merged_df = pd.merge(
        forecast_df, truth_subset_df, on=[*site_id, "time"], how="inner"
    )
    if merged_df.empty:
        with pytest.raises(ValueError, match="Empty truth DataFrame"):
            plugin(**plugin_inputs)
        return
    qrf_model, transformation, pre_transform_addition = plugin(**plugin_inputs)

    assert qrf_model.n_estimators == n_estimators
    assert qrf_model.max_depth == max_depth
    assert qrf_model.random_state == random_state
    assert transformation == "log"
    assert pre_transform_addition == 1

    current_forecast = [5.64, 3, 55]

    if remove_target:
        current_forecast = []

    if include_dynamic:
        current_forecast.extend([7, 1])

    if include_noncube_static:
        current_forecast.append(100)

    if include_static:
        current_forecast.append(2.5)

    result = qrf_model.predict(
        np.expand_dims(np.array(current_forecast), 0), quantiles=[0.5]
    )
    expected = 5.6
    np.testing.assert_almost_equal(result, expected, decimal=1)


@pytest.mark.parametrize("include_nans", [True, False])
@pytest.mark.parametrize("include_latlon_nans", [True, False])
@pytest.mark.parametrize("site_id", [["wmo_id"], ["latitude", "longitude"]])
@pytest.mark.parametrize(
    "forecast_creation,truth_creation",
    [
        (
            _create_multi_site_forecast_parquet_file,
            _create_multi_site_truth_parquet_file,
        ),
        (
            _create_multi_percentile_forecast_parquet_file,
            _create_multi_percentile_truth_parquet_file,
        ),
        (
            _create_multi_forecast_period_forecast_parquet_file,
            _create_multi_forecast_period_truth_parquet_file,
        ),
    ],
)
def test_filter_bad_sites(
    tmp_path,
    include_nans,
    include_latlon_nans,
    site_id,
    forecast_creation,
    truth_creation,
):
    """Check that the filtering of bad sites results in rows with observed values of
    NaN or NaNs in the site_id e.g. ['wmo_id'] or ['latitude', 'longitude'] being
    filtered out of both the truth and forecast DataFrames."""
    feature_config = {"air_temperature": ["mean", "std", "altitude"]}
    n_estimators = 2
    max_depth = 5
    random_state = 46
    target_cf_name = "air_temperature"
    forecast_periods = "6:18:6"
    representation = "percentile"

    _, forecast_df, _ = forecast_creation(tmp_path, representation)
    forecast_df = amend_expected_forecast_df(
        forecast_df,
        forecast_periods,
        ["temperature_at_screen_level"],
        ["air_temperature"],
        representation,
        site_id,
    )
    _, truth_df = truth_creation(tmp_path)

    truth_df = amend_expected_truth_df(truth_df, "temperature_at_screen_level")

    if include_nans:
        # Insert a NaN will result in this row being dropped.
        truth_df.loc[0, "ob_value"] = pd.NA

    if include_latlon_nans:
        # As latitude is not a feature, this NaN should be ignored.
        if len(truth_df) == 1:
            truth_df.loc[0, "latitude"] = pd.NA
        else:
            truth_df.loc[1, "latitude"] = pd.NA

    # Create an instance of PrepareAndTrainQRF with the required parameters
    plugin = PrepareAndTrainQRF(
        feature_config=feature_config,
        target_cf_name=target_cf_name,
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        transformation="log",
        pre_transform_addition=1,
        unique_site_id_keys=site_id,
    )
    if include_nans and truth_df["ob_value"].isna().all():
        with pytest.raises(ValueError, match="Empty truth DataFrame"):
            plugin.filter_bad_sites(forecast_df.copy(), truth_df.copy())
        return
    elif (
        include_latlon_nans
        and truth_df["latitude"].isna().all()
        and site_id
        == [
            "latitude",
            "longitude",
        ]
    ):
        with pytest.raises(ValueError, match="Empty truth DataFrame"):
            plugin.filter_bad_sites(forecast_df.copy(), truth_df.copy())
        return
    result_forecast_df, result_truth_df = plugin.filter_bad_sites(
        forecast_df.copy(),
        truth_df.copy(),
    )

    expected_truth_len = len(truth_df)
    expected_forecast_len = len(forecast_df)
    if include_nans:
        expected_truth_len -= 1
        expected_forecast_len -= 1
    if include_latlon_nans and "latitude" in site_id:
        expected_truth_len -= 1
        expected_forecast_len -= 1

    assert len(result_truth_df) == expected_truth_len
    assert len(result_forecast_df) == expected_forecast_len


def test_unexpected_preparation(
    tmp_path,
):
    """Test the PrepareAndTrainQRF plugin for atypical situations."""
    feature_config = {"air_temperature": ["mean", "std", "altitude"]}
    n_estimators = 2
    max_depth = 5
    random_state = 46
    target_cf_name = "air_temperature"

    _, forecast_df, _ = _create_multi_site_forecast_parquet_file(tmp_path)
    _, truth_df = _create_multi_site_truth_parquet_file(tmp_path)

    truth_df["time"] = pd.Series(
        [pd.Timestamp("2020-01-01 00:00:00", tz="utc")] * len(truth_df),
        index=truth_df.index,
    ).astype("datetime64[s, UTC]")

    plugin = PrepareAndTrainQRF(
        feature_config=feature_config,
        target_cf_name=target_cf_name,
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    with pytest.warns(
        UserWarning, match="No matching times between the forecast and truth data."
    ):
        result = plugin(forecast_df, truth_df)
    assert result == (None, None, None)


def test_quantile_forest_not_installed(monkeypatch):
    """Test that a warning is raised if the quantile_forest package is not installed."""
    feature_config = {"air_temperature": ["mean", "std", "altitude"]}
    parquet_diagnostic_names = ["temperature_at_screen_level"]
    cf_names = ["air_temperature"]
    forecast_periods = "6:18:6"
    cycletime = "20200101T0000Z"
    training_length = 7
    experiments = ["latestblend"]

    monkeypatch.setattr(
        "improver.calibration.load_and_train_quantile_regression_random_forest.quantile_forest_package_available",
        lambda: False,
    )

    plugin = LoadForTrainQRF(
        feature_config=feature_config,
        parquet_diagnostic_names=parquet_diagnostic_names,
        cf_names=cf_names,
        forecast_periods=forecast_periods,
        cycletime=cycletime,
        training_length=training_length,
        experiments=experiments,
    )

    msg = "The quantile-forest package is not installed. Skipping training of Quantile Regression Random Forests."
    with pytest.warns(UserWarning, match=msg):
        result = plugin([])
    assert result == (None, None, None)
    assert plugin.quantile_forest_installed is False
