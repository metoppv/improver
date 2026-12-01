# (C) Crown Copyright, Met Office. All rights reserved.
#
# This file is part of 'IMPROVER' and is released under the BSD 3-Clause license.
# See LICENSE in the root of the repository for full licensing details.
"""Plugins to perform quantile regression using random forests."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from improver import BasePlugin, PostProcessingPlugin
from improver.calibration.dataframe_utilities import quantile_check
from improver.constants import DAYS_IN_YEAR, HOURS_IN_DAY

try:
    from quantile_forest import RandomForestQuantileRegressor
except ModuleNotFoundError:
    # Define empty class to avoid type hint errors.
    class RandomForestQuantileRegressor:
        pass


class SimpleAggregation(StrEnum):
    """Aggregations over the ensemble. The value is the pandas groupby method."""

    MEAN = "mean"
    STD = "std"
    MIN = "min"
    MAX = "max"

    def apply(self, grouped, **_) -> pd.Series:
        result = grouped.transform(self.value)
        # The std of identical values is NaN, which is treated as zero.
        return result.fillna(0) if self is SimpleAggregation.STD else result


@dataclass(frozen=True)
class Percentile:
    """The given percentile (0 to 100) over the ensemble."""

    percentile: float

    def __post_init__(self):
        if not 0 <= self.percentile <= 100:
            raise ValueError("Percentile must be between 0 and 100.")

    def __str__(self) -> str:
        return f"percentile_{self.percentile:g}"

    def apply(self, grouped, **_) -> pd.Series:
        dtype = grouped.obj.dtype
        return grouped.transform(lambda x: x.quantile(self.percentile / 100)).astype(
            dtype
        )


@dataclass(frozen=True)
class MembersBelow:
    """Count of members below the threshold."""

    threshold: float

    def __str__(self) -> str:
        return f"members_below_{self.threshold:g}"

    def _count(self, x: pd.Series, threshold: float) -> int:
        return (x < threshold).sum()

    def apply(self, grouped, threshold_transform: Callable = float) -> pd.Series:
        """threshold_transform converts the threshold into the data's space."""
        threshold = threshold_transform(self.threshold)
        dtype = grouped.obj.dtype
        return grouped.transform(lambda x: self._count(x, threshold)).astype(dtype)


@dataclass(frozen=True)
class MembersAbove(MembersBelow):
    """Count of members above the threshold."""

    def __str__(self) -> str:
        return f"members_above_{self.threshold:g}"

    def _count(self, x: pd.Series, threshold: float) -> int:
        return (x > threshold).sum()


Aggregation = SimpleAggregation | Percentile | MembersBelow | MembersAbove


def parse_aggregation(name: str) -> Aggregation:
    """Convert a feature name such as "mean" or "members_below_10000"."""
    if name in list(SimpleAggregation):
        return SimpleAggregation(name)
    match = re.fullmatch(r"(percentile|members_below|members_above)_(.+)", name)
    if match:
        kind, value = match.groups()
        cls = {
            "percentile": Percentile,
            "members_below": MembersBelow,
            "members_above": MembersAbove,
        }[kind]
        try:
            return cls(float(value))
        except ValueError:
            pass
    raise ValueError(f"Unsupported aggregation '{name}'.")


class TimeFeature(StrEnum):
    """Features computed from the validity time."""

    DAY_OF_YEAR = "day_of_year"
    DAY_OF_YEAR_SIN = "day_of_year_sin"
    DAY_OF_YEAR_COS = "day_of_year_cos"
    HOUR_OF_DAY = "hour_of_day"
    HOUR_OF_DAY_SIN = "hour_of_day_sin"
    HOUR_OF_DAY_COS = "hour_of_day_cos"


class LocationFeature(StrEnum):
    """Features describing the site location."""

    ALTITUDE = "altitude"
    LATITUDE = "latitude"
    LONGITUDE = "longitude"


@dataclass(frozen=True)
class DiagnosticFeatures:
    """A forecast diagnostic and the aggregations computed from it, in
    configuration order (which sets the model's feature column order)."""

    name: str
    aggregations: tuple[Aggregation, ...]

    @property
    def column_names(self) -> list[str]:
        return [f"{self.name}_{a}" for a in self.aggregations]


@dataclass(frozen=True)
class QRFFeatures:
    """The features used by a quantile regression random forest.

    QRF plugins expose this parsed configuration as ``features`` alongside the
    original ``feature_config`` dictionary used by existing processing.

    Attributes:
        static_features: Variables used directly as columns, e.g. ancillaries.
        diagnostics: Diagnostics, each with its aggregations.
        time_features: Features computed from the validity time.
        location_features: Any of altitude, latitude and longitude.
    """

    static_features: tuple[str, ...] = ()
    diagnostics: tuple[DiagnosticFeatures, ...] = ()
    time_features: tuple[TimeFeature, ...] = ()
    location_features: tuple[LocationFeature, ...] = ()

    @classmethod
    def from_dict(cls, config: dict[str, list[str]]) -> "QRFFeatures":
        """Build from {variable: [feature, ...]}. Time and location features may
        be listed under any variable. Duplicates are dropped, keeping order."""
        static, diagnostics, time, location = [], [], [], []
        for variable, features in config.items():
            aggregations = []
            for feature in features:
                if feature == "static":
                    static.append(variable)
                elif feature in list(TimeFeature):
                    time.append(TimeFeature(feature))
                elif feature in list(LocationFeature):
                    location.append(LocationFeature(feature))
                else:
                    aggregations.append(parse_aggregation(feature))
            if aggregations:
                aggregations = tuple(dict.fromkeys(aggregations))
                diagnostics.append(DiagnosticFeatures(variable, aggregations))
        return cls(
            tuple(dict.fromkeys(static)),
            tuple(diagnostics),
            tuple(dict.fromkeys(time)),
            tuple(dict.fromkeys(location)),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "QRFFeatures":
        with open(path) as file:
            return cls.from_dict(json.load(file))

    @property
    def diagnostic_names(self) -> tuple[str, ...]:
        """Names of diagnostics whose values are used for aggregation."""
        return tuple(d.name for d in self.diagnostics)

    @property
    def feature_column_names(self) -> list[str]:
        """Feature columns ordered diagnostics, location, time, static. This can
        differ from the original dictionary order, which sets the model's column
        order."""
        names = [n for d in self.diagnostics for n in d.column_names]
        return [
            *names,
            *map(str, self.location_features),
            *map(str, self.time_features),
            *self.static_features,
        ]


def quantile_forest_package_available():
    """Return True if quantile_forest package is available, False otherwise."""
    try:
        from quantile_forest import RandomForestQuantileRegressor  # noqa F401
    except ModuleNotFoundError:
        return False
    return True


def prep_feature(
    df: pd.DataFrame,
    variable_name: str,
    feature_name: str,
    transformation: Optional[str] = None,
    pre_transform_addition: np.float32 = 0,
    unique_site_id_keys: Union[list[str], str] = "wmo_id",
) -> pd.DataFrame:
    """Prepare features that require computation from the input DataFrame.

    Options available are mean, standard deviation, min, max, percentiles and a
    members above and a members below count of the input feature, the day of year,
    sine of day of year, cosine of day of year, hour of day, sine of hour of day
    and cosine of hour of day.

    When computing the mean or standard deviation,
    these will be computed over either the percentile or realization column,
    depending upon which is available. When a percentile column is provided, the
    expectation is that these percentiles are equally spaced between 0 and 100, so that
    these percentiles can be treated as being equally likely.

    Args:
        df: Input DataFrame.
        variable_name: Name of the variable to be used for the computation.
        feature_name: Feature to be computed. Options are "mean", "std", "min", "max",
            "percentile_<perc>" where <perc> is the required percentile between 0 and
            100, "members_below_<threshold>" where <threshold> is the threshold value
            to count the number of members below, "members_above_<threshold>" where
            <threshold> is the threshold value to count the number of members above,
            "day_of_year", "day_of_year_sin", "day_of_year_cos", "hour_of_day",
            "hour_of_day_sin" and "hour_of_day_cos".
        transformation: Transformation to be applied to the data before fitting. This
            is only used when computing members_below or members_above features.
        pre_transform_addition: Value to be added before transformation. This is only
            used when computing members_below or members_above features.
        unique_site_id_keys: The names of the coordinates that uniquely identify
            each site, e.g. "wmo_id" or ["latitude", "longitude"].
    Returns:
        df: DataFrame with the computed feature added.
    Raises:
        ValueError: If all computed values for the feature are NaN.
    """
    # TODO - diagnostic aggregations
    if (
        feature_name in ["mean", "std", "min", "max"]
        or feature_name.startswith("percentile_")
        or feature_name.startswith("members_below")
        or feature_name.startswith("members_above")
    ):
        if isinstance(unique_site_id_keys, str):
            unique_site_id_keys = [unique_site_id_keys]
        representation_name = [
            n for n in ["percentile", "realization"] if n in df.columns
        ][0]
        groupby_cols = [
            "forecast_reference_time",
            "forecast_period",
            *unique_site_id_keys,
        ]
        if representation_name == "percentile":
            quantile_check(df)

        # For a subset of the input DataFrame compute the mean or standard deviation
        # over the representation column, grouped by the groupby columns.
        subset_col = f"{variable_name}_{feature_name}"
        if feature_name in ["min", "max", "mean", "std"]:
            df[subset_col] = df.groupby(groupby_cols)[variable_name].transform(
                feature_name
            )
        elif feature_name.startswith("members_below"):
            threshold = float(feature_name.split("_")[2])
            if transformation is not None:
                threshold = apply_transformation(
                    threshold, transformation, pre_transform_addition
                )
            orig_dtype = df[variable_name].dtype
            df[subset_col] = (
                df.groupby(groupby_cols)[variable_name]
                .transform(lambda x: (x < threshold).sum())
                .astype(orig_dtype)
            )
        elif feature_name.startswith("members_above"):
            threshold = float(feature_name.split("_")[2])
            if transformation is not None:
                threshold = apply_transformation(
                    threshold, transformation, pre_transform_addition
                )
            orig_dtype = df[variable_name].dtype
            df[subset_col] = (
                df.groupby(groupby_cols)[variable_name]
                .transform(lambda x: (x > threshold).sum())
                .astype(orig_dtype)
            )
        elif feature_name.startswith("percentile_"):
            perc = float(feature_name.split("_")[1])
            orig_dtype = df[variable_name].dtype
            df[subset_col] = (
                df.groupby(groupby_cols)[variable_name]
                .transform(lambda x: x.quantile(perc / 100.0))
                .astype(orig_dtype)
            )

        if feature_name == "std":
            # If all values are identical for a group, std will be NaN.
            # Replace these NaNs with 0.
            df[subset_col] = df[subset_col].fillna(value=0)

        if df[subset_col].isnull().all():
            msg = (
                f"All computed values for feature '{feature_name}' "
                f"and variable '{variable_name}' are NaN."
            )
            raise ValueError(msg)

    # TODO - time aggregations
    elif feature_name in ["day_of_year", "day_of_year_sin", "day_of_year_cos"]:
        # For a large DataFrame, the strftime("%j") computation can take a noticeable
        # amount of time, so this computation is done once for each unique time.
        unique_times = df["time"].drop_duplicates()
        doy_values = np.array(unique_times.dt.strftime("%j"), np.int32)
        doy_map = pd.Series(doy_values, index=unique_times.values)
        day_of_year = df["time"].map(doy_map)

        if feature_name == "day_of_year":
            df[feature_name] = day_of_year
        elif feature_name == "day_of_year_sin":
            df[feature_name] = np.sin(
                2 * np.pi * day_of_year.values / (DAYS_IN_YEAR + 1)
            ).astype(np.float32)
        elif feature_name == "day_of_year_cos":
            df[feature_name] = np.cos(
                2 * np.pi * day_of_year.values / (DAYS_IN_YEAR + 1)
            ).astype(np.float32)
    # TODO - time aggregations
    elif feature_name in ["hour_of_day", "hour_of_day_sin", "hour_of_day_cos"]:
        # For hour_of_day, unlike day_of_year, the hour attribute doesn't require
        # computation, therefore there is no benefit to creating the separate DataFrame
        # and merging it back into the DataFrame.
        if df["time"].nunique() == 1:
            hour_of_day = np.int32(df["time"].iloc[0].hour)
        else:
            hour_of_day = np.array(df["time"].dt.hour, dtype=np.int32)
        if feature_name == "hour_of_day":
            feature_values = hour_of_day
        elif feature_name == "hour_of_day_sin":
            feature_values = np.sin(2 * np.pi * hour_of_day / HOURS_IN_DAY).astype(
                np.float32
            )
        elif feature_name == "hour_of_day_cos":
            feature_values = np.cos(2 * np.pi * hour_of_day / HOURS_IN_DAY).astype(
                np.float32
            )
        df[feature_name] = feature_values
    return df


def sanitise_forecast_dataframe(
    df: pd.DataFrame, feature_config: dict[str, list[str]]
) -> pd.DataFrame:
    """Sanitise the forecast DataFrame by removing columns that are no longer
    required. Following the computation of e.g. the mean or standard deviation,
    the original feature can be removed. The column over which the mean or
    standard deviation has been computed (e.g. the percentile or realization column)
    is also removed.

    Args:
        df: Input DataFrame, potentially including some computed features.
        feature_config: Feature configuration defining the features to be used for QRF.
    """
    representation_name = [n for n in ["percentile", "realization"] if n in df.columns][
        0
    ]
    collapsed_features = []
    for key, values in feature_config.items():
        collapsed_features.extend(
            [
                key
                for v in values
                if v in ["mean", "std", "min", "max"]
                or v.startswith("percentile_")
                or v.startswith("members_below")
                or v.startswith("members_above")
            ]
        )
    collapsed_features = list(set(collapsed_features))
    # Subset the dataframe by the first value of the representation column
    # and drop the representation column and any features where the original variable
    # is no longer required. This reduces the size of the DataFrame e.g. if there are
    # 3 percentiles initially, the subsetted dataframe will be 1/3 of the size.
    cols_to_drop = {representation_name, *collapsed_features}
    keep_cols = [c for c in df.columns if c not in cols_to_drop]
    df = df.loc[df[representation_name] == df[representation_name].iloc[0], keep_cols]
    return df


def _drop_nans_from_forecast_df(
    forecast_df: pd.DataFrame,
    merge_columns: list[str],
    feature_column_names: list[str],
    valid_forecast_proportion: float = 0.5,
) -> None:
    """Drops any NaNs from the forecast DataFrame. Extraneous columns are excluded
    e.g. period, so we can drop nans across all columns without removing data due
    to nans in unused columns.
    Args:
        forecast_df: Input forecast DataFrame.
        merge_columns: Columns used for merging forecast and truth DataFrames.
        feature_column_names: Names of the feature columns.
        valid_forecast_proportion: Proportion of forecast data that can be removed.
    Raises:
        ValueError: If more than the specific proportion of the forecast data has been
        removed after dropping NaNs.
    """
    forecast_df_length = len(forecast_df)
    forecast_df.dropna(inplace=True, subset=merge_columns + feature_column_names)
    if (
        forecast_df_length - len(forecast_df)
    ) / forecast_df_length > valid_forecast_proportion:
        raise ValueError(
            f"More than {valid_forecast_proportion * 100}% of the "
            "forecast data has been removed after dropping NaNs. Please check "
            "the input data and feature configuration."
        )


def prep_features_from_config(
    df: pd.DataFrame,
    feature_config: dict[str, list[str]],
    transformation: Optional[str] = None,
    pre_transform_addition: np.float32 = 0,
    unique_site_id_keys: Union[list[str], str] = "wmo_id",
) -> tuple[pd.DataFrame, list[str]]:
    """Process the feature_config to prepare the features as required and return the
    expected column names that will be used as features with the QRF.

    Args:
        df: Input DataFrame.
        feature_config: Feature configuration defining the features to be used for QRF.
        transformation: Transformation to be applied to the data before fitting. This
            is only used when computing members_below or members_above features.
        pre_transform_addition: Value to be added before transformation. This is only
            used when computing members_below or members_above features.
        unique_site_id_keys: The names of the coordinates that uniquely identify
            each site, e.g. "wmo_id" or ["latitude", "longitude"].
    Returns:
        Processed DataFrame and a list of expected column names that will be used as
        features with the QRF.
    Raises:
        ValueError: If a variable expected in the feature_config is not present in
        the DataFrame e.g. "surface temperature".
        ValueError: If a feature expected for a specific variable in the feature_config
        is not supported e.g. "interquartile_range".
    """
    if isinstance(unique_site_id_keys, str):
        unique_site_id_keys = [unique_site_id_keys]

    feature_column_names = []
    # TODO - if we don't already have the features we prepare them
    for variable_name in feature_config.keys():
        if variable_name not in df.columns:
            msg = f"Feature '{variable_name}' is not present in the forecast DataFrame."
            raise ValueError(msg)
        for feature_name in feature_config[variable_name]:
            df = prep_feature(
                df,
                variable_name,
                feature_name,
                transformation=transformation,
                pre_transform_addition=pre_transform_addition,
                unique_site_id_keys=unique_site_id_keys,
            )
            if (
                feature_name in ["mean", "std", "min", "max"]
                or feature_name.startswith("percentile_")
                or feature_name.startswith("members_below")
                or feature_name.startswith("members_above")
            ):
                feature_column_names.append(f"{variable_name}_{feature_name}")
            # TOD - don't mess with the variable names if they are there already
            elif feature_name in ["static"]:
                feature_column_names.append(variable_name)
            elif feature_name in df.columns:
                # For example, latitude, longitude, altitude, day_of_year, which
                # are not tied to a specific variable.
                feature_column_names.append(feature_name)
            else:
                msg = (
                    f"Feature '{feature_name}' for variable "
                    f"'{variable_name}' is not supported."
                )
                raise ValueError(msg)

    return df, feature_column_names


def _check_valid_transformation(transformation: str):
    """Check if the transformation is one of the supported types.
    Args:
        transformation: Transformation to be checked.
    Raises:
        ValueError: If the transformation is not one of the supported types.
    """
    if transformation not in ["log", "log10", "sqrt", "cbrt", None]:
        msg = (
            "Currently the only supported transformations are log, log10, sqrt "
            f"and cbrt. The transformation supplied was {transformation}."
        )
        raise ValueError(msg)


def apply_transformation(
    data: np.ndarray, transformation: str, pre_transform_addition: float
):
    """Apply the specified transformation to the data.
    Args:
        data: Data to be transformed.
        transformation: Transformation to be applied.
        pre_transform_addition: Value to be added before transformation.
    Returns:
        Transformed data.
    """
    if transformation:
        data = getattr(np, transformation)(data + pre_transform_addition)
    return data


class TrainQuantileRegressionRandomForests(BasePlugin):
    """Plugin to train a model using quantile regression random forests."""

    def __init__(
        self,
        target_name: str,
        feature_config: dict[str, list[str]],
        n_estimators: int,
        max_depth: Optional[int] = None,
        max_samples: Optional[float] = None,
        random_state: Optional[int] = None,
        transformation: Optional[str] = None,
        pre_transform_addition: np.float32 = 0,
        unique_site_id_keys: Union[list[str], str] = "wmo_id",
        **kwargs,
    ) -> None:
        """Initialise the plugin.

        Args:
            target_name (str):
                Name of the target variable to be calibrated e.g. 'air_temperature'.
            feature_config (dict):
                Feature configuration defining the features to be used for quantile
                regression. The configuration is a dictionary of strings, where the
                keys are the names of the columns within the dataframe. Some
                features may be used as initially provided within the dataframe,
                whilst others may be computed from the data e.g. mean, std.
                If the key is the feature itself e.g. distance to water, then the value
                should state "static". In this case, the name of feature e.g.
                'distance_to_water' is expected to be a column name in the input
                dataframe. The config will have the structure:
                "DYNAMIC_VARIABLE_CF_NAME": ["FEATURE1", "FEATURE2"] e.g.
                {
                "air_temperature": ["mean", "std", "altitude"],
                "visibility_at_screen_level": ["mean", "std"]
                "distance_to_water": ["static"],
                }
            n_estimators (int):
                Number of trees in the forest.
            max_depth (int):
                Maximum depth of the tree.
            max_samples (float):
                If an int, then it is the number of samples to draw to train
                each tree. If a float, then it is the fraction of samples to draw
                to train each tree. If None, then each tree contains the same
                total number of samples as originally provided.
            random_state (int):
                Random seed for reproducibility.
            transformation (str):
                Transformation to be applied to the data before fitting.
            pre_transform_addition (float):
                Value to be added before transformation.
            unique_site_id_keys: The names of the coordinates that uniquely identify
                each site, e.g. "wmo_id" or ["latitude", "longitude"].
            kwargs:
                Additional keyword arguments for the quantile regression model.
        """

        self.target_name = target_name
        self.feature_config = feature_config
        self.features = QRFFeatures.from_dict(feature_config)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_samples = max_samples
        self.random_state = random_state
        self.transformation = transformation
        _check_valid_transformation(self.transformation)
        self.pre_transform_addition = pre_transform_addition
        if isinstance(unique_site_id_keys, str):
            unique_site_id_keys = [unique_site_id_keys]
        self.unique_site_id_keys = unique_site_id_keys
        self.kwargs = kwargs
        self.expected_coordinate_order = ["forecast_reference_time", "forecast_period"]
        # Proportion of forecast data that can be removed when dropping NaNs.
        # Exceeding this proportion will raise a ValueError.
        self.valid_forecast_proportion = 0.5

    def fit_qrf(
        self, forecast_features: np.ndarray, target: np.ndarray
    ) -> RandomForestQuantileRegressor:
        """Fit the quantile regression random forest model.
        Args:
            forecast_features (numpy.ndarray):
                Array of forecast features.
            target (numpy.ndarray):
                Array of target values.
        Returns:
            qrf_model (RandomForestQuantileRegressor):
                Fitted quantile regression model.
        """
        qrf_model = RandomForestQuantileRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            max_samples=self.max_samples,
            random_state=self.random_state,
            **self.kwargs,
        )
        qrf_model.fit(forecast_features, target)
        return qrf_model

    def process(
        self,
        forecast_df: pd.DataFrame,
        truth_df: pd.DataFrame,
    ) -> RandomForestQuantileRegressor:
        """Train a quantile regression random forests model.

        Args:
            forecast_df:
                DataFrame containing the forecast information and features.
            truth_df:
                Cube containing the truths. The truths should have the same validity
                times as the forecasts.

        References:
            Johnson. (2024). quantile-forest: A Python Package for Quantile
            Regression Forests. Journal of Open Source Software, 9(93), 5976.
            https://doi.org/10.21105/joss.05976.
            Meinshausen, N. (2006). Quantile regression forests.
            Journal of Machine Learning Research,
            7(35), 983–999. http://jmlr.org/papers/v7/meinshausen06a.html
            Taillardat, M., O. Mestre, M. Zamo, and P. Naveau, 2016: Calibrated
            Ensemble Forecasts Using Quantile Regression Forests and Ensemble Model
            Output Statistics. Mon. Wea. Rev., 144, 2375–2393,
            https://doi.org/10.1175/MWR-D-15-0260.1.
            Taillardat, M. and Mestre, O.: From research to applications – examples of
            operational ensemble post-processing in France using machine learning,
            Nonlin. Processes Geophys., 27, 329–347,
            https://doi.org/10.5194/npg-27-329-2020, 2020.

        """
        if self.transformation:
            forecast_df.loc[:, self.target_name] = apply_transformation(
                forecast_df[self.target_name],
                self.transformation,
                self.pre_transform_addition,
            )
            truth_df.loc[:, "ob_value"] = apply_transformation(
                truth_df["ob_value"],
                self.transformation,
                self.pre_transform_addition,
            )

        forecast_df, feature_column_names = prep_features_from_config(
            forecast_df,
            self.feature_config,
            transformation=self.transformation,
            pre_transform_addition=self.pre_transform_addition,
            unique_site_id_keys=self.unique_site_id_keys,
        )
        merge_columns = [*self.unique_site_id_keys, "time"]
        _drop_nans_from_forecast_df(
            forecast_df,
            merge_columns,
            feature_column_names,
            self.valid_forecast_proportion,
        )
        forecast_df = sanitise_forecast_dataframe(forecast_df, self.feature_config)

        combined_df = forecast_df.merge(
            truth_df[merge_columns + ["ob_value"]], on=merge_columns, how="inner"
        )
        feature_values = np.array(combined_df[feature_column_names])
        target_values = combined_df["ob_value"].values
        del combined_df

        # Fit the quantile regression model
        return self.fit_qrf(feature_values, target_values)


class ApplyQuantileRegressionRandomForests(PostProcessingPlugin):
    """Plugin to apply a trained model using quantile regression random forests."""

    def __init__(
        self,
        target_name: str,
        feature_config: dict[str, list[str]],
        quantiles: list[np.float32],
        transformation: str = None,
        pre_transform_addition: np.float32 = 0,
        unique_site_id_keys: list[str] = ["wmo_id"],
    ) -> None:
        """Initialise the plugin.

        Args:
            target_name (str):
                Name of the target variable to be calibrated.
            feature_config (dict):
                Feature configuration defining the features to be used for quantile
                regression. The configuration is a dictionary of strings, where the
                keys are the names of the columns within the dataframe. Some
                features may be used as initially provided within the dataframe,
                whilst others may be computed from the data e.g. mean, std.
                If the key is the feature itself e.g. distance to water, then the value
                should state "static". In this case, the name of feature e.g.
                'distance_to_water' is expected to be a column name in the input
                dataframe. The config will have the structure:
                "DYNAMIC_VARIABLE_CF_NAME": ["FEATURE1", "FEATURE2"] e.g.
                {
                "air_temperature": ["mean", "std", "altitude"],
                "visibility_at_screen_level": ["mean", "std"]
                "distance_to_water": ["static"],
                }
            quantiles (float):
                Quantiles used for prediction (values ranging from 0 to 1).
            transformation (str):
                Transformation to be applied to the data before fitting.
            pre_transform_addition (float):
                Value to be added before transformation.
            unique_site_id_keys: The names of the coordinates that uniquely identify
                each site, e.g. "wmo_id" or ["latitude", "longitude"].
        """
        self.target_name = target_name
        self.feature_config = feature_config
        self.features = QRFFeatures.from_dict(feature_config)
        self.quantiles = quantiles
        self.transformation = transformation
        _check_valid_transformation(self.transformation)
        self.pre_transform_addition = pre_transform_addition
        self.unique_site_id_keys = unique_site_id_keys

    def _reverse_transformation(self, forecast: np.ndarray) -> np.ndarray:
        """Reverse the transformation applied to the data prior to fitting the QRF.

        Args:
            forecast: Calibrated forecast.
        Returns:
            forecast: Forecast with the transformation reversed.
        """
        if self.transformation:
            if self.transformation == "log":
                forecast = np.exp(forecast) - self.pre_transform_addition
            elif self.transformation == "log10":
                forecast = 10 ** (forecast) - self.pre_transform_addition
            elif self.transformation == "sqrt":
                forecast = forecast**2 - self.pre_transform_addition
            elif self.transformation == "cbrt":
                forecast = forecast**3 - self.pre_transform_addition
        return forecast

    def process(
        self,
        qrf_model: RandomForestQuantileRegressor,
        forecast_df: pd.DataFrame,
    ) -> np.ndarray:
        """Apply a quantile regression random forests model.

        Args:
            qrf_model: A trained QRF model.
            forecast_df: DataFrame containing the forecast information and features.

        Returns:
            Calibrated forecast as a numpy array.

        """
        for variable_name in self.feature_config.keys():
            # Transform the feature cube data if a transformation is specified.
            if (
                self.transformation
                and set(["mean", "std"]).intersection(
                    self.feature_config[variable_name]
                )
                and self.target_name in forecast_df.columns
            ):
                forecast_df.loc[:, self.target_name] = apply_transformation(
                    forecast_df[self.target_name],
                    self.transformation,
                    self.pre_transform_addition,
                )
                break

        forecast_df, feature_column_names = prep_features_from_config(
            forecast_df,
            self.feature_config,
            transformation=self.transformation,
            pre_transform_addition=self.pre_transform_addition,
            unique_site_id_keys=self.unique_site_id_keys,
        )

        forecast_df = sanitise_forecast_dataframe(forecast_df, self.feature_config)
        feature_values = np.array(forecast_df[feature_column_names])
        del forecast_df

        calibrated_forecast = qrf_model.predict(
            feature_values, quantiles=self.quantiles, interpolation="linear"
        )
        calibrated_forecast = self._reverse_transformation(calibrated_forecast)
        calibrated_forecast = calibrated_forecast.astype(np.float32, copy=False)

        return calibrated_forecast
