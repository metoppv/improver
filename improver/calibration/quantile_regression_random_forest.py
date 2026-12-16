# (C) Crown Copyright, Met Office. All rights reserved.
#
# This file is part of 'IMPROVER' and is released under the BSD 3-Clause license.
# See LICENSE in the root of the repository for full licensing details.
"""Plugins to perform quantile regression using random forests."""

import json
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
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

    def apply(self, values: pd.Series, by: list[pd.Series], **_) -> pd.Series:
        """Reduce values to one value per group of ``by``.

        All aggregations share this interface, but only the member counts use the
        threshold_transform keyword.
        """
        result = getattr(values.groupby(by, sort=False), self.value)()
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

    def apply(self, values: pd.Series, by: list[pd.Series], **_) -> pd.Series:
        quantile = values.groupby(by, sort=False).quantile(self.percentile / 100)
        return quantile.astype(values.dtype)


@dataclass(frozen=True)
class _MemberCount:
    """Base for counts of members relative to a threshold."""

    threshold: float

    def _is_counted(self, values: pd.Series, threshold: float) -> pd.Series:
        raise NotImplementedError

    def apply(
        self,
        values: pd.Series,
        by: list[pd.Series],
        threshold_transform: Callable = float,
        **_,
    ) -> pd.Series:
        """threshold_transform converts the threshold into the data's space."""
        counted = self._is_counted(values, threshold_transform(self.threshold))
        return counted.groupby(by, sort=False).sum().astype(values.dtype)


@dataclass(frozen=True)
class MembersBelow(_MemberCount):
    """Count of members below the threshold."""

    def __str__(self) -> str:
        return f"members_below_{self.threshold:g}"

    def _is_counted(self, values: pd.Series, threshold: float) -> pd.Series:
        return values < threshold


@dataclass(frozen=True)
class MembersAbove(_MemberCount):
    """Count of members above the threshold."""

    def __str__(self) -> str:
        return f"members_above_{self.threshold:g}"

    def _is_counted(self, values: pd.Series, threshold: float) -> pd.Series:
        return values > threshold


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
class EnsembleDiagnostic:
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

    Build from a feature configuration dictionary using ``from_dict``.

    Attributes:
        ancillaries: Features supplied by ancillary cubes, used without aggregation.
        deterministic_diagnostics: Forecast diagnostics used without aggregation.
        ensemble_diagnostics: Ensemble diagnostics, each with its aggregations.
        time_features: Features computed from the validity time.
        location_features: Any of altitude, latitude and longitude.
        column_order: Feature column names in the order they were configured,
            which sets the model's column order. If not provided, the order is
            diagnostics, location, time, ancillaries, deterministic diagnostics.
    """

    ancillaries: tuple[str, ...] = ()
    deterministic_diagnostics: tuple[str, ...] = ()
    ensemble_diagnostics: tuple[EnsembleDiagnostic, ...] = ()
    time_features: tuple[TimeFeature, ...] = ()
    location_features: tuple[LocationFeature, ...] = ()
    column_order: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, config: dict[str, list[str]]) -> "QRFFeatures":
        """Build from {variable: [feature, ...]}. Time and location features may
        be listed under any variable. Duplicates are dropped, keeping order.

        The legacy "static" keyword does not distinguish ancillary fields from
        deterministic diagnostics, so these entries populate both categories.
        """
        static, diagnostics, time, location, order = [], [], [], [], []
        for variable, features in config.items():
            aggregations = []
            for feature in features:
                if feature == "static":
                    static.append(variable)
                    order.append(variable)
                elif feature in list(TimeFeature):
                    time.append(TimeFeature(feature))
                    order.append(feature)
                elif feature in list(LocationFeature):
                    location.append(LocationFeature(feature))
                    order.append(feature)
                else:
                    aggregation = parse_aggregation(feature)
                    aggregations.append(aggregation)
                    order.append(f"{variable}_{aggregation}")
            if aggregations:
                aggregations = tuple(dict.fromkeys(aggregations))
                diagnostics.append(EnsembleDiagnostic(variable, aggregations))
        return cls(
            ancillaries=tuple(dict.fromkeys(static)),
            deterministic_diagnostics=tuple(dict.fromkeys(static)),
            ensemble_diagnostics=tuple(diagnostics),
            time_features=tuple(dict.fromkeys(time)),
            location_features=tuple(dict.fromkeys(location)),
            column_order=tuple(dict.fromkeys(order)),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "QRFFeatures":
        with open(path) as file:
            return cls.from_dict(json.load(file))

    def get_ensemble_diagnostic(self, name: str) -> EnsembleDiagnostic | None:
        """Return the ensemble diagnostic configured for this name, if any."""
        for diagnostic in self.ensemble_diagnostics:
            if diagnostic.name == name:
                return diagnostic
        return None

    @property
    def ensemble_diagnostic_names(self) -> tuple[str, ...]:
        """Names of ensemble diagnostics whose values are used for aggregation."""
        return tuple(d.name for d in self.ensemble_diagnostics)

    @property
    def deterministic_diagnostic_names(self) -> tuple[str, ...]:
        """Names of deterministic diagnostics."""
        return tuple(self.deterministic_diagnostics)

    @property
    def diagnostic_names(self) -> tuple[str, ...]:
        """Names of all diagnostics."""
        return tuple(
            dict.fromkeys(
                (*self.ensemble_diagnostic_names, *self.deterministic_diagnostic_names)
            )
        )

    @property
    def ensemble_feature_column_names(self) -> list[str]:
        """Names of the features produced by ensemble aggregation."""
        return [
            name
            for diagnostic in self.ensemble_diagnostics
            for name in diagnostic.column_names
        ]

    @property
    def location_feature_names(self) -> list[str]:
        """Names of the location features."""
        return [str(n) for n in self.location_features]

    @property
    def time_feature_names(self) -> list[str]:
        """Names of the time features."""
        return [str(n) for n in self.time_features]

    @property
    def input_feature_column_names(self) -> list[str]:
        """Feature columns supplied by forecast or ancillary data.

        Time features are excluded because they are derived from the validity time.
        """
        return list(
            dict.fromkeys(
                [
                    *self.ensemble_feature_column_names,
                    *self.location_feature_names,
                    *self.ancillaries,
                    *self.deterministic_diagnostic_names,
                ]
            )
        )

    @property
    def all_feature_column_names(self) -> list[str]:
        """Feature columns, in the configured order when built by from_dict."""
        if self.column_order:
            return list(self.column_order)
        return list(
            dict.fromkeys(
                [
                    *self.ensemble_feature_column_names,
                    *self.location_feature_names,
                    *self.time_feature_names,
                    *self.ancillaries,
                    *self.deterministic_diagnostic_names,
                ]
            )
        )


def quantile_forest_package_available():
    """Return True if quantile_forest package is available, False otherwise."""
    try:
        from quantile_forest import RandomForestQuantileRegressor  # noqa F401
    except ModuleNotFoundError:
        return False
    return True


def reduce_aggregation(
    df: pd.DataFrame,
    variable_name: str,
    aggregation: Aggregation,
    transformation: Optional[str] = None,
    pre_transform_addition: np.float32 = 0,
    unique_site_id_keys: Union[list[str], str] = "wmo_id",
) -> pd.Series:
    """Compute an aggregation of a variable over the ensemble, with one value for
    each forecast reference time, forecast period and site.

    The aggregation is computed over either the percentile or realization column,
    depending upon which is available. When a percentile column is provided, the
    expectation is that these percentiles are equally spaced between 0 and 100, so
    that these percentiles can be treated as being equally likely.

    Args:
        df: Input DataFrame.
        variable_name: Name of the variable to be aggregated.
        aggregation: Aggregation to be computed.
        transformation: Transformation that was applied to the data. This is only
            used to transform the thresholds of members_below or members_above.
        pre_transform_addition: Value added before the transformation. This is only
            used to transform the thresholds of members_below or members_above.
        unique_site_id_keys: The names of the coordinates that uniquely identify
            each site, e.g. "wmo_id" or ["latitude", "longitude"].
    Returns:
        Series of the aggregated values, indexed by the forecast key columns in
        order of first appearance.
    Raises:
        ValueError: If all computed values for the feature are NaN.
    """
    reduced = aggregation.apply(
        df[variable_name],
        [df[column] for column in get_forecast_key_columns(unique_site_id_keys)],
        # Thresholds are transformed in the same way as the underlying data.
        threshold_transform=partial(
            apply_transformation,
            transformation=transformation,
            pre_transform_addition=pre_transform_addition,
        ),
    )
    if reduced.isnull().all():
        msg = (
            f"All computed values for feature '{aggregation}' "
            f"and variable '{variable_name}' are NaN."
        )
        raise ValueError(msg)
    return reduced


def add_aggregation(
    df: pd.DataFrame,
    variable_name: str,
    aggregation: Aggregation,
    transformation: Optional[str] = None,
    pre_transform_addition: np.float32 = 0,
    unique_site_id_keys: Union[list[str], str] = "wmo_id",
) -> pd.DataFrame:
    """Add a column "<variable_name>_<aggregation>" holding the aggregation, repeated
    for each row of the forecast key. See reduce_aggregation for the arguments."""
    reduced = reduce_aggregation(
        df,
        variable_name,
        aggregation,
        transformation,
        pre_transform_addition,
        unique_site_id_keys,
    )
    index = pd.MultiIndex.from_frame(df[get_forecast_key_columns(unique_site_id_keys)])
    df[f"{variable_name}_{aggregation}"] = reduced.reindex(index).to_numpy()
    return df


def add_time_feature(df: pd.DataFrame, feature: TimeFeature) -> pd.DataFrame:
    """Add a column computed from the "time" column of the DataFrame.

    Args:
        df: Input DataFrame.
        feature: Time feature to be computed.
    Returns:
        df: DataFrame with the feature added as a column named after the feature.
    """
    if feature in (
        TimeFeature.DAY_OF_YEAR,
        TimeFeature.DAY_OF_YEAR_SIN,
        TimeFeature.DAY_OF_YEAR_COS,
    ):
        # For a large DataFrame, the strftime("%j") computation can take a noticeable
        # amount of time, so this computation is done once for each unique time.
        unique_times = df["time"].drop_duplicates()
        doy_values = np.array(unique_times.dt.strftime("%j"), np.int32)
        doy_map = pd.Series(doy_values, index=unique_times.values)
        day_of_year = df["time"].map(doy_map)

        if feature == TimeFeature.DAY_OF_YEAR:
            df[str(feature)] = day_of_year
        elif feature == TimeFeature.DAY_OF_YEAR_SIN:
            df[str(feature)] = np.sin(
                2 * np.pi * day_of_year.values / (DAYS_IN_YEAR + 1)
            ).astype(np.float32)
        else:
            df[str(feature)] = np.cos(
                2 * np.pi * day_of_year.values / (DAYS_IN_YEAR + 1)
            ).astype(np.float32)
    else:
        # For hour_of_day, unlike day_of_year, the hour attribute doesn't require
        # computation, therefore there is no benefit to creating the separate DataFrame
        # and merging it back into the DataFrame.
        if df["time"].nunique() == 1:
            hour_of_day = np.int32(df["time"].iloc[0].hour)
        else:
            hour_of_day = np.array(df["time"].dt.hour, dtype=np.int32)
        if feature == TimeFeature.HOUR_OF_DAY:
            df[str(feature)] = hour_of_day
        elif feature == TimeFeature.HOUR_OF_DAY_SIN:
            df[str(feature)] = np.sin(2 * np.pi * hour_of_day / HOURS_IN_DAY).astype(
                np.float32
            )
        else:
            df[str(feature)] = np.cos(2 * np.pi * hour_of_day / HOURS_IN_DAY).astype(
                np.float32
            )
    return df


def get_forecast_key_columns(unique_site_id_keys: Union[list[str], str]) -> list[str]:
    """Columns identifying a forecast independently of its ensemble member."""
    if isinstance(unique_site_id_keys, str):
        unique_site_id_keys = [unique_site_id_keys]
    return ["forecast_reference_time", "forecast_period", *unique_site_id_keys]


def normalise_diagnostic_dataframe(
    df: pd.DataFrame,
    diagnostic_name: str,
    unique_site_id_keys: Union[list[str], str] = "wmo_id",
) -> pd.DataFrame:
    """Validate forecast keys and keep the first row for each forecast/member key.

    All-null representation columns denote deterministic inputs and are dropped.
    Partially null representation columns are ambiguous and rejected. Duplicates,
    including those with conflicting values, retain the first row in input order
    and generate one warning per diagnostic.
    """
    forecast_key_columns = get_forecast_key_columns(unique_site_id_keys)

    # check that the forecast_key_columns are present and have no null values
    missing = [column for column in forecast_key_columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"Diagnostic '{diagnostic_name}' is missing forecast key columns: {missing}."
        )
    null_columns = [
        column for column in forecast_key_columns if df[column].isna().any()
    ]
    if null_columns:
        raise ValueError(
            f"Diagnostic '{diagnostic_name}' contains null forecast keys in columns: "
            f"{null_columns}."
        )

    representations = [
        column for column in ("percentile", "realization") if column in df.columns
    ]

    # drop representation columns that have all null values
    df = df.drop(
        columns=[column for column in representations if df[column].isna().all()]
    )
    representations = [column for column in representations if column in df.columns]

    # ensure there is at most 1 representation column
    if len(representations) > 1:
        raise ValueError(
            f"Diagnostic '{diagnostic_name}' contains both percentile and realization."
        )

    # ensure that remaining representation columns have no nulls
    for column in representations:
        if df[column].isna().any():
            raise ValueError(
                f"Diagnostic '{diagnostic_name}' contains partially null "
                f"representation column '{column}'."
            )

    # drop duplicated rows and warn
    duplicate_rows = df.duplicated(forecast_key_columns + representations, keep="first")
    if duplicate_rows.any():
        warnings.warn(
            f"Diagnostic '{diagnostic_name}': dropping rows with duplicate "
            f"forecast/member keys (count: {duplicate_rows.sum()}); "
            "keeping the first row in input order.",
            stacklevel=2,
        )
        df = df.loc[~duplicate_rows]
    return df


def prepare_diagnostic_features(
    df: pd.DataFrame,
    diagnostic_name: str,
    features: QRFFeatures,
    calibration_target_name: str,
    transformation: Optional[str] = None,
    pre_transform_addition: float = 0,
    unique_site_id_keys: Union[list[str], str] = "wmo_id",
) -> pd.DataFrame:
    """Reduce one diagnostic to one feature row per forecast key before joining.

    Each diagnostic uses its own available members, not the members matched by
    another diagnostic. Only the target diagnostic's values are transformed.
    Existing aggregation implementations define statistics and threshold handling.
    Metadata is retained from the first row for each forecast key. Deterministic values
    are retained without ensemble aggregation.
    """
    # validate forecast keys and representation, keep only first row in case of duplication and warn
    df = normalise_diagnostic_dataframe(df, diagnostic_name, unique_site_id_keys)

    # Only the calibration target is transformed. Member count thresholds are then
    # transformed for the target only, so they stay in the space of the data.
    if diagnostic_name != calibration_target_name:
        transformation = None
    else:
        df[diagnostic_name] = apply_transformation(
            df[diagnostic_name], transformation, pre_transform_addition
        )

    # apply configured aggregations when this diagnostic is an ensemble feature
    diagnostic = features.get_ensemble_diagnostic(diagnostic_name)
    if diagnostic is not None:
        representations = {"percentile", "realization"}.intersection(df.columns)
        if not representations:
            raise ValueError(
                f"Diagnostic '{diagnostic_name}' requires ensemble aggregation "
                "but has no non-null percentile or realization column."
            )
        if "percentile" in representations:
            quantile_check(df)
        aggregated = {
            f"{diagnostic_name}_{aggregation}": reduce_aggregation(
                df,
                diagnostic_name,
                aggregation,
                transformation=transformation,
                pre_transform_addition=pre_transform_addition,
                unique_site_id_keys=unique_site_id_keys,
            )
            for aggregation in diagnostic.aggregations
        }
    else:
        aggregated = {}

    # Keep one row per forecast key, retaining the metadata of the first row.
    key_columns = get_forecast_key_columns(unique_site_id_keys)
    df = df.drop_duplicates(key_columns, keep="first")
    drop_columns = [
        column for column in ("percentile", "realization") if column in df.columns
    ]
    # we no longer need the ensemble diagnostic source column
    if diagnostic_name not in features.deterministic_diagnostic_names:
        drop_columns.append(diagnostic_name)
    df = df.drop(columns=drop_columns)
    if aggregated:
        df = df.merge(
            pd.DataFrame(aggregated),
            left_on=key_columns,
            right_index=True,
            how="left",
        )
    return df.reset_index(drop=True)


def finalise_forecast_features(
    df: pd.DataFrame, features: QRFFeatures
) -> tuple[pd.DataFrame, list[str]]:
    """Add time features to reduced diagnostic tables and check model columns."""
    for time_feature in features.time_features:
        df = add_time_feature(df, time_feature)
    missing = [
        name for name in features.all_feature_column_names if name not in df.columns
    ]
    if missing:
        raise ValueError(
            f"Features are not present in the forecast DataFrame: {missing}."
        )
    return df, features.all_feature_column_names


def sanitise_forecast_dataframe(
    df: pd.DataFrame, features: QRFFeatures
) -> pd.DataFrame:
    """Sanitise the forecast DataFrame by removing columns that are no longer
    required. Following the computation of e.g. the mean or standard deviation,
    the original feature can be removed. The column over which the mean or
    standard deviation has been computed (e.g. the percentile or realization column)
    is also removed.

    Args:
        df: Input DataFrame, potentially including some computed features.
        features: Features to be used for QRF.
    """
    representation_name = [n for n in ["percentile", "realization"] if n in df.columns][
        0
    ]
    # Subset the dataframe by the first value of the representation column
    # and drop the representation column and any features where the original variable
    # is no longer required. This reduces the size of the DataFrame e.g. if there are
    # 3 percentiles initially, the subsetted dataframe will be 1/3 of the size.
    cols_to_drop = {representation_name, *features.ensemble_diagnostic_names}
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
    features: QRFFeatures,
    transformation: Optional[str] = None,
    pre_transform_addition: np.float32 = 0,
    unique_site_id_keys: Union[list[str], str] = "wmo_id",
) -> tuple[pd.DataFrame, list[str]]:
    """Prepare the features as required and return the expected column names that
    will be used as features with the QRF.

    Args:
        df: Input DataFrame.
        features: Features to be used for QRF.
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
        ValueError: If a diagnostic, static feature or location feature is not
        present in the DataFrame e.g. "surface temperature".
    """
    if isinstance(unique_site_id_keys, str):
        unique_site_id_keys = [unique_site_id_keys]

    required_columns = [
        *features.diagnostic_names,
        *features.ancillaries,
        *features.location_feature_names,
    ]
    for column in required_columns:
        if column not in df.columns:
            msg = f"Feature '{column}' is not present in the forecast DataFrame."
            raise ValueError(msg)

    if features.ensemble_diagnostics and "percentile" in df.columns:
        quantile_check(df)

    for diagnostic in features.ensemble_diagnostics:
        for aggregation in diagnostic.aggregations:
            df = add_aggregation(
                df,
                diagnostic.name,
                aggregation,
                transformation=transformation,
                pre_transform_addition=pre_transform_addition,
                unique_site_id_keys=unique_site_id_keys,
            )
    for time_feature in features.time_features:
        df = add_time_feature(df, time_feature)

    return df, features.all_feature_column_names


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
        features: QRFFeatures,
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
            features (QRFFeatures):
                The features to be used for quantile regression, parsed from the
                feature configuration using QRFFeatures.from_dict.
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
        self.features = features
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
        *,
        features_prepared: bool = False,
    ) -> RandomForestQuantileRegressor:
        """Train a quantile regression random forests model.

        Args:
            forecast_df:
                DataFrame containing the forecast information and features.
            truth_df:
                Cube containing the truths. The truths should have the same validity
                times as the forecasts.
            features_prepared: Whether diagnostics were already transformed and
                reduced to one row per forecast key by the input adapter.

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
            if not features_prepared:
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

        if features_prepared:
            forecast_df, feature_column_names = finalise_forecast_features(
                forecast_df, self.features
            )
        else:
            forecast_df, feature_column_names = prep_features_from_config(
                forecast_df,
                self.features,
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
        if not features_prepared:
            forecast_df = sanitise_forecast_dataframe(forecast_df, self.features)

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
        features: QRFFeatures,
        quantiles: list[np.float32],
        transformation: str = None,
        pre_transform_addition: np.float32 = 0,
        unique_site_id_keys: list[str] = ["wmo_id"],
    ) -> None:
        """Initialise the plugin.

        Args:
            target_name (str):
                Name of the target variable to be calibrated.
            features (QRFFeatures):
                The features to be used for quantile regression, parsed from the
                feature configuration using QRFFeatures.from_dict.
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
        self.features = features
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
        *,
        features_prepared: bool = False,
    ) -> np.ndarray:
        """Apply a quantile regression random forests model.

        Args:
            qrf_model: A trained QRF model.
            forecast_df: DataFrame containing the forecast information and features.
            features_prepared: Whether diagnostics were already transformed and
                reduced to one row per forecast key by the input adapter.

        Returns:
            Calibrated forecast as a numpy array.

        """
        for diagnostic in self.features.ensemble_diagnostics:
            # Transform the feature cube data if a transformation is specified.
            if (
                self.transformation
                and not features_prepared
                and {SimpleAggregation.MEAN, SimpleAggregation.STD}.intersection(
                    diagnostic.aggregations
                )
                and self.target_name in forecast_df.columns
            ):
                forecast_df.loc[:, self.target_name] = apply_transformation(
                    forecast_df[self.target_name],
                    self.transformation,
                    self.pre_transform_addition,
                )
                break

        if features_prepared:
            forecast_df, feature_column_names = finalise_forecast_features(
                forecast_df, self.features
            )
        else:
            forecast_df, feature_column_names = prep_features_from_config(
                forecast_df,
                self.features,
                transformation=self.transformation,
                pre_transform_addition=self.pre_transform_addition,
                unique_site_id_keys=self.unique_site_id_keys,
            )
            forecast_df = sanitise_forecast_dataframe(forecast_df, self.features)
        feature_values = np.array(forecast_df[feature_column_names])
        del forecast_df

        # The default interpolation changed in quantile-forest 1.5.0, so it is set
        # explicitly to keep predictions independent of the installed version.
        calibrated_forecast = qrf_model.predict(
            feature_values, quantiles=self.quantiles, interpolation="linear"
        )
        calibrated_forecast = self._reverse_transformation(calibrated_forecast)
        calibrated_forecast = calibrated_forecast.astype(np.float32, copy=False)

        return calibrated_forecast
