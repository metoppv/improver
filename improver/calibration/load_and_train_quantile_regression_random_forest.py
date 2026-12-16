# (C) Crown Copyright, Met Office. All rights reserved.
#
# This file is part of 'IMPROVER' and is released under the BSD 3-Clause license.
# See LICENSE in the root of the repository for full licensing details.
"""Script to load inputs and train a model using Quantile Regression Random Forest
(QRF)."""

import pathlib
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

import iris
import pandas as pd

if TYPE_CHECKING:
    import pyarrow as pa
    import pyarrow.dataset as ds

from improver import PostProcessingPlugin
from improver.calibration import (
    CalibrationSchemas,
    add_feature_from_df_to_df,
    add_static_feature_from_cube_to_df,
    get_training_period_cycles,
    identify_parquet_type,
    split_netcdf_parquet_pickle,
)
from improver.calibration.quantile_regression_random_forest import (
    QRFFeatures,
    TrainQuantileRegressionRandomForests,
    _check_valid_transformation,
    get_forecast_key_columns,
    prepare_diagnostic_features,
    quantile_forest_package_available,
)
from improver.constants import SECONDS_IN_HOUR

try:
    from quantile_forest import RandomForestQuantileRegressor
except ModuleNotFoundError:
    # Define empty class to avoid type hint errors.
    class RandomForestQuantileRegressor:
        pass


class LoadForTrainQRF(PostProcessingPlugin):
    """Plugin to load input files for training a Quantile Regression Random Forest
    (QRF) model."""

    def __init__(
        self,
        feature_config: dict[str, list[str]],
        parquet_diagnostic_names: Union[list[str], str],
        cf_names: Union[list[str], str],
        forecast_periods: str,
        cycletime: str,
        training_length: int,
        experiments: list[str],
        unique_site_id_keys: Union[list[str], str] = "wmo_id",
        transformation: Optional[str] = None,
        pre_transform_addition: float = 0,
    ):
        """Initialise the LoadForTrainQRF plugin.

        Args:
            feature_config: Feature configuration defining the features to be used for
                Quantile Regression Random Forests.
            parquet_diagnostic_names: A list containing the diagnostic names that will
                be used for filtering the forecast and truth DataFrames read in from
                the parquet files. The target diagnostic name is expected to be the
                first item in the list. These names could be different from the
                CF name e.g. 'temperature_at_screen_level'. This is expected to be the
                same length as the cf_names and experiments lists.
            cf_names: A list containing the CF names of the diagnostics. The CF names should
                match the order of the parquet_diagnostic_names. The target diagnostic to be
                calibrated is expected to be the first item in the list. These names
                could be different from the diagnostic name used to identify in the
                parquet files. For example, the diagnostic name could be
                'temperature_at_screen_level' and the corresponding CF name could be
                'air_temperature'. This is expected to be the same length as the
                parquet_diagnostic_names and experiments lists.
            forecast_periods: Range of forecast periods to be calibrated in hours in
                the form: "start:end:interval" e.g. "6:18:6" or a single forecast period
                e.g. "6". Multiple ranges can be specified using semicolon separation,
                e.g. "1:133:1;135:199:3" for hourly T+1 to T+132 and
                3-hourly T+135 to T+198.
            cycletime: The time at which the forecast is valid in the form:
                YYYYMMDDTHHMMZ.
            training_length: The number of days of training data to use.
                experiment: The name of the experiment (step) that calibration is applied to.
            experiments: The names of the experiment (step) that calibration is
                applied to. This is used to filter the forecast DataFrame on load.
                This is expected to be the same length as the parquet_diagnostic_names
                and cf_names lists.
            unique_site_id_key: The names of the coordinates that uniquely identify
                each site, e.g. "wmo_id" or "latitude,longitude".
            transformation: Transformation applied to the target diagnostic before
                computing its ensemble features.
            pre_transform_addition: Addition applied before the transformation.
        """
        self.quantile_forest_installed = quantile_forest_package_available()
        self.features = QRFFeatures.from_dict(feature_config)
        self.parquet_diagnostic_names = parquet_diagnostic_names
        self.cf_names = cf_names
        self.forecast_periods = (
            forecast_periods  # TODO - move forecast_periods to __init__
        )
        self.cycletime = cycletime
        self.training_length = training_length
        self.experiments = experiments
        _check_valid_transformation(transformation)
        self.transformation = transformation
        self.pre_transform_addition = pre_transform_addition
        if isinstance(unique_site_id_keys, str):
            unique_site_id_keys = [unique_site_id_keys]
        self.unique_site_id_keys = unique_site_id_keys

        if (
            len(set([len(parquet_diagnostic_names), len(cf_names), len(experiments)]))
            > 1
        ):
            msg = (
                "The length of the parquet_diagnostic_names list must match the length "
                "of the cf_names list and the length of the experiments list. "
                "The lengths provided are "
                f"{len(parquet_diagnostic_names)}, {len(cf_names)} and "
                f"{len(experiments)}, respectively."
            )
            raise ValueError(msg)

    @property
    def calibration_target_name(self) -> str:
        """CF name of the diagnostic being calibrated, listed first in cf_names."""
        return self.cf_names[0]

    def _parse_forecast_periods(
        self,
    ) -> list[int]:  # TODO - move forecast_periods to __init__
        """Parse the forecast periods argument to produce a list of forecast periods
        in seconds.

        Returns:
            List of forecast periods in seconds, deduplicated and sorted.
        Raises:
            ValueError: If the forecast_periods argument is not a single integer,
                a range in the form 'start:end:interval', or semicolon-separated
                ranges.
        """
        all_periods = []

        # Support semicolon-separated ranges
        tokens = self.forecast_periods.split(";")

        for token in tokens:
            token = token.strip()
            if ":" in token:
                parts = list(map(int, token.split(":")))
                if len(parts) != 3:
                    msg = (
                        "Each forecast_periods range must be in the form "
                        "'start:end:interval' with exactly 3 parts. "
                        f"Invalid range provided: {token}"
                    )
                    raise ValueError(msg)
                all_periods.extend(range(*parts))
            else:
                try:
                    all_periods.append(int(token))
                except ValueError:
                    msg = (
                        "The forecast_periods argument must be a single integer, "
                        "a range in the form 'start:end:interval', "
                        "or semicolon-separated ranges e.g. '1:133:1;135:199:3'. "
                        f"The forecast period provided was: {self.forecast_periods}."
                    )
                    raise ValueError(msg)

        # Deduplicate and sort, then convert to seconds
        forecast_periods = sorted(set(all_periods))
        return [fp * SECONDS_IN_HOUR for fp in forecast_periods]

    def _read_and_normalise_parquet(
        self,
        path: pathlib.Path | str,
        columns: list[str],
        filters: list[list[tuple[str, str, object]]],
        schema: "pa.Schema",
        observation_filter: Optional["ds.Expression"] = None,
    ) -> pd.DataFrame:
        """Read selected parquet data and normalise string site identifiers.

        Args:
            path: Path to the parquet file or directory.
            columns: Columns to read from the parquet data.
            filters: Filters to apply while reading the parquet data.
            schema: Schema used to normalise the parquet column types.
            observation_filter: Optional coarse site and validity-time predicate.

        Returns:
            DataFrame containing the selected, normalised parquet data.
        """
        import pyarrow.dataset as ds
        import pyarrow.parquet as pq

        predicate = pq.filters_to_expression(filters)
        if observation_filter is not None:
            predicate = predicate & observation_filter
        projection = {
            column: self._site_key_expression(column, schema)
            if column in self.unique_site_id_keys
            else ds.field(column)
            for column in columns
        }
        table = self._open_dataset(path, schema).to_table(
            columns=projection, filter=predicate
        )
        return table.to_pandas()

    @staticmethod
    def _open_dataset(path: pathlib.Path | str, schema: "pa.Schema") -> "ds.Dataset":
        import pyarrow.dataset as ds

        return ds.dataset(path, format="parquet", partitioning="hive", schema=schema)

    def _has_rows(
        self,
        path: pathlib.Path | str,
        filters: list[list[tuple[str, str, object]]],
        schema: "pa.Schema",
    ) -> bool:
        """Check whether any rows satisfy the filters, without loading the data."""
        import pyarrow.parquet as pq

        dataset = self._open_dataset(path, schema)
        return dataset.count_rows(filter=pq.filters_to_expression(filters)) > 0

    @staticmethod
    def _site_key_expression(key: str, schema: "pa.Schema") -> "ds.Expression":
        """Use the same site identifier normalisation in projections and filters."""
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.dataset as ds

        field = ds.field(key)
        dtype = schema.field(key).type
        if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
            return pc.utf8_trim_whitespace(field)
        return field

    def _observation_filter(
        self, truth_df: pd.DataFrame, schema: "pa.Schema"
    ) -> Optional["ds.Expression"]:
        """Build independent membership predicates, not an exact site/time match."""
        import pyarrow as pa
        import pyarrow.dataset as ds

        keys = self.unique_site_id_keys
        valid = truth_df.dropna(subset=["ob_value", *keys])
        if valid.empty:
            return None

        time_type = schema.field("time").type
        times = pa.array(valid["time"].unique(), type=time_type)
        # Parquet statistics can use a different timestamp unit or timezone spelling.
        predicate = ds.field("time").cast(time_type).isin(times)
        for key in keys:
            dtype = schema.field(key).type
            # Float site keys may be rounded before the final truth match.
            if pa.types.is_floating(dtype):
                continue
            field = self._site_key_expression(key, schema)
            values = pa.array(valid[key].unique(), type=dtype)
            # Retain null forecast keys for the existing key validation.
            predicate = predicate & (field.is_null() | field.isin(values))
        return predicate

    def _forecast_merge_columns(self, representation: Optional[str]) -> list[str]:
        columns = [
            *self.unique_site_id_keys,
            "forecast_reference_time",
            "forecast_period",
        ]
        if representation is not None:
            columns.append(representation)
        return columns

    def _forecast_columns_to_load(
        self, representation: Optional[str], is_first_file: bool
    ) -> list[str]:
        columns = [*self._forecast_merge_columns(representation), "forecast"]

        # first parquet file - also load location_features and "time" for time_features
        if is_first_file:
            columns.extend(
                [
                    "time",
                    *self.features.location_feature_names,
                ]
            )
        return list(dict.fromkeys(columns))

    def _truth_columns_to_load(self) -> list[str]:
        return [
            *self.unique_site_id_keys,
            "time",
            "ob_value",
        ]

    def _read_parquet_files(
        self,
        forecast_table_path: pathlib.Path | str,
        truth_table_path: pathlib.Path | str,
        forecast_periods: list[int],  # TODO - move forecast_periods to __init__
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Read and reduce each forecast diagnostic before joining on forecast keys.

        Truth observations are loaded first, without deduplication, to constrain the
        forecast scans. If the target forecast is absent, (None, None) is returned
        even when the truth is empty. This assumes a common validity time for all members of
        each forecast key. Exact site/time matching remains in training preparation.
        Forecast duplicates keep their first row with a warning; forecast keys are
        validated after filtering.
        Args:
            forecast_table_path: Path to the forecast parquet file.
            truth_table_path: Path to the truth parquet file.
            forecast_periods: List of forecast periods in seconds.

        Returns:
            Tuple containing:
                - DataFrame containing one feature row per forecast key.
                - DataFrame containing the truth data.

        Raises:
            OSError: If the target forecast is present but the truth parquet file
                contains no data for the target diagnostic.
            ValueError: If the forecast parquet file does not contain the expected
                fields. Either "percentile" or "realization".
            ValueError: If the forecast parquet file does not contain the expected
                features.
            ValueError: If the truth parquet file does not contain the expected
                fields.
        """
        truth_filters = [[("diagnostic", "==", self.parquet_diagnostic_names[0])]]
        truth_df = self._read_and_normalise_parquet(
            truth_table_path,
            filters=truth_filters,
            schema=CalibrationSchemas.truth_schema(),
            columns=self._truth_columns_to_load(),
        )
        # build filters for parquet loading - forecast_reference_times and forecast_periods
        # TODO - move to functions
        forecast_reference_times = []
        for forecast_period in forecast_periods:
            # Load forecasts from parquet file filtering by diagnostic and forecast_reference_time.
            forecast_reference_times.extend(
                get_training_period_cycles(
                    self.cycletime, forecast_period, self.training_length
                )
            )
        forecast_reference_times = list(set(forecast_reference_times))
        parquet_files = sorted(Path(forecast_table_path).glob("**/*.parquet"))
        schema = CalibrationSchemas.forecast_schema(parquet_files)
        representation = "percentile" if "percentile" in schema.names else "realization"
        diagnostic_filters = [
            [
                [
                    ("diagnostic", "==", parquet_diagnostic_name),
                    ("forecast_reference_time", "in", forecast_reference_times),
                    ("forecast_period", "in", sorted(set(forecast_periods))),
                    ("experiment", "==", experiment),
                ]
            ]
            for parquet_diagnostic_name, experiment in zip(
                self.parquet_diagnostic_names, self.experiments
            )
        ]

        if truth_df.empty:
            # Missing forecasts mean there is nothing to train with, whatever the
            # truth contains. Only raise if forecasts exist but there is no truth.
            if not self._has_rows(forecast_table_path, diagnostic_filters[0], schema):
                return None, None
            raise OSError(
                f"The requested filepath {truth_table_path} does not contain the "
                f"requested contents: {truth_filters}"
            )
        observation_filter = self._observation_filter(truth_df, schema)

        forecast_df = None
        for filters, parquet_diagnostic_name, cf_name in zip(
            diagnostic_filters, self.parquet_diagnostic_names, self.cf_names
        ):
            columns_to_load = self._forecast_columns_to_load(
                representation=representation, is_first_file=forecast_df is None
            )

            df = self._read_and_normalise_parquet(
                forecast_table_path,
                filters=filters,
                schema=schema,
                columns=columns_to_load,
                observation_filter=observation_filter,
            )

            if df.empty:
                # No forecasts to train with, whether the target diagnostic is absent
                # or none of it matches the truth sites and validity times.
                if forecast_df is None:
                    return None, None
                if observation_filter is not None and self._has_rows(
                    forecast_table_path, filters, schema
                ):
                    msg = (
                        f"No rows of the parquet diagnostic {parquet_diagnostic_name} "
                        "match the sites and validity times of the truth data."
                    )
                else:
                    msg = (
                        "The requested parquet diagnostic name is not present in the "
                        f"forecast parquet file: {parquet_diagnostic_name}."
                    )
                raise ValueError(msg)

            df.rename(columns={"forecast": cf_name}, inplace=True)
            # validate forecast keys and representation, keep only first row in case of duplication and warn
            # apply configured aggregations when this diagnostic is an ensemble feature
            df = prepare_diagnostic_features(
                df,
                cf_name,
                self.features,
                calibration_target_name=self.calibration_target_name,
                transformation=self.transformation,
                pre_transform_addition=self.pre_transform_addition,
                unique_site_id_keys=self.unique_site_id_keys,
            )

            # first parquet file - no need to merge anything - assign to forecast_df
            if forecast_df is None:
                forecast_df = df
                continue

            # subsequent parquet files - need to merge into forecast_df
            forecast_key_columns = get_forecast_key_columns(self.unique_site_id_keys)
            forecast_df = add_feature_from_df_to_df(
                forecast_df,
                df,
                [column for column in df.columns if column not in forecast_key_columns],
                forecast_key_columns,
                validate="one_to_one",
            )

        # TODO - what is the index - is it helpful for the adding of features, can we reset earlier?
        forecast_df = forecast_df.reset_index(drop=True)

        return forecast_df, truth_df

    def process(
        self,
        file_paths: list[pathlib.Path | str],
    ) -> Optional[tuple[iris.cube.CubeList, pathlib.Path | str, pathlib.Path | str]]:
        """Load input files for training a Quantile Regression Random Forest (QRF)
        model. Two sources of input data must be provided: historical forecasts and
        historical truth data (to use in calibration).

        Args:
            file_paths (cli.inputpaths):
                A list of input paths containing:
                - The path to a Parquet file containing the truths to be used
                for calibration. The expected columns within the
                Parquet file are: ob_value, time, wmo_id, diagnostic, latitude,
                longitude and altitude.
                - The path to a Parquet file containing the forecasts to be used
                for calibration. The expected columns within the Parquet file are:
                forecast, forecast_period, forecast_reference_time, time,
                wmo_id, percentile, diagnostic, latitude, longitude, period, height,
                cf_name, units. Please note that the presence of a forecast_period
                column is used to separate the forecast parquet file from the truth
                parquet file.
                - Optionally, paths to NetCDF files containing additional predictors.

        Returns:
            Tuple containing:
                - DataFrame containing one feature row per forecast key, already
                  transformed and reduced for PrepareAndTrainQRF.
                - DataFrame containing the truth data.
                - List of cubes containing additional features.

            A tuple of (None, None, None) is returned if:
                - The quantile_forest package is not installed.
                - No parquet files are provided.
                - Either the forecast or truth parquet files are missing.

        """
        if not self.quantile_forest_installed:
            msg = "The quantile-forest package is not installed. Skipping training of Quantile Regression Random Forests."
            warnings.warn(msg)
            return None, None, None

        # identify ancillary cubes, forecast and truth parquets from inputs
        cube_inputs, parquets, _ = split_netcdf_parquet_pickle(file_paths)

        # If there are no parquet files, return None.
        if not parquets:
            msg = "No parquet files have been provided."
            warnings.warn(msg)
            return None, None, None

        forecast_table_path, truth_table_path = identify_parquet_type(parquets)

        # If either the forecast or truth parquet files are missing, return None.
        if not forecast_table_path or not truth_table_path:
            msg = "Both forecast and truth parquet files must be provided."
            warnings.warn(msg)
            return None, None, None

        # TODO - move to the init
        forecast_periods = self._parse_forecast_periods()
        forecast_df, truth_df = self._read_parquet_files(
            forecast_table_path, truth_table_path, forecast_periods
        )

        if forecast_df is None:
            msg = (
                "The forecast parquet files are empty after filtering, or contain no "
                "sites and validity times matching the truth data. "
                "Unable to train the Quantile Regression Random Forest model."
            )
            warnings.warn(msg)
            return None, None, None

        if cube_inputs is None:
            cube_inputs = iris.cube.CubeList()
        required_columns = set(self.features.input_feature_column_names)
        missing_features = (
            required_columns
            - set(forecast_df.columns)
            - {c.name() for c in cube_inputs}
        )

        if len(missing_features) > 0:
            msg = (
                "The features requested in the feature_config are absent from "
                "the forecast parquet file and the input cubes. "
                f"The missing fields are: {missing_features}."
            )
            raise ValueError(msg)
        return forecast_df, truth_df, cube_inputs


class PrepareAndTrainQRF(PostProcessingPlugin):
    """Plugin to prepare and train a Quantile Regression Random Forest (QRF) model."""

    def __init__(
        self,
        feature_config: dict[str, list[str]],
        target_cf_name: str,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        max_samples: Optional[float] = None,
        random_state: Optional[int] = None,
        transformation: Optional[str] = None,
        pre_transform_addition: float = 0,
        unique_site_id_keys: Union[list[str], str] = "wmo_id",
        **kwargs,
    ):
        """Initialise the PrepareAndTrainQRF plugin.

        Args:
            feature_config: Feature configuration defining the features to be used for
                Quantile Regression Random Forests.
            target_cf_name: A string containing the CF name of the forecast to be
                calibrated e.g. air_temperature.
            n_estimators: The number of trees in the forest.
            max_depth: The maximum depth of the trees.
            max_samples: The maximum number of samples to draw from the total number of
                samples to train each tree.
            random_state: Seed used by the random number generator.
            transformation: Transformation to be applied to the data before fitting.
            pre_transform_addition: Value to be added before transformation.
            unique_site_id_key: The names of the coordinates that uniquely identify
                each site, e.g. "wmo_id" or ["latitude", "longitude"].
            kwargs: Additional keyword arguments for the quantile regression model.
        """
        self.features = QRFFeatures.from_dict(feature_config)
        self.target_cf_name = target_cf_name
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_samples = max_samples
        self.random_state = random_state
        self.transformation = transformation
        self.pre_transform_addition = pre_transform_addition
        if isinstance(unique_site_id_keys, str):
            unique_site_id_keys = [unique_site_id_keys]
        self.unique_site_id_keys = unique_site_id_keys
        self.kwargs = kwargs
        self.quantile_forest_installed = quantile_forest_package_available()
        self.float_decimals = 4

    @staticmethod
    def _check_matching_times(
        forecast_df: pd.DataFrame, truth_df: pd.DataFrame
    ) -> list[pd.Timestamp]:
        """Find the intersecting times available within the forecast and truth
        DataFrames.

        Args:
            forecast_df: DataFrame containing the forecast data.
            truth_df: DataFrame containing the truth data.
        Returns:
            List of intersecting times as pandas Timestamp objects.
        """
        # Calling unique() on the time column is quicker than relying upon set() to
        # find the unique times.
        return list(
            set(forecast_df["time"].unique()).intersection(
                set(truth_df["time"].unique())
            )
        )

    def _add_static_features_from_cubes_to_df(
        self, forecast_df: pd.DataFrame, cube_inputs: iris.cube.CubeList
    ) -> pd.DataFrame:
        """Add features to the forecast DataFrame from cubes based on the feature
        configuration. Other features are expected to already be present in the
        forecast DataFrame.

        Args:
            forecast_df: DataFrame containing the forecast data.
            cube_inputs: List of cubes containing additional features.

        Returns:
            DataFrame with additional features added from the input cubes.
        """
        if cube_inputs is None or len(cube_inputs) == 0:
            return forecast_df

        for feature_name in self.features.ancillaries:
            constr = iris.Constraint(name=feature_name)
            # Static features can be provided either as a cube or as a column
            # in the forecast DataFrame.
            try:
                feature_cube = cube_inputs.extract_cube(constr)
            except iris.exceptions.ConstraintMismatchError:
                feature_cube = None
            if not feature_cube:
                continue
            forecast_df = add_static_feature_from_cube_to_df(
                forecast_df,
                feature_cube,
                feature_name,
                [*self.unique_site_id_keys],
                float_decimals=self.float_decimals,
            )
        return forecast_df

    def filter_bad_sites(
        self,
        forecast_df: pd.DataFrame,
        truth_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Keep valid truth rows and forecast/truth rows matching by site and time.

        Truth rows with missing observations or site identifiers are removed.
        Forecast and truth rows are then restricted to site/time pairs present in
        both DataFrames.

        Args:
            forecast_df: DataFrame containing the forecast data with features.
            truth_df: DataFrame containing the truth data.

        Returns:
            Tuple containing the filtered forecast and truth DataFrames.

        Raises:
            ValueError: If the truth DataFrame is empty after removing incomplete
                rows or after matching site/time pairs.
        """
        truth_df.dropna(subset=["ob_value"] + [*self.unique_site_id_keys], inplace=True)

        if truth_df.empty:
            msg = "Empty truth DataFrame after removing NaNs."
            raise ValueError(msg)

        # Match by site and time, building indexes from only the required key columns.
        match_columns = [*self.unique_site_id_keys, "time"]

        # Creating two MultiIndexes and creating masks using pd.MultiIndex.from_frame() has a MUCH smaller memory footprint than
        #   the original implementation that used df.set_index().index
        forecast_index = pd.MultiIndex.from_frame(forecast_df[match_columns])
        truth_index = pd.MultiIndex.from_frame(truth_df[match_columns])

        forecast_mask = forecast_index.isin(truth_index)
        truth_mask = truth_index.isin(forecast_index)
        forecast_df = forecast_df.loc[forecast_mask]
        truth_df = truth_df.loc[truth_mask]

        if truth_df.empty:
            msg = (
                "Empty truth DataFrame after finding the intersection of sites "
                "and times between the truth DataFrame and the forecast DataFrame."
            )
            raise ValueError(msg)

        return forecast_df, truth_df

    def process(
        self,
        forecast_df: pd.DataFrame,
        truth_df: pd.DataFrame,
        cube_inputs: Optional[iris.cube.CubeList] = None,
        *,
        features_prepared: bool = True,
    ) -> Optional[tuple[RandomForestQuantileRegressor, str, float]]:
        """Load input files and train a Quantile Regression Random Forest (QRF)
        model. This model can be applied later to calibrate the forecast. Two sources
        of input data must be provided: historical forecasts and historical truth data
        (to use in calibration). The model is output as a pickle file.

        Args:
            forecast_df: DataFrame containing the forecast data.
            truth_df: DataFrame containing the truth data.
            cube_inputs: List of cubes containing additional features.
            features_prepared: Inputs have one row per forecast key as returned by
                LoadForTrainQRF by default. Transformation settings must match that
                loader. Set False only when supplying member-level data directly.

        Returns: A tuple containing:
            - The trained RandomForestQuantileRegressor model.
            - The transformation applied to the data before fitting.
            - The value added before transformation.

        Raises:
            ValueError: If there are no matching times between the forecast and truth
                data.
        """
        if not self.quantile_forest_installed:
            return None, None, None

        intersecting_times = self._check_matching_times(forecast_df, truth_df)
        if len(intersecting_times) == 0:
            msg = (
                "No matching times between the forecast and truth data. "
                "Unable to train the Quantile Regression Random Forest model."
            )
            warnings.warn(msg)
            return None, None, None

        forecast_df = self._add_static_features_from_cubes_to_df(
            forecast_df, cube_inputs
        )
        forecast_df, truth_df = self.filter_bad_sites(forecast_df, truth_df)

        result = TrainQuantileRegressionRandomForests(
            target_name=self.target_cf_name,
            features=self.features,
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            max_samples=self.max_samples,
            random_state=self.random_state,
            transformation=self.transformation,
            pre_transform_addition=self.pre_transform_addition,
            unique_site_id_keys=self.unique_site_id_keys,
            **self.kwargs,
        )(forecast_df, truth_df, features_prepared=features_prepared)

        # Create a tuple that returns the model, transformation and
        # pre_transform_addition to allow these to be saved together.
        return (result, self.transformation, self.pre_transform_addition)
