# (C) Crown Copyright, Met Office. All rights reserved.
#
# This file is part of 'IMPROVER' and is released under the BSD 3-Clause license.
# See LICENSE in the root of the repository for full licensing details.
"""Helper functions for the Quantile Regression Random Forest unit tests."""

from typing import Optional, Union

import pandas as pd

from improver.calibration.dataframe_utilities import REPRESENTATION_COLUMNS
from improver.calibration.quantile_regression_random_forest import (
    QRFFeatures,
    get_forecast_key_columns,
    prepare_diagnostic_features,
)


def reduce_member_frame(
    df: pd.DataFrame,
    features: QRFFeatures,
    target_name: str,
    transformation: Optional[str] = None,
    pre_transform_addition: float = 0,
    unique_site_id_keys: Union[list[str], str] = "wmo_id",
) -> pd.DataFrame:
    """Reduce a DataFrame with a column for each diagnostic and a row for each
    member into one row per forecast key, as the loading plugins do.

    Each diagnostic column is reduced independently using
    prepare_diagnostic_features. All other columns, such as the time and
    ancillaries, are taken from the first row of each forecast key.

    Args:
        df: DataFrame of members, with a column for each diagnostic.
        features: Features to be used for QRF.
        target_name: Name of the diagnostic being calibrated.
        transformation: Transformation applied to the target diagnostic.
        pre_transform_addition: Value added before the transformation.
        unique_site_id_keys: The names of the coordinates that uniquely identify
            each site.

    Returns:
        DataFrame with one row per forecast key.
    """
    key_columns = get_forecast_key_columns(unique_site_id_keys)
    representations = [c for c in REPRESENTATION_COLUMNS if c in df.columns]
    diagnostics = [name for name in features.diagnostic_names if name in df.columns]
    metadata = [
        column
        for column in df.columns
        if column not in diagnostics and column not in representations
    ]
    reduced = df[metadata].drop_duplicates(key_columns).reset_index(drop=True)
    for diagnostic in diagnostics:
        diagnostic_df = prepare_diagnostic_features(
            df[[*key_columns, *representations, diagnostic]],
            diagnostic,
            features,
            target_name,
            transformation,
            pre_transform_addition,
            unique_site_id_keys,
        )
        reduced = reduced.merge(diagnostic_df, on=key_columns, how="left")
    return reduced
