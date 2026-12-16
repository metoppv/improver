# (C) Crown Copyright, Met Office. All rights reserved.
#
# This file is part of 'IMPROVER' and is released under the BSD 3-Clause license.
# See LICENSE in the root of the repository for full licensing details.
"""Tests for the SpatialMorphing plugin."""

import json
from unittest.mock import patch

import numpy as np
import pytest
from iris.cube import Cube, CubeList

from improver.clustering.realization_clustering import RealizationSelection
from improver.synthetic_data.set_up_test_cubes import set_up_variable_cube
from improver.utilities.spatial_morphing import (
    SpatialMorphing,
    SpatialMorphingSuppression,
)


def make_forecast_cube(model_id="uk_ens", n_realizations=2, base_value=0.0):
    """Create a forecast cube with a realization coordinate."""
    data = np.zeros((n_realizations, 5, 5), dtype=np.float32)
    for realization in range(n_realizations):
        data[realization, :, :] = base_value + realization

    cube = set_up_variable_cube(
        data,
        name="precipitation_accumulation",
        units="mm",
        spatial_grid="equalarea",
        realizations=np.arange(n_realizations),
    )
    cube.attributes["mosg__model_configuration"] = model_id
    return cube


def make_cluster_cube():
    """Create a mock cluster cube with mapping attributes."""
    cube = set_up_variable_cube(
        np.zeros((5, 5), dtype=np.float32),
        name="clustering_result",
        units="1",
        spatial_grid="equalarea",
    )

    cube.attributes["primary_input_realization_to_cluster_medoid"] = json.dumps(
        {"0": 0, "1": 1, "17": 8}
    )

    secondary_map = {
        "uk_ens": {
            "0": [{"realization": 0, "forecast_periods": [22500]}],
            "1": [{"realization": 1, "forecast_periods": [22500]}],
            "17": [{"realization": 3, "forecast_periods": [3600, 21600]}],
        }
    }
    cube.attributes["secondary_input_realizations_to_clusters"] = json.dumps(
        secondary_map
    )

    cube.attributes["cluster_sources"] = json.dumps(
        {
            "0": {"uk_ens": [22500]},
            "1": {"uk_ens": [22500]},
            "17": {"uk_ens": [43200], "uk_det": [3600, 21600]},
        }
    )
    return cube


def make_transitions():
    """Create a representative explicit transition definition."""
    return {
        "transitions": [
            {
                "source_a": "uk_det",
                "source_b": "uk_ens",
                "start_forecast_period_minutes": 300,
                "end_forecast_period_minutes": 420,
            }
        ]
    }


def make_transition_cluster_cube():
    """Create cluster metadata for a uk_det->uk_ens transition case."""
    cluster_cube = set_up_variable_cube(
        np.zeros((5, 5), dtype=np.float32),
        name="clustering_result",
        units="1",
        spatial_grid="equalarea",
    )
    cluster_cube.attributes["primary_input_realization_to_cluster_medoid"] = json.dumps(
        {"17": 8}
    )
    cluster_cube.attributes["secondary_input_realizations_to_clusters"] = json.dumps(
        {
            "uk_det": {"17": [{"realization": 3, "forecast_periods": [3600, 21600]}]},
            "uk_ens": {
                "17": [
                    {
                        "realization": 11,
                        "forecast_periods": [
                            43200,
                            86400,
                            129600,
                            172800,
                            216000,
                            259200,
                            302400,
                            345600,
                            388800,
                            432000,
                        ],
                    }
                ]
            },
        }
    )
    cluster_cube.attributes["cluster_sources"] = json.dumps(
        {"17": {"uk_det": [3600, 21600], "uk_ens": [43200]}}
    )
    return cluster_cube


def make_transition_source_cubes_with_convective_hotspot():
    """Create source cubes where selected realizations contain a convective hotspot."""
    det_cube = make_forecast_cube(model_id="uk_det", n_realizations=24, base_value=0.0)
    ens_cube = make_forecast_cube(model_id="uk_ens", n_realizations=24, base_value=0.0)

    det_cube.data[3, :, :] = 0.0
    ens_cube.data[11, :, :] = 0.0
    det_cube.data[3, 2, 2] = 60.0
    ens_cube.data[11, 2, 2] = 100.0

    return det_cube, ens_cube


def make_precip_2d_cube(data, model_id="test_model"):
    """Create a 2D precipitation cube for direct suppression tests."""
    cube = set_up_variable_cube(
        np.asarray(data, dtype=np.float32),
        name="precipitation_accumulation",
        units="mm",
        spatial_grid="equalarea",
    )
    cube.attributes["mosg__model_configuration"] = model_id
    return cube


# ============================================================================
# Initialization tests
# ============================================================================


@pytest.mark.parametrize(
    "forecast_period,cluster_number",
    [(22500, 0), (22500, 1), (3600, 0)],
)
def test_init_with_required_parameters(forecast_period, cluster_number):
    """Test initialization with required parameters."""
    plugin = SpatialMorphing(
        forecast_period=forecast_period,
        cluster_number=cluster_number,
    )
    assert plugin.forecast_period == forecast_period
    assert plugin.cluster_number == cluster_number
    assert plugin.model_id_attr == "mosg__model_configuration"
    assert plugin.cycletime is None
    assert plugin.transitions == []


def test_init_with_optional_parameters():
    """Test initialization with optional parameters."""
    plugin = SpatialMorphing(
        forecast_period=22500,
        cluster_number=0,
        cycletime="20240203T0000Z",
        selection_attr="realization_selection_method",
        selection_attr_value="cluster_medoid",
        transitions=make_transitions(),
        model_path="/path/to/model",
        scaling="log10",
    )
    assert plugin.forecast_period == 22500
    assert plugin.cluster_number == 0
    assert plugin.cycletime == "20240203T0000Z"
    assert plugin.selection_attr == "realization_selection_method"
    assert plugin.selection_attr_value == "cluster_medoid"
    assert plugin.transitions == [
        {
            "source_a": "uk_det",
            "source_b": "uk_ens",
            "start_forecast_period_seconds": 18000,
            "end_forecast_period_seconds": 25200,
        }
    ]
    assert plugin.model_path == "/path/to/model"
    assert plugin.scaling == "log10"


def test_init_invalid_cycletime_format():
    """Test that invalid cycletime format raises error."""
    with pytest.raises(
        ValueError,
        match="cycletime 'invalid_format' is not in the expected format",
    ):
        SpatialMorphing(
            forecast_period=22500,
            cluster_number=0,
            cycletime="invalid_format",
        )


def test_init_invalid_morphing_method():
    """Test invalid morphing backend selection raises a ValueError."""
    with pytest.raises(ValueError, match="morphing_method"):
        SpatialMorphing(forecast_period=22500, cluster_number=0, morphing_method="bad")


def test_init_selects_all_stages_when_suppression_is_enabled():
    """Enabling suppression without a stage list selects all stages."""
    plugin = SpatialMorphing(
        forecast_period=22500,
        cluster_number=0,
        apply_suppression=True,
    )

    assert plugin._suppression_plugin.suppression_stages == (
        "weak_signal",
        "convective",
        "upper_tail",
    )


@pytest.mark.parametrize("suppression_stages", [[], ("", " ")])
def test_init_rejects_empty_stages_when_suppression_is_enabled(suppression_stages):
    """Raise an error if suppression is enabled with an empty stage list."""
    with pytest.raises(
        ValueError, match="suppression_stages must contain at least one stage name"
    ):
        SpatialMorphing(
            forecast_period=22500,
            cluster_number=0,
            apply_suppression=True,
            suppression_stages=suppression_stages,
        )


def test_init_invalid_transition_weights_scheme():
    """Test invalid transition weight scheme raises a ValueError."""
    with pytest.raises(
        ValueError,
        match="transition_weights_scheme must be 'linear' or 'smoothstep'",
    ):
        SpatialMorphing(
            forecast_period=22500,
            cluster_number=0,
            transition_weights_scheme="bad",
        )


@pytest.mark.parametrize(
    "transitions,error_match",
    [
        ({"bad": []}, "transitions dictionary"),
        ({"transitions": [{}]}, "missing required keys"),
        (
            {
                "transitions": [
                    {
                        "source_a": "uk_det",
                        "source_b": "uk_ens",
                        "start_forecast_period_minutes": 420,
                        "end_forecast_period_minutes": 300,
                    }
                ]
            },
            "start < end",
        ),
    ],
)
def test_init_invalid_transitions(transitions, error_match):
    """Test that invalid transition definitions raise errors."""
    with pytest.raises(ValueError, match=error_match):
        SpatialMorphing(
            forecast_period=22500,
            cluster_number=0,
            transitions=transitions,
        )


def test_init_creates_selection_helper():
    """Test that initialization creates RealizationSelection helper."""
    plugin = SpatialMorphing(
        forecast_period=22500,
        cluster_number=0,
    )
    assert isinstance(plugin._selection_helper, RealizationSelection)
    assert plugin._selection_helper.forecast_period == 22500


def test_find_active_transition_returns_matching_entry():
    """Test active transition lookup uses explicit bounds."""
    plugin = SpatialMorphing(
        forecast_period=22500,
        cluster_number=0,
        transitions=make_transitions(),
    )
    assert plugin._find_active_transition(22500) == {
        "source_a": "uk_det",
        "source_b": "uk_ens",
        "start_forecast_period_seconds": 18000,
        "end_forecast_period_seconds": 25200,
    }


def test_get_cluster_available_source_names_filters_to_cluster_sources():
    """Only sources valid for the selected cluster are returned."""
    plugin = SpatialMorphing(
        forecast_period=10800,
        cluster_number=17,
        transitions={
            "transitions": [
                {
                    "source_a": "nc_det uk_det",
                    "source_b": "uk_det",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 240,
                },
                {
                    "source_a": "nc_det uk_det",
                    "source_b": "uk_ens",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 240,
                },
            ]
        },
    )

    det_cube = make_forecast_cube(model_id="uk_det", n_realizations=2)
    ens_cube = make_forecast_cube(model_id="uk_ens", n_realizations=2)
    cluster_cube = make_cluster_cube()
    cluster_sources = json.loads(cluster_cube.attributes["cluster_sources"])
    cluster_sources["17"] = {"uk_ens": [3600, 21600]}
    cluster_cube.attributes["cluster_sources"] = json.dumps(cluster_sources)

    available = plugin._get_cluster_available_source_names(
        CubeList([det_cube, ens_cube]),
        cluster_cube,
        cluster_number=17,
    )
    assert available == {"uk_ens"}


def test_get_cluster_available_source_names_uses_active_source_boundaries():
    """Source availability should be resolved from forecast-period boundaries."""
    plugin = SpatialMorphing(
        forecast_period=21600,
        cluster_number=17,
        transitions={
            "transitions": [
                {
                    "source_a": "nc_det uk_det",
                    "source_b": "uk_det",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 240,
                }
            ]
        },
    )

    nc_det_cube = make_forecast_cube(model_id="nc_det uk_det", n_realizations=2)
    det_cube = make_forecast_cube(model_id="uk_det", n_realizations=2)
    ens_cube = make_forecast_cube(model_id="uk_ens", n_realizations=2)
    cluster_cube = make_cluster_cube()
    cluster_sources = json.loads(cluster_cube.attributes["cluster_sources"])
    cluster_sources["17"] = {
        "ecgl_ens": [648000, 691200],
        "gl_ens": [388800, 432000],
        "uk_ens": [43200, 86400, 129600, 172800, 216000, 259200],
        "uk_det": [21600],
        "nc_det uk_det": [3600],
    }
    cluster_cube.attributes["cluster_sources"] = json.dumps(cluster_sources)

    available = plugin._get_cluster_available_source_names(
        CubeList([nc_det_cube, det_cube, ens_cube]),
        cluster_cube,
        cluster_number=17,
    )
    assert available == {"nc_det uk_det", "uk_det"}


def test_get_cluster_available_source_names_disambiguates_overlapping_transitions():
    """Forecast-period filtering avoids ambiguous overlap transition matching.

    This regression demonstrates why get_active_source_names_for_forecast_period
    is required. With cluster-only source filtering, the available source set for
    this cluster includes "nc_det uk_det", "uk_det" and "uk_ens" at T+6, so both
    overlapping transitions are compatible and transition selection is ambiguous.
    When forecast-period-aware filtering is used, the available set is reduced to
    the active pair ("nc_det uk_det", "uk_det"), leaving a single valid
    transition.
    """
    plugin = SpatialMorphing(
        forecast_period=21600,
        cluster_number=17,
        transitions={
            "transitions": [
                {
                    "source_a": "nc_det uk_det",
                    "source_b": "uk_det",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 420,
                },
                {
                    "source_a": "nc_det uk_det",
                    "source_b": "uk_ens",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 420,
                },
            ]
        },
    )

    nc_det_cube = make_forecast_cube(model_id="nc_det uk_det", n_realizations=2)
    det_cube = make_forecast_cube(model_id="uk_det", n_realizations=2)
    ens_cube = make_forecast_cube(model_id="uk_ens", n_realizations=2)
    forecast_cubes = CubeList([nc_det_cube, det_cube, ens_cube])

    cluster_cube = make_cluster_cube()
    cluster_sources = json.loads(cluster_cube.attributes["cluster_sources"])
    cluster_sources["17"] = {
        "ecgl_ens": [648000, 691200],
        "gl_ens": [388800, 432000],
        "uk_ens": [43200, 86400, 129600, 172800, 216000, 259200],
        "uk_det": [21600],
        "nc_det uk_det": [3600],
    }
    cluster_cube.attributes["cluster_sources"] = json.dumps(cluster_sources)

    # Simulate legacy cluster-only filtering: all cluster source labels present
    # on the input cubes are considered available, regardless of forecast period.
    naive_available_source_names = {
        source_name
        for source_name in cluster_sources["17"]
        if source_name
        in {
            cube.attributes.get(plugin.model_id_attr)
            for cube in forecast_cubes
            if cube.attributes.get(plugin.model_id_attr) is not None
        }
    }

    with pytest.raises(ValueError, match="Multiple compatible transitions remain"):
        plugin._find_active_transition(
            plugin.forecast_period,
            selected_source_name="nc_det uk_det",
            available_source_names=naive_available_source_names,
        )

    period_aware_available_source_names = plugin._get_cluster_available_source_names(
        forecast_cubes,
        cluster_cube,
        cluster_number=17,
    )
    transition = plugin._find_active_transition(
        plugin.forecast_period,
        selected_source_name="nc_det uk_det",
        available_source_names=period_aware_available_source_names,
    )
    assert period_aware_available_source_names == {"nc_det uk_det", "uk_det"}
    assert transition == {
        "source_a": "nc_det uk_det",
        "source_b": "uk_det",
        "start_forecast_period_seconds": 3600,
        "end_forecast_period_seconds": 25200,
    }


def test_get_cluster_available_source_names_raises_when_missing_metadata():
    """cluster_sources metadata is required for transition disambiguation."""
    plugin = SpatialMorphing(
        forecast_period=10800,
        cluster_number=17,
        transitions=make_transitions(),
    )

    det_cube = make_forecast_cube(model_id="uk_det", n_realizations=2)
    ens_cube = make_forecast_cube(model_id="uk_ens", n_realizations=2)
    cluster_cube = make_cluster_cube()
    cluster_cube.attributes.pop("cluster_sources")

    with pytest.raises(
        ValueError,
        match="cluster_sources metadata is required for transition matching",
    ):
        plugin._get_cluster_available_source_names(
            CubeList([det_cube, ens_cube]),
            cluster_cube,
            cluster_number=17,
        )


def test_get_cluster_available_source_names_raises_when_cluster_not_present():
    """Selected cluster must exist in cluster_sources metadata."""
    plugin = SpatialMorphing(
        forecast_period=10800,
        cluster_number=17,
        transitions=make_transitions(),
    )

    det_cube = make_forecast_cube(model_id="uk_det", n_realizations=2)
    ens_cube = make_forecast_cube(model_id="uk_ens", n_realizations=2)
    cluster_cube = make_cluster_cube()
    cluster_sources = json.loads(cluster_cube.attributes["cluster_sources"])
    cluster_sources.pop("17")
    cluster_cube.attributes["cluster_sources"] = json.dumps(cluster_sources)

    with pytest.raises(
        ValueError,
        match="cluster_sources metadata has no entry for cluster 17",
    ):
        plugin._get_cluster_available_source_names(
            CubeList([det_cube, ens_cube]),
            cluster_cube,
            cluster_number=17,
        )


def test_find_active_transition_uses_selected_source_to_disambiguate_overlaps():
    """Test overlapping transition windows are resolved by source context."""
    plugin = SpatialMorphing(
        forecast_period=21600,
        cluster_number=17,
        transitions={
            "transitions": [
                {
                    "source_a": "nc_det uk_det",
                    "source_b": "uk_det",
                    "start_forecast_period_minutes": 120,
                    "end_forecast_period_minutes": 240,
                },
                {
                    "source_a": "nc_det uk_det",
                    "source_b": "uk_ens",
                    "start_forecast_period_minutes": 120,
                    "end_forecast_period_minutes": 240,
                },
            ]
        },
    )

    assert plugin._find_active_transition(
        10800,
        "nc_det uk_det",
        available_source_names={"uk_det"},
    ) == {
        "source_a": "nc_det uk_det",
        "source_b": "uk_det",
        "start_forecast_period_seconds": 7200,
        "end_forecast_period_seconds": 14400,
    }
    assert plugin._find_active_transition(
        10800,
        "nc_det uk_det",
        available_source_names={"uk_ens"},
    ) == {
        "source_a": "nc_det uk_det",
        "source_b": "uk_ens",
        "start_forecast_period_seconds": 7200,
        "end_forecast_period_seconds": 14400,
    }


@pytest.mark.parametrize(
    "available_source_names,expected_transition",
    [
        ({"uk_ens"}, None),
        (
            {"nc_det uk_det", "uk_ens"},
            {
                "source_a": "nc_det uk_det",
                "source_b": "uk_ens",
                "start_forecast_period_seconds": 3600,
                "end_forecast_period_seconds": 14400,
            },
        ),
    ],
)
def test_find_active_transition_depends_on_available_source_names(
    available_source_names, expected_transition
):
    """Transitions are only active when a usable partner source is available.

    At T+3 the active windows include both "nc_det uk_det -> uk_det" and
    "nc_det uk_det -> uk_ens". When the available-source set is just
    {"uk_ens"}, there is no partner source to morph against, so the transition is
    rejected. When the parent source is also present, the transition to uk_ens is
    valid and selected.
    """
    plugin = SpatialMorphing(
        forecast_period=10800,
        cluster_number=17,
        transitions={
            "transitions": [
                {
                    "source_a": "nc_det uk_det",
                    "source_b": "uk_det",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 240,
                },
                {
                    "source_a": "nc_det uk_det",
                    "source_b": "uk_ens",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 240,
                },
            ]
        },
    )

    assert (
        plugin._find_active_transition(
            10800,
            "uk_ens",
            available_source_names=available_source_names,
        )
        == expected_transition
    )


@pytest.mark.parametrize(
    "start_minutes,end_minutes",
    [
        (168, 180),
        (60, 120),
    ],
)
def test_find_active_transition_returns_none_for_no_op_cases(
    start_minutes, end_minutes
):
    """Transitions should return None when the period is inactive or unusable.

    This covers the two distinct cases that are intentionally treated as
    "skip-morphing" behaviour within ``_find_active_transition``:

    * the requested forecast period is outside any configured transition window, so
      there is no active transition at all; or
    * a transition window is active, but neither source in the configured pair is
      present in the supplied input set, so there is no valid morphing partner to
      apply.

    In both situations the function should return ``None`` rather than raise an
    exception, because the caller can then keep the current source and skip the
    morphing step without incorrectly treating a missing transition as a hard
    configuration error.
    """
    plugin = SpatialMorphing(
        forecast_period=10800,
        cluster_number=17,
        transitions={
            "transitions": [
                {
                    "source_a": "gl_ens",
                    "source_b": "ecgl_ens",
                    "start_forecast_period_minutes": start_minutes,
                    "end_forecast_period_minutes": end_minutes,
                }
            ]
        },
    )

    assert (
        plugin._find_active_transition(
            10800,
            "ecgl_ens",
            available_source_names={"uk_det"},
        )
        is None
    )


def test_find_active_transition_returns_none_when_multiple_active_windows_are_unusable():
    """Multiple active transitions should skip morphing when none are usable."""
    plugin = SpatialMorphing(
        forecast_period=10800,
        cluster_number=17,
        transitions={
            "transitions": [
                {
                    "source_a": "gl_ens",
                    "source_b": "ecgl_ens",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 180,
                },
                {
                    "source_a": "uk_ens",
                    "source_b": "ecgl_ens",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 180,
                },
            ]
        },
    )

    assert (
        plugin._find_active_transition(
            10800,
            "ecgl_ens",
            available_source_names={"uk_det"},
        )
        is None
    )


@pytest.mark.parametrize(
    "transitions",
    [
        {
            "transitions": [
                {
                    "source_a": "nc_det uk_det",
                    "source_b": "uk_det",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 240,
                },
                {
                    "source_a": "nc_det uk_det",
                    "source_b": "uk_ens",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 240,
                },
            ]
        },
        {
            "transitions": [
                {
                    "source_a": "gl_ens",
                    "source_b": "ecgl_ens",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 180,
                },
                {
                    "source_a": "uk_ens",
                    "source_b": "ecgl_ens",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 180,
                },
            ]
        },
    ],
)
def test_find_active_transition_returns_none_when_active_window_has_no_usable_partner(
    transitions,
):
    """An active transition should be skipped when none of its source pairs are usable."""
    plugin = SpatialMorphing(
        forecast_period=10800,
        cluster_number=17,
        transitions=transitions,
    )

    assert (
        plugin._find_active_transition(
            10800,
            "uk_ens",
            available_source_names={"uk_det"},
        )
        is None
    )


def test_process_raises_on_ambiguous_transition_selection():
    """Test the public process() interface rejects overlapping transition matches."""
    det_cube = make_forecast_cube(
        model_id="uk_det", n_realizations=24, base_value=100.0
    )
    ens_cube = make_forecast_cube(
        model_id="uk_ens", n_realizations=24, base_value=200.0
    )

    cluster_cube = set_up_variable_cube(
        np.zeros((5, 5), dtype=np.float32),
        name="clustering_result",
        units="1",
        spatial_grid="equalarea",
    )
    cluster_cube.attributes["primary_input_realization_to_cluster_medoid"] = json.dumps(
        {"17": 8}
    )
    cluster_cube.attributes["secondary_input_realizations_to_clusters"] = json.dumps(
        {
            "uk_det": {"17": [{"realization": 3, "forecast_periods": [3600, 21600]}]},
            "uk_ens": {"17": [{"realization": 11, "forecast_periods": [3600, 21600]}]},
        }
    )
    cluster_cube.attributes["cluster_sources"] = json.dumps(
        {"17": {"uk_det": [3600, 21600], "uk_ens": [3600, 21600]}}
    )

    plugin = SpatialMorphing(
        forecast_period=10800,
        cluster_number=17,
        transitions={
            "transitions": [
                {
                    "source_a": "uk_det",
                    "source_b": "uk_ens",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 240,
                },
                {
                    "source_a": "uk_ens",
                    "source_b": "uk_det",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 240,
                },
            ]
        },
        model_path="/apath/to/model",
    )

    with pytest.raises(ValueError, match="Multiple compatible transitions remain"):
        plugin.process(det_cube, ens_cube, cluster_cube)


@pytest.mark.parametrize(
    "forecast_period,expected_weight",
    [
        (18000, 0.0),
        (21600, 0.5),
        (25200, 1.0),
        (30000, 1.0),
    ],
)
def test_calculate_transition_weight(forecast_period, expected_weight):
    """Test weight calculation from explicit start/end transition bounds."""
    weight = SpatialMorphing._calculate_transition_weight(forecast_period, 18000, 25200)
    assert np.isclose(weight, expected_weight)


# ============================================================================
# Process method tests - PUBLIC INTERFACE
# ============================================================================


def test_process_requires_cluster_cube():
    """Test that process() raises ValueError if cluster cube missing."""
    plugin = SpatialMorphing(forecast_period=22500, cluster_number=0)
    forecast_cube = make_forecast_cube()
    with pytest.raises(ValueError, match="No cluster cube found in input cubes"):
        plugin.process(forecast_cube)


def test_process_requires_forecast_cubes():
    """Test that process() raises ValueError if no forecast cubes."""
    plugin = SpatialMorphing(forecast_period=22500, cluster_number=0)
    cluster_cube = make_cluster_cube()
    with pytest.raises(ValueError, match="No forecast cubes found in input cubes"):
        plugin.process(cluster_cube)


def test_process_returns_single_cube():
    """Test that process() returns a single Cube (not CubeList)."""
    plugin = SpatialMorphing(forecast_period=22500, cluster_number=0)
    result = plugin.process(make_forecast_cube(model_id="uk_ens"), make_cluster_cube())
    assert isinstance(result, Cube)
    assert not isinstance(result, CubeList)


def test_process_output_has_cluster_realization():
    """Test that output cube has realization set to cluster_number."""
    plugin = SpatialMorphing(forecast_period=22500, cluster_number=0)
    result = plugin.process(make_forecast_cube(model_id="uk_ens"), make_cluster_cube())
    assert result.coords("realization")
    np.testing.assert_array_equal(result.coord("realization").points, [0])
    assert json.loads(result.attributes["expected_forecast_contributors"]) == [
        {"source": "uk_ens", "realization": 0, "weight": 1.0}
    ]
    assert json.loads(result.attributes["actual_forecast_contributors"]) == [
        {"source": "uk_ens", "realization": 0, "weight": 1.0}
    ]


def test_process_adds_selection_attr():
    """Test that selection_attr is added to output when requested."""
    plugin = SpatialMorphing(
        forecast_period=22500,
        cluster_number=0,
        selection_attr="realization_selection_method",
        selection_attr_value="spatial_morphing_blend",
    )
    result = plugin.process(make_forecast_cube(model_id="uk_ens"), make_cluster_cube())
    assert result.attributes["realization_selection_method"] == "spatial_morphing_blend"


@pytest.mark.parametrize("cluster_number", [0, 1])
def test_process_with_multiple_clusters(cluster_number):
    """Test processing different cluster numbers."""
    plugin = SpatialMorphing(forecast_period=22500, cluster_number=cluster_number)
    result = plugin.process(
        make_forecast_cube(model_id="uk_ens", n_realizations=2), make_cluster_cube()
    )
    assert isinstance(result, Cube)
    np.testing.assert_array_equal(result.coord("realization").points, [cluster_number])


def test_process_falls_back_to_available_source_when_requested_model_missing():
    """Test the plugin falls back to an available source if the mapped source is absent."""
    cluster_cube = set_up_variable_cube(
        np.zeros((5, 5), dtype=np.float32),
        name="clustering_result",
        units="1",
        spatial_grid="equalarea",
    )
    cluster_cube.attributes["primary_input_realization_to_cluster_medoid"] = json.dumps(
        {"17": 8}
    )
    cluster_cube.attributes["secondary_input_realizations_to_clusters"] = json.dumps(
        {
            "uk_det": {"17": [{"realization": 3, "forecast_periods": [3600, 21600]}]},
            "uk_ens": {
                "17": [
                    {
                        "realization": 11,
                        "forecast_periods": [43200, 86400, 129600, 172800],
                    }
                ]
            },
        }
    )
    cluster_cube.attributes["cluster_sources"] = json.dumps(
        {"17": {"uk_ens": [43200], "uk_det": [3600, 21600]}}
    )

    plugin = SpatialMorphing(
        forecast_period=21600,
        cluster_number=17,
        transitions=make_transitions(),
    )
    uk_ens_cube = make_forecast_cube(
        model_id="uk_ens", n_realizations=24, base_value=200.0
    )

    result = plugin.process(uk_ens_cube, cluster_cube)

    assert result.coord("realization").points.tolist() == [17]
    np.testing.assert_allclose(result.data, 200.0 + 11, rtol=1e-6)


@pytest.mark.parametrize(
    "transitions",
    [
        {
            "transitions": [
                {
                    "source_a": "gl_ens",
                    "source_b": "ecgl_ens",
                    "start_forecast_period_minutes": 168,
                    "end_forecast_period_minutes": 180,
                }
            ]
        },
        {
            "transitions": [
                {
                    "source_a": "gl_ens",
                    "source_b": "ecgl_ens",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 180,
                },
                {
                    "source_a": "uk_ens",
                    "source_b": "ecgl_ens",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 180,
                },
            ]
        },
    ],
)
def test_process_skips_morphing_when_no_transition_is_usable(transitions):
    """Skip morphing when the active transition pair is unusable.

    Concrete example: the transition window says ``A -> B`` is active, but the
    cluster metadata and available inputs do not actually include ``A`` or ``B``.
    In that case there is no usable transition partner for this run, so the
    method should skip morphing and keep the already selected source (for example
    ``C``) rather than raising an error. This is distinct from a genuine
    ambiguity, where multiple valid transitions remain and we still raise an error. The
    result stays at the original source value: ``50 + 0`` because the input cube
    is built with a base value of 50 and the selected realization is 0.
    """
    cluster_cube = set_up_variable_cube(
        np.zeros((5, 5), dtype=np.float32),
        name="clustering_result",
        units="1",
        spatial_grid="equalarea",
    )
    cluster_cube.attributes["primary_input_realization_to_cluster_medoid"] = json.dumps(
        {"17": 0}
    )
    cluster_cube.attributes["secondary_input_realizations_to_clusters"] = json.dumps(
        {
            "uk_det": {"17": [{"realization": 0, "forecast_periods": [3600, 21600]}]},
        }
    )
    # The cluster metadata only lists uk_det as available for this cluster. The
    # configured transition(s) reference other source names, so no transition pair
    # is actually usable here.
    cluster_cube.attributes["cluster_sources"] = json.dumps(
        {"17": {"uk_det": [3600, 21600]}}
    )

    plugin = SpatialMorphing(
        forecast_period=10800,
        cluster_number=17,
        transitions=transitions,
    )
    # The configured transition(s) are active at this forecast period, but the
    # pair they reference is not present in the available inputs. The expected
    # behavior is to skip morphing and keep the selected source.
    det_cube = make_forecast_cube(model_id="uk_det", n_realizations=2, base_value=50.0)

    result = plugin.process(det_cube, cluster_cube)

    assert result.coord("realization").points.tolist() == [17]
    # The selected source is still uk_det and its realization index is 0, so the
    # value remains the original 50 + 0.
    np.testing.assert_allclose(result.data, 50.0 + 0, rtol=1e-6)


def test_process_keeps_fallback_source_when_transition_pair_is_absent():
    """Keep the valid fallback source when the transition pair is present in metadata
    but not supplied.

    This is distinct from the previous test: here the cluster metadata explicitly
    lists ``uk_det``, ``uk_ens`` and ``ecgl_ens`` as valid sources for the cluster,
    and the active transition window is ``uk_det -> uk_ens``. The key difference is
    that the plugin input only contains ``ecgl_ens``. In this case we should keep
    the supplied fallback source rather than attempting morphing against the
    unavailable pair. The expected value is ``300 + 12`` because the ``ecgl_ens``
    cube is built with a base value of 300 and the selected realization for this
    cluster is 12.
    """
    cluster_cube = set_up_variable_cube(
        np.zeros((5, 5), dtype=np.float32),
        name="clustering_result",
        units="1",
        spatial_grid="equalarea",
    )
    cluster_cube.attributes["primary_input_realization_to_cluster_medoid"] = json.dumps(
        {"17": 8}
    )
    cluster_cube.attributes["secondary_input_realizations_to_clusters"] = json.dumps(
        {
            "uk_det": {"17": [{"realization": 3, "forecast_periods": [3600, 21600]}]},
            "uk_ens": {"17": [{"realization": 11, "forecast_periods": [3600, 21600]}]},
            "ecgl_ens": {
                "17": [{"realization": 12, "forecast_periods": [3600, 21600]}]
            },
        }
    )
    # The cluster metadata explicitly contains the transition sources; the
    # distinction is that the plugin is only given ecgl_ens as an input, so the
    # uk_det -> uk_ens pair itself is not usable for this run.
    cluster_cube.attributes["cluster_sources"] = json.dumps(
        {
            "17": {
                "uk_det": [3600, 21600],
                "uk_ens": [3600, 21600],
                "ecgl_ens": [3600, 21600],
            }
        }
    )

    plugin = SpatialMorphing(
        forecast_period=10800,
        cluster_number=17,
        transitions={
            "transitions": [
                {
                    "source_a": "uk_det",
                    "source_b": "uk_ens",
                    "start_forecast_period_minutes": 60,
                    "end_forecast_period_minutes": 180,
                }
            ]
        },
    )
    # The active transition is defined as uk_det -> uk_ens, but the plugin input
    # only contains ecgl_ens, so the fallback source must be retained instead of
    # trying to morph between the unavailable transition pair.
    ecgl_ens_cube = make_forecast_cube(
        model_id="ecgl_ens", n_realizations=24, base_value=300.0
    )

    result = plugin.process(ecgl_ens_cube, cluster_cube)

    assert result.coord("realization").points.tolist() == [17]
    # The chosen fallback source is ecgl_ens and the realization assigned for this
    # cluster is 12, so the value is 300 + 12.
    np.testing.assert_allclose(result.data, 300.0 + 12, rtol=1e-6)


def test_process_falls_back_when_requested_realization_is_missing_from_available_source():
    """Test the plugin falls back when a source exists but the requested realization is invalid."""
    cluster_cube = set_up_variable_cube(
        np.zeros((5, 5), dtype=np.float32),
        name="clustering_result",
        units="1",
        spatial_grid="equalarea",
    )
    cluster_cube.attributes["primary_input_realization_to_cluster_medoid"] = json.dumps(
        {"0": 8}
    )
    cluster_cube.attributes["secondary_input_realizations_to_clusters"] = json.dumps(
        {
            "gl_ens": {"0": [{"realization": 28, "forecast_periods": [519300]}]},
            "ecgl_ens": {"0": [{"realization": 12, "forecast_periods": [519300]}]},
        }
    )
    cluster_cube.attributes["cluster_sources"] = json.dumps(
        {"0": {"gl_ens": [519300], "ecgl_ens": [519300]}}
    )

    plugin = SpatialMorphing(forecast_period=519300, cluster_number=0)
    gl_ens_cube = make_forecast_cube(
        model_id="gl_ens", n_realizations=20, base_value=200.0
    )
    ecgl_ens_cube = make_forecast_cube(
        model_id="ecgl_ens", n_realizations=30, base_value=300.0
    )

    result = plugin.process(gl_ens_cube, ecgl_ens_cube, cluster_cube)

    np.testing.assert_array_equal(result.coord("realization").points, [0])
    np.testing.assert_allclose(result.data, 300.0 + 12, rtol=1e-6)


def test_process_warns_on_fallback_and_records_provenance():
    """Warn when the chosen source/realization is unavailable and record fallback use."""
    cluster_cube = set_up_variable_cube(
        np.zeros((5, 5), dtype=np.float32),
        name="clustering_result",
        units="1",
        spatial_grid="equalarea",
    )
    cluster_cube.attributes["primary_input_realization_to_cluster_medoid"] = json.dumps(
        {"0": 8}
    )
    cluster_cube.attributes["secondary_input_realizations_to_clusters"] = json.dumps(
        {
            "uk_ens": {"0": [{"realization": 17, "forecast_periods": [519300]}]},
            "ecgl_ens": {"0": [{"realization": 12, "forecast_periods": [519300]}]},
            "gl_ens": {"0": [{"realization": 28, "forecast_periods": [519300]}]},
        }
    )
    cluster_cube.attributes["cluster_sources"] = json.dumps(
        {"0": {"uk_ens": [519300], "ecgl_ens": [519300], "gl_ens": [519300]}}
    )

    plugin = SpatialMorphing(forecast_period=519300, cluster_number=0)
    gl_ens_cube = make_forecast_cube(
        model_id="gl_ens", n_realizations=20, base_value=200.0
    )
    ecgl_ens_cube = make_forecast_cube(
        model_id="ecgl_ens", n_realizations=10, base_value=300.0
    )
    uk_ens_cube = make_forecast_cube(
        model_id="uk_ens", n_realizations=25, base_value=400.0
    )

    with pytest.warns(UserWarning, match="using fallback source 'uk_ens'"):
        result = plugin.process(gl_ens_cube, ecgl_ens_cube, uk_ens_cube, cluster_cube)

    assert json.loads(result.attributes["expected_forecast_contributors"]) == [
        {"source": "gl_ens", "realization": 28, "weight": 1.0}
    ]
    assert json.loads(result.attributes["actual_forecast_contributors"]) == [
        {"source": "uk_ens", "realization": 17, "weight": 1.0}
    ]
    np.testing.assert_array_equal(result.coord("realization").points, [0])
    np.testing.assert_allclose(result.data, 400.0 + 17, rtol=1e-6)


def test_process_fallback_rediagnoses_realization_from_primary_map_if_secondary_missing():
    """Use primary-map realization for fallback source when no secondary entry exists."""
    cluster_cube = set_up_variable_cube(
        np.zeros((5, 5), dtype=np.float32),
        name="clustering_result",
        units="1",
        spatial_grid="equalarea",
    )
    cluster_cube.attributes["primary_input_realization_to_cluster_medoid"] = json.dumps(
        {"0": 8}
    )
    cluster_cube.attributes["secondary_input_realizations_to_clusters"] = json.dumps(
        {
            "gl_ens": {"0": [{"realization": 28, "forecast_periods": [519300]}]},
        }
    )
    cluster_cube.attributes["cluster_sources"] = json.dumps(
        {"0": {"gl_ens": [519300], "ecgl_ens": [519300]}}
    )

    plugin = SpatialMorphing(forecast_period=519300, cluster_number=0)
    gl_ens_cube = make_forecast_cube(
        model_id="gl_ens", n_realizations=20, base_value=200.0
    )
    ecgl_ens_cube = make_forecast_cube(
        model_id="ecgl_ens", n_realizations=30, base_value=300.0
    )

    with pytest.warns(
        UserWarning, match="using fallback source 'ecgl_ens' realization 8"
    ):
        result = plugin.process(gl_ens_cube, ecgl_ens_cube, cluster_cube)

    assert json.loads(result.attributes["expected_forecast_contributors"]) == [
        {"source": "gl_ens", "realization": 28, "weight": 1.0}
    ]
    assert json.loads(result.attributes["actual_forecast_contributors"]) == [
        {"source": "ecgl_ens", "realization": 8, "weight": 1.0}
    ]
    np.testing.assert_array_equal(result.coord("realization").points, [0])
    np.testing.assert_allclose(result.data, 300.0 + 8, rtol=1e-6)


def test_process_with_cubelist_input():
    """Test that process() accepts CubeList input."""
    plugin = SpatialMorphing(forecast_period=22500, cluster_number=0)
    cubes = CubeList([make_forecast_cube(model_id="uk_ens"), make_cluster_cube()])
    result = plugin.process(cubes)
    assert isinstance(result, Cube)


def test_process_raises_on_invalid_cluster_number():
    """Test that process() raises ValueError for non-existent cluster."""
    plugin = SpatialMorphing(forecast_period=22500, cluster_number=99)
    with pytest.raises(ValueError, match="Cluster number 99 not found"):
        plugin.process(make_forecast_cube(model_id="uk_ens"), make_cluster_cube())


def test_process_preserves_data_with_single_source():
    """Test that process() preserves data when only one source available."""
    plugin = SpatialMorphing(forecast_period=22500, cluster_number=0)
    forecast_cube = make_forecast_cube(model_id="uk_ens", n_realizations=2)
    orig_data = forecast_cube.extract(
        pytest.importorskip("iris").Constraint(realization=0)
    ).data
    result = plugin.process(forecast_cube, make_cluster_cube())
    np.testing.assert_allclose(result.data, orig_data, rtol=1e-5)


def test_process_removes_model_id_attr_if_present():
    """Test that model_id_attr is removed from output if originally present."""
    plugin = SpatialMorphing(forecast_period=22500, cluster_number=0)
    forecast_cube = make_forecast_cube(model_id="uk_ens")
    assert "mosg__model_configuration" in forecast_cube.attributes
    result = plugin.process(forecast_cube, make_cluster_cube())
    assert "mosg__model_configuration" not in result.attributes


@pytest.mark.parametrize("weight", [-0.1, 1.1])
def test_process_linear_morphing_backend_rejects_out_of_range_weight(weight):
    """Test linear morphing rejects weights outside [0, 1]."""
    plugin = SpatialMorphing(
        forecast_period=21600,
        cluster_number=17,
        transitions=make_transitions(),
        morphing_method="linear",
    )

    det_cube = make_forecast_cube(
        model_id="uk_det", n_realizations=24, base_value=100.0
    )
    ens_cube = make_forecast_cube(
        model_id="uk_ens", n_realizations=24, base_value=200.0
    )

    with pytest.raises(ValueError, match=r"Weight must be in \[0, 1\]"):
        plugin._apply_morphing_backend(det_cube, ens_cube, weight)


def test_process_preserves_other_attributes():
    """Test that other attributes are preserved in output."""
    plugin = SpatialMorphing(forecast_period=22500, cluster_number=0)
    forecast_cube = make_forecast_cube(model_id="uk_ens")
    forecast_cube.attributes["custom_attr"] = "custom_value"
    result = plugin.process(forecast_cube, make_cluster_cube())
    assert "custom_attr" in result.attributes


def test_process_with_empty_cubes_list():
    """Test that process() raises ValueError with empty CubeList."""
    plugin = SpatialMorphing(forecast_period=22500, cluster_number=0)
    with pytest.raises(ValueError, match="No cluster cube found in input cubes"):
        plugin.process(CubeList())


def test_process_preserves_coordinates():
    """Test that spatial and temporal coordinates are preserved."""
    plugin = SpatialMorphing(forecast_period=22500, cluster_number=0)
    forecast_cube = make_forecast_cube(model_id="uk_ens")
    result = plugin.process(forecast_cube, make_cluster_cube())
    input_coords = {coord.name() for coord in forecast_cube.coords()}
    output_coords = {coord.name() for coord in result.coords()}
    for coord_name in input_coords:
        if coord_name != "realization":
            assert coord_name in output_coords


# ============================================================================
# Explicit transition morphing
# ============================================================================


def test_process_linear_morphing_backend_blends_source_cubes():
    """Test the linear morphing backend blends the source realizations at 50% weight.

    The cluster metadata defines a transition for cluster 17 between the uk_det and
    uk_ens source models over the T+5 to T+7 hour window. At T+6 hours the
    selected transition is still active, and the realization-selection metadata
    identifies the matching uk_det realization as 3 and the uk_ens realization as
    11. With a linear morphing backend, the expected result is therefore a direct
    weighted blend of those two realizations at 0.5, and the output provenance
    should record both contributors with equal weight.
    """
    det_cube = make_forecast_cube(
        model_id="uk_det", n_realizations=24, base_value=100.0
    )
    ens_cube = make_forecast_cube(
        model_id="uk_ens", n_realizations=24, base_value=200.0
    )

    cluster_cube = set_up_variable_cube(
        np.zeros((5, 5), dtype=np.float32),
        name="clustering_result",
        units="1",
        spatial_grid="equalarea",
    )
    cluster_cube.attributes["primary_input_realization_to_cluster_medoid"] = json.dumps(
        {"17": 8}
    )
    cluster_cube.attributes["secondary_input_realizations_to_clusters"] = json.dumps(
        {
            "uk_det": {"17": [{"realization": 3, "forecast_periods": [3600, 21600]}]},
            "uk_ens": {
                "17": [
                    {
                        "realization": 11,
                        "forecast_periods": [
                            43200,
                            86400,
                            129600,
                            172800,
                            216000,
                            259200,
                            302400,
                            345600,
                            388800,
                            432000,
                        ],
                    }
                ]
            },
        }
    )
    cluster_cube.attributes["cluster_sources"] = json.dumps(
        {"17": {"uk_det": [3600, 21600], "uk_ens": [43200]}}
    )

    plugin = SpatialMorphing(
        forecast_period=21600,
        cluster_number=17,
        transitions=make_transitions(),
        morphing_method="linear",
    )

    result = plugin.process(det_cube, ens_cube, cluster_cube)

    # The cluster metadata for this transition selects uk_det realization 3 and
    # uk_ens realization 11. Those are the realization indices used to choose the
    # data values from the synthetic cubes, so the expected blend is calculated as
    # (1 - 0.5) * (100 + 3) + 0.5 * (200 + 11): the +3 and +11 are the offsets
    # from the base values of the selected realizations.
    expected_weight = 0.5
    expected_value = (1.0 - expected_weight) * (100.0 + 3) + expected_weight * (
        200.0 + 11
    )
    np.testing.assert_allclose(result.data, expected_value, rtol=1e-6)
    assert json.loads(result.attributes["expected_forecast_contributors"]) == [
        {"source": "uk_det", "realization": 3, "weight": 0.5},
        {"source": "uk_ens", "realization": 11, "weight": 0.5},
    ]
    assert json.loads(result.attributes["actual_forecast_contributors"]) == [
        {"source": "uk_det", "realization": 3, "weight": 0.5},
        {"source": "uk_ens", "realization": 11, "weight": 0.5},
    ]


@patch(
    "improver.utilities.spatial_morphing.SpatialMorphing._call_google_film_for_morphing"
)
def test_process_applies_quantile_mapping_for_transition(mock_morph):
    """Test transition morphing applies real quantile mapping when enabled."""
    det_cube = make_forecast_cube(
        model_id="uk_det", n_realizations=24, base_value=100.0
    )
    ens_cube = make_forecast_cube(
        model_id="uk_ens", n_realizations=24, base_value=200.0
    )

    cluster_cube = set_up_variable_cube(
        np.zeros((5, 5), dtype=np.float32),
        name="clustering_result",
        units="1",
        spatial_grid="equalarea",
    )
    cluster_cube.attributes["primary_input_realization_to_cluster_medoid"] = json.dumps(
        {"17": 8}
    )
    cluster_cube.attributes["secondary_input_realizations_to_clusters"] = json.dumps(
        {
            "uk_det": {"17": [{"realization": 3, "forecast_periods": [3600, 21600]}]},
            "uk_ens": {
                "17": [
                    {
                        "realization": 11,
                        "forecast_periods": [
                            43200,
                            86400,
                            129600,
                            172800,
                            216000,
                            259200,
                            302400,
                            345600,
                            388800,
                            432000,
                        ],
                    }
                ]
            },
        }
    )
    cluster_cube.attributes["cluster_sources"] = json.dumps(
        {"17": {"uk_det": [3600, 21600], "uk_ens": [43200]}}
    )

    plugin = SpatialMorphing(
        forecast_period=21600,
        cluster_number=17,
        transitions=make_transitions(),
        model_path="/apath/to/model",
    )

    def _blend_stub(cube_a, cube_b, weight):
        result = cube_a.copy()
        result.data = (1.0 - weight) * cube_a.data + weight * cube_b.data
        return result

    mock_morph.side_effect = _blend_stub

    result = plugin.process(det_cube, ens_cube, cluster_cube)

    expected_weight = 0.5
    expected_value = (1.0 - expected_weight) * (100.0 + 3) + expected_weight * (
        200.0 + 11
    )
    np.testing.assert_allclose(result.data, expected_value, rtol=1e-6)


@patch(
    "improver.utilities.spatial_morphing.SpatialMorphing._call_google_film_for_morphing"
)
def test_process_applies_weak_signal_suppression_for_transition(mock_morph):
    """Weak-signal suppression should reduce broad weak excess during transitions."""
    det_cube = make_forecast_cube(
        model_id="uk_det", n_realizations=24, base_value=100.0
    )
    ens_cube = make_forecast_cube(
        model_id="uk_ens", n_realizations=24, base_value=200.0
    )

    cluster_cube = set_up_variable_cube(
        np.zeros((5, 5), dtype=np.float32),
        name="clustering_result",
        units="1",
        spatial_grid="equalarea",
    )
    cluster_cube.attributes["primary_input_realization_to_cluster_medoid"] = json.dumps(
        {"17": 8}
    )
    cluster_cube.attributes["secondary_input_realizations_to_clusters"] = json.dumps(
        {
            "uk_det": {"17": [{"realization": 3, "forecast_periods": [3600, 21600]}]},
            "uk_ens": {
                "17": [
                    {
                        "realization": 11,
                        "forecast_periods": [
                            43200,
                            86400,
                            129600,
                            172800,
                            216000,
                            259200,
                            302400,
                            345600,
                            388800,
                            432000,
                        ],
                    }
                ]
            },
        }
    )
    cluster_cube.attributes["cluster_sources"] = json.dumps(
        {"17": {"uk_det": [3600, 21600], "uk_ens": [43200]}}
    )

    unsuppressed_plugin = SpatialMorphing(
        forecast_period=21600,
        cluster_number=17,
        transitions=make_transitions(),
        model_path="/apath/to/model",
        apply_suppression=False,
    )

    suppressed_plugin = SpatialMorphing(
        forecast_period=21600,
        cluster_number=17,
        transitions=make_transitions(),
        model_path="/apath/to/model",
        apply_suppression=True,
        suppression_config={
            "occurrence_threshold": 0.0,
            "showery_weight_factor": 0.0,
            "weakness_weight_factor": 1.0,
        },
        suppression_stages=("weak_signal",),
    )

    # Fake Google FILM output from the mock backend.
    # This keeps the test focused on weak-signal suppression.
    morph_field = np.full((5, 5), 170.0, dtype=np.float32)

    def _blend_stub(cube_a, cube_b, weight):
        result = cube_a.copy()
        result.data = morph_field.copy()
        return result

    mock_morph.side_effect = _blend_stub

    unsuppressed = unsuppressed_plugin.process(det_cube, ens_cube, cluster_cube)
    suppressed = suppressed_plugin.process(det_cube, ens_cube, cluster_cube)

    # This synthetic case uses a single broad area (170 everywhere) above the
    # source-weighted reference of 157 (= 0.5 * 103 + 0.5 * 211), so the weak
    # excess is 13 at every grid point. With the test tuning
    # (showery_weight_factor=0 and weakness_weight_factor=1), the correction comes
    # only from the weak-signal logistic term, giving a deterministic suppressed
    # value of about 163.2 everywhere. Using a rounded figure here keeps the
    # regression stable across small floating-point differences while still
    # checking the intended behaviour.
    expected_suppressed_value = 163.2
    assert np.all(np.isfinite(suppressed.data))
    assert np.all(suppressed.data >= 0.0)
    np.testing.assert_allclose(unsuppressed.data, morph_field, rtol=1e-6, atol=1e-6)
    assert np.all(suppressed.data < unsuppressed.data)
    np.testing.assert_allclose(
        suppressed.data,
        np.full((5, 5), expected_suppressed_value, dtype=np.float32),
        rtol=1e-4,
        atol=1e-4,
    )


# ============================================================================
# SpatialMorphingSuppression process tests
# ============================================================================


def test_suppression_rejects_unknown_stage_with_all():
    """Requesting all stages must not hide an unsupported stage name."""
    with pytest.raises(ValueError, match="Unsupported suppression stage: typo"):
        SpatialMorphingSuppression(suppression_stages=("all", "typo"))


def test_suppression_process_returns_unchanged_copy_when_no_stages_requested():
    """An empty stage list should effectively disable suppression."""
    # This is a simple control case: there is no active suppression stage, so the
    # morphing result should be left as-is. The source fields are deliberately
    # irrelevant here because we are not testing any suppression calculation.
    result_cube = make_precip_2d_cube(np.full((5, 5), 10.0, dtype=np.float32))
    source_a = make_precip_2d_cube(np.full((5, 5), 9.0, dtype=np.float32), "source_a")
    source_b = make_precip_2d_cube(np.full((5, 5), 11.0, dtype=np.float32), "source_b")

    plugin = SpatialMorphingSuppression(
        suppression_config={"occurrence_threshold": 0.0},
        suppression_stages=(),
    )
    output = plugin.process(result_cube, source_a, source_b, weight=0.5)

    # The method should still return a new cube rather than mutating the input in
    # place, but the values themselves must be unchanged.
    assert output is not result_cube
    np.testing.assert_allclose(output.data, result_cube.data)


def test_suppression_process_raises_on_shape_mismatch():
    """Suppression process should reject source/result cubes with different shapes."""
    result_cube = make_precip_2d_cube(np.full((5, 5), 10.0, dtype=np.float32))
    source_a = make_precip_2d_cube(np.full((5, 5), 9.0, dtype=np.float32), "source_a")
    source_b = make_precip_2d_cube(np.full((6, 6), 11.0, dtype=np.float32), "source_b")

    plugin = SpatialMorphingSuppression(
        suppression_config={"occurrence_threshold": 0.0},
        suppression_stages=("weak_signal",),
    )
    with pytest.raises(ValueError, match="must have matching shapes"):
        plugin.process(result_cube, source_a, source_b, weight=0.5)


@pytest.mark.parametrize(
    "suppression_stages",
    [
        ("weak_signal",),
        ("convective",),
        ("upper_tail",),
        ("weak_signal", "convective", "upper_tail"),
    ],
)
def test_suppression_process_handles_invalid_grid_points_across_stages(
    suppression_stages,
):
    """Invalid source grid points are safely handled across suppression stages."""
    source_a_data = np.full((5, 5), 2.0, dtype=np.float32)
    source_b_data = np.full((5, 5), 3.0, dtype=np.float32)
    source_a_data[2, 2] = np.nan
    source_b_data[3, 3] = np.inf

    result_data = np.full((5, 5), 10.0, dtype=np.float32)

    result_cube = make_precip_2d_cube(result_data, "morphed")
    source_a = make_precip_2d_cube(source_a_data, "source_a")
    source_b = make_precip_2d_cube(source_b_data, "source_b")

    plugin = SpatialMorphingSuppression(
        suppression_config={"occurrence_threshold": 0.0},
        suppression_stages=suppression_stages,
    )

    output = plugin.process(result_cube, source_a, source_b, weight=0.5)

    valid_mask = (
        np.isfinite(result_data)
        & np.isfinite(source_a_data)
        & np.isfinite(source_b_data)
    )

    # Valid points should remain finite and non-negative regardless of stage choice.
    assert np.all(np.isfinite(output.data[valid_mask]))
    assert np.all(output.data[valid_mask] >= 0.0)

    # Invalid input points should preserve their original non-finite sentinel;
    # NaN and Inf should remain distinguishable in the final output.
    assert np.isnan(output.data[2, 2])
    assert np.isposinf(output.data[3, 3])
    assert np.all(np.isfinite(output.data[valid_mask]))


def test_suppression_process_applies_convective_and_upper_tail_stages():
    """The hotspot test is constructed so the convective and upper-tail stages
    amplify the same local maximum by different amounts.

    The source cubes contain a 60 mm source-a hotspot and a 100 mm source-b
    hotspot at the centre, so the source-weighted reference is 80 mm there (the
    mean of the two source values at weight=0.5). The morphing result is a
    broader field of 30 mm with a local peak of 40 mm at the same grid point.
    With the convective stage alone, the local hotspot is increased to 76.0; the
    upper-tail stage then boosts the same hotspot further to about 113.9, while
    the surrounding background cells are set to 37.5. The test therefore checks
    both the expected absolute values and the ordering between the two stages.
    """
    source_a_data = np.zeros((5, 5), dtype=np.float32)
    source_b_data = np.zeros((5, 5), dtype=np.float32)
    source_a_data[2, 2] = 60.0
    source_b_data[2, 2] = 100.0

    # The morphing result is intentionally simple: a background of 30 mm with an
    # isolated centre hotspot of 40 mm. This makes the effect of the suppression
    # stages easy to interpret using exact values.
    result_data = np.full((5, 5), 30.0, dtype=np.float32)
    result_data[2, 2] = 40.0

    result_cube = make_precip_2d_cube(result_data, "morphed")
    source_a = make_precip_2d_cube(source_a_data, "source_a")
    source_b = make_precip_2d_cube(source_b_data, "source_b")

    convective_plugin = SpatialMorphingSuppression(
        suppression_config={"occurrence_threshold": 0.0},
        suppression_stages=("convective",),
    )
    upper_tail_plugin = SpatialMorphingSuppression(
        suppression_config={"occurrence_threshold": 0.0},
        suppression_stages=("upper_tail",),
    )

    convective_output = convective_plugin.process(
        result_cube, source_a, source_b, weight=0.5
    )
    upper_tail_output = upper_tail_plugin.process(
        result_cube, source_a, source_b, weight=0.5
    )

    # With this synthetic hotspot, the convective-only branch raises the central
    # value from 40 to 76.0, while the upper-tail branch is stronger still and
    # increases the same point to about 113.9. The surrounding cells are also
    # adjusted by the upper-tail logic to 37.5. Using a rounded value here keeps
    # the check stable across minor floating-point differences between NumPy
    # builds while still asserting the intended behaviour.
    assert np.all(np.isfinite(upper_tail_output.data))
    assert np.all(upper_tail_output.data >= 0.0)
    np.testing.assert_allclose(convective_output.data[2, 2], 76.0, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        upper_tail_output.data[2, 2], 113.9, rtol=1e-3, atol=1e-2
    )
    np.testing.assert_allclose(
        upper_tail_output.data,
        np.array(
            [
                [37.5] * 5,
                [37.5] * 5,
                [37.5, 37.5, 113.9, 37.5, 37.5],
                [37.5] * 5,
                [37.5] * 5,
            ],
            dtype=np.float32,
        ),
        rtol=1e-3,
        atol=1e-2,
    )
    assert upper_tail_output.data[2, 2] > convective_output.data[2, 2]
