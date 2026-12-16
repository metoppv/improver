# (C) Crown Copyright, Met Office. All rights reserved.
#
# This file is part of 'IMPROVER' and is released under the BSD 3-Clause license.
# See LICENSE in the root of the repository for full licensing details.
"""Tests for the spatial-morphing CLI."""

import pytest

from . import acceptance as acc

pytestmark = [pytest.mark.acc, acc.skip_if_kgo_missing]
CLI = acc.cli_name_with_dashes(__file__)
run_cli = acc.run_cli(CLI)


@pytest.mark.parametrize(
    "transitions,kgo,suppression,scheme,suppression_stages",
    [
        (
            "no_implied_transitions.json",
            "no_implied_transitions_kgo.nc",
            False,
            "linear",
            None,
        ),
        ("transitions.json", "kgo.nc", False, "linear", None),
        ("transitions.json", "kgo_smoothstep.nc", False, "smoothstep", None),
        (
            "transitions.json",
            "kgo_with_suppression.nc",
            True,
            "linear",
            "weak_signal,convective,upper_tail",
        ),
        ("transitions.json", "kgo_with_suppression.nc", True, "linear", None),
    ],
)
def test_spatial_morphing(
    tmp_path, transitions, kgo, suppression, scheme, suppression_stages
):
    """Test using spatial morphing between two forecast sources with a cluster cube
    and a transitions file. This tests the situation where 1) there is no
    transition between the two sources so one of the input sources is returned,
    2) there is a transition between the two sources, and 3) there is a transition
    with suppression using either explicit or default stages. When using a linear
    morphing method, the quantile mapping has no effect, although it does have an
    effect when using the Google FILM morphing method. The Google FILM
    morphing method is not tested here as it requires a model file to be provided,
    which is not available in the KGO data."""
    kgo_dir = acc.kgo_root() / "spatial-morphing"
    kgo_path = kgo_dir / kgo
    cluster_path = kgo_dir / "clustering_result.nc"

    output_path = tmp_path / "output.nc"
    args = [
        kgo_dir / "source_a.nc",
        kgo_dir / "source_b.nc",
        cluster_path,
        "--forecast-period",
        "10800",
        "--cluster-number",
        "7",
        "--clip-in-scaled-space=False",
        "--transitions",
        kgo_dir / transitions,
        "--morphing-method",
        "linear",
        "--output",
        output_path,
    ]
    if scheme:
        args.extend(["--transition-weights-scheme", scheme])

    if suppression:
        args.extend(["--apply-suppression"])
        args.extend(["--suppression-config", kgo_dir / "suppression_config.json"])
    if suppression_stages is not None:
        args.extend(["--suppression-stages", suppression_stages])

    run_cli(args)
    acc.compare(output_path, kgo_path)
