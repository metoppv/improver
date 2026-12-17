# (C) Crown Copyright, Met Office. All rights reserved.
#
# This file is part of 'IMPROVER' and is released under the BSD 3-Clause license.
# See LICENSE in the root of the repository for full licensing details.
"""
Tests for the weighted-blending CLI
"""

import iris
import numpy as np
import pytest

from improver.synthetic_data.set_up_test_cubes import set_up_variable_cube

from . import acceptance as acc

pytestmark = [pytest.mark.acc, acc.skip_if_kgo_missing]
PRECIP = "lwe_precipitation_rate"
CLI = acc.cli_name_with_dashes(__file__)
run_cli = acc.run_cli(CLI)


ATTRIBUTES_PATH = acc.kgo_root() / "weighted_blending/attributes.json"
BLEND_WEIGHTS_PATH = acc.kgo_root() / "weighted_blending/blending_weights.json"


def test_pair_realizations_by_position(tmp_path):
    """Blend NetCDF inputs with different realization IDs in member order."""
    data = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    model_id_attr = "mosg__model_configuration"
    first = set_up_variable_cube(
        data, realizations=[7, 11], attributes={model_id_attr: "model_a"}
    )
    second = set_up_variable_cube(
        data + 2, realizations=[41, 31], attributes={model_id_attr: "model_b"}
    )
    first_path = str(tmp_path / "first.nc")
    second_path = str(tmp_path / "second.nc")
    output_path = str(tmp_path / "output.nc")
    iris.save(first, first_path)
    iris.save(second, second_path)

    run_cli(
        [
            first_path,
            second_path,
            "--coordinate=model_configuration",
            f"--model-id-attr={model_id_attr}",
            "--cycletime=20171110T0000Z",
            "--y0val=1",
            "--ynval=1",
            "--pair-realizations-by-position",
            f"--output={output_path}",
        ]
    )

    result = iris.load_cube(output_path)
    np.testing.assert_array_equal(result.coord("realization").points, [7, 11])
    np.testing.assert_allclose(result.data, data + 1)


def test_basic_nonlin(tmp_path):
    """Test basic non linear weights"""
    kgo_dir = acc.kgo_root() / "weighted_blending/basic_nonlin"
    kgo_path = kgo_dir / "kgo.nc"
    input_dir = kgo_dir / "../basic_lin"
    input_paths = sorted((input_dir.glob("multiple_probabilities_rain_*H.nc")))
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "forecast_reference_time",
        "--cycletime",
        "20170601T0200Z",
        "--weighting-method",
        "nonlinear",
        "--cval",
        "0.85",
        *input_paths,
        "--output",
        output_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path)


def test_basic_lin(tmp_path):
    """Test basic linear weights"""
    kgo_dir = acc.kgo_root() / "weighted_blending/basic_lin"
    kgo_path = kgo_dir / "kgo.nc"
    input_paths = sorted((kgo_dir.glob("multiple_probabilities_rain_*H.nc")))
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "forecast_reference_time",
        "--cycletime",
        "20170601T0200Z",
        "--y0val",
        "20.0",
        "--ynval",
        "2.0",
        *input_paths,
        "--output",
        output_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path)


def test_bothoptions_fail(tmp_path):
    """Test linear and non linear options together fails"""
    kgo_dir = acc.kgo_root() / "weighted_blending/basic_lin"
    input_paths = sorted((kgo_dir.glob("multiple_probabilities_rain_*H.nc")))
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "time",
        "--weighting-method",
        "linear nonlinear",
        *input_paths,
        "--output",
        output_path,
    ]
    with pytest.raises(ValueError):
        run_cli(args)


def test_invalid_lin_nonlin(tmp_path):
    """Test linear and non linear options together fails"""
    kgo_dir = acc.kgo_root() / "weighted_blending/basic_lin"
    input_paths = sorted((kgo_dir.glob("multiple_probabilities_rain_*H.nc")))
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "time",
        "--ynval",
        "1",
        "--cval",
        "0.5",
        *input_paths,
        "--output",
        output_path,
    ]
    with pytest.raises(RuntimeError):
        run_cli(args)


def test_invalid_nonlin_lin(tmp_path):
    """Test linear and non linear options together fails"""
    kgo_dir = acc.kgo_root() / "weighted_blending/basic_lin"
    input_paths = sorted((kgo_dir.glob("multiple_probabilities_rain_*H.nc")))
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "time",
        "--weighting-method",
        "nonlinear",
        "--ynval",
        "1",
        "--y0val",
        "0",
        *input_paths,
        "--output",
        output_path,
    ]
    with pytest.raises(RuntimeError):
        run_cli(args)


def test_percentile(tmp_path):
    """Test percentile blending"""
    kgo_dir = acc.kgo_root() / "weighted_blending/percentiles"
    kgo_path = kgo_dir / "kgo.nc"
    input_path = kgo_dir / "input.nc"
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "forecast_reference_time",
        "--cycletime",
        "20170601T1000Z",
        "--weighting-method",
        "nonlinear",
        "--cval",
        "1.0",
        input_path,
        "--output",
        output_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path)


def test_cycletime_with_specified_frt(tmp_path):
    """Test cycletime blending where a forecast reference time for the
    returned cube is user specified."""
    kgo_dir = acc.kgo_root() / "weighted_blending/cycletime"
    kgo_path = kgo_dir / "kgo_specified_frt.nc"
    input_paths = sorted((kgo_dir.glob("input_temperature*.nc")))
    input_paths.pop(-1)
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "forecast_reference_time",
        "--y0val",
        "1.0",
        "--ynval",
        "4.0",
        "--cycletime",
        "20200218T0600Z",
        *input_paths,
        "--output",
        output_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path)


def test_cycletime_with_specified_frt_single_input(tmp_path):
    """Test cycletime blending where a forecast reference time for the
    returned cube is user specified. In this case the input is a single cube
    with a different forecast reference time. This is a slightly different
    route through the code to the preceding test as no blending actually
    occurs."""
    kgo_dir = acc.kgo_root() / "weighted_blending/cycletime"
    kgo_path = kgo_dir / "kgo_single_input.nc"
    input_path = kgo_dir / "input_temperature_0.nc"
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "forecast_reference_time",
        "--y0val",
        "1.0",
        "--ynval",
        "4.0",
        "--cycletime",
        "20200218T0600Z",
        input_path,
        "--output",
        output_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path)


def test_model(tmp_path):
    """Test multi-model blending"""
    kgo_dir = acc.kgo_root() / "weighted_blending/model"
    kgo_path = kgo_dir / "kgo.nc"
    ukv_path = kgo_dir / "ukv_input.nc"
    enuk_path = kgo_dir / "enuk_input.nc"
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "model_configuration",
        "--cycletime",
        "20171208T0400Z",
        "--ynval",
        "1",
        "--y0val",
        "1",
        "--model-id-attr",
        "mosg__model_configuration",
        "--record-run-attr",
        "mosg__model_run",
        "--attributes-config",
        ATTRIBUTES_PATH,
        ukv_path,
        enuk_path,
        "--output",
        output_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path)


def test_model_spot(tmp_path):
    """Test multi-model blending for spot data"""
    kgo_dir = acc.kgo_root() / "weighted_blending/model_spot"
    kgo_path = kgo_dir / "kgo.nc"
    engl_path = kgo_dir / "engl_input.nc"
    enuk_path = kgo_dir / "enuk_input.nc"
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "model_configuration",
        "--cycletime",
        "20230523T1200Z",
        "--ynval",
        "1",
        "--y0val",
        "1",
        "--model-id-attr",
        "mosg__model_configuration",
        "--record-run-attr",
        "mosg__model_run",
        "--attributes-config",
        ATTRIBUTES_PATH,
        engl_path,
        enuk_path,
        "--output",
        output_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path)


def test_fails_no_model_id(tmp_path):
    """Test multi-model blending fails if model_id_attr is not specified"""
    kgo_dir = acc.kgo_root() / "weighted_blending/model"
    ukv_path = kgo_dir / "ukv_input.nc"
    enuk_path = kgo_dir / "enuk_input.nc"
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "model_configuration",
        "--cycletime",
        "20171208T0400Z",
        "--ynval",
        "1",
        "--y0val",
        "1",
        ukv_path,
        enuk_path,
        "--output",
        output_path,
    ]
    with pytest.raises(RuntimeError):
        run_cli(args)


def test_realization_collapse(tmp_path):
    """Test realization collapsing"""
    kgo_dir = acc.kgo_root() / "weighted_blending/realizations"
    kgo_path = kgo_dir / "kgo.nc"
    input_path = kgo_dir / "input.nc"
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "realization",
        "--ynval=1",
        "--y0val=1",
        input_path,
        "--output",
        output_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path)


def test_weights_dict(tmp_path):
    """Test use of weights dictionary"""
    kgo_dir = acc.kgo_root() / "weighted_blending/weights_from_dict"
    kgo_path = kgo_dir / "kgo.nc"
    ukv_path = kgo_dir / "../model/ukv_input.nc"
    enuk_path = kgo_dir / "../model/enuk_input.nc"
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "model_configuration",
        "--cycletime",
        "20171208T0400Z",
        "--weighting-method",
        "dict",
        "--weighting-config",
        BLEND_WEIGHTS_PATH,
        "--weighting-coord",
        "forecast_period",
        "--model-id-attr",
        "mosg__model_configuration",
        "--record-run-attr",
        "mosg__model_run",
        "--attributes-config",
        ATTRIBUTES_PATH,
        ukv_path,
        enuk_path,
        "--output",
        output_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path)


def test_percentile_weights_dict(tmp_path):
    """Test percentile blending with weights dictionary"""
    kgo_dir = acc.kgo_root() / "weighted_blending/percentile_weights_from_dict"
    kgo_path = kgo_dir / "kgo.nc"
    ukv_path = kgo_dir / "ukv_input.nc"
    enuk_path = kgo_dir / "enuk_input.nc"
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "model_configuration",
        "--cycletime",
        "20170601T1000Z",
        "--weighting-method",
        "dict",
        "--weighting-config",
        BLEND_WEIGHTS_PATH,
        "--weighting-coord",
        "forecast_period",
        "--model-id-attr",
        "mosg__model_configuration",
        "--record-run-attr",
        "mosg__model_run",
        "--attributes-config",
        ATTRIBUTES_PATH,
        ukv_path,
        enuk_path,
        "--output",
        output_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path)


def test_accum_cycle_blend(tmp_path):
    """Test blending accumulation across cycle times"""
    kgo_dir = acc.kgo_root() / "weighted_blending/accum_cycle_blend"
    kgo_path = kgo_dir / "kgo.nc"
    input_paths = sorted(kgo_dir.glob("ukv_prob_accum_PT?H.nc"))
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "forecast_reference_time",
        "--cycletime",
        "20181020T2200Z",
        "--y0val=1",
        "--ynval=1",
        *input_paths,
        "--output",
        output_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path, rtol=0.0)


def test_non_mo_model(tmp_path):
    """Test blending non-Met Office models"""
    kgo_dir = acc.kgo_root() / "weighted_blending/non_mo_model"
    kgo_path = kgo_dir / "kgo.nc"
    det_path = kgo_dir / "non_mo_det.nc"
    ens_path = kgo_dir / "non_mo_ens.nc"
    attr_path = kgo_dir / "../non_mo_attributes.json"
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "model_configuration",
        "--cycletime",
        "20171208T0400Z",
        "--y0val",
        "1",
        "--ynval",
        "1",
        det_path,
        ens_path,
        "--output",
        output_path,
        "--model-id-attr",
        "non_mo_model_config",
        "--attributes-config",
        attr_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path)


def test_nowcast_cycle_blending(tmp_path):
    """Test blending nowcast cycles"""
    kgo_dir = acc.kgo_root() / "weighted_blending/spatial_weights"
    kgo_path = kgo_dir / "kgo/cycle.nc"
    input_files = [
        kgo_dir / f"nowcast_data/20181129T1000Z-PT{hr:04}H00M-{PRECIP}.nc"
        for hr in range(2, 5)
    ]
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "forecast_reference_time",
        "--cycletime",
        "20181129T0800Z",
        "--y0val",
        "1",
        "--ynval",
        "1",
        "--spatial-weights-from-mask",
        *input_files,
        "--output",
        output_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path)


def test_spatial_model_blending(tmp_path):
    """Test spatial model blending"""
    kgo_dir = acc.kgo_root() / "weighted_blending/spatial_weights"
    kgo_path = kgo_dir / "kgo/model.nc"
    input_files = [
        (kgo_dir / f"{t}_data/20181129T1000Z-PT0002H00M-{PRECIP}.nc")
        for t in ("nowcast", "ukvx")
    ]
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "model_configuration",
        "--cycletime",
        "20181129T0800Z",
        "--y0val",
        "1",
        "--ynval",
        "1",
        "--spatial-weights-from-mask",
        "--model-id-attr",
        "mosg__model_configuration",
        "--record-run-attr",
        "mosg__model_run",
        "--attributes-config",
        ATTRIBUTES_PATH,
        *input_files,
        "--output",
        output_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path)


def test_nowcast_cycle_no_fuzzy(tmp_path):
    """Test blending nowcast cycles"""
    kgo_dir = acc.kgo_root() / "weighted_blending/spatial_weights"
    kgo_path = kgo_dir / "kgo/cycle_no_fuzzy.nc"
    input_files = [
        kgo_dir / f"nowcast_data/20181129T1000Z-PT{hr:04}H00M-{PRECIP}.nc"
        for hr in range(2, 5)
    ]
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "forecast_reference_time",
        "--cycletime",
        "20181129T0800Z",
        "--y0val",
        "1",
        "--ynval",
        "1",
        "--spatial-weights-from-mask",
        "--fuzzy-length",
        "1",
        *input_files,
        "--output",
        output_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path)


def test_spatial_model_no_fuzzy(tmp_path):
    """Test spatial model blending"""
    kgo_dir = acc.kgo_root() / "weighted_blending/spatial_weights"
    kgo_path = kgo_dir / "kgo/model_no_fuzzy.nc"
    input_files = [
        (kgo_dir / f"{t}_data/20181129T1000Z-PT0002H00M-{PRECIP}.nc")
        for t in ("nowcast", "ukvx")
    ]
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "model_configuration",
        "--cycletime",
        "20181129T0800Z",
        "--y0val",
        "1",
        "--ynval",
        "1",
        "--spatial-weights-from-mask",
        "--fuzzy-length",
        "1",
        "--model-id-attr",
        "mosg__model_configuration",
        "--record-run-attr",
        "mosg__model_run",
        "--attributes-config",
        ATTRIBUTES_PATH,
        *input_files,
        "--output",
        output_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path)


def test_three_model_blending(tmp_path):
    """Test blending three models"""
    kgo_dir = acc.kgo_root() / "weighted_blending/three_models"
    kgo_path = kgo_dir / "kgo.nc"
    input_files = [
        (kgo_dir / f"{t}/20190101T0400Z-PT{l:04}H00M-precip_rate.nc")
        for t, l in (("enukxhrly", 4), ("nc", 1), ("ukvx", 2))
    ]
    output_path = tmp_path / "output.nc"
    args = [
        "--coordinate",
        "model_configuration",
        "--spatial-weights-from-mask",
        "--weighting-method",
        "dict",
        "--weighting-coord",
        "forecast_period",
        "--cycletime",
        "20190101T0300Z",
        "--model-id-attr",
        "mosg__model_configuration",
        "--record-run-attr",
        "mosg__model_run",
        "--attributes-config",
        ATTRIBUTES_PATH,
        "--weighting-config",
        BLEND_WEIGHTS_PATH,
        *input_files,
        "--output",
        output_path,
    ]
    run_cli(args)
    acc.compare(output_path, kgo_path)
