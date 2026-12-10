# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Regression tests for model-test accuracy options without a QNN device."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from qcom.model_test import accuracy_metrics

_MODEL_TEST_PATH = Path(__file__).resolve().parents[3] / "model_test" / "model_test.py"


@pytest.fixture
def model_test(monkeypatch):
    # Only the runtime and tensor-protobuf interfaces are mocked. Configuration
    # parsing, CLI handling, and accuracy comparisons use the real module.
    runtime = SimpleNamespace(
        OrtHardwareDeviceType=object,
        OrtEpDevice=object,
        SessionOptions=Mock(),
        InferenceSession=Mock(),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    monkeypatch.setitem(sys.modules, "onnxruntime_qnn", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "onnx", SimpleNamespace(TensorProto=object))
    monkeypatch.setitem(sys.modules, "accuracy_metrics", accuracy_metrics)

    spec = importlib.util.spec_from_file_location("qnn_model_test_accuracy_options", _MODEL_TEST_PATH)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "initialize_logging", Mock())
    return module


def _suite_definition(model_test, tmp_path, config=None, **options):
    suite_root = tmp_path / "suite"
    (suite_root / "demo").mkdir(parents=True)
    if config is not None:
        (tmp_path / "onnx_backend_test_series_overrides.jsonc").write_text(json.dumps(config), encoding="utf-8")
    suite = model_test.ModelTestSuite(
        suite_root,
        "cpu",
        rtol=options.get("rtol"),
        atol=options.get("atol"),
        cosine_similarity=options.get("cosine_similarity"),
        enable_context=False,
        enable_cpu_fallback=False,
    )
    return next(suite.tests)


def _run_case(model_test, monkeypatch, definition, actual, expected):
    session = SimpleNamespace(
        get_outputs=lambda: [SimpleNamespace(name=name) for name in actual],
        run=lambda *_: list(actual.values()),
    )
    model_test.onnxruntime.InferenceSession.return_value = session
    monkeypatch.setattr(model_test, "get_qnn_ep_device", lambda _: (object(), Path("test-backend")))
    monkeypatch.setattr(model_test.ModelTestCase, "load_inputs", lambda _: [{}])
    monkeypatch.setattr(model_test.ModelTestCase, "load_outputs", lambda _: [expected])
    model_test.ModelTestCase(definition).run()


@pytest.mark.parametrize("threshold", [0.99, 0.5, 1.0])
def test_suite_honors_explicit_cosine_threshold(model_test, tmp_path, threshold):
    definition = _suite_definition(model_test, tmp_path, cosine_similarity=threshold)

    assert definition.cosine_similarity["output"] == threshold


@pytest.mark.parametrize("key", ["cosine_similarity_default", "cosine_similarity"])
@pytest.mark.parametrize("threshold", [0.5, 0.99])
def test_suite_honors_configured_cosine_default(model_test, tmp_path, key, threshold):
    definition = _suite_definition(model_test, tmp_path, config={key: threshold})

    assert definition.cosine_similarity["output"] == threshold


def test_explicit_cosine_threshold_overrides_configured_default(model_test, tmp_path):
    definition = _suite_definition(
        model_test, tmp_path, config={"cosine_similarity_default": 0.99}, cosine_similarity=0.5
    )

    assert definition.cosine_similarity["output"] == 0.5


@pytest.mark.parametrize("config", [None, {"cosine_similarity_default": None}])
def test_suite_keeps_cosine_comparison_disabled_by_default(model_test, tmp_path, config):
    definition = _suite_definition(model_test, tmp_path, config=config)

    assert definition.cosine_similarity == {}


@pytest.mark.parametrize("metric", ["rtol", "atol"])
def test_suite_honors_explicit_zero_tolerance(model_test, tmp_path, metric):
    definition = _suite_definition(model_test, tmp_path, config={f"{metric}_default": 0.1}, **{metric: 0.0})

    assert getattr(definition, metric)["output"] == 0.0


@pytest.mark.parametrize("metric", ["rtol", "atol"])
def test_suite_uses_configured_tolerance_when_option_is_absent(model_test, tmp_path, metric):
    definition = _suite_definition(model_test, tmp_path, config={f"{metric}_default": 0.1})

    assert getattr(definition, metric)["output"] == 0.1


def test_suite_preserves_per_model_tolerance_overrides(model_test, tmp_path):
    definition = _suite_definition(model_test, tmp_path, config={"rtol_overrides": {"demo": 0.1}}, rtol=0.0)

    assert definition.rtol["output"] == 0.1


@pytest.mark.parametrize("mode", ["model", "suite"])
@pytest.mark.parametrize("threshold", [None, 0.5, 0.99])
def test_cli_preserves_zero_tolerances_and_cosine_option(model_test, monkeypatch, tmp_path, mode, threshold):
    argv = ["model_test.py", f"--{mode}", str(tmp_path), "--rtol", "0", "--atol", "0"]
    if threshold is not None:
        argv.extend(["--cosine-similarity", str(threshold)])
    monkeypatch.setattr(sys, "argv", argv)
    factory = Mock()
    monkeypatch.setattr(model_test, "ModelTestCase" if mode == "model" else "ModelTestSuite", factory)

    model_test.main()

    if mode == "model":
        definition = factory.call_args.args[0]
        assert definition.rtol["output"] == 0.0
        assert definition.atol["output"] == 0.0
        if threshold is None:
            assert definition.cosine_similarity == {}
        else:
            assert definition.cosine_similarity["output"] == threshold
    else:
        assert factory.call_args.kwargs["rtol"] == 0.0
        assert factory.call_args.kwargs["atol"] == 0.0
        assert factory.call_args.kwargs["cosine_similarity"] == threshold
    factory.return_value.run.assert_called_once_with()


@pytest.mark.parametrize("source", ["option", "scalar_override", "wildcard_override", "output_override"])
def test_model_comparison_uses_cosine_threshold(model_test, monkeypatch, tmp_path, source):
    if source == "option":
        definition = _suite_definition(model_test, tmp_path, cosine_similarity=0.99)
    else:
        overrides = {"scalar_override": 0.99, "wildcard_override": {"*": 0.99}, "output_override": {"output": 0.99}}
        definition = _suite_definition(
            model_test, tmp_path, config={"cosine_similarity_overrides": {"demo": overrides[source]}}
        )

    # These tensors pass cosine comparison but fail absolute/relative comparison.
    _run_case(
        model_test,
        monkeypatch,
        definition,
        actual={"output": np.array([2.0, 4.0])},
        expected={"output": np.array([1.0, 2.0])},
    )


def test_model_comparison_rejects_values_below_cosine_threshold(model_test, monkeypatch, tmp_path):
    definition = _suite_definition(model_test, tmp_path, cosine_similarity=0.99)

    with pytest.raises(AssertionError):
        _run_case(
            model_test,
            monkeypatch,
            definition,
            actual={"output": np.array([1.0, 0.0])},
            expected={"output": np.array([0.0, 1.0])},
        )


def test_output_cosine_override_takes_precedence_over_wildcard(model_test, monkeypatch, tmp_path):
    definition = _suite_definition(
        model_test, tmp_path, config={"cosine_similarity_overrides": {"demo": {"*": 0.99, "output": 0.5}}}
    )

    # "output" has cosine similarity ~0.707: it passes its own 0.5 threshold but not the 0.99 wildcard.
    _run_case(
        model_test,
        monkeypatch,
        definition,
        actual={"output": np.array([1.0, 1.0]), "other": np.array([2.0, 4.0])},
        expected={"output": np.array([1.0, 0.0]), "other": np.array([1.0, 2.0])},
    )


def test_model_comparison_keeps_unconfigured_outputs_on_allclose(model_test, monkeypatch, tmp_path):
    definition = _suite_definition(
        model_test, tmp_path, config={"cosine_similarity_overrides": {"demo": {"cosine_output": 0.99}}}
    )

    with pytest.raises(AssertionError):
        _run_case(
            model_test,
            monkeypatch,
            definition,
            actual={"output": np.array([2.0, 4.0])},
            expected={"output": np.array([1.0, 2.0])},
        )


@pytest.mark.parametrize("actual, expected", [(1.0001, 1.0), (0.000001, 0.0)])
def test_zero_tolerances_reject_small_differences(model_test, monkeypatch, tmp_path, actual, expected):
    definition = _suite_definition(model_test, tmp_path, rtol=0.0, atol=0.0)

    with pytest.raises(AssertionError):
        _run_case(
            model_test,
            monkeypatch,
            definition,
            actual={"output": np.array([actual])},
            expected={"output": np.array([expected])},
        )


@pytest.mark.parametrize(
    "config",
    [
        {"cosine_similarity_default": 0.99},
        {"cosine_similarity": 0.99},
        None,
    ],
)
def test_cosine_override_dict_without_wildcard_falls_back_to_effective_default(model_test, tmp_path, config):
    overrides = {"cosine_similarity_overrides": {"demo": {"logits": 0.5}}}
    options = {} if config is not None else {"cosine_similarity": 0.99}
    definition = _suite_definition(model_test, tmp_path, config={**(config or {}), **overrides}, **options)

    assert definition.cosine_similarity["logits"] == 0.5
    assert definition.cosine_similarity["output"] == 0.99


def test_cosine_override_dict_without_wildcard_and_default_uses_allclose(model_test, tmp_path):
    definition = _suite_definition(
        model_test, tmp_path, config={"cosine_similarity_overrides": {"demo": {"logits": 0.5}}}
    )

    assert "output" not in definition.cosine_similarity


@pytest.mark.parametrize("metric", ["rtol", "atol"])
@pytest.mark.parametrize("option", [None, 0.0])
def test_tolerance_override_dict_without_wildcard_falls_back_to_effective_default(model_test, tmp_path, metric, option):
    definition = _suite_definition(
        model_test, tmp_path, config={f"{metric}_overrides": {"demo": {"logits": 0.1}}}, **{metric: option}
    )
    builtin_default = model_test.DEFAULT_RTOL if metric == "rtol" else model_test.DEFAULT_ATOL

    assert getattr(definition, metric)["logits"] == 0.1
    assert getattr(definition, metric)["output"] == (builtin_default if option is None else option)


@pytest.mark.parametrize("threshold", ["0", "-0.5", "1.5", "nan", "abc"])
def test_cli_rejects_unusable_cosine_threshold(model_test, monkeypatch, tmp_path, threshold):
    monkeypatch.setattr(sys, "argv", ["model_test.py", "--suite", str(tmp_path), f"--cosine-similarity={threshold}"])
    monkeypatch.setattr(model_test, "ModelTestSuite", Mock())

    with pytest.raises(SystemExit):
        model_test.main()

    model_test.ModelTestSuite.assert_not_called()


@pytest.mark.parametrize("threshold", [0.0, -0.5, 1.5, float("nan")])
def test_suite_rejects_unusable_cosine_option(model_test, tmp_path, threshold):
    with pytest.raises(ValueError, match="greater than 0 and at most 1"):
        _suite_definition(model_test, tmp_path, cosine_similarity=threshold)


@pytest.mark.parametrize(
    "config",
    [
        {"cosine_similarity_default": 0.0},
        {"cosine_similarity": -0.5},
        {"cosine_similarity_overrides": {"demo": 0.0}},
        {"cosine_similarity_overrides": {"demo": {"*": 1.5}}},
        {"cosine_similarity_overrides": {"demo": {"output": -1.0}}},
    ],
)
def test_suite_rejects_unusable_configured_cosine_threshold(model_test, tmp_path, config):
    with pytest.raises(ValueError, match="greater than 0 and at most 1"):
        _suite_definition(model_test, tmp_path, config=config)
