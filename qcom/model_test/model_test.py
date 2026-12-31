#!/usr/bin/env python3
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import argparse
import logging
import numbers
from collections import defaultdict
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal, NamedTuple, cast, get_args

import accuracy_metrics as am
import jsonc
import numpy as np
import onnx
import onnxruntime_qnn
import pytest

import onnxruntime

DEFAULT_RTOL = 1e-3
DEFAULT_ATOL = 1e-5
DEFAULT_COSINE_SIMILARITY: float | None = None

BackendT = Literal["cpu", "gpu", "htp"]

_ep_plugin_loaded = False


def check_cosine_threshold(threshold: float, source: str) -> float:
    """
    Return threshold if it is a usable cosine-similarity threshold, in (0, 1].

    Zero and negative thresholds would accept NaN, all-zero and uncorrelated outputs,
    because the similarity of such outputs is reported as 0.0.
    """
    threshold = float(threshold)
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"{source} must be greater than 0 and at most 1, got {threshold}.")
    return threshold


def _cosine_threshold_arg(text: str) -> float:
    try:
        return check_cosine_threshold(float(text), "--cosine-similarity")
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


class ModelTestDef(NamedTuple):
    model_root: Path
    backend_type: BackendT
    rtol: Mapping[str, float]
    atol: Mapping[str, float]
    cosine_similarity: Mapping[str, float]
    enable_context: bool
    enable_cpu_fallback: bool

    def __repr__(self) -> str:
        return (
            f"{self.model_root.name}|{self.backend_type}"
            f"|enable_context:{self.enable_context}|cpu_fallback:{self.enable_cpu_fallback}"
        )


class ModelTestCase:
    def __init__(self, model_def: ModelTestDef) -> None:
        self.__model_root = model_def.model_root
        self.__rtol = model_def.rtol
        self.__atol = model_def.atol
        self.__cosine_similarity = model_def.cosine_similarity

        session_options = onnxruntime.SessionOptions()

        qnn_device, backend_path = get_qnn_ep_device(model_def.backend_type)
        session_options.add_provider_for_devices([qnn_device], {"backend_path": str(backend_path)})

        if not model_def.enable_cpu_fallback and model_def.backend_type != "cpu":
            session_options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")

        if model_def.enable_context:
            context_model_path = model_def.model_root / f"{model_def.model_root.name}_ctx.onnx"
            if context_model_path.exists():
                logging.debug(f"Clobbering stale context in {context_model_path}")
                context_model_path.unlink()
            session_options.add_session_config_entry("ep.context_enable", "1")
            session_options.add_session_config_entry("ep.context_file_path", str(context_model_path))

        logging.info(f"Preparing {self.__model_root.name}")
        self.__session = onnxruntime.InferenceSession(
            model_def.model_root / f"{model_def.model_root.name}.onnx",
            sess_options=session_options,
        )

    def load_inputs(self) -> list[dict[str, np.ndarray]]:
        return self.__tensors_from_files(self.input_paths)

    def load_outputs(self) -> list[dict[str, np.ndarray]]:
        return self.__tensors_from_files(self.output_paths)

    @property
    def input_names(self) -> list[str]:
        return [n.name for n in self.__session.get_inputs()]

    @property
    def input_shapes(self) -> list[list[int]]:
        return [n.shape for n in self.__session.get_inputs()]

    @property
    def input_paths(self) -> list[list[Path]]:
        return [list(ds.glob("input_*.pb")) for ds in self.__model_root.glob("test_data_set_*")]

    @property
    def output_names(self) -> list[str]:
        return [n.name for n in self.__session.get_outputs()]

    @property
    def output_shapes(self) -> list[list[int]]:
        return [n.shape for n in self.__session.get_outputs()]

    @property
    def output_paths(self) -> list[list[Path]]:
        return [list(ds.glob("output_*.pb")) for ds in self.__model_root.glob("test_data_set_*")]

    @staticmethod
    def __protos_from_files(data_sets: Iterable[Iterable[Path]]) -> list[list[onnx.TensorProto]]:
        return [[onnx.TensorProto.FromString(f.read_bytes()) for f in ds] for ds in data_sets]

    @classmethod
    def __tensors_from_files(cls, data_sets: Iterable[Iterable[Path]]) -> list[dict[str, np.ndarray]]:
        return [
            {node.name: onnx.numpy_helper.to_array(node) for node in dataset}
            for dataset in cls.__protos_from_files(data_sets)
        ]

    def run(self) -> None:
        try:
            inputs = self.load_inputs()
            expected = self.load_outputs()

            if len(inputs) == 0:
                logging.info(f"{self.__model_root.name} has no reference data.")
                return

            logging.info(f"Evaluating {self.__model_root.name} with {len(inputs)} reference datasets.")
            assert len(inputs) == len(expected)

            for ds_idx in range(len(inputs)):
                logging.debug(f"Inputs: { {n: t.shape for n, t in inputs[ds_idx].items()} }")
                logging.debug(f"Expected outputs: { {n: t.shape for n, t in expected[ds_idx].items()} }")
                actual = dict(
                    zip(
                        self.output_names,
                        cast(Sequence[np.ndarray], self.__session.run([], inputs[ds_idx])),
                        strict=False,
                    )
                )
                for name in expected[ds_idx]:
                    if name not in actual:
                        logging.debug(f"Actual outputs: { {n: t.shape for n, t in actual.items()} }")
                        raise ValueError(f"Output {name} not found in actual.")
                    atol = self.__atol[name]
                    rtol = self.__rtol[name]
                    try:
                        cosine_similarity = self.__cosine_similarity[name]
                    except KeyError:
                        cosine_similarity = None
                    logging.info(f"Comparing actual outputs for {name} to reference.")
                    if cosine_similarity is not None:
                        am.assert_cosine_similar(actual[name], expected[ds_idx][name], cosine_similarity)
                        logging.info(f"{name} is cosine-similar enough (threshold: {cosine_similarity})")
                    else:
                        np.testing.assert_allclose(actual[name], expected[ds_idx][name], atol=atol, rtol=rtol)
                        logging.info(f"{name} is close enough (rtol: {rtol}; atol: {atol})")
        finally:
            # Explicitly release the InferenceSession so GPU resources in the QNN
            # context memory are freed before the next test begins rather
            # than waiting for the garbage collector. Without this, accumulated sessions
            # across a test suite run can exhaust GPU memory and cause non-deterministic
            # failures in later tests.
            del self.__session


class ModelTestSuite:
    def __init__(
        self,
        suite_root: Path,
        backend_type: BackendT,
        rtol: float | None,
        atol: float | None,
        cosine_similarity: float | None,
        enable_context: bool,
        enable_cpu_fallback: bool,
    ) -> None:
        self.__suite_root = suite_root
        self.__backend_type: BackendT = backend_type
        config = self.__load_config()
        self.__enable_context = enable_context
        self.__enable_cpu_fallback = enable_cpu_fallback

        # Explicit options replace the configured suite defaults. Per-model overrides still take
        # precedence, and outputs they do not list fall back to these effective defaults.
        rtol_default = float(rtol if rtol is not None else cast(float, config.get("rtol_default", DEFAULT_RTOL)))
        atol_default = float(atol if atol is not None else cast(float, config.get("atol_default", DEFAULT_ATOL)))
        cosine_default = (
            cosine_similarity
            if cosine_similarity is not None
            else cast(
                float | None,
                config.get("cosine_similarity_default", config.get("cosine_similarity", DEFAULT_COSINE_SIMILARITY)),
            )
        )
        if cosine_default is not None:
            cosine_default = check_cosine_threshold(cosine_default, "cosine similarity default")

        self.__default_rtol = defaultdict(lambda: rtol_default)
        self.__default_atol = defaultdict(lambda: atol_default)
        self.__default_cosine_similarity: Mapping[str, float] = (
            defaultdict(lambda: cast(float, cosine_default)) if cosine_default is not None else {}
        )
        self.__rtol_overrides = self.__parse_overrides(config.get("rtol_overrides", {}), rtol_default)
        self.__atol_overrides = self.__parse_overrides(config.get("atol_overrides", {}), atol_default)
        self.__cosine_similarity_overrides = self.__parse_overrides(
            config.get("cosine_similarity_overrides", {}), cosine_default, check_cosine_threshold
        )

    @staticmethod
    def __parse_overrides(
        overrides: dict[str, numbers.Real | dict[str, numbers.Real]],
        default_tolerance: float | None,
        check: Callable[[float, str], float] | None = None,
    ) -> dict[str, Mapping[str, float]]:
        def to_tolerance(value: object, source: str) -> float:
            if not isinstance(value, numbers.Real):
                raise ValueError(f"{source} has unexpected value type.")
            return check(float(value), source) if check else float(value)

        parsed: dict[str, Mapping[str, float]] = {}
        for model, tolerance in overrides.items():
            if isinstance(tolerance, dict):
                default_tol = tolerance.get("*", default_tolerance)
                d: dict[str, float]
                if default_tol is None:
                    d = {}
                else:
                    wildcard = to_tolerance(default_tol, f"{model}[*]")
                    # Why we bind the tolerance to t: https://docs.astral.sh/ruff/rules/function-uses-loop-variable/
                    d = defaultdict(lambda t=wildcard: t)
                d.update({k: to_tolerance(v, f"{model}[{k}]") for k, v in tolerance.items() if k != "*"})
                parsed[model] = d
            else:
                scalar = to_tolerance(tolerance, model)
                parsed[model] = defaultdict(lambda t=scalar: t)
        return parsed

    def __load_config(self) -> dict:
        # I don't love that this file sits in the directory above the test suite, but
        # that's that the ORT tests do so we're sticking with it.
        config_path = self.__suite_root.parent / "onnx_backend_test_series_overrides.jsonc"
        if not config_path.exists():
            return {}
        return jsonc.load(config_path.open("rt"))

    @property
    def tests(self) -> Generator[ModelTestDef, None, None]:
        for test_root in self.__suite_root.iterdir():
            model_name = test_root.name
            rtol = self.__rtol_overrides.get(model_name, self.__default_rtol)
            atol = self.__atol_overrides.get(model_name, self.__default_atol)
            cosine_similarity = self.__cosine_similarity_overrides.get(model_name, self.__default_cosine_similarity)
            yield ModelTestDef(
                test_root,
                self.__backend_type,
                rtol,
                atol,
                cosine_similarity,
                self.__enable_context,
                self.__enable_cpu_fallback,
            )

    def run(self) -> None:
        for test in self.tests:
            ModelTestCase(test).run()


def get_backend_type(device_type: onnxruntime.OrtHardwareDeviceType) -> BackendT:
    return cast(
        BackendT,
        {
            onnxruntime.OrtHardwareDeviceType.CPU: "cpu",
            onnxruntime.OrtHardwareDeviceType.GPU: "gpu",
            onnxruntime.OrtHardwareDeviceType.NPU: "htp",
        }[device_type],
    )


def get_qnn_backend_path(backend_type: BackendT) -> Path:
    return Path(
        {
            "cpu": onnxruntime_qnn.get_qnn_cpu_path,
            "gpu": onnxruntime_qnn.get_qnn_gpu_path,
            "htp": onnxruntime_qnn.get_qnn_htp_path,
        }[backend_type]()
    )


def get_qnn_ep_device(backend_type: BackendT) -> tuple[onnxruntime.OrtEpDevice, Path]:
    """
    Get the QNN EP device.

    :return: A tuple of OrtEpDevice and a dict of backend names to QNN backend paths.
    """
    global _ep_plugin_loaded  # noqa: PLW0603
    if not _ep_plugin_loaded:
        onnxruntime.register_execution_provider_library("QNNExecutionProvider", onnxruntime_qnn.get_library_path())
        _ep_plugin_loaded = True

    ep_names = onnxruntime_qnn.get_ep_names()
    assert len(ep_names) == 1, f"Got {len(ep_names)} EP names, expected 1"

    qnn_ep_devices = [ed for ed in onnxruntime.get_ep_devices() if ed.ep_name == ep_names[0]]

    eps_and_devices = {get_backend_type(ed.device.type): ed for ed in qnn_ep_devices}

    if backend_type not in eps_and_devices:
        pytest.skip(f"QNN {backend_type.upper()} backend device not available on this machine")

    ep_device = eps_and_devices[backend_type]

    return ep_device, get_qnn_backend_path(backend_type)


def initialize_logging(log_name: str) -> None:
    log_format = f"[%(asctime)s] [{log_name}] [%(levelname)s] %(message)s"
    logging.basicConfig(level=logging.DEBUG, format=log_format, force=True)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--backend", default="htp", choices=get_args(BackendT), help="QNN backend to use.")
    suite_precedence = (
        " With --suite, this replaces the suite's configured default; per-model overrides in the"
        " suite config still take precedence."
    )
    parser.add_argument("--rtol", type=float, help="Relative tolerance." + suite_precedence)
    parser.add_argument("--atol", type=float, help="Absolute tolerance." + suite_precedence)
    parser.add_argument(
        "--cosine-similarity",
        type=_cosine_threshold_arg,
        help="Compare using cosine similarity with this threshold, in (0, 1], instead of abs/rel tolerance."
        + suite_precedence,
    )
    parser.add_argument("--enable-context", action="store_true", help="[HTP only] Create a context cache.")
    parser.add_argument("--enable-cpu-fallback", action="store_true", help="Allow execution to fall back to CPU.")

    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument("--model", type=Path, metavar="MODEL_DIR", help="Path to a single model's directory.")
    model_group.add_argument("--suite", type=Path, metavar="SUITE_DIR", help="Path to a test suite directory.")

    args = parser.parse_args()

    initialize_logging("model_test.py")

    if args.model:
        rtol = args.rtol if args.rtol is not None else DEFAULT_RTOL
        atol = args.atol if args.atol is not None else DEFAULT_ATOL
        cosine_similarity = args.cosine_similarity if args.cosine_similarity is not None else DEFAULT_COSINE_SIMILARITY

        ModelTestCase(
            ModelTestDef(
                args.model,
                args.backend,
                rtol=defaultdict(lambda: rtol),
                atol=defaultdict(lambda: atol),
                cosine_similarity=defaultdict(lambda: cosine_similarity) if cosine_similarity is not None else {},
                enable_context=args.enable_context,
                enable_cpu_fallback=args.enable_cpu_fallback,
            )
        ).run()
    elif args.suite:
        ModelTestSuite(
            args.suite,
            args.backend,
            rtol=args.rtol,
            atol=args.atol,
            cosine_similarity=args.cosine_similarity,
            enable_context=args.enable_context,
            enable_cpu_fallback=args.enable_cpu_fallback,
        ).run()
    else:
        raise RuntimeError("Unknown test mode")


if __name__ == "__main__":
    main()
