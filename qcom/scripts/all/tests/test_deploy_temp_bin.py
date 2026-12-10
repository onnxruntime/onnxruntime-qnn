# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Exercise embedded-context staging with real ONNX files and a fake SDK updater."""

import importlib.util
import sys
import types
from pathlib import Path

import onnx
import pytest
from onnx import helper


@pytest.fixture
def deploy(monkeypatch):
    sdk = types.ModuleType("libDlModelToolsPy312")
    sdk.DlcRecordType = types.SimpleNamespace(HTP_CACHE_RECORD=1)
    sdk.opened = []
    sdk.fail_initialize = False

    class Updater:
        def __init__(self, path):
            self.path = Path(path)
            sdk.opened.append(self.path)
            assert self.path.read_bytes() == b"embedded context"

        def is_valid(self):
            return True

        def initialize(self):
            return not sdk.fail_initialize

        def get_record_names_by_record_type(self, *args):
            return ["cache_0", "cache_1"]

        def remove_record_and_get_names(self, name, record_type):
            return True, [name]

        def save(self):
            self.path.write_bytes(b"stripped context")
            return True

    sdk.DlcUpdater = Updater
    monkeypatch.setitem(sys.modules, sdk.__name__, sdk)
    source = Path(__file__).resolve().parents[4] / "onnxruntime/python/multi_soc/deploy_multi_soc_ep_context.py"
    spec = importlib.util.spec_from_file_location("deploy_temp_bin_under_test", source)
    module = importlib.util.module_from_spec(spec)
    # The script prepends its SDK directory on import; keep that local to this test.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    spec.loader.exec_module(module)
    return module, sdk


@pytest.fixture
def model_args(tmp_path):
    node = helper.make_node(
        "EPContext", [], [], domain="com.microsoft", embed_mode=1, ep_cache_context=b"embedded context"
    )
    model = helper.make_model(helper.make_graph([node], "embedded", [], []))
    helper.set_model_props(model, {"ep_compatibility_info.QNNExecutionProvider": "v2:1:sdk:api:73,75:36,42:8,8:0"})
    input_path = tmp_path / "input.onnx"
    onnx.save(model, input_path)
    return types.SimpleNamespace(
        input_onnx=str(input_path),
        output_onnx=str(tmp_path / "output.onnx"),
        temp_bin=str(tmp_path / "stage.bin"),
        inplace=False,
        remove_record="cache_0",
        list=False,
    )


@pytest.mark.parametrize("target", ["unrelated", "input", "output", "inplace"])
@pytest.mark.parametrize("list_only", [False, True])
def test_existing_staging_target_is_preserved(deploy, model_args, tmp_path, target, list_only):
    module, sdk = deploy
    if target in ("input", "inplace"):
        model_args.temp_bin = model_args.input_onnx
    elif target == "output":
        model_args.temp_bin = model_args.output_onnx
        Path(model_args.temp_bin).write_bytes(b"previous output")
    else:
        Path(model_args.temp_bin).write_bytes(b"unrelated user data")
    if target == "inplace":
        model_args.inplace = True
        model_args.output_onnx = None
    if list_only:
        model_args.remove_record = None
        model_args.list = True
    original = {path: path.read_bytes() for path in tmp_path.iterdir()}

    with pytest.raises(module.DeployError, match="--temp_bin"):
        module.run_embed_mode(model_args)

    assert sdk.opened == []
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == original


@pytest.mark.parametrize("alias", [False, True])
def test_new_staging_path_cannot_be_output_model(deploy, model_args, tmp_path, alias):
    module, sdk = deploy
    model_args.temp_bin = model_args.output_onnx
    if alias:
        intermediate = tmp_path / "subdirectory"
        intermediate.mkdir()
        model_args.temp_bin = str(intermediate / ".." / "output.onnx")
    before = Path(model_args.input_onnx).read_bytes()

    with pytest.raises(module.DeployError, match="--temp_bin"):
        module.run_embed_mode(model_args)

    assert sdk.opened == []
    assert Path(model_args.input_onnx).read_bytes() == before
    assert not Path(model_args.output_onnx).exists()


@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize("fail_initialize", [False, True])
def test_owned_staging_file_is_cleaned_up(deploy, model_args, automatic, fail_initialize):
    module, sdk = deploy
    if automatic:
        model_args.temp_bin = None
    sdk.fail_initialize = fail_initialize
    before = Path(model_args.input_onnx).read_bytes()

    if fail_initialize:
        with pytest.raises(module.DeployError, match="initialize"):
            module.run_embed_mode(model_args)
        assert not Path(model_args.output_onnx).exists()
    else:
        module.run_embed_mode(model_args)
        output = onnx.load(model_args.output_onnx)
        _, payload, _ = module._find_embedded_ctx_node(output)
        assert payload.s == b"stripped context"
        assert output.metadata_props[0].value == "v2:1:sdk:api:75:42:8:0"

    assert len(sdk.opened) == 1
    assert not sdk.opened[0].exists()
    assert Path(model_args.input_onnx).read_bytes() == before
