# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Host-side regression tests for QNN EP-context deployment paths."""

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import onnx
import pytest
from onnx import helper


@pytest.fixture
def deploy_tool(monkeypatch):
    # The SDK extension edits DLC records. Exercise ONNX serialization and path
    # handling with a fake updater so the test needs neither the SDK nor an NPU.
    sdk = types.ModuleType("libDlModelToolsPy312")
    sdk.DlcRecordType = types.SimpleNamespace(HTP_CACHE_RECORD=1)

    class FakeUpdater:
        def __init__(self, input_path, output_path=None):
            self.input_path = input_path
            self.output_path = output_path or input_path

        def is_valid(self):
            return True

        def initialize(self):
            return True

        def get_record_names_by_record_type(self, record_type, include_children):
            return ["cache_0", "cache_1"]

        def remove_record_and_get_names(self, name, record_type):
            return True, [name]

        def save(self):
            Path(self.output_path).write_bytes(b"stripped FCB")
            return True

    sdk.DlcUpdater = FakeUpdater
    monkeypatch.setitem(sys.modules, "libDlModelToolsPy312", sdk)
    # Importing the command adds its SDK directory to sys.path.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    source = Path(__file__).resolve().parents[4] / "onnxruntime/python/multi_soc/deploy_multi_soc_ep_context.py"
    spec = importlib.util.spec_from_file_location("deploy_context_path_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def deployment_args(tmp_path):
    node = helper.make_node("EPContext", [], [], domain="com.microsoft", embed_mode=0, ep_cache_context="original.bin")
    model = helper.make_model(helper.make_graph([node], "context", [], []))
    helper.set_model_props(model, {"ep_compatibility_info.QNNExecutionProvider": "v2:1:2.52:1:73,75:30,42:2,4:0"})
    input_onnx = tmp_path / "input.onnx"
    input_bin = tmp_path / "original.bin"
    onnx.save(model, input_onnx)
    input_bin.write_bytes(b"original FCB")
    return argparse.Namespace(
        input_onnx=str(input_onnx),
        input_bin=str(input_bin),
        output_onnx=str(tmp_path / "output.onnx"),
        output_bin=str(tmp_path / "stripped.bin"),
        remove_record="cache_0",
        inplace=False,
        list=False,
    )


@pytest.mark.parametrize("binary_directory", [".", "cache", "cache/nested"])
@pytest.mark.parametrize("relative_arguments", [False, True])
def test_saved_model_resolves_output_binary(
    deploy_tool, deployment_args, tmp_path, monkeypatch, binary_directory, relative_arguments
):
    output_model = tmp_path / "deployment" / "model.onnx"
    output_binary = output_model.parent / binary_directory / "stripped.bin"
    output_binary.parent.mkdir(parents=True, exist_ok=True)
    deployment_args.output_onnx = str(output_model)
    deployment_args.output_bin = str(output_binary)
    if relative_arguments:
        monkeypatch.chdir(tmp_path)
        deployment_args.output_onnx = str(output_model.relative_to(tmp_path))
        deployment_args.output_bin = str(output_binary.relative_to(tmp_path))

    deploy_tool.run_non_embed_mode(deployment_args)

    saved = onnx.load(output_model)
    attributes = {attribute.name: attribute for attribute in saved.graph.node[0].attribute}
    binary_reference = attributes["ep_cache_context"].s.decode("utf-8")
    assert not Path(binary_reference).is_absolute()
    assert ".." not in binary_reference
    assert (output_model.parent / binary_reference).resolve() == output_binary.resolve()
    assert output_binary.read_bytes() == b"stripped FCB"
    assert Path(deployment_args.input_bin).read_bytes() == b"original FCB"
    assert (
        onnx.load(deployment_args.input_onnx).graph.node[0].attribute
        == helper.make_node(
            "EPContext", [], [], domain="com.microsoft", embed_mode=0, ep_cache_context="original.bin"
        ).attribute
    )
    metadata = {entry.key: entry.value for entry in saved.metadata_props}
    assert metadata[deploy_tool._EP_COMPAT_KEY] == "v2:1:2.52:1:75:42:4:0"


@pytest.mark.parametrize("binary_directory", [".", "sibling"])
def test_binary_outside_model_directory_fails_before_save(deploy_tool, deployment_args, tmp_path, binary_directory):
    model_directory = tmp_path / "deployment"
    model_directory.mkdir()
    output_binary = tmp_path / binary_directory / "stripped.bin"
    output_binary.parent.mkdir(exist_ok=True)
    deployment_args.output_onnx = str(model_directory / "model.onnx")
    deployment_args.output_bin = str(output_binary)

    with pytest.raises(deploy_tool.DeployError, match="directory"):
        deploy_tool.run_non_embed_mode(deployment_args)

    assert not output_binary.exists()
    assert not Path(deployment_args.output_onnx).exists()
    assert Path(deployment_args.input_bin).read_bytes() == b"original FCB"


def test_inplace_model_keeps_nested_binary_reference(deploy_tool, deployment_args, tmp_path):
    binary = tmp_path / "cache" / "original.bin"
    binary.parent.mkdir()
    binary.write_bytes(b"original FCB")
    deployment_args.input_bin = str(binary)
    deployment_args.output_onnx = None
    deployment_args.output_bin = None
    deployment_args.inplace = True
    model = onnx.load(deployment_args.input_onnx)
    attributes = {attribute.name: attribute for attribute in model.graph.node[0].attribute}
    attributes["ep_cache_context"].s = b"cache/original.bin"
    onnx.save(model, deployment_args.input_onnx)

    deploy_tool.run_non_embed_mode(deployment_args)

    saved = onnx.load(deployment_args.input_onnx)
    attributes = {attribute.name: attribute for attribute in saved.graph.node[0].attribute}
    assert attributes["ep_cache_context"].s == b"cache/original.bin"
    assert binary.read_bytes() == b"stripped FCB"


def test_embedded_and_non_context_nodes_are_unchanged(deploy_tool, tmp_path):
    nodes = [
        helper.make_node("EPContext", [], [], embed_mode=1, ep_cache_context=b"embedded FCB"),
        helper.make_node("EPContext", [], [], ep_cache_context=b"default embedded FCB"),
        helper.make_node("Other", [], [], embed_mode=0, ep_cache_context="other.bin"),
        helper.make_node("EPContext", [], [], embed_mode=0),
    ]
    model = helper.make_model(helper.make_graph(nodes, "contexts", [], []))
    original = model.SerializeToString()

    deploy_tool._update_ep_cache_context_path(model, str(tmp_path / "cache/model.bin"), str(tmp_path / "model.onnx"))

    assert model.SerializeToString() == original


@pytest.mark.skipif(sys.platform != "win32", reason="Windows drive-relative paths")
def test_binary_on_another_drive_is_rejected(deploy_tool):
    model = helper.make_model(helper.make_graph([], "contexts", [], []))

    with pytest.raises(deploy_tool.DeployError, match="directory"):
        deploy_tool._update_ep_cache_context_path(model, r"D:\cache\model.bin", r"C:\deployment\model.onnx")
