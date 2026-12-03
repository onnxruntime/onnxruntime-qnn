# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import hashlib
import http.client
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
from archive_testdata import (
    _ONNX_NODE_GEN_SNIPPET,
    OrtCoreDep,
    _generate_onnx_node_tests,
    download_and_verify,
    ort_core_cache_path,
    parse_deps_txt,
    stage_sources,
    write_archives,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _sha1_of_file(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def test_parse_deps_txt_returns_url_and_sha1(tmp_path):
    deps_file = tmp_path / "deps.txt"
    deps_file.write_text(
        "# Comment\n"
        "abseil_cpp;https://example.com/abseil.zip;deadbeef\n"
        "ort_core;https://github.com/microsoft/onnxruntime/archive/refs/tags/v1.24.4.zip;c05dbfeb4841d9d1d0760ddb26d30d6d24352a67\n"
        "onnx;https://example.com/onnx.zip;cafebabe\n"
    )
    result = parse_deps_txt(deps_file)
    assert isinstance(result, OrtCoreDep)
    assert result.url == "https://github.com/microsoft/onnxruntime/archive/refs/tags/v1.24.4.zip"
    assert result.sha1 == "c05dbfeb4841d9d1d0760ddb26d30d6d24352a67"


def test_parse_deps_txt_raises_when_ort_core_missing(tmp_path):
    deps_file = tmp_path / "deps.txt"
    deps_file.write_text("abseil_cpp;https://example.com/abseil.zip;deadbeef\n")
    with pytest.raises(ValueError, match="ort_core"):
        parse_deps_txt(deps_file)


def test_ort_core_cache_path_matches_filecache_layout(tmp_path):
    """The cache path must match package_manager.py's FileCache (<root>/ort_core/<url-basename>) so a
    zip already fetched by fetch_cmake_deps.py is reused rather than re-downloaded."""
    url = "https://github.com/microsoft/onnxruntime/archive/refs/tags/v1.27.0.zip"
    assert ort_core_cache_path(tmp_path, url) == tmp_path / "ort_core" / "v1.27.0.zip"


def _make_fake_zip(path: Path) -> str:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("hello.txt", "world")
    return hashlib.sha1(path.read_bytes()).hexdigest()


def test_download_and_verify_uses_cache_when_sha_matches(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    fake_zip = cache_dir / "ort_core.zip"
    sha1 = _make_fake_zip(fake_zip)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("urlretrieve should not be called when cache is valid")

    monkeypatch.setattr("archive_testdata.urlretrieve", fail_if_called)

    result = download_and_verify(
        url="https://example.invalid/should-not-fetch.zip",
        sha1=sha1,
        cache_path=fake_zip,
    )
    assert result == fake_zip


def test_download_and_verify_removes_stale_cache_and_redownloads(tmp_path, monkeypatch):
    """Stale cached zip (wrong SHA) is deleted and re-fetched automatically."""
    stale_zip = tmp_path / "ort_core.zip"
    # Write a zip with different content from what we'll claim the "fresh" download has.
    with zipfile.ZipFile(stale_zip, "w") as zf:
        zf.writestr("stale.txt", "old content")

    # A second zip that urlretrieve will "download" — has a known SHA1.
    fresh_zip = tmp_path / "fresh.zip"
    fresh_sha1 = _make_fake_zip(fresh_zip)  # {"hello.txt": "world"}

    calls: list[str] = []

    def fake_urlretrieve(url: str, path: str) -> None:
        calls.append(path)
        shutil.copy(str(fresh_zip), path)

    monkeypatch.setattr("archive_testdata.urlretrieve", fake_urlretrieve)

    result = download_and_verify(
        url="https://example.invalid/",
        sha1=fresh_sha1,
        cache_path=stale_zip,
    )
    assert len(calls) == 1, "urlretrieve must be called exactly once for the stale-cache case"
    assert result == stale_zip
    assert stale_zip.exists()


def test_download_and_verify_raises_on_fresh_download_sha_mismatch(tmp_path, monkeypatch):
    """A persistent SHA mismatch is retried, then raises RuntimeError once attempts are exhausted."""
    cache = tmp_path / "ort_core.zip"
    downloaded = tmp_path / "downloaded.zip"
    _make_fake_zip(downloaded)  # has a real SHA1 ≠ "0"*40

    calls: list[str] = []

    def fake_urlretrieve(url: str, path: str) -> None:
        calls.append(path)
        shutil.copy(str(downloaded), path)

    monkeypatch.setattr("archive_testdata.urlretrieve", fake_urlretrieve)
    monkeypatch.setattr("archive_testdata.time.sleep", lambda _s: None)  # keep the retry loop fast

    with pytest.raises(RuntimeError, match="after 3 attempt"):
        download_and_verify(
            url="https://example.invalid/",
            sha1="0" * 40,
            cache_path=cache,
        )
    assert len(calls) == 3, "a persistent SHA mismatch should exhaust all download attempts"
    assert not cache.exists(), "the bad partial file must not be left in the cache"


def test_download_and_verify_retries_incomplete_read_then_succeeds(tmp_path, monkeypatch):
    """The observed CI failure (transient http.client.IncompleteRead) is retried and then succeeds."""
    cache = tmp_path / "ort_core.zip"
    good_zip = tmp_path / "good.zip"
    good_sha1 = _make_fake_zip(good_zip)

    attempts: list[str] = []

    def flaky_urlretrieve(url: str, path: str) -> None:
        attempts.append(path)
        if len(attempts) == 1:
            # Simulate a truncated transfer: write a partial file, then raise like urllib would.
            Path(path).write_bytes(b"partial")
            raise http.client.IncompleteRead(b"partial", 3451)
        shutil.copy(str(good_zip), path)

    monkeypatch.setattr("archive_testdata.urlretrieve", flaky_urlretrieve)
    monkeypatch.setattr("archive_testdata.time.sleep", lambda _s: None)

    result = download_and_verify(url="https://example.invalid/", sha1=good_sha1, cache_path=cache)
    assert len(attempts) == 2, "must retry after the first IncompleteRead"
    assert result == cache
    assert _sha1_of_file(cache) == good_sha1


def test_download_and_verify_content_addressed_cache_hit_skips_download(tmp_path, monkeypatch):
    """A cache file already matching the expected SHA1 is returned without any network call."""
    persistent = tmp_path / "ort_core-cachekey.zip"
    sha1 = _make_fake_zip(persistent)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("urlretrieve must not run on a persistent-cache hit")

    monkeypatch.setattr("archive_testdata.urlretrieve", fail_if_called)

    result = download_and_verify(url="https://example.invalid/", sha1=sha1, cache_path=persistent)
    assert result == persistent


def _make_tree(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)


def test_generate_onnx_node_tests_succeeds_when_onnx_installed(tmp_path, monkeypatch):
    """When the onnx package is importable, _generate_onnx_node_tests writes model.onnx files."""

    # Simulate the generator snippet, which writes <tmp>/<kind>/<case>/; only node/ must be kept.
    def fake_run(cmd, check, capture_output, text):
        assert cmd[1:3] == ["-c", _ONNX_NODE_GEN_SNIPPET]
        gen_root = Path(cmd[-1])
        (gen_root / "simple" / "test_sign_model").mkdir(parents=True)
        test_dir = gen_root / "node" / "test_abs"
        test_dir.mkdir(parents=True)
        (test_dir / "model.onnx").write_bytes(b"fake")
        ds_dir = test_dir / "test_data_set_0"
        ds_dir.mkdir()
        (ds_dir / "input_0.pb").write_bytes(b"inp")
        (ds_dir / "output_0.pb").write_bytes(b"out")

        class _Result:
            returncode = 0
            stdout = ""
            stderr = ""

        return _Result()

    monkeypatch.setattr("archive_testdata.subprocess.run", fake_run)

    out = tmp_path / "node_out"
    assert _generate_onnx_node_tests(out) is True
    assert (out / "test_abs" / "model.onnx").exists()
    assert (out / "test_abs" / "test_data_set_0" / "input_0.pb").exists()
    assert not (out / "simple").exists()


def test_node_gen_snippet_feeds_node_cases_to_cmd_tools_writer(tmp_path, monkeypatch):
    """The snippet must hand *node* test cases to cmd_tools.generate_data.

    ONNX >= 1.23 cmd_tools.generate_data only collects model ("simple") cases by itself, which
    exits 0 but writes no node/ directory. Run the snippet against stub onnx modules to check
    that the writer sees the node cases and the requested output directory.
    """
    import types

    node_cases = ["node-case"]
    seen = {}

    model_mod = types.ModuleType("onnx.backend.test.case.model")
    model_mod.collect_testcases = lambda: ["simple-case"]
    node_mod = types.ModuleType("onnx.backend.test.case.node")
    node_mod.collect_testcases = lambda op_type=None: node_cases
    cmd_tools_mod = types.ModuleType("onnx.backend.test.cmd_tools")

    def fake_generate_data(args):
        seen["cases"] = model_mod.collect_testcases()
        seen["output"] = args.output

    cmd_tools_mod.generate_data = fake_generate_data

    pkg_names = ["onnx", "onnx.backend", "onnx.backend.test", "onnx.backend.test.case"]
    stubs = {name: types.ModuleType(name) for name in pkg_names}
    stubs["onnx.backend.test.case.model"] = model_mod
    stubs["onnx.backend.test.case.node"] = node_mod
    stubs["onnx.backend.test.cmd_tools"] = cmd_tools_mod
    # Wire attributes so `import a.b.c as x` resolves through the parent packages.
    stubs["onnx"].backend = stubs["onnx.backend"]
    stubs["onnx.backend"].test = stubs["onnx.backend.test"]
    stubs["onnx.backend.test"].case = stubs["onnx.backend.test.case"]
    stubs["onnx.backend.test"].cmd_tools = cmd_tools_mod
    stubs["onnx.backend.test.case"].model = model_mod
    stubs["onnx.backend.test.case"].node = node_mod
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    out = str(tmp_path / "gen")
    monkeypatch.setattr(sys, "argv", ["-c", out])
    exec(compile(_ONNX_NODE_GEN_SNIPPET, "<node-gen-snippet>", "exec"), {})

    assert seen == {"cases": node_cases, "output": out}


def test_generate_onnx_node_tests_returns_false_when_no_node_dir(tmp_path, monkeypatch):
    """A zero exit status without a node/ subtree is treated as a failure."""

    def fake_run(cmd, check, capture_output, text):
        class _Result:
            returncode = 0
            stdout = ""
            stderr = ""

        return _Result()

    monkeypatch.setattr("archive_testdata.subprocess.run", fake_run)

    out = tmp_path / "node_out"
    assert _generate_onnx_node_tests(out) is False
    assert not out.exists()


def test_generate_onnx_node_tests_returns_false_when_onnx_missing(tmp_path, monkeypatch):
    """When onnx is not installed the subprocess fails and _generate_onnx_node_tests returns False."""

    def fake_run(cmd, check, capture_output, text):
        class _Result:
            returncode = 1
            stdout = ""
            stderr = "ERROR: No module named 'onnx'"

        return _Result()

    monkeypatch.setattr("archive_testdata.subprocess.run", fake_run)

    out = tmp_path / "node_out"
    assert _generate_onnx_node_tests(out) is False


def test_stage_sources_generates_node_when_absent(tmp_path, monkeypatch):
    """stage_sources calls _generate_onnx_node_tests when node/ is absent from onnx_src."""
    ort_core_src = tmp_path / "ort_core"
    onnx_src = tmp_path / "onnx"
    _make_tree(ort_core_src / "onnxruntime/test/testdata", {"a.onnx": "TD-A"})
    _make_tree(onnx_src / "backend/test/data/pytorch-converted", {"x.pb": "PC-X"})
    _make_tree(onnx_src / "backend/test/data/pytorch-operator", {"y.pb": "PO-Y"})
    # node/ is intentionally absent (ONNX >= 1.23.0 removed it)

    def fake_generate(output_dir: Path) -> bool:
        output_dir.mkdir(parents=True, exist_ok=True)
        test_dir = output_dir / "test_abs"
        test_dir.mkdir()
        (test_dir / "model.onnx").write_bytes(b"fake")
        return True

    monkeypatch.setattr("archive_testdata._generate_onnx_node_tests", fake_generate)

    stage = tmp_path / "stage"
    stage_sources(stage_root=stage, ort_core_src=ort_core_src, onnx_src=onnx_src)

    assert (stage / "testdata" / "a.onnx").read_text() == "TD-A"
    assert (stage / "node" / "test_abs" / "model.onnx").exists()


def test_stage_sources_raises_when_node_absent_and_generation_fails(tmp_path, monkeypatch):
    """stage_sources raises FileNotFoundError when node/ is absent and generation fails."""
    ort_core_src = tmp_path / "ort_core"
    onnx_src = tmp_path / "onnx"
    _make_tree(ort_core_src / "onnxruntime/test/testdata", {"a.onnx": "TD-A"})
    _make_tree(onnx_src / "backend/test/data/pytorch-converted", {"x.pb": "PC-X"})
    _make_tree(onnx_src / "backend/test/data/pytorch-operator", {"y.pb": "PO-Y"})
    # node/ absent and generation returns False

    monkeypatch.setattr("archive_testdata._generate_onnx_node_tests", lambda _: False)

    stage = tmp_path / "stage"
    with pytest.raises(FileNotFoundError, match="node"):
        stage_sources(stage_root=stage, ort_core_src=ort_core_src, onnx_src=onnx_src)


def test_stage_sources_lays_out_four_handles(tmp_path):
    ort_core_src = tmp_path / "ort_core"
    onnx_src = tmp_path / "onnx"
    _make_tree(ort_core_src / "onnxruntime/test/testdata", {"a.onnx": "TD-A"})
    _make_tree(onnx_src / "backend/test/data/pytorch-converted", {"x.pb": "PC-X"})
    _make_tree(onnx_src / "backend/test/data/pytorch-operator", {"y.pb": "PO-Y"})
    _make_tree(onnx_src / "backend/test/data/node", {"z.pb": "ND-Z"})

    stage = tmp_path / "stage"
    stage_sources(
        stage_root=stage,
        ort_core_src=ort_core_src,
        onnx_src=onnx_src,
    )
    assert (stage / "testdata" / "a.onnx").read_text() == "TD-A"
    assert (stage / "pytorch-converted" / "x.pb").read_text() == "PC-X"
    assert (stage / "pytorch-operator" / "y.pb").read_text() == "PO-Y"
    assert (stage / "node" / "z.pb").read_text() == "ND-Z"


def test_write_archives_emits_zip_and_tar_bz2(tmp_path):
    stage = tmp_path / "stage"
    _make_tree(stage / "testdata", {"a.onnx": "A"})
    _make_tree(stage / "pytorch-converted", {"b.pb": "B"})
    _make_tree(stage / "pytorch-operator", {"c.pb": "C"})
    _make_tree(stage / "node", {"d.pb": "D"})

    out = tmp_path / "out"
    out.mkdir()
    written = write_archives(stage_root=stage, output_dir=out)

    assert sorted(p.name for p in written) == ["onnxruntime-testdata.tar.bz2", "onnxruntime-testdata.zip"]

    with zipfile.ZipFile(out / "onnxruntime-testdata.zip") as z:
        names = sorted(z.namelist())
    assert names == ["node/d.pb", "pytorch-converted/b.pb", "pytorch-operator/c.pb", "testdata/a.onnx"]

    with tarfile.open(out / "onnxruntime-testdata.tar.bz2", "r:bz2") as t:
        names = sorted(m.name for m in t.getmembers() if m.isfile())
    assert names == ["node/d.pb", "pytorch-converted/b.pb", "pytorch-operator/c.pb", "testdata/a.onnx"]
