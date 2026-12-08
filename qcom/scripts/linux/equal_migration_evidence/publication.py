#!/usr/bin/env python3
"""Relay qualified local artifacts to the existing publisher without CI builds."""
import argparse
import hashlib
import http.server
import json
import re
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

PR = "b821d51408bbb519bccf34518c99a82c50bc77e3"
IDENTITY = "d54f84a64da204f66997e577e0e6504c63aa219ec93051c76f034ceb031f9390"
BINARY = "8fc800632fe98f578d75c9708ed4a644f5a76684f766a47e563293ffdeb8d583"
GROUPS = ["AveragePool", "Clip", "CumSum", "GlobalMaxPool", "LogicalCompare", "MaxPool", "Tile"]
PROFILE = "linux-x86_64-htp-simulator"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def prepare(repo, out):
    art = repo / "build/qnnep-migration/equal"
    capture = art / "linux-final/local-20261208T084911Z"
    identity, complete = read(capture / "identity.json"), read(capture / "complete.json")
    review = read(art / "pending-linux-coverage-reconciliation.json")
    assert identity["pr_head_sha"] == complete["source_sha"] == review["source_sha"] == PR
    assert identity["source_identity"] == complete["source_identity"] == IDENTITY
    assert all(review[k] for k in ("required_parity_reconciled", "enhancement_attribution_verified", "framework_reconciled"))
    assert (art / "canonical-build-exit.txt").read_text().strip() == "0"
    subprocess.run([str(repo / "venv/bin/python"), str(repo / "qcom/scripts/linux/equal_migration_evidence/preflight.py")], cwd=repo, check=True, stdout=subprocess.DEVNULL)
    build = repo / "build/linux-x86_64/RelWithDebInfo"
    assert sha(build / "onnxruntime_provider_test") == identity["binary_sha256"] == BINARY
    assert read(capture / "qualified-golden-publisher.status.json")["native_exit"] == 0
    accuracy = capture / "publisher-accuracy-results.json"
    passed = subprocess.check_output([str(repo / "venv/bin/python"), str(repo / "qcom/scripts/linux/filter_accuracy_pass_groups.py"), str(accuracy)], text=True).splitlines()
    assert sorted(passed) == GROUPS
    data = read(accuracy)
    cases = [c for s in data["testsuites"] for c in s["testsuite"]]
    assert len(cases) == 70 and all(c["result"] == "COMPLETED" and not c.get("failures") for c in cases)
    versions = subprocess.check_output(["bash", str(repo / "qcom/scripts/all/resolve_tool_versions.sh"), "--bin-dir=" + str(build)], cwd=repo, text=True)
    assert dict(line.split("=", 1) for line in versions.splitlines()) == {"qairt": "2.53.0", "ort": "1.30.0"}
    cache = build / "CMakeCache.txt"
    sdk = Path(re.search(r"^onnxruntime_QNN_HOME:[^=]+=(.+)$", cache.read_text(), re.M).group(1))
    out.mkdir(parents=True, exist_ok=False)
    payload = out / "payload"
    target = payload / "build/RelWithDebInfo"
    target.mkdir(parents=True)
    shutil.copy2(build / "onnxruntime_provider_test", target / "onnxruntime_provider_test")
    (target / "snapshot_accuracy_results").mkdir()
    shutil.copy2(accuracy, target / "snapshot_accuracy_results/accuracy_results.json")
    (target / "_deps/ort_core-src").mkdir(parents=True)
    shutil.copy2(build / "_deps/ort_core-src/VERSION_NUMBER", target / "_deps/ort_core-src/VERSION_NUMBER")
    (payload / "sdk").mkdir()
    shutil.copy2(sdk / "sdk.yaml", payload / "sdk/sdk.yaml")
    shutil.copytree(capture / "goldens", payload / "goldens")
    golden_files = sorted((payload / "goldens").rglob("*.json"))
    assert len(golden_files) == 68
    golden_hashes = {p.relative_to(payload / "goldens").as_posix(): sha(p) for p in golden_files}
    files = {p.relative_to(payload).as_posix(): sha(p) for p in payload.rglob("*") if p.is_file()}
    meta = {"source_sha": PR, "source_identity": IDENTITY, "local_evidence_sha": identity["evidence_sha"],
            "local_execution_id": "local-20261208T084911Z", "binary_sha256": BINARY,
            "original_build_cache_sha256": sha(cache), "accuracy_sha256": sha(accuracy),
            "qualification": "70 full-group Accuracy cases passed; framework 28 passed plus one ARM64-only expected skip; separate graph6 and combined22 passed",
            "coverage_review_sha256": sha(art / "pending-linux-coverage-reconciliation.json"),
            "golden_profile": PROFILE, "qairt_version": "2.53.0", "ort_version": "1.30.0", "htp_arch": 68,
            "passing_groups": GROUPS, "golden_count": 68, "golden_hashes": golden_hashes, "files": files,
            "cache_relocation": "Publisher-only version projection; original build cache hash retained. No CI build or execution is claimed."}
    write(payload / "qualification.json", meta)
    archive = out / "equal-publication-bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        for p in sorted(payload.rglob("*")):
            if p.is_file():
                stream.add(p, arcname=p.relative_to(payload).as_posix(), recursive=False)
    write(out / "bundle-identity.json", {"bundle_sha256": sha(archive), "bytes": archive.stat().st_size, "source_sha": PR, "binary_sha256": BINARY})
    print((out / "bundle-identity.json").read_text())


def stage(url, expected, out):
    assert re.fullmatch(r"[0-9a-f]{64}", expected)
    assert url == "http://10.37.29.113:8766/equal-publication-bundle.tar.gz"
    out.mkdir(parents=True, exist_ok=False)
    archive = out / "bundle.tar.gz"
    with urllib.request.urlopen(url, timeout=120) as src, archive.open("wb") as dest:
        shutil.copyfileobj(src, dest)
    assert sha(archive) == expected, "Bundle content differs from local qualification"
    with tarfile.open(archive) as stream:
        names = set()
        for member in stream.getmembers():
            path = PurePosixPath(member.name)
            assert member.isfile() and not path.is_absolute() and ".." not in path.parts and member.name not in names
            names.add(member.name)
            dest = out.joinpath(*path.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with stream.extractfile(member) as src, dest.open("wb") as target:
                shutil.copyfileobj(src, target)
    meta = read(out / "qualification.json")
    assert meta["source_sha"] == PR and meta["source_identity"] == IDENTITY and meta["binary_sha256"] == BINARY
    assert meta["passing_groups"] == GROUPS and meta["golden_count"] == 68
    assert names == set(meta["files"]) | {"qualification.json"}
    for rel, digest in meta["files"].items():
        assert sha(out / rel) == digest, rel
    binary = out / "build/RelWithDebInfo/onnxruntime_provider_test"
    binary.chmod(0o750)
    cache = binary.parent / "CMakeCache.txt"
    cache.write_text("# Publisher-only relocation; not a CI build cache.\nonnxruntime_QNN_HOME:PATH=" + str((out / "sdk").resolve()) + "\n")
    write(out / "relay-stage.json", {"bundle_sha256": expected, "original_build_cache_sha256": meta["original_build_cache_sha256"],
                                  "publisher_version_cache_sha256": sha(cache), "binary_sha256": sha(binary), "ci_build_or_test": False})
    print(json.dumps({"source_sha": PR, "groups": GROUPS, "goldens": 68, "binary_sha256": BINARY, "build_or_test": False}))


def verify(root):
    meta = read(root / "qualification.json")
    readback = root / "readback"
    manifest = read(readback / "manifest.json")
    assert manifest["git_sha"] == PR[:10]
    for key in ("golden_profile", "qairt_version", "ort_version", "passing_groups", "golden_count"):
        assert manifest[key] == meta[key], key
    actual = {p.relative_to(readback).as_posix(): sha(p) for p in readback.rglob("*.json") if p.name != "manifest.json"}
    assert actual == meta["golden_hashes"], "Published consumer store differs from qualified local golden bytes"
    write(root / "publication-verification.json", {"source_sha": PR, "source_identity": IDENTITY,
          "local_execution_id": meta["local_execution_id"], "binary_sha256": BINARY,
          "manifest": manifest, "all_68_golden_hashes_match": True, "ci_build_or_test": False,
          "local_native_readback_comparison": "pending; run original local binary with this downloaded store"})
    print(json.dumps({"published_git_sha": manifest["git_sha"], "archive_id": manifest["archive_id"], "golden_hashes_matched": 68}))


def serve(file):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_file(False)

        def do_GET(self):
            self.send_file(True)

        def send_file(self, body):
            if self.path != "/equal-publication-bundle.tar.gz":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(file.stat().st_size))
            self.send_header("Content-Type", "application/gzip")
            self.end_headers()
            if body:
                with file.open("rb") as src:
                    shutil.copyfileobj(src, self.wfile)
    http.server.HTTPServer(("10.37.29.113", 8766), Handler).serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("prepare", "stage", "verify", "serve"))
    p.add_argument("--repo", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--url")
    p.add_argument("--sha256")
    p.add_argument("--file", type=Path)
    args = p.parse_args()
    if args.mode == "prepare": prepare(args.repo.resolve(), args.out.resolve())
    elif args.mode == "stage": stage(args.url, args.sha256, args.out.resolve())
    elif args.mode == "verify": verify(args.out.resolve())
    else: serve(args.file.resolve())
