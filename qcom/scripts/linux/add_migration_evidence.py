"""Validation-branch-only Linux capture driver; no operator source or routing changes."""
import argparse
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from add_compare_lcov import parse_lcov, summarize


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def run(argv, root, env, log):
    started = time.monotonic()
    print("Running " + json.dumps(argv), flush=True)
    with log.open("x", encoding="utf-8") as stream:
        result = subprocess.run(argv, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
    print(f"Exit {result.returncode}; {time.monotonic()-started:.1f}s; {log.name}", flush=True)
    return {"argv": argv, "exit": result.returncode, "wall_seconds": time.monotonic()-started,
            "log_sha256": digest(log)}


def coverage_environment(repo):
    # GenerateCoverageTask uses TaskLibrary's DEFAULT_VENV_PATH. The nested
    # build's build/linux-x86_64/venv-3.10 contains compiler dependencies only.
    venv = repo / "venv"
    env = os.environ.copy()
    env["VIRTUAL_ENV"] = str(venv)
    env["PATH"] = str(venv / "bin") + os.pathsep + env["PATH"]
    probes = {}
    for name, arguments in (("python", ["--version"]), ("lcov_cobertura", ["--help"])):
        executable = venv / "bin" / name
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise RuntimeError("Canonical report tool missing: " + str(executable))
        probe = subprocess.run([str(executable), *arguments], cwd=repo, env=env,
                               capture_output=True, text=True, timeout=30)
        if probe.returncode:
            raise RuntimeError("Canonical report tool probe failed: " + str(executable))
        probes[name] = {"path": str(executable), "exit": probe.returncode,
                        "output": (probe.stdout + probe.stderr).strip()}
    return env, probes


def identity(repo, config, output):
    for path, tree in config["source_trees"].items():
        if git(repo, "rev-parse", "HEAD:" + path) != tree:
            raise RuntimeError("Current source differs from submitted source: " + path)
    if git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Dirty tracked source on validation branch")
    binary = repo / "build/linux-x86_64/RelWithDebInfo/onnxruntime_provider_test"
    notes = list((repo / "build/linux-x86_64").rglob("*.gcno"))
    if not binary.is_file() or not notes:
        raise RuntimeError("Missing binary/instrumentation after canonical build")
    value = {"workflow_head": git(repo, "rev-parse", "HEAD"), "submitted_source_head": config["submitted_head"],
             "source_trees": config["source_trees"], "binary_sha256": digest(binary), "gcno_count": len(notes),
             "build_outer_exit": 0, "build_proof": "Called only after the canonical build command exited zero in the same workflow step",
             "command": "python3 qcom/build_and_test.py --target-py-version 3.10 coverage_build_linux_x86_64",
             "captured_utc": datetime.now(timezone.utc).isoformat()}
    resolved = subprocess.run(["bash", str(repo / "qcom/scripts/all/resolve_tool_versions.sh"),
                               "--bin-dir=" + str(binary.parent), "both"], capture_output=True, text=True)
    if resolved.returncode:
        raise RuntimeError("Unable to establish QAIRT/ORT build identity")
    value["resolved_versions"] = resolved.stdout.strip()
    _, value["coverage_tools"] = coverage_environment(repo)
    save(output / "build-proof.json", value)
    return value


def inspect_results(path, expected_names):
    data = json.loads(path.read_text(encoding="utf-8"))
    records = []
    for suite in data["testsuites"]:
        for case in suite["testsuite"]:
            name = suite["name"] + "." + case["name"]
            outcome = ("failure" if case.get("failures") or case.get("errors") else
                       "skip" if case.get("skipped") or case.get("result") == "SKIPPED" else
                       "pass" if case.get("status") == "RUN" and case.get("result") == "COMPLETED" else "not executed")
            records.append({"name": name, "outcome": outcome, "skip": case.get("skipped", []),
                            "failures": case.get("failures", []), "errors": case.get("errors", [])})
    names = [r["name"] for r in records]
    if len(names) != len(set(names)) or set(names) != set(expected_names):
        raise RuntimeError("Capture registration/results inventory mismatch: " + str(path))
    return {"records": records, "counts": {o: sum(r["outcome"] == o for r in records)
                                             for o in ("pass", "skip", "failure", "not executed")}}


def union(left, right):
    result = {}
    for path in set(left) | set(right):
        result[path] = {k: left.get(path, {}).get(k, set()) | right.get(path, {}).get(k, set())
                        for k in ("lines", "branches")}
    return result


def capture(repo, config, output):
    proof = json.loads((output / "build-proof.json").read_text())
    binary = repo / "build/linux-x86_64/RelWithDebInfo/onnxruntime_provider_test"
    if proof["binary_sha256"] != digest(binary):
        raise RuntimeError("Binary changed after successful build proof")
    env, probes = coverage_environment(repo)
    if probes != proof["coverage_tools"]:
        raise RuntimeError("Coverage tools changed after build preflight")
    env["LD_LIBRARY_PATH"] = str(binary.parent) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    env["QNN_UT_SNAPSHOT_GOLDEN_DIR"] = str(output / "local-goldens")
    env["QNN_UT_SNAPSHOT_GOLDEN_UPDATE"] = "1"
    snapshot_cases = [name for g in ("focused_parity", "enhancement") for name in config["groups"][g]
                      if name.startswith("QnnSnapshot_")]
    update = run([str(binary), "--gtest_filter=" + ":".join(snapshot_cases),
                  "--gtest_output=json:" + str(output / "golden-update-results.json")], binary.parent, env,
                 output / "golden-update.log")
    update["results"] = inspect_results(output / "golden-update-results.json", snapshot_cases)
    save(output / "golden-update-status.json", update)
    if update["exit"] != 0 or update["results"]["counts"]["failure"]:
        raise RuntimeError("Golden preparation failed; do not capture against incomplete goldens")
    env["QNN_UT_SNAPSHOT_GOLDEN_UPDATE"] = "0"
    captures, traces = {}, {}
    for group, names in config["groups"].items():
        directory = output / group
        directory.mkdir(exist_ok=False)
        listing = run([str(binary), "--gtest_list_tests", "--gtest_filter=" + ":".join(names)],
                      binary.parent, env, directory / "registration.log")
        if listing["exit"]:
            raise RuntimeError("Registration command failed: " + group)
        listed, suite = [], ""
        for line in (directory / "registration.log").read_text().splitlines():
            content = line.split("#", 1)[0].rstrip()
            if content and not content.startswith(" ") and content.endswith("."):
                suite = content[:-1]
            elif suite and content.startswith("  ") and content.strip():
                listed.append(suite + "." + content.strip())
        if set(listed) != set(names) or len(listed) != len(names):
            raise RuntimeError("Listed testcase inventory mismatch before capture: " + group)
        env["GTEST_OUTPUT"] = "json:" + str(directory / "results.json")
        command = ["bash", str(repo / "qcom/scripts/linux/add_collect_linux_coverage.sh"),
                   "--repo-root=" + str(repo), "--output-dir=" + str(directory), "--test-filter=" + ":".join(names)]
        status = run(command, repo, env, directory / "capture.log")
        status["results"] = inspect_results(directory / "results.json", names)
        info = directory / "coverage_lcov_filtered.info"
        if not info.is_file() or not info.stat().st_size:
            raise RuntimeError("Missing usable LCOV: " + group)
        status["lcov_sha256"] = digest(info)
        status["binary_sha256"] = digest(binary)
        if status["binary_sha256"] != proof["binary_sha256"]:
            raise RuntimeError("Binary changed between captures")
        save(directory / "status.json", status)
        captures[group] = status
        traces[group] = parse_lcov(info)
    comparisons = {
        "legacy_vs_parity": summarize(traces["legacy"], traces["focused_parity"]),
        "legacy_vs_parity_and_owners": summarize(traces["legacy"], union(traces["focused_parity"], traces["framework"])),
        "enhancement_delta": summarize(union(traces["focused_parity"], traces["framework"]),
                                        union(union(traces["focused_parity"], traces["framework"]), traces["enhancement"]))}
    for name, value in comparisons.items():
        save(output / (name + ".json"), value)
    result = {"build": proof, "captures": captures,
              "summary": {name: {"lost_lines": sum(len(f["lost_lines"]) for f in value.values()),
                                  "lost_branches": sum(len(f["lost_branches"]) for f in value.values()),
                                  "gained_lines": sum(len(f["gained_lines"]) for f in value.values()),
                                  "gained_branches": sum(len(f["gained_branches"]) for f in value.values())}
                          for name, value in comparisons.items()},
              "contract_loss_attribution": "pending agent review of raw line/branch identities and assertion owners",
              "golden_qualification": "local generation/comparison only; numerical cases forced by exact filters; not published goldens"}
    save(output / "summary.json", result)
    print(json.dumps(result["summary"], indent=2), flush=True)
    if any(s["exit"] or s["results"]["counts"]["failure"] or s["results"]["counts"]["not executed"] or
           s["results"]["counts"]["skip"] for s in captures.values()):
        raise RuntimeError("Measured failure/skip retained with LCOV; inspect independently before claiming parity")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("record-build", "capture"))
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    config = json.loads((Path(__file__).parent / "add_migration_capture_config.json").read_text())
    output = repo / "build/linux-x86_64/RelWithDebInfo/coverage/add-migration"
    output.mkdir(parents=True, exist_ok=True)
    identity(repo, config, output) if args.mode == "record-build" else capture(repo, config, output)


if __name__ == "__main__":
    main()
