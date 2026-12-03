"""Temporary current-source evidence; keep off the And migration PR branch."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time

from compare_lcov import parse_lcov, summarize

SOURCE = "63b6828f3c8d6c99b92fa1d417e6f0aa81254596"
HELPERS = Path(__file__).resolve().parent
ROOT = HELPERS.parents[3]
BUILD = ROOT / "build/linux-x86_64"
BIN = BUILD / "RelWithDebInfo"
OUT = ROOT / "build/qnnep-migration/and/independent-ci"
IDS = ("And_Bool_Rank2_TruthTable", "And_Bool_Rank4_MultidirectionalBroadcast", "And_Bool_Rank2_StaticRhs")
TIERS = ("QnnUnit_And_ComponentTest.ValidatesBoolTensorContract/", "QnnSnapshot_And_OpBuilderTest.Case/", "QnnAcc_And_AccuracyTest.Case/")
LEGACY = "QnnHTPBackendTests.BinaryOp_And4D"
POWER = (
    "QnnUnit_HtpPowerConfigManagerTest.SetState_BalancedRun_TimeoutRelaxesHtp",
    "QnnUnit_HtpPowerConfigManagerTest.SetState_LeakedRunStart_TimeoutSkipsRelaxUntilDrained",
    "QnnUnit_HtpPowerConfigManagerTest.SetState_UnpairedRunDone_ClampsAndStillRelaxes",
    "QnnUnit_HtpPowerConfigManagerTest.SetState_ConcurrentRuns_RelaxGatedUntilLastDone",
    "QnnUnit_HtpPowerConfigManagerTest.Fixture_RestoresModuleStateAfterTimerTeardown",
)
NESTED = ("QnnUnit_OrtApiTest.NestedGlobalApiOverrides_RestoreEachModuleAtEachScope",)
GUARDS = tuple("QnnUnit_HtpPowerStateGuardTest." + name for name in (
    "InvalidPowerConfigIsNoOp", "SuccessfulPostRunPreventsDestructorRetry",
    "EarlyReturnWithoutPostRunRelaxesHtpOnce", "ScopeExitKeepsTimeoutGatedUntilLastRunCompletes",
    "FailedPostRunIsRetriedByDestructor",
))
OWNERS = (
    "QnnUnit_BackendManagerTest.SetupBackend_InvalidPath_ReturnsError",
    "QnnUnit_BackendManagerHtpTest.SetupBackend_HTP_Succeeds",
    "QnnUnit_BackendManagerHtpTest.SetupBackend_HTP_WithHtpArch_ReportsPlatformArch",
    "QnnUnit_ProviderFactoryTest.GetSupportedDevices_NpuQualcomm_CreatesEpDevice",
    "QnnUnit_BackendProfilingManagerTest.InitializeForCurrentConsumers_ProfilingOff_DoesNotCreateProfileHandle",
    *POWER, *NESTED, *GUARDS,
)
WINDOWS_THREAD_OWNER = "QnnUnit_ThreadPoolTest.WaitForQueuedJobsToFinishWaitsForEveryJob"
ALLOWED = {".github/workflows/qualcomm-internal-coverage.yml",
           "qcom/scripts/windows/and_migration_evidence/capture.py", *[
    "qcom/scripts/linux/and_migration_evidence/" + name
    for name in ("capture.py", "collect_linux_coverage.sh", "compare_lcov.py")
]}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def run(args, label, env, cwd=ROOT, timeout=1800):
    start = time.time()
    timed_out = False
    with (OUT / (label + ".log")).open("w") as log:
        process = subprocess.Popen(args, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            code = process.wait()
    result = dict(command=args, cwd=str(cwd), exit_code=code, timed_out=timed_out, seconds=time.time() - start)
    write(OUT / (label + "-invocation.json"), result)
    print(label, "exit", code, "timeout", timed_out, flush=True)
    return result


def verify(path, expected, update=False):
    report = json.loads(path.read_text())
    cases = {}
    for suite in report["testsuites"]:
        for case in suite["testsuite"]:
            name = suite["name"] + "." + case["name"]
            assert name not in cases, name
            cases[name] = case
    assert set(cases) == set(expected), (str(path), sorted(cases), expected)
    for name, case in cases.items():
        assert case.get("status") == "RUN" and not case.get("failures"), (name, case)
        if update:
            assert case.get("result") == "SKIPPED" and "golden updated" in str(case.get("skipped", [])), (name, case)
        else:
            assert case.get("result") == "COMPLETED" and not case.get("skipped"), (name, case)
    return dict(matched=len(cases), passed=0 if update else len(cases), skipped=len(cases) if update else 0, failed=0)


def union(*reports):
    result = {}
    for report in reports:
        for name, values in report.items():
            dest = result.setdefault(name, {"lines": set(), "branches": set()})
            for key in dest:
                dest[key].update(values[key])
    return result


def universe(path):
    files, current = {}, None
    for raw in path.read_text().splitlines():
        if raw.startswith("SF:"):
            current = raw[3:]
            assert "/onnxruntime/core/providers/qnn/" in current, current
            files.setdefault(current, {"lines": set(), "branches": set()})
        elif current and raw.startswith("DA:"):
            files[current]["lines"].add(int(raw[3:].split(",", 1)[0]))
        elif current and raw.startswith("BRDA:"):
            line, block, branch, _ = raw[5:].split(",")
            files[current]["branches"].add((int(line), block, branch))
        elif raw == "end_of_record":
            current = None
    assert files and any(values["lines"] for values in files.values()), "Empty LCOV source universe"
    return files


def counts(report):
    return dict(files=len(report), lines=sum(len(v["lines"]) for v in report.values()), branches=sum(len(v["branches"]) for v in report.values()))


def retain_capture_evidence(folder):
    # The CI artifact retains LCOV, GTest and structured coverage reports. HTML
    # is reconstructible and is transient here to bound disk use on the runner.
    owned = folder.resolve()
    assert owned.parent == OUT.resolve(), "Unexpected capture output root"
    for path in folder.iterdir():
        assert path.resolve().is_relative_to(owned), "Output symlink escaped owned capture"
        if path.is_dir():
            shutil.rmtree(path)
        elif path.suffix not in (".info", ".json", ".xml", ".log"):
            path.unlink()
    return {path.name: sha(path) for path in folder.iterdir() if path.is_file()}


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    assert set(git("diff", "--name-only", SOURCE, "HEAD").splitlines()) == ALLOWED
    assert not git("status", "--porcelain=v1", "--ignore-submodules=all")
    assert (OUT.parent / "canonical-build-exit.txt").read_text().strip() == "0"
    for path in ("onnxruntime", "cmake", "qcom/build_and_test.py", "qcom/ep_build"):
        assert git("ls-tree", "-r", "HEAD", path) == git("ls-tree", "-r", SOURCE, path)
    binary = BIN / "onnxruntime_provider_test"
    assert binary.is_file() and os.access(binary, os.X_OK)
    notes = sorted(BUILD.rglob("*.gcno"))
    assert notes and any("qnn" in str(p).lower() for p in notes)
    cache = (BIN / "CMakeCache.txt").read_text()
    assert re.search(r"onnxruntime_QNN_ENABLE_INTERNAL_TEST_SYMBOLS:BOOL=ON", cache)
    assert re.search(r"(--coverage|-fprofile-arcs|ENABLE_COVERAGE:BOOL=ON|onnxruntime.*COVERAGE:BOOL=ON)", cache, re.I)
    note_identity = {str(p.relative_to(BUILD)): sha(p) for p in notes}
    write(OUT / "gcno-manifest.json", note_identity)
    identity = dict(source_sha=SOURCE, validation_ref_sha=git("rev-parse", "HEAD"), source_equivalence=True,
                    source_tree_sha=git("rev-parse", SOURCE + "^{tree}"), changed_files=sorted(ALLOWED),
                    build="coverage_build_linux_x86_64 final outer exit0", config="RelWithDebInfo/internal symbols/coverage",
                    backend_profile="Linux x86_64 HTP simulator", gcno_count=len(notes), binary_sha256=sha(binary),
                    cache_sha256=sha(BIN / "CMakeCache.txt"), run_id=os.environ.get("GITHUB_RUN_ID"),
                    runner_resources=dict(logical_cpus=os.cpu_count(), affinity_cpus=len(os.sched_getaffinity(0)),
                                          disk_free_bytes=shutil.disk_usage(ROOT).free),
                    platform_exclusions={WINDOWS_THREAD_OWNER: "_WIN32 compile gate; retained in the approved Windows/v81 owner run",
                                         "QnnUnit_ExecutionProviderTest.Ctor_GraphPrepareThreads*": "Windows compile gates; retained Windows parser owners"},
                    golden_status="Not generated/compared/qualified yet; no artifact publication to golden store")
    write(OUT / "identity.json", identity)
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(BIN) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["PATH"] = str(ROOT / "venv/bin") + ":" + env["PATH"]
    for key in ("QNN_UT_SNAPSHOT_GOLDEN_DIR", "QNN_UT_SNAPSHOT_GOLDEN_UPDATE", "GTEST_OUTPUT", "GTEST_FILTER"):
        env.pop(key, None)
    focused = [tier + sid for tier in TIERS for sid in IDS]
    selected = [LEGACY, *focused, *OWNERS]
    assert len(OWNERS) == 16 and len(selected) == len(set(selected)) == 26
    assert run([str(binary), "--gtest_list_tests", "--gtest_filter=" + ":".join(selected)], "listing", env, BIN)["exit_code"] == 0
    listing, suite = set(), ""
    for raw in (OUT / "listing.log").read_text().splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if line and not line[0].isspace() and line.endswith("."):
            suite = line.strip()
        elif line.startswith("  ") and suite:
            listing.add(suite + line.strip())
    assert listing == set(selected), (sorted(listing), selected)
    write(OUT / "registration.json", dict(expected=selected, observed=sorted(listing), count=len(listing)))
    assert run(["bash", str(ROOT / "qcom/scripts/all/resolve_tool_versions.sh"), "--bin-dir=" + str(BIN), "both"], "versions", env)["exit_code"] == 0
    identity["versions"] = dict(line.split("=", 1) for line in (OUT / "versions.log").read_text().splitlines() if "=" in line)
    assert identity["versions"].get("qairt") and identity["versions"].get("ort")
    write(OUT / "identity.json", identity)
    goldens = OUT / "goldens"
    goldens.mkdir()
    env["QNN_UT_SNAPSHOT_GOLDEN_DIR"] = str(goldens)
    snapshots = [TIERS[1] + sid for sid in IDS]
    outcomes, issues, reports = {}, [], {}
    invocation = run([str(binary), "--gtest_filter=" + ":".join(snapshots), "--gtest_output=json:" + str(OUT / "golden-update.json")], "golden-update", dict(env, QNN_UT_SNAPSHOT_GOLDEN_UPDATE="1"), BIN)
    try:
        assert invocation["exit_code"] == 0 and not invocation["timed_out"]
        outcomes["golden-update"] = verify(OUT / "golden-update.json", snapshots, True)
        assert len(list(goldens.rglob("*.json"))) == 3
    except Exception as error:
        issues.append(dict(phase="golden-update", error=str(error)))
        outcomes["golden-update"] = dict(valid=False, invocation=invocation, error=str(error))
    captures = {
        "legacy": [LEGACY],
        "parity-graph": [tier + IDS[0] for tier in TIERS[:2]],
        "parity-all": [tier + IDS[0] for tier in TIERS],
        "enhancements": [tier + sid for tier in TIERS for sid in IDS[1:]],
        # Capture the required all-tier comparison BEFORE supplemental owners.
        "focused-combined": focused,
        "power-isolated": list(POWER),
        "nested-isolated": list(NESTED),
        "guards-isolated": list(GUARDS),
        "owners": list(OWNERS),
        "mixed": [*focused, *OWNERS],
    }
    write(OUT / "capture-plan.json", captures)
    reference_universe = None
    for label, cases in captures.items():
        assert shutil.disk_usage(ROOT).free >= 256 * 1024 * 1024, "Less than256MiB free; no further capture started"
        folder = OUT / label
        folder.mkdir()
        invocation = run(["bash", str(HELPERS / "collect_linux_coverage.sh"), "--repo-root=" + str(ROOT), "--output-dir=" + str(folder), "--test-filter=" + ":".join(cases)], label, dict(env, GTEST_OUTPUT="json:" + str(folder / "results.json")))
        try:
            assert invocation["exit_code"] == 0 and not invocation["timed_out"], "Test/collector failed; this LCOV is diagnostic only"
            outcome = verify(folder / "results.json", cases)
            path = folder / "coverage_lcov_filtered.info"
            scope = universe(path)
            report = parse_lcov(path)
            assert any(values["lines"] for values in report.values()), "No covered provider lines"
            if reference_universe is None:
                assert label == "legacy"
                reference_universe = scope
            else:
                assert scope == reference_universe, "Executable line/branch universe changed"
            reports[label] = report
            outcomes[label] = dict(valid=True, **outcome, coverage=counts(report), executable=counts(scope), lcov_sha256=sha(path))
        except Exception as error:
            issues.append(dict(phase=label, error=str(error)))
            outcomes[label] = dict(valid=False, invocation=invocation, error=str(error), evidence="Retained diagnostic results/LCOV; excluded from parity comparisons")
        outcomes[label]["retained_artifact_sha256"] = retain_capture_evidence(folder)
        write(OUT / "outcomes.json", outcomes)
        write(OUT / "issues.json", issues)
        assert sha(binary) == identity["binary_sha256"], "Binary changed; stop capture"
    comparisons = {
        "legacy-vs-parity-graph": ("legacy", ("parity-graph",)),
        "legacy-vs-parity-all": ("legacy", ("parity-all",)),
        "legacy-vs-parity-graph-and-owners": ("legacy", ("parity-graph", "owners")),
        "legacy-vs-parity-all-and-owners": ("legacy", ("parity-all", "owners")),
        "parity-graph-vs-with-enhancements": ("parity-graph", ("parity-graph", "enhancements")),
        "parity-all-vs-with-enhancements": ("parity-all", ("parity-all", "enhancements")),
    }
    totals = {}
    for label, (baseline, candidates) in comparisons.items():
        if baseline not in reports or not all(name in reports for name in candidates):
            totals[label] = dict(valid=False, reason="Required capture failed or invalid; no no-loss claim")
            continue
        old, new = reports[baseline], union(*(reports[name] for name in candidates))
        result = summarize(old, new)
        write(OUT / (label + ".json"), result)
        totals[label] = dict(valid=True, baseline=counts(old), candidate=counts(new), executable=counts(reference_universe), **{
            key: sum(len(value[key]) for value in result.values())
            for key in ("lost_lines", "lost_branches", "gained_lines", "gained_branches")
        })
    write(OUT / "comparison-totals.json", totals)
    assert {str(p.relative_to(BUILD)): sha(p) for p in sorted(BUILD.rglob("*.gcno"))} == note_identity
    assert sha(BIN / "CMakeCache.txt") == identity["cache_sha256"]
    identity["goldens"] = [{"path": str(p.relative_to(OUT)), "sha256": sha(p)} for p in sorted(goldens.rglob("*.json"))]
    compared = outcomes.get("focused-combined", {}).get("valid", False)
    identity["golden_status"] = "Generated3 and combined focused9 compared on this identity; CI-local, qualification/semantic review pending, not published to golden store" if compared and not any(issue["phase"] == "golden-update" for issue in issues) else "Generation/comparison incomplete; inspect outcomes/issues"
    logs = "\n".join(p.read_text(errors="replace") for p in OUT.glob("*.log"))
    identity["actual_architecture_output"] = sorted(set(re.findall(r"(?:QNN platform attributes:|HTP arch:)[^\n]+", logs)))
    assert not git("status", "--porcelain=v1", "--ignore-submodules=all")
    write(OUT / "identity.json", identity)
    write(OUT / "completion.json", dict(captures_completed=len(outcomes), issues=issues, execution_passed=not issues, semantic_parity="Requires assertion/loss ownership review; enhancements do not offset gaps"))
    print(json.dumps(outcomes, indent=2), flush=True)
    if issues:
        raise RuntimeError("Failed/invalid captures retained; independently successful focused results remain usable")
    print("Execution/captures complete; semantic coverage attribution and golden qualification remain separate.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        if OUT.is_dir():
            write(OUT / "failure.json", dict(type=type(error).__name__, message=str(error)))
        raise
