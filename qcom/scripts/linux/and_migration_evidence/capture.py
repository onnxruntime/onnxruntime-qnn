"""Temporary bounded evidence helper; keep off the And migration PR branch."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from compare_lcov import parse_lcov, summarize

SOURCE = "9bd957f0d37ac4410dc9647f4f53cba6789c614d"
HELPERS = Path(__file__).resolve().parent
ROOT = HELPERS.parents[3]
BUILD = ROOT / "build/linux-x86_64"
BIN = BUILD / "RelWithDebInfo"
OUT = ROOT / "build/qnnep-migration/and/independent-ci"
IDS = ("And_Bool_Rank2_TruthTable", "And_Bool_Rank4_MultidirectionalBroadcast", "And_Bool_Rank2_StaticRhs")
TIERS = ("QnnUnit_And_ComponentTest.ValidatesBoolTensorContract/", "QnnSnapshot_And_OpBuilderTest.Case/", "QnnAcc_And_AccuracyTest.Case/")
LEGACY = "QnnHTPBackendTests.BinaryOp_And4D"
OWNERS = (
    "QnnUnit_BackendManagerTest.SetupBackend_InvalidPath_ReturnsError",
    "QnnUnit_BackendManagerHtpTest.SetupBackend_HTP_Succeeds",
    "QnnUnit_BackendManagerHtpTest.SetupBackend_HTP_WithHtpArch_ReportsPlatformArch",
    "QnnUnit_ProviderFactoryTest.GetSupportedDevices_NpuQualcomm_CreatesEpDevice",
    "QnnUnit_BackendProfilingManagerTest.InitializeForCurrentConsumers_ProfilingOff_DoesNotCreateProfileHandle",
    "QnnUnit_HtpPowerConfigManagerTest.SetState_BalancedRun_TimeoutRelaxesHtp",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def run(args, label, env, cwd=ROOT):
    start = time.time()
    with (OUT / (label+".log")).open("w") as log:
        code = subprocess.run(args, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=3600).returncode
    write(OUT / (label+"-invocation.json"), dict(command=args, cwd=str(cwd), exit_code=code, seconds=time.time()-start))
    print(label, "exit", code, flush=True)
    assert code == 0, label


def verify(path, expected, update=False):
    report = json.loads(path.read_text())
    cases = {}
    for suite in report["testsuites"]:
        for case in suite["testsuite"]:
            name = suite["name"]+"."+case["name"]
            assert name not in cases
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


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    allowed = {".github/workflows/qualcomm-internal-coverage.yml", *["qcom/scripts/linux/and_migration_evidence/"+name for name in ("capture.py", "collect_linux_coverage.sh", "compare_lcov.py")]}
    assert set(git("diff", "--name-only", SOURCE, "HEAD").splitlines()) == allowed
    assert not git("status", "--porcelain=v1", "--ignore-submodules=all")
    assert (OUT.parent / "canonical-build-exit.txt").read_text().strip() == "0"
    for path in ("onnxruntime", "cmake", "qcom/build_and_test.py", "qcom/ep_build"):
        assert git("ls-tree", "-r", "HEAD", path) == git("ls-tree", "-r", SOURCE, path)
    binary = BIN / "onnxruntime_provider_test"
    assert binary.is_file() and os.access(binary, os.X_OK)
    notes = list(BUILD.rglob("*.gcno"))
    assert notes and any("qnn" in str(p).lower() for p in notes)
    cache = (BIN / "CMakeCache.txt").read_text()
    assert re.search(r"onnxruntime_QNN_ENABLE_INTERNAL_TEST_SYMBOLS:BOOL=ON", cache)
    assert re.search(r"(--coverage|-fprofile-arcs|ENABLE_COVERAGE:BOOL=ON|onnxruntime.*COVERAGE:BOOL=ON)", cache, re.I)
    identity = dict(source_sha=SOURCE, validation_ref_sha=git("rev-parse", "HEAD"), source_equivalence=True,
                    source_tree_sha=git("rev-parse", SOURCE+"^{tree}"), changed_files=sorted(allowed),
                    build="coverage_build_linux_x86_64 outer exit0", config="RelWithDebInfo/internal symbols/coverage",
                    backend_profile="Linux x86_64 HTP simulator", gcno_count=len(notes), binary_sha256=sha(binary),
                    cache_sha256=sha(BIN / "CMakeCache.txt"), run_id=os.environ.get("GITHUB_RUN_ID"))
    write(OUT / "identity.json", identity)
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(BIN)+(":"+env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["PATH"] = str(ROOT / "venv/bin")+":"+env["PATH"]
    for key in ("QNN_UT_SNAPSHOT_GOLDEN_DIR", "QNN_UT_SNAPSHOT_GOLDEN_UPDATE", "GTEST_OUTPUT", "GTEST_FILTER"):
        env.pop(key, None)
    selected = [LEGACY, *[tier+sid for tier in TIERS for sid in IDS], *OWNERS]
    run([str(binary), "--gtest_list_tests", "--gtest_filter="+":".join(selected)], "listing", env, BIN)
    listing, suite = set(), ""
    for raw in (OUT / "listing.log").read_text().splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if line and not line[0].isspace() and line.endswith("."):
            suite = line.strip()
        elif line.startswith("  ") and suite:
            listing.add(suite+line.strip())
    assert listing == set(selected), (listing, selected)
    run(["bash", str(ROOT / "qcom/scripts/all/resolve_tool_versions.sh"), "--bin-dir="+str(BIN), "both"], "versions", env)
    identity["versions"] = dict(line.split("=", 1) for line in (OUT / "versions.log").read_text().splitlines() if "=" in line)
    assert identity["versions"].get("qairt") and identity["versions"].get("ort")
    write(OUT / "identity.json", identity)
    goldens = OUT / "goldens"
    goldens.mkdir()
    env["QNN_UT_SNAPSHOT_GOLDEN_DIR"] = str(goldens)
    snapshots = [TIERS[1]+sid for sid in IDS]
    run([str(binary), "--gtest_filter="+":".join(snapshots), "--gtest_output=json:"+str(OUT / "golden-update.json")], "golden-update", dict(env, QNN_UT_SNAPSHOT_GOLDEN_UPDATE="1"), BIN)
    outcomes = {"golden-update": verify(OUT / "golden-update.json", snapshots, True)}
    assert len(list(goldens.rglob("*.json"))) == 3
    captures = {
        "legacy": [LEGACY],
        "parity-graph": [tier+IDS[0] for tier in TIERS[:2]],
        "parity-all": [tier+IDS[0] for tier in TIERS],
        "enhancements": [tier+sid for tier in TIERS for sid in IDS[1:]],
        "owners": list(OWNERS),
        "focused-combined": [tier+sid for tier in TIERS for sid in IDS],
    }
    reports = {}
    for label, cases in captures.items():
        folder = OUT / label
        folder.mkdir()
        run(["bash", str(HELPERS / "collect_linux_coverage.sh"), "--repo-root="+str(ROOT), "--output-dir="+str(folder), "--test-filter="+":".join(cases)], label, dict(env, GTEST_OUTPUT="json:"+str(folder / "results.json")))
        outcomes[label] = verify(folder / "results.json", cases)
        reports[label] = parse_lcov(folder / "coverage_lcov_filtered.info")
        assert reports[label], label
        assert sha(binary) == identity["binary_sha256"], "Binary changed"
        write(OUT / "outcomes.json", outcomes)
    comparisons = {
        "legacy-vs-parity-graph": (reports["legacy"], reports["parity-graph"]),
        "legacy-vs-parity-all": (reports["legacy"], reports["parity-all"]),
        "legacy-vs-parity-graph-and-owners": (reports["legacy"], union(reports["parity-graph"], reports["owners"])),
        "legacy-vs-parity-all-and-owners": (reports["legacy"], union(reports["parity-all"], reports["owners"])),
        "parity-graph-vs-with-enhancements": (reports["parity-graph"], union(reports["parity-graph"], reports["enhancements"])),
    }
    for label, (old, new) in comparisons.items():
        write(OUT / (label+".json"), summarize(old, new))
    identity["golden_status"] = "Generated3, then compared in one process with all9 focused; same-identity CI-local, not published or independent correctness oracle"
    identity["goldens"] = [{"path": str(p.relative_to(OUT)), "sha256": sha(p)} for p in goldens.rglob("*.json")]
    logs = "\n".join(p.read_text(errors="replace") for p in OUT.glob("*.log"))
    identity["actual_architecture_output"] = sorted(set(re.findall(r"QNN platform attributes: [^\n]+", logs)))
    assert not git("status", "--porcelain=v1", "--ignore-submodules=all")
    write(OUT / "identity.json", identity)
    print(json.dumps(outcomes, indent=2), flush=True)
    print("Captures complete; semantic coverage-loss and assertion ownership review remains required.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        if OUT.is_dir():
            write(OUT / "failure.json", dict(type=type(error).__name__, message=str(error)))
        raise
