# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Regression coverage for exact Snapshot-to-Integration routing."""

import argparse
import importlib.util
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from export_snapshot_routing import export_result, partition_targets, routing_identity, routing_payload_sha256
from gtest_json_to_junit_xml import convert_report
from select_tests_from_routing import check_graph_partners, select_cases

GRAPH = "QnnSnapshot_Foo_Session_HTPTest"
TARGET = "QnnInteg_Foo_Integration_HTPTest"
CASE = "UnsupportedAttributeIsRejected/U8"
MANIFEST = {"qairt_version": "2.52", "ort_version": "1.30", "golden_profile": "simulator"}


def make_verdict(tmp_path, *, graphs=None, accuracy=None, integration=None, report=None, manifest=None, mode="compare"):
    graphs = graphs if graphs is not None else [(GRAPH, CASE)]
    accuracy = accuracy if accuracy is not None else []
    integration = integration if integration is not None else [(TARGET, CASE)]
    paths = {}
    for key, cases in (("snapshot_list", graphs), ("target_list", accuracy), ("integration_list", integration)):
        paths[key] = tmp_path / key
        paths[key].write_text("".join(f"{suite}.\n  {case}\n" for suite, case in cases))
    paths["snapshot_json"] = tmp_path / "snapshot.json"
    paths["snapshot_json"].write_text(
        json.dumps(
            report
            if report is not None
            else {
                "testsuites": [
                    {"name": suite, "testsuite": [{"name": case, "status": "RUN", "result": "COMPLETED"}]}
                    for suite, case in graphs
                ]
            }
        )
    )
    paths["manifest"] = tmp_path / "manifest.json"
    paths["manifest"].write_text(json.dumps(MANIFEST if manifest is None else manifest))
    args = argparse.Namespace(
        **paths,
        source_commit="a" * 40,
        qairt_version="2.52",
        ort_version="1.30",
        mode=mode,
        selection_complete=True,
        runner_exit=0,
        snapshot_exit=0,
    )
    result = export_result(args)
    result["payload_sha256"] = routing_payload_sha256(result)
    return result, paths, accuracy + integration


def selected(result, cases):
    return select_cases(result, cases, "a" * 40, "2.52", "1.30")


def test_trusted_integration_partner_skips_without_artificial_accuracy(tmp_path):
    result, paths, cases = make_verdict(tmp_path)
    check_graph_partners(paths["snapshot_list"], paths["target_list"], paths["integration_list"])
    assert result["accuracy_decisions"] == []
    assert result["integration_decisions"] == [
        {
            "integration_test_id": f"{TARGET}.{CASE}",
            "snapshot_test_ids": [f"{GRAPH}.{CASE}"],
            "status": "match",
            "runner_action": "skip",
        }
    ]
    assert selected(result, cases) == []


@pytest.mark.parametrize("failure", ["QNN_SNAPSHOT_DRIFT", "QNN_GOLDEN_ABSENT", "Backend failure", None])
def test_drift_missing_or_untrusted_graph_runs_integration(tmp_path, failure):
    report = (
        {"testsuites": []}
        if failure is None
        else {
            "testsuites": [
                {
                    "name": GRAPH,
                    "testsuite": [
                        {
                            "name": CASE,
                            "status": "RUN",
                            "result": "COMPLETED",
                            "failures": [{"failure": failure}],
                        }
                    ],
                }
            ]
        }
    )
    result, _, cases = make_verdict(tmp_path, report=report)
    assert result["integration_decisions"][0]["runner_action"] == "run"
    assert selected(result, cases) == [f"{TARGET}.{CASE}"]


@pytest.mark.parametrize(
    "manifest", [{}, {**MANIFEST, "qairt_version": "different"}, {**MANIFEST, "ort_version": "different"}]
)
def test_incompatible_metadata_runs_integration(tmp_path, manifest):
    result, _, cases = make_verdict(tmp_path, manifest=manifest)
    assert selected(result, cases) == [f"{TARGET}.{CASE}"]


@pytest.mark.parametrize(
    "suite,case",
    [
        ("QnnInteg_Bar_Integration_HTPTest", CASE),
        ("QnnInteg_Foo_IntegrationTest", CASE),
        ("QnnInteg_Foo_Integration_U8Test", CASE),
        (TARGET, "UnsupportedAttributeIsRejected/U16"),
        ("QnnInteg_OrtApiTest", CASE),
    ],
)
def test_distinct_or_general_integration_is_unmapped_and_runs(tmp_path, suite, case):
    result, _, cases = make_verdict(tmp_path, integration=[(suite, case)])
    assert result["integration_decisions"][0]["status"] == "unmapped"
    assert selected(result, cases) == [f"{suite}.{case}"]


def test_competing_accuracy_and_integration_cannot_skip_even_with_forged_match(tmp_path):
    accuracy = [("QnnAcc_Foo_Accuracy_HTPTest", CASE)]
    result, _, cases = make_verdict(tmp_path, accuracy=accuracy)
    assert all(d["runner_action"] == "run" for d in result["accuracy_decisions"] + result["integration_decisions"])
    for d in result["accuracy_decisions"] + result["integration_decisions"]:
        d.update(status="match", runner_action="skip")
    result["payload_sha256"] = routing_payload_sha256(result)
    assert set(selected(result, cases)) == {f"{suite}.{case}" for suite, case in cases}


def test_competing_graph_tiers_cannot_skip(tmp_path):
    result, _, cases = make_verdict(tmp_path, graphs=[(GRAPH, CASE), ("QnnSnapshot_Foo_OpBuilder_HTPTest", CASE)])
    assert selected(result, cases) == [f"{TARGET}.{CASE}"]


@pytest.mark.parametrize("mode", ["force_accuracy", "generate_goldens"])
def test_full_execution_modes_keep_integration(tmp_path, mode):
    result, _, cases = make_verdict(tmp_path, mode=mode)
    assert result["integration_decisions"][0]["runner_action"] == "run"
    assert selected(result, cases) == [f"{TARGET}.{CASE}"]


@pytest.mark.parametrize("prefix", ["", "Cases/", "Generated/Cases/"])
def test_instantiation_prefix_and_underscore_group_variant_are_preserved(tmp_path, prefix):
    graph = prefix + "QnnSnapshot_Foo_Bar_Session_HTP_U8Test"
    target = prefix + "QnnInteg_Foo_Bar_Integration_HTP_U8Test"
    result, _, cases = make_verdict(tmp_path, graphs=[(graph, CASE)], integration=[(target, CASE)])
    assert routing_identity(graph, CASE) == (prefix.rstrip("/"), "Foo_Bar", "_HTP_U8", CASE)
    assert selected(result, cases) == []


def test_different_instantiation_prefix_never_pairs(tmp_path):
    result, _, cases = make_verdict(
        tmp_path, graphs=[("Graphs/" + GRAPH, CASE)], integration=[("Targets/" + TARGET, CASE)]
    )
    assert selected(result, cases) == [f"Targets/{TARGET}.{CASE}"]


@pytest.mark.parametrize(
    "suite",
    [
        "QnnSnapshot_Foo_OpBuilder_Bar_Session_HTPTest",
        "QnnSnapshot_Foo_Session_Bar_Session_HTPTest",
        "QnnInteg_Foo_Integration_Bar_Integration_HTPTest",
        "QnnAcc_Foo_Accuracy_Bar_Accuracy_HTPTest",
        "QnnInteg_Foo_Integration_Test",
    ],
)
def test_ambiguous_or_empty_variant_cannot_be_guessed(suite):
    assert routing_identity(suite, CASE) is None


def test_partition_keeps_unpaired_and_competing_integration_in_ordinary_flow():
    accuracy = ("QnnAcc_Foo_Accuracy_HTPTest", CASE)
    integration = (TARGET, CASE)
    ordinary, routed = partition_targets([(GRAPH, CASE)], [accuracy, integration, ("QnnInteg_OrtApiTest", "Public")])
    assert ordinary == [f"{TARGET}.{CASE}", "QnnInteg_OrtApiTest.Public"]
    assert routed == [f"{accuracy[0]}.{CASE}"]


def test_general_integration_is_not_a_pairing_count_requirement(tmp_path):
    result, paths, cases = make_verdict(tmp_path, integration=[(TARGET, CASE), ("QnnInteg_OrtApiTest", "Public")])
    check_graph_partners(paths["snapshot_list"], paths["target_list"], paths["integration_list"])
    assert selected(result, cases) == ["QnnInteg_OrtApiTest.Public"]


@pytest.mark.parametrize(
    "mutation", ["digest", "missing_integration", "versions", "incomplete", "invocation", "wrong_partner"]
)
def test_integration_consumer_validates_artifact_and_identity(tmp_path, monkeypatch, mutation):
    result, _, cases = make_verdict(tmp_path)
    if mutation == "digest":
        result["payload_sha256"] = "tampered"
    elif mutation == "missing_integration":
        del result["integration_decisions"]
    elif mutation == "versions":
        result["producer"]["ort_version"] = "different"
    elif mutation == "incomplete":
        result["selection_complete"] = False
    elif mutation == "invocation":
        monkeypatch.setenv("GITHUB_RUN_ID", "other-run")
    else:
        result["integration_decisions"][0]["snapshot_test_ids"] = [GRAPH + ".Other/U8"]
    if mutation != "digest":
        result["payload_sha256"] = routing_payload_sha256(result)
    if mutation in ("digest", "missing_integration"):
        with pytest.raises(ValueError):
            selected(result, cases)
    else:
        assert selected(result, cases) == [f"{TARGET}.{CASE}"]


def test_junit_merges_ordinary_execution_and_paired_integration_skip(tmp_path):
    result, _, _ = make_verdict(tmp_path, integration=[(TARGET, CASE), ("QnnInteg_OrtApiTest", "Public")])
    routing = tmp_path / "routing.json"
    routing.write_text(json.dumps(result))
    ordinary = tmp_path / "ordinary.json"
    ordinary.write_text(
        json.dumps(
            {
                "testsuites": [
                    {
                        "name": "QnnInteg_OrtApiTest",
                        "testsuite": [
                            {
                                "name": "Public",
                                "status": "RUN",
                                "result": "COMPLETED",
                                "time": "0.5s",
                            }
                        ],
                    }
                ]
            }
        )
    )
    output = tmp_path / "result.xml"
    convert_report(tmp_path / "missing-routed.json", output, routing, ordinary)
    root = ET.parse(output).getroot()
    assert root.get("tests") == "2"
    assert root.get("skipped") == "1"
    cases = {case.get("classname"): case for case in root.findall("testsuite/testcase")}
    assert cases[TARGET].get("name") == CASE
    assert cases[TARGET].find("skipped") is not None
    assert cases["QnnInteg_OrtApiTest"].find("skipped") is None
    assert cases["QnnInteg_OrtApiTest"].get("time") == "0.5"


def test_junit_rejects_duplicate_ordinary_and_routed_execution(tmp_path):
    report = {"testsuites": [{"name": TARGET, "testsuite": [{"name": CASE, "status": "RUN", "result": "COMPLETED"}]}]}
    paths = [tmp_path / "ordinary.json", tmp_path / "routed.json"]
    for path in paths:
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Duplicate"):
        convert_report(paths[1], tmp_path / "output.xml", additional_input=paths[0])


def test_ambiguous_accuracy_blocks_its_possible_integration_competitor(tmp_path):
    graph = "QnnSnapshot_Foo_Session_HTP_Accuracy_QDQTest"
    target = "QnnInteg_Foo_Integration_HTP_Accuracy_QDQTest"
    accuracy = "QnnAcc_Foo_Accuracy_HTP_Accuracy_QDQTest"
    result, _, cases = make_verdict(
        tmp_path, graphs=[(graph, CASE)], accuracy=[(accuracy, CASE)], integration=[(target, CASE)]
    )
    assert selected(result, cases) == [f"{accuracy}.{CASE}", f"{target}.{CASE}"]
    assert all(d["runner_action"] == "run" for d in result["accuracy_decisions"] + result["integration_decisions"])


def test_ambiguous_graph_cannot_authorize_its_possible_integration_partner(tmp_path):
    graph = "QnnSnapshot_Foo_Session_Bar_OpBuilder_HTPTest"
    target = "QnnInteg_Foo_Integration_Bar_OpBuilder_HTPTest"
    result, _, cases = make_verdict(tmp_path, graphs=[(graph, CASE)], integration=[(target, CASE)])
    assert selected(result, cases) == [f"{target}.{CASE}"]


def test_non_graph_evidence_cannot_authorize_integration_skip(tmp_path):
    result, _, cases = make_verdict(tmp_path)
    result["snapshots"][0]["test_id"] = f"{TARGET}.{CASE}"
    result["integration_decisions"][0]["snapshot_test_ids"] = [f"{TARGET}.{CASE}"]
    result["payload_sha256"] = routing_payload_sha256(result)
    with pytest.raises(ValueError, match="Malformed Snapshot"):
        selected(result, cases)


@pytest.mark.parametrize("trusted", [True, False])
def test_cli_cannot_reassign_ordinary_ownership_from_incomplete_artifact(tmp_path, trusted):
    result, paths, _ = make_verdict(tmp_path)
    result["snapshots"] = []
    result["selection_complete"] = trusted
    result["payload_sha256"] = routing_payload_sha256(result)
    verdict = tmp_path / "routing.json"
    verdict.write_text(json.dumps(result))
    output = tmp_path / "filter.txt"
    script = Path(__file__).resolve().parents[1] / "select_tests_from_routing.py"
    actual = subprocess.run(
        [
            sys.executable,
            str(script),
            f"--verdict={verdict}",
            f"--snapshot-list={paths['snapshot_list']}",
            f"--target-list={paths['target_list']}",
            f"--integration-list={paths['integration_list']}",
            f"--output={output}",
            "--routed-only",
            "--source-commit=" + "a" * 40,
            "--qairt-version=2.52",
            "--ort-version=1.30",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert actual.returncode != 0
    assert "registered Snapshot universe" in actual.stderr
    assert not output.exists()


def test_legacy_exporter_can_be_loaded_by_file_path_outside_the_repo(tmp_path):
    script = Path(__file__).resolve().parents[1] / "export_accuracy_routing.py"
    code = """
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("migration_pairing_routing", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert module.read_snapshot_report is module.read_gtest_report
match = module.SNAPSHOT_GROUP.fullmatch("QnnSnapshot_Foo_Session_HTPTest")
assert match[1] == "Foo" and match[2] == "_HTP"
assert module.routing_identity("Cases/QnnInteg_Foo_Integration_HTPTest", "Case/U8") == ("Cases", "Foo", "_HTP", "Case/U8")
assert module.parse_test_list("QnnAcc_Foo_AccuracyTest.\\n  Case/U8\\n") == [("QnnAcc_Foo_AccuracyTest", "Case/U8")]
from pathlib import Path
assert Path(module.export_result.__code__.co_filename).resolve() == Path(sys.argv[1]).resolve()
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(script)], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_legacy_graph_partner_function_preserves_keyword_arguments(tmp_path):
    _, paths, _ = make_verdict(tmp_path)

    script = Path(__file__).resolve().parents[1] / "select_accuracy_from_routing.py"
    spec = importlib.util.spec_from_file_location("legacy_selector", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.check_accuracy_completeness(
        snapshot_list=paths["snapshot_list"],
        accuracy_list=paths["target_list"],
        integration_list=paths["integration_list"],
    )
