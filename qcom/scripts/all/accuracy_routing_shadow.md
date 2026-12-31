# Windows ARM64 v73 Accuracy Routing Shadow

The `Windows ARM64 v73 routing shadow` workflow starts automatically after the PR
CI workflow completes. It observes same-repository PRs with code changes and
runs on the default branch, so it adds no job to the PR Checks list. It becomes
active once the workflow exists on the default branch. The existing build/test
jobs run in parallel. The observer reads artifacts and publishes
`observation.json`; it never writes test filters or invokes inference.

The Linux dependency is `build-and-test-linux-x86_64-ubuntu-22-04`, whose
separate `test` job exports the testcase routing result. Its
`qnn-routing-linux-x86_64` artifact name includes Release, the caller's Python
version, and run attempt. The Windows dependency is `build-and-test-windows-arm64`;
its full Accuracy execution supplies the target evidence. The Windows artifact
name follows the producer's Python-version naming, including `None` → `none`.

## Target Evidence

`collect_routing_target.py` records the actual Windows build QAIRT/ORT versions
through the shared version resolver, plus checkout and Actions identity. The
observer's optional build-context artifact travels separately from the required
ZIP. If it is unavailable, fresh Windows outcomes are still collected, but
the observer cannot propose skips.

The test runner records observation start time before its normal test task.
Afterward, the collector reads fresh Accuracy JUnit reports across the provider
shards and the actual HTP architecture printed in `LastTest.log`. The workflow
declares both expected provider shard reports for the selected build configuration.
Each shard must contain a GoogleTest execution report with consistent testcase counts.
A missing, stale, malformed, or ambiguous shard report makes the evidence incomplete,
as do missing or ambiguous architecture and duplicate testcase identities.
No architecture is inferred from runner labels.

## Selection Policy

`v73_accuracy_shadow_policy.json` contains exact target testcase IDs. Its default
is `unresolved`, and its initial `cases` map is empty. Clip is the first audit
candidate; this PR approves no simulator/device equivalence mappings.

A future reviewed case entry has these fields:

```json
{
  "responsibility": "simulator_gated_common",
  "reviewed": true,
  "equivalence_evidence": "reference to reviewed testcase evidence",
  "snapshot_test_ids": ["QnnSnapshot_Example_OpBuilderTest.Case"]
}
```

The alternative responsibilities are `always_run_platform_specific` and
`unresolved`. Both propose running on the target regardless of graph match.

The selector proposes a skip only when producer, target evidence, and target
build match the expected repository, checkout commit, workflow SHA/ref, run ID, and attempt;
the artifact's required fields, payload digest, successful runner outcome, and comparison
mode are valid; versions and an explicit v73 profile agree; and the exact
reviewed mapping connects matched Snapshot evidence to the observed target
Accuracy testcase. A mismatch or missing input proposes run/fallback.

Both producers must come from the same checkout and CI attempt. The path gate
records the original checkout and PR head for the observer, which uses the
default branch's consumer and policy. The Linux artifact has no `schema_version`
field. Target evidence and policy retain their own local format markers.
The #1156 producer exports testcase-level Snapshot
statuses and Accuracy decisions in `mode: compare`. Trusted Snapshot matches can
skip their exact paired Linux Accuracy cases; untrusted or missing evidence
retains Accuracy execution, and conservative fallback records incomplete selection.

This Linux decision does not authorize a Windows skip. The current producer leaves
`target_htp_arch` unknown, and the Windows consumer requires an explicit compatible
v73 profile. Together with the empty reviewed policy, this keeps current Windows
proposals on run/fallback. Architecture-aligned producer evidence and reviewed
simulator/device equivalence mappings are prerequisites for future skip proposals;
actual Windows Accuracy execution remains unchanged by this shadow observer.

## Observation Report

- `would_skip` / `would_run`: proposed selection counts.
- `cases`: exact target IDs, proposed action, actual outcome, and reasons.
- `false_skip_candidates`: skip proposals whose actual target outcome did not
  pass, including skipped or failed cases. These require investigation.
- `fallback_reasons`: input, identity, version, profile, or policy failures.
- `target_evidence_complete` / `target_evidence_errors`: target report completeness
  and collection errors, including the missing shard report name.
- `target_execution_changed`: always false in this shadow implementation.

When target evidence is incomplete or unavailable, all three aggregate counts
(`would_skip`, `would_run`, and `false_skip_candidates`) are JSON `null` and appear
as `unknown` in the log. Observed testcase rows are retained and propose run/fallback;
they do not establish a complete result for the target run.

To find a report, open **Actions → Windows ARM64 v73 routing shadow** and select
the run labeled with the source CI run ID and attempt. Download
`qnn-routing-windows-arm64-v73-shadow-<ci-run-id>-<ci-attempt>` from that run's
artifacts. The artifact is retained for seven days. If either test artifact is
missing or belongs to a different attempt, the report records fallback without
affecting the existing target tests. Enforced skipping and Clip legacy disposition
are separate follow-up PRs.
