#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def parse_lcov(path: Path):
    files = {}
    current = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith("SF:"):
            current = raw[3:]
            files.setdefault(current, {"lines": set(), "branches": set()})
        elif current and raw.startswith("DA:"):
            line, count, *_ = raw[3:].split(",")
            if int(count) > 0:
                files[current]["lines"].add(int(line))
        elif current and raw.startswith("BRDA:"):
            line, block, branch, taken = raw[5:].split(",")
            if taken not in {"-", "0"} and int(taken) > 0:
                files[current]["branches"].add((int(line), block, branch))
        elif raw == "end_of_record":
            current = None
    return files


def selected_files(files, suffixes):
    if not suffixes:
        return files
    return {name: data for name, data in files.items() if any(name.endswith(s) or s in name for s in suffixes)}


def summarize(baseline, candidate):
    result = {}
    for name in sorted(set(baseline) | set(candidate)):
        old = baseline.get(name, {"lines": set(), "branches": set()})
        new = candidate.get(name, {"lines": set(), "branches": set()})
        result[name] = {
            "baseline_covered_lines": len(old["lines"]),
            "candidate_covered_lines": len(new["lines"]),
            "lost_lines": sorted(old["lines"] - new["lines"]),
            "gained_lines": sorted(new["lines"] - old["lines"]),
            "baseline_covered_branches": len(old["branches"]),
            "candidate_covered_branches": len(new["branches"]),
            "lost_branches": [list(x) for x in sorted(old["branches"] - new["branches"])],
            "gained_branches": [list(x) for x in sorted(new["branches"] - old["branches"])],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description="Compare covered lines and branches in two LCOV captures.")
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--path", action="append", default=[], help="Restrict to paths containing or ending with this value.")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    baseline = selected_files(parse_lcov(args.baseline), args.path)
    candidate = selected_files(parse_lcov(args.candidate), args.path)
    result = summarize(baseline, candidate)

    print("| File | Baseline lines | Candidate lines | Lost | Gained | Baseline branches | Candidate branches | Lost | Gained |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, data in result.items():
        print(
            f"| {name} | {data['baseline_covered_lines']} | {data['candidate_covered_lines']} | "
            f"{len(data['lost_lines'])} | {len(data['gained_lines'])} | "
            f"{data['baseline_covered_branches']} | {data['candidate_covered_branches']} | "
            f"{len(data['lost_branches'])} | {len(data['gained_branches'])} |"
        )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
