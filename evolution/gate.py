#!/usr/bin/env python3
"""Fail-closed numerical gate for trusted, independently collected evidence."""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

HEX = re.compile(r"[0-9a-f]{64}\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value, label):
    require(isinstance(value, str) and HEX.fullmatch(value), f"invalid {label}")
    return value


def number(value, label):
    require(type(value) in (int, float) and math.isfinite(value), f"invalid {label}")
    return value


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate key: {key}")
        result[key] = value
    return result


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique_keys)


def evaluate(contract, evidence, contract_hash):
    require(isinstance(contract, dict) and isinstance(evidence, dict), "expected objects")
    require(evidence.get("contract_sha256") == contract_hash, "contract digest mismatch")
    base = digest(evidence.get("baseline_id"), "baseline_id")
    cand = digest(evidence.get("candidate_id"), "candidate_id")
    require(base != cand, "same baseline and candidate")
    require(contract.get("stages") == ["search", "fresh", "sealed"], "three ordered stages required")
    policy = contract["metrics"]
    checks = contract["required_checks"]
    require(isinstance(policy, dict) and bool(policy), "required metrics missing")
    require(isinstance(checks, list) and bool(checks) and all(isinstance(x, str) and x for x in checks), "required checks missing")
    require(len(checks) == len(set(checks)), "duplicate required checks")
    for name, rule in policy.items():
        require(rule["direction"] in ("min", "max"), f"{name}: invalid direction")
        require(number(rule["max_regression"], name) >= 0, f"{name}: negative max_regression")
        require(number(rule["min_improvement"], name) > 0, f"{name}: min_improvement must be positive")
    stages = evidence["stages"]
    require(isinstance(stages, list) and [s["name"] for s in stages] == contract["stages"], "missing, repeated or out-of-order stage")
    data_hashes = set()
    configs = set()
    all_wins = set(policy)
    failures = []
    summaries = {}
    for stage in stages:
        name = stage["name"]
        data = digest(stage.get("data_sha256"), f"{name} data hash")
        require(data not in data_hashes, "repeated data fingerprint")
        data_hashes.add(data)
        configs.add(digest(stage.get("config_sha256"), f"{name} config hash"))
        require(len(configs) == 1, "inconsistent benchmark configuration")
        stage_checks = stage["checks"]
        require(set(checks) <= set(stage_checks), f"{name}: missing checks")
        for check in checks:
            if stage_checks[check] is not True:
                failures.append(f"{name}: failed check {check}")
        metrics = stage["metrics"]
        require(set(metrics) == set(policy), f"{name}: metric keys differ from frozen contract")
        wins = set()
        summaries[name] = {}
        for metric, rule in policy.items():
            row = metrics[metric]
            a = number(row["baseline"], f"{metric} baseline")
            b = number(row["candidate"], f"{metric} candidate")
            delta = b - a if rule["direction"] == "min" else a - b
            upper = number(row["upper_delta"], f"{metric} upper delta")
            require(upper >= delta - 1e-12, f"{name}/{metric}: upper bound below measured delta")
            digest(row.get("raw_sha256"), f"{name}/{metric} raw evidence")
            n = row["n_pairs"]
            require(type(n) is int and n > 0, f"{name}/{metric}: bad pair count")
            method = row["method"]
            require(method in ("paired_ci", "exact"), f"{name}/{metric}: unsupported evidence method")
            if method == "paired_ci":
                require(n >= 5 and 0.95 <= number(row["confidence"], "confidence") < 1,
                        f"{name}/{metric}: insufficient paired CI")
            if delta > rule["max_regression"] or upper > rule["max_regression"]:
                failures.append(f"{name}/{metric}: regression or uncertainty (delta={delta:g}, upper={upper:g})")
            if delta <= -rule["min_improvement"] and upper <= -rule["min_improvement"]:
                wins.add(metric)
            summaries[name][metric] = {"delta": delta, "upper_delta": upper, "meaningful_gain": metric in wins}
        all_wins &= wins
    if not all_wins:
        failures.append("no same meaningful improvement confirmed in all stages")
    return {
        "verdict": "reject" if failures else "pass",
        "common_improvements": sorted(all_wins),
        "reasons": failures,
        "stages": summaries,
        "note": "Technical verdict on supplied independent evidence only; not deployment approval."
    }


def main(argv):
    try:
        require(len(argv) == 3, "usage: gate.py CONTRACT.json EVIDENCE.json")
        raw = Path(argv[1]).read_bytes()
        report = evaluate(parse(raw), parse(Path(argv[2]).read_bytes()), hashlib.sha256(raw).hexdigest())
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if report["verdict"] == "pass" else 1
    except (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError) as exc:
        print(json.dumps({"verdict": "invalid_evidence", "reason": str(exc)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
