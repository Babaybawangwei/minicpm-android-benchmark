"""Offline replay for the checked-in Android measurements (standard library only)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CASES = ("T003", "T021", "T001", "T004", "T026", "T053", "T013", "T023")
OUTPUT_FIELDS = ("case", "feature_sha256", "score_sha256", "prediction")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name, count, folder=DATA):
    path = folder / name
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        records = list(reader)
        names = reader.fieldnames or []
    require(len(records) == count, f"{name}: expected {count} records, got {len(records)}")
    require(len(set(names)) == len(names), f"{name}: duplicate column")
    for n, row in enumerate(records, 2):
        require(None not in row and all(row.values()), f"{name}:{n}: missing or surplus value")
    return records


def number(row, key):
    v = float(row[key])
    require(math.isfinite(v) and v >= 0, f"Invalid {key}: {row[key]}")
    return v


def p95(seq):
    """Nearest rank, never interpolated. n=100 selects the 95th observation."""
    require(bool(seq), "Empty percentile input")
    return sorted(seq)[math.ceil(len(seq) * 0.95) - 1]


def change(base, value):
    require(base > 0, "Non-positive reference time")
    return 100 * (value / base - 1)


def distribution(values):
    return {"n": len(values), "median_ms": median(values), "p95_ms": p95(values),
            "mean_ms": mean(values), "total_ms": math.fsum(values), "max_ms": max(values)}


def require_same(a, b):
    for field in OUTPUT_FIELDS:
        require(a[field] == b[field], f"{a['case']}: paired {field} differs")


def validate_output(r):
    for k in OUTPUT_FIELDS[1:3]:
        require(re.fullmatch("[0-9a-f]{64}", r[k]), f"Malformed {k}")
    require(r["prediction"] in tuple("01234"), "Unknown predicted class")


def validate_position(i, row):
    block, step = divmod(i, 16)
    require(int(row["block"]) == block + 1 and int(row["step"]) == step + 1,
            f"Record {i+1}: unexpected block/step")
    require(row["case"] in CASES, f"Unexpected case {row['case']}")
    return block, step


def validate_blocks(records):
    for i in range(0, len(records), 16):
        ids = [r["case"] for r in records[i:i+16]]
        require(set(ids[:8]) == set(CASES) and ids[:8] == ids[8:],
                f"Block {i // 16 + 1}: invalid repeated cases")


def prefix(records, labels):
    validate_blocks(records)
    pairs = defaultdict(dict)
    times = defaultdict(list)
    for i, row in enumerate(records):
        block, step = validate_position(i, row)
        policy = row["policy"]
        require(policy == "ABBABAAB"[block], "Prefix strategy order")
        pref = number(row, "prefix_ms")
        require((pref > 0) == (step == 0 or policy == "B"), "Prefix build mismatch")
        validate_output(row)
        pairs[block // 2, step][policy] = row
        times[policy].append(pref + number(row, "question_ms"))
    for pair in pairs.values():
        require_same(pair["A"], pair["B"])
    base, reuse = times["B"], times["A"]
    slow = base.index(max(base))
    without = lambda a: sum(a[:slow] + a[slow + 1:])
    correct = sum(p["A"]["prediction"] == labels[p["A"]["case"]] for p in pairs.values())
    return {"matched_pairs": len(pairs), "correct_per_policy": correct,
            "rebuild": distribution(base), "reuse": distribution(reuse),
            "change_pct": change(sum(base), sum(reuse)),
            "sensitivity_pct": change(without(base), without(reuse))}


def scheduling(rows, threads):
    validate_blocks(rows)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        block, step = validate_position(i, r)
        require(int(r["request"]) == i + 1, "Unexpected trace order")
        require(r["policy"] == "ABBABAAB"[block], "Trace policy mismatch")
        require((number(r, "prefix_ms") > 0) == (step == 0 or r["policy"] == "B"),
                "Trace prefix status")
        if r["policy"] == "A" and step > 0 and step != 8:
            groups[block, r["case"]].append(r)

    def share(row):
        wait = number(row, "ready_sum_ms")
        total = wait + number(row, "run_sum_ms")
        require(total > 0, "No thread activity")
        return wait / total

    require(len(groups) == 28, "Expected 28 double-hit pairs")
    higher = 0
    for group in groups.values():
        require(len(group) == 2, "Bad trace pair")
        fast, slow = sorted(group, key=lambda item: number(item, "forward_ms"))
        higher += share(slow) > share(fast)
    examples = {}
    for request in (104, 112):
        items = [r for r in threads if int(r["request"]) == request]
        require([r["role"] for r in items] == ["caller"] + [f"other_{i}" for i in range(1, 8)],
                "Bad thread roles")
        waits = [number(row, "runnable_ms") for row in items]
        row = rows[request - 1]
        require(abs(max(waits[1:]) - number(row, "other_max_ready_ms")) < 1e-4,
                "Thread export does not match its trace")
        examples[str(request)] = {"forward_ms": number(row, "forward_ms"),
                                  "ready_pct": 100 * share(row), "max_other_wait_ms": max(waits[1:])}
    return {"pairs": len(groups), "higher_ready_share": higher, "examples": examples}


def workers(rows):
    order = "8668688668868668"
    validate_blocks(rows)
    hit = {"8": [], "6": []}
    total = {"8": [], "6": []}
    by_round, by_order = defaultdict(list), defaultdict(list)
    pairs = defaultdict(dict)
    for i, row in enumerate(rows):
        block, step = validate_position(i, row)
        th = row["threads"]
        require(th == order[block], "Thread count/order mismatch")
        require(int(row["round"]) == block // 8 + 1, "Wrong round")
        require(int(row["hit"]) == int(step > 0), "Incorrect hit flag")
        validate_output(row)
        pairs[block // 2, step][th] = row
        t = number(row, "native_ms")
        total[th].append(t)
        if step > 0:
            hit[th].append(t)
            by_round[row["round"], th].append(t)
            by_order[order[block // 2 * 2], th].append(t)
    for pair in pairs.values():
        require_same(pair["8"], pair["6"])

    def stratum_delta(buckets, key):
        a, b = buckets[key, "8"], buckets[key, "6"]
        require(len(a) == len(b) == 60, "Unexpected stratum size")
        return change(p95(a), p95(b))

    base, alt = hit["8"], hit["6"]
    require(len(base) == len(alt) == 120, "Expected 120 cache hits for each setting")
    dp = change(p95(base), p95(alt))
    dm = change(median(base), median(alt))
    dt = change(sum(total["8"]), sum(total["6"]))
    rounds = [stratum_delta(by_round, k) for k in ("1", "2")]
    orders = {k+"-first": stratum_delta(by_order, k) for k in ("8", "6")}
    checks = {"p95_at_least_10pct_lower": dp <= -10, "median_within_5pct": dm <= 5,
              "total_within_5pct": dt <= 5, "both_rounds_lower": max(rounds) < 0,
              "both_orders_lower": max(orders.values()) < 0}
    return {"pairs": len(pairs), "hit_8": distribution(base), "hit_6": distribution(alt),
            "p95_change_pct": dp, "median_change_pct": dm, "total_change_pct": dt,
            "round_p95_pct": rounds, "order_p95_pct": orders, "checks": checks}


def responses(rows, labels):
    times, details, correct = [], [], 0
    for index, row in enumerate(rows):
        require(int(row["index"]) == index, "Unexpected request order")
        require(row["case"] == ("T003" if not index else f"T{index:03d}"), "Case mismatch")
        require(int(row["hit"]) == int(index > 0), "Invalid response cache state")
        validate_output(row)
        parts = [int(row[k]) for k in ("to_call_ns", "call_ns", "after_call_ns")]
        require(min(parts) >= 0, "Negative interval")
        total_ms = sum(parts) / 1_000_000
        forward = number(row, "forward_ms")
        require(0 < forward <= parts[1] / 1_000_000, "Forward time outside native interval")
        faults = int(row["major_faults"])
        require(faults >= 0, "Negative major faults")
        if not index:
            initial = total_ms
            continue
        times.append(total_ms)
        correct += row["prediction"] == labels[row["case"]]
        details.append({"case": row["case"], "total_ms": total_ms, "forward_ms": forward,
                        "forward_pct": 100 * forward / total_ms, "major_faults": faults})
    return {"initial_ms": initial, "serial": distribution(times),
            "slow_500ms": sum(t >= 500 for t in times), "correct": correct,
            "peak": max(details, key=lambda row: row["total_ms"])}


def sessions(rows, n):
    for i, row in enumerate(rows):
        require(int(row["session"]) == 1 + i // n, "Misplaced session")
    first, repeat = rows[:n], rows[n:]
    for x, y in zip(first, repeat, strict=True):
        require_same(x, y)
    return first, repeat


def analyze(folder=DATA):
    labels = {r["case"]: r["reference"] for r in read("labels.csv", 100, folder)}
    require(set(labels) == {f"T{i:03d}" for i in range(1, 101)}, "Invalid reference cases")
    require(set(labels.values()) == set("01234"), "Invalid reference labels")
    result = {"prefix": prefix(read("prefix.csv", 128, folder), labels),
              "scheduling": scheduling(read("traced.csv", 128, folder), read("threads.csv", 16, folder)),
              "workers": [workers(s) for s in sessions(read("workers.csv", 512, folder), 256)],
              "response": [responses(s, labels) for s in sessions(read("response.csv", 202, folder), 101)]}
    result["selected_threads"] = 6 if all(all(w["checks"].values()) for w in result["workers"]) else 8
    return result


def summary(report):
    p = report["prefix"]
    b, a = p["rebuild"], p["reuse"]
    tr = report["scheduling"]
    out = [
        f"KV reuse | {p['matched_pairs']}/64 paired outputs match | correct {p['correct_per_policy']}/64 per policy",
        f"  Rebuild vs reuse (mean): {b['mean_ms']:.1f} vs {a['mean_ms']:.1f} ms | {p['change_pct']:+.2f}%",
        f"  Totals: {b['total_ms']/1000:.3f} vs {a['total_ms']/1000:.3f} s",
        f"  Excluding slowest rebuild pair: {p['sensitivity_pct']:+.2f}%",
        f"Perfetto | higher runnable share in slower call: {tr['higher_ready_share']}/{tr['pairs']} pairs",
    ]
    for i, w in enumerate(report["workers"], 1):
        out.append(f"Threads {i} | 8 vs 6 | {w['pairs']} pairs | 120 hits per setting")
        for label, k in (("Median", "median"), ("P95", "p95")):
            x, y = (w[f"hit_{n}"][k + "_ms"] for n in (8, 6))
            out.append(f"  {label}: {x:.2f} vs {y:.2f} ms | {w[k+'_change_pct']:+.2f}%")
        out.append(f"  Total: {w['total_change_pct']:+.2f}% | passed {sum(w['checks'].values())}/5 criteria")
        out.append("  Round P95 change: " + ", ".join(f"{v:+.2f}%" for v in w["round_p95_pct"]))
    out.append(f"Selected: {report['selected_threads']} threads")
    for i, r in enumerate(report["response"], 1):
        s, peak = r["serial"], r["peak"]
        out.append(f"Response {i} | first request {r['initial_ms']:.2f} ms (separate) | correct {r['correct']}/100")
        out.append(f"  Serial n={s['n']} | median {s['median_ms']:.2f} ms | P95 {s['p95_ms']:.2f} ms | >=500 ms: {r['slow_500ms']}")
        out.append(f"  Max {peak['case']} {peak['total_ms']:.2f} ms | forward {peak['forward_ms']:.2f} ms "
                   f"({peak['forward_pct']:.2f}%) | major faults {peak['major_faults']}")
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA, help="Directory containing six exported CSV files")
    parser.add_argument("--json", action="store_true", help="Print the complete result as JSON")
    parser.add_argument("--verify", action="store_true", help="Compare the summary to expected.txt")
    options = parser.parse_args(argv)
    try:
        result = analyze(options.data_dir)
        lines = summary(result)
        if options.verify:
            require(lines == (ROOT / "expected.txt").read_text(encoding="utf-8").rstrip(),
                    "Summary differs from expected.txt")
        print(json.dumps(result, indent=2, allow_nan=False) if options.json else lines)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        print(f"Replay failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
