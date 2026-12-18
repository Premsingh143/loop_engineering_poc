# phase4_report.py
import csv
import json
from pathlib import Path
from collections import defaultdict

base_dir = Path(__file__).resolve().parent


def summarize_csv(filename: str, group_col: str):
    path = base_dir / filename
    if not path.exists():
        print(f"Missing {filename}")
        return
    groups = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[row[group_col]].append(row)

    print(f"\n=== SUMMARY FROM {filename} ===")
    for name, rows in groups.items():
        total = len(rows)
        passed = sum(1 for r in rows if r["status"] == "PASS")
        avg_iter = round(sum(float(r["iterations"]) for r in rows) / total, 2)
        avg_tok = round(sum(float(r["tokens"]) for r in rows) / total, 1)
        avg_lat = round(sum(float(r["latency_sec"]) for r in rows) / total, 2)
        statuses = {}
        for r in rows:
            statuses[r["status"]] = statuses.get(r["status"], 0) + 1
        print(f"Architecture: {name}")
        print(f"  Pass Rate : {passed}/{total} ({round(passed/total*100, 1)}%) | Breakdown: {statuses}")
        print(f"  Avg Turns : {avg_iter} | Avg Tokens: {avg_tok} | Avg Latency: {avg_lat}s")


if __name__ == "__main__":
    summarize_csv("phase1_baseline.csv", "phase")
    summarize_csv("phase2_loops.csv", "architecture")

    hitl_file = base_dir / "phase3_hitl_results.json"
    if hitl_file.exists():
        print("\n=== PHASE 3 HITL AUDIT SUMMARY ===")
        for item in json.loads(hitl_file.read_text(encoding="utf-8")):
            print(f"  {item['case_id']} -> {item['final_status']}")