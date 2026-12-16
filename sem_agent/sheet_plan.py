"""Plan one RAW Sheets batch from a fresh Experiments snapshot starting at row 5."""

import argparse
import json
from pathlib import Path
from uuid import UUID

from .tracker_schema import COUNTS, FORMULAS, HEADERS, validate_counts


def column(index):
    result = ""
    while index:
        index, rem = divmod(index - 1, 26)
        result = chr(65 + rem) + result
    return result


def plan(record, rows):
    UUID(record["run_id"])
    if set(record) - (HEADERS.keys() - FORMULAS):
        raise ValueError("Unexpected or calculated field")
    if not all((record.get(k) or "").strip() for k in ("owner", "experiment")):
        raise ValueError("Supply owner and hypothesis")
    if COUNTS.intersection(record):
        validate_counts(record)
        if record["status"] != "Completed" or not record.get("eval_protocol"):
            raise ValueError("Missing completed training or evaluation protocol")
    if sorted(rows[0]) != sorted(HEADERS.values()):
        raise ValueError("Missing, duplicate or unexpected headers")
    cols = {k: rows[0].index(v) for k, v in HEADERS.items()}
    seen = set()
    target = free = None
    for number, cells in enumerate(rows[1:], 6):
        old = {k: cells[i] if i < len(cells) else "" for k, i in cols.items()}
        uid = old["run_id"]
        if uid:
            if uid in seen:
                raise ValueError("Duplicate Run ID")
            seen.add(uid)
        ready = all(str(old[k]).startswith("=") for k in FORMULAS)
        if uid == record["run_id"]:
            if not ready:
                raise ValueError("Missing formulas")
            target = number, old
        elif ready and free is None and all(old[k] == "" for k in cols.keys() - FORMULAS):
            free = number, old
    if not (target or free):
        raise ValueError("No prepared row available")
    number, old = target or free
    if any(old[k] != "" for k in COUNTS):
        if any(old[k] != record.get(k) for k in COUNTS | {"eval_protocol"}):
            raise ValueError("Existing primary evaluation conflicts")
    data = []
    for key, value in record.items():
        prev = old[key]
        if value is None or value == prev:
            continue
        if prev != "":
            if key == "status" and prev in ("Training", "Planned") and value != "Planned":
                pass
            elif key in ("actual_rollouts", "actual_timesteps", "optimizer_updates") and value >= prev:
                pass
            elif key == "artifacts" and value.startswith(prev):
                pass
            elif key == "notes" and prev.startswith("Incomplete evaluation"):
                pass
            else:
                raise ValueError(f"Conflicting {key} in row {number}")
        data.append({"range": f"Experiments!{column(cols[key]+1)}{number}", "values": [[value]]})
    return {"valueInputOption": "RAW", "data": data}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracker", type=Path)
    parser.add_argument("values", type=Path)
    args = parser.parse_args()
    print(json.dumps(plan(json.loads(args.tracker.read_text(encoding="utf-8-sig")),
                          json.loads(args.values.read_text(encoding="utf-8-sig"))), allow_nan=False))
