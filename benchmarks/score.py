# SPDX-License-Identifier: AGPL-3.0-only
# YOLO26 Person & Wearing contributors
"""Recompute image pass counts and mask AP from anonymized IoU tables. Python 3.10+."""
import csv
import json
import sys
from bisect import bisect_left
from pathlib import Path


def match(row, dedupe):
    ids = []
    for i in sorted(range(len(row["scores"])), key=lambda k: -row["scores"][k]):
        if dedupe and any(row["pairs"][i][k] >= 0.9 for k in ids):
            continue
        ids.append(i)
    taken = [set() for _ in range(10)]
    for i in ids:
        overlaps = row["iou"][i]
        hits = []
        for j, used in enumerate(taken):
            choices = (k for k in range(row["gt"]) if k not in used)
            best = max(choices, key=overlaps.__getitem__, default=None)
            hit = best is not None and overlaps[best] >= (50 + j * 5) / 100
            if hit:
                used.add(best)
            hits.append(hit)
        yield row["scores"][i], hits


def ap(points, total, j):
    cum, precisions = [], []
    count = 0
    for rank, (_, hits) in enumerate(points, start=1):
        count += hits[j]
        cum.append(count)
        precisions.append(count / rank)
    precisions.append(0)
    for i in reversed(range(len(cum))):
        precisions[i] = max(precisions[i], precisions[i + 1])
    return sum(precisions[bisect_left(cum, k * total / 100 - 1e-9)] for k in range(101)) / 101


def evaluate(rows, dedupe):
    total = sum(r["gt"] for r in rows)
    multi = sum(r["gt"] >= 2 for r in rows)
    points = []
    passes = [0] * 4
    for row in rows:
        predictions = list(match(row, dedupe))
        points.extend(predictions)
        selected = [h for s, h in predictions if s >= 0.30]
        for i, j in enumerate((0, 5)):
            if sum(h[j] for h in selected) == len(selected) == row["gt"]:
                passes[i] += 1
                passes[i + 2] += row["gt"] >= 2
    points.sort(key=lambda x: -x[0])
    selected = [h for s, h in points if s >= 0.30]
    tp = sum(h[0] for h in selected)
    mean_ap = sum(ap(points, total, j) for j in range(10)) / 10
    return [len(rows), total, multi, f"{mean_ap:.6f}", tp, len(selected) - tp,
            total - tp, f"{2 * tp / (total + len(selected)):.6f}", *passes]


def sweep(rows):
    groups = [(r["gt"], list(match(r, False))) for r in rows if r["gt"] > 1]
    for step in range(5, 96):
        passed = 0
        for gt, predictions in groups:
            decisions = [h[0] for score, h in predictions if score >= step / 100]
            passed += sum(decisions) == len(decisions) == gt
        yield step / 100, passed


if __name__ == "__main__":
    tables = json.loads(Path(__file__).with_name("anime.json").read_text())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if "--sweep" in sys.argv:
        writer.writerow(["model", "confidence", "multi50_raw"])
        for model, rows in tables.items():
            for threshold, passed in sweep(rows):
                writer.writerow([model, threshold, passed])
        sys.exit(0)
    writer.writerow("model,filter,images,gt,multi,AP,TP,FP,FN,F1,all50,all75,multi50,multi75".split(","))
    for model, rows in tables.items():
        for enabled in (False, True):
            writer.writerow([model, "iou90" if enabled else "raw", *evaluate(rows, enabled)])
