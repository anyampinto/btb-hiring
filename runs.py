"""The run index (SPEC.md, Change #35).

Every run of solver.py, outcomes.py, calibration.py, and sensitivity.py gets a folder,
config.RUNS_DIR/<YYYYmmdd-HHMMSS>_<type>_<label>/, holding its JSON and readable summary, and a
row in config.RUNS_DIR/config.RUNS_INDEX (a CSV):

    run_id, time, type, label, commit, config, status

commit is git's short hash of HEAD, with "-dirty" if tracked files outside results/ have
uncommitted changes. config is a fingerprint of config.py's settings and the sector table.
status is "current" for the newest run of each type and label made with today's config, and
"stale" for every other run. It is recomputed whenever the index is read or written.

    run = runs.start("solver")                 # pick the run_id (it heads the text logs)
    runs.save(run, {"summary.txt": text, "results.json": data})
"""

import csv
import datetime
import hashlib
import json
import os
import subprocess

import config

HERE = os.path.dirname(os.path.abspath(__file__))
COLUMNS = ["run_id", "time", "type", "label", "commit", "config", "status"]
TYPES = ("solver", "outcomes", "calibration", "sensitivity")
FINGERPRINT_LENGTH = 12


def git_commit():
    """HEAD's short hash, plus "-dirty" when tracked files outside results/ have changes
    (runs write to results/, so their own output does not count). "unknown" outside git."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True,
                              text=True, check=True).stdout.strip()
        changes = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".",
                                  ":(exclude)results"], cwd=HERE, capture_output=True, text=True,
                                 check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if changes else "")


def config_fingerprint():
    """A short hash of every config.py setting (file paths aside) and the sector table."""
    settings = {k: getattr(config, k) for k in dir(config)
                if k.isupper() and not k.endswith("_PATH") and not k.startswith("RUNS_")}
    with open(os.path.join(HERE, config.SECTOR_OUTPUT_PATH)) as f:
        sectors = f.read()
    text = json.dumps(settings, sort_keys=True, default=str) + sectors
    return hashlib.sha256(text.encode()).hexdigest()[:FINGERPRINT_LENGTH]


def _root(root):
    return root or os.path.join(HERE, config.RUNS_DIR)


def start(kind, label="baseline", root=None, when=None):
    """A new run: its id and folder (made now, so two runs never share one)."""
    if kind not in TYPES:
        raise ValueError(f"run type must be one of {TYPES}, not {kind!r}")
    root, when = _root(root), when or datetime.datetime.now()
    base = f"{when:%Y%m%d-%H%M%S}_{kind}_{label}"
    run_id, copy = base, 2
    while os.path.exists(os.path.join(root, run_id)):
        run_id, copy = f"{base}-{copy}", copy + 1
    folder = os.path.join(root, run_id)
    os.makedirs(folder)
    return {"run_id": run_id, "folder": folder, "root": root, "type": kind, "label": label,
            "time": f"{when:%Y-%m-%d %H:%M:%S}"}


def save(run, files):
    """Write the run's files (name -> text, or anything else as JSON) and add its row to the index."""
    for name, content in files.items():
        with open(os.path.join(run["folder"], name), "w") as f:
            if isinstance(content, str):
                f.write(content)
            else:
                json.dump(content, f, indent=2, default=float)
    rows = read_index(run["root"])
    rows.append({"run_id": run["run_id"], "time": run["time"], "type": run["type"], "label": run["label"],
                 "commit": git_commit(), "config": config_fingerprint()})
    _write(run["root"], with_status(rows))
    return run["run_id"]


def with_status(rows, fingerprint=None):
    """The rows with status: current for the newest run of each type and label made with this
    config (fingerprint None: today's), stale otherwise."""
    fingerprint = fingerprint or config_fingerprint()
    newest = {}
    for i, row in enumerate(rows):
        key = (row["type"], row["label"])
        if row["config"] == fingerprint and (key not in newest or row["time"] >= rows[newest[key]]["time"]):
            newest[key] = i
    current = set(newest.values())
    return [{**row, "status": "current" if i in current else "stale"} for i, row in enumerate(rows)]


def read_index(root=None):
    """Every row of the index, oldest first, with status recomputed for today's config."""
    path = os.path.join(_root(root), config.RUNS_INDEX)
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return with_status(rows)


def _write(root, rows):
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, config.RUNS_INDEX), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
