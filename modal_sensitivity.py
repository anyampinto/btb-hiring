"""The sensitivity tests on Modal: every task of sensitivity.tasks() in its own container, all at once
(SPEC.md, "Sensitivity tests", Change #42).

    modal run modal_sensitivity.py --smoke     # one task (health care, alpha_apply to Weiss)
    modal run modal_sensitivity.py             # every task
    modal run modal_sensitivity.py --resume    # only the tasks with no row, or an error row, in ROWS_PATH
    modal run modal_sensitivity.py --retry     # second tries (Change #43) of the refits in ROWS_PATH that met
                                               # fewer targets than the base fit; --also "sector|setting|end;..."
                                               # adds tasks (--no-auto: only those); rows go to RETRY_PATH
    modal run modal_sensitivity.py --collect   # every row, the containers' stored ones too; of a first and a
                                               # second try, the one meeting more targets is kept
    python3 sensitivity.py --rows results/sensitivity_modal_rows.json   # then save them as main() does

Run with `modal run --detach ...` and the containers keep going if this side stops (a full disk, sleep,
no network): each stores its row in a Modal Dict (STORE) as well as returning it, and --collect reads
them back.

The containers get this folder (results/calibration.json included) and the same numpy and pandas as
here, check the saved fit's fingerprint themselves (sensitivity.tasks), and return one row each as
plain JSON values. This side needs only modal: the modal command can run on a Python without numpy
or pandas, so it writes the rows to a file and sensitivity.py saves them. Each refit runs its polish
starts in parallel processes, so a container gets config.CALIBRATION_START_WORKERS cores.
"""

import json
import time

import modal

CORES = 3.0                 # config.CALIBRATION_START_WORKERS (list_tasks checks)
ROWS_PATH = "results/sensitivity_modal_rows.json"
SMOKE_PATH = "results/sensitivity_modal_smoke.json"
RETRY_PATH = "results/sensitivity_modal_retry.json"
CALIBRATION_PATH = "results/calibration.json"
SMOKE = ("Health care and social assistance", "apply_rate", "weiss")
STORE = "btb-sensitivity-rows"

app = modal.App("btb-sensitivity")
store = modal.Dict.from_name(STORE, create_if_missing=True)      # "sector|setting|end": row
image = (modal.Image.debian_slim(python_version="3.13")
         .pip_install("numpy==2.3.1", "pandas==2.3.1")
         .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})  # 1 per process
         .add_local_dir(".", remote_path="/root/btb",
                        ignore=[".git", "**/__pycache__", "**/.pytest_cache", "results/runs", "results/progress",
                                "explorer.html", ".bea_api_key", ".bls_api_key", "explanations.md"]))


def _in_project():
    import os
    import sys
    os.chdir("/root/btb")
    sys.path.insert(0, "/root/btb")


def key(sensitivity, f, args):
    """A task's (sector, setting, end)."""
    return (args[3], args[0], args[1]) if f is sensitivity.run_case else (args[0], "base", "")


def plain(row):
    """The row as plain JSON values (numpy numbers become Python ones), so this side needs no numpy."""
    return json.loads(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


@app.function(image=image, timeout=900)
def list_tasks():
    _in_project()
    import config
    import sensitivity
    assert config.CALIBRATION_START_WORKERS == CORES, "set CORES to config.CALIBRATION_START_WORKERS"
    return [key(sensitivity, f, args) for f, args in sensitivity.tasks()]


@app.function(image=image, cpu=CORES, memory=4096, timeout=4 * 3600, retries=0)   # 24 x 4 h stays under $20
def run_task(index, expected, rounds_first=False):
    """Task index of sensitivity.tasks(), checked against the (sector, setting, end) it should be;
    rounds_first runs it as a second try (sensitivity.rounds_first_settings)."""
    _in_project()
    import sensitivity
    f, args = sensitivity.tasks()[index]
    if key(sensitivity, f, args) != tuple(expected):
        raise RuntimeError(f"task {index} is {key(sensitivity, f, args)} there, {tuple(expected)} here")
    began = time.time()
    row = plain({**sensitivity.attempt(f, (*args, True) if rounds_first else args),
                 "seconds": round(time.time() - began)})
    store["|".join(expected) + ("|rounds_first" if rounds_first else "")] = row
    return row


def _write(path, rows):
    try:
        with open(path, "w") as f:
            json.dump(rows, f, indent=2)
    except OSError as error:                       # e.g. a full disk: the rows are in STORE too
        print(f"could not write {path} ({error}); the rows are kept on Modal: run with --collect", flush=True)


def _saved(path):
    try:
        with open(path) as f:
            return [r for r in json.load(f) if "error" not in r]
    except FileNotFoundError:
        return []


def _key(row):
    return row["sector"], row["setting"], row["end"]


def _needs_retry(rows):
    """The refits that met fewer targets than the base fit did (counting the case's own extra or dropped
    targets). Fixed tau_screen is left out: it runs the rounds already, so a second try is the same run."""
    with open(CALIBRATION_PATH) as f:
        base = {n: (sum(m["met"] for m in res["misses"].values()), len(res["misses"]))
                for n, res in json.load(f)["sectors"].items()}
    out = []
    for r in rows:
        if r["setting"] in ("base", "screen_fixed") or "error" in r:
            continue
        met, total = base[r["sector"]]
        if len(r["met"]) < met + len(r["met"]) + len(r["unreachable"]) + len(r["missed"]) - total:
            out.append(_key(r))
    return out


def _run(chosen, keys, path, rows, rounds_first=False):
    """Run the chosen tasks, writing rows to path as they arrive."""
    print(f"{len(chosen)} task(s) on Modal, one container each" + (" (second tries)" if rounds_first else ""), flush=True)
    errors = []
    results = run_task.map(chosen, [list(keys[i]) for i in chosen], [rounds_first] * len(chosen),
                           order_outputs=False, return_exceptions=True)
    for done, result in enumerate(results, 1):
        if isinstance(result, BaseException):                    # the container itself failed
            errors.append(f"{type(result).__name__}: {result}")
            print(f"[{done}/{len(chosen)}] a container failed: {errors[-1]}", flush=True)
            continue
        rows.append(result)
        _write(path, rows)
        print(f"[{done}/{len(chosen)}] {result['sector']} {result['setting']} {result['end']}: "
              + (result["error"] if "error" in result else
                 f"R2 costs ${result['cost_first_year_R2']:,.0f} first year, {result['seconds'] / 60:.1f} min, "
                 f"{len(result['met'])} targets met"), flush=True)
    got = {_key(r) for r in rows}
    for i in chosen:
        if keys[i] not in got:
            sector, setting, end = keys[i]
            rows.append({"setting": setting, "end": end, "sector": sector,
                         "error": "no row came back: " + "; ".join(errors)})
    _write(path, rows)
    print(f"rows written to {path}", flush=True)


def _collect(keys):
    """Every row: the files', then the stored ones over them; of two tries, the one meeting more targets
    (the first on a tie), with both tries' counts in "tries"."""
    first = {_key(r): r for r in _saved(ROWS_PATH)}
    second = {_key(r): r for r in _saved(RETRY_PATH)}
    for k, r in store.items():
        (second if k.endswith("|rounds_first") else first)[_key(r)] = r
    rows = []
    for k in keys:
        tries = [r for r in (first.get(k), second.get(k)) if r and "error" not in r]
        if not tries:
            continue
        best = max(tries, key=lambda r: len(r["met"]))             # max keeps the first on a tie
        if len(tries) == 2:
            best = {**best, "tries": [{"rounds_first": r.get("rounds_first", False), "met": len(r["met"])}
                                      for r in tries]}
        rows.append(best)
    _write(ROWS_PATH, rows)
    missing = [k for k in keys if k not in {_key(r) for r in rows}]
    print(f"{len(rows)} of {len(keys)} rows in {ROWS_PATH}"
          + (f"; missing: {missing}" if missing else f"; save them with: python3 sensitivity.py --rows {ROWS_PATH}"))


@app.local_entrypoint()
def main(smoke: bool = False, resume: bool = False, collect: bool = False, retry: bool = False, also: str = "",
         auto: bool = True):
    """Rows are written to the file as they arrive, so a lost connection keeps the finished ones."""
    keys = [tuple(k) for k in list_tasks.remote()]
    if collect:
        return _collect(keys)
    if retry:
        picks = list(dict.fromkeys((_needs_retry(_saved(ROWS_PATH)) if auto else [])     # --no-auto: only --also
                                   + [tuple(a.split("|")) for a in also.split(";") if a]))
        print("second tries:", picks, flush=True)
        return _run([keys.index(k) for k in picks], keys, RETRY_PATH, _saved(RETRY_PATH), rounds_first=True)
    if not (smoke or resume):
        store.clear()                              # a fresh full run: no rows from an earlier one
    path = SMOKE_PATH if smoke else ROWS_PATH
    rows = _saved(path) if resume else []
    have = {_key(r) for r in rows}
    chosen = [keys.index(SMOKE)] if smoke else [i for i, k in enumerate(keys) if k not in have]
    _run(chosen, keys, path, rows)
