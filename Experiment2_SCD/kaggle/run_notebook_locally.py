"""Execute the code cells of a notebook in one namespace, in order (no Jupyter needed), and save the printed
output per cell next to the notebook's outputs. For local smoke tests only.

    python kaggle/run_notebook_locally.py kaggle/Experiment2_SCD_CUB.ipynb --env E2CUB_MODE='"smoke"' ...
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("notebook")
ap.add_argument("--env", action="append", default=[], help="KEY=VALUE (VALUE is JSON for E2CUB_* keys)")
ap.add_argument("--log", default=None, help="write each cell's output here")
a = ap.parse_args()
for kv in a.env:
    k, v = kv.split("=", 1)
    os.environ[k] = v
nb = json.load(open(a.notebook))
ns = {"__name__": "__main__"}
if a.log:
    os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
log = open(a.log, "w") if a.log else None
failed = 0
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    head = src.strip().splitlines()[0][:100] if src.strip() else ""
    t = time.time()
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(src, f"<cell {i}>", "exec"), ns)
        status = "ok"
    except Exception:                                           # noqa: BLE001
        status = "EXCEPTION\n" + traceback.format_exc()
        failed += 1
    out = buf.getvalue()
    msg = f"--- cell {i} [{time.time() - t:.0f} s] {head if not head.startswith('CODE_BUNDLE') else 'CODE_BUNDLE = ...'}: {status}"
    print(msg, flush=True)
    if log:
        log.write(msg + "\n" + out + "\n")
        log.flush()
sys.exit(1 if failed else 0)
