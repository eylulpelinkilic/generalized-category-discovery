"""Generate kaggle/Experiment2_SCD_CUB.ipynb (self-contained: the SCD package, scdcub.py and the recovered bird-name
list are embedded, so the notebook needs no clone of this repository).

    python kaggle/make_scd_cub_notebook.py

Local execution of the generated notebook (smoke mode, no Jupyter needed):

    python kaggle/run_notebook_locally.py kaggle/Experiment2_SCD_CUB.ipynb \
        --env E2CUB_MODE='"smoke"' --env E2CUB_INPUT_ROOT='"<folder with the inputs>"' ...
"""
from __future__ import annotations

import base64
import gzip
import io
import json
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
E2 = HERE.parent
REPO = E2.parent
NAMES = E2 / "assets" / "wikibird" / "wiki_birdclass_names_recovered.txt"
OUT = HERE / "Experiment2_SCD_CUB.ipynb"


def code_bundle() -> str:
    """tar.gz (base64) of SCD/scd/**.py and Experiment2_SCD/scdcub.py."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in sorted((REPO / "SCD" / "scd").rglob("*.py")):
            tf.add(p, arcname=str(p.relative_to(REPO / "SCD")))
        tf.add(E2 / "scdcub.py", arcname="scdcub.py")
    return base64.b64encode(buf.getvalue()).decode()


def names_blob() -> str:
    return base64.b64encode(gzip.compress(NAMES.read_bytes(), mtime=0)).decode()


GUIDE = r"""
# Experiment 2 (CUB-200-2011): reproducing SCD and comparing it with Experiment 1

Paper: Han et al., *What's in a Name? Beyond Class Indices for Image Recognition* (arXiv:2304.02364v2).
Code: [Visual-AI/SCD](https://github.com/Visual-AI/SCD), pinned at `2ce64f78b2fef35af9c397e45efb125bafc6abe2`.
Data: CUB-200-2011 training images with GCD's SSB split (100 old / 100 new classes): 1,498 labelled anchors and
4,496 unlabelled images (1,499 old + 2,997 new). Every metric below is computed on the 4,496 unlabelled images.

## Run guide
1. **Settings → Accelerator: GPU** (T4 or P100). **Internet** is optional: on = the OpenAI `clip` package is
   installed and missing authors' files are fetched (only the needed zip members); off = attach everything.
2. **Add Input** (any dataset names; files are found by name anywhere under `/kaggle/input`):

| What | Exact file name(s) / format | Needed for |
|---|---|---|
| CUB-200-2011 | folder `CUB_200_2011/` with `images.txt`, `classes.txt`, `image_class_labels.txt`, `train_test_split.txt`, `images/<class>/<file>.jpg` (official `CUB_200_2011.tgz` layout) | everything |
| Experiment 1 CUB run | folder `cub/` with `data/manifest.csv`, `data/manifest_meta.json`, `data/classes.csv`, `gcd/seed0_*/clustering/known_c0_*/assignments.csv`, `grounding/seed0_known_c0/vitb16_*/{text_embeddings_ensemble80.npz, discovery_aggregates_ensemble80.npz, complete_vocabulary_accuracy.json}` | Part 2, closed-vocabulary reference |
| Authors' bird-vocabulary text weights | `zeroshot_weights_all_wikibird_vit_b_16.pt` (11,166,443 B) or the authors' `zeroshot_weights.zip` | everything (downloaded if Internet is on) |
| Authors' GCD features | `gcd_cub_all.pt` (27,627,311 B), from the authors' `extracted_features.zip` | everything (downloaded if Internet is on) |
| Authors' GCD checkpoint | `cub_model_best.pt` (343,247,509 B), from `GCD_pretrained_weights_VIT16.zip` | optional image-level row check |
| Authors' textual-enhancement features | `img2text_gcd_cub_all.pt` (44,479,343 B), from `extracted_features.zip` | optional TE switch |
| Offline only | `ViT-B-16.pt` (OpenAI CLIP checkpoint); the OpenAI CLIP source (a folder containing `clip/clip.py`); wheels (`*.whl`) for `ortools`, `open_clip_torch`, `ftfy` | Internet off |

3. Edit **only the configuration cell**. Run `MODE = "smoke"` first (minutes; a software check on 10 + 10 classes,
   never a result), then `MODE = "full"`.
4. **Run All** (or *Save Version → Save & Run All*). Each stage records `ok`, `skipped` (with the reason) or
   `failed` (with the error) in `status.json`; a failed stage skips only the stages that need it. The last cell
   prints what ran and what did not.
5. Outputs: `/kaggle/working/experiment2_scd_cub/<smoke|full>/` (listed in the export cell). To keep them, save
   the version and attach its output to later notebooks; caches are reused when model, preprocessing and image
   list are identical.

## What runs
* **Part 1, reproduction (paper Table 2, CUB, partially supervised, no TE).** Upstream pinned and inspected;
  split, vocabulary, checkpoint, CLIP backbone, evaluation ids and name-to-class mapping verified; zero-shot
  upper bound and per-image CLIP baseline over the bird vocabulary; CSS-k-means on the authors' GCD features;
  SCD naming and refinement as upstream. Reference: sACC 28.2, ACC 46.8. Optional TE switch (paper 35.3 / 42.5).
* **Part 2, comparison on Experiment 1's images and GCD clusters** (same CLIP image embeddings, the authors'
  80-template text weights, the same vocabulary, the same starting memberships):
  A = mean image-text similarity, one name per fixed cluster (Experiment 1's rule);
  B = SCD image voting with memberships fixed (B1 top-1 plurality, B2 top-3 plurality, B3 SCD's top-3 votes +
  candidate pool + unique Hungarian names); C = full SCD refinement (images moved per iteration recorded).
  A vs B isolates the naming rule, B vs C what changes when groups may change. Two protocols: `ptsup`
  (anchor clusters keep their known class names, as SCD) and `open` (no anchor names, as Experiment 1).
  No UNMAPPED / rejection anywhere.
* **Closed-vocabulary reference** (separate table): Experiment 1's own run with the 200 true CUB names
  (expected sACC 40.46 %), recomputed from its saved text embeddings.

## Decisions fixed before running (none is tuned on test accuracy)
* CSS-k-means minimum cluster size: the upstream default (50) is infeasible for CUB (200 x 50 > 4,496
  unlabelled images) and the authors' CUB value is not published. Primary value 10, sensitivity 5 and 15
  (reported, never selected); size_max 1000, 10 inits x 10 iterations as upstream; seeds 0, 1, 2 (upstream
  runs are unseeded).
* The authors' bird-name list (`wiki_birdclass_names.txt`) is not distributed, only its text weights. The names
  were recovered from Wikipedia's *List of birds by common name* and are checked column by column against the
  authors' weights in this notebook (exact 80-template check). Unrecovered columns keep a placeholder name that
  can never equal a CUB target.
* The authors' CLIP features of CUB are not distributed (`clip_cub_all.pt`); they are recomputed with the
  official `clip` package (ViT-B/16, fp16 on GPU, CLIP preprocessing), and logits are rounded to fp16 as on
  the authors' GPU.
"""

CONFIG = r'''
# ============================================================================ CONFIGURATION (the only cell to edit)
CONFIG = {
    "MODE": "smoke",                  # "smoke": 10 known + 10 novel classes, minutes, software check only; "full"
    "INPUT_ROOT": "/kaggle/input",
    "OUTPUT_ROOT": "/kaggle/working/experiment2_scd_cub",
    # Paths. None = discovered by file name under INPUT_ROOT.
    "CUB_ROOT": None,                 # folder with images.txt, classes.txt, image_class_labels.txt, ..., images/
    "E1_ROOT": None,                  # Experiment 1 CUB run folder (contains data/, gcd/, grounding/)
    "ASSET_PATHS": {},                # e.g. {"gcd_features": "/kaggle/input/scd/gcd_cub_all.pt"}; keys: wikibird_weights,
                                      # gcd_features, gcd_checkpoint, te_features
    "NAMES_FILE": None,               # the authors' wiki_birdclass_names.txt if you have it (one name per line,
                                      # column order); None = the recovered list embedded in this notebook
    "UPSTREAM_DIR": None,             # an attached copy of github.com/Visual-AI/SCD (offline); None = clone
    "CLIP_CHECKPOINT": None,          # OpenAI ViT-B-16.pt for offline use; None = discover, else download
    "ALLOW_DOWNLOADS": True,          # fetch missing files and packages when Internet is on
    # The Experiment 1 run to compare with
    "E1_TRAIN_SEED": 0, "E1_CLUSTER_SEED": 0, "E1_K_MODE": "known",
    # Models and compute
    "CLIP_IMPL": "auto",              # "openai_clip" (official package) | "open_clip" (fp32 fallback) | "auto"
    "DEVICE": "auto",                 # "auto" | "cuda" | "cpu"
    "BATCH_SIZE": 128, "NUM_WORKERS": 2,
    # SCD naming: upstream CUB values (main_ptsup.py help text; TOP_K = 5 is hard-coded upstream)
    "TOP_K_IMAGE": 5, "TOPK_VOTE": 3, "NUM_COMMON_VOTE": 10, "NUM_COMMON_LINEAR": 2,
    "MAX_ITER": 50,                   # upstream has no limit; a cycle or this limit is recorded, never hidden
    "LOGIT_DTYPE": "float16",         # upstream computes 100*cos in fp16 on the GPU; "float32" to disable
    "KNOWN_FILTER": "official",       # main runs: upstream's known-name filter (index-space defect from iteration 2);
                                      # the corrected filter ("fixed") is reported alongside
    # CSS-k-means (see the run guide: the upstream size_min default is infeasible for CUB)
    "CSS_SIZE_MIN": 10, "CSS_SIZE_MIN_SENSITIVITY": [5, 15], "CSS_SIZE_MAX": 1000,
    "CSS_N_INIT": 10, "CSS_MAX_ITER": 10, "CSS_SEEDS": [0, 1, 2], "CSS_SENSITIVITY_SEEDS": [0],
    "RUN_SSKMEANS_REFERENCE": True,   # SS-k-means without size limits (paper's "GCD (Baseline)" ACC 54.0)
    # Switches
    "RUN_TEXTUAL_ENHANCEMENT": False, # TE: the authors' img2text_gcd_cub_all.pt as clustering features
    "VERIFY_GCD_ROWS_N": 64,          # images re-encoded with cub_model_best.pt to prove row identity (0 = skip)
    "VOCAB_EXACT_CHECK": "all",       # "all" columns, or an int sample (+ every column a CUB class maps to)
    "RUN_COMPARISON": True,
    "RUN_CLOSED_VOCAB_REFERENCE": True,
    "N_EXAMPLES": 12,                 # correct and incorrect example images per method
    # Values used when MODE == "smoke"
    "SMOKE": {"N_KNOWN": 10, "N_NOVEL": 10, "CSS_SIZE_MIN": 2, "CSS_SIZE_MIN_SENSITIVITY": [3], "CSS_N_INIT": 2,
              "CSS_MAX_ITER": 5, "CSS_SEEDS": [0], "VERIFY_GCD_ROWS_N": 8, "VOCAB_EXACT_CHECK": 24, "N_EXAMPLES": 4},
}

import json as _json, os as _os
for _k in list(CONFIG):                       # E2CUB_<KEY>=<json> overrides (used for local test runs)
    if _os.environ.get("E2CUB_" + _k) is not None:
        CONFIG[_k] = _json.loads(_os.environ["E2CUB_" + _k])
'''

SETUP = r'''
# ============================================================================ setup: folders, logging, code, packages
import base64, gzip, importlib, io, json, os, platform, subprocess, sys, tarfile, time, traceback
from pathlib import Path

import numpy as np
import pandas as pd

C = {k: v for k, v in CONFIG.items() if k != "SMOKE"}
SMOKE = C["MODE"] == "smoke"
if C["MODE"] not in ("smoke", "full"):
    raise ValueError("MODE must be 'smoke' or 'full'")
if SMOKE:
    C.update(CONFIG["SMOKE"])
OUT = Path(C["OUTPUT_ROOT"]) / C["MODE"]
CACHE = Path(C["OUTPUT_ROOT"]) / "cache"                   # shared by both modes; keys include the image list
for d in ("code", "tables", "logs", "downloads"):
    (OUT / d).mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

# the code: SCD package (re-implementation of the upstream method, tested) + this experiment's module
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE_BUNDLE)), mode="r:gz") as _tf:
    _tf.extractall(OUT / "code", filter="data") if sys.version_info >= (3, 12) else _tf.extractall(OUT / "code")
sys.path.insert(0, str(OUT / "code"))
for _m in [m for m in list(sys.modules) if m == "scdcub" or m == "scd" or m.startswith("scd.")]:
    del sys.modules[_m]
import scdcub                                                  # noqa: E402

scdcub.set_log_file(OUT / "logs" / "run.log")
scdcub.log(f"=== Experiment2_SCD_CUB, MODE={C['MODE']}, output {OUT}")
STATUS, S, RESULTS, T0 = {}, {}, [], time.time()


class SkipStage(Exception):
    """A stage that cannot or should not run (reason recorded)."""


def stage(name, needs=()):
    """Run the decorated function now; record ok / skipped / failed; never stop the notebook."""
    def deco(fn):
        missing = [n for n in needs if STATUS.get(n, {}).get("status") != "ok"]
        if missing:
            STATUS[name] = {"status": "skipped", "detail": f"needs {missing}"}
            scdcub.log(f"[{name}] skipped: needs {missing}")
        else:
            t = time.time()
            scdcub.log(f"[{name}] start")
            try:
                detail = fn()
                STATUS[name] = {"status": "ok", "seconds": round(time.time() - t, 1), "detail": detail}
                scdcub.log(f"[{name}] ok in {time.time() - t:.0f} s")
            except SkipStage as e:
                STATUS[name] = {"status": "skipped", "detail": str(e)}
                scdcub.log(f"[{name}] skipped: {e}")
            except Exception as e:                              # noqa: BLE001 - recorded and shown
                STATUS[name] = {"status": "failed", "detail": f"{type(e).__name__}: {e}",
                                "traceback": traceback.format_exc()}
                scdcub.log(f"[{name}] FAILED: {type(e).__name__}: {e}")
                print(traceback.format_exc())
        scdcub.write_json(OUT / "status.json", STATUS)
        return fn
    return deco


def show(df, n=30):
    try:
        display(df.head(n))                                    # noqa: F821 - IPython
    except NameError:
        print(df.head(n).to_string())


def pip_install(*args):
    cmd = [sys.executable, "-m", "pip", "install", "-q", *args]
    scdcub.log("$ " + " ".join(cmd))
    return subprocess.run(cmd, capture_output=True, text=True)


@stage("packages")
def _():
    online = C["ALLOW_DOWNLOADS"] and scdcub.internet_available()
    S["internet"] = online
    wheels = sorted({str(p.parent) for p in Path(C["INPUT_ROOT"]).rglob("*.whl")}) if Path(C["INPUT_ROOT"]).exists() else []
    rec = {"internet": online, "wheel_dirs": wheels}
    for mod, pkg in (("ortools", "ortools"), ("open_clip", "open_clip_torch"), ("ftfy", "ftfy")):
        try:
            importlib.import_module(mod)
            rec[mod] = "present"
            continue
        except ImportError:
            pass
        r = None
        if wheels:
            r = pip_install("--no-index", *[f"--find-links={w}" for w in wheels], pkg)
        if (r is None or r.returncode) and online:
            r = pip_install(pkg)
        importlib.invalidate_caches()
        try:
            importlib.import_module(mod)
            rec[mod] = "installed"
        except ImportError:
            rec[mod] = "MISSING (attach a wheel or enable Internet)"
    try:
        import clip                                                # noqa: F401
        rec["clip"] = "present"
    except ImportError:
        srcs = [p.parent.parent for p in Path(C["INPUT_ROOT"]).rglob("clip/clip.py")] if Path(C["INPUT_ROOT"]).exists() else []
        if srcs:
            sys.path.insert(0, str(srcs[0]))
            rec["clip"] = f"attached source {srcs[0]}"
        elif online:
            # the package is pure Python: a shallow clone on sys.path avoids setup.py / build-isolation issues
            dest = OUT.parent / "openai_CLIP"
            if not (dest / "clip" / "clip.py").exists():
                subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/openai/CLIP.git", str(dest)],
                               check=False)
            if (dest / "clip" / "clip.py").exists():
                sys.path.insert(0, str(dest))
                head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True)
                rec["clip"] = f"github.com/openai/CLIP clone at {head.stdout.strip()}"
            else:
                rec["clip"] = "clone of github.com/openai/CLIP failed"
            for mod, pkg in (("regex", "regex"), ("tqdm", "tqdm")):
                try:
                    importlib.import_module(mod)
                except ImportError:
                    pip_install(pkg)
        else:
            rec["clip"] = "MISSING (official package unavailable; open_clip fp32 fallback will be used if CLIP_IMPL='auto')"
        importlib.invalidate_caches()
    import torch
    rec.update({"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
                "cuda": torch.cuda.is_available(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "numpy": np.__version__, "pandas": pd.__version__})
    for mod in ("ortools", "open_clip", "clip", "timm", "torchvision"):
        try:
            rec[f"{mod}_version"] = getattr(importlib.import_module(mod), "__version__", "?")
        except ImportError:
            rec[f"{mod}_version"] = None
    scdcub.write_json(OUT / "environment.json", rec)
    print(json.dumps(rec, indent=1))
    if "MISSING" in str(rec.get("ortools")):
        raise RuntimeError("ortools is required for CSS-k-means (min-cost flow)")
    return rec


import torch                                                       # noqa: E402
DEVICE = torch.device("cuda" if (C["DEVICE"] == "auto" and torch.cuda.is_available()) or C["DEVICE"] == "cuda" else "cpu")
torch.manual_seed(0)
np.random.seed(0)
scdcub.write_json(OUT / "config_resolved.json", {**C, "device": str(DEVICE), "upstream_repo": scdcub.UPSTREAM_REPO,
                                                  "upstream_commit": scdcub.UPSTREAM_COMMIT})
print("device", DEVICE, "| output", OUT)
'''

INPUTS = r'''
# ============================================================================ inputs: discovery and asset report
@stage("inputs", needs=["packages"])
def _():
    S["cub_root"] = scdcub.locate_cub(C["INPUT_ROOT"], C["CUB_ROOT"])
    assets = {}
    for key in scdcub.ASSETS:
        if key == "te_features" and not C["RUN_TEXTUAL_ENHANCEMENT"]:
            assets[key] = {"key": key, "filename": scdcub.ASSETS[key]["filename"], "status": "not requested"}
            continue
        if key == "gcd_checkpoint" and not C["VERIFY_GCD_ROWS_N"]:
            assets[key] = {"key": key, "filename": scdcub.ASSETS[key]["filename"], "status": "not requested"}
            continue
        assets[key] = scdcub.resolve_asset(key, C["INPUT_ROOT"], OUT.parent / "downloads",
                                           S["internet"], C["ASSET_PATHS"].get(key))
        scdcub.log(f"asset {key}: {assets[key]['status']} {assets[key].get('path') or assets[key].get('expected', '')}")
    S["assets"] = assets
    # OpenAI CLIP checkpoint for offline use (sha256 is part of OpenAI's download URL)
    ck = C["CLIP_CHECKPOINT"] or next((str(p) for p in scdcub.find_files(C["INPUT_ROOT"], "ViT-B-16.pt")), None)
    if ck and scdcub.sha256_file(ck) != "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f":
        scdcub.log(f"ignoring {ck}: not OpenAI's ViT-B-16.pt (sha256 differs)")
        ck = None
    S["clip_checkpoint"] = ck
    rep = pd.DataFrame([{k: v for k, v in a.items() if k in ("key", "filename", "status", "path", "expected",
                                                            "download_error")} for a in assets.values()])
    show(rep)
    scdcub.write_json(OUT / "inputs.json", {"cub_root": S["cub_root"], "assets": assets, "clip_checkpoint": ck})
    miss = [a for a in assets.values() if a.get("required") and a["status"] == "missing"]
    if miss:
        raise FileNotFoundError("required inputs missing: " + " | ".join(a["expected"] for a in miss))
    return {k: a["status"] for k, a in assets.items()}


@stage("e1_inputs", needs=["packages"])
def _():
    S["e1_root"] = scdcub.locate_e1(C["INPUT_ROOT"], C["E1_ROOT"])
    S["e1"] = scdcub.e1_paths(S["e1_root"], C["E1_TRAIN_SEED"], C["E1_CLUSTER_SEED"], C["E1_K_MODE"])
    print(json.dumps({k: str(v) for k, v in S["e1"].items()}, indent=1))
    return {k: str(v) for k, v in S["e1"].items()}
'''

UPSTREAM = r'''
# ============================================================================ upstream code: pin, record, inspect
@stage("upstream", needs=["packages"])
def _():
    if C["UPSTREAM_DIR"]:
        src, info = Path(C["UPSTREAM_DIR"]), {"source": "attached (CONFIG UPSTREAM_DIR)"}
    elif S["internet"]:
        info = scdcub.clone_upstream(OUT.parent / "upstream_SCD")
        src = Path(info["path"])
    else:
        found = [p.parent for p in scdcub.find_files(C["INPUT_ROOT"], "main_ptsup.py")]
        if not found:
            raise FileNotFoundError("no upstream code: enable Internet (clone) or attach github.com/Visual-AI/SCD "
                                    "at commit 2ce64f7 (folder with main_ptsup.py)")
        src, info = found[0], {"source": f"attached copy {found[0]}"}
    hashes = scdcub.upstream_file_hashes(src)
    checks = scdcub.inspect_upstream(src)
    info.update({"pinned_commit": scdcub.UPSTREAM_COMMIT, "files_equal_pinned": bool(hashes.equal.all()),
                 "n_checks": len(checks), "n_checks_found": int(checks.found.sum())})
    S["upstream_dir"] = src
    hashes.to_csv(OUT / "tables" / "upstream_file_hashes.csv", index=False)
    checks.to_csv(OUT / "tables" / "upstream_checks.csv", index=False)
    scdcub.write_json(OUT / "upstream.json", info)
    show(checks[["file", "check", "found", "line"]], 40)
    if not hashes.equal.all():
        raise RuntimeError(f"upstream files differ from commit {scdcub.UPSTREAM_COMMIT}: "
                           f"{hashes[~hashes.equal].file.tolist()}")
    if not checks.found.all():
        raise RuntimeError(f"upstream checks not found: {checks[~checks.found].check.tolist()}")
    return info
'''

SPLIT = r'''
# ============================================================================ split and evaluation ids
@stage("split", needs=["inputs"])
def _():
    meta, classnames = scdcub.load_cub_meta(S["cub_root"])
    # the authors' file: CRC-checked against their published zip above; a pickled dict of numpy arrays
    authors = torch.load(S["assets"]["gcd_features"]["path"], map_location="cpu", weights_only=False)
    e1_classes = pd.read_csv(S["e1"]["classes"]) if "e1" in S else None
    e1_manifest = pd.read_csv(S["e1"]["manifest"]) if "e1" in S else None
    split = scdcub.ssb_split(S.get("upstream_dir"), e1_classes, authors)
    rows = scdcub.scd_rows(meta, split["known"])
    ver = scdcub.verify_rows(rows, authors, e1_manifest)
    ver["split_source"], ver["split_checks"] = split["source"], split["checks"]
    print(json.dumps(ver, indent=1, default=str))
    if not ver["passed"] or not all(v for k, v in split["checks"].items() if k != "sizes"):
        raise RuntimeError("SCD's rows do not match the authors' feature file / Experiment 1's partition")
    if SMOKE:
        sel, kk, nn = scdcub.smoke_subset(rows, split["known"], split["novel"], C["N_KNOWN"], C["N_NOVEL"])
    else:
        sel, kk, nn = np.ones(len(rows), bool), split["known"], split["novel"]
    run = rows[sel].reset_index(drop=True)
    S.update(meta=meta, classnames=classnames, rows=rows, sel=sel, run=run, known=kk, novel=nn,
             gcd_all=np.asarray(authors["all_feats"], np.float32)[sel], authors_all=authors["all_feats"],
             cub_display={int(n.split(".")[0]) - 1: n.split(".", 1)[1] for n in classnames})
    S["K"] = len(kk) + len(nn)
    S["u"] = ~run.mask_lab.values                      # evaluation rows: the unlabelled images
    S["sample_ids_u"] = run.sample_id.values[S["u"]].tolist()
    ver.update(n_run_rows=len(run), n_run_unlabelled=int(S["u"].sum()), K=S["K"], smoke=SMOKE)
    scdcub.write_json(OUT / "split_verification.json", ver)
    return {k: ver[k] for k in ("passed", "n_run_rows", "n_run_unlabelled", "K")}


@stage("verify_gcd_rows", needs=["split"])
def _():
    """Re-encode sampled images with the authors' GCD checkpoint (CLIP preprocessing, as upstream): each must be
    nearest to its own row of gcd_cub_all.pt among all 5,994 rows."""
    n = int(C["VERIFY_GCD_ROWS_N"] or 0)
    a = S["assets"].get("gcd_checkpoint", {})
    if not n:
        raise SkipStage("VERIFY_GCD_ROWS_N = 0")
    if a.get("status") in (None, "missing", "not requested"):
        raise SkipStage(f"cub_model_best.pt not attached ({a.get('expected', '')})")
    model, how = scdcub.dino_vitb16(a["path"], DEVICE)
    rng = np.random.RandomState(0)
    idx_run = np.sort(rng.choice(len(S["run"]), size=min(n, len(S["run"])), replace=False))
    paths = [Path(S["cub_root"]) / p for p in S["run"].rel_path.values[idx_run]]
    F = scdcub.image_features(model, scdcub.clip_preprocess(), paths, DEVICE, batch_size=32,
                              num_workers=C["NUM_WORKERS"], kind="backbone")
    A = np.asarray(S["authors_all"], np.float32)
    rows_full = np.flatnonzero(S["sel"])[idx_run]
    cos_own = (F * A[rows_full]).sum(1)
    nearest = (F @ A.T).argmax(1)
    rec = {"model": how, "n": int(len(idx_run)), "cos_own_min": float(cos_own.min()),
           "cos_own_mean": float(cos_own.mean()), "nearest_is_own_row": int((nearest == rows_full).sum())}
    rec["passed"] = rec["nearest_is_own_row"] == rec["n"] and rec["cos_own_min"] > 0.98
    scdcub.write_json(OUT / "gcd_row_verification.json", rec)
    print(rec)
    del model
    if not rec["passed"]:
        raise RuntimeError("rows of gcd_cub_all.pt are not the images reconstructed here")
    return rec
'''

CLIPMODEL = r'''
# ============================================================================ CLIP backbone (official package, ViT-B/16)
@stage("clip_model", needs=["inputs"])
def _():
    impl = C["CLIP_IMPL"]
    if impl == "auto":
        try:
            import clip                                                     # noqa: F401
            impl = "openai_clip"
        except ImportError:
            impl = "open_clip"
    arch = S.get("clip_checkpoint") or "ViT-B/16"
    model, preprocess, tok = scdcub.load_clip_model(impl, arch, DEVICE)
    ident = scdcub.clip_identity(impl, "ViT-B/16", DEVICE.type)
    ident["checkpoint"] = getattr(model, "weights_source", arch)
    S.update(clip_model=model, clip_preprocess=preprocess, clip_tok=tok, clip_identity=ident, clip_impl=impl)
    S["fidelity_clip"] = "" if (impl == "openai_clip" and DEVICE.type == "cuda") else \
        f"CLIP via {impl} on {DEVICE.type} ({ident['dtype']}), not the official fp16 GPU computation"
    print(ident)
    return ident
'''

VOCAB = r'''
# ============================================================================ bird vocabulary: names, weights, coverage, mapping
@stage("vocabulary", needs=["inputs", "split", "clip_model"])
def _():
    from scd.text import imagenet_templates, zeroshot_weights
    from scd.vocabulary import Vocabulary

    if C["NAMES_FILE"]:
        names, src = scdcub.load_names(C["NAMES_FILE"]), f"attached {C['NAMES_FILE']}"
    else:
        names, src = scdcub.load_names(embedded_b64=WIKIBIRD_NAMES), "recovered list embedded in this notebook"
    W = scdcub.load_weights(S["assets"]["wikibird_weights"]["path"])            # float32 [10904, 512]
    if len(names) != len(W):
        raise RuntimeError(f"{len(names)} names for {len(W)} weight columns")
    vocab = Vocabulary(names, source=src, rule="wiki")
    placeholder = [j for j, n in enumerate(names) if n.startswith("__unresolved_column_")]
    model, tok, T = S["clip_model"], S["clip_tok"], imagenet_templates()

    def text_weights(ns):
        return zeroshot_weights(model, tok, ns, T, DEVICE)

    # 1) exact 80-template check: recompute columns from the names (the authors' embedded form) and compare.
    #    Every column whose name is a CUB class name is always checked.
    cub_names = scdcub.cub_class_names(S["classnames"])
    run_src = set(S["run"].src.tolist())
    must = sorted({v for c, n in cub_names.items() if c in run_src for v in vocab.columns_of.get(n, [])})
    if C["VOCAB_EXACT_CHECK"] == "all":
        cols = [j for j in range(len(names)) if j not in set(placeholder)]
    else:
        rng = np.random.RandomState(0)
        pool = np.setdiff1d(np.arange(len(names)), placeholder)
        cols = sorted(set(rng.choice(pool, int(C["VOCAB_EXACT_CHECK"]), replace=False).tolist()) | set(must))

    def exact(cs):
        return np.concatenate([(text_weights([scdcub.embed_text(names[j]) for j in cs[s:s + 512]]) *
                                W[cs[s:s + 512]]).sum(1) for s in range(0, len(cs), 512)]) if cs else np.zeros(0)

    cos = exact(cols)
    bad = [(int(j), names[j], float(c)) for j, c in zip(cols, cos) if c < 0.999]
    pd.DataFrame({"column": cols, "name": [names[j] for j in cols], "cosine": cos}).to_csv(
        OUT / "tables" / "vocabulary_exact_check.csv", index=False)
    if [b for b in bad if b[0] in set(must)] or len(bad) > 0.01 * len(names):
        raise RuntimeError(f"{len(bad)} columns do not match their names, CUB-name columns among them: "
                           f"{[b for b in bad if b[0] in set(must)][:5]}")
    if bad:                                    # a wrong name must never be scored: the column keeps its weight only
        names = list(names)
        for j, n, c in bad:
            names[j] = f"__unresolved_column_{j}__"
        vocab = Vocabulary(names, source=src + f" ({len(bad)} names failing the exact check replaced)", rule="wiki")
        placeholder = sorted(set(placeholder) | {b[0] for b in bad})
    # 2) the official name-to-class mapping (main_ptsup.py, CUB branch), then check the substitute columns too
    target, mapping = scdcub.cub_targets(cub_names, vocab, W, text_weights)
    # (a placeholder target still scores consistently: predictions of that column carry the same placeholder)
    extra = sorted(set(mapping[mapping.src.isin(run_src)].column.astype(int)) - set(cols) - set(placeholder))
    cos_extra = exact(extra)
    if (cos_extra < 0.999).any():
        raise RuntimeError(f"substitute target columns fail the exact check: {np.array(extra)[cos_extra < 0.999]}")
    mapping["cub_display"] = mapping.src.map(S["cub_display"])
    mapping["known"] = mapping.src.isin(set(S["known"]))
    mapping["target_is_placeholder"] = mapping.target.str.startswith("__unresolved_column_")
    mapping.to_csv(OUT / "tables" / "cub_vocabulary_coverage_and_mapping.csv", index=False)
    rep = {**vocab.describe(), "n_placeholder_columns": len(placeholder),
           "placeholder_columns": placeholder, "exact_check_columns": len(cols) + len(extra),
           "exact_min_cosine": float(np.concatenate([cos, cos_extra]).min()),
           "exact_below_0.999_replaced": bad[:50], "n_exact_below_0.999_replaced": len(bad),
           "cub_in_vocabulary": int(mapping.in_vocabulary.sum()), "cub_missing": int((~mapping.in_vocabulary).sum()),
           "cub_missing_names": mapping[~mapping.in_vocabulary][["cub_name", "target", "cos_top1", "runner_up"]]
               .to_dict("records"),
           "targets_shared_by_several_classes": mapping[mapping.target_shared_by_n_classes > 1]
               [["cub_name", "target"]].to_dict("records"),
           "cub_targets_on_placeholder_columns": int(mapping.target_is_placeholder.sum()),
           "known_targets_with_several_columns": int((mapping[mapping.known].n_columns_with_name > 1).sum())}
    scdcub.write_json(OUT / "vocabulary_report.json", rep)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("placeholder_columns", "cub_missing_names")},
                     indent=1, default=str))
    show(mapping[~mapping.in_vocabulary][["src", "cub_name", "target", "cos_top1", "runner_up", "cos_top2"]], 60)
    S.update(vocab=vocab, W=W, target=target, mapping=mapping, vocab_report=rep)
    # evaluation frame for the unlabelled run rows (labels are read only by the evaluation functions)
    u = S["run"][S["u"]].reset_index(drop=True)
    S["eval_u"] = pd.DataFrame({"sample_id": u.sample_id, "img_id": u.img_id, "rel_path": u.rel_path,
                                "src": u.src.astype(int), "cub_name": u.src.map(S["cub_display"]),
                                "target": u.src.map(target), "old": u.mask_cls.values})
    return {k: rep[k] for k in ("n_columns", "n_unique_normalised", "n_placeholder_columns", "exact_check_columns",
                                "exact_min_cosine", "cub_in_vocabulary", "cub_missing")}
'''

FEATURES = r'''
# ============================================================================ CLIP image features (cached) and per-image names
@stage("clip_features", needs=["split", "clip_model"])
def _():
    paths = [Path(S["cub_root"]) / p for p in S["run"].rel_path.values]
    sids = S["run"].sample_id.tolist()
    X, info = scdcub.cached_features(CACHE / "clip", S["clip_identity"], sids, lambda: scdcub.image_features(
        S["clip_model"], S["clip_preprocess"], paths, DEVICE, C["BATCH_SIZE"], C["NUM_WORKERS"], kind="clip"))
    S["X"] = X
    S["X_u"] = X[S["u"]]
    # may Experiment 1's cached embeddings stand in? (only with the same model, weights, dtype, preprocessing)
    reuse = {"decision": "computed here"}
    if "e1" in S and S["e1"].get("clip_vitb16"):
        e1_index = json.loads((Path(S["e1"]["clip_vitb16"]) / "index.json").read_text())
        ok, why = scdcub.e1_identity_matches(e1_index.get("identity", {}), S["clip_identity"])
        reuse = {"experiment1_identity_hash": e1_index.get("identity_hash"), "reusable": ok, "reason": why}
    info["experiment1_cache"] = reuse
    scdcub.write_json(OUT / "clip_features.json", {**info, "identity": S["clip_identity"], "n": len(sids)})
    print(info)
    return info


@stage("image_topk", needs=["clip_features", "vocabulary"])
def _():
    from scd.naming import image_topk

    dev = "cuda" if DEVICE.type == "cuda" else "cpu"
    idx, val, info = image_topk(S["X"], S["W"], C["TOP_K_IMAGE"], logit_dtype=C["LOGIT_DTYPE"], device=dev)
    S.update(topk=idx, topv=val, topk_u=idx[S["u"]], topv_u=val[S["u"]])
    np.savez_compressed(OUT / "tables" / "image_topk.npz", sample_ids=S["run"].sample_id.values, topk=idx, topv=val)
    return info
'''

REPRO = r'''
# ============================================================================ Part 1: reproduction of Table 2 (CUB, partially supervised)
from scd.naming import NamingConfig, refine                          # noqa: E402

P = scdcub.PAPER_TABLE2_CUB
FID = lambda extra="": "; ".join(x for x in (("SMOKE: software check, not a result" if SMOKE else ""),
                                              S.get("fidelity_clip", ""), extra) if x)


def ncfg(**kw):
    return NamingConfig(topk_vote=C["TOPK_VOTE"], num_common_vote=C["NUM_COMMON_VOTE"],
                        num_common_linear=C["NUM_COMMON_LINEAR"], max_iter=C["MAX_ITER"],
                        reassign_logit_dtype=C["LOGIT_DTYPE"], **kw)


@stage("zero_shot", needs=["image_topk"])
def _():
    ev, vocab, W = S["eval_u"], S["vocab"], S["W"]
    dev = "cuda" if DEVICE.type == "cuda" else "cpu"
    # baseline: argmax over the whole bird vocabulary
    pred_col = S["topk_u"][:, 0]
    names = np.array([vocab.names[v] for v in pred_col], dtype=object)
    S["pred_zero_shot"] = names
    r = scdcub.score_row("1 reproduction", "zero-shot transfer (baseline), bird vocabulary", "per image",
                         "wikibird 10,904", "none (groups = predicted names)", names, pred_col, ev,
                         acc_basis="predicted column", paper_sacc=P["zero_shot_baseline_sacc"], fidelity=FID())
    col_match = np.mean(pred_col == ev.target.map(vocab.first_index).values) * 100        # upstream: column index
    r["note"] = f"upstream scores the column index (pred == first column of the target): {col_match:.2f}"
    RESULTS.append(r)
    # upper bound: argmax over the 200 target names (duplicates collapse, as upstream's list.index)
    tcols = sorted({vocab.first_index[t] for t in S["target"].values()})
    ub_col, _, _ = scdcub.zero_shot(S["X_u"], W, columns=tcols, logit_dtype=C["LOGIT_DTYPE"], device=dev)
    ub = np.array([vocab.names[v] for v in ub_col], dtype=object)
    S["pred_upper_bound"] = ub
    RESULTS.append(scdcub.score_row("1 reproduction", "zero-shot transfer (UB), the 200 target names", "per image",
                                    "200 CUB targets", "none (groups = predicted names)", ub, ub_col, ev,
                                    acc_basis="predicted column", paper_sacc=P["zero_shot_ub_sacc"],
                                    paper_acc=P["zero_shot_ub_acc"], fidelity=FID()))
    show(pd.DataFrame(RESULTS[-2:])[["method", "sACC_all", "sACC_old", "sACC_new", "ACC_all", "paper_sACC",
                                     "paper_ACC", "note"]])
    return {"baseline_sACC": RESULTS[-2]["sACC_all"], "ub_sACC": RESULTS[-1]["sACC_all"]}


def css_runs(features, tag):
    """CSS-k-means on (labelled, unlabelled) rows of `features` for the primary and sensitivity settings."""
    run, lab = S["run"], S["run"].mask_lab.values
    plan = [(C["CSS_SIZE_MIN"], s, "primary") for s in C["CSS_SEEDS"]]
    plan += [(m, s, "sensitivity") for m in C["CSS_SIZE_MIN_SENSITIVITY"] for s in C["CSS_SENSITIVITY_SEEDS"]]
    if C["RUN_SSKMEANS_REFERENCE"]:
        plan += [(0, s, "SS-k-means (no size limits)") for s in C["CSS_SEEDS"][:1]]
    out = []
    for size_min, seed, role in plan:
        n_u = int((~lab).sum())
        if S["K"] * size_min > n_u:
            scdcub.log(f"CSS size_min={size_min} infeasible ({S['K']} x {size_min} > {n_u}); skipped")
            continue
        r = scdcub.css_kmeans_cached(CACHE / "css", tag, features[~lab], features[lab], run.src.values[lab],
                                     k=S["K"], size_min=size_min,
                                     size_max=C["CSS_SIZE_MAX"] if size_min else n_u,
                                     n_init=C["CSS_N_INIT"], max_iter=C["CSS_MAX_ITER"], seed=seed)
        how = "from cache" if r["reused"] else f"{r['seconds']} s"
        scdcub.log(f"CSS {tag} size_min={size_min} seed={seed}: inertia {r['inertia']:.2f} ({how})")
        out.append({"size_min": size_min, "seed": seed, "role": role, **r})
    return out


def scd_ptsup(cl, known_filter):
    """Upstream main_ptsup.py naming loop on CSS clusters: known names = targets of the labelled classes (in
    train_classes order); vote slots = K - number of labelled classes; clusters with anchors are not voted on."""
    known_names = [S["target"][c] for c in S["known"]]
    l_preds = cl["labels_labelled"]
    all_ids = sorted(set(l_preds.tolist()) | set(cl["labels_unlabelled"].tolist()))
    return refine(S["X_u"], S["W"], S["vocab"], S["topk_u"], cl["labels_unlabelled"], ncfg(known_filter=known_filter),
                  n_cluster=S["K"], cluster_ids=all_ids, known_names=known_names,
                  labelled_clusters=sorted(set(l_preds.tolist())))


def record_scd(block, label, runs, known_filters, paper_sacc, paper_acc, extra_fid=""):
    ev = S["eval_u"]
    out = {}
    for cl in runs:
        role = cl["role"]
        tag = f"size_min={cl['size_min']}, seed={cl['seed']}"
        RESULTS.append({**scdcub.score_row(block, f"{label}: CSS-k-means clusters ({role})", "ptsup", "-", tag,
                                           np.array([None] * len(ev), dtype=object), cl["labels_unlabelled"], ev,
                                           acc_basis="CSS clusters",
                                           paper_acc=P["gcd_baseline_acc"] if cl["size_min"] == 0 else P["css_kmeans_acc"],
                                           fidelity=FID(extra_fid), note="clustering only (no names): sACC not defined"),
                        "seed": cl["seed"], "size_min": cl["size_min"], "sACC_all": None, "sACC_old": None,
                        "sACC_new": None, "sACC_class_avg": None, "ACC_namegroups_all": None,
                        "ACC_namegroups_old": None, "ACC_namegroups_new": None})
        if cl["size_min"] == 0:
            continue
        for kf in known_filters:
            res = scd_ptsup(cl, kf)
            names = np.array(res["names"], dtype=object)[res["labels"]]
            RESULTS.append({**scdcub.score_row(block, f"{label}: SCD semantic naming ({role})", "ptsup",
                                               "wikibird 10,904", tag, names, res["labels"], ev,
                                               acc_basis="final name groups",
                                               paper_sacc=paper_sacc, paper_acc=paper_acc,
                                               fidelity=FID(extra_fid),
                                               note=f"stop={res['stop_reason']} after {res['n_iterations']} iterations"),
                            "seed": cl["seed"], "size_min": cl["size_min"], "known_filter": kf})
            out[(role, cl["size_min"], cl["seed"], kf)] = res
    return out


@stage("reproduction", needs=["zero_shot", "split"])
def _():
    runs = css_runs(S["gcd_all"], "authors_gcd_cub_all")
    S["css_runs"] = runs
    S["scd_runs"] = record_scd("1 reproduction", "GCD features", runs, ["official", "fixed"], P["ours_sacc"],
                               P["ours_acc"])
    it_rows = []
    for (role, sm, seed, kf), res in S["scd_runs"].items():
        for it in res["iterations"]:
            it_rows.append({"run": "reproduction", "role": role, "size_min": sm, "seed": seed, "known_filter": kf,
                            "iteration": it["iteration"], "pool_size": it["pool_size"],
                            "n_selected": it["n_selected"], "n_nonempty_after": it["n_nonempty_after"],
                            "images_reassigned": int((it["labels_before"] != it["labels_after"]).sum())
                            if it["iteration"] > 1 else None, "repairs": json.dumps(it["repairs"])})
    pd.DataFrame(it_rows).to_csv(OUT / "tables" / "reproduction_iterations.csv", index=False)
    df = pd.DataFrame([r for r in RESULTS if r["block"] == "1 reproduction"])
    show(df[["method", "clusters", "known_filter", "sACC_all", "sACC_old", "sACC_new", "ACC_all", "ACC_old",
             "ACC_new", "paper_sACC", "paper_ACC", "note"]], 40)
    return {"n_css_runs": len(runs), "n_scd_runs": len(S["scd_runs"])}


@stage("reproduction_te", needs=["reproduction"])
def _():
    if not C["RUN_TEXTUAL_ENHANCEMENT"]:
        raise SkipStage("RUN_TEXTUAL_ENHANCEMENT = False (off by default)")
    a = S["assets"]["te_features"]
    if a["status"] == "missing":
        raise SkipStage(a["expected"])
    te = torch.load(a["path"], map_location="cpu", weights_only=False)        # CRC-checked authors' file
    t = np.asarray(te["targets"]).astype(int)
    if not np.array_equal(t, S["rows"].src.values) or not np.array_equal(np.asarray(te["mask_lab"], bool),
                                                                         S["rows"].mask_lab.values):
        raise RuntimeError("img2text_gcd_cub_all.pt rows differ from gcd_cub_all.pt rows")
    F = np.asarray(te["all_feats"], np.float32)
    same = float(np.abs(F[:, :768] - np.asarray(S["authors_all"], np.float32)).max())
    scdcub.log(f"TE features {F.shape}: first 768 dims = GCD features (max |diff| {same:.2e}); 512 text dims appended")
    runs = css_runs(F[S["sel"]], "authors_img2text_gcd_cub_all")
    runs = [r for r in runs if r["role"] == "primary"]
    record_scd("1 reproduction (TE)", "TE features (authors' img2text)", runs, [C["KNOWN_FILTER"]],
               P["ours_te_sacc"], P["ours_te_acc"], extra_fid="TE variant used by the authors is undocumented; "
               "their released img2text features are used as is")
    return {"n_runs": len(runs), "first_768_dims_equal_gcd": same == 0.0}
'''

COMPARE = r'''
# ============================================================================ Part 2: SCD vs Experiment 1's grounding on the same images and clusters
@stage("e1_join", needs=["split", "e1_inputs"])
def _():
    j, chk = scdcub.load_e1_clusters(S["e1"], S["run"])
    ev_ids = S["sample_ids_u"]
    gcd_eval = json.loads((S["e1"]["clustering"] / "gcd_eval.json").read_text())
    ju = j[~j.mask_lab.values]
    acc = scdcub.hungarian_acc(ju.src.values, ju.cluster_id.values, ju.mask_cls.values)
    chk["acc_recomputed_on_e1_clusters"] = acc
    chk["e1_saved_v2_all"] = gcd_eval.get("v2_all")
    if not SMOKE:
        chk["acc_equal_saved"] = abs(acc["all"] - gcd_eval["v2_all"]) < 1e-9
        chk["passed"] = chk["passed"] and chk["acc_equal_saved"]
    print(json.dumps(chk, indent=1, default=str))
    scdcub.write_json(OUT / "e1_join_checks.json", chk)
    if not chk["passed"]:
        raise RuntimeError("Experiment 1 artifacts do not join cleanly by image id (see e1_join_checks.json)")
    assert ju.sample_id.tolist() == ev_ids
    S["e1_join"] = j
    S["e1_labels_u"] = ju.cluster_id.values.astype(int)
    S["e1_cluster_ids"] = sorted(j.cluster_id.astype(int).unique().tolist())
    # anchor clusters and their permitted (labelled) class names
    lab = j[j.mask_lab.values]
    per = lab.groupby("cluster_id").src.nunique()
    if (per > 1).any():
        raise RuntimeError("an Experiment 1 anchor cluster holds anchors of several classes")
    S["e1_anchor_names"] = {int(c): S["target"][int(s)] for c, s in lab.groupby("cluster_id").src.first().items()}
    return {k: chk[k] for k in ("n_rows_requested", "n_missing_in_e1", "membership_mismatch", "path_mismatch",
                                "anchors_in_own_class_cluster", "n_clusters")}


@stage("comparison", needs=["e1_join", "image_topk"])
def _():
    if not C["RUN_COMPARISON"]:
        raise SkipStage("RUN_COMPARISON = False")
    ev, vocab = S["eval_u"], S["vocab"]
    labels_u = S["e1_labels_u"]
    S["comparison"] = {}
    moves, fixed_tables, group_tables, examples, changes = [], [], [], [], []
    for mode in ("ptsup", "open"):
        comp = scdcub.compare_methods(S["X_u"], S["W"], vocab, S["topk_u"], labels_u,
                                      ncfg(known_filter=C["KNOWN_FILTER"]), mode=mode,
                                      anchor_names=S["e1_anchor_names"] if mode == "ptsup" else None,
                                      n_cluster=len(S["e1_cluster_ids"]), cluster_ids=S["e1_cluster_ids"])
        S["comparison"][mode] = comp
        for key, m in comp["methods"].items():
            basis = "Experiment 1 clusters (fixed)" if m["fixed_memberships"] else "final name groups"
            RESULTS.append({**scdcub.score_row("2 comparison", key, mode, "wikibird 10,904",
                                               f"Experiment 1 GCD seed{C['E1_TRAIN_SEED']} {C['E1_K_MODE']}_c{C['E1_CLUSTER_SEED']}",
                                               m["pred_names"], m["groups"], ev, acc_basis=basis, fidelity=FID(),
                                               note=(f"stop={m['detail']['stop_reason']} after "
                                                     f"{m['detail']['n_iterations']} iterations"
                                                     if key.startswith("C_") else "")),
                            "known_filter": C["KNOWN_FILTER"] if mode == "ptsup" else None})
        for mv in comp["methods"]["C_scd_refine"]["detail"]["moves"]:
            moves.append({"mode": mode, **mv})
        fixed_tables.append(scdcub.fixed_cluster_table(labels_u, comp, ev, vocab, S["cub_display"]))
        mc = comp["methods"]["C_scd_refine"]
        votes = scdcub.method_votes(S["topk_u"], mc["groups"], C["TOPK_VOTE"])
        gt = scdcub.cluster_table("C_scd_refine", mc["groups"], mc["cluster_names"], ev, vocab, S["cub_display"],
                                  votes=votes)
        gt.insert(0, "mode", mode)
        group_tables.append(gt)
        for key in ("A_mean_similarity", "B3_scd_unique", "C_scd_refine"):
            m = comp["methods"][key]
            ex = scdcub.example_rows(key, ev, m["pred_names"], m["groups"], S["X_u"], S["W"], vocab,
                                     S["topk_u"], S["topv_u"], C["N_EXAMPLES"])
            ex.insert(0, "mode", mode)
            examples.append(ex)
        ch = scdcub.refinement_changes(ev, comp["methods"]["B3_scd_unique"]["pred_names"], mc["pred_names"],
                                       labels_u, mc["groups"])
        ch.insert(0, "mode", mode)
        changes.append(ch)
    S["moves"] = pd.DataFrame(moves)
    S["fixed_tables"] = pd.concat(fixed_tables, ignore_index=True)
    S["group_tables"] = pd.concat(group_tables, ignore_index=True)
    S["examples"] = pd.concat(examples, ignore_index=True)
    S["changes"] = pd.concat(changes, ignore_index=True)
    S["coherent_wrong"] = scdcub.coherent_wrong_long(S["fixed_tables"])
    df = pd.DataFrame([r for r in RESULTS if r["block"] == "2 comparison"])
    show(df[["mode", "method", "sACC_all", "sACC_old", "sACC_new", "ACC_all", "ACC_namegroups_all", "note"]], 20)
    show(S["moves"])
    summ = S["changes"].groupby("mode").agg(changed=("sample_id", "size"), became_correct=(
        "correct_after", lambda s: int((s & ~S["changes"].loc[s.index, "correct_before"]).sum())),
        became_wrong=("correct_before", lambda s: int((s & ~S["changes"].loc[s.index, "correct_after"]).sum())))
    show(summ)
    return {mode: {k: int(v) for k, v in r.items()} for mode, r in summ.iterrows()}
'''

CLOSED = r'''
# ============================================================================ closed-vocabulary reference: Experiment 1 with the 200 true names
@stage("closed_vocab_reference", needs=["e1_join"])
def _():
    """Experiment 1's own rule and inputs: open_clip ViT-B-16-quickgelu fp32 image embeddings, Experiment 1's
    ensemble-80 text embeddings of the 200 true class names, mean similarity per cluster over its unlabelled
    members. Reported in its own table: a closed 200-name vocabulary is not comparable with the 10,904-name one."""
    if not C["RUN_CLOSED_VOCAB_REFERENCE"]:
        raise SkipStage("RUN_CLOSED_VOCAB_REFERENCE = False")
    g = S["e1"]["grounding_vitb16"]
    if g is None:
        raise SkipStage("Experiment 1 grounding/seed*_*/vitb16_* folder not attached")
    te = np.load(g / "text_embeddings_ensemble80.npz", allow_pickle=False)
    T, class_ids = te["per_class"].astype(np.float32), te["class_ids"].astype(int)
    ident = {"impl": "open_clip", "arch": "ViT-B-16-quickgelu", "pretrained": "openai", "dtype": "float32",
             "preprocess": {"resize": 224}}
    u_rows = S["run"][S["u"]]
    sids = u_rows.sample_id.tolist()
    X, why = scdcub.e1_cached_embeddings(S["e1"].get("clip_vitb16"), sids)
    if X is None:
        import open_clip

        model, _, pre = open_clip.create_model_and_transforms("ViT-B-16-quickgelu", pretrained="openai",
                                                              precision="fp32")
        model = model.to(DEVICE).eval()
        e1_ident = json.loads((Path(S["e1"]["clip_vitb16"]) / "index.json").read_text())["identity"] \
            if S["e1"].get("clip_vitb16") else None
        paths = [Path(S["cub_root"]) / p for p in u_rows.rel_path]
        X, info = scdcub.cached_features(CACHE / "clip_e1_identity", e1_ident or ident, sids, lambda:
                                         scdcub.image_features(model, pre, paths, DEVICE, C["BATCH_SIZE"],
                                                               C["NUM_WORKERS"], kind="clip"))
        why = {"computed": True, **info, "e1_cache": why}
        del model
    labels = S["e1_labels_u"]
    clusters = sorted(set(labels.tolist()))
    A = np.stack([X[labels == c].mean(0) @ T.T for c in clusters])
    pred_cls = {c: int(class_ids[np.argmax(A[i])]) for i, c in enumerate(clusters)}
    cls_df = pd.read_csv(S["e1"]["classes"])
    src_of = dict(zip(cls_df.class_id.astype(int), cls_df.source_index.astype(int)))
    pred_src = np.array([src_of[pred_cls[c]] for c in labels])
    ev = S["eval_u"]
    pred_names = np.array([S["cub_display"][s] for s in pred_src], dtype=object)
    true_names = ev.src.map(S["cub_display"]).values
    ok = pred_names == true_names
    rec = {"sACC_all": 100 * ok.mean(), "sACC_old": 100 * ok[ev.old.values].mean(),
           "sACC_new": 100 * ok[~ev.old.values].mean(), "embeddings": why}
    saved = json.loads((g / "complete_vocabulary_accuracy.json").read_text())["forced_top1"]
    rec["e1_saved_forced_top1"] = 100 * saved["image_weighted"]
    if not SMOKE:
        agg = np.load(g / "discovery_aggregates_ensemble80.npz", allow_pickle=False)
        order = [list(agg["cluster_ids"]).index(c) for c in clusters]
        rec["max_abs_diff_vs_saved_A"] = float(np.nanmax(np.abs(agg["A"][order] - A)))
        saved_pred = {c: int(agg["class_ids"][np.nanargmax(agg["A"][o])]) for c, o in zip(clusters, order)}
        rec["clusters_with_other_name_than_saved"] = int(sum(saved_pred[c] != pred_cls[c] for c in clusters))
        # recomputed embeddings may differ from the saved ones in the last digits: equal names are required up to
        # near-ties, i.e. tiny aggregate differences and at most a negligible change of sACC
        rec["matches_saved_result"] = (rec["max_abs_diff_vs_saved_A"] < 1e-3
                                       and abs(rec["sACC_all"] - rec["e1_saved_forced_top1"]) < 0.1)
    S["closed_ref"] = rec
    S["pred_closed"] = pred_names
    acc = scdcub.hungarian_acc(ev.src.values, labels, ev.old.values)
    tab = pd.DataFrame([{"block": "closed-vocabulary reference (separate)", "method": "Experiment 1: mean similarity, "
                         "200 true CUB names", "vocabulary": "200 CUB class names (closed)",
                         "sACC_all": rec["sACC_all"], "sACC_old": rec["sACC_old"], "sACC_new": rec["sACC_new"],
                         "ACC_all": 100 * acc["all"], "ACC_old": 100 * acc["old"], "ACC_new": 100 * acc["new"],
                         "e1_saved_sACC": rec["e1_saved_forced_top1"], "fidelity": FID()}])
    tab.to_csv(OUT / "tables" / "closed_vocabulary_reference.csv", index=False)
    show(tab)
    print(json.dumps({k: v for k, v in rec.items() if k != "embeddings"}, indent=1, default=str))
    if not SMOKE and not rec["matches_saved_result"]:
        raise RuntimeError("closed-vocabulary reference does not reproduce Experiment 1's saved result")
    return {k: v for k, v in rec.items() if k != "embeddings"}
'''

EXPORT = r'''
# ============================================================================ exports
@stage("exports", needs=["split"])
def _():
    T = OUT / "tables"
    written = []
    if RESULTS:
        summary = pd.DataFrame(RESULTS).reindex(columns=scdcub.TABLE_COLUMNS)
        summary.to_csv(T / "summary.csv", index=False)
        written.append("tables/summary.csv")
        P = scdcub.PAPER_TABLE2_CUB
        rep = summary[summary.block.str.startswith("1 reproduction")]
        kf = rep.known_filter.isna() | (rep.known_filter == C["KNOWN_FILTER"])
        spec = [("zero-shot transfer (UB)", "sACC_all", "zero_shot_ub_sacc", rep.method.str.contains(r"\(UB\)")),
                ("zero-shot transfer (UB)", "ACC_all", "zero_shot_ub_acc", rep.method.str.contains(r"\(UB\)")),
                ("zero-shot transfer (baseline)", "sACC_all", "zero_shot_baseline_sacc",
                 rep.method.str.contains(r"\(baseline\)")),
                ("GCD baseline = SS-k-means, no size limits", "ACC_all", "gcd_baseline_acc",
                 rep.method.str.contains("no size limits")),
                ("Ours (CSS-k-means), primary size_min", "ACC_all", "css_kmeans_acc",
                 (rep.block == "1 reproduction") & rep.method.str.contains(r"CSS-k-means clusters \(primary\)")),
                ("Ours (semantic naming), primary", "sACC_all", "ours_sacc",
                 (rep.block == "1 reproduction") & rep.method.str.contains(r"SCD semantic naming \(primary\)") & kf),
                ("Ours (semantic naming), primary", "ACC_all", "ours_acc",
                 (rep.block == "1 reproduction") & rep.method.str.contains(r"SCD semantic naming \(primary\)") & kf),
                ("Ours w/ TE, primary", "sACC_all", "ours_te_sacc",
                 (rep.block == "1 reproduction (TE)") & rep.method.str.contains("SCD semantic naming")),
                ("Ours w/ TE, primary", "ACC_all", "ours_te_acc",
                 (rep.block == "1 reproduction (TE)") & rep.method.str.contains("SCD semantic naming"))]
        vs = []
        for row, metric, key, sel in spec:
            v = rep.loc[sel, metric].astype(float)
            if len(v):
                vs.append({"paper_row": row, "metric": "sACC (exact name)" if metric.startswith("s") else
                           "ACC (Hungarian)", "paper": P[key], "ours_mean": v.mean(), "ours_std": v.std(ddof=0),
                           "n_runs": len(v), "difference": v.mean() - P[key]})
        if vs:
            vs = pd.DataFrame(vs)
            vs["setting"] = f"size_min={C['CSS_SIZE_MIN']}, known_filter={C['KNOWN_FILTER']}, seeds={C['CSS_SEEDS']}"
            vs.to_csv(T / "reproduction_vs_paper.csv", index=False)
            written.append("tables/reproduction_vs_paper.csv")
            show(vs)
        with open(T / "summary.md", "w") as f:
            f.write(scdcub.markdown_table(summary.drop(columns=["fidelity"])))
        written.append("tables/summary.md")
    if "eval_u" in S:
        pi = S["eval_u"].copy()
        for key in ("pred_zero_shot", "pred_upper_bound", "pred_closed"):
            if key in S:
                pi[key[5:]] = S[key]
        for (role, sm, seed, kf), res in S.get("scd_runs", {}).items():
            if role == "primary" and seed == C["CSS_SEEDS"][0] and kf == C["KNOWN_FILTER"]:
                pi["scd_repro_group"] = res["labels"]
                pi["scd_repro_name"] = np.array(res["names"], dtype=object)[res["labels"]]
        if "e1_labels_u" in S:
            pi["e1_cluster"] = S["e1_labels_u"]
        for mode, comp in S.get("comparison", {}).items():
            for key, m in comp["methods"].items():
                pi[f"{mode}:{key}:name"] = m["pred_names"]
                if not m["fixed_memberships"]:
                    pi[f"{mode}:{key}:group"] = m["groups"]
        top = S.get("topk_u")
        if top is not None:
            pi["image_top5"] = ["; ".join(f"{S['vocab'].names[v]}:{s / 100:.4f}" for v, s in zip(a, b))
                                for a, b in zip(top, S["topv_u"])]
        pi.to_csv(T / "per_image_predictions.csv.gz", index=False)
        written.append("tables/per_image_predictions.csv.gz")
    if "comparison" in S:
        ev, dl = S["eval_u"], []
        for mode, comp in S["comparison"].items():
            keys = list(comp["methods"])
            for a_, b_ in zip(keys[:-1], keys[1:]):
                pa, pb = comp["methods"][a_]["pred_names"], comp["methods"][b_]["pred_names"]
                oka, okb = pa == ev.target.values, pb == ev.target.values
                row = {"mode": mode, "from": a_, "to": b_, "images_name_changed": int((pa != pb).sum()),
                       "became_correct": int((~oka & okb).sum()), "became_wrong": int((oka & ~okb).sum())}
                for part, m in (("all", np.ones(len(ev), bool)), ("old", ev.old.values), ("new", ~ev.old.values)):
                    row[f"delta_sACC_{part}"] = 100 * (okb[m].mean() - oka[m].mean())
                dl.append(row)
        S["deltas"] = pd.DataFrame(dl)
        show(S["deltas"])
    for key, fname in (("deltas", "comparison_deltas_A_B_C.csv"), ("fixed_tables", "per_cluster_fixed_e1_clusters.csv"),
                       ("group_tables", "per_group_after_refinement.csv"),
                       ("moves", "moves_per_iteration.csv"), ("examples", "examples_correct_incorrect.csv"),
                       ("coherent_wrong", "coherent_clusters_wrong_name.csv"),
                       ("changes", "refinement_changed_images.csv")):
        if key in S:
            S[key].to_csv(T / fname, index=False)
            written.append(f"tables/{fname}")
    if "css_runs" in S and "eval_u" in S:
        rows = []
        for cl in S["css_runs"]:
            ct = scdcub.cluster_table(f"CSS size_min={cl['size_min']} seed={cl['seed']}", cl["labels_unlabelled"],
                                      {}, S["eval_u"], S["vocab"], S["cub_display"])
            rows.append(ct.drop(columns=["pred_name", "n_correct_images", "name_matches_majority"]))
        pd.concat(rows).to_csv(T / "per_cluster_css_kmeans.csv", index=False)
        written.append("tables/per_cluster_css_kmeans.csv")
    for (role, sm, seed, kf), res in S.get("scd_runs", {}).items():
        if role == "primary" and seed == C["CSS_SEEDS"][0] and kf == C["KNOWN_FILTER"]:
            votes = scdcub.method_votes(S["topk_u"], res["labels"], C["TOPK_VOTE"])
            ct = scdcub.cluster_table("SCD reproduction", res["labels"], dict(enumerate(res["names"])),
                                      S["eval_u"], S["vocab"], S["cub_display"], votes=votes)
            ct.to_csv(T / "per_group_scd_reproduction.csv", index=False)
            written.append("tables/per_group_scd_reproduction.csv")
    scdcub.write_json(OUT / "outputs_index.json", {"written": written, "caches": sorted(
        str(p.relative_to(CACHE.parent)) for p in CACHE.rglob("*.npz"))})
    print("\n".join(written))
    return {"n_files": len(written)}
'''

FINAL = r'''
# ============================================================================ final status: what ran, what did not
st = pd.DataFrame([{"stage": k, "status": v["status"], "seconds": v.get("seconds"),
                    "detail": (json.dumps(v.get("detail"), default=str)[:160] if v["status"] == "ok"
                               else str(v.get("detail"))[:300])} for k, v in STATUS.items()])
st.to_csv(OUT / "tables" / "stage_status.csv", index=False)
show(st, 40)
print(f"\nMODE={C['MODE']} | total {time.time() - T0:.0f} s | outputs in {OUT}")
if SMOKE:
    print("SMOKE MODE: these numbers check the software on 20 classes and are NOT results. Set MODE='full'.")
not_ok = st[st.status != "ok"]
if len(not_ok):
    print("\nStages that did not run to completion:")
    for _, r in not_ok.iterrows():
        print(f"  - {r.stage}: {r.status}: {r.detail}")
scdcub.log(f"=== done: {dict(st.status.value_counts())}")
'''


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def notebook() -> dict:
    cells = [
        md(GUIDE),
        code(CONFIG),
        md("## Setup\nWrites the embedded code (SCD re-implementation + `scdcub.py`) to the output folder, installs "
           "what is missing, and defines the stage runner (`ok` / `skipped` / `failed`, recorded in `status.json`)."),
        code(f"CODE_BUNDLE = {code_bundle()!r}\nWIKIBIRD_NAMES = {names_blob()!r}"),
        code(SETUP),
        md("## Inputs\nCUB, the authors' assets (size + CRC32 checked; downloaded only if missing and allowed) and "
           "Experiment 1's run. A missing file is reported with its exact expected name."),
        code(INPUTS),
        md("## Upstream code\nClone at the pinned commit, check file hashes, and locate the settings this notebook "
           "relies on in `main_ptsup.py` and its helpers (line numbers recorded)."),
        code(UPSTREAM),
        md("## Split, evaluation ids and the authors' rows\nGCD's SSB split and labelled subsample rebuilt from "
           "CUB metadata; checked against the authors' `gcd_cub_all.pt` (class sequence, masks), Experiment 1's "
           "partition (sets of ids) and, with `cub_model_best.pt`, image by image."),
        code(SPLIT),
        md("## CLIP backbone"),
        code(CLIPMODEL),
        md("## Bird vocabulary\nNames ↔ the authors' 10,904 weight columns (exact 80-template check), CUB coverage "
           "under the authors' normalisation, and the official name-to-class mapping for missing names."),
        code(VOCAB),
        md("## CLIP image features and per-image names"),
        code(FEATURES),
        md("## Part 1: reproduction (Table 2, CUB, partially supervised)\nZero-shot baseline and upper bound; "
           "CSS-k-means on the authors' GCD features; SCD naming + refinement exactly as upstream (`official` "
           "known-name filter) and with the corrected filter (`fixed`). Optional TE."),
        code(REPRO),
        md("## Part 2: comparison on Experiment 1's images and clusters\nA (mean similarity) · B1/B2/B3 (SCD "
           "voting, fixed memberships) · C (full SCD refinement). `ptsup`: anchor clusters keep their known names; "
           "`open`: no names from anchors (Experiment 1's protocol)."),
        code(COMPARE),
        md("## Closed-vocabulary reference (separate)\nExperiment 1 with the 200 true CUB names; not comparable "
           "with the broad-vocabulary rows."),
        code(CLOSED),
        md("## Exports\n`summary.csv` (sACC and Hungarian ACC as separate columns, Old/New), "
           "`reproduction_vs_paper.csv`, `per_image_predictions.csv.gz`, per-cluster tables, examples, coherent "
           "clusters with a wrong name, images moved by refinement, config, upstream record, logs, caches."),
        code(EXPORT),
        md("## Status"),
        code(FINAL),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    nb = notebook()
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB, {len(nb['cells'])} cells)")
