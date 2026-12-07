"""Experiment 2 on CUB-200-2011: reproduce SCD's partially supervised CUB result (paper Table 2) and compare SCD with
Experiment 1's mean-similarity grounding on the same images.

Used by `kaggle/Experiment2_SCD_CUB.ipynb` (the notebook writes this file and `../SCD/scd/` next to it) and by the
tests. Index spaces: `src` = original CUB class index (0..199, `classes.txt` order, the space of the authors' files
and of SCD's CUB loader); `class_id` = Experiment 1's SSB-ordered class id; `v` = vocabulary column; `c` = cluster.

Label permissions (enforced by construction): naming and refinement read only image features, text weights, cluster
memberships and, in the partially supervised protocol, the labelled anchors (their images and class names). Every
function that reads evaluation labels is in the "evaluation" section and is called only after naming has finished.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
import zlib
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

UPSTREAM_REPO = "https://github.com/Visual-AI/SCD.git"
UPSTREAM_COMMIT = "2ce64f78b2fef35af9c397e45efb125bafc6abe2"
# sha256 of the files this notebook relies on, at UPSTREAM_COMMIT (lets an attached copy without .git be checked)
UPSTREAM_FILE_SHA256 = {
    "main_ptsup.py": "f11e2e7df0316743850d27c25aca262d716deeaf19726cb093031df1cfc2d4ee",
    "local_utils/clip_lang_util.py": "f0824d1e9e11bcc9e5b7ce5c047d986976eb43f221a3fb59fb3d9509261365f9",
    "local_utils/sskm_constrained.py": "d0fd82b007c2fe4dba29fc9b7feab3b9026a36722474f91ee55d2b4148cea47f",
    "gcd/data/cub.py": "f64ac8c50b829a4d14f51183224701c61cd5c9afaeeee6235bd7dd29e54270d7",
    "gcd/data/data_utils.py": "f80001a780dc80999f2828b7f9751dd8ef770b23cf828176de4cfdd979a54902",
    "gcd/data/get_datasets.py": "cb6a1e42bf454f32e525d25fde5432da8f97f66bf4c66cdfb7de17ddd74b1e0b",
    "gcd/data/ssb_splits/cub_osr_splits.pkl": "48bdcaa05603d932037738d3df776ab500945e9b7aeff85f4668305bf71bd1e7",
    "gcd/project_utils/cluster_and_log_utils.py": "87cc08581283aab0be6c80a127803f39d5898ffe841048bbfce39b0bd7503a95",
}
# The authors embedded each bird name as `name.lower().replace('-', '_')` (80 templates, CLIP ViT-B/16): this text
# reproduces the stored columns (cosine >= 0.999); the raw Wikipedia spelling with '-' does not (cosine ~0.94-0.98).
def embed_text(name: str) -> str:
    return name.lower().replace("-", "_")


# Paper (arXiv:2304.02364v2) Table 2, partially supervised, CUB column; Table 1 values are not used here.
PAPER_TABLE2_CUB = {
    "zero_shot_ub_sacc": 54.1, "zero_shot_baseline_sacc": 20.2, "ours_sacc": 28.2, "ours_te_sacc": 35.3,
    "zero_shot_ub_acc": 55.8, "gcd_baseline_acc": 54.0, "css_kmeans_acc": 52.9, "ours_acc": 46.8, "ours_te_acc": 42.5,
}

# The authors' assets (Google Drive zips listed in the upstream README). Sizes and CRC32 values were read from the
# zips' central directories by HTTP range requests on 2026-12-04; sha256 of the extracted member where known.
DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id={}"
ASSETS = {
    "wikibird_weights": {
        "filename": "zeroshot_weights_all_wikibird_vit_b_16.pt", "bytes": 11166443, "crc32": "ba3d53c3",
        "sha256": "e5b473327738d6144443a3acaafce16035a01056480c43ef40242faf6e2c6ad1",
        "zip_id": "1ZpMNSJdKakYi5RIQwtpoxesAwagv5wci", "zip_bytes": 151216331,
        "member": "zeroshot_weights/zeroshot_weights_all_wikibird_vit_b_16.pt", "required": True,
        "what": "the authors' 80-template CLIP ViT-B/16 text weights of the bird vocabulary (fp16 [512, 10904])",
        "attach": "the authors' zeroshot_weights.zip (or just this file) as a Kaggle dataset"},
    "gcd_features": {
        "filename": "gcd_cub_all.pt", "bytes": 27627311, "crc32": "53291d9d",
        "sha256": "f6c9ce2c028e2c9bc476205bcad1cd58bb2ebd225140daa38519188f8ccdd657",
        "zip_id": "1ZLFK3US7ZrF7Rs3TpZQ9IyI-7IThfips", "zip_bytes": 9037041820,
        "member": "extracted_features/gcd_cub_all.pt", "required": True,
        "what": "the authors' GCD ViT-B/16 features of the CUB training images (dict: all_feats [5994, 768], "
                "mask_lab, mask_cls, targets)",
        "attach": "this one file from the authors' extracted_features.zip (9 GB; only this member is needed)"},
    "gcd_checkpoint": {
        "filename": "cub_model_best.pt", "bytes": 343247509, "crc32": "421957d7",
        "sha256": "dc481963e4d888f3bb0243684ba4819e78b4eae80cbbdbdad3226e7fdcf6befb",
        "zip_id": "1BU9eqfriF0tRKfeYfn88yOoW9P-GUqR7", "zip_bytes": 1916396688,
        "member": "GCD_pretrained_weights_VIT16/cub_model_best.pt", "required": False,
        "what": "the authors' CUB GCD backbone (DINO ViT-B/16 state dict); used only to verify that rows of "
                "gcd_cub_all.pt are the images we think they are",
        "attach": "this one file from the authors' GCD_pretrained_weights_VIT16.zip"},
    "te_features": {
        "filename": "img2text_gcd_cub_all.pt", "bytes": 44479343, "crc32": "c7744123",
        "sha256": "a71b9494e0bc54feb16a2936b9fce4a6bfcb79c44bf91543565a462350fd1b71",
        "zip_id": "1ZLFK3US7ZrF7Rs3TpZQ9IyI-7IThfips", "zip_bytes": 9037041820,
        "member": "extracted_features/img2text_gcd_cub_all.pt", "required": False,
        "what": "the authors' textual-enhancement (CC12M retrieval) features for CUB with GCD; optional switch",
        "attach": "this one file from the authors' extracted_features.zip"},
}

TABLE_COLUMNS = ["block", "method", "mode", "vocabulary", "clusters", "seed", "size_min", "known_filter",
                 "sACC_all", "sACC_old", "sACC_new", "sACC_class_avg", "ACC_all", "ACC_old", "ACC_new", "ACC_basis",
                 "ACC_namegroups_all", "ACC_namegroups_old", "ACC_namegroups_new", "n_images", "paper_sACC",
                 "paper_ACC", "fidelity", "note"]


# ============================================================================= small utilities
LOG_FILE: Path | None = None


def set_log_file(path):
    global LOG_FILE
    LOG_FILE = Path(path)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if LOG_FILE is not None:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def crc32_file(path) -> str:
    c = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            c = zlib.crc32(chunk, c)
    return format(c & 0xFFFFFFFF, "08x")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default, ensure_ascii=False))
    tmp.replace(path)


def _json_default(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def stable_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=_json_default).encode()).hexdigest()[:12]


def internet_available(url: str = "https://github.com", timeout: float = 5.0) -> bool:
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers={"User-Agent": "e2-scd-cub"}),
                               timeout=timeout)
        return True
    except Exception:
        return False


# ============================================================================= input discovery and assets
def find_files(root, filename: str, max_depth: int = 7) -> list[Path]:
    """Files called `filename` under `root` (depth-limited walk, sorted, symlinks not followed)."""
    root = Path(root)
    out = []
    if not root.exists():
        return out
    base = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).parts) - base
        if depth >= max_depth:
            dirnames[:] = []
        dirnames.sort()
        if filename in filenames:
            out.append(Path(dirpath) / filename)
    return sorted(out)


def locate_cub(input_root, override=None) -> Path:
    """The folder holding images.txt, classes.txt, image_class_labels.txt, train_test_split.txt and images/."""
    cands = [Path(override)] if override else [p.parent for p in find_files(input_root, "images.txt")]
    need = ("classes.txt", "image_class_labels.txt", "train_test_split.txt")
    for c in cands:
        if all((c / n).exists() for n in need) and (c / "images").is_dir():
            return c
    raise FileNotFoundError(
        f"CUB-200-2011 not found under {input_root}: attach a dataset that contains CUB_200_2011/ with images.txt, "
        "classes.txt, image_class_labels.txt, train_test_split.txt and images/<class folder>/<file>.jpg "
        "(the official CUB_200_2011.tgz layout).")


def locate_e1(input_root, override=None) -> Path:
    """Experiment 1's CUB run root: the folder with data/manifest.csv, gcd/ and grounding/ (local name
    experiments/cub, Kaggle output e1_runs/cub)."""
    cands = [Path(override)] if override else [p.parent.parent for p in find_files(input_root, "manifest.csv", 8)]
    for c in cands:
        meta = c / "data" / "manifest_meta.json"
        if (c / "gcd").is_dir() and (c / "grounding").is_dir() and meta.exists():
            if json.loads(meta.read_text()).get("dataset") == "cub":
                return c
    raise FileNotFoundError(
        f"Experiment 1 CUB artifacts not found under {input_root}: attach the Experiment 1 CUB output that contains "
        "cub/data/manifest.csv, cub/data/classes.csv, cub/gcd/seed<train>_<hash>/clustering/known_c<seed>_<hash>/"
        "assignments.csv and cub/grounding/seed<train>_known_c<seed>/vitb16_<hash>/.")


def e1_paths(e1_root, train_seed: int = 0, cluster_seed: int = 0, k_mode: str = "known") -> dict:
    e1_root = Path(e1_root)
    gcd = sorted(e1_root.glob(f"gcd/seed{train_seed}_*"))
    if not gcd:
        raise FileNotFoundError(f"no gcd/seed{train_seed}_* in {e1_root}")
    clus = sorted(gcd[0].glob(f"clustering/{k_mode}_c{cluster_seed}_*"))
    if not clus or not (clus[0] / "assignments.csv").exists():
        raise FileNotFoundError(f"no clustering/{k_mode}_c{cluster_seed}_*/assignments.csv in {gcd[0]}")
    groot = e1_root / "grounding" / f"seed{train_seed}_{k_mode}_c{cluster_seed}"
    g16 = sorted(groot.glob("vitb16_*"))
    return {"root": e1_root, "manifest": e1_root / "data" / "manifest.csv", "classes": e1_root / "data" / "classes.csv",
            "gcd_run": gcd[0], "clustering": clus[0], "grounding_vitb16": g16[0] if g16 else None,
            "clip_vitb16": (sorted(e1_root.glob("clip/vitb16_*")) or [None])[0]}


def _range_get(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "e2-scd-cub"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def remote_zip_member(asset: dict, dest: Path) -> dict:
    """Extract one member of a remote zip with HTTP range requests (no full download); CRC32 and size checked."""
    url = DRIVE.format(asset["zip_id"])
    size = asset["zip_bytes"]
    tail = _range_get(url, max(0, size - 200_000), size - 1)
    i = tail.rfind(b"PK\x05\x06")
    n, cd_size, cd_off = struct.unpack("<HII", tail[i + 10:i + 20])
    if cd_off == 0xFFFFFFFF or n == 0xFFFF:
        j = tail.rfind(b"PK\x06\x06")
        n, cd_size, cd_off = struct.unpack("<QQQ", tail[j + 32:j + 56])
    cd = _range_get(url, cd_off, cd_off + cd_size - 1)
    p, found = 0, None
    while cd[p:p + 4] == b"PK\x01\x02":
        method, = struct.unpack("<H", cd[p + 10:p + 12])
        crc, csize, usize = struct.unpack("<III", cd[p + 16:p + 28])
        fl, el, cl = struct.unpack("<HHH", cd[p + 28:p + 34])
        off, = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + fl].decode()
        extra = cd[p + 46 + fl:p + 46 + fl + el]
        q = 0
        while q + 4 <= len(extra):
            hid, hl = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                vals = list(struct.unpack("<" + "Q" * (hl // 8), extra[q + 4:q + 4 + hl]))
                if usize == 0xFFFFFFFF:
                    usize = vals.pop(0)
                if csize == 0xFFFFFFFF:
                    csize = vals.pop(0)
                if off == 0xFFFFFFFF:
                    off = vals.pop(0)
            q += 4 + hl
        if name == asset["member"]:
            found = (method, csize, usize, crc, off)
        p += 46 + fl + el + cl
    if found is None:
        raise FileNotFoundError(f"{asset['member']} not in the remote zip")
    method, csize, usize, crc, off = found
    head = _range_get(url, off, off + 29)
    fl, el = struct.unpack("<HH", head[26:30])
    start = off + 30 + fl + el
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    dec = zlib.decompressobj(-15) if method == 8 else None
    run_crc = 0
    with open(tmp, "wb") as f:
        for s in range(start, start + csize, 64 << 20):
            data = _range_get(url, s, min(start + csize, s + (64 << 20)) - 1)
            data = dec.decompress(data) if dec else data
            run_crc = zlib.crc32(data, run_crc)
            f.write(data)
        if dec:
            rest = dec.flush()
            run_crc = zlib.crc32(rest, run_crc)
            f.write(rest)
    got = format(run_crc & 0xFFFFFFFF, "08x")
    if tmp.stat().st_size != asset["bytes"] or got != asset["crc32"]:
        raise RuntimeError(f"{asset['filename']}: {tmp.stat().st_size} B crc {got}, expected {asset['bytes']} / "
                           f"{asset['crc32']}")
    tmp.replace(dest)
    return {"source": f"{url} :: {asset['member']} (HTTP range requests)"}


def resolve_asset(key: str, input_root, download_dir, allow_download: bool, override=None) -> dict:
    """Find an authors' asset under the inputs (by file name, or inside an attached zip); download only the member
    if allowed. Every accepted file is size- and CRC32-checked against the values recorded in ASSETS."""
    a = ASSETS[key]
    rec = {"key": key, "filename": a["filename"], "required": a["required"], "what": a["what"]}
    cands = [Path(override)] if override else find_files(input_root, a["filename"])
    for c in cands:
        if c.exists() and c.stat().st_size == a["bytes"] and crc32_file(c) == a["crc32"]:
            rec.update(status="attached", path=str(c))
            return rec
        rec.setdefault("rejected", []).append(str(c))
    import zipfile

    for z in find_files(input_root, Path(a["member"]).parent.name + ".zip") if "/" in a["member"] else []:
        try:
            with zipfile.ZipFile(z) as zf:
                if a["member"] in zf.namelist():
                    dest = Path(download_dir) / a["filename"]
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not dest.exists():
                        with zf.open(a["member"]) as src, open(dest, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                    if dest.stat().st_size == a["bytes"] and crc32_file(dest) == a["crc32"]:
                        rec.update(status="extracted from attached zip", path=str(dest), zip=str(z))
                        return rec
        except zipfile.BadZipFile:
            pass
    dest = Path(download_dir) / a["filename"]
    if dest.exists() and dest.stat().st_size == a["bytes"] and crc32_file(dest) == a["crc32"]:
        rec.update(status="downloaded earlier", path=str(dest))
        return rec
    if allow_download:
        try:
            rec.update(remote_zip_member(a, dest))
            rec.update(status="downloaded", path=str(dest))
            return rec
        except Exception as exc:                       # noqa: BLE001 - reported, not hidden
            rec["download_error"] = f"{type(exc).__name__}: {exc}"
    rec.update(status="missing", path=None,
               expected=f"{a['filename']} ({a['bytes']:,} bytes, CRC32 {a['crc32']}) anywhere under the inputs; "
                        f"attach {a['attach']}")
    return rec


# ============================================================================= upstream code: pin and inspect
UPSTREAM_CHECKS = [
    # (file, what it establishes, regex that must match)
    ("main_ptsup.py", "CSS-k-means minimum cluster size default is 50 (infeasible for CUB: 200 x 50 > 4,496)",
     r"--cluster_size_min', type=int, default=50"),
    ("main_ptsup.py", "CUB naming values in the argparse help: topk 3", r"--topk'.*cub 3"),
    ("main_ptsup.py", "CUB naming values in the argparse help: num_common_vote 10", r"--num_common_vote'.*cub 10"),
    ("main_ptsup.py", "CUB naming values in the argparse help: num_common_linear 2", r"--num_common_linear'.*cub 2"),
    ("main_ptsup.py", "corpus options include wikibird", r"--corpus'.*wikibird"),
    ("main_ptsup.py", "CUB uses the SSB splits", r"if args.dataset_name == 'cub':\s*\n\s*args.use_ssb_splits = True"),
    ("main_ptsup.py", "CLIP backbone: official package ViT-B/16", r'clip\.load\("ViT-B/16"\)'),
    ("main_ptsup.py", "GCD checkpoint for CUB", r"GCD_pretrained_weights_VIT16/cub_model_best\.pt"),
    ("main_ptsup.py", "every feature model uses CLIP's preprocessing", r"test_transform = preprocess"),
    ("main_ptsup.py", "CLIP features are read from clip_<dataset>_all.pt (not shipped for CUB)",
     r"clip_save_dir = .*clip_\{args\.dataset_name\}_all\.pt"),
    ("main_ptsup.py", "CSS-k-means call: unseeded, 10 inits, 10 iterations",
     r"ConSemiSupKMeans\(k=args\.n_cluster, tolerance=1e-4, max_iterations=10, init='k-means\+\+', "
     r"size_min=args\.cluster_size_min, size_max=args\.cluster_size_max, n_init=10, random_state=None"),
    ("main_ptsup.py", "vocabulary normalisation for all corpora", r"nouns = \[n\.lower\(\)\.replace\('-','_'\) for n in nouns\]"),
    ("main_ptsup.py", "extra normalisation for wikibird", r"""nouns = \[n\.lower\(\)\.replace\("'s",""\)\.replace\(' ','_'\) for n in nouns\]"""),
    ("main_ptsup.py", "CUB class names: classes.txt entry after the dot, lower-cased, '-' -> '_'; original class index",
     r"class_to_idx = \{name\.split\('\.'\)\[1\]\.lower\(\)\.replace\('-','_'\):int\(name\.split\('\.'\)\[0\]\)-1"),
    ("main_ptsup.py", "CUB names missing from the vocabulary are replaced by their CLIP-nearest vocabulary name",
     r"nouns_truncated = \[n for n in nouns if n not in original_names\]"),
    ("main_ptsup.py", "replacement = top-1 text-text match, no uniqueness constraint for CUB",
     r"(?s)elif 'cub' == args\.dataset_name:(?:(?!elif ).)*?\n(\s*new_name_idx_top1= logits\.topk\(1, 1, True, True\)\[1\])"),
    ("main_ptsup.py", "per-image candidate list depth", r"TOP_K = 5"),
    ("main_ptsup.py", "slots for voted names = n_cluster - number of labelled classes",
     r"num_unlab_classes = args\.n_cluster - num_lab_classes"),
    ("main_ptsup.py", "known names excluded from the votes (first iteration: vocabulary indices)",
     r"known_name_idx = \[cand_names\.index\(n\) for n in lab_names\]"),
    ("main_ptsup.py", "from iteration 2 the excluded indices are positions in cand_names (index-space defect)",
     r"known_name_idx = copy\.deepcopy\(lab_class_index\)"),
    ("main_ptsup.py", "stop rule: unchanged set of voted names, no iteration limit",
     r"while \(set\(cur_voted_names\)!=set\(prev_voted_names\)\)"),
    ("main_ptsup.py", "no Soft-sACC for CUB", r"if 'cub' != args\.dataset_name:"),
    ("gcd/data/cub.py", "SCD's CUB loader does not remap targets (original class indices)",
     r"dataset\.target_transform = None"),
    ("gcd/data/cub.py", "split seed", r"def get_cub_datasets\(train_transform, test_transform, "
     r"train_classes=range\(160\), prop_train_labels=0\.8,\s*split_train_val=False, seed=0\):"),
    ("gcd/data/get_datasets.py", "CUB SSB split: known = known_classes; novel = Hard + Medium + Easy",
     r"args\.unlabeled_classes = open_set_classes\['Hard'\] \+ open_set_classes\['Medium'\] \+ open_set_classes\['Easy'\]"),
    ("gcd/data/data_utils.py", "labelled subsample: np.random.seed(0), choice without replacement",
     r"np\.random\.seed\(0\)\s*\n\s*subsample_indices = np\.random\.choice\(range\(len\(dataset\)\), replace=False"),
    ("local_utils/clip_lang_util.py", "the bird name list is read from a machine-specific path (not distributed)",
     r"wiki_birdclass_names\.txt"),
    ("local_utils/clip_lang_util.py", "Hungarian name assignment on vote counts (cost = w.max() - w)",
     r"ind = linear_assignment\(w\.max\(\) - w\)"),
    ("scripts/evaluate_partial_supervised.sh", "published script passes -num_common_linear with one dash (argparse error)",
     r"\s-num_common_linear 2"),
]


def clone_upstream(dest: Path, commit: str = UPSTREAM_COMMIT, repo: str = UPSTREAM_REPO) -> dict:
    dest = Path(dest)
    if not (dest / ".git").exists():
        subprocess.run(["git", "clone", "-q", repo, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", commit], check=True)
    head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    if head != commit:
        raise RuntimeError(f"upstream HEAD {head} != pinned {commit}")
    remote_head = subprocess.run(["git", "ls-remote", repo, "HEAD"], capture_output=True, text=True).stdout.split()
    return {"repo": repo, "commit": head, "path": str(dest),
            "remote_head_now": remote_head[0] if remote_head else None}


def upstream_file_hashes(src: Path) -> pd.DataFrame:
    rows = []
    for f, h in UPSTREAM_FILE_SHA256.items():
        p = Path(src) / f
        got = sha256_file(p) if p.exists() else None
        rows.append({"file": f, "expected_sha256": h, "sha256": got, "equal": got == h})
    return pd.DataFrame(rows)


def inspect_upstream(src: Path) -> pd.DataFrame:
    rows = []
    for fname, what, pattern in UPSTREAM_CHECKS:
        path = Path(src) / fname
        text = path.read_text(errors="replace") if path.exists() else ""
        m = re.search(pattern, text)
        pos = (m.start(1) if m.groups() else m.start()) if m else None
        line = text[:pos].count("\n") + 1 if m else None
        rows.append({"file": fname, "check": what, "found": bool(m), "line": line,
                     "excerpt": text.splitlines()[line - 1].strip()[:120] if m else ""})
    return pd.DataFrame(rows)


# ============================================================================= split: SCD's CUB rows
def load_cub_meta(cub_root) -> tuple[pd.DataFrame, list[str]]:
    """CUB metadata in images.txt order (the order of SCD's and GCD's data frames). `src` = target - 1."""
    cub_root = Path(cub_root)
    images = pd.read_csv(cub_root / "images.txt", sep=" ", names=["img_id", "filepath"])
    labels = pd.read_csv(cub_root / "image_class_labels.txt", sep=" ", names=["img_id", "target"])
    split = pd.read_csv(cub_root / "train_test_split.txt", sep=" ", names=["img_id", "is_training_img"])
    classnames = [line.split()[1] for line in (cub_root / "classes.txt").read_text().splitlines() if line.strip()]
    df = images.merge(labels, on="img_id").merge(split, on="img_id")
    df["src"] = df["target"] - 1
    df["sample_id"] = "cub:" + df["img_id"].astype(str)
    df["rel_path"] = "images/" + df["filepath"]
    if len(df) != 11788 or len(classnames) != 200:
        raise RuntimeError(f"unexpected CUB size: {len(df)} images, {len(classnames)} classes (expected 11788, 200)")
    return df, classnames


def scd_rows(meta: pd.DataFrame, known_src: list[int], prop: float = 0.5, subsample_seed: int = 0) -> pd.DataFrame:
    """SCD's CUB training rows in the order of the authors' feature file: labelled then unlabelled (MergedDataset),
    each in data-frame order. Labelled = GCD's `subsample_instances` (np.random.seed(0); choice without
    replacement of int(prop * n) positions) over the training images of the known classes."""
    train = meta[meta.is_training_img == 1].reset_index(drop=True)
    cand = train[train.src.isin(set(known_src))].reset_index(drop=True)
    np.random.seed(subsample_seed)
    pick = np.random.choice(range(len(cand)), replace=False, size=(int(prop * len(cand)),))
    mask = np.zeros(len(cand), bool)
    mask[pick] = True
    lab = cand[mask]
    unl = train[~train.sample_id.isin(set(lab.sample_id))]
    rows = pd.concat([lab.assign(mask_lab=True), unl.assign(mask_lab=False)], ignore_index=True)
    rows["mask_cls"] = rows.src.isin(set(known_src))
    return rows


def verify_rows(rows: pd.DataFrame, authors: dict, e1_manifest: pd.DataFrame) -> dict:
    """Do our reconstructed rows describe the authors' feature file and Experiment 1's partition?"""
    t = np.asarray(authors["targets"]).astype(int)
    out = {
        "n_rows": len(rows), "n_authors": len(t),
        "targets_sequence_equal": bool(len(t) == len(rows) and np.array_equal(t, rows.src.values)),
        "mask_lab_equal": bool(np.array_equal(np.asarray(authors["mask_lab"], bool), rows.mask_lab.values)),
        "mask_cls_equal": bool(np.array_equal(np.asarray(authors["mask_cls"], bool), rows.mask_cls.values)),
    }
    if e1_manifest is not None:
        m = e1_manifest.set_index("sample_id")
        lab_e1 = set(m.index[m.gcd_membership == "labelled"])
        unl_e1 = set(m.index[m.gcd_membership == "unlabelled"])
        out["labelled_set_equal_e1"] = set(rows.sample_id[rows.mask_lab]) == lab_e1
        out["unlabelled_set_equal_e1"] = set(rows.sample_id[~rows.mask_lab]) == unl_e1
    else:
        out["labelled_set_equal_e1"] = out["unlabelled_set_equal_e1"] = "not checked (Experiment 1 not attached)"
    out["duplicate_sample_ids"] = int(rows.sample_id.duplicated().sum())
    out["n_labelled"], out["n_unlabelled"] = int(rows.mask_lab.sum()), int((~rows.mask_lab).sum())
    out["n_unlabelled_old"] = int((rows.mask_cls & ~rows.mask_lab).sum())
    out["passed"] = all(out[k] is True or isinstance(out[k], str)
                        for k in ("targets_sequence_equal", "mask_lab_equal", "mask_cls_equal",
                                  "labelled_set_equal_e1", "unlabelled_set_equal_e1")) \
        and out["duplicate_sample_ids"] == 0
    return out


# ============================================================================= vocabulary
def load_names(path=None, embedded_b64: str | None = None) -> list[str]:
    if path:
        return Path(path).read_text(encoding="utf-8").split("\n")[:-1]
    return gzip.decompress(base64.b64decode(embedded_b64)).decode("utf-8").split("\n")[:-1]


def load_weights(path) -> np.ndarray:
    """Authors' text weights ([D, N] fp16) as float32 [N, D]."""
    import torch

    w = torch.load(str(path), map_location="cpu", weights_only=True)
    return w.float().T.contiguous().numpy()


def cub_class_names(classnames: list[str]) -> dict:
    """Official CUB names: `name.split('.')[1].lower().replace('-','_')` keyed by original class index."""
    return {int(n.split(".")[0]) - 1: n.split(".")[1].lower().replace("-", "_") for n in classnames}


def cub_targets(cub_names: dict, vocab, weights: np.ndarray, text_weights_fn) -> tuple[dict, pd.DataFrame]:
    """The official name-to-class mapping (main_ptsup.py, CUB branch). A CUB name present in the normalised
    vocabulary is its own target; a missing name is replaced by the vocabulary name (excluding every CUB name)
    whose first column is most similar to the 80-template weight of the missing name *as written after
    normalisation* (underscores). No uniqueness constraint. `text_weights_fn(list[str]) -> [n, D]`."""
    names = list(vocab.names)
    original = set(cub_names.values())
    miss = [(c, n) for c, n in sorted(cub_names.items()) if n not in vocab.first_index]
    trunc = [n for n in names if n not in original]                 # official: keeps duplicates, list order
    trunc_cols = np.array([vocab.first_index[n] for n in trunc])
    target, rows = {}, []
    if miss:
        q = text_weights_fn([n for _, n in miss])                      # [m, D], L2-normalised
        S = q @ weights[trunc_cols].T
        top = np.argsort(-S, axis=1, kind="stable")[:, :3]
        top = np.pad(top, ((0, 0), (0, 3 - top.shape[1])), constant_values=-1) if top.shape[1] < 3 else top
    for c, n in sorted(cub_names.items()):
        if n in vocab.first_index:
            target[c] = n
            rows.append({"src": c, "cub_name": n, "in_vocabulary": True, "target": n, "column": vocab.first_index[n],
                         "n_columns_with_name": len(vocab.columns_of[n])})
    for k, (c, n) in enumerate(miss):
        best = trunc[top[k, 0]]
        target[c] = best
        rows.append({"src": c, "cub_name": n, "in_vocabulary": False, "target": best,
                     "column": int(trunc_cols[top[k, 0]]), "cos_top1": float(S[k, top[k, 0]]),
                     "cos_top2": float(S[k, top[k, 1]]) if top[k, 1] >= 0 else None,
                     "runner_up": trunc[top[k, 1]] if top[k, 1] >= 0 else None,
                     "third": trunc[top[k, 2]] if top[k, 2] >= 0 else None,
                     "n_columns_with_name": len(vocab.columns_of[best])})
    df = pd.DataFrame(rows).sort_values("src").reset_index(drop=True)
    df["target_shared_by_n_classes"] = df.target.map(df.target.value_counts())
    return target, df


# ============================================================================= CLIP features
def clip_identity(impl: str, arch: str, device_type: str) -> dict:
    if impl == "openai_clip":
        import clip

        dtype = "float16" if device_type == "cuda" else "float32"
        return {"impl": "openai/CLIP package clip.load", "arch": arch, "dtype": dtype,
                "clip_version": getattr(clip, "__version__", "git"),
                "preprocess": "clip.load preprocess (Resize 224 bicubic, CenterCrop 224, RGB, ToTensor, CLIP mean/std)",
                "normalised": True}
    if impl == "open_clip":
        import open_clip

        return {"impl": "open_clip", "arch": "ViT-B-16-quickgelu", "pretrained": "openai", "dtype": "float32",
                "open_clip_version": open_clip.__version__,
                "preprocess": "open_clip OpenAI preprocess (Resize 224 bicubic, CenterCrop 224, CLIP mean/std)",
                "normalised": True}
    raise ValueError(impl)


def load_clip_model(impl: str, arch_or_path: str, device):
    """Returns (model, preprocess, tokenizer). "openai_clip": the official package (`clip.load`; fp16 weights on
    CUDA, fp32 on CPU, as upstream; `arch_or_path` may be a local ViT-B-16.pt). "open_clip": ViT-B-16-quickgelu
    with OpenAI weights, fp32 (Experiment 1's identity)."""
    if impl == "openai_clip":
        import clip

        try:
            model, preprocess = clip.load(arch_or_path, device=device)
            model.weights_source = arch_or_path
        except Exception as exc:                        # noqa: BLE001 - e.g. the OpenAI CDN unreachable
            # the same weights (bit-identical to OpenAI's ViT-B-16.pt, checked 2026-12-04) from the Hugging Face
            # copy used by open_clip, built exactly as clip.load does (build_model: fp16 weights; fp32 on CPU)
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            path = hf_hub_download("timm/vit_base_patch16_clip_224.openai", "open_clip_model.safetensors")
            model = clip.model.build_model(load_file(path)).to(device)
            if str(device) == "cpu":
                model.float()
            preprocess = clip.clip._transform(model.visual.input_resolution)
            model.weights_source = f"{path} (clip.load failed: {type(exc).__name__})"
        return model.eval(), preprocess, clip.tokenize
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-16-quickgelu", pretrained="openai",
                                                                 precision="fp32")
    return model.to(device).eval(), preprocess, open_clip.get_tokenizer("ViT-B-16-quickgelu")


def clip_preprocess(n_px: int = 224):
    """CLIP's evaluation transform (identical to `clip.load`'s): Resize(n_px, bicubic), CenterCrop(n_px), RGB,
    ToTensor, Normalize(CLIP mean, std). The official code feeds this to every backbone, GCD's included."""
    from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToTensor

    return Compose([Resize(n_px, interpolation=InterpolationMode.BICUBIC), CenterCrop(n_px),
                    lambda im: im.convert("RGB"), ToTensor(),
                    Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])


def e1_identity_matches(e1_identity: dict, requested: dict) -> tuple[bool, str]:
    """May Experiment 1's cached image embeddings stand in for the requested ones?"""
    m = (e1_identity or {}).get("model", {})
    if requested.get("impl") != "open_clip":
        return False, (f"requested {requested.get('impl')} {requested.get('dtype')} (official package), Experiment 1 "
                       f"used open_clip {m.get('open_clip_name')} {e1_identity.get('dtype')}")
    ok = (m.get("open_clip_name") == "ViT-B-16-quickgelu" and m.get("pretrained") == "openai"
          and e1_identity.get("dtype") == requested.get("dtype") == "float32"
          and e1_identity.get("preprocess", {}).get("resize") == 224)
    return ok, "same model, weights, dtype and preprocessing" if ok else "identity differs"


class _Images:
    def __init__(self, paths, transform):
        self.paths, self.transform = list(paths), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB")), i


def image_features(model, preprocess, paths: list, device, batch_size: int = 64, num_workers: int = 2,
                   kind: str = "clip") -> np.ndarray:
    """L2-normalised image features in the order of `paths`. kind: "clip" (encode_image) or "backbone" (model(x))."""
    import torch
    from torch.utils.data import DataLoader

    dl = DataLoader(_Images(paths, preprocess), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    out = []
    dtype = next(model.parameters()).dtype
    with torch.no_grad():
        for x, _ in dl:
            x = x.to(device).to(dtype)
            z = model.encode_image(x) if kind == "clip" else model(x)
            # official order: normalise in the model's dtype (fp16 on CUDA), then store
            out.append(torch.nn.functional.normalize(z, dim=-1).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def cached_features(cache_dir: Path, identity: dict, sample_ids: list, compute) -> tuple[np.ndarray, dict]:
    """Reuse a cache only if identity (model, dtype, preprocessing) and the sample-id list are identical."""
    key = stable_hash(identity)
    path = Path(cache_dir) / f"features_{key}_{stable_hash(list(sample_ids))}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if z["sample_ids"].tolist() == list(sample_ids) and str(z["identity_hash"]) == key:
            return z["features"], {"cache": str(path), "reused": True, "identity_hash": key}
    feats = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, features=feats, sample_ids=np.array(sample_ids), identity_hash=np.array(key))
    write_json(path.with_suffix(".identity.json"), {"identity": identity, "identity_hash": key, "n": len(sample_ids)})
    return feats, {"cache": str(path), "reused": False, "identity_hash": key}


def e1_cached_embeddings(clip_dir, sample_ids: list) -> tuple[np.ndarray | None, dict]:
    """Experiment 1's ViT-B/16 image-embedding shards, if attached. Accepted only with Experiment 1's identity hash
    and every requested sample id present."""
    if clip_dir is None:
        return None, {"reason": "Experiment 1 clip/vitb16_* folder not attached"}
    idx = json.loads((Path(clip_dir) / "index.json").read_text())
    shards = sorted((Path(clip_dir) / "image_shards").glob("shard_*.npz"))
    if not shards:
        return None, {"reason": "no image_shards/*.npz in the attached Experiment 1 clip folder",
                      "identity_hash": idx.get("identity_hash")}
    got = {}
    for s in shards:
        z = np.load(s, allow_pickle=False)
        if str(z["identity_hash"]) != idx["identity_hash"]:
            return None, {"reason": f"shard {s.name} identity differs from index.json"}
        for sid, e in zip(z["sample_ids"].tolist(), z["embeddings"]):
            got[sid] = e
    if not all(s in got for s in sample_ids):
        return None, {"reason": "some sample ids missing from the shards"}
    return np.stack([got[s] for s in sample_ids]).astype(np.float32), {"identity": idx["identity"],
                                                                        "identity_hash": idx["identity_hash"]}


def dino_vitb16(state_dict_path, device):
    """DINO ViT-B/16 for the authors' GCD checkpoint. torch.hub's definition when reachable, else timm's
    `vit_base_patch16_224` (same parameter names; CLS token after the final LayerNorm)."""
    import torch

    sd = torch.load(str(state_dict_path), map_location="cpu", weights_only=True)
    try:
        m = torch.hub.load("facebookresearch/dino:main", "dino_vitb16", pretrained=False)
        how = "torch.hub facebookresearch/dino:main dino_vitb16"
    except Exception:                                   # noqa: BLE001 - offline fallback
        import timm

        m = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0, global_pool="token")
        how = "timm vit_base_patch16_224 (num_classes=0, global_pool='token')"
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if missing or [u for u in unexpected if not u.startswith("head")]:
        raise RuntimeError(f"GCD checkpoint does not fit {how}: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return m.to(device).eval(), how


# ============================================================================= naming methods (no evaluation labels)
def allowed_columns(vocab, exclude_names=()) -> np.ndarray:
    ex = set()
    for n in exclude_names:
        ex.update(vocab.columns_of.get(n, []))
    return np.array([v for v in range(len(vocab)) if v not in ex], dtype=np.int64)


def mean_similarity_names(X: np.ndarray, W: np.ndarray, labels: np.ndarray, clusters, columns: np.ndarray) -> dict:
    """Experiment 1's rule: each cluster's name = argmax over `columns` of the members' mean image-text similarity
    (= similarity of the unnormalised mean embedding). Ties -> lowest column. Returns cluster -> (col, score, top5)."""
    out = {}
    Wc = W[columns]
    for c in clusters:
        m = X[labels == c]
        if len(m) == 0:
            continue
        s = (m.mean(0) @ Wc.T)
        o = np.lexsort((columns, -s))[:5]
        out[c] = {"v": int(columns[o[0]]), "score": float(s[o[0]]),
                  "top5": [(int(columns[k]), float(s[k])) for k in o]}
    return out


def vote_names(topk_idx: np.ndarray, labels: np.ndarray, clusters, k: int, exclude=None) -> dict:
    """Plurality of the members' top-k vocabulary indices (no uniqueness). Ties -> first appearance (Counter).
    `exclude`: vocabulary indices removed from the votes (the official partially supervised filter)."""
    ex = set(int(x) for x in exclude) if exclude is not None else set()
    out = {}
    for c in clusters:
        ct = Counter(v for v in topk_idx[labels == c, :k].ravel().tolist() if v not in ex)
        if ct:
            mc = ct.most_common(5)
            out[c] = {"v": int(mc[0][0]), "votes": int(mc[0][1]), "top5": [(int(a), int(b)) for a, b in mc]}
    return out


def official_naming_step(topk_idx, labels, clusters, cfg, num_slots: int, exclude=None) -> dict:
    """SCD's naming step on fixed memberships (top-k votes, pool, Hungarian distinct names). cluster -> name col."""
    from scd.naming import name_clusters

    step = name_clusters(topk_idx, labels, list(clusters), cfg, num_slots, exclude)
    out = {}
    for sl in step["slots"]:
        if sl["cluster"] is not None and sl["v"] is not None:
            out[sl["cluster"]] = {"v": int(sl["v"]), "votes": sl["votes_in_cluster"], "weight": sl["weight"],
                                  "top5": [(int(a), int(b)) for a, b in sl["top_votes"]]}
    return {"names": out, "pool_size": step["pool_size"], "repairs": step["repairs"],
            "n_padding_named": sum(sl["kind"] == "padding_row" for sl in step["slots"])}


def image_moves(result: dict, vocab, init_cluster_name: dict, init_labels: np.ndarray) -> list[dict]:
    """Images whose (named) group changes in each SCD iteration. Iteration 1: an image moves if its reassigned name
    differs from its initial cluster's iteration-1 name; later iterations: if its name changes."""
    out = []
    prev = np.array([init_cluster_name.get(int(c), f"<unnamed cluster {int(c)}>") for c in init_labels], dtype=object)
    for it in result["iterations"]:
        cur = np.array([it["selected_names"][p] for p in it["labels_after"]], dtype=object)
        out.append({"iteration": it["iteration"], "images_moved": int((cur != prev).sum()),
                    "n_groups": int(len(set(cur.tolist()))), "n_selected_names": it["n_selected"],
                    "pool_size": it["pool_size"], "repairs": it["repairs"]})
        prev = cur
    return out


# ============================================================================= evaluation (reads labels)
def hungarian_acc(y_true, y_pred, old_mask, munkres_max_groups: int = 400) -> dict:
    """GCD's split_cluster_acc_v2. Upstream's Munkres solver (pure Python) up to `munkres_max_groups` predicted
    groups; above (per-image zero-shot rows: ~1,500 groups), scipy's solver: the same All value, and Old/New can
    differ only between equally optimal assignments."""
    from scd.metrics import cluster_acc_v2

    codes = np.asarray(pd.factorize(pd.Series(y_pred, dtype=str))[0])
    solver = "munkres" if codes.max() + 1 <= munkres_max_groups else "scipy"
    return cluster_acc_v2(np.asarray(y_true), codes, np.asarray(old_mask, bool), solver=solver)


def semantic_scores(pred_names, target_names, old_mask) -> dict:
    from scd.metrics import semantic_accuracy

    pred, tgt, old = np.asarray(pred_names, object), np.asarray(target_names, object), np.asarray(old_mask, bool)
    a = semantic_accuracy(pred, tgt)
    return {"sACC_all": a["image"], "sACC_class_avg": a["class"],
            "sACC_old": semantic_accuracy(pred[old], tgt[old])["image"],
            "sACC_new": semantic_accuracy(pred[~old], tgt[~old])["image"], "n_images": a["n"]}


def score_row(block, method, mode, vocabulary, clusters, pred_names, group_ids, eval_df, *, acc_basis,
              paper_sacc=None, paper_acc=None, fidelity="", note="") -> dict:
    s = semantic_scores(pred_names, eval_df.target.values, eval_df.old.values)
    acc = hungarian_acc(eval_df.src.values, group_ids, eval_df.old.values)
    accn = hungarian_acc(eval_df.src.values, [str(p) for p in pred_names], eval_df.old.values)
    return {"block": block, "method": method, "mode": mode, "vocabulary": vocabulary, "clusters": clusters,
            **{k: 100 * v if k.startswith("sACC") else v for k, v in s.items()},
            "ACC_all": 100 * acc["all"], "ACC_old": 100 * acc["old"], "ACC_new": 100 * acc["new"],
            "ACC_basis": acc_basis, "ACC_namegroups_all": 100 * accn["all"], "ACC_namegroups_old": 100 * accn["old"],
            "ACC_namegroups_new": 100 * accn["new"], "paper_sACC": paper_sacc, "paper_ACC": paper_acc,
            "fidelity": fidelity, "note": note}


def cluster_table(method: str, labels: np.ndarray, names_by_cluster: dict, eval_df: pd.DataFrame, vocab,
                  cub_display: dict, votes=None, means=None) -> pd.DataFrame:
    """Per cluster (or final group): size, predicted name, top candidates, ground-truth majority and purity."""
    rows = []
    for c in sorted(set(labels.tolist())):
        m = labels == c
        sub = eval_df[m]
        vc = sub.src.value_counts()
        maj = int(vc.index[0])
        pred = names_by_cluster.get(c)
        row = {"method": method, "group": c, "size": int(m.sum()), "pred_name": pred,
               "gt_majority_src": maj, "gt_majority_cub_name": cub_display[maj],
               "gt_majority_target": sub.target[sub.src == maj].iloc[0], "purity": float(vc.iloc[0] / m.sum()),
               "n_classes": int(len(vc)), "n_correct_images": int((sub.target.values == pred).sum()),
               "name_matches_majority": pred == sub.target[sub.src == maj].iloc[0],
               "old_fraction": float(sub.old.mean())}
        if votes is not None and c in votes:
            row["top_votes"] = "; ".join(f"{vocab.names[v]}:{n}" for v, n in votes[c]["top5"])
        if means is not None and c in means:
            row["top_mean_sim"] = "; ".join(f"{vocab.names[v]}:{s:.4f}" for v, s in means[c]["top5"])
        rows.append(row)
    return pd.DataFrame(rows)


def coherent_wrong(ct: pd.DataFrame, min_purity: float = 0.8, min_size: int = 5) -> pd.DataFrame:
    return ct[(ct.purity >= min_purity) & (ct["size"] >= min_size) & (~ct.name_matches_majority)] \
        .sort_values(["purity", "size"], ascending=False)


# ============================================================================= split sources, smoke subset
def ssb_split(upstream_dir=None, e1_classes: pd.DataFrame | None = None, authors: dict | None = None) -> dict:
    """Known (old) and novel CUB classes (original indices) in GCD's order (`train_classes`; `unlabeled_classes` =
    Hard + Medium + Easy). Source: the SSB pickle of the pinned upstream clone; cross-checked with Experiment 1's
    classes.csv and with the classes flagged in the authors' feature file."""
    out = {"source": None, "checks": {}}
    pkl = Path(upstream_dir) / "gcd/data/ssb_splits/cub_osr_splits.pkl" if upstream_dir else None
    if pkl is not None and pkl.exists():
        import pickle

        with open(pkl, "rb") as f:                       # file of the pinned upstream commit
            info = pickle.load(f)
        u = info["unknown_classes"]
        out.update(known=[int(c) for c in info["known_classes"]],
                   novel=[int(c) for c in u["Hard"] + u["Medium"] + u["Easy"]], source=str(pkl))
    elif e1_classes is not None:
        out.update(known=e1_classes[e1_classes.gcd_status == "known"].source_index.astype(int).tolist(),
                   novel=e1_classes[e1_classes.gcd_status != "known"].source_index.astype(int).tolist(),
                   source="Experiment 1 classes.csv (upstream SSB pickle unavailable)")
    else:
        raise FileNotFoundError("no SSB split source: the upstream clone (gcd/data/ssb_splits/cub_osr_splits.pkl) "
                                "or Experiment 1's data/classes.csv is needed")
    if e1_classes is not None:
        e1k = e1_classes[e1_classes.gcd_status == "known"].source_index.astype(int).tolist()
        out["checks"]["e1_known_equal_and_same_order"] = e1k == out["known"]
    if authors is not None:
        t = np.asarray(authors["targets"]).astype(int)
        out["checks"]["authors_known_set_equal"] = set(t[np.asarray(authors["mask_cls"], bool)].tolist()) == \
            set(out["known"])
    out["checks"]["sizes"] = (len(out["known"]), len(out["novel"]))
    return out


def smoke_subset(rows: pd.DataFrame, known: list, novel: list, n_known: int, n_novel: int) -> tuple:
    """Rows of the first `n_known` known and `n_novel` novel classes (GCD order), row order kept."""
    keep_k, keep_n = known[:n_known], novel[:n_novel]
    sel = rows.src.isin(set(keep_k) | set(keep_n)).values
    return sel, keep_k, keep_n


# ============================================================================= zero-shot and per-image names
def zero_shot(X: np.ndarray, W: np.ndarray, columns=None, logit_dtype: str = "float16", device: str = "cpu"):
    """Per-image argmax vocabulary column (official: fp16 logits, first maximum)."""
    from scd.naming import image_topk

    idx, val, info = image_topk(X, W, 1, columns=columns, logit_dtype=logit_dtype, device=device)
    return idx[:, 0], val[:, 0], info


# ============================================================================= CSS-k-means with a cache
def css_kmeans_cached(cache_dir, feature_tag: str, u_feats, l_feats, l_targets, *, k: int, size_min: int,
                      size_max: int, n_init: int, max_iter: int, seed: int) -> dict:
    """Constrained semi-supervised k-means (scd.clustering), cached by inputs and settings. Returns the labels of
    the labelled and unlabelled rows and the run record."""
    from scd.clustering import constrained_ss_kmeans

    key = stable_hash({"features": feature_tag, "n_u": len(u_feats), "n_l": len(l_feats), "k": k,
                       "size_min": size_min, "size_max": size_max, "n_init": n_init, "max_iter": max_iter,
                       "seed": seed, "l_targets": stable_hash(np.asarray(l_targets).tolist()),
                       "u_sum": float(np.round(np.asarray(u_feats, np.float64).sum(), 4))})
    path = Path(cache_dir) / f"css_{key}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        rec = json.loads(str(z["record"]))
        rec["cache"], rec["reused"] = str(path), True
        return {"labels_labelled": z["labels_labelled"], "labels_unlabelled": z["labels_unlabelled"], **rec}
    t0 = time.time()
    r = constrained_ss_kmeans(np.asarray(u_feats, np.float32), np.asarray(l_feats, np.float32),
                              np.asarray(l_targets).astype(int), k, size_min=size_min, size_max=size_max,
                              n_init=n_init, max_iter=max_iter, seed=seed)
    rec = {"feature_tag": feature_tag, "inertia": r["inertia"], "best_iteration": r["best_iteration"],
           "runs": r["runs"], "settings": r["settings"], "seed": seed, "seconds": round(time.time() - t0, 1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, labels_labelled=r["labels_labelled"], labels_unlabelled=r["labels_unlabelled"],
             record=np.array(json.dumps(rec, default=_json_default)))
    rec["cache"], rec["reused"] = str(path), False
    return {"labels_labelled": r["labels_labelled"], "labels_unlabelled": r["labels_unlabelled"], **rec}


# ============================================================================= Experiment 1 join
def load_e1_clusters(paths: dict, rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Experiment 1's GCD cluster ids joined to SCD's rows by sample id, with the join checks the comparison needs:
    missing / extra / duplicate ids, labelled-unlabelled membership, image paths, class order and the anchored
    cluster convention (cluster i holds the anchors of Experiment 1 class i)."""
    a = pd.read_csv(paths["clustering"] / "assignments.csv")
    man = pd.read_csv(paths["manifest"])
    cls = pd.read_csv(paths["classes"])
    chk = {"e1_clustering": str(paths["clustering"]),
           "n_rows_requested": int(len(rows)), "n_e1_assignments": int(len(a)),
           "duplicate_ids_e1_assignments": int(a.sample_id.duplicated().sum()),
           "duplicate_ids_e1_manifest": int(man.sample_id.duplicated().sum()),
           "duplicate_ids_requested": int(rows.sample_id.duplicated().sum())}
    req = set(rows.sample_id)
    chk["missing_in_e1"] = sorted(req - set(a.sample_id))[:20]
    chk["n_missing_in_e1"] = len(req - set(a.sample_id))
    chk["n_extra_in_e1_not_requested"] = len(set(a.sample_id) - set(rows.sample_id))
    j = rows.merge(a, on="sample_id", how="left", validate="one_to_one")
    j = j.merge(man[["sample_id", "rel_path", "gcd_membership"]].rename(columns={"rel_path": "e1_rel_path"}),
                on="sample_id", how="left", validate="one_to_one")
    chk["membership_mismatch"] = int(((j.gcd_membership == "labelled") != j.mask_lab).sum() +
                                     j.gcd_membership.isna().sum())
    chk["anchor_flag_mismatch"] = int((j.is_anchor.astype("boolean") != j.mask_lab).sum())
    chk["path_mismatch"] = int((j.e1_rel_path != j.rel_path).sum())
    src_to_cid = dict(zip(cls.source_index.astype(int), cls.class_id.astype(int)))
    j["e1_class_id"] = j.src.map(src_to_cid)
    lab = j[j.mask_lab]
    chk["anchors_in_own_class_cluster"] = bool((lab.cluster_id == lab.e1_class_id).all()) if len(lab) else None
    chk["n_clusters"] = int(j.cluster_id.nunique())
    chk["passed"] = (chk["n_missing_in_e1"] == 0 and chk["duplicate_ids_e1_assignments"] == 0
                     and chk["duplicate_ids_requested"] == 0 and chk["membership_mismatch"] == 0
                     and chk["anchor_flag_mismatch"] == 0 and chk["path_mismatch"] == 0
                     and chk["anchors_in_own_class_cluster"] is not False)
    return j, chk


# ============================================================================= comparison on fixed starting clusters
def compare_methods(X_u, W, vocab, topk_u, labels_u, cfg, *, mode: str, anchor_names: dict | None = None,
                    n_cluster: int | None = None, cluster_ids=None) -> dict:
    """A / B1 / B2 / B3 / C on the same unlabelled images, embeddings, vocabulary and starting memberships.

    mode "open": every cluster is named from the vocabulary (Experiment 1's protocol: anchors never used).
    mode "ptsup": clusters holding labelled anchors keep their known class name (`anchor_names`: cluster ->
    normalised target name; the partially supervised protocol's permitted information); every other cluster is
    named from the vocabulary without the known names (excluded per `cfg.known_filter`, as upstream).
    A  = mean image-text similarity (Experiment 1's rule), one name per cluster, names may repeat;
    B1 = plurality of the members' top-1 names; B2 = plurality of top-`cfg.topk_vote`; B3 = SCD's naming step
         (top-m votes, candidate pool, Hungarian distinct names); memberships fixed for A and B;
    C  = SCD's full alternation of naming and reassignment (scd.naming.refine) from the same memberships.
    Nothing here reads evaluation labels."""
    from scd.naming import initial_cluster_names, refine

    labels_u = np.asarray(labels_u)
    all_ids = sorted(set(cluster_ids if cluster_ids is not None else labels_u.tolist()))
    present = sorted(set(labels_u.tolist()))
    n_cluster = n_cluster or len(all_ids)
    anchor_names = dict(anchor_names or {})
    if mode == "open":
        to_name, known, exclude = present, [], None
        num_slots = n_cluster
    elif mode == "ptsup":
        known = [anchor_names[c] for c in sorted(anchor_names)]     # one per labelled class, as upstream
        to_name = [c for c in present if c not in anchor_names]
        exclude = ([vocab.first_index[n] for n in known] if cfg.known_filter == "official"
                   else sorted(v for n in known for v in vocab.columns_of[n]))
        num_slots = n_cluster - len(known)
    else:
        raise ValueError(mode)
    columns = allowed_columns(vocab) if exclude is None else \
        np.setdiff1d(np.arange(len(vocab)), np.asarray(exclude, dtype=np.int64))
    out = {"mode": mode, "n_images": int(len(labels_u)), "n_clusters_present": len(present),
           "n_clusters_named_from_vocabulary": len(to_name), "num_slots": num_slots,
           "n_known_names": len(known), "n_distinct_known_names": len(set(known)),
           "n_excluded_columns": 0 if exclude is None else len(set(exclude)),
           "methods": {}}

    def per_image(names_by_cluster):
        return np.array([names_by_cluster.get(int(c)) for c in labels_u], dtype=object)

    def finish(key, names_by_cluster, detail):
        nb = dict(names_by_cluster)
        if mode == "ptsup":
            nb.update({c: n for c, n in anchor_names.items() if c in present})
        out["methods"][key] = {"pred_names": per_image(nb), "groups": labels_u.copy(), "cluster_names": nb,
                               "detail": detail, "fixed_memberships": True}

    A = mean_similarity_names(X_u, W, labels_u, to_name, columns)
    finish("A_mean_similarity", {c: vocab.names[r["v"]] for c, r in A.items()}, A)
    B1 = vote_names(topk_u, labels_u, to_name, 1, exclude)
    finish("B1_vote_top1", {c: vocab.names[r["v"]] for c, r in B1.items()}, B1)
    B2 = vote_names(topk_u, labels_u, to_name, cfg.topk_vote, exclude)
    finish(f"B2_vote_top{cfg.topk_vote}", {c: vocab.names[r["v"]] for c, r in B2.items()}, B2)
    B3 = official_naming_step(topk_u, labels_u, to_name, cfg, num_slots, exclude)
    finish("B3_scd_unique", {c: vocab.names[r["v"]] for c, r in B3["names"].items()}, B3)
    if mode == "ptsup":
        res = refine(X_u, W, vocab, topk_u, labels_u, cfg, n_cluster=n_cluster, cluster_ids=all_ids,
                     known_names=known, labelled_clusters=list(anchor_names))
        init_names = initial_cluster_names(res, {c: n for c, n in anchor_names.items()})
    else:
        res = refine(X_u, W, vocab, topk_u, labels_u, cfg, n_cluster=n_cluster)
        init_names = initial_cluster_names(res)
    final_names = np.array(res["names"], dtype=object)[res["labels"]]
    out["methods"]["C_scd_refine"] = {
        "pred_names": final_names, "groups": res["labels"].copy(),
        "cluster_names": {p: n for p, n in enumerate(res["names"])}, "fixed_memberships": False,
        "detail": {"stop_reason": res["stop_reason"], "n_iterations": res["n_iterations"],
                   "moves": image_moves(res, vocab, init_names, labels_u), "initial_cluster_names": init_names},
        "result": res}
    return out


def method_votes(topk_u, groups, k: int, exclude=None) -> dict:
    """Top votes per group (for the per-cluster table)."""
    return vote_names(topk_u, np.asarray(groups), sorted(set(np.asarray(groups).tolist())), k, exclude)


def example_rows(method: str, eval_df: pd.DataFrame, pred_names, groups, X_u, W, vocab, topk_u, topv_u,
                 n: int, seed: int = 0) -> pd.DataFrame:
    """Up to n correct and n incorrect images (seeded, half old / half new where possible) with the image's own
    top-5 vocabulary names and scores and its similarity to the predicted and to the target name."""
    rng = np.random.RandomState(seed)
    pred = np.asarray(pred_names, dtype=object)
    ok = pred == eval_df.target.values
    rows = []
    for want in (True, False):
        pick = []
        for old in (True, False):
            idx = np.flatnonzero((ok == want) & (eval_df.old.values == old))
            pick += rng.choice(idx, size=min(len(idx), (n + 1) // 2), replace=False).tolist() if len(idx) else []
        for i in pick[:n]:
            p, t = pred[i], eval_df.target.values[i]
            sp = float(X_u[i] @ W[vocab.first_index[p]]) if p in vocab.first_index else float("nan")
            st = float(X_u[i] @ W[vocab.first_index[t]]) if t in vocab.first_index else float("nan")
            rows.append({"method": method, "kind": "correct" if want else "incorrect",
                         "sample_id": eval_df.sample_id.values[i], "rel_path": eval_df.rel_path.values[i],
                         "old": bool(eval_df.old.values[i]), "group": int(groups[i]), "pred_name": p,
                         "target_name": t, "cub_name": eval_df.cub_name.values[i], "cos_pred": sp, "cos_target": st,
                         "image_top5": "; ".join(f"{vocab.names[v]}:{s / 100:.4f}"
                                                 for v, s in zip(topk_u[i], topv_u[i]))})
    return pd.DataFrame(rows)


def refinement_changes(eval_df: pd.DataFrame, before_names, after_names, init_clusters, after_groups) -> pd.DataFrame:
    """Images whose named group changed between fixed-cluster naming (B3) and refinement (C)."""
    b, a = np.asarray(before_names, dtype=object), np.asarray(after_names, dtype=object)
    ch = np.flatnonzero(b != a)
    t = eval_df.target.values
    return pd.DataFrame({"sample_id": eval_df.sample_id.values[ch], "rel_path": eval_df.rel_path.values[ch],
                         "old": eval_df.old.values[ch], "initial_cluster": np.asarray(init_clusters)[ch],
                         "name_before_B3": b[ch], "name_after_C": a[ch], "final_group": np.asarray(after_groups)[ch],
                         "target_name": t[ch], "correct_before": b[ch] == t[ch], "correct_after": a[ch] == t[ch]})


def fixed_cluster_table(labels_u, comp: dict, eval_df: pd.DataFrame, vocab, cub_display: dict) -> pd.DataFrame:
    """One row per starting cluster: size, ground-truth majority and purity, and each fixed-membership method's
    name with its evidence (A: top mean similarities; B2/B3: top votes)."""
    labels_u = np.asarray(labels_u)
    rows = []
    for c in sorted(set(labels_u.tolist())):
        m = labels_u == c
        sub = eval_df[m]
        vc = sub.src.value_counts()
        maj = int(vc.index[0])
        maj_t = sub.target[sub.src == maj].iloc[0]
        row = {"mode": comp["mode"], "cluster": c, "size": int(m.sum()), "gt_majority_src": maj,
               "gt_majority_cub_name": cub_display[maj], "gt_majority_target": maj_t,
               "purity": float(vc.iloc[0] / m.sum()), "n_classes": int(len(vc)), "old_fraction": float(sub.old.mean())}
        for key, r in comp["methods"].items():
            if not r["fixed_memberships"]:
                continue
            name = r["cluster_names"].get(c)
            row[f"{key}:name"] = name
            row[f"{key}:names_majority"] = name == maj_t
            row[f"{key}:n_correct"] = int((sub.target.values == name).sum())
            d = r["detail"]
            dd = d.get("names", d) if isinstance(d, dict) else {}
            if c in dd and "top5" in dd[c]:
                fmt = "{:.4f}" if key.startswith("A_") else "{}"
                row[f"{key}:top5"] = "; ".join(f"{vocab.names[v]}:" + fmt.format(x) for v, x in dd[c]["top5"])
        rows.append(row)
    return pd.DataFrame(rows)


def coherent_wrong_long(ft: pd.DataFrame, min_purity: float = 0.8, min_size: int = 5) -> pd.DataFrame:
    """Coherent clusters (purity >= min_purity, size >= min_size) whose name is not the majority class's name."""
    out = []
    for key in [c[:-len(":name")] for c in ft.columns if c.endswith(":name")]:
        sel = ft[(ft.purity >= min_purity) & (ft["size"] >= min_size) & (~ft[f"{key}:names_majority"].astype(bool))]
        for _, r in sel.iterrows():
            out.append({"mode": r["mode"], "method": key, "cluster": r.cluster, "size": r["size"],
                        "purity": r.purity, "gt_majority_cub_name": r.gt_majority_cub_name,
                        "gt_majority_target": r.gt_majority_target, "pred_name": r[f"{key}:name"],
                        "evidence_top5": r.get(f"{key}:top5")})
    return pd.DataFrame(out).sort_values(["mode", "method", "purity", "size"], ascending=[True, True, False, False]) \
        if out else pd.DataFrame(columns=["mode", "method", "cluster", "size", "purity", "gt_majority_cub_name",
                                          "gt_majority_target", "pred_name", "evidence_top5"])


def markdown_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    """A GitHub markdown table without the optional `tabulate` dependency."""
    def cell(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        return floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v).replace("|", "/")
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"
