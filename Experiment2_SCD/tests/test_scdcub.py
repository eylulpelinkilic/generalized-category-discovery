"""Synthetic tests of Experiment2_SCD/scdcub.py (software behaviour only; no research numbers)."""
import io
import json
import sys
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "SCD"))

import scdcub  # noqa: E402
from scd.naming import NamingConfig, reassign  # noqa: E402
from scd.vocabulary import Vocabulary  # noqa: E402


def unit(x):
    x = np.asarray(x, np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def fake_meta(n_classes=4, per_class=6):
    rows = []
    i = 1
    for c in range(n_classes):
        for k in range(per_class):
            rows.append({"img_id": i, "filepath": f"{c:03d}.C{c}/img{k}.jpg", "target": c + 1,
                         "is_training_img": int(k < per_class - 2)})
            i += 1
    df = pd.DataFrame(rows)
    df["src"] = df.target - 1
    df["sample_id"] = "cub:" + df.img_id.astype(str)
    df["rel_path"] = "images/" + df.filepath
    return df


class TestSplit(unittest.TestCase):
    def test_rows_follow_gcd_subsample_and_order(self):
        meta = fake_meta()
        rows = scdcub.scd_rows(meta, [0, 2])
        train = meta[meta.is_training_img == 1].reset_index(drop=True)
        cand = train[train.src.isin({0, 2})].reset_index(drop=True)
        np.random.seed(0)
        pick = np.random.choice(range(len(cand)), replace=False, size=(int(0.5 * len(cand)),))
        lab_ids = set(cand.sample_id[np.sort(pick)])
        self.assertEqual(set(rows.sample_id[rows.mask_lab]), lab_ids)
        n_lab = int(rows.mask_lab.sum())
        self.assertTrue(rows.mask_lab.values[:n_lab].all() and not rows.mask_lab.values[n_lab:].any())
        # each block keeps data-frame order
        for block in (rows[rows.mask_lab], rows[~rows.mask_lab]):
            self.assertEqual(block.img_id.tolist(), sorted(block.img_id.tolist()))
        self.assertEqual(rows.mask_cls.tolist(), rows.src.isin({0, 2}).tolist())

    def test_verify_rows_detects_a_swap(self):
        meta = fake_meta()
        rows = scdcub.scd_rows(meta, [0, 2])
        authors = {"targets": rows.src.values.astype(float), "mask_lab": rows.mask_lab.values,
                   "mask_cls": rows.mask_cls.values}
        man = pd.DataFrame({"sample_id": rows.sample_id,
                            "gcd_membership": np.where(rows.mask_lab, "labelled", "unlabelled")})
        self.assertTrue(scdcub.verify_rows(rows, authors, man)["passed"])
        self.assertTrue(scdcub.verify_rows(rows, authors, None)["passed"])
        bad = dict(authors, targets=authors["targets"][::-1].copy())
        self.assertFalse(scdcub.verify_rows(rows, bad, man)["passed"])
        man2 = man.copy()
        man2.loc[0, "gcd_membership"] = "unlabelled"
        self.assertFalse(scdcub.verify_rows(rows, authors, man2)["passed"])

    def test_smoke_subset_keeps_order(self):
        meta = fake_meta()
        rows = scdcub.scd_rows(meta, [0, 2])
        sel, k, n = scdcub.smoke_subset(rows, [0, 2], [1, 3], 1, 1)
        self.assertEqual((k, n), ([0], [1]))
        self.assertEqual(set(rows[sel].src), {0, 1})


class TestVocabulary(unittest.TestCase):
    def test_embed_text_is_authors_form(self):
        self.assertEqual(scdcub.embed_text("Black-footed Albatross"), "black_footed albatross")

    def test_wiki_normalisation_and_official_mapping(self):
        raw = ["Black-footed albatross", "Laysan albatross", "Least auklet", "Crested auklet", "Parakeet auklet"]
        vocab = Vocabulary(raw, source="test", rule="wiki")
        self.assertEqual(vocab.names[0], "black_footed_albatross")
        rng = np.random.RandomState(0)
        W = unit(rng.randn(5, 8))
        cub = {0: "black_footed_albatross", 1: "rhinoceros_auklet", 2: "crested_auklet"}
        q = unit(W[4] + 0.01)        # the missing name is closest to column 4 ("parakeet_auklet")

        def tw(names):
            self.assertEqual(names, ["rhinoceros_auklet"])
            return q[None]

        target, df = scdcub.cub_targets(cub, vocab, W, tw)
        self.assertEqual(target, {0: "black_footed_albatross", 1: "parakeet_auklet", 2: "crested_auklet"})
        self.assertFalse(df.set_index("src").loc[1, "in_vocabulary"])

    def test_mapping_never_picks_another_cub_name(self):
        vocab = Vocabulary(["A", "B", "C"], source="t", rule="wiki")
        W = unit(np.eye(3))
        target, _ = scdcub.cub_targets({0: "a", 1: "z"}, vocab, W, lambda ns: unit([[1.0, 0.1, 0.0]]))
        self.assertEqual(target[1], "b")         # "a" is a CUB name, excluded from the candidates


class TestNaming(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(1)
        self.vocab = Vocabulary([f"Bird {i}" for i in range(8)], source="t", rule="wiki")
        self.W = unit(np.eye(8) + 0.01 * rng.rand(8, 8))
        centres = [0, 1, 2, 3]
        self.labels = np.repeat(np.arange(4), 5)
        self.X = unit(np.stack([self.W[c] + 0.05 * rng.randn(8) for c in np.repeat(centres, 5)]))
        from scd.naming import image_topk
        self.topk, self.topv, _ = image_topk(self.X, self.W, 3)

    def test_mean_similarity_tie_goes_to_lowest_column(self):
        X = unit([[1.0, 1.0, 0.0]])
        W = unit(np.array([[0, 0, 1.0], [1.0, 1.0, 0], [1.0, 1.0, 0]]))
        out = scdcub.mean_similarity_names(X, W, np.array([0]), [0], np.array([0, 1, 2]))
        self.assertEqual(out[0]["v"], 1)

    def test_vote_exclusion(self):
        v = scdcub.vote_names(self.topk, self.labels, [0], 1)
        self.assertEqual(v[0]["v"], 0)
        v2 = scdcub.vote_names(self.topk, self.labels, [0], 1, exclude=[0])
        self.assertNotEqual(v2.get(0, {"v": None})["v"], 0)

    def test_compare_methods_open_and_ptsup(self):
        cfg = NamingConfig(topk_vote=2, num_common_vote=3, num_common_linear=2, max_iter=10)
        o = scdcub.compare_methods(self.X, self.W, self.vocab, self.topk, self.labels, cfg, mode="open")
        for key in ("A_mean_similarity", "B1_vote_top1", "B2_vote_top2", "B3_scd_unique", "C_scd_refine"):
            self.assertIn(key, o["methods"])
            self.assertEqual(len(o["methods"][key]["pred_names"]), len(self.labels))
        self.assertEqual(o["methods"]["A_mean_similarity"]["cluster_names"],
                         {c: f"bird_{c}" for c in range(4)})
        self.assertTrue((o["methods"]["B3_scd_unique"]["groups"] == self.labels).all())
        p = scdcub.compare_methods(self.X, self.W, self.vocab, self.topk, self.labels, cfg, mode="ptsup",
                                   anchor_names={0: "bird_0", 1: "bird_1"}, n_cluster=4, cluster_ids=[0, 1, 2, 3])
        self.assertEqual(p["num_slots"], 2)
        for key in ("A_mean_similarity", "B1_vote_top1", "B3_scd_unique"):
            names = p["methods"][key]["cluster_names"]
            self.assertEqual((names[0], names[1]), ("bird_0", "bird_1"))
            self.assertNotIn(names[2], {"bird_0", "bird_1"})
        moves = p["methods"]["C_scd_refine"]["detail"]["moves"]
        self.assertGreaterEqual(len(moves), 1)
        self.assertIn("images_moved", moves[0])

    def test_reassign_fp16_rounding_creates_first_index_ties(self):
        X = unit([[1.0, 0.0]])
        T = unit(np.array([[1.0, 0.003], [1.0, 0.0]]))
        p32, _ = reassign(X, T, [0, 1])
        p16, ties = reassign(X, T, [0, 1], logit_dtype="float16")
        self.assertEqual(int(p32[0]), 1)
        self.assertEqual((int(p16[0]), ties), (0, 1))


class TestClustering(unittest.TestCase):
    def test_size_min_zero_equals_nearest_centre_flow(self):
        from scd.clustering import constrained_assignment
        rng = np.random.RandomState(0)
        X, C = rng.randn(40, 3), rng.randn(4, 3)
        lab0, _ = constrained_assignment(X, C, 0, 40)
        lab1, _ = constrained_assignment(X, C, 1, 40)       # flow path; a constraint that does not bind
        d = ((X[:, None] - C[None]) ** 2).sum(-1)
        self.assertTrue((lab0 == d.argmin(1)).all())
        if np.bincount(d.argmin(1), minlength=4).min() >= 1:
            self.assertTrue((lab1 == lab0).all())

    def test_css_cache_reuse(self):
        rng = np.random.RandomState(0)
        u, l = rng.randn(30, 4).astype(np.float32), rng.randn(6, 4).astype(np.float32)
        lt = np.array([0, 0, 1, 1, 2, 2])
        with tempfile.TemporaryDirectory() as d:
            kw = dict(k=4, size_min=2, size_max=30, n_init=2, max_iter=3, seed=0)
            a = scdcub.css_kmeans_cached(d, "t", u, l, lt, **kw)
            b = scdcub.css_kmeans_cached(d, "t", u, l, lt, **kw)
            self.assertFalse(a["reused"])
            self.assertTrue(b["reused"])
            self.assertTrue((a["labels_unlabelled"] == b["labels_unlabelled"]).all())
            self.assertEqual(sorted(set(a["labels_labelled"].tolist())), [0, 1, 2])


class TestE1Join(unittest.TestCase):
    def make(self, d, rows, drop=None, dup=False, flip=False):
        d = Path(d)
        (d / "data").mkdir(parents=True)
        clus = d / "gcd" / "seed0_x" / "clustering" / "known_c0_y"
        clus.mkdir(parents=True)
        man = pd.DataFrame({"sample_id": rows.sample_id, "rel_path": rows.rel_path,
                            "gcd_membership": np.where(rows.mask_lab, "labelled", "unlabelled")})
        man.to_csv(d / "data" / "manifest.csv", index=False)
        known = sorted(set(rows.src[rows.mask_cls]))
        others = sorted(set(rows.src) - set(known))
        cls = pd.DataFrame({"class_id": range(len(known) + len(others)), "source_index": known + others,
                            "gcd_status": ["known"] * len(known) + ["novel"] * len(others)})
        cls.to_csv(d / "data" / "classes.csv", index=False)
        cid = dict(zip(cls.source_index, cls.class_id))
        a = pd.DataFrame({"sample_id": rows.sample_id, "cluster_id": rows.src.map(cid),
                          "is_anchor": rows.mask_lab ^ flip, "sq_dist_to_centre": 0.0})
        if drop is not None:
            a = a.drop(index=drop)
        if dup:
            a = pd.concat([a, a.iloc[:1]])
        a.to_csv(clus / "assignments.csv", index=False)
        return {"clustering": clus, "manifest": d / "data" / "manifest.csv", "classes": d / "data" / "classes.csv"}

    def test_clean_join_and_failures(self):
        rows = scdcub.scd_rows(fake_meta(), [0, 2])
        with tempfile.TemporaryDirectory() as d:
            _, chk = scdcub.load_e1_clusters(self.make(d, rows), rows)
            self.assertTrue(chk["passed"], chk)
            self.assertTrue(chk["anchors_in_own_class_cluster"])
        with tempfile.TemporaryDirectory() as d:
            _, chk = scdcub.load_e1_clusters(self.make(d, rows, drop=[3]), rows)
            self.assertFalse(chk["passed"])
            self.assertEqual(chk["n_missing_in_e1"], 1)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(Exception):          # duplicate ids break the one-to-one join
                scdcub.load_e1_clusters(self.make(d, rows, dup=True), rows)
        with tempfile.TemporaryDirectory() as d:
            _, chk = scdcub.load_e1_clusters(self.make(d, rows, flip=True), rows)
            self.assertFalse(chk["passed"])

    def test_identity_rule(self):
        e1 = {"model": {"open_clip_name": "ViT-B-16-quickgelu", "pretrained": "openai"}, "dtype": "float32",
              "preprocess": {"resize": 224}}
        self.assertTrue(scdcub.e1_identity_matches(e1, {"impl": "open_clip", "dtype": "float32"})[0])
        self.assertFalse(scdcub.e1_identity_matches(e1, {"impl": "openai_clip", "dtype": "float16"})[0])


class TestAssets(unittest.TestCase):
    def test_remote_zip_member_and_resolve(self):
        payload = np.random.RandomState(0).bytes(300_000)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("other/a.txt", b"hello")
            zf.writestr("folder/thing.pt", payload)
        blob = buf.getvalue()
        asset = {"filename": "thing.pt", "bytes": len(payload),
                 "crc32": format(zlib.crc32(payload) & 0xFFFFFFFF, "08x"), "zip_id": "x", "zip_bytes": len(blob),
                 "member": "folder/thing.pt", "required": True, "what": "t", "attach": "t"}
        orig = scdcub._range_get
        scdcub._range_get = lambda url, s, e: blob[s:e + 1]
        try:
            with tempfile.TemporaryDirectory() as d:
                scdcub.remote_zip_member(asset, Path(d) / "thing.pt")
                self.assertEqual((Path(d) / "thing.pt").read_bytes(), payload)
                scdcub.ASSETS["_test"] = asset
                inp = Path(d) / "inputs"
                inp.mkdir()
                (inp / "folder.zip").write_bytes(blob)            # attached zip
                r = scdcub.resolve_asset("_test", inp, Path(d) / "dl", allow_download=False)
                self.assertEqual(r["status"], "extracted from attached zip")
                (inp / "folder.zip").unlink()
                (Path(d) / "dl" / "thing.pt").unlink()
                (inp / "thing.pt").write_bytes(payload[:-1])     # wrong size: rejected
                r = scdcub.resolve_asset("_test", inp, Path(d) / "dl", allow_download=False)
                self.assertEqual(r["status"], "missing")
                self.assertIn("thing.pt", r["expected"])
        finally:
            scdcub._range_get = orig
            scdcub.ASSETS.pop("_test", None)


class TestEval(unittest.TestCase):
    def test_score_row_separates_sacc_and_acc(self):
        ev = pd.DataFrame({"src": [0, 0, 1, 1], "target": ["a", "a", "b", "b"], "old": [True, True, False, False]})
        r = scdcub.score_row("b", "m", "x", "v", "c", np.array(["b", "b", "a", "a"], dtype=object),
                             [0, 0, 1, 1], ev, acc_basis="t")
        self.assertEqual(r["sACC_all"], 0.0)
        self.assertEqual(r["ACC_all"], 100.0)            # perfect groups, wrong names
        self.assertEqual(r["ACC_namegroups_all"], 100.0)

    def test_fixed_cluster_table_and_coherent_wrong(self):
        ev = pd.DataFrame({"src": [0] * 6 + [1] * 2, "target": ["a"] * 6 + ["b"] * 2, "old": [True] * 8})
        labels = np.array([0] * 6 + [1] * 2)
        comp = {"mode": "open", "methods": {"A_x": {"fixed_memberships": True, "cluster_names": {0: "b", 1: "b"},
                                                    "detail": {0: {"top5": [(1, 0.3)]}}}}}
        vocab = Vocabulary(["A", "B"], source="t", rule="wiki")
        ft = scdcub.fixed_cluster_table(labels, comp, ev, vocab, {0: "A", 1: "B"})
        self.assertEqual(ft.loc[0, "purity"], 1.0)
        cw = scdcub.coherent_wrong_long(ft, min_purity=0.8, min_size=5)
        self.assertEqual(cw.cluster.tolist(), [0])


if __name__ == "__main__":
    unittest.main()
