"""Retrieval backend tests on a synthetic cache and a tiny RANDOM-INIT checkpoint.

    python -m unittest tests.test_retrieval_backend -v

Checks plumbing only (no accuracy claims): hash-checked model reuse, preprocessing
equivalence, database build/search, exclusion, prediction fusion and every API route.
"""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.retrieval import models as M
from src.retrieval.data import ids_json_sha256
from src.retrieval.database import (EmbeddingDatabase, PredictionSettings, RetrievalService, build_database,
                                    knn_vote)
from src.retrieval.preprocess import (SketchInputError, normalize_stroke3, prepare_input, rdp,
                                      stroke3_to_polylines)

REPO = Path(__file__).resolve().parents[1]
CATS = ["circle", "line", "square", "zigzag"]


def shape(c, rng):
    n = int(rng.integers(12, 40))
    t = np.linspace(0, 1, n)
    if c == 0:
        xy = np.c_[np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)] * 100
    elif c == 1:
        xy = np.c_[t, 0.1 * t] * 200
    elif c == 2:
        xy = np.array([[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]], float).repeat(max(1, n // 5), 0)
    else:
        xy = np.c_[t * 200, 40 * (np.arange(n) % 2)]
    xy = xy + rng.normal(0, 2, xy.shape)
    pen = np.zeros(len(xy)); pen[-1] = 1
    absolute = np.c_[xy, pen]
    s3 = absolute[1:].copy(); s3[:, :2] = np.diff(absolute[:, :2], axis=0)
    return normalize_stroke3(s3)


def write_split(root: Path, split: str, per_class: int, rng):
    folder = root / split
    folder.mkdir(parents=True)
    seqs, labels, ids = [], [], []
    for c, name in enumerate(CATS):
        for i in range(per_class):
            seqs.append(shape(c, rng)); labels.append(c); ids.append(f"{name}/full/{split}/{i}")
    lengths = np.array([len(s) for s in seqs])
    np.save(folder / "points.npy", np.concatenate(seqs).astype(np.float32))
    np.save(folder / "offsets.npy", np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))
    np.save(folder / "labels.npy", np.array(labels, dtype=np.int64))
    with gzip.open(folder / "sample_ids.txt.gz", "wt", encoding="utf-8") as f:
        f.write("".join(s + "\n" for s in ids))
    (folder / "metadata.json").write_text(json.dumps(dict(categories=CATS, sample_ids_json_sha256=ids_json_sha256(ids))))


class RetrievalBackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        rng = np.random.default_rng(0)
        cls.cache = root / "cache"
        write_split(cls.cache, "train", 15, rng)
        write_split(cls.cache, "valid", 4, rng)
        torch.manual_seed(0)
        ns = M._transformer_namespace()
        cfg = dict(dim=32, heads=2, layers=1, ff_dim=64, dropout=0.1, max_length=250)
        net = ns["SketchClassifier"](len(CATS), **cfg)
        cls.ckpt = root / "tiny_random_init.pt"
        torch.save(dict(config=cfg, model_state=net.state_dict(), epoch=0), cls.ckpt)
        cls.model = M.load_model(cls.ckpt, device="cpu")
        cls.db_dir = root / "db"
        build_database(cls.model, cls.cache, cls.db_dir, verify=False)
        cls.service = RetrievalService(str(cls.ckpt), str(cls.db_dir), device="cpu",
                                       settings=PredictionSettings(knn_k=5, knn_temperature=0.05, fusion_alpha=0.5))

    @classmethod
    def tearDownClass(cls):
        from src.api import app as api_module

        api_module.SERVICE = None
        cls.service = None
        cls.tmp.cleanup()

    def test_model_reuse_and_embedding(self):
        self.assertEqual(self.model.architecture, "stroke3_transformer")
        self.assertEqual(self.model.embedding_dim, 32)
        x = torch.zeros(2, 10, 3); x[:, :, 0] = 1
        emb = self.model.embed(x, torch.tensor([10, 4]))
        self.assertEqual(tuple(emb.shape), (2, 32))
        # embedding feeds the head exactly as the classifier forward does
        torch.testing.assert_close(self.model.classify_from_embedding(emb),
                                   self.model.module(x, torch.tensor([10, 4])))

    def test_padding_invariance(self):
        s = torch.from_numpy(shape(0, np.random.default_rng(3)))[None]
        a = self.model.embed(s, torch.tensor([s.shape[1]]))
        padded = torch.cat([s, torch.randn(1, 7, 3)], 1)
        b = self.model.embed(padded, torch.tensor([s.shape[1]]))
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    def test_preprocessing(self):
        pts = np.c_[np.linspace(0, 100, 50), np.zeros(50)]
        self.assertEqual(len(rdp(pts, 2.0)), 2)
        s3, info = prepare_input({"format": "points", "strokes": [[[0, 0], [10, 0], [10, 10]], [[20, 20], [30, 30]]]})
        self.assertEqual(s3.shape, (4, 3))
        np.testing.assert_array_equal(s3[:, 2], [0, 1, 0, 1])
        # QuickDraw ndjson layout gives the same result
        s3q, _ = prepare_input({"format": "quickdraw", "strokes": [[[0, 10, 10], [0, 0, 10]], [[20, 30], [20, 30]]]})
        np.testing.assert_allclose(s3, s3q)
        # scale invariance: same drawing at 3x size
        s3b, _ = prepare_input({"format": "points", "strokes": [[[0, 0], [30, 0], [30, 30]], [[60, 60], [90, 90]]]})
        np.testing.assert_allclose(s3, s3b, atol=1e-5)
        # polyline round trip (no RDP) reproduces the stroke-3 rows
        lines = stroke3_to_polylines(s3, normalize_unit=False)
        self.assertEqual(sum(len(l) for l in lines), len(s3) + 1)
        with self.assertRaises(SketchInputError):
            prepare_input({"format": "points", "strokes": [[[1, 1]]]})
        long = [[[float(i), float((i * 37) % 101)] for i in range(600)]]
        s3l, infol = prepare_input({"format": "points", "strokes": long})
        self.assertLessEqual(len(s3l), 250)

    def test_preprocessing_matches_prepared_shards(self):
        raw = REPO / "data/sketchrnn/cat.full.npz"
        prepared = REPO / "data/processed_full_3cat_test/cat/test.npz"
        if not (raw.is_file() and prepared.is_file()):
            self.skipTest("local Sketch-RNN cat archive / prepared shard not present")
        src = np.load(raw, allow_pickle=True, encoding="latin1")["test"]
        p = np.load(prepared)
        for i in range(0, len(src), 499):
            np.testing.assert_array_equal(normalize_stroke3(src[i]), p["points"][p["offsets"][i]:p["offsets"][i + 1]])

    def test_database_and_self_retrieval(self):
        db = EmbeddingDatabase(self.db_dir)
        self.assertEqual(len(db), 60)
        np.testing.assert_allclose(np.linalg.norm(db.emb.numpy(), axis=1), 1, atol=1e-5)
        # a database sketch sent back in model space retrieves itself first
        j = 17
        a, b = self.service.split.offsets[j], self.service.split.offsets[j + 1]
        payload = {"format": "stroke3", "strokes": np.asarray(self.service.split.points[a:b]).tolist()}
        emb, _, _ = self.service.encode(payload)
        res = self.service.retrieve(emb, 5)
        self.assertEqual(res[0]["id"], db.ids[j])
        self.assertAlmostEqual(res[0]["similarity"], 1.0, places=4)
        self.assertEqual([r["rank"] for r in res], [1, 2, 3, 4, 5])
        self.assertTrue(all(res[i]["similarity"] >= res[i + 1]["similarity"] for i in range(4)))
        pred, res_q = self.service.query(emb, 5, 5)
        self.assertEqual(res_q, res)
        self.assertEqual(pred, self.service.predict(emb, 5))
        res_ex = self.service.retrieve(emb, 5, exclude_ids=[db.ids[j]])
        self.assertNotIn(db.ids[j], [r["id"] for r in res_ex])
        self.assertEqual(len(res_ex), 5)

    def test_knn_vote(self):
        lab = np.array([[1, 1, 2, 0]]); sim = np.array([[0.9, 0.8, 0.7, 0.1]])
        d = knn_vote(lab, sim, 3, 3, None)
        np.testing.assert_allclose(d[0], [0, 2 / 3, 1 / 3])
        d = knn_vote(lab, sim, 3, 4, 0.05)
        self.assertAlmostEqual(d.sum(), 1.0)
        self.assertEqual(int(d.argmax()), 1)

    def test_checkpoint_mismatch_refused(self):
        torch.manual_seed(1)
        ckpt = M.load_checkpoint(self.ckpt)
        net = M._transformer_namespace()["SketchClassifier"](len(CATS), **ckpt["config"])
        other = Path(self.tmp.name) / "other.pt"
        torch.save(dict(config=ckpt["config"], model_state=net.state_dict()), other)
        with self.assertRaises(ValueError):
            RetrievalService(str(other), str(self.db_dir), device="cpu")

    def test_api(self):
        from fastapi.testclient import TestClient
        from src.api.app import create_app
        client = TestClient(create_app(config={}, service=self.service))
        self.assertEqual(client.get("/health").json()["database_size"], 60)
        self.assertEqual(client.get("/categories").json()["categories"], CATS)
        self.assertIn("model", client.get("/info").json())
        drawing = {"strokes": [[[0, 0], [50, 5], [100, 0], [150, 5], [200, 0]]]}
        r = client.post("/retrieve", json=drawing)
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(len(body["results"]), 5)
        self.assertIn("strokes", body["results"][0])
        r = client.post("/predict", json={**drawing, "top_n": 3}).json()
        self.assertEqual(len(r["prediction"]["classifier"]), 3)
        self.assertIn(r["prediction"]["label"], CATS)
        self.assertAlmostEqual(sum(x["score"] for x in client.post("/predict", json={**drawing, "top_n": 4})
                                   .json()["prediction"]["knn"]), 1.0, places=4)
        q = client.post("/query", json={**drawing, "k": 3, "include_strokes": False}).json()
        self.assertEqual(len(q["results"]), 3)
        self.assertNotIn("strokes", q["results"][0])
        self.assertIn("latency_ms", q)
        sid = q["results"][0]["id"]
        self.assertEqual(client.get(f"/sketch/{sid}").json()["id"], sid)
        self.assertEqual(client.get("/sketch/nope/full/train/0").status_code, 404)
        # Anson's frontend contract (frontend/backend.py build_request)
        s3, _ = prepare_input(drawing)
        req = {"format": "stroke3", "points": s3.tolist(), "length": len(s3), "top_k": 4}
        c = client.post("/classify", json=req)
        self.assertEqual(c.status_code, 200, c.text)
        c = c.json()
        self.assertEqual(len(c["predictions"]), 4)
        self.assertEqual(set(c["predictions"][0]), {"label", "score"})
        self.assertEqual(len(c["neighbors"]), 4)
        self.assertEqual(len(c["neighbors"][0]["points"][0]), 3)
        same = client.post("/query", json={"strokes": s3.tolist(), "format": "stroke3", "k": 4, "top_n": 4}).json()
        self.assertEqual([n["id"] for n in c["neighbors"]], [r["id"] for r in same["results"]])
        self.assertEqual(c["predictions"][0]["label"], same["prediction"]["label"])
        self.assertEqual(client.post("/classify", json={**req, "length": 99}).status_code, 422)
        self.assertEqual(client.post("/query", json={"strokes": [[[1, 1]]]}).status_code, 422)
        self.assertEqual(client.post("/query", json={"strokes": [], "format": "points"}).status_code, 422)
        self.assertEqual(client.post("/query", json={"strokes": [[1, 2, 3]], "format": "bogus"}).status_code, 422)


def write_geometry5_cache(root: Path, per_class: dict, rng):
    """Anson's memmap layout: points [N,5] via his geometry5(), ids.npy, manifest.json."""
    from experiments.geometry_ablation.data import geometry5
    from src.retrieval.data import COORDINATE_SCALE
    for split, n in per_class.items():
        folder = root / split
        folder.mkdir(parents=True)
        seqs, labels, ids = [], [], []
        for c, name in enumerate(CATS):
            for i in range(n):
                seqs.append(geometry5(shape(c, rng), COORDINATE_SCALE)); labels.append(c)
                ids.append(f"{name}/full/{split}/{i}")
        lengths = np.array([len(s) for s in seqs])
        np.save(folder / "points.npy", np.concatenate(seqs).astype(np.float32))
        np.save(folder / "offsets.npy", np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))
        np.save(folder / "labels.npy", np.array(labels, dtype=np.int64))
        np.save(folder / "ids.npy", np.array(ids, dtype="<U100"))
    (root / "manifest.json").write_text(json.dumps(dict(
        categories=CATS, coordinate_scale=COORDINATE_SCALE,
        input_columns=["dx", "dy", "pen_up", "centered_x", "centered_y"])))


class Geometry5BackendTest(unittest.TestCase):
    """Same API on Anson's Geometry5 architecture (tiny random-init weights)."""

    @classmethod
    def setUpClass(cls):
        from experiments.geometry_followup.models import Classifier
        from src.retrieval.data import COORDINATE_SCALE
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.cache = root / "g5cache"
        write_geometry5_cache(cls.cache, {"train": 15, "valid": 4}, np.random.default_rng(1))
        torch.manual_seed(0)
        cfg = dict(width=32, depth=1, heads=2, ff_dim=64, dropout=0.1, name="tiny_geometry5", zero_xy=False)
        net = Classifier(cfg, classes=len(CATS))
        cls.ckpt = root / "tiny_geometry5_random_init.pt"
        torch.save(dict(model_state=net.state_dict(), config=cfg, classes=CATS,
                        coordinate_scale=COORDINATE_SCALE, epoch=0), cls.ckpt)
        cls.model = M.load_model(cls.ckpt, device="cpu")
        cls.db_dir = root / "g5db"
        build_database(cls.model, cls.cache, cls.db_dir, verify=False)
        cls.service = RetrievalService(str(cls.ckpt), str(cls.db_dir), device="cpu",
                                       settings=PredictionSettings(knn_k=5, knn_temperature=0.05, fusion_alpha=0.5))

    @classmethod
    def tearDownClass(cls):
        from src.api import app as api_module
        api_module.SERVICE = None
        cls.tmp.cleanup()

    def test_architecture_and_live_features(self):
        self.assertEqual(self.model.architecture, "geometry5_transformer")
        self.assertEqual(self.model.classes, CATS)
        split = self.service.split
        x5, lengths, _ = split.batch(np.arange(0, 60, 7))
        # live queries arrive as 3 columns; the model must rebuild Anson's centered x/y exactly
        torch.testing.assert_close(self.model.embed(x5[:, :, :3].contiguous(), lengths),
                                   self.model.embed(x5, lengths), atol=1e-5, rtol=1e-5)

    def test_self_retrieval_and_api(self):
        from fastapi.testclient import TestClient
        from src.api.app import create_app
        split, db = self.service.split, self.service.db
        j = 23
        a, b = split.offsets[j], split.offsets[j + 1]
        s3 = np.asarray(split.points[a:b, :3])
        client = TestClient(create_app(config={}, service=self.service))
        q = client.post("/query", json={"format": "stroke3", "strokes": s3.tolist(), "k": 5}).json()
        self.assertEqual(q["results"][0]["id"], db.ids[j])
        self.assertAlmostEqual(q["results"][0]["similarity"], 1.0, places=4)
        self.assertEqual(len(q["results"][0]["strokes"]), int(s3[:, 2].sum()) + (s3[-1, 2] == 0))
        c = client.post("/classify", json={"format": "stroke3", "points": s3.tolist(), "length": len(s3),
                                            "top_k": 3}).json()
        self.assertEqual(c["neighbors"][0]["id"], db.ids[j])
        self.assertEqual(len(c["neighbors"][0]["points"][0]), 3)  # stroke-3 for the frontend, not 5 columns
        self.assertIn(c["predictions"][0]["label"], CATS)
        r = client.post("/query", json={"strokes": [[[0, 0], [40, 10], [80, 0]], [[10, 30], [70, 30]]]})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(client.get("/health").json()["model"], "geometry5_transformer")


if __name__ == "__main__":
    unittest.main()


class CenteredXYBackendTest(unittest.TestCase):
    """Sihui's stroke3_centered_xy_v1 Transformer (her notebook code, tiny random-init weights)."""

    @classmethod
    def setUpClass(cls):
        from src.retrieval.data import COORDINATE_SCALE
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.cache = root / "g5cache"
        write_geometry5_cache(cls.cache, {"train": 15, "valid": 4}, np.random.default_rng(2))
        ns = M._centered_namespace()
        cfg = dict(layers=1, dim=32, heads=2, ff_dim=64, ff_layers=2, dropout=0.1, attention_dropout=0.0,
                   max_length=250, representation="stroke3_centered_xy_v1", input_dim=5,
                   coordinate_scale=COORDINATE_SCALE)
        torch.manual_seed(0)
        net = ns["SketchClassifier"](len(CATS), **{k: cfg[k] for k in M.TRANSFORMER_KEYS})
        cls.ns, cls.cfg, cls.state = ns, cfg, net.state_dict()
        cls.ckpt = root / "tiny_centered_random_init.pt"
        torch.save(dict(model_state=cls.state, config=cfg, epoch=0, best_acc=0.0), cls.ckpt)
        cls.model = M.load_model(cls.ckpt, device="cpu")
        cls.db_dir = root / "db"
        build_database(cls.model, cls.cache, cls.db_dir, verify=False)
        cls.service = RetrievalService(str(cls.ckpt), str(cls.db_dir), device="cpu",
                                       settings=PredictionSettings(knn_k=5, knn_temperature=0.05, fusion_alpha=0.5))

    @classmethod
    def tearDownClass(cls):
        from src.api import app as api_module
        api_module.SERVICE = None
        cls.tmp.cleanup()

    def test_inferred_and_live_input_equals_notebook_features(self):
        self.assertEqual(self.model.architecture, "stroke3_centered_xy_transformer")
        x5, lengths, _ = self.service.split.batch(np.arange(0, 60, 7))
        x3 = x5[:, :, :3].contiguous()
        # her add_centered_coordinates on the 3 columns reproduces the cached 5 columns (Anson's geometry5)
        torch.testing.assert_close(self.ns["add_centered_coordinates"](x3, lengths, self.cfg["coordinate_scale"]),
                                   x5, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(self.model.embed(x3, lengths), self.model.embed(x5, lengths), atol=1e-5, rtol=1e-5)

    def test_unsupported_config_is_rejected(self):
        for bad in ({"ff_layers": 3}, {"attention_dropout": 0.1}, {"coordinate_scale": 0.2}):
            path = Path(self.tmp.name) / "bad.pt"
            torch.save(dict(model_state=self.state, config={**self.cfg, **bad}), path)
            with self.assertRaises(ValueError):
                M.load_model(path, device="cpu")

    def test_self_retrieval_through_api(self):
        from fastapi.testclient import TestClient
        from src.api.app import create_app
        split = self.service.split
        j = 31
        s3 = np.asarray(split.points[split.offsets[j]:split.offsets[j + 1], :3])
        client = TestClient(create_app(config={}, service=self.service))
        r = client.post("/query", json={"format": "stroke3", "strokes": s3.tolist(), "k": 5, "include_strokes": True})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["results"][0]["id"], self.service.db.ids[j])
        c = client.post("/classify", json={"format": "stroke3", "points": s3.tolist(), "length": len(s3), "top_k": 5})
        self.assertEqual(c.status_code, 200)
        self.assertEqual(len(c.json()["neighbors"]), 5)
