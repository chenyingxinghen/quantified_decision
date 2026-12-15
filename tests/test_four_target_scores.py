import json

import numpy as np
import pandas as pd
import pytest

from core.data import four_target_scores as scores
from core.eval.fold_archive import file_sha
from core.models.norm import NormStats


D1, D2 = "2023-01-03", "2023-01-04"
STAGE_COLUMNS = ["stage_SU", "stage_SD", "stage_MU", "stage_MD", "stage_LU", "stage_LD"]


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x)))


@pytest.fixture
def archive(tmp_path, monkeypatch):
    clean, features, models = (tmp_path / name for name in ("clean", "features", "models"))
    for path in (clean, features, models):
        path.mkdir()
    paths = {"clean": clean / "daily_2023.parquet", "features": features / "features_2023.parquet",
             "factors": features / "factors_2023.parquet", "market_panel": features / "market_panel_dev.parquet",
             "industry_panel": features / "industry_panel_dev.parquet"}
    monkeypatch.setattr(scores.cfg, "CLEAN_DIR", clean)
    monkeypatch.setattr(scores.cfg, "FEATURES_DIR", features)
    monkeypatch.setattr(scores.cfg, "MARKET_FEATURE_PANEL", paths["market_panel"])
    monkeypatch.setattr(scores.cfg, "INDUSTRY_FEATURE_PANEL", paths["industry_panel"])
    monkeypatch.setattr(scores.artifact, "ROOT", models)
    monkeypatch.setattr(scores, "_RANK_BLOCK", 2)

    base = pd.DataFrame([
        (D2, "000003", 1, "C39电子", D1), (D1, "000004", 1, "B01无分数", D1),
        (D1, "000002", 1, "C38设备", "2022-10-01"), (D1, "000001", 1, "C38设备", D1),
        (D1, "000006", 1, "C39无asof", None), (D1, "000009", 0, "C38设备", D2),
    ], columns=["date", "code", "is_tradable", "industry_name", "ind_asof_date"])
    base.to_parquet(paths["clean"], index=False)
    stock = base[["date", "code"]]
    ids = stock["code"].astype(int)
    stock.assign(price=ids / 10).iloc[::-1].to_parquet(paths["features"], index=False)
    stock.assign(extra=ids).to_parquet(paths["factors"], index=False)
    pd.DataFrame({"date": [D2, "2024-01-02", D1], "mkt": [-2., 100., 3.]}).to_parquet(
        paths["market_panel"], index=False)
    pd.DataFrame([
        (D2, "C39", 24., 10.), (D1, "C45", 9., 22.), (D2, "C45", 21., 16.),
        (D1, "C38", 3., 14.), (D1, "C39", 6., 24.), (D2, "C38", 18., 19.),
        ("2024-01-02", "C39", 100., 100.),
    ], columns=["date", "industry", "level", "other"]).to_parquet(paths["industry_panel"], index=False)

    specs = {
        "rank": ("lightgbm", ["extra", "price"], dict(ruler="causal", label="energy_raw", rounds=300, n_trees=300)),
        "market": ("torch", ["mkt"], {}),
        "industry": ("torch", ["level", "other"], {"scheme": "coarse"}),
        "stage": ("torch", ["stage_input"], dict(label="keypoint_v2", scales=["S", "M", "L"],
                                                  classes=["N", "U", "D"], rows={"val": 4})),
    }
    bundles = {}
    for role, (backend, cols, manifest) in specs.items():
        model, stamps = scores._SEALED[role]
        bundle = models / model / f"{model}_7_{stamps[7]}"
        bundle.mkdir(parents=True)
        bundles[role] = bundle
        (bundle / ("model.txt" if role == "rank" else "model.pt")).write_bytes(role.encode())
        (bundle / "manifest.json").write_text(json.dumps(dict(manifest, seed=7, model=model,
                                                               backend=backend, features=len(cols))), encoding="utf-8")
        zeros, ones = np.zeros(len(cols)), np.ones(len(cols))
        norm = NormStats(zeros, ones, zeros, ones)
        (bundle / "norm.json").write_text(json.dumps(dict(features=cols, stats=norm.to_dict())), encoding="utf-8")

    paths["stage_val_index"] = bundles["stage"] / "val_index.parquet"
    paths["stage_val_logp"] = bundles["stage"] / "val_logp.npy"
    pd.DataFrame([(D2, "000003"), ("2024-01-02", "000007"), (D1, "000009"), (D1, "000002")],
                 columns=["date", "code"]).to_parquet(paths["stage_val_index"], index=False)
    row = np.array([-.1, -4, -7, -.2, -3, -5, -.3, -2, -1])
    np.save(paths["stage_val_logp"], np.stack([row * i for i in (1, 2, 3, 4)]).astype(np.float16))

    calls = {"rank": []}

    class Booster:
        def num_trees(self):
            return 300

        def num_feature(self):
            return 2

        def predict(self, x, *, num_threads):
            assert num_threads == 4
            calls["rank"].append(x.copy())
            return 8 * x[:, 0] + x[:, 1]

    def load_bundle(path):
        assert path != bundles["stage"], "stage must use sealed predictions without replaying weights"
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        norm = json.loads((path / "norm.json").read_text(encoding="utf-8"))
        return {"manifest": manifest, "norm": NormStats.from_dict(norm["stats"]), "features": norm["features"],
                "backend": manifest["backend"], "booster": Booster()}

    def predict(model, x, *, device):
        calls[model] = (x.copy(), device)
        return x[:, 0]

    monkeypatch.setattr(scores.artifact, "load_bundle", load_bundle)
    monkeypatch.setattr(scores.artifact, "build_transformer_from_bundle", lambda b: b["manifest"]["model"])
    monkeypatch.setattr(scores, "predict", predict)
    return paths, bundles, calls


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_build_signals_preserves_universe_and_alignment(archive, device):
    paths, bundles, calls = archive
    frame, meta = scores.build_signals(2023, 7, device=device)
    assert list(frame.columns) == ["date", "code", "rank", "industry", "market", *STAGE_COLUMNS]
    assert list(frame[["date", "code"]].itertuples(index=False, name=None)) == [
        (D1, "000001"), (D1, "000002"), (D1, "000004"), (D1, "000006"), (D2, "000003")]
    assert [len(block) for block in calls["rank"]] == [2, 2, 1]
    ids = np.array([1, 2, 4, 6, 3])
    np.testing.assert_allclose(frame["rank"], 8 * _sigmoid(ids) + _sigmoid(ids / 10))
    np.testing.assert_allclose(frame["market"], _sigmoid([3, 3, 3, 3, -2]))
    np.testing.assert_allclose(frame["industry"], [-2/3, -2/3, np.nan, np.nan, 2/3])
    raw = [[3, -5], [3, 2], [0, 1], [-3, -6], [0, 4], [-3, 4]]
    np.testing.assert_allclose(calls["industry"][0], _sigmoid(raw))
    assert calls["industry"][1] == calls["market"][1] == device

    logp = np.load(paths["stage_val_logp"]).astype(np.float32).reshape(4, 3, 3)
    expected = np.full((5, 6), np.nan, dtype=np.float32)
    expected[[4, 1]] = (logp[[0, 3], :, 1:] - logp[[0, 3], :, :1]).reshape(2, 6)
    assert frame[STAGE_COLUMNS].to_numpy().dtype == np.float32
    np.testing.assert_array_equal(frame[STAGE_COLUMNS].to_numpy(), expected)

    assert meta["bundles"] == {role: path.as_posix() for role, path in bundles.items()}
    assert meta["coverage"] == {"rows": 5, "days": 2, "rank_rows": 5, "market_days": 2,
                                "market_rows": 5, "industry_panel_rows": 6, "industry_rows": 3,
                                "industry_missing_rows": 2, "stage_rows": 2, "stage_missing_rows": 3}
    bound_files = [
        ("weights", "rank", bundles["rank"] / "model.txt"),
        ("norms", "industry", bundles["industry"] / "norm.json"),
        ("manifests", "stage", bundles["stage"] / "manifest.json"),
        *(("score_inputs", name, path) for name, path in paths.items()),
    ]
    for group, name, path in bound_files:
        assert meta["binding"][group][name] == {"path": path.as_posix(), "sha256": file_sha(path)}
    assert json.loads(json.dumps(meta, allow_nan=False)) == meta


def test_market_same_count_wrong_dates_rejected(archive):
    paths, _, _ = archive
    path = paths["market_panel"]
    panel = pd.read_parquet(path).replace({"date": {D2: "2023-01-05"}})
    panel.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="market dates"):
        scores.build_signals(2023, 7)


def test_future_industry_asof_rejected(archive):
    paths, _, _ = archive
    path = paths["clean"]
    panel = pd.read_parquet(path)
    panel.loc[panel["code"].eq("000001"), "ind_asof_date"] = D2
    panel.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="ind_asof_date > T"):
        scores.build_signals(2023, 7)


@pytest.mark.parametrize("fault, message", [("collision", "ambiguous"), ("duplicate", "duplicate key"),
                                             ("missing", "missing 1 tradable keys")])
def test_rank_requires_unambiguous_full_key_coverage(archive, fault, message):
    paths, _, _ = archive
    path = paths["factors"]
    panel = pd.read_parquet(path)
    if fault == "collision":
        panel = panel.assign(price=0)
    elif fault == "duplicate":
        panel = pd.concat([panel, panel.iloc[:1]], ignore_index=True)
    else:
        panel = panel.iloc[1:]
    panel.to_parquet(path, index=False)
    with pytest.raises(ValueError, match=message):
        scores.build_signals(2023, 7)


@pytest.mark.parametrize("role, field, value", [
    ("rank", "ruler", "legacy"), ("rank", "n_trees", 299),
    ("stage", "classes", ["N", "D", "U"]), ("stage", "scales", ["M", "S", "L"]),
    ("stage", "label", "keypoint_v2_causal"),
])
def test_rejects_wrong_manifest(archive, role, field, value):
    _, bundles, _ = archive
    path = bundles[role] / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(dict(manifest, **{field: value})), encoding="utf-8")
    with pytest.raises(ValueError, match=f"manifest {field}"):
        scores.build_signals(2023, 7)


@pytest.mark.parametrize("shrink, message", [(True, "do not align"), (False, "non-finite stage log odds")])
def test_stage_rejects_invalid_score_array(archive, shrink, message):
    paths, _, _ = archive
    path = paths["stage_val_logp"]
    values = np.load(path)
    values[0, 0] = np.nan
    np.save(path, values[:-1] if shrink else values)
    with pytest.raises(ValueError, match=message):
        scores.build_signals(2023, 7)


@pytest.mark.parametrize("year, seed, device, invalid", [(2025, 7, "cpu", "year"), (2023, 8, "cpu", "seed"),
                                                           (2024, 27, "auto", "device")])
def test_rejects_unregistered_arguments(year, seed, device, invalid):
    with pytest.raises(ValueError, match=invalid):
        scores.build_signals(year, seed, device=device)
