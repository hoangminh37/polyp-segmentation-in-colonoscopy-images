import json

import cv2
import numpy as np
import pytest

from package_models import REGISTRY_FILE, build_dummy_release, publish
from src.data import list_pairs, load_arrays


def test_cache_tracks_dataset_and_rejects_missing_pairs(tmp_path):
    root = tmp_path / "raw"
    for name in ("images", "masks"):
        (root / name).mkdir(parents=True)
        cv2.imwrite(str(root / name / "frame.png"), np.zeros((8, 8), np.uint8))
    cache = tmp_path / "cache"
    assert not load_arrays(root, 8, cache)[2].any()
    cv2.imwrite(str(root / "masks/frame.png"), np.full((10, 10), 255, np.uint8))
    assert load_arrays(root, 8, cache)[2].all()
    (root / "masks/frame.png").unlink()
    with pytest.raises(ValueError, match="missing masks"):
        list_pairs(root)


def test_release_failure_preserves_live_weights(tmp_path):
    from src.inference import Registry

    dest = build_dummy_release(tmp_path / "release")
    old = Registry(dest)
    manifest = (dest / REGISTRY_FILE).read_bytes()
    stage = build_dummy_release(tmp_path / "broken")
    (stage / "examples").mkdir()
    with pytest.raises(FileNotFoundError):
        publish(stage, dest, tmp_path / "export")
    assert (dest / REGISTRY_FILE).read_bytes() == manifest

    stage = build_dummy_release(tmp_path / "next-release")
    publish(stage, dest, tmp_path / "export")
    current = Registry(dest)
    assert old.cards["tiny_a"]["file"] != current.cards["tiny_a"]["file"]
    assert old.model("tiny_a") and current.model("tiny_a")
    backup = (dest / current.cards["tiny_a"]["file"]).parent / "previous-registry.json"
    assert json.loads(backup.read_text()) == old.meta


def test_ablations_only_compare_matched_seeds():
    import pandas as pd
    from make_report import group_runs

    runs = pd.DataFrame({"seed": [1, 2, 42, 42], "prefix": ["base", "base", "base", "variant"]})
    assert len(group_runs("main", runs)) == 4
    for group in ("arch", "loss", "optim"):
        assert group_runs(group, runs).seed.tolist() == [42, 42]


def test_existing_run_is_preserved(tmp_path, monkeypatch):
    import sys
    from src.train import main

    folder = tmp_path / "baseline"
    folder.mkdir()
    marker = folder / "config.yaml"
    marker.write_text("previous: true\n")
    monkeypatch.setattr(sys, "argv", ["train", "--name", folder.name, "--out_dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="already exists"):
        main()
    assert marker.read_text() == "previous: true\n"


def test_gate_checks_actual_serving_preprocessing(tmp_path, registry, monkeypatch):
    import package_models
    from src import inference
    from src.config import with_defaults

    root = tmp_path / "custom-data"
    for part in ("images", "masks"):
        (root / part).mkdir(parents=True)
    img = np.random.default_rng(3).integers(0, 256, (80, 96, 3), np.uint8)
    cv2.imwrite(str(root / "images/frame.png"), img)
    cv2.imwrite(str(root / "masks/frame.png"), img[..., 0])
    (tmp_path / "kvasir_test.txt").write_text("frame\n")
    cfg = with_defaults({"data_dir": str(root), "img_size": 64, "split_dir": str(tmp_path)})
    monkeypatch.chdir(tmp_path)
    cards = [{"id": registry.default, "metrics": {"kvasir_test": {"dice": 0.5}}}]
    assert package_models.release_gate(registry, cards, [], 1, cfg) == {}
    original = inference.preprocess_image
    monkeypatch.setattr(inference, "preprocess_image", lambda rgb, size: original(rgb, size) * 0)
    with pytest.raises(ValueError, match="Serving preprocessing differs"):
        package_models.release_gate(registry, cards, [], 1, cfg)
