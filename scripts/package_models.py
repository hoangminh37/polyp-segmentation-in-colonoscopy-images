"""Build a model release for the demo and the API: checkpoints/registry.json + one file per model.

    python scripts/package_models.py                     # all models of the main comparison
    python scripts/package_models.py --models unet_r34 segformer_b2 --default segformer_b2
    python scripts/package_models.py --dummy --out /tmp/release   # random tiny models, no data needed (CI)

For every model prefix it
  1. picks the seed whose checkpoint has the best *validation* Dice (the test split is not used
     to choose, so the reported test Dice stays unbiased),
  2. stores the weights in float16 with a SHA-256 checksum,
  3. copies the run's recorded test metrics, parameter count and CPU latency,
  4. release gate: re-evaluates the stored file on the Kvasir test split and stops if its Dice
     differs from the recorded one by more than --tolerance (catches a wrong file, a broken
     conversion or preprocessing that drifted from training),
and then measures the ensemble (with and without flip TTA) on every available test set,
records colour statistics of the training images for the demo's input check, and copies
example images with their ground-truth masks to app/examples/.
"""
import argparse
import json
import shutil
from contextlib import contextmanager
import subprocess
import sys
import time
import tempfile
import os
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.config import with_defaults  # noqa: E402
from src.inference import REGISTRY_FILE, Registry, image_features, predict_raw, sha256  # noqa: E402
from src.models import build_model, count_params, get_device  # noqa: E402

MODELS = {  # prefix -> (label, short name)
    "custom_unet": ("Custom U-Net (from scratch)", "Custom U-Net"),
    "unet_r34_scratch": ("U-Net · ResNet-34 (no pretraining)", "U-Net scratch"),
    "unet_r34": ("U-Net · ResNet-34", "U-Net"),
    "deeplabv3plus_r34": ("DeepLabV3+ · ResNet-34", "DeepLabV3+"),
    "segformer_b2": ("SegFormer · MiT-B2", "SegFormer"),
}
DEFAULT_MODELS = ["custom_unet", "unet_r34", "deeplabv3plus_r34", "segformer_b2"]
DEFAULT_ENSEMBLE = ["unet_r34", "deeplabv3plus_r34", "segformer_b2"]


def git_version():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT).returncode != 0
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def pick_run(runs_dir, prefix, seed=None):
    """Run directory of `prefix` with the highest validation Dice (or the given seed)."""
    candidates = [runs_dir / f"{prefix}_s{seed}"] if seed is not None else sorted(runs_dir.glob(f"{prefix}_s*"))
    candidates = [c for c in candidates if (c / "best.pt").exists() and (c / "metrics_kvasir_test.json").exists()
                  and c.name.removeprefix(prefix + "_s").isdigit()]
    if not candidates:
        raise FileNotFoundError(f"No finished run for '{prefix}' in {runs_dir}")
    scored = [(torch.load(c / "best.pt", map_location="cpu", weights_only=True)["val_dice"], c) for c in candidates]
    return max(scored, key=lambda s: s[0])[1]


def save_half(ckpt, path):
    """Store floating-point tensors as float16 (BatchNorm counters stay int64)."""
    state = {k: v.half() if v.is_floating_point() else v for k, v in ckpt["model"].items()}
    torch.save({"model": state, "cfg": ckpt["cfg"], "epoch": ckpt.get("epoch"), "val_dice": ckpt.get("val_dice")}, path)


def model_card(prefix, run_dir, file, out):
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    cfg = with_defaults(ckpt["cfg"])
    save_half(ckpt, out / file)
    metrics = {}
    for path in sorted(run_dir.glob("metrics_*.json")):
        m = json.loads(path.read_text())
        metrics[m["dataset"]] = {k: round(v, 4) for k, v in m["mean"].items()} | {"images": m["num_images"]}
    recorded = json.loads((run_dir / "metrics_kvasir_test.json").read_text())
    label, short = MODELS.get(prefix, (prefix, prefix))
    return cfg, {
        "id": prefix, "label": label, "short": short, "file": file, "sha256": sha256(out / file),
        "size_mb": round((out / file).stat().st_size / 2**20, 1),
        "source_run": run_dir.name, "epoch": ckpt.get("epoch"), "val_dice": round(ckpt["val_dice"], 4),
        "architecture": cfg["model"], "encoder": None if cfg["model"] == "custom_unet" else cfg["encoder"],
        "pretrained": cfg["model"] != "custom_unet" and cfg["encoder_weights"] not in (None, "", "none"),
        "img_size": cfg["img_size"], "loss": cfg["loss"],
        "params_m": round(recorded["params_millions"], 1),
        "cpu_ms": round(recorded["latency_ms"].get("cpu", float("nan")), 1),
        "metrics": metrics,
    }


def input_stats(cfg):
    """Mean/std of image_features over the training split (used to warn on unusual inputs)."""
    from src.data import list_pairs, read_split
    train = set(read_split(cfg["split_dir"], cfg["dataset_name"], "train"))
    feats = []
    for stem, img_path, _ in list_pairs(cfg["data_dir"]):
        if stem in train:
            rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            feats.append(image_features(rgb))
    feats = np.stack(feats)
    return {"features": ["mean_r", "mean_g", "mean_b", "saturation", "contrast"],
            "mean": feats.mean(0).round(3).tolist(), "std": feats.std(0).round(3).tolist(),
            "z_limit": 4.0, "images": len(feats)}


def release_gate(registry, cards, ensemble, tolerance, cfg):
    """Check each shipped model and measure the ensemble in bounded-size batches."""
    from experiments import EXTERNAL_DATASETS
    from torch.utils.data import DataLoader

    from src.data import list_pairs, read_split
    from src.ensemble import datasets, predict_probs, score

    test_id = read_split(cfg["split_dir"], cfg["dataset_name"], "test")[0]
    frame = next(image for stem, image, _ in list_pairs(cfg["data_dir"]) if stem == test_id)
    rgb = cv2.cvtColor(cv2.imread(str(frame)), cv2.COLOR_BGR2RGB)
    in_domain = f"{cfg['dataset_name']}_test"
    results = {}
    for name, dataset in datasets(cfg, EXTERNAL_DATASETS if len(ensemble) > 1 else {}):
        dice_sums = {c["id"]: 0.0 for c in cards}
        ensemble_totals = {"plain": {}, "tta": {}}
        for batch, (x, y) in enumerate(DataLoader(dataset, batch_size=16)):
            plain = []
            for card in cards:
                model_id = card["id"]
                if name != in_domain and model_id not in ensemble:
                    continue
                model = registry.model(model_id)
                probs = predict_probs(model, x, registry.device, tta=False)
                if name == in_domain:
                    dice_sums[model_id] += score(probs, y)["dice"] * len(y)
                    if batch == 0:
                        with torch.inference_mode():
                            reference = model(x[:1].to(registry.device)).float().sigmoid()[0, 0].cpu().numpy()
                        expected = cv2.resize(reference, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
                        served = predict_raw(registry, rgb, model_id).prob
                        if not np.allclose(served, expected, atol=0.001, rtol=0.001):
                            raise ValueError(f"Serving preprocessing differs from evaluation for {model_id}")
                if model_id in ensemble:
                    plain.append(probs.float())
            if len(ensemble) > 1:
                flipped = [predict_probs(registry.model(m), x, registry.device, tta=True).float() for m in ensemble]
                for mode, predictions in (("plain", plain), ("tta", flipped)):
                    totals = ensemble_totals[mode]
                    for key, value in score(sum(predictions) / len(predictions), y).items():
                        totals[key] = totals.get(key, 0.0) + value * len(y)
        if name == in_domain:
            for card in cards:
                actual = dice_sums[card["id"]] / len(dataset)
                expected_dice = card["metrics"][name]["dice"]
                print(f"  gate {card['id']}: recorded {expected_dice:.4f}, packaged {actual:.4f}", flush=True)
                if abs(actual - expected_dice) > tolerance:
                    raise ValueError(f"Release gate failed for {card['id']}: Dice difference exceeds {tolerance}")
        if len(ensemble) > 1:
            results[name] = {mode: {k: round(v / len(dataset), 4) for k, v in totals.items()}
                             for mode, totals in ensemble_totals.items()}
    return results


def pick_examples(card, cfg, out_dir, run):
    """Copy a few test images with their masks, chosen to show typical, hard and external cases."""
    import pandas as pd
    from src.data import list_pairs
    (out_dir / "images").mkdir(parents=True)
    (out_dir / "masks").mkdir()

    def components(mask_path):
        """Polyp area fraction and number of polyps covering at least 2% of the image."""
        m = (cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(m)
        big = [s for s in stats[1:, 4] if s / m.size >= 0.02]
        return m.mean(), len(big)

    chosen = []  # (stem, label, note, source, pairs dict)
    kvasir = {s: (i, m) for s, i, m in list_pairs(cfg["data_dir"])}
    df = pd.read_csv(run / "per_image_kvasir_test.csv", dtype={"image": str})
    df[["area", "parts"]] = [components(kvasir[s][1]) for s in df["image"]]
    good = df[df["dice"] >= 0.85]
    if good.empty:
        good = df
    picks = [
        (good.sort_values("area").iloc[0], "Small polyp"),
        (good.iloc[(good["area"] - good["area"].median()).abs().argsort().iloc[0]], "Typical polyp"),
        (good.sort_values("area").iloc[-1], "Large polyp"),
        (df[df["parts"] >= 2].sort_values("dice").iloc[-1] if (df["parts"] >= 2).any() else None, "Two polyps"),
        (df.sort_values("dice").iloc[0], "Hard case"),
    ]
    used = set()
    for row, label in picks:
        if row is not None and row["image"] not in used:
            used.add(row["image"])
            note = f"{card['short']} Dice {row['dice']:.2f} at release; polyp covers {row['area'] * 100:.1f}% of the frame"
            chosen.append((row["image"], label, note, "Kvasir-SEG test split", kvasir))

    clinic_csv = run / "per_image_clinicdb.csv"
    from experiments import EXTERNAL_DATASETS
    if clinic_csv.exists() and (ROOT / EXTERNAL_DATASETS["clinicdb"]).is_dir():
        clinic = {s: (i, m) for s, i, m in list_pairs(ROOT / EXTERNAL_DATASETS["clinicdb"])}
        cd = pd.read_csv(clinic_csv, dtype={"image": str})
        cd = cd[cd["image"].isin(clinic)]
        median = cd.iloc[(cd["dice"] - cd["dice"].median()).abs().argsort().iloc[0]]
        note = f"Different hospital and camera; {card['short']} Dice {median['dice']:.2f} (median on ClinicDB)"
        chosen.append((median["image"], "Other hospital", note, "CVC-ClinicDB, external", clinic))

    entries = []
    for stem, label, note, source, pairs in chosen:
        img_path, mask_path = pairs[stem]
        prefix = "clinicdb_" if "Clinic" in source else ""
        img_name = f"{prefix}{stem}{img_path.suffix.lower()}"
        shutil.copy(img_path, out_dir / "images" / img_name)
        mask = (cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8) * 255
        cv2.imwrite(str(out_dir / "masks" / f"{prefix}{stem}.png"), mask)
        entries.append({"image": f"images/{img_name}", "mask": f"masks/{prefix}{stem}.png",
                        "label": label, "note": note, "source": source})
    (out_dir / "examples.json").write_text(json.dumps(entries, indent=2))
    return entries


def build_dummy_release(out, img_size=64):
    """Two tiny random-weight models: lets tests and CI exercise the full serving path without data."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cards = []
    for i, model_id in enumerate(["tiny_a", "tiny_b"]):
        torch.manual_seed(i)
        cfg = with_defaults({"model": "custom_unet", "base_channels": 4, "img_size": img_size, "name": model_id})
        model = build_model(cfg)
        save_half({"model": model.state_dict(), "cfg": cfg}, out / f"{model_id}.pt")
        cards.append({"id": model_id, "label": f"Tiny U-Net {i + 1}", "short": f"Tiny {i + 1}",
                      "file": f"{model_id}.pt", "sha256": sha256(out / f"{model_id}.pt"),
                      "source_run": "dummy", "architecture": "custom_unet", "encoder": None, "pretrained": False,
                      "img_size": img_size, "params_m": round(count_params(model) / 1e6, 3), "cpu_ms": None,
                      "val_dice": None, "metrics": {}})
    meta = {"version": "dummy", "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": git_version(),
            "models": cards, "default": "tiny_a", "ensemble": {"members": ["tiny_a", "tiny_b"], "metrics": {}},
            "input_stats": None, "dummy": True}
    (out / REGISTRY_FILE).write_text(json.dumps(meta, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="run prefixes to package")
    ap.add_argument("--ensemble", nargs="+", default=DEFAULT_ENSEMBLE, help="prefixes averaged by the ensemble")
    ap.add_argument("--default", default="segformer_b2", help="model selected when the demo opens")
    ap.add_argument("--seed", type=int, help="use this seed for every model instead of the best validation Dice")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--out", default=str(ROOT / "checkpoints"))
    ap.add_argument("--examples-dir", default=str(ROOT / "app" / "examples"))
    ap.add_argument("--tolerance", type=float, default=0.005, help="max allowed Dice change in the release gate")
    ap.add_argument("--skip-gate", action="store_true", help="do not re-evaluate (faster, not recommended)")
    ap.add_argument("--dummy", action="store_true", help="write a tiny random release (no data or runs needed)")
    ap.add_argument("--examples-only", action="store_true", help="only re-pick the example images of the current release")
    args = ap.parse_args()

    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest, prefix=".staging-") as tmp:
        stage = Path(tmp)
        if args.dummy:
            build_dummy_release(stage)
        elif args.examples_only:
            registry = Registry(dest)
            card = registry.cards[registry.default]
            cfg = torch.load(dest / card["file"], map_location="cpu", weights_only=True)["cfg"]
            pick_examples(card, with_defaults(cfg), stage / "examples", Path(args.runs_dir) / card["source_run"])
            (stage / REGISTRY_FILE).write_text(json.dumps(registry.meta, indent=2))
        else:
            build_release(args, stage)
        publish(stage, dest, Path(args.examples_dir), args.examples_only)
    print(f"Published release in {dest}")


def atomic_json(path, data):
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(data, tmp, indent=2)
        tmp_path.replace(path)
    finally:
        if tmp_path:
            tmp_path.unlink(missing_ok=True)


@contextmanager
def publication_lock(dest):
    with (dest / ".publish.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def publish(stage, dest, examples_dir, examples_only=False):
    # Immutable assets let running services finish requests using their original registry.
    version = uuid.uuid4().hex
    assets = Path("versions") / version
    meta = json.loads((stage / REGISTRY_FILE).read_text())
    base_meta = dict(meta)
    if not examples_only:
        for card in meta["models"]:
            card["file"] = str(assets / card["file"])
    if (stage / "examples").exists():
        meta["examples"] = str(assets / "examples")
        # Keep the standalone examples directory usable by older clients.
        examples_dir.mkdir(parents=True, exist_ok=True)
        export = examples_dir / version
        shutil.copytree(stage / "examples", export)
        entries = json.loads((export / "examples.json").read_text())
        for entry in entries:
            for key in ("image", "mask"):
                entry[key] = str(Path(version) / entry[key])
    (dest / assets.parent).mkdir(exist_ok=True)
    active = dest / REGISTRY_FILE
    with publication_lock(dest):
        if examples_only and json.loads(active.read_text()) != base_meta:
            raise ValueError("The active release changed while picking examples. Retry against the new release.")
        if active.exists():
            (stage / "previous-registry.json").write_bytes(active.read_bytes())
        (stage / REGISTRY_FILE).write_text(json.dumps(meta, indent=2))
        stage.rename(dest / assets)
        if "examples" in meta and (dest / assets / "examples").is_dir():
            atomic_json(examples_dir / "examples.json", entries)
        atomic_json(active, meta)


def build_release(args, out):
    cards = []
    configs = []
    for prefix in args.models:
        run_dir = pick_run(Path(args.runs_dir), prefix, args.seed)
        cfg, c = model_card(prefix, run_dir, f"{prefix}.pt", out)
        configs.append(cfg)
        cards.append(c)
        print(f"{prefix:<20} <- {run_dir.name:<24} val Dice {c['val_dice']:.4f}  "
              f"test Dice {c['metrics']['kvasir_test']['dice']:.4f}  {c['size_mb']} MB")
    ensemble = [m for m in args.ensemble if m in args.models]
    cfg = configs[0]
    for other in configs[1:]:
        for key in ("dataset_name", "data_dir", "split_dir", "img_size"):
            if other[key] != cfg[key]:
                raise ValueError(f"Incompatible {key} across packaged runs")
    meta = {
        "version": time.strftime("%Y.%m.%d"), "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": git_version(), "torch": torch.__version__,
        "models": cards, "default": args.default if args.default in args.models else args.models[-1],
        "ensemble": {"members": ensemble, "metrics": {}},
        "evaluation": f"Per-image scores at {cfg['img_size']}×{cfg['img_size']}, threshold 0.5; empty prediction on positive target scores precision 0",
        "input_stats": input_stats(cfg),
    }
    (out / REGISTRY_FILE).write_text(json.dumps(meta, indent=2))

    if not args.skip_gate:
        print("Release gate (re-evaluating the packaged files):")
        registry = Registry(out, device=get_device())
        meta["ensemble"]["metrics"] = release_gate(registry, cards, ensemble, args.tolerance, cfg)
        meta["gate"] = {"passed": True, "tolerance": args.tolerance}
        (out / REGISTRY_FILE).write_text(json.dumps(meta, indent=2))

    default_card = next(c for c in cards if c["id"] == meta["default"])
    examples = pick_examples(default_card, cfg, out / "examples", Path(args.runs_dir) / default_card["source_run"])
    total = sum(c["size_mb"] for c in cards)
    print(f"\nRelease {meta['version']} ({meta['git_commit']}): {len(cards)} models, {total:.0f} MB -> {out}/")
    print(f"{len(examples)} example images with masks -> {args.examples_dir}/")


if __name__ == "__main__":
    main()
