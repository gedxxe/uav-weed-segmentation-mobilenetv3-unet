"""Controlled article experiments; run on a local GPU, not GitHub CI.

Stages are intentionally separate. Never select a model using held-out results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CORE = [
    ("r34", "unet", "resnet34"),
    ("r50", "unet", "resnet50"),
    ("mnv3", "unet_mobilenetv3", "mobilenetv3_large"),
    ("mnv3_aux", "unet_mobilenetv3_aux", "mobilenetv3_large"),
]
EXTENDED = [
    ("fcn18", "fcn8s", "resnet18"),
    ("unet18", "unet", "resnet18"),
    ("dl34", "dlplus", "resnet34"),
    ("mnv3_base", "unet_mobilenetv3_base", "mobilenetv3_large"),
    ("mnv3_ppm", "unet_mobilenetv3_ppm", "mobilenetv3_large"),
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(*args):
    cmd = [sys.executable, *map(str, args)]
    print(subprocess.list2cmdline(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def root_args():
    return ["--root", str(ROOT)]


def sources_audit():
    from scripts.research_data import paired_sources, encode_mask
    from skimage import io
    import numpy as np
    from collections import defaultdict

    records = []
    hashes = defaultdict(list)
    for subset in ("trainval", "test", "test_different_bbch"):
        for source, image, mask in paired_sources(ROOT / "data" / subset):
            image_hash = digest(image)
            hashes[image_hash].append((subset, source))
            labels = encode_mask(io.imread(mask))
            rgb = io.imread(image)
            if rgb.shape[:2] != labels.shape:
                raise ValueError(f"Geometry mismatch: {source}")
            counts = np.bincount(labels.ravel(), minlength=3)
            records.append(dict(subset=subset, source=source, image_sha256=image_hash,
                                mask_sha256=digest(mask), height=int(labels.shape[0]),
                                width=int(labels.shape[1]), background=int(counts[0]),
                                sorghum=int(counts[1]), weed=int(counts[2])))
    for matches in hashes.values():
        if len({x[0] for x in matches}) > 1:
            raise ValueError(f"Identical source images across subsets: {matches}")
    return records


def dataset_audit(folder, folds):
    import numpy as np
    from skimage import io
    from scripts.research_train import get_manifest, split_grouped

    records = sources_audit()
    rows = get_manifest(ROOT)
    expected = {r["source"] for r in records if r["subset"] == "trainval"}
    if {r["source_image"] for r in rows} != expected:
        raise ValueError("Manifest sources differ from raw trainval sources")
    counts = {}
    for row in rows:
        mask = io.imread(ROOT / row["patch_mask"])
        h, w = int(row["valid_height"]), int(row["valid_width"])
        if mask.ndim != 2 or not (0 < h <= mask.shape[0] and 0 < w <= mask.shape[1]):
            raise ValueError(f"Invalid patch geometry: {row['patch_mask']}")
        valid = mask[:h, :w]
        if not np.isin(valid, [0, 1, 2]).all():
            raise ValueError(f"Invalid class: {row['patch_mask']}")
        counts[row["patch_image"]] = np.bincount(valid.ravel(), minlength=3)
    split_report = []
    for fold, train, val, train_sources, val_sources in split_grouped(rows, folds):
        for subset, sample, sources in (("train", train, train_sources),
                                        ("validation", val, val_sources)):
            c = sum((counts[r["patch_image"]] for r in sample), np.zeros(3, dtype=np.int64))
            split_report.append(dict(fold=fold, subset=subset, sources=sorted(sources),
                                     patches=len(sample), pixels=c.tolist()))
    subset_summary = {}
    for subset in ("trainval", "test", "test_different_bbch"):
        selected = [r for r in records if r["subset"] == subset]
        c = {k: sum(r[k] for r in selected) for k in ("background", "sorghum", "weed")}
        total = sum(c.values())
        subset_summary[subset] = dict(images=len(selected), pixels=c,
                                      percentages={k: 100*v/total for k,v in c.items()})
    write_json(folder / "dataset_audit.json", dict(sources=records, subsets=subset_summary,
        grouped_folds=split_report, note="Exact file hashes and capture groups only; geographic overlap requires manual metadata review. Raw pixel counts exclude padding."))
    return digest(folder / "dataset_audit.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "train", "freeze", "evaluate", "benchmark"])
    parser.add_argument("--id", default="article_s42")
    parser.add_argument("--extended", action="store_true", help="Include additional baselines and architecture ablations")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--spatial-reviewed", action="store_true", help="Attest that source/flight overlap was reviewed externally")
    args = parser.parse_args()
    if not args.id.replace("_", "").replace("-", "").isalnum():
        parser.error("Use a simple experiment ID")
    if min(args.trials, args.epochs, args.patience, args.batch_size, args.repeats) < 1 or args.folds < 2:
        parser.error("Invalid experiment budget")
    targets = CORE + (EXTENDED if args.extended else [])
    runs = ROOT / "results" / "research_runs"
    folder = runs / ("_protocol_" + args.id)
    manifest = ROOT / "data/trainval/research_patches/manifest.csv"
    plan = dict(models=[dict(run_id=args.id+"_"+name, architecture=a, encoder=e) for name,a,e in targets],
                trials=args.trials, epochs=args.epochs, patience=args.patience,
                batch_size=args.batch_size, folds=args.folds, seed=args.seed,
                main_loss="ce_dice", auxiliary_loss="ce_dice_aux_foreground",
                class_weights="auto", class_weight_max=8.0, aux_weight=0.3,
                validation_loss="macro_f1", scheduler="CosineAnnealingLR",
                lr_min=1e-4, lr_max=1e-2, repeats=args.repeats,
                spatial_reviewed=args.spatial_reviewed)
    plan_path = folder / "plan.json"
    if args.stage == "prepare":
        if any((runs / t["run_id"]).exists() for t in plan["models"]):
            raise FileExistsError("Run IDs already exist; choose a fresh experiment ID")
        if plan_path.exists():
            raise FileExistsError("Experiment already prepared; use a new ID for changes")
        if not manifest.exists():
            run("scripts/research_data.py", *root_args())
        plan["manifest_sha256"] = digest(manifest)
        plan["dataset_audit_sha256"] = dataset_audit(folder, args.folds)
        run("save_patches.py", "--root_path", ROOT)
        run("scripts/check_dataset.py", "--require-patches")
        plan["git_commit"] = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
        write_json(plan_path, plan)
        print("Plan saved:", plan_path)
        return
    saved = read_json(plan_path)
    if any(saved.get(k) != v for k,v in plan.items()):
        raise ValueError("Arguments differ from locked plan. Use the original arguments.")
    if saved["manifest_sha256"] != digest(manifest):
        raise ValueError("Manifest changed since preparation")
    if saved["dataset_audit_sha256"] != digest(folder / "dataset_audit.json"):
        raise ValueError("Dataset audit changed")
    if saved["git_commit"] != subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip():
        raise ValueError("Code commit changed; use a new experiment ID")
    freeze = folder / "frozen_checkpoints.json"
    if args.stage in {"train", "evaluate", "benchmark"}:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required; verify the local environment first")
    # Recheck raw files against the locked audit, without using labels for selection.
    from scripts.research_data import paired_sources
    original = read_json(folder / "dataset_audit.json")["sources"]
    current = {(subset, source): (digest(image), digest(mask))
               for subset in ("trainval", "test", "test_different_bbch")
               for source, image, mask in paired_sources(ROOT / "data" / subset)}
    expected = {(r["subset"], r["source"]): (r["image_sha256"], r["mask_sha256"]) for r in original}
    if current != expected:
        raise ValueError("Raw dataset changed since preparation")
    if args.stage == "train":
        if freeze.exists():
            raise ValueError("Frozen experiment cannot be retrained; create a new ID")
        for target in saved["models"]:
            rid, a, e = target["run_id"], target["architecture"], target["encoder"]
            out = runs / rid
            if (out / "final_summary.json").exists():
                continue
            cmd = ["scripts/research_train.py", "cv", *root_args(), "--run-id", rid,
                   "--architecture", a, "--encoder", e, "--folds", args.folds,
                   "--trials", args.trials, "--epochs", args.epochs, "--patience", args.patience,
                   "--batch-size", args.batch_size, "--seed", args.seed, "--workers", 0,
                   "--loss", "ce_dice_aux_foreground" if a.endswith("_aux") else "ce_dice",
                   "--class-weights", "auto", "--class-weight-max", 8, "--aux-weight", 0.3,
                   "--validation-loss", "macro_f1", "--device", "cuda"]
            if not (out / "cv_summary.json").exists():
                if (out / "cv_config.json").exists():
                    cmd.append("--resume")
                run(*cmd)
            run("scripts/research_train.py", "final", *root_args(), "--run-id", rid,
                "--workers", 0, "--device", "cuda")
        return
    if args.stage == "freeze":
        if freeze.exists():
            raise FileExistsError("Checkpoints already frozen")
        checkpoints = {}
        for t in saved["models"]:
            rid = t["run_id"]
            path = ROOT / read_json(runs / rid / "final_summary.json")["checkpoint"]
            import optuna
            study = optuna.load_study(study_name=rid, storage=f"sqlite:///{(runs / rid / 'optuna.db').resolve().as_posix()}")
            completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
            if completed != args.trials:
                raise ValueError(f"{rid}: expected {args.trials} completed trials, found {completed}; investigate interrupted trials before freezing")
            checkpoints[rid] = dict(path=str(path.relative_to(ROOT)), sha256=digest(path), completed_trials=completed)
        write_json(freeze, checkpoints)
        return
    frozen = read_json(freeze)
    if set(frozen) != {t["run_id"] for t in saved["models"]}:
        raise ValueError("Frozen run set does not match plan")
    for rid, info in frozen.items():
        if digest(ROOT / info["path"]) != info["sha256"]:
            raise ValueError(f"Checkpoint changed: {rid}")
    if args.stage == "evaluate":
        for subset in ("test", "test_different_bbch"):
            for rid, info in frozen.items():
                out = runs / rid
                run("predict_testset.py", info["path"], subset, "--root_path", ROOT,
                    "--batch_size", args.batch_size, "--num_workers", 0, "--device", "cuda",
                    "--seed", args.seed, "--model_name", rid, "--output_dir", out / "predictions" / subset,
                    "--report_dir", out / "reports" / subset)
            run("scripts/research_results.py", *root_args(), "--runs", *frozen, "--subset", subset)
            import shutil
            for suffix in ("models", "per_image"):
                name = f"{subset}_{suffix}.csv"
                shutil.copy2(runs / "_comparison" / name, folder / name)
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for the locked benchmark")
    environment = dict(platform=platform.platform(), python=sys.version, torch=torch.__version__,
                       cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                       precision="AMP (repository default)", batch_size=1, warmup=20, iterations=100)
    output = []
    for size in (256, 480):
        for rid in frozen:
            records = []
            for repetition in range(args.repeats):
                run("scripts/research_efficiency.py", *root_args(), "--run-id", rid,
                    "--input-size", size, "--warmup", 20, "--iterations", 100, "--device", "cuda")
                records.append(read_json(runs / rid / f"efficiency_{size}.json"))
            latency = [r["latency_ms_per_image"] for r in records]
            memory = [r["peak_gpu_memory_mb"] for r in records]
            mean = statistics.mean(latency)
            output.append(dict(run_id=rid, input_size=size, params=records[0]["total_params"],
                gflops=records[0]["gflops"], model_size_mib=records[0]["model_size_mb"],
                latency_mean_ms=mean, latency_sd_ms=statistics.stdev(latency) if len(latency)>1 else None,
                fps_from_mean=1000/mean, peak_gpu_memory_mean_mib=statistics.mean(memory),
                peak_gpu_memory_max_mib=max(memory), repetitions=len(records)))
            write_json(folder / f"{rid}_benchmark_{size}.json", dict(environment=environment, records=records))
    with (folder / "efficiency.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    write_json(folder / "benchmark_environment.json", environment)


if __name__ == "__main__":
    main()
