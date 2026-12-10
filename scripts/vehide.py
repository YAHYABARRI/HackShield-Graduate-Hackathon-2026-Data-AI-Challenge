"""Inspect Kaggle VIA exports, prepare YOLO segmentation data, train or evaluate."""
import argparse
import hashlib
import json
import math
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

FILES = {"train": "0Train_via_annos.json", "official_validation": "0Val_via_annos.json"}
TRANSLATIONS = {
    "be_den": "broken_light", "mat_bo_phan": "missing_parts", "mop_lom": "dent",
    "rach": "tear", "thung": "puncture", "tray_son": "paint_damage", "vo_kinh": "broken_glass",
}


@dataclass(frozen=True)
class Region:
    label: str
    points: list[tuple[float, float]]


def read_annotations(path: Path) -> dict[str, list[Region]]:
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    result = {}
    for key, entry in records.get("_via_img_metadata", records).items():
        name = entry.get("name") or entry.get("filename") or key
        if Path(name).name != name or not name.lower().endswith((".jpg", ".jpeg", ".png")) or name in result:
            raise ValueError(f"Invalid or duplicate image reference: {name}")
        instances = entry["regions"]
        if isinstance(instances, dict):
            instances = instances.values()
        regions = []
        for region in instances:
            shape = region.get("shape_attributes", {})
            label = region.get("class") or region.get("region_attributes", {}).get("class")
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"Missing class for {name}")
            x = region.get("all_x", shape.get("all_points_x", []))
            y = region.get("all_y", shape.get("all_points_y", []))
            points = list(zip(x, y, strict=True))
            regions.append(Region(label, points))
        result[name] = regions
    return result


def group_key(name: str) -> str:
    # Group by the capture prefix when the export supplies a shared timestamp.
    return name.partition("image")[0] if "image" in name else name


def partitions(records: dict, seed: int, subset: int | None = None) -> dict:
    official = records["official_validation"]
    test_groups = {group_key(name) for name in official}
    groups = sorted({group_key(name) for name in records["train"]} - test_groups)
    random.Random(seed).shuffle(groups)
    val_groups = set(groups[:max(1, round(len(groups) * 0.15))])
    splits = {"train": {}, "val": {}, "test": dict(official)}
    for name, regions in records["train"].items():
        group = group_key(name)
        if group not in test_groups:
            splits["val" if group in val_groups else "train"][name] = regions
    if subset:
        rng = random.Random(seed)
        for split, entries in splits.items():
            count = subset if split == "train" else max(7, subset // 3)
            names = sorted(entries)
            rng.shuffle(names)
            selected, labels = [], set()
            for name in names:
                classes = {region.label for region in entries[name]}
                if classes - labels and len(selected) < count:
                    selected.append(name)
                    labels.update(classes)
            selected_names = set(selected)
            selected.extend(name for name in names if name not in selected_names)
            splits[split] = {name: entries[name] for name in selected[:count]}
    return splits


def audit(records: dict, splits: dict) -> dict:
    return {
        "dataset": "VehiDE v1 / Kaggle", "license_as_listed": "Apache 2.0",
        "official_annotations": {
            key: {"images": len(entries), "regions": dict(sorted(Counter(
                region.label for regions in entries.values() for region in regions
            ).items())), "invalid_polygons": sum(not valid_polygon(region.points)
                for regions in entries.values() for region in regions)} for key, entries in records.items()
        },
        "converted_labels": {label: TRANSLATIONS.get(label, label) for label in sorted({
            region.label for entries in records.values() for regions in entries.values() for region in regions
        })},
        "split_candidates": {key: len(entries) for key, entries in splits.items()},
    }


def unpack_selection(path: Path, splits: dict, image_root: Path) -> None:
    wanted = {name for entries in splits.values() for name in entries}
    image_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        index = {}
        for member in archive.infolist():
            name = Path(member.filename).name
            if name in wanted:
                if name in index or member.file_size > 20_000_000:
                    raise ValueError(f"Invalid image archive member: {name}")
                index[name] = member
        missing = wanted - index.keys()
        if missing:
            raise FileNotFoundError(f"Archive missing {len(missing)} images; first: {min(missing)}")
        for name, member in index.items():
            target = image_root / name
            with archive.open(member) as raw, target.open("wb") as destination:
                shutil.copyfileobj(raw, destination)


def valid_polygon(points: list[tuple[float, float]]) -> bool:
    return len(set(points)) >= 3 and all(math.isfinite(x) and math.isfinite(y) for x, y in points)


def prepare_dataset(splits: dict, image_root: Path, output: Path, labels: dict) -> dict:
    import yaml

    images = {}
    for path in image_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if path.name in images:
                raise ValueError(f"Ambiguous image filename: {path.name}")
            images[path.name] = path
    class_ids = {label: number for number, label in enumerate(labels)}
    seen = set()
    dropped = Counter()
    counts = {}
    output.mkdir(parents=True, exist_ok=True)
    if (output / "dataset.yaml").exists() or (output / "images").exists():
        raise ValueError("Choose an empty output directory for a new dataset build")
    missing = sorted({name for entries in splits.values() for name in entries} - images.keys())
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} images; first: {missing[0]}")
    # In case of byte-identical files, preserve the test split, then validation.
    for split in ("test", "val", "train"):
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)
        counts[split] = 0
        for name, regions in splits[split].items():
            source = images[name]
            digest = hashlib.sha256(source.read_bytes()).digest()
            if digest in seen:
                dropped["duplicate_images"] += 1
                continue
            seen.add(digest)
            with Image.open(source) as image:
                width, height = image.size
                image.verify()
            lines = []
            for region in regions:
                if not valid_polygon(region.points):
                    dropped["invalid_polygons"] += 1
                    continue
                polygon = [(min(max(x / width, 0), 1), min(max(y / height, 0), 1)) for x, y in region.points]
                if len(set(polygon)) < 3:
                    dropped["degenerate_polygons"] += 1
                    continue
                coords = " ".join(f"{part:.6f}" for point in polygon for part in point)
                lines.append(f"{class_ids[region.label]} {coords}")
            if regions and not lines:
                dropped["images_without_valid_polygon"] += 1
                continue
            shutil.copyfile(source, output / "images" / split / name)
            (output / "labels" / split / (Path(name).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
            counts[split] += 1
        if not counts[split]:
            raise ValueError(f"Empty split: {split}")
    config = {"path": str(output.resolve()), "train": "images/train", "val": "images/val",
              "test": "images/test", "names": list(labels.values())}
    (output / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return {"images": counts, "dropped": dict(dropped)}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "prepare"):
        command = commands.add_parser(name)
        command.add_argument("--annotations", type=Path, default=Path("data/vehide"))
        command.add_argument("--output", type=Path, default=Path("runtime/yolo-data"))
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--subset", type=int)
        if name == "prepare":
            command.add_argument("--images", type=Path, default=Path("data/vehide/image"))
            command.add_argument("--archive", type=Path)
    for name in ("train", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--dataset", type=Path, default=Path("runtime/yolo-data/dataset.yaml"))
        command.add_argument("--weights", default="yolo11n-seg.pt" if name == "train" else None, required=name == "evaluate")
        command.add_argument("--device", default="cpu")
        command.add_argument("--imgsz", type=int, default=640)
        command.add_argument("--batch", type=int, default=8)
        command.add_argument("--output", type=Path, default=Path("runtime/vision"))
        if name == "train":
            command.add_argument("--epochs", type=int, default=30)
            command.add_argument("--seed", type=int, default=42)
        else:
            command.add_argument("--metrics", type=Path, default=Path("results/vision-evaluation.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command in {"audit", "prepare"}:
        records = {key: read_annotations(args.annotations / file) for key, file in FILES.items()}
        splits = partitions(records, args.seed, args.subset)
        data = audit(records, splits)
        if args.command == "prepare":
            if args.archive:
                unpack_selection(args.archive, splits, args.images)
            data["conversion"] = prepare_dataset(splits, args.images, args.output, data["converted_labels"])
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "annotation-audit.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(json.dumps(data, indent=2))
        return
    from ultralytics import YOLO

    model = YOLO(args.weights)
    options = dict(data=str(args.dataset.resolve()), device=args.device, imgsz=args.imgsz,
                   batch=args.batch, project=str(args.output.resolve()), workers=0)
    if args.command == "train":
        model.train(**options, epochs=args.epochs, seed=args.seed)
    else:
        if not Path(args.weights).is_file():
            raise FileNotFoundError("A locally trained checkpoint is required")
        result = model.val(**options, split="test")
        counts = {split: sum(1 for path in (args.dataset.parent / "images" / split).glob("*") if path.is_file())
                  for split in ("train", "val", "test")}
        metrics = {
            "task": "instance_segmentation", "split": "test", "split_images": counts,
            "classes": list(model.names.values()), "imgsz": args.imgsz,
            "device": args.device, "training_epochs": (model.ckpt.get("train_args") or {}).get("epochs"),
            "seed": (model.ckpt.get("train_args") or {}).get("seed"),
            "checkpoint_sha256": hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),
            "metrics": {key: float(value) for key, value in result.results_dict.items()},
        }
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
