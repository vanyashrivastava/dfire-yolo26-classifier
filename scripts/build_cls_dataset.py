from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from collections import Counter


# Mapping inferred from dataset README counts:
# YOLO label id 1 -> fire (14692 boxes), id 0 -> smoke (11865 boxes)
ID_TO_NAME = {0: "smoke", 1: "fire"}
CLASS_NAMES = ["fire", "smoke", "both", "neither"]


def image_class_from_label_file(label_path: Path) -> str:
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return "neither"

    present = set()
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        cls_id = int(parts[0])
        if cls_id not in ID_TO_NAME:
            raise ValueError(f"Unexpected class id {cls_id} in {label_path}")
        present.add(ID_TO_NAME[cls_id])

    if present == {"fire"}:
        return "fire"
    if present == {"smoke"}:
        return "smoke"
    if present == {"fire", "smoke"}:
        return "both"

    raise ValueError(f"Could not map labels {present} in {label_path}")


def copy_split(src_root: Path, split: str, out_split: str, dst_root: Path, stats: Counter) -> None:
    img_dir = src_root / split / "images"
    lbl_dir = src_root / split / "labels"

    if not img_dir.exists() or not lbl_dir.exists():
        raise FileNotFoundError(f"Missing expected folders for split '{split}'")

    images = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.jpeg")) + sorted(img_dir.glob("*.png"))
    if not images:
        raise FileNotFoundError(f"No images found in {img_dir}")

    for img_path in images:
        label_path = lbl_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            # Treat absent labels as no-object image.
            cls_name = "neither"
        else:
            cls_name = image_class_from_label_file(label_path)

        out_dir = dst_root / out_split / cls_name
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, out_dir / img_path.name)
        stats[(out_split, cls_name)] += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 4-way classification dataset from D-Fire detection labels")
    parser.add_argument("--src", type=Path, default=Path("."), help="Path to original D-Fire root")
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("cls_4way"),
        help="Output folder in YOLO classification format",
    )
    parser.add_argument("--overwrite", action="store_true", help="Remove destination folder before creating")
    args = parser.parse_args()

    src = args.src.resolve()
    dst = args.dst.resolve()

    if args.overwrite and dst.exists():
        shutil.rmtree(dst)

    for split in ("train", "val"):
        for cls_name in CLASS_NAMES:
            (dst / split / cls_name).mkdir(parents=True, exist_ok=True)

    stats: Counter = Counter()

    copy_split(src_root=src, split="train", out_split="train", dst_root=dst, stats=stats)
    # D-Fire has test split but no dedicated val split; use test as val for training.
    copy_split(src_root=src, split="test", out_split="val", dst_root=dst, stats=stats)

    print("Classification dataset created:", dst)
    for split in ("train", "val"):
        total = 0
        print(f"\n{split} distribution:")
        for cls_name in CLASS_NAMES:
            c = stats[(split, cls_name)]
            total += c
            print(f"  {cls_name:7s}: {c}")
        print(f"  total  : {total}")


if __name__ == "__main__":
    main()
