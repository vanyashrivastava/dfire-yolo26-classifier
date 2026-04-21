"""
Run YOLO26n-cls on random samples from the D-Fire val set.
Usage:
    python scripts/predict_samples.py                         # 10 random samples
    python scripts/predict_samples.py --n 20                  # 20 random samples
    python scripts/predict_samples.py --cls fire              # only fire images
    python scripts/predict_samples.py --image path/to/img.jpg # single image
"""
import argparse
import random
from pathlib import Path

from ultralytics import YOLO

WEIGHTS = Path("runs/classify/runs_cls/yolo26n_fire_smoke_4way/weights/best.pt")
VAL_DIR = Path("cls_4way/val")
CLASSES = ["both", "fire", "neither", "smoke"]  # alphabetical = YOLO order


def predict_images(paths: list[Path], model: YOLO) -> None:
    results = model(paths, verbose=False)
    for path, r in zip(paths, results):
        pred_cls = r.names[r.probs.top1]
        confidence = r.probs.top1conf.item()
        true_cls = path.parent.name  # folder name = ground truth
        correct = "✓" if pred_cls == true_cls else "✗"
        print(f"{correct}  truth={true_cls:7s}  pred={pred_cls:7s}  conf={confidence:.2%}  {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10, help="Number of random val samples")
    parser.add_argument("--cls", choices=CLASSES, default=None, help="Filter by true class")
    parser.add_argument("--image", type=str, default=None, help="Path to a single image")
    args = parser.parse_args()

    if not WEIGHTS.exists():
        print(f"Weights not found at {WEIGHTS}. Is training still running?")
        return

    model = YOLO(str(WEIGHTS))

    if args.image:
        paths = [Path(args.image)]
        results = model(paths, verbose=False)
        for r in results:
            print(f"Predicted: {r.names[r.probs.top1]}  ({r.probs.top1conf.item():.2%} confidence)")
        return

    # Gather val images
    if args.cls:
        candidates = list((VAL_DIR / args.cls).glob("*.jpg"))
    else:
        candidates = list(VAL_DIR.rglob("*.jpg"))

    if not candidates:
        print(f"No images found in {VAL_DIR}")
        return

    sample = random.sample(candidates, min(args.n, len(candidates)))
    print(f"\nRunning on {len(sample)} val images...\n")
    predict_images(sample, model)


if __name__ == "__main__":
    main()
