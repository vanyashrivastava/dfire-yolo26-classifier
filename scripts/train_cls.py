"""
Train YOLOv26n-cls on the D-Fire 4-way classification dataset.
Usage:
    python scripts/train_cls.py                  # default settings
    python scripts/train_cls.py --epochs 50 --imgsz 224 --batch 32
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

WEIGHTS = Path("yolo26n-cls.pt")
DATA_DIR = Path("cls_4way")
RUN_NAME = "yolo26n_fire_smoke_4way"
RUN_DIR = Path("runs/classify/runs_cls")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=str(WEIGHTS), help="Pretrained weights or model config")
    parser.add_argument("--data", type=str, default=str(DATA_DIR), help="Path to cls dataset root (train/val subdirs)")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=224, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (-1 for auto-batch)")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--device", type=str, default="", help="Device: '' (auto), 'cpu', '0', '0,1', ...")
    parser.add_argument("--name", type=str, default=RUN_NAME, help="Run name under runs/classify/runs_cls/")
    args = parser.parse_args()

    model = YOLO(args.weights)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        workers=args.workers,
        device=args.device if args.device else None,
        project=str(RUN_DIR),
        name=args.name,
        exist_ok=True,
    )

    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        split="val",
    )
    print("\nValidation results:")
    print(f"  Top-1 accuracy: {metrics.top1:.4f}")
    print(f"  Top-5 accuracy: {metrics.top5:.4f}")
    print(f"\nBest weights saved to: {RUN_DIR / args.name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
