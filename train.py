from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Entrenamiento opcional de un detector YOLO personalizado.")
    parser.add_argument("--data", default="data/coco_personal_objects.yaml", help="Dataset YAML en formato YOLO.")
    parser.add_argument("--weights", default="yolo11n.pt", help="Pesos iniciales, por ejemplo yolo11n.pt.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None, help="cpu, 0 para GPU CUDA, o dejar vacio para automatico.")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    try:
        from ultralytics import YOLO
    except ModuleNotFoundError:
        print("[ERROR] Falta Ultralytics. Instala dependencias con: pip install -r requirements.txt")
        return 1

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
