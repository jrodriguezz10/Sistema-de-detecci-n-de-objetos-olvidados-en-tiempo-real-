from __future__ import annotations

import argparse
import json
import random
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


TRAIN_IMAGES_URL = "http://images.cocodataset.org/zips/train2017.zip"
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

PROJECT_NAMES = {
    0: "person",
    1: "backpack",
    2: "handbag",
    3: "suitcase",
    4: "laptop",
    5: "cell phone",
    6: "book",
    7: "bottle",
    8: "umbrella",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Descarga COCO 2017 Train images y convierte las clases del proyecto "
            "a etiquetas YOLO."
        )
    )
    parser.add_argument("--root", default="data/coco2017", help="Carpeta donde quedara COCO 2017.")
    parser.add_argument("--yaml", default="data/coco2017_personal_objects.yaml")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Limite opcional de imagenes seleccionadas. 0 usa todas las disponibles.",
    )
    parser.add_argument("--include-crowd", action="store_true", help="Incluye anotaciones COCO iscrowd=1.")
    return parser


def download_if_needed(url: str, output_path: Path) -> None:
    if output_path.exists():
        print(f"[INFO] Ya existe: {output_path}")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_suffix(output_path.suffix + ".part")
    if partial_path.exists():
        partial_path.unlink()

    print(f"[INFO] Descargando {url}")
    urllib.request.urlretrieve(url, partial_path)
    partial_path.replace(output_path)
    print(f"[OK] Descargado: {output_path}")


def extract_if_needed(zip_path: Path, expected_path: Path, output_dir: Path) -> None:
    if expected_path.exists():
        print(f"[INFO] Ya extraido: {expected_path}")
        return

    print(f"[INFO] Extrayendo {zip_path}")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(output_dir)
    print(f"[OK] Extraido en: {output_dir}")


def clip(value: float, low: float, high: float) -> float:
    return max(low, min(value, high))


def coco_bbox_to_yolo(bbox: list[float], image_width: int, image_height: int) -> tuple[float, float, float, float]:
    x, y, width, height = bbox
    x_center = (x + width / 2) / image_width
    y_center = (y + height / 2) / image_height
    norm_width = width / image_width
    norm_height = height / image_height
    return (
        clip(x_center, 0.0, 1.0),
        clip(y_center, 0.0, 1.0),
        clip(norm_width, 0.0, 1.0),
        clip(norm_height, 0.0, 1.0),
    )


def write_yaml(yaml_path: Path, root: Path) -> None:
    names = "\n".join(f"  {class_id}: {name}" for class_id, name in PROJECT_NAMES.items())
    content = (
        "# Dataset derivado de COCO 2017 Train images para el proyecto.\n"
        f"path: {root.as_posix()}\n"
        "train: train_personal_objects.txt\n"
        "val: val_personal_objects.txt\n\n"
        "names:\n"
        f"{names}\n"
    )
    yaml_path.write_text(content, encoding="utf-8")


def convert_annotations(
    root: Path,
    yaml_path: Path,
    val_ratio: float,
    seed: int,
    max_images: int,
    include_crowd: bool,
) -> None:
    annotation_path = root / "annotations" / "instances_train2017.json"
    images_dir = root / "images" / "train2017"
    labels_dir = root / "labels" / "train2017"

    if not annotation_path.exists():
        raise FileNotFoundError(f"No existe {annotation_path}")
    if not images_dir.exists():
        raise FileNotFoundError(f"No existe {images_dir}")

    labels_dir.mkdir(parents=True, exist_ok=True)

    with annotation_path.open("r", encoding="utf-8") as file:
        data: dict[str, Any] = json.load(file)

    images_by_id = {int(image["id"]): image for image in data["images"]}
    coco_name_to_category_id = {category["name"]: int(category["id"]) for category in data["categories"]}
    category_to_project_id = {
        coco_name_to_category_id[name]: project_id
        for project_id, name in PROJECT_NAMES.items()
        if name in coco_name_to_category_id
    }

    if len(category_to_project_id) != len(PROJECT_NAMES):
        missing = sorted(set(PROJECT_NAMES.values()) - set(coco_name_to_category_id))
        raise RuntimeError(f"Clases no encontradas en COCO: {', '.join(missing)}")

    labels_by_image: dict[int, list[str]] = defaultdict(list)
    selected_images: set[int] = set()

    for annotation in data["annotations"]:
        category_id = int(annotation["category_id"])
        if category_id not in category_to_project_id:
            continue
        if not include_crowd and int(annotation.get("iscrowd", 0)) == 1:
            continue

        image = images_by_id[int(annotation["image_id"])]
        project_id = category_to_project_id[category_id]
        yolo_bbox = coco_bbox_to_yolo(
            [float(value) for value in annotation["bbox"]],
            int(image["width"]),
            int(image["height"]),
        )
        values = " ".join(f"{value:.6f}" for value in yolo_bbox)
        labels_by_image[int(image["id"])].append(f"{project_id} {values}")
        selected_images.add(int(image["id"]))

    selected_ids = sorted(selected_images)
    rng = random.Random(seed)
    rng.shuffle(selected_ids)
    if max_images > 0:
        selected_ids = selected_ids[:max_images]

    val_count = max(1, round(len(selected_ids) * val_ratio))
    val_ids = set(selected_ids[:val_count])
    train_ids = set(selected_ids[val_count:])

    train_list: list[str] = []
    val_list: list[str] = []
    selected_counts: Counter[int] = Counter()

    for image_id in selected_ids:
        image = images_by_id[image_id]
        image_name = image["file_name"]
        image_path = images_dir / image_name
        if not image_path.exists():
            continue

        label_path = labels_dir / f"{Path(image_name).stem}.txt"
        label_lines = labels_by_image[image_id]
        label_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")

        for line in label_lines:
            selected_counts[int(line.split()[0])] += 1

        list_line = f"./images/train2017/{image_name}"
        if image_id in val_ids:
            val_list.append(list_line)
        elif image_id in train_ids:
            train_list.append(list_line)

    (root / "train_personal_objects.txt").write_text("\n".join(train_list) + "\n", encoding="utf-8")
    (root / "val_personal_objects.txt").write_text("\n".join(val_list) + "\n", encoding="utf-8")
    write_yaml(yaml_path, root)

    print(f"[OK] YAML creado: {yaml_path}")
    print(f"[INFO] Imagenes train: {len(train_list)}")
    print(f"[INFO] Imagenes val: {len(val_list)}")
    print("[INFO] Instancias seleccionadas por clase:")
    for project_id, name in PROJECT_NAMES.items():
        print(f"  - {project_id} {name}: {selected_counts[project_id]}")
    print("[INFO] Nota: las imagenes oficiales quedan en images/train2017 y las etiquetas YOLO en labels/train2017.")


def main() -> int:
    args = build_parser().parse_args()
    if not 0 < args.val_ratio < 1:
        raise ValueError("--val-ratio debe estar entre 0 y 1")

    root = Path(args.root)
    images_zip = root / "raw" / "train2017.zip"
    annotations_zip = root / "raw" / "annotations_trainval2017.zip"

    download_if_needed(TRAIN_IMAGES_URL, images_zip)
    download_if_needed(ANNOTATIONS_URL, annotations_zip)
    extract_if_needed(images_zip, root / "images" / "train2017", root / "images")
    extract_if_needed(annotations_zip, root / "annotations" / "instances_train2017.json", root)
    convert_annotations(
        root=root,
        yaml_path=Path(args.yaml),
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_images=args.max_images,
        include_crowd=args.include_crowd,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
