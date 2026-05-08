from __future__ import annotations

import argparse
import random
import shutil
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path


COCO128_URL = "https://ultralytics.com/assets/coco128.zip"

# COCO uses the 80-class YOLO order. The project keeps only the classes
# needed by the abandoned-object demo and remaps them to consecutive ids.
CLASS_MAP = {
    0: (0, "person"),
    24: (1, "backpack"),
    26: (2, "handbag"),
    28: (3, "suitcase"),
    63: (4, "laptop"),
    67: (5, "cell phone"),
    73: (6, "book"),
    39: (7, "bottle"),
    25: (8, "umbrella"),
}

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
            "Descarga COCO128 y crea un subconjunto en formato YOLO para "
            "personas y objetos personales."
        )
    )
    parser.add_argument("--url", default=COCO128_URL)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--output", default="data/coco_personal_objects")
    parser.add_argument("--yaml", default="data/coco_personal_objects.yaml")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def download_if_needed(url: str, zip_path: Path) -> None:
    if zip_path.exists():
        return

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Descargando {url}")
    urllib.request.urlretrieve(url, zip_path)
    print(f"[INFO] Archivo descargado: {zip_path}")


def extract_if_needed(zip_path: Path, raw_dir: Path) -> Path:
    dataset_dir = raw_dir / "coco128"
    if dataset_dir.exists():
        return dataset_dir

    print(f"[INFO] Extrayendo {zip_path}")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(raw_dir)
    return dataset_dir


def remap_label_file(label_path: Path) -> tuple[list[str], Counter[int]]:
    remapped: list[str] = []
    counts: Counter[int] = Counter()

    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) != 5:
            continue

        coco_id = int(float(parts[0]))
        if coco_id not in CLASS_MAP:
            continue

        new_id, _ = CLASS_MAP[coco_id]
        remapped.append(" ".join([str(new_id), *parts[1:]]))
        counts[new_id] += 1

    return remapped, counts


def find_image(images_dir: Path, stem: str) -> Path | None:
    for suffix in (".jpg", ".jpeg", ".png"):
        candidate = images_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def reset_output_dirs(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Ya existe {output_dir}. Usa --overwrite si quieres regenerarlo."
            )
        shutil.rmtree(output_dir)

    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)


def write_dataset_yaml(yaml_path: Path, output_dir: Path) -> None:
    names = "\n".join(f"  {class_id}: {name}" for class_id, name in PROJECT_NAMES.items())
    content = (
        "# Dataset generado desde COCO128 para el proyecto de objetos olvidados.\n"
        f"path: {output_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "names:\n"
        f"{names}\n"
    )
    yaml_path.write_text(content, encoding="utf-8")


def create_dataset(
    coco_dir: Path,
    output_dir: Path,
    yaml_path: Path,
    val_ratio: float,
    seed: int,
    overwrite: bool,
) -> None:
    images_dir = coco_dir / "images" / "train2017"
    labels_dir = coco_dir / "labels" / "train2017"

    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(f"No se encontro la estructura esperada dentro de {coco_dir}")

    samples: list[tuple[Path, list[str], Counter[int]]] = []
    total_counts: Counter[int] = Counter()

    for label_path in sorted(labels_dir.glob("*.txt")):
        lines, counts = remap_label_file(label_path)
        if not lines:
            continue

        image_path = find_image(images_dir, label_path.stem)
        if image_path is None:
            continue

        samples.append((image_path, lines, counts))
        total_counts.update(counts)

    if not samples:
        raise RuntimeError("No se encontraron imagenes con las clases seleccionadas.")

    rng = random.Random(seed)
    rng.shuffle(samples)
    val_count = max(1, round(len(samples) * val_ratio))
    split_samples = {
        "val": samples[:val_count],
        "train": samples[val_count:],
    }

    reset_output_dirs(output_dir, overwrite)

    split_counts: dict[str, Counter[int]] = {"train": Counter(), "val": Counter()}
    for split, items in split_samples.items():
        for image_path, lines, counts in items:
            shutil.copy2(image_path, output_dir / "images" / split / image_path.name)
            label_out = output_dir / "labels" / split / f"{image_path.stem}.txt"
            label_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
            split_counts[split].update(counts)

    write_dataset_yaml(yaml_path, output_dir)

    print(f"[OK] Dataset creado en: {output_dir}")
    print(f"[OK] YAML creado en: {yaml_path}")
    print(f"[INFO] Imagenes train: {len(split_samples['train'])}")
    print(f"[INFO] Imagenes val: {len(split_samples['val'])}")
    print("[INFO] Instancias por clase:")
    for class_id, name in PROJECT_NAMES.items():
        total = total_counts[class_id]
        train = split_counts["train"][class_id]
        val = split_counts["val"][class_id]
        print(f"  - {class_id} {name}: total={total}, train={train}, val={val}")


def main() -> int:
    args = build_parser().parse_args()
    raw_dir = Path(args.raw_dir)
    zip_path = raw_dir / "coco128.zip"
    output_dir = Path(args.output)
    yaml_path = Path(args.yaml)

    if not 0 < args.val_ratio < 1:
        raise ValueError("--val-ratio debe estar entre 0 y 1")

    download_if_needed(args.url, zip_path)
    coco_dir = extract_if_needed(zip_path, raw_dir)
    create_dataset(coco_dir, output_dir, yaml_path, args.val_ratio, args.seed, args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
