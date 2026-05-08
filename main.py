from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

cv2: Any = None
YOLO: Any = None

DISPLAY_NAMES = {
    "person": "persona",
    "backpack": "mochila",
    "handbag": "bolso/cartera",
    "suitcase": "maleta",
    "laptop": "laptop",
    "cell phone": "celular",
    "book": "libro",
    "bottle": "botella",
    "umbrella": "paraguas",
}


@dataclass
class Detection:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[int, int, int, int]
    center: tuple[int, int]


@dataclass
class ObjectState:
    class_name: str
    first_seen: float
    last_seen: float
    anchor_center: tuple[int, int]
    last_center: tuple[int, int]
    owner_id: int | None = None
    static_since: float | None = None
    unattended_since: float | None = None
    status: str = "moving"
    alerted: bool = False


def load_config(path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise RuntimeError("Falta PyYAML. Instala dependencias con: pip install -r requirements.txt") from exc

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"No existe el archivo de configuracion: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def parse_source(value: Any) -> int | str:
    if isinstance(value, int):
        return value
    text = str(value)
    return int(text) if text.isdigit() else text


def distance(a: tuple[int, int], b: tuple[int, int]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def box_center(xyxy: tuple[int, int, int, int]) -> tuple[int, int]:
    x1, y1, x2, y2 = xyxy
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def display_name(class_name: str) -> str:
    return DISPLAY_NAMES.get(class_name, class_name)


def import_runtime_dependencies() -> None:
    global cv2, YOLO

    try:
        import cv2 as cv2_module
        from ultralytics import YOLO as yolo_class
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Faltan dependencias para ejecutar la camara. "
            "Instalalas con: pip install -r requirements.txt"
        ) from exc

    cv2 = cv2_module
    YOLO = yolo_class


def load_yolo_model(primary_weights: str, fallback_weights: list[str]) -> tuple[Any, str]:
    candidates = [primary_weights, *fallback_weights]
    errors: list[str] = []

    for weights in candidates:
        try:
            print(f"[INFO] Cargando modelo: {weights}")
            return YOLO(weights), weights
        except Exception as exc:  # Ultralytics puede fallar si el peso aun no existe localmente.
            errors.append(f"{weights}: {exc}")

    joined = "\n".join(errors)
    raise RuntimeError(f"No se pudo cargar ningun modelo YOLO.\n{joined}")


def class_name_to_id(model: Any) -> dict[str, int]:
    names = model.names
    if isinstance(names, dict):
        return {str(name): int(idx) for idx, name in names.items()}
    return {str(name): idx for idx, name in enumerate(names)}


def extract_detections(result: Any, model: Any) -> list[Detection]:
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []

    detections: list[Detection] = []
    names = model.names

    xyxy_values = boxes.xyxy.cpu().numpy()
    class_values = boxes.cls.cpu().numpy()
    conf_values = boxes.conf.cpu().numpy()
    id_values = boxes.id.cpu().numpy()

    for xyxy_raw, class_raw, conf_raw, id_raw in zip(xyxy_values, class_values, conf_values, id_values):
        class_id = int(class_raw)
        x1, y1, x2, y2 = [int(v) for v in xyxy_raw]
        class_name = str(names[class_id] if not isinstance(names, dict) else names[class_id])
        xyxy = (x1, y1, x2, y2)
        detections.append(
            Detection(
                track_id=int(id_raw),
                class_id=class_id,
                class_name=class_name,
                confidence=float(conf_raw),
                xyxy=xyxy,
                center=box_center(xyxy),
            )
        )

    return detections


def nearest_person(
    center: tuple[int, int],
    people: dict[int, Detection],
) -> tuple[int | None, float]:
    best_id: int | None = None
    best_distance = float("inf")

    for person_id, person in people.items():
        current_distance = distance(center, person.center)
        if current_distance < best_distance:
            best_id = person_id
            best_distance = current_distance

    return best_id, best_distance


def update_object_state(
    state: ObjectState,
    detection: Detection,
    people: dict[int, Detection],
    now: float,
    logic: dict[str, Any],
) -> ObjectState:
    movement_tolerance = float(logic.get("movement_tolerance_px", 18))
    static_seconds = float(logic.get("static_seconds", 4.0))
    abandoned_seconds = float(logic.get("abandoned_seconds", 6.0))
    owner_distance_px = float(logic.get("owner_distance_px", 180))
    near_person_distance_px = float(logic.get("near_person_distance_px", 160))

    moved_from_anchor = distance(detection.center, state.anchor_center) > movement_tolerance
    if moved_from_anchor:
        state.anchor_center = detection.center
        state.static_since = now
        state.unattended_since = None
        state.status = "moving"
        state.alerted = False
    elif state.static_since is None:
        state.static_since = now

    state.last_seen = now
    state.last_center = detection.center

    nearest_id, nearest_distance = nearest_person(detection.center, people)

    if state.owner_id is None and nearest_id is not None and nearest_distance <= owner_distance_px:
        state.owner_id = nearest_id

    if state.owner_id in people:
        owner_distance = distance(detection.center, people[state.owner_id].center)
        owner_far = owner_distance > owner_distance_px
    else:
        owner_far = True

    person_near = nearest_distance <= near_person_distance_px
    static_duration = now - (state.static_since or now)
    is_static = static_duration >= static_seconds
    is_unattended = is_static and owner_far and not person_near

    if not is_static:
        state.status = "moving"
        state.unattended_since = None
    elif is_unattended:
        if state.unattended_since is None:
            state.unattended_since = now
        unattended_duration = now - state.unattended_since
        state.status = "abandoned" if unattended_duration >= abandoned_seconds else "unattended"
    else:
        state.status = "static"
        state.unattended_since = None

    return state


def draw_label(frame: Any, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    top = max(y - height - baseline - 4, 0)
    cv2.rectangle(frame, (x, top), (x + width + 6, top + height + baseline + 4), color, -1)
    cv2.putText(frame, text, (x + 3, top + height + 1), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_detection(
    frame: Any,
    detection: Detection,
    state: ObjectState | None,
    line_thickness: int,
) -> None:
    x1, y1, x2, y2 = detection.xyxy

    if detection.class_name == "person":
        color = (255, 120, 0)
        label = f"{display_name(detection.class_name)} #{detection.track_id}"
    elif state and state.status == "abandoned":
        color = (0, 0, 255)
        label = f"OBJETO OLVIDADO: {display_name(detection.class_name)} #{detection.track_id}"
    elif state and state.status == "unattended":
        color = (0, 165, 255)
        label = f"desatendido: {display_name(detection.class_name)} #{detection.track_id}"
    elif state and state.status == "static":
        color = (0, 220, 255)
        label = f"quieto: {display_name(detection.class_name)} #{detection.track_id}"
    else:
        color = (0, 200, 0)
        label = f"{display_name(detection.class_name)} #{detection.track_id}"

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, line_thickness)
    draw_label(frame, label, x1, y1, color)


def draw_alert_banner(frame: Any, message: str) -> None:
    height, width = frame.shape[:2]
    banner_height = 58
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, banner_height), (0, 0, 180), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.putText(
        frame,
        message,
        (16, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def play_alert_beep(enabled: bool) -> None:
    if not enabled:
        return
    if sys.platform.startswith("win"):
        try:
            import winsound

            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        except Exception:
            print("\a", end="", flush=True)
    else:
        print("\a", end="", flush=True)


def maybe_save_alert(frame: Any, alerts_dir: Path, object_key: str) -> None:
    alerts_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    safe_key = object_key.replace(":", "_")
    cv2.imwrite(str(alerts_dir / f"alerta_{timestamp}_{safe_key}.jpg"), frame)


def run(config: dict[str, Any], source_override: str | None, weights_override: str | None) -> int:
    import_runtime_dependencies()

    model_config = config.get("model", {})
    tracking_config = config.get("tracking", {})
    logic_config = config.get("forgotten_logic", {})
    display_config = config.get("display", {})

    primary_weights = weights_override or str(model_config.get("weights", "yolo11n.pt"))
    fallback_weights = [str(item) for item in model_config.get("fallback_weights", ["yolo11n.pt", "yolov8n.pt"])]
    model, loaded_weights = load_yolo_model(primary_weights, fallback_weights)
    print(f"[INFO] Modelo activo: {loaded_weights}")

    name_to_id = class_name_to_id(model)
    people_names = set(tracking_config.get("people_classes", ["person"]))
    object_names = set(tracking_config.get("object_classes", ["backpack", "handbag", "suitcase", "laptop"]))
    selected_names = sorted(people_names | object_names)
    selected_class_ids = [name_to_id[name] for name in selected_names if name in name_to_id]
    missing_names = [name for name in selected_names if name not in name_to_id]

    if missing_names:
        print(f"[WARN] Clases no encontradas en el modelo y se ignoraran: {', '.join(missing_names)}")
    if not selected_class_ids:
        raise RuntimeError("Ninguna clase configurada existe en el modelo cargado.")

    source = parse_source(source_override if source_override is not None else config.get("camera", {}).get("source", 0))
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir la fuente de video: {source}", file=sys.stderr)
        return 2

    tracker_name = str(tracking_config.get("tracker", "bytetrack.yaml"))
    imgsz = int(model_config.get("imgsz", 640))
    conf = float(model_config.get("conf", 0.35))
    iou = float(model_config.get("iou", 0.5))
    device = str(model_config.get("device", "auto"))
    device_arg = None if device.lower() == "auto" else device

    show_window = bool(display_config.get("show", True))
    show_fps = bool(display_config.get("show_fps", True))
    line_thickness = int(display_config.get("line_thickness", 2))
    save_alert_frames = bool(display_config.get("save_alert_frames", False))
    alerts_dir = Path(str(display_config.get("alerts_dir", "alerts")))
    alert_popup_seconds = float(display_config.get("alert_popup_seconds", 5.0))
    alert_beep = bool(display_config.get("alert_beep", True))
    max_missing_seconds = float(logic_config.get("max_missing_seconds", 2.0))

    states: dict[str, ObjectState] = {}
    fps = 0.0
    last_frame_time = time.perf_counter()
    alert_message = ""
    alert_until = 0.0

    if show_window:
        cv2.namedWindow("Objetos olvidados - presiona q para salir", cv2.WINDOW_NORMAL)

    print("[INFO] Procesando video. Presiona 'q' o ESC para salir.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            now = time.perf_counter()
            elapsed = now - last_frame_time
            last_frame_time = now
            if elapsed > 0:
                current_fps = 1.0 / elapsed
                fps = current_fps if fps == 0 else (0.9 * fps + 0.1 * current_fps)

            results = model.track(
                frame,
                persist=True,
                tracker=tracker_name,
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                classes=selected_class_ids,
                device=device_arg,
                verbose=False,
            )

            detections = extract_detections(results[0], model) if results else []
            people = {det.track_id: det for det in detections if det.class_name in people_names}
            objects = [det for det in detections if det.class_name in object_names]
            visible_object_keys: set[str] = set()

            for detection in objects:
                object_key = f"{detection.class_name}:{detection.track_id}"
                visible_object_keys.add(object_key)

                if object_key not in states:
                    states[object_key] = ObjectState(
                        class_name=detection.class_name,
                        first_seen=now,
                        last_seen=now,
                        anchor_center=detection.center,
                        last_center=detection.center,
                        static_since=now,
                    )

                states[object_key] = update_object_state(states[object_key], detection, people, now, logic_config)
                state = states[object_key]

                if state.status == "abandoned" and not state.alerted:
                    object_label = display_name(detection.class_name).upper()
                    alert_message = f"ALERTA: {object_label} OLVIDADO"
                    alert_until = now + alert_popup_seconds
                    print(
                        "[ALERTA] Objeto olvidado detectado: "
                        f"{display_name(detection.class_name)} track={detection.track_id} bbox={detection.xyxy}"
                    )
                    play_alert_beep(alert_beep)
                    if save_alert_frames:
                        maybe_save_alert(frame, alerts_dir, object_key)
                    state.alerted = True

            stale_keys = [
                key
                for key, state in states.items()
                if key not in visible_object_keys and now - state.last_seen > max_missing_seconds
            ]
            for key in stale_keys:
                del states[key]

            for detection in detections:
                key = f"{detection.class_name}:{detection.track_id}"
                draw_detection(frame, detection, states.get(key), line_thickness)

            if show_fps:
                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            if alert_message and now <= alert_until:
                draw_alert_banner(frame, alert_message)

            if show_window:
                cv2.imshow("Objetos olvidados - presiona q para salir", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

    finally:
        cap.release()
        if show_window:
            cv2.destroyAllWindows()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Deteccion de objetos olvidados en tiempo real.")
    parser.add_argument("--config", default="config.yaml", help="Ruta del archivo YAML de configuracion.")
    parser.add_argument("--source", default=None, help="Camara 0, ruta de video o URL RTSP.")
    parser.add_argument("--weights", default=None, help="Pesos YOLO a usar, por ejemplo yolo11n.pt.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        config = load_config(args.config)
        return run(config, args.source, args.weights)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
