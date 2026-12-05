# Aplicación de demostración en vivo / por captura con OpenCV para EcoSort-CNN.
# - Apunta por defecto al modelo recomendado (`modelo_clase_seed777.keras`).
# - Envuelve texto largo en dos líneas para evitar truncamiento en bordes.
# - Suaviza probabilidades en modo continuo mediante promedio móvil de 5 frames.
# - Permite salir con 'q' o 'ESC'.

import argparse
import os
import sys
import textwrap
from collections import deque
from pathlib import Path

# Para el usuario con linux NixOS, necesario para que se carge la interfaz
if sys.platform.startswith("linux"):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from config import MODELS_DIR, RESULTS_DIR
from predict import EcoSortPredictor


def find_available_camera(max_index: int = 5) -> int | None:
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            if ret:
                return idx
    return None


def draw_overlay(frame, result: dict, mode_text: str):
    annotated = frame.copy()
    _, w, _ = annotated.shape

    is_unk = result["is_unknown"]
    color = (0, 165, 255) if is_unk else (46, 204, 113)

    action_text = f"Destino [{result['profile']}]: {result['container_action']}"
    max_chars = max(45, int(w / 10))
    wrapped_lines = textwrap.wrap(action_text, width=max_chars)[:2]

    panel_height = 105 + (22 * max(1, len(wrapped_lines)))
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_height), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.74, annotated, 0.26, 0, annotated)

    title = f"Clase: {result['label'].upper()} ({result['confidence'] * 100:.1f}% | tau={result['tau']:.2f})"
    cv2.putText(
        annotated,
        title,
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        color,
        2,
        cv2.LINE_AA,
    )

    y_pos = 62
    for line in wrapped_lines:
        cv2.putText(
            annotated,
            line,
            (15, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        y_pos += 22

    controls = (
        f"Modo: {mode_text} | [C] Capturar  [L] Live ON/OFF  [S] Guardar  [Q/ESC] Salir"
    )
    cv2.putText(
        annotated,
        controls,
        (15, y_pos + 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )
    return annotated


def main():
    parser = argparse.ArgumentParser(description="Demo OpenCV EcoSort-CNN")
    parser.add_argument(
        "--model", type=str, default=str(MODELS_DIR / "modelo_clase_seed777.keras")
    )
    parser.add_argument(
        "--calibration",
        type=str,
        default=str(MODELS_DIR / "calibration_clase_seed777.json"),
    )
    parser.add_argument(
        "--profile", type=str, default="cdmx_2026", choices=["binario", "cdmx_2026"]
    )
    parser.add_argument(
        "--image", type=str, default=None, help="Ruta a imagen estática (omite webcam)"
    )
    parser.add_argument(
        "--camera", type=int, default=None, help="Índice de cámara (/dev/videoX)"
    )
    parser.add_argument(
        "--live", action="store_true", help="Iniciar en modo inferencia continua"
    )
    parser.add_argument(
        "--headless", action="store_true", help="Guardar salida sin abrir ventana GUI"
    )
    args = parser.parse_args()

    predictor = EcoSortPredictor(
        model_path=args.model,
        calibration_path=args.calibration,
        profile=args.profile,
    )

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise FileNotFoundError(f"No se pudo leer la imagen: {args.image}")
        res = predictor.predict_bgr(img)
        print(res)
        annotated = draw_overlay(img, res, "IMAGEN ESTATICA")
        out_path = RESULTS_DIR / f"demo_pred_{Path(args.image).stem}.jpg"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), annotated)
        print(f"Imagen anotada guardada en: {out_path}")

        if not args.headless:
            cv2.imshow("EcoSort-CNN Demo", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    cam_idx = args.camera if args.camera is not None else find_available_camera()
    if cam_idx is None:
        raise RuntimeError(
            "No se detectó cámara disponible. Verifica permisos en grupo 'video' (/dev/video*) o usa --image."
        )

    cap = cv2.VideoCapture(cam_idx)
    live_mode = args.live
    prob_buffer: deque[np.ndarray] = deque(maxlen=5)
    last_result = {
        "label": "esperando captura",
        "confidence": 0.0,
        "tau": predictor.tau,
        "is_unknown": True,
        "profile": args.profile,
        "container_action": "Presiona 'C' para analizar o 'L' para modo continuo",
    }

    print(f"Cámara {cam_idx} iniciada. Presiona 'q' o 'ESC' para salir.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error leyendo cuadro de cámara.")
            break

        if live_mode:
            probs = predictor.predict_probs_bgr(frame)
            prob_buffer.append(probs)
            avg_probs = np.mean(prob_buffer, axis=0)
            last_result = predictor.format_prediction(avg_probs)

        mode_str = "CONTINUO (LIVE - 5F)" if live_mode else "POR CAPTURA"
        display = draw_overlay(frame, last_result, mode_str)
        cv2.imshow("EcoSort-CNN Demo", display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("c"):
            prob_buffer.clear()
            last_result = predictor.predict_bgr(frame)
            print("Predicción:", last_result)
        elif key == ord("l"):
            live_mode = not live_mode
            prob_buffer.clear()
        elif key == ord("s"):
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            save_path = RESULTS_DIR / "captura_demo_opencv.jpg"
            cv2.imwrite(str(save_path), display)
            print(f"Captura guardada en {save_path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
