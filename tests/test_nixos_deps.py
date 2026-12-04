import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

libs = ["numpy", "scipy", "PIL", "matplotlib", "cv2", "tensorflow", "keras"]
print(f"Python {sys.version.split()[0]} ({sys.platform})\n")

for lib in libs:
    try:
        mod = __import__(lib)
        ver = getattr(mod, "__version__", "OK")
        print(f"[OK]    {lib:<12} -> {ver}")
    except Exception as e:
        print(f"[ERROR] {lib:<12} -> {type(e).__name__}: {e}")

try:
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    print(f"\n[GPU]   {gpus if gpus else 'No detectada (solo CPU)'}")
except Exception:
    pass

try:
    import cv2, numpy as np

    img = np.zeros((100, 300, 3), dtype=np.uint8)
    cv2.imshow("Test Hyprland", img)
    cv2.waitKey(500)
    cv2.destroyAllWindows()
    print("[GUI]   Ventana OpenCV OK")
except Exception as e:
    print(f"[GUI]   Error en ventana OpenCV -> {type(e).__name__}: {e}")
