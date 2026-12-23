from pathlib import Path
import cv2
from ultralytics import YOLO

PX_POR_CM = 10.0  # ajuste na calibração
LIMITE_P = 10     # até 10 cm = P
LIMITE_M = 20     # até 20 cm = M; acima disso = G

modelo = YOLO(str(Path(__file__).parent / "caixa.pt"))
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

janela = "Medidor de caixas"

while True:
    ok, frame = camera.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    resultado = modelo.predict(frame, conf=0.25, imgsz=416, verbose=False)[0]

    for x1, y1, x2, y2 in resultado.boxes.xyxy.int().tolist():
        maior_px = max(x2 - x1, y2 - y1)
        cm = maior_px / PX_POR_CM
        tamanho = "P" if cm <= LIMITE_P else "M" if cm <= LIMITE_M else "G"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{tamanho} {cm:.1f}cm ({maior_px}px)",
                    (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow(janela, frame)
    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
        break
    if cv2.getWindowProperty(janela, cv2.WND_PROP_VISIBLE) < 1:
        break

camera.release()
cv2.destroyAllWindows()