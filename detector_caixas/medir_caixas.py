from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

DISTANCIA_CM = 20       # câmera até a mesa
ALTURA_CAIXA_CM = 0     # altura das caixas
PX_POR_CM = 28.0        # estimativa para 20 cm; calibre
LIMITE_P = 5            # até 5 cm = P
LIMITE_M = 10           # até 10 cm = M; acima = G

def abrir(indice):
    cam = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cam

modelo = YOLO(str(Path(__file__).parent / "caixa.pt"))
janela = "Medidor de caixas"
cv2.namedWindow(janela)
cv2.createTrackbar("Camera", janela, 0, 3, lambda v: None)

atual = 0
camera = abrir(atual)

while True:
    escolhida = cv2.getTrackbarPos("Camera", janela)
    if escolhida != atual:
        camera.release()
        atual = escolhida
        camera = abrir(atual)

    ok, frame = camera.read()
    if ok:
        frame = cv2.flip(frame, 1)
        resultado = modelo.predict(frame, conf=0.25, imgsz=416, verbose=False)[0]

        for x1, y1, x2, y2 in resultado.boxes.xyxy.int().tolist():
            maior_px = max(x2 - x1, y2 - y1)
            # o topo da caixa está mais perto da câmera que a mesa
            fator = (DISTANCIA_CM - ALTURA_CAIXA_CM) / DISTANCIA_CM
            cm = maior_px / PX_POR_CM * fator
            tamanho = "P" if cm <= LIMITE_P else "M" if cm <= LIMITE_M else "G"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{tamanho} {cm:.1f}cm ({maior_px}px)",
                        (x1, max(y1 - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    else:
        frame = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(frame, f"Camera {atual} indisponivel", (130, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow(janela, frame)
    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
        break
    if cv2.getWindowProperty(janela, cv2.WND_PROP_VISIBLE) < 1:
        break

camera.release()
cv2.destroyAllWindows()