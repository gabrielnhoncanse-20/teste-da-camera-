from pathlib import Path
import cv2
from ultralytics import YOLO

modelo = YOLO(str(Path(__file__).parent / "caixa.pt"))

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not camera.isOpened():
    print("Não consegui abrir a webcam.")
    raise SystemExit

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

janela = "Detector de caixas"
contador = 0

while True:
    ok, frame = camera.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)

    if contador % 3 == 0:  # analisa 1 a cada 3 imagens
        resultado = modelo.predict(frame, conf=0.25, imgsz=320, verbose=False)[0]
    contador += 1

    imagem = resultado.plot(img=frame.copy())
    cv2.putText(imagem, f"Caixas: {len(resultado.boxes)}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow(janela, imagem)

    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
        break
    if cv2.getWindowProperty(janela, cv2.WND_PROP_VISIBLE) < 1:
        break

camera.release()
cv2.destroyAllWindows()