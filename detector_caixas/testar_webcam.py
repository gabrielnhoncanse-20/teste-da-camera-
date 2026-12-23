import cv2

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Não consegui abrir a webcam.")
    raise SystemExit

print("Aperte Q, ESC ou feche a janela no X para desligar a câmera.")

janela = "Teste da webcam"

while True:
    ok, frame = camera.read()
    if not ok:
        print("Falha ao ler a imagem.")
        break

    frame = cv2.flip(frame, 1)  # 1 = inverte na horizontal
    cv2.imshow(janela, frame)

    tecla = cv2.waitKey(1) & 0xFF
    if tecla in (ord("q"), ord("Q"), 27):  # 27 = ESC
        break
    if cv2.getWindowProperty(janela, cv2.WND_PROP_VISIBLE) < 1:  # clicou no X
        break

camera.release()
cv2.destroyAllWindows()
print("Câmera desligada.")