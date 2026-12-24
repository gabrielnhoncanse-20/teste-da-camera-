import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk
from pygrabber.dshow_graph import FilterGraph

app = tk.Tk()
app.title("Medidor de caixas")
camera, fundo, atual, maior = None, None, None, 0

barra = ttk.Frame(app, padding=5)
barra.pack(fill="x")
topo = ttk.Frame(barra)
topo.pack(fill="x")
lista = ttk.Combobox(topo, state="readonly", width=30)
lista.pack(side="left")

campos = {}
def linha(itens):
    quadro = ttk.Frame(barra)
    quadro.pack(fill="x", pady=3)
    for texto, chave, valor in itens:
        ttk.Label(quadro, text=texto).pack(side="left")
        campos[chave] = tk.StringVar(value=valor)
        ttk.Entry(quadro, textvariable=campos[chave], width=6).pack(side="left", padx=(2, 10))

linha([("Distância (cm)", "dist", "33"), ("Altura caixa", "alt", "1,5"),
       ("P até", "p", "5"), ("M até", "m", "10")])
linha([("Sensibilidade", "sens", "30"), ("Px/cm", "pxcm", "15"),
       ("Lado real (cm)", "real", "8,5")])

def num(chave):
    try:
        return float(campos[chave].get().replace(",", "."))
    except ValueError:
        return 1.0

def fator():
    d = max(num("dist"), 1)
    return max(d - num("alt"), 1) / d

def trocar(evento=None):
    global camera, fundo
    if camera:
        camera.release()
    camera = cv2.VideoCapture(lista.current(), cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    fundo = None

def capturar():
    global fundo
    fundo = None if atual is None else atual.copy()

def calibrar():
    if maior and num("real") > 0:
        campos["pxcm"].set(f"{maior * fator() / num('real'):.2f}")

lista.bind("<<ComboboxSelected>>", trocar)
ttk.Button(topo, text="Capturar mesa vazia", command=capturar).pack(side="left", padx=5)
ttk.Button(topo, text="Calibrar", command=calibrar).pack(side="left")
status = ttk.Label(barra, font=("Segoe UI", 12, "bold"))
status.pack(anchor="w")
video = ttk.Label(app)
video.pack()

def mostrar():
    global atual, maior
    ok, frame = camera.read() if camera else (False, None)
    maior = 0
    if ok:
        atual = cv2.GaussianBlur(frame, (5, 5), 0)
        if fundo is None:
            status["text"] = "Deixe a mesa vazia e clique em Capturar mesa vazia"
        else:
            dif = cv2.absdiff(atual, fundo).max(axis=2)
            mascara = np.uint8(dif > num("sens")) * 255
            mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
            contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            total = {"P": 0, "M": 0, "G": 0}
            for c in contornos:
                if cv2.contourArea(c) < 1000:  # ignora ruído
                    continue
                ret = cv2.minAreaRect(c)  # retângulo que acompanha a inclinação
                px = max(ret[1])
                maior = max(maior, px)
                esc = fator() / max(num("pxcm"), 0.1)
                cm = px * esc
                t = "P" if cm <= num("p") else "M" if cm <= num("m") else "G"
                total[t] += 1
                pontos = cv2.boxPoints(ret).astype(int)
                cv2.drawContours(frame, [pontos], 0, (0, 255, 0), 2)
                x, y = pontos.min(axis=0)
                cv2.putText(frame, f"{t} {cm:.1f} x {min(ret[1]) * esc:.1f}cm",
                            (int(x), max(int(y) - 8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            status["text"] = f"P: {total['P']}  M: {total['M']}  G: {total['G']}"
        foto = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        video.configure(image=foto)
        video.image = foto
    else:
        status["text"] = "Sem imagem. Escolha outra câmera."
    app.after(30, mostrar)

lista["values"] = FilterGraph().get_input_devices()
if lista["values"]:
    lista.current(len(lista["values"]) - 1)
    trocar()
mostrar()
app.mainloop()