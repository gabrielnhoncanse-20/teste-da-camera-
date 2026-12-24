import os
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageTk
from pygrabber.dshow_graph import FilterGraph

PASTA = Path(__file__).parent / "modelo_3d"

# cantos de cada face vista por fora: cima-esq, cima-dir, baixo-dir, baixo-esq
# (sinais de x = comprimento, y = altura, z = largura)
FACES = {
    "cima":     ["-+-", "++-", "+++", "-++"],
    "baixo":    ["--+", "+-+", "+--", "---"],
    "frente":   ["-++", "+++", "+-+", "--+"],
    "tras":     ["++-", "-+-", "---", "+--"],
    "direita":  ["+++", "++-", "+--", "+-+"],
    "esquerda": ["-+-", "-++", "--+", "---"],
}

app = tk.Tk()
app.title("Sistema de caixas")
camera, fundo, original, atual, maior = None, None, None, None, 0
fotos = {}
campos = {}


def linha(pai, itens=()):
    quadro = ttk.Frame(pai)
    quadro.pack(fill="x", padx=5, pady=3)
    for texto, chave, valor in itens:
        ttk.Label(quadro, text=texto).pack(side="left")
        campos[chave] = tk.StringVar(value=valor)
        ttk.Entry(quadro, textvariable=campos[chave], width=6).pack(side="left", padx=(2, 10))
    return quadro


def botao(pai, texto, comando):
    ttk.Button(pai, text=texto, command=comando).pack(side="left", padx=3)


def num(chave):
    try:
        return float(campos[chave].get().replace(",", "."))
    except ValueError:
        return 1.0


def fator():
    d = max(num("dist"), 1)
    return max(d - num("alt"), 1) / d


def trocar(evento=None):
    global camera, fundo, original, atual
    if camera:
        camera.release()
    camera = cv2.VideoCapture(lista.current(), cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    fundo = original = atual = None


def capturar():
    global fundo
    fundo = None if atual is None else atual.copy()


def calibrar():
    if maior and num("real") > 0:
        campos["pxcm"].set(f"{maior * fator() / num('real'):.2f}")


def achar_objetos():
    dif = cv2.absdiff(atual, fundo).max(axis=2)
    mascara = np.uint8(dif > num("sens")) * 255
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contornos if cv2.contourArea(c) >= 1000]


def cor_predominante(imagem, contorno):
    mascara = np.zeros(imagem.shape[:2], np.uint8)
    cv2.drawContours(mascara, [contorno], -1, 255, -1)
    mascara = cv2.erode(mascara, np.ones((9, 9), np.uint8))
    pixels = imagem[mascara == 255]
    if len(pixels) == 0:
        return 0, 0, 0
    grupos = (pixels // 32).astype(int)
    codigos = grupos[:, 0] * 64 + grupos[:, 1] * 8 + grupos[:, 2]
    b, g, r = pixels[codigos == np.bincount(codigos).argmax()].mean(axis=0)
    return int(r), int(g), int(b)


def salvar_imagem(caminho, imagem):
    # funciona mesmo com acentos no caminho da pasta
    cv2.imencode(".png", imagem)[1].tofile(str(caminho))


def escanear():
    if fundo is None or original is None:
        messagebox.showinfo("Escanear", "Primeiro capture a mesa vazia.")
        return
    objetos = achar_objetos()
    if not objetos:
        messagebox.showinfo("Escanear", "Nenhum objeto encontrado.")
        return
    ret = cv2.minAreaRect(max(objetos, key=cv2.contourArea))
    p = cv2.boxPoints(ret)
    centro = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - centro[1], p[:, 0] - centro[0]))]
    p = np.roll(p, -int(p.sum(axis=1).argmin()), axis=0)
    if np.linalg.norm(p[1] - p[0]) < np.linalg.norm(p[3] - p[0]):
        p = np.roll(p, -1, axis=0)  # lado maior fica na horizontal
    w = max(int(np.linalg.norm(p[1] - p[0])), 2)
    h = max(int(np.linalg.norm(p[3] - p[0])), 2)
    destino = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    matriz = cv2.getPerspectiveTransform(np.float32(p), destino)
    fotos[face.get()] = cv2.warpPerspective(original, matriz, (w, h))
    mostrar_face()


def girar():
    if face.get() in fotos:
        fotos[face.get()] = cv2.rotate(fotos[face.get()], cv2.ROTATE_180)
        mostrar_face()


def mostrar_face(evento=None):
    feitas.set("Faces feitas: " + (", ".join(fotos) or "nenhuma"))
    if face.get() in fotos:
        rgb = cv2.cvtColor(fotos[face.get()], cv2.COLOR_BGR2RGB)
        imagem = Image.fromarray(rgb)
        imagem.thumbnail((200, 90))
        previa.image = ImageTk.PhotoImage(imagem)
    else:
        previa.image = ""
    previa.configure(image=previa.image)


janela_3d = None


def visualizar():
    global janela_3d
    if janela_3d is not None and janela_3d.winfo_exists():
        janela_3d.destroy()
    win = janela_3d = tk.Toplevel(app)
    win.title("Modelo 3D")
    larg_tela, alt_tela = 640, 480
    meio = np.array([num("comp"), num("alto"), num("larg")]).clip(0.1) / 2
    cinza = np.full((50, 50, 3), 128, np.uint8)
    imagens = {nome: fotos.get(nome, cinza).copy() for nome in FACES}
    normais = {"cima": (0, 1, 0), "baixo": (0, -1, 0), "frente": (0, 0, 1),
               "tras": (0, 0, -1), "direita": (1, 0, 0), "esquerda": (-1, 0, 0)}
    v = {"giro": -0.6, "incl": 0.5, "zoom": 1.0, "auto": False, "x": 0, "y": 0}

    barra = ttk.Frame(win, padding=5)
    barra.pack(fill="x")
    tela = tk.Label(win, cursor="fleur")

    def desenhar():
        cg, sg = np.cos(v["giro"]), np.sin(v["giro"])
        ci, si = np.cos(v["incl"]), np.sin(v["incl"])
        rot = (np.array([[1, 0, 0], [0, ci, -si], [0, si, ci]])
               @ np.array([[cg, 0, sg], [0, 1, 0], [-sg, 0, cg]]))
        raio = np.linalg.norm(meio)
        dist = 4 * raio
        foco = v["zoom"] * 0.38 * alt_tela * dist / raio
        quadro = np.full((alt_tela, larg_tela, 3), 40, np.uint8)
        for nome, cantos in FACES.items():
            p = np.array([[1 if s == "+" else -1 for s in c] for c in cantos]) * meio
            p = p @ rot.T
            normal = rot @ np.array(normais[nome])
            if normal @ (np.array([0, 0, dist]) - p.mean(axis=0)) <= 0:
                continue  # face virada para o outro lado
            fundo_z = dist - p[:, 2]
            tela_p = np.float32(np.column_stack(
                [larg_tela / 2 + foco * p[:, 0] / fundo_z,
                 alt_tela / 2 - foco * p[:, 1] / fundo_z]))
            img = imagens[nome]
            h, w = img.shape[:2]
            origem = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            matriz = cv2.getPerspectiveTransform(origem, tela_p)
            face_img = cv2.warpPerspective(img, matriz, (larg_tela, alt_tela))
            mascara = np.zeros((alt_tela, larg_tela), np.uint8)
            cv2.fillConvexPoly(mascara, tela_p.astype(int), 255)
            quadro[mascara == 255] = face_img[mascara == 255]
            cv2.polylines(quadro, [tela_p.astype(int)], True, (200, 200, 200), 1)
        tela.image = ImageTk.PhotoImage(
            Image.fromarray(cv2.cvtColor(quadro, cv2.COLOR_BGR2RGB)))
        tela.configure(image=tela.image)

    def clicar(e):
        v["x"], v["y"] = e.x, e.y

    def arrastar(e):
        v["giro"] += (e.x - v["x"]) * 0.01
        v["incl"] += (e.y - v["y"]) * 0.01
        clicar(e)
        desenhar()

    def zoom(valor):
        v["zoom"] = min(max(v["zoom"] * valor, 0.3), 4.0)
        desenhar()

    def resetar():
        v.update(giro=-0.6, incl=0.5, zoom=1.0, auto=False)
        desenhar()

    def animar():
        if win.winfo_exists() and v["auto"]:
            v["giro"] += 0.04
            desenhar()
            win.after(40, animar)

    def girar_auto():
        v["auto"] = not v["auto"]
        animar()

    botao(barra, "Zoom +", lambda: zoom(1.2))
    botao(barra, "Zoom -", lambda: zoom(1 / 1.2))
    botao(barra, "Girar 360° (liga/desliga)", girar_auto)
    botao(barra, "Resetar", resetar)
    tela.pack()
    tela.bind("<Button-1>", clicar)
    tela.bind("<B1-Motion>", arrastar)
    win.bind("<MouseWheel>", lambda e: zoom(1.1 if e.delta > 0 else 1 / 1.1))
    desenhar()


def gerar():
    if not fotos:
        messagebox.showinfo("Modelo 3D", "Escaneie pelo menos uma face.")
        return
    PASTA.mkdir(exist_ok=True)
    meio = {"x": num("comp") / 2, "y": num("alto") / 2, "z": num("larg") / 2}
    obj = ["mtllib caixa.mtl", "vt 0 1", "vt 0 0", "vt 1 0", "vt 1 1"]
    mtl = []
    for i, (nome, cantos) in enumerate(FACES.items()):
        cinza = np.full((50, 50, 3), 128, np.uint8)  # face não escaneada
        salvar_imagem(PASTA / f"{nome}.png", fotos.get(nome, cinza))
        mtl += [f"newmtl {nome}", "Kd 1 1 1", f"map_Kd {nome}.png"]
        for sx, sy, sz in (cantos[0], cantos[3], cantos[2], cantos[1]):
            x = meio["x"] if sx == "+" else -meio["x"]
            y = meio["y"] if sy == "+" else -meio["y"]
            z = meio["z"] if sz == "+" else -meio["z"]
            obj.append(f"v {x} {y} {z}")
        n = i * 4
        obj += [f"usemtl {nome}", f"f {n+1}/1 {n+2}/2 {n+3}/3 {n+4}/4"]
    (PASTA / "caixa.obj").write_text("\n".join(obj))
    (PASTA / "caixa.mtl").write_text("\n".join(mtl))
    visualizar()


def nova_caixa():
    if not messagebox.askyesno("Nova caixa", "Apagar o escaneamento anterior?"):
        return
    fotos.clear()
    for nome in [f"{f}.png" for f in FACES] + ["caixa.obj", "caixa.mtl"]:
        (PASTA / nome).unlink(missing_ok=True)
    face.current(0)
    mostrar_face()


def abrir_pasta():
    PASTA.mkdir(exist_ok=True)
    os.startfile(PASTA)


# barra comum às duas abas
topo = linha(app)
lista = ttk.Combobox(topo, state="readonly", width=30)
lista.pack(side="left")
lista.bind("<<ComboboxSelected>>", trocar)
botao(topo, "Capturar mesa vazia", capturar)
ttk.Label(topo, text="Sensibilidade").pack(side="left", padx=(8, 2))
campos["sens"] = tk.StringVar(value="30")
ttk.Entry(topo, textvariable=campos["sens"], width=5).pack(side="left")

abas = ttk.Notebook(app)
abas.pack(fill="x", padx=5)
aba_medir, aba_3d = ttk.Frame(abas), ttk.Frame(abas)
abas.add(aba_medir, text="  Medir  ")
abas.add(aba_3d, text="  Escanear 3D  ")

linha(aba_medir, [("Distância (cm)", "dist", "33"), ("Altura caixa", "alt", "1,5"),
                  ("P até", "p", "5"), ("M até", "m", "10")])
l = linha(aba_medir, [("Px/cm", "pxcm", "15"), ("Lado real (cm)", "real", "8,5")])
botao(l, "Calibrar", calibrar)
status = ttk.Label(aba_medir, font=("Segoe UI", 12, "bold"))
status.pack(anchor="w", padx=5)

linha(aba_3d, [("Comprimento", "comp", "8,5"), ("Largura", "larg", "6"),
               ("Altura", "alto", "1,5")])
l = linha(aba_3d)
face = ttk.Combobox(l, state="readonly", values=list(FACES), width=10)
face.current(0)
face.pack(side="left")
face.bind("<<ComboboxSelected>>", mostrar_face)
botao(l, "Escanear face", escanear)
botao(l, "Girar 180°", girar)
botao(l, "Gerar 3D", gerar)
botao(l, "Abrir pasta", abrir_pasta)
botao(l, "Nova caixa", nova_caixa)
feitas = tk.StringVar(value="Faces feitas: nenhuma")
ttk.Label(aba_3d, textvariable=feitas).pack(anchor="w", padx=5)
previa = ttk.Label(aba_3d)
previa.pack()

video = ttk.Label(app)
video.pack()


def mostrar():
    global original, atual, maior
    ok, frame = camera.read() if camera else (False, None)
    maior = 0
    if not ok:
        status["text"] = "Sem imagem. Escolha outra câmera."
        app.after(100, mostrar)
        return
    original = frame.copy()
    atual = cv2.GaussianBlur(frame, (5, 5), 0)
    medindo = abas.index("current") == 0
    total = {"P": 0, "M": 0, "G": 0}
    for c in (achar_objetos() if fundo is not None else []):
        ret = cv2.minAreaRect(c)
        pontos = cv2.boxPoints(ret).astype(int)
        cv2.drawContours(frame, [pontos], 0, (0, 255, 0), 2)
        if not medindo:
            continue
        px = max(ret[1])
        maior = max(maior, px)
        esc = fator() / max(num("pxcm"), 0.1)
        cm = px * esc
        t = "P" if cm <= num("p") else "M" if cm <= num("m") else "G"
        total[t] += 1
        x, y = pontos.min(axis=0)
        cv2.putText(frame, f"{t} {cm:.1f} x {min(ret[1]) * esc:.1f}cm",
                    (int(x), max(int(y) - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        r, g, b = cor_predominante(atual, c)
        xq = min(max(int(x), 0), 400)
        yq = min(int(pontos[:, 1].max()) + 8, 445)
        cv2.rectangle(frame, (xq, yq), (xq + 30, yq + 30), (b, g, r), -1)
        cv2.rectangle(frame, (xq, yq), (xq + 30, yq + 30), (255, 255, 255), 2)
        cv2.putText(frame, f"RGB({r}, {g}, {b})", (xq + 38, yq + 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    status["text"] = (f"P: {total['P']}  M: {total['M']}  G: {total['G']}"
                      if fundo is not None else "Deixe a mesa vazia e capture")
    video.image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    video.configure(image=video.image)
    app.after(30, mostrar)


lista["values"] = FilterGraph().get_input_devices()
if lista["values"]:
    lista.current(len(lista["values"]) - 1)
    trocar()
mostrar()
app.mainloop()