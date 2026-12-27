"""Medidor de caixas e montagem de modelo 3D com webcam."""
import os
import tkinter as tk
from pathlib import Path
from tkinter import ttk, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk
from pygrabber.dshow_graph import FilterGraph

# ---------------------------------------------------------------- constantes
PASTA = Path(__file__).parent / "modelo_3d"
LARGURA = 640          # largura usada na tela e nas medidas
AREA_MINIMA = 1000     # objetos menores que isso são ruído
VERDE, BRANCO = (0, 255, 0), (255, 255, 255)

# cantos vistos por fora (cima-esq, cima-dir, baixo-dir, baixo-esq) e direção
# x = comprimento, y = altura, z = largura
FACES = {
    "cima":     (("-+-", "++-", "+++", "-++"), (0, 1, 0)),
    "baixo":    (("--+", "+-+", "+--", "---"), (0, -1, 0)),
    "frente":   (("-++", "+++", "+-+", "--+"), (0, 0, 1)),
    "tras":     (("++-", "-+-", "---", "+--"), (0, 0, -1)),
    "direita":  (("+++", "++-", "+--", "+-+"), (1, 0, 0)),
    "esquerda": (("-+-", "-++", "--+", "---"), (-1, 0, 0)),
}

GUIA = {
    "cima": "Face de cima para a câmera, lado comprido na horizontal.",
    "frente": "Tombe para mostrar a frente, com o topo para o alto da imagem.",
    "direita": "Mostre o lado curto direito, com o topo para o alto.",
    "tras": "Mostre a parte de trás, com o topo para o alto.",
    "esquerda": "Mostre o lado curto esquerdo, com o topo para o alto.",
    "baixo": "Fundo para a câmera, com a frente para o alto da imagem.",
}
PLANIFICADA = {"tras": (1, 0), "esquerda": (0, 1), "cima": (1, 1),
               "direita": (2, 1), "frente": (1, 2), "baixo": (1, 3)}


# ---------------------------------------------------------------- imagem
def achar_objetos(imagem, fundo, sensibilidade):
    diferenca = cv2.absdiff(imagem, fundo).max(axis=2)
    mascara = np.uint8(diferenca > sensibilidade) * 255
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contornos if cv2.contourArea(c) >= AREA_MINIMA]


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


def recortar(imagem, cantos):
    """Endireita o retângulo, deixando o lado maior na horizontal."""
    centro = cantos.mean(axis=0)
    angulos = np.arctan2(cantos[:, 1] - centro[1], cantos[:, 0] - centro[0])
    p = cantos[np.argsort(angulos)]
    p = np.roll(p, -int(p.sum(axis=1).argmin()), axis=0)
    if np.linalg.norm(p[1] - p[0]) < np.linalg.norm(p[3] - p[0]):
        p = np.roll(p, -1, axis=0)
    w = max(int(np.linalg.norm(p[1] - p[0])), 2)
    h = max(int(np.linalg.norm(p[3] - p[0])), 2)
    destino = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    matriz = cv2.getPerspectiveTransform(np.float32(p), destino)
    foto = cv2.warpPerspective(imagem, matriz, (w, h), flags=cv2.INTER_CUBIC)
    return foto, matriz


def limites_sem_mesa(foto, mesa):
    """Acha as bordas que têm a cor da mesa (inclusive com sombra)."""
    def cor(img):
        img = img.astype(np.float32) + 1
        return img / img.sum(axis=2, keepdims=True)

    igual = np.abs(cor(foto) - cor(mesa)).sum(axis=2) < 0.05
    h, w = igual.shape

    def contar(linhas):
        n, limite = 0, int(len(linhas) * 0.3)  # corta no máximo 30%
        while n < limite and linhas[n].mean() > 0.5:
            n += 1
        return n

    return (contar(igual.T), contar(igual),
            w - contar(igual.T[::-1]), h - contar(igual[::-1]))


def para_tk(imagem):
    return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)))


# ---------------------------------------------------------------- modelo 3D
def vertices(cantos, meio):
    return np.array([[1 if s == "+" else -1 for s in c] for c in cantos]) * meio


RETANGULO = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])


def criar_malha(contorno, meio):
    """Levanta o contorno visto de cima. Retorna (face, pontos 3D, uv)."""
    uv = np.array(contorno, dtype=float)
    u, v = uv[:, 0], uv[:, 1]
    if np.sum(v * np.roll(u, -1) - u * np.roll(v, -1)) < 0:
        uv = uv[::-1]  # sentido anti-horário visto de cima
    comp, alto, larg = meio * 2

    def ponto(p, y):
        return [(p[0] - 0.5) * comp, y, (p[1] - 0.5) * larg]

    cima = np.array([ponto(p, meio[1]) for p in uv])
    baixo = np.array([ponto(p, -meio[1]) for p in uv])[::-1]
    malha = [("cima", cima, uv),
             ("baixo", baixo, np.column_stack([uv[:, 0], 1 - uv[:, 1]])[::-1])]
    for a, b in zip(uv, np.roll(uv, -1, axis=0)):
        nx, nz = -(b[1] - a[1]) * larg, (b[0] - a[0]) * comp
        if abs(nz) >= abs(nx):
            nome = "frente" if nz > 0 else "tras"
            us = [p[0] if nz > 0 else 1 - p[0] for p in (a, b)]
        else:
            nome = "direita" if nx > 0 else "esquerda"
            us = [1 - p[1] if nx > 0 else p[1] for p in (a, b)]
        pontos = np.array([ponto(a, meio[1]), ponto(a, -meio[1]),
                           ponto(b, -meio[1]), ponto(b, meio[1])])
        coords = np.array([[us[0], 0], [us[0], 1], [us[1], 1], [us[1], 0]])
        malha.append((nome, pontos, coords))
    return malha


def salvar_modelo(fotos, malha):
    PASTA.mkdir(exist_ok=True)
    obj, mtl = ["mtllib caixa.mtl"], []
    for nome in FACES:
        # imencode + tofile funciona com acentos no caminho
        cv2.imencode(".png", fotos[nome])[1].tofile(str(PASTA / f"{nome}.png"))
        mtl += [f"newmtl {nome}", "Kd 1 1 1", f"map_Kd {nome}.png"]
    stl, n = ["solid caixa"], 1
    for nome, pontos, uv in malha:
        obj += [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in pontos]
        obj += [f"vt {u:.4f} {1 - v:.4f}" for u, v in uv]
        obj += [f"usemtl {nome}",
                "f " + " ".join(f"{i}/{i}" for i in range(n, n + len(pontos)))]
        n += len(pontos)
        # STL: em milímetros e com o eixo Z para cima
        mm = np.column_stack([pontos[:, 0], -pontos[:, 2], pontos[:, 1]]) * 10
        for i in range(1, len(mm) - 1):
            tri = mm[[0, i, i + 1]]
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            normal = normal / (np.linalg.norm(normal) or 1)
            stl.append("facet normal %.4f %.4f %.4f\nouter loop" % tuple(normal))
            stl += ["vertex %.4f %.4f %.4f" % tuple(p) for p in tri]
            stl.append("endloop\nendfacet")
    stl.append("endsolid caixa")
    (PASTA / "caixa.obj").write_text("\n".join(obj))
    (PASTA / "caixa.mtl").write_text("\n".join(mtl))
    (PASTA / "caixa.stl").write_text("\n".join(stl))


class Visualizador(tk.Toplevel):
    W, H = 800, 600

    def __init__(self, pai, fotos, meio, malha):
        super().__init__(pai)
        self.title("Modelo 3D")
        self.fotos, self.meio, self.malha = fotos, meio, malha
        self.animacao = None
        barra = ttk.Frame(self, padding=5)
        barra.pack(fill="x")
        for texto, comando in (("Zoom +", lambda: self.zoom_por(1.2)),
                               ("Zoom -", lambda: self.zoom_por(1 / 1.2)),
                               ("Girar 360°", self.alternar_giro),
                               ("Cima", lambda: self.vista(0, np.pi / 2)),
                               ("Frente", lambda: self.vista(0, 0)),
                               ("Lado", lambda: self.vista(-np.pi / 2, 0)),
                               ("Salvar imagem", self.salvar_vista),
                               ("Resetar", self.resetar)):
            ttk.Button(barra, text=texto, command=comando).pack(side="left", padx=3)
        self.tela = tk.Label(self, cursor="fleur")
        self.tela.pack()
        self.tela.bind("<Button-1>", self.clicar)
        self.tela.bind("<B1-Motion>", self.arrastar)
        self.bind("<MouseWheel>", lambda e: self.zoom_por(1.1 if e.delta > 0 else 1 / 1.1))
        self.resetar()

    def vista(self, giro, incl):
        self.parar()
        self.giro, self.incl = giro, incl
        self.desenhar()

    def salvar_vista(self):
        cv2.imencode(".png", self.quadro)[1].tofile(str(PASTA / "vista.png"))
        messagebox.showinfo("Imagem", "Salva como vista.png", parent=self)

    def resetar(self):
        self.parar()
        self.giro, self.incl, self.zoom = -0.6, 0.5, 1.0
        self.desenhar()

    def clicar(self, e):
        self.x, self.y = e.x, e.y

    def arrastar(self, e):
        self.giro += (e.x - self.x) * 0.01
        self.incl += (e.y - self.y) * 0.01
        self.clicar(e)
        self.desenhar()

    def zoom_por(self, valor):
        self.zoom = min(max(self.zoom * valor, 0.3), 4.0)
        self.desenhar()

    def parar(self):
        if self.animacao:
            self.after_cancel(self.animacao)
            self.animacao = None

    def alternar_giro(self):
        if self.animacao:
            self.parar()
        else:
            self.animar()

    def animar(self):
        self.giro += 0.04
        self.desenhar()
        self.animacao = self.after(40, self.animar)

    def desenhar(self):
        cg, sg = np.cos(self.giro), np.sin(self.giro)
        ci, si = np.cos(self.incl), np.sin(self.incl)
        rot = (np.array([[1, 0, 0], [0, ci, -si], [0, si, ci]])
               @ np.array([[cg, 0, sg], [0, 1, 0], [-sg, 0, cg]]))
        raio = np.linalg.norm(self.meio)
        dist = 4 * raio
        foco = self.zoom * 0.38 * self.H * dist / raio
        quadro = np.full((self.H, self.W, 3), 40, np.uint8)

        def projetar(p):
            fundo = dist - p[:, 2]
            return np.float32(np.column_stack(
                [self.W / 2 + foco * p[:, 0] / fundo,
                 self.H / 2 - foco * p[:, 1] / fundo]))

        # laterais primeiro, depois cima e baixo (a forma é convexa)
        for nome, pontos3d, uv in self.malha[2:] + self.malha[:2]:
            p = pontos3d @ rot.T
            normal = rot @ np.array(FACES[nome][1])
            if nome not in ("cima", "baixo"):
                normal = np.cross(p[1] - p[0], p[2] - p[0])
            if normal @ (np.array([0, 0, dist]) - p.mean(axis=0)) <= 0:
                continue  # face virada para trás
            pontos = projetar(p)
            foto = self.fotos[nome]
            h, w = foto.shape[:2]
            if nome in ("cima", "baixo"):
                plano = projetar(vertices(FACES[nome][0], self.meio) @ rot.T)
                origem = np.float32(RETANGULO * [w, h])
            else:
                plano, origem = pontos, np.float32(uv * [w, h])
            luz = 0.55 + 0.45 * max(0, (normal / np.linalg.norm(normal)) @ (0.35, 0.6, 0.72))
            x, y, lw, lh = cv2.boundingRect(pontos)
            matriz = cv2.getPerspectiveTransform(origem, np.float32(plano - [x, y]))
            projetada = cv2.warpPerspective(foto, matriz, (lw, lh),
                                            borderMode=cv2.BORDER_REPLICATE)
            projetada = cv2.convertScaleAbs(projetada, alpha=luz)
            mascara = np.zeros((lh, lw), np.uint8)
            cv2.fillConvexPoly(mascara, np.int32(np.round(pontos - [x, y])), 255)
            # recorta o que sair da tela quando o zoom é grande
            x0, y0 = max(x, 0), max(y, 0)
            x1, y1 = min(x + lw, self.W), min(y + lh, self.H)
            if x1 > x0 and y1 > y0:
                corte = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
                dentro = mascara[corte] == 255
                quadro[y0:y1, x0:x1][dentro] = projetada[corte][dentro]
            if nome in ("cima", "baixo"):
                cv2.polylines(quadro, [np.int32(pontos)], True, BRANCO, 1, cv2.LINE_AA)

        c, a, l = self.meio * 2
        cv2.putText(quadro, f"{c:.1f} x {l:.1f} x {a:.1f} cm", (15, self.H - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, BRANCO, 2, cv2.LINE_AA)
        self.quadro = quadro
        self.imagem = para_tk(quadro)
        self.tela.configure(image=self.imagem)


# ---------------------------------------------------------------- programa
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sistema de caixas")
        self.camera = self.fundo = self.original = self.atual = None
        self.visualizador = None
        self.maior = 0
        self.contorno = self.ultima = None
        self.recentes = []
        self.fotos, self.campos = {}, {}
        self.criar_tela()
        self.lista["values"] = FilterGraph().get_input_devices()
        if self.lista["values"]:
            self.lista.current(len(self.lista["values"]) - 1)
            self.trocar_camera()
        self.protocol("WM_DELETE_WINDOW", self.fechar)
        self.atualizar()

    # ---------- montagem da tela
    def linha(self, pai, campos=()):
        quadro = ttk.Frame(pai)
        quadro.pack(fill="x", padx=5, pady=3)
        for texto, chave, valor in campos:
            ttk.Label(quadro, text=texto).pack(side="left")
            self.campos[chave] = tk.StringVar(value=valor)
            ttk.Entry(quadro, textvariable=self.campos[chave], width=6).pack(
                side="left", padx=(2, 10))
        return quadro

    def botoes(self, quadro, *itens):
        for texto, comando in itens:
            ttk.Button(quadro, text=texto, command=comando).pack(side="left", padx=3)

    def criar_tela(self):
        topo = self.linha(self, [("Sensibilidade", "sens", "30")])
        self.lista = ttk.Combobox(topo, state="readonly", width=28)
        self.lista.pack(side="left")
        self.lista.bind("<<ComboboxSelected>>", self.trocar_camera)
        self.botoes(topo, ("Capturar mesa vazia", self.capturar))

        self.abas = ttk.Notebook(self)
        self.abas.pack(fill="x", padx=5)
        medir, escanear = ttk.Frame(self.abas), ttk.Frame(self.abas)
        self.abas.add(medir, text="  Medir  ")
        self.abas.add(escanear, text="  Escanear 3D  ")

        self.linha(medir, [("Distância (cm)", "dist", "33"), ("Altura caixa", "alt", "1,5"),
                           ("P até", "p", "5"), ("M até", "m", "10")])
        linha = self.linha(medir, [("Px/cm", "pxcm", "15"), ("Lado real (cm)", "real", "8,5")])
        self.botoes(linha, ("Calibrar", self.calibrar))
        self.status = ttk.Label(medir, font=("Segoe UI", 12, "bold"))
        self.status.pack(anchor="w", padx=5)

        self.linha(escanear, [("Comprimento", "comp", "8,5"), ("Largura", "larg", "6"),
                              ("Altura", "alto", "1,5")])
        linha = self.linha(escanear)
        self.face = ttk.Combobox(linha, state="readonly", values=list(FACES), width=10)
        self.face.current(0)
        self.face.pack(side="left")
        self.face.bind("<<ComboboxSelected>>", self.mostrar_face)
        self.botoes(linha, ("Escanear face", self.escanear), ("Girar 180°", self.girar_face),
                    ("Gerar 3D", self.gerar), ("Abrir pasta", self.abrir_pasta),
                    ("Nova caixa", self.nova_caixa))
        self.cortar = tk.BooleanVar(value=True)
        ttk.Checkbutton(linha, text="Cortar mesa", variable=self.cortar).pack(side="left")
        self.feitas = ttk.Label(escanear, font=("Segoe UI", 10, "bold"))
        self.feitas.pack(anchor="w", padx=5)
        rodape = ttk.Frame(escanear)
        rodape.pack()
        self.mapa = tk.Canvas(rodape, width=90, height=112, highlightthickness=0)
        self.mapa.pack(side="left", padx=20)
        self.previa = ttk.Label(rodape)
        self.previa.pack(side="left")
        self.mostrar_face()

        self.video = ttk.Label(self)
        self.video.pack()

    # ---------- utilidades
    def num(self, chave):
        try:
            return float(self.campos[chave].get().replace(",", "."))
        except ValueError:
            return 1.0

    def fator_altura(self):
        distancia = max(self.num("dist"), 1)
        return max(distancia - self.num("alt"), 1) / distancia

    def objetos(self):
        if self.fundo is None or self.atual is None:
            return []
        return achar_objetos(self.atual, self.fundo, self.num("sens"))

    # ---------- câmera
    def trocar_camera(self, evento=None):
        if self.camera:
            self.camera.release()
        self.camera = cv2.VideoCapture(self.lista.current(), cv2.CAP_DSHOW)
        self.camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.fundo = self.original = self.atual = None
        self.recentes = []

    def capturar(self):
        self.fundo = None if self.atual is None else self.atual.copy()

    def calibrar(self):
        if self.maior and self.num("real") > 0:
            valor = self.maior * self.fator_altura() / self.num("real")
            self.campos["pxcm"].set(f"{valor:.2f}")

    # ---------- escaneamento
    def escanear(self):
        objetos = self.objetos()
        if not objetos:
            messagebox.showinfo("Escanear", "Capture a mesa vazia e coloque a caixa.")
            return
        contorno = max(objetos, key=cv2.contourArea)
        # mediana das últimas imagens reduz o ruído (deixe a caixa parada)
        original = np.median(self.recentes, axis=0).astype(np.uint8)
        escala = original.shape[1] / LARGURA
        cantos = cv2.boxPoints(cv2.minAreaRect(contorno)) * escala
        foto, matriz = recortar(original, cantos)
        if self.cortar.get():
            mesa = cv2.resize(self.fundo, (original.shape[1], original.shape[0]))
            mesa = cv2.warpPerspective(mesa, matriz, (foto.shape[1], foto.shape[0]))
            x0, y0, x1, y1 = limites_sem_mesa(foto, mesa)
            foto = foto[y0:y1, x0:x1]
            matriz = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ matriz
        suave = cv2.GaussianBlur(foto, (0, 0), 1.5)
        foto = cv2.addWeighted(foto, 1.5, suave, -0.5, 0)  # mais nitidez
        nome = self.ultima = self.face.get()
        self.fotos[nome] = foto
        if nome == "cima":
            self.ler_topo(contorno, foto, matriz, escala)
        faltam = [f for f in GUIA if f not in self.fotos]
        if faltam:
            self.face.set(faltam[0])
        self.mostrar_face()

    def ler_topo(self, contorno, foto, matriz, escala):
        """Guarda o formato visto de cima e preenche as medidas."""
        casco = cv2.approxPolyDP(cv2.convexHull(contorno), 1.5, True)
        pontos = cv2.perspectiveTransform(np.float32(casco) * escala, matriz)[:, 0]
        h, w = foto.shape[:2]
        self.contorno = np.clip(pontos / [w, h], 0, 1)
        distancia = max(self.num("dist"), 1)
        fator = max(distancia - self.num("alto"), 1) / distancia
        cm = fator / max(self.num("pxcm"), 0.1) / escala
        self.campos["comp"].set(f"{w * cm:.1f}")
        self.campos["larg"].set(f"{h * cm:.1f}")

    def girar_face(self):
        nome = self.ultima
        if nome in self.fotos:
            self.fotos[nome] = cv2.rotate(self.fotos[nome], cv2.ROTATE_180)
            if nome == "cima":
                self.contorno = 1 - self.contorno
            self.mostrar_face()

    def mostrar_face(self, evento=None):
        atual = self.face.get()
        if evento:
            self.ultima = atual
        self.feitas["text"] = (f"{len(self.fotos)}/6 - Todas prontas: clique em Gerar 3D"
                               if len(self.fotos) == 6 else
                               f"{len(self.fotos)}/6 - {atual.upper()}: {GUIA[atual]}")
        self.mapa.delete("all")
        for nome, (col, lin) in PLANIFICADA.items():
            cor = "#3a3" if nome in self.fotos else "#ddd"
            self.mapa.create_rectangle(
                col * 28 + 3, lin * 27 + 2, col * 28 + 29, lin * 27 + 28, fill=cor,
                outline="#e70" if nome == atual else "#666",
                width=3 if nome == atual else 1)
        foto = self.fotos.get(self.ultima)
        if foto is None:
            self.previa.image = ""
        else:
            h, w = foto.shape[:2]
            escala = min(200 / w, 100 / h)
            tamanho = (max(int(w * escala), 1), max(int(h * escala), 1))
            self.previa.image = para_tk(cv2.resize(foto, tamanho, interpolation=cv2.INTER_AREA))
        self.previa.configure(image=self.previa.image)

    def fechar_visualizador(self):
        if self.visualizador and self.visualizador.winfo_exists():
            self.visualizador.parar()
            self.visualizador.destroy()

    def gerar(self):
        if not self.fotos:
            messagebox.showinfo("Modelo 3D", "Escaneie pelo menos uma face.")
            return
        cinza = np.full((50, 50, 3), 128, np.uint8)
        fotos = {nome: self.fotos.get(nome, cinza).copy() for nome in FACES}
        meio = np.array([self.num("comp"), self.num("alto"), self.num("larg")]).clip(0.1) / 2
        contorno = RETANGULO if self.contorno is None else self.contorno
        malha = criar_malha(contorno, meio)
        salvar_modelo(fotos, malha)
        self.fechar_visualizador()
        self.visualizador = Visualizador(self, fotos, meio, malha)

    def abrir_pasta(self):
        PASTA.mkdir(exist_ok=True)
        os.startfile(PASTA)

    def nova_caixa(self):
        if not messagebox.askyesno("Nova caixa", "Apagar o escaneamento anterior?"):
            return
        self.fechar_visualizador()
        self.fotos.clear()
        self.ultima = None
        self.contorno = None
        for nome in [f"{f}.png" for f in FACES] + ["caixa.obj", "caixa.mtl", "caixa.stl"]:
            (PASTA / nome).unlink(missing_ok=True)
        self.face.current(0)
        self.mostrar_face()

    # ---------- vídeo
    def desenhar_medida(self, frame, contorno):
        retangulo = cv2.minAreaRect(contorno)
        lados = retangulo[1]
        self.maior = max(self.maior, max(lados))
        escala = self.fator_altura() / max(self.num("pxcm"), 0.1)
        comprimento, largura = max(lados) * escala, min(lados) * escala
        tipo = ("P" if comprimento <= self.num("p")
                else "M" if comprimento <= self.num("m") else "G")

        pontos = cv2.boxPoints(retangulo).astype(int)
        x, y = pontos.min(axis=0)
        cv2.putText(frame, f"{tipo} {comprimento:.1f} x {largura:.1f}cm",
                    (int(x), max(int(y) - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, VERDE, 2, cv2.LINE_AA)

        r, g, b = cor_predominante(self.atual, contorno)
        xq = min(max(int(x), 0), 400)
        yq = min(int(pontos[:, 1].max()) + 8, frame.shape[0] - 35)
        cv2.rectangle(frame, (xq, yq), (xq + 30, yq + 30), (b, g, r), -1)
        cv2.rectangle(frame, (xq, yq), (xq + 30, yq + 30), BRANCO, 2)
        cv2.putText(frame, f"RGB({r}, {g}, {b})", (xq + 38, yq + 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, BRANCO, 2, cv2.LINE_AA)
        return tipo

    def atualizar(self):
        ok, original = self.camera.read() if self.camera else (False, None)
        self.maior = 0
        if not ok:
            self.status["text"] = "Sem imagem. Escolha outra câmera."
            self.after(100, self.atualizar)
            return

        self.original = original
        self.recentes = self.recentes[-6:] + [original]
        altura = round(original.shape[0] * LARGURA / original.shape[1])
        frame = cv2.resize(original, (LARGURA, altura), interpolation=cv2.INTER_AREA)
        self.atual = cv2.GaussianBlur(frame, (5, 5), 0)
        medindo = self.abas.index("current") == 0
        total = {"P": 0, "M": 0, "G": 0}

        for contorno in self.objetos():
            pontos = cv2.boxPoints(cv2.minAreaRect(contorno)).astype(int)
            cv2.drawContours(frame, [pontos], 0, VERDE, 2, cv2.LINE_AA)
            if medindo:
                total[self.desenhar_medida(frame, contorno)] += 1

        self.status["text"] = (
            "Deixe a mesa vazia e capture" if self.fundo is None
            else f"P: {total['P']}   M: {total['M']}   G: {total['G']}")
        self.video.image = para_tk(frame)
        self.video.configure(image=self.video.image)
        self.after(30, self.atualizar)

    def fechar(self):
        if self.camera:
            self.camera.release()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()