# Medidor de caixas e modelo 3D com webcam

Programa em Python que detecta caixas vistas de cima, mede, classifica em P, M ou G, mostra a cor predominante e monta um modelo 3D a partir de fotos das faces. Depois de instalado, funciona sem internet.

## Requisitos

- Windows
- Python 3.11 ou 3.12
- Webcam (usada: C505e HD) em um suporte fixo, apontando reto para baixo
- Fundo liso, de cor diferente da caixa, e iluminação constante

## Instalação

No terminal do VS Code, na pasta principal do projeto:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install opencv-python numpy pillow pygrabber
```

## Como rodar

```powershell
.venv\Scripts\activate
python detector_caixas/app_caixas.py
```

## Como medir

1. Escolha a câmera na lista.
2. Com a mesa vazia, clique em **Capturar mesa vazia**.
3. Na aba **Medir**, informe a distância da câmera até a mesa e a altura da caixa.
4. Coloque só uma caixa, digite o maior lado dela em **Lado real (cm)** e clique em **Calibrar**.

| Campo | Função |
|---|---|
| Sensibilidade | Menor detecta mais; maior ignora mais sombras |
| P até / M até | Limites de tamanho em cm; acima de M é G |
| Px/cm | Pixels por centímetro, preenchido pela calibração |

Calibre de novo se mexer na câmera. Capture a mesa de novo se mexer na câmera, na mesa ou na luz.

## Como criar o modelo 3D

1. Capture a mesa vazia e calibre.
2. Na aba **Escanear 3D**, digite a **Altura** antes de começar. Comprimento e largura são preenchidos ao escanear a face de cima.
3. Siga a instrução na tela e clique em **Escanear face** para cada uma das 6 faces.
4. Clique em **Gerar 3D**.

Botões: **Girar 180°** corrige a última face, **Nova caixa** apaga o escaneamento e **Abrir pasta** mostra os arquivos. **Cortar mesa** remove bordas com a cor do fundo; desmarque se ele cortar parte da caixa.

Na janela 3D: arraste para girar, use a rolagem para o zoom, ou os botões **Girar 360°**, **Cima**, **Frente**, **Lado**, **Resetar** e **Salvar imagem**.

## Arquivos gerados (pasta `modelo_3d`)

| Arquivo | Conteúdo |
|---|---|
| `caixa.obj`, `caixa.mtl` | Modelo 3D com as fotos, em cm |
| `caixa.stl` | Somente a forma, em mm |
| `cima.png` e demais faces | Fotos usadas no modelo |
| `vista.png` | Imagem salva pelo visualizador |

## Limitações

- A forma vem do contorno visto de cima, levantado pela altura digitada. Reentrâncias são preenchidas, e relevos laterais aparecem só na foto.
- A altura não é medida pela câmera.
- Fechar o programa apaga da memória os ajustes e as faces. Os arquivos já gerados continuam na pasta.

## Próximos passos

- **Etapa C:** salvar projetos e ajustes, área de leitura e histórico.
- **ESP32:** enviar um comando pelo cabo USB e acender um LED para confirmar o recebimento.
