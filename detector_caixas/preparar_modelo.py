from pathlib import Path
from ultralytics import YOLOWorld

pasta = Path(__file__).parent

modelo = YOLOWorld("yolov8s-worldv2.pt")
modelo.set_classes(["cardboard box"])
modelo.save(str(pasta / "caixa.pt"))
print("Modelo caixa.pt criado!")