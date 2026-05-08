# Deteccion de objetos olvidados en tiempo real

Proyecto en Python que abre una camara o video, detecta personas y objetos personales con YOLO, aplica seguimiento con ByteTrack y marca un objeto como olvidado cuando permanece quieto y separado de las personas durante varios segundos.

## Ejecutar

En PowerShell:

```powershell
cd "D:\UPAO 2026\CURSOS\PERCEPCION COMPUTACIONAL\Proyecto"
.\.venv\Scripts\Activate.ps1
python main.py --source 1 --weights yolo11n.pt
```

Para cerrar la ventana de camara, presiona `q` o `Esc`.

## Camara externa

Comando recomendado si conectaste una camara USB:

```powershell
python main.py --source 1 --weights yolo11n.pt
```

Si no abre, prueba:

```powershell
python main.py --source 2 --weights yolo11n.pt
```

## Video local

```powershell
python main.py --source video_prueba.mp4 --weights yolo11n.pt
```

## Dataset y entrenamiento opcional

El sistema funciona con `yolo11n.pt` preentrenado en COCO, por eso no necesitas entrenar para la demo. Aun asi, se conservan los archivos de preparacion de dataset porque estan descritos en el informe.

Preparar un subconjunto ligero basado en COCO128:

```powershell
python scripts\prepare_coco_personal_objects.py --overwrite
```

Preparar COCO 2017 Train images completo:

```powershell
python scripts\prepare_coco2017_personal_objects.py
```

Entrenar con el subconjunto ligero:

```powershell
python train.py --data data/coco_personal_objects.yaml --weights yolo11n.pt --epochs 80 --imgsz 640
```

Entrenar con COCO 2017 preparado:

```powershell
python train.py --data data/coco2017_personal_objects.yaml --weights yolo11n.pt --epochs 80 --imgsz 640
```

## Instalar dependencias

Solo si el entorno virtual no esta preparado:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Objetos detectados

Las clases se configuran en `config.yaml`:

- `person`
- `backpack`
- `handbag`
- `suitcase`
- `laptop`
- `cell phone`
- `book`
- `bottle`
- `umbrella`

## Ajustar alerta

Edita `config.yaml`:

```yaml
forgotten_logic:
  static_seconds: 2.0
  abandoned_seconds: 3.0
```

Esto significa: 2 segundos quieto + 3 segundos sin persona cercana para activar la alerta.

## Archivos del proyecto

- `main.py`: ejecucion en tiempo real, deteccion, tracking y alerta.
- `config.yaml`: pesos, clases, sensibilidad y parametros visuales.
- `train.py`: entrenamiento opcional.
- `data/*.yaml`: configuraciones de datasets en formato YOLO.
- `scripts/`: preparacion de datasets COCO/YOLO.
- `requirements.txt`: dependencias.
- `yolo11n.pt`: pesos YOLO usados por defecto.
