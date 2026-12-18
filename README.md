---
title: Señas Al Aire
sdk: docker
app_port: 7860
---

<div align="center">

# 🤟 Señas Al Aire

**Reconocimiento del alfabeto de la Lengua de Señas Americana (ASL) en tiempo real, desde la cámara del navegador.**

Django · TensorFlow/Keras · MediaPipe · MobileNetV2 · GRU · Web Speech API

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Django](https://img.shields.io/badge/Django-4.1-092E20?logo=django&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%E2%80%932.21-FF6F00?logo=tensorflow&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-0097A7)
![Docker](https://img.shields.io/badge/Docker-listo-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/tests-21%20pasando-2EA44F)

<img src="docs/img/demo_reconocimiento.png" alt="Señas Al Aire reconociendo la letra V con confianza 1.00" width="780">

<sub>La aplicación reconociendo la letra **V** (confianza 1.00). Imagen de entrada: muestra pública de MediaPipe, con el rostro difuminado.</sub>

</div>

---

## Tabla de contenido

- [¿Qué es Señas Al Aire?](#qué-es-señas-al-aire)
- [Características](#características)
- [Cómo funciona](#cómo-funciona)
- [Inicio rápido](#inicio-rápido)
- [Uso de la aplicación](#uso-de-la-aplicación)
- [API REST](#api-rest)
- [Modelos de Machine Learning](#modelos-de-machine-learning)
- [Pruebas y evidencias](#pruebas-y-evidencias)
- [Configuración y despliegue](#configuración-y-despliegue)
- [Solución de problemas](#solución-de-problemas)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Alcance, limitaciones y privacidad](#alcance-limitaciones-y-privacidad)
- [Documentación](#documentación)
- [Autores y créditos](#autores-y-créditos)

---

## ¿Qué es Señas Al Aire?

Señas Al Aire es una aplicación web que usa visión por computador y aprendizaje profundo para reconocer posturas estáticas del **alfabeto manual ASL**. La persona forma letras con la mano frente a la cámara, la aplicación las identifica, construye una palabra y la **pronuncia en voz alta** con la voz del navegador. También incluye una ruta **experimental** para reconocer diez señas dinámicas (con movimiento).

El proyecto fue desarrollado en el programa de **Ingeniería de Sistemas** de la Facultad de Ingeniería de **CORHUILA** (Corporación Universitaria del Huila).

> [!IMPORTANT]
> Es una demostración académica y experimental. Reconoce **ASL**, no la Lengua de Señas Colombiana (LSC); puede equivocarse y **no reemplaza a una persona intérprete**.

## Características

| | Función | Detalle |
|---|---|---|
| 📷 | Reconocimiento en tiempo real | Analiza la cámara cada 0,6–1 s según la sensibilidad elegida. |
| 🧠 | Modelo híbrido | Fusiona un MLP sobre 21 landmarks de MediaPipe (78 %) con una CNN MobileNetV2 sobre la imagen (22 %). |
| 🔤 | Construcción de palabras | Exige varias predicciones estables antes de aceptar una letra y no la repite mientras mantengas la seña; `del` borra y `space` agrega un espacio. |
| 🔊 | Voz | Pronuncia la palabra en español (es-CO) con la Web Speech API tras 3,2 s de pausa. |
| 🎚️ | Sensibilidad ajustable | Tres niveles: **Precisa**, **Normal** y **Rápida**. |
| 🌀 | Señas dinámicas *(experimental)* | Red GRU para `hello`, `thank_you`, `sorry`, `help`, `please`, `yes`, `no`, `water`, `good` y `bad`. |
| 🔒 | API protegida | CSRF, validación de tipo y tamaño, y límite de 10 solicitudes por segundo por IP. |
| 🐳 | Listo para desplegar | Dockerfile (Gunicorn + Uvicorn), Render y Hugging Face Spaces. |

## Cómo funciona

### Arquitectura

![Arquitectura general](docs/img/arquitectura.png)

```mermaid
flowchart LR
    A[Cámara del navegador] -->|PNG Base64 + CSRF| B[Django /camera_predict/]
    B --> C[MediaPipe Hand Landmarker<br/>21 puntos x, y, z]
    C --> D[MLP de landmarks<br/>63 → 256 → 128 → 64 → 28]
    C --> E[Recorte de la mano 96×96<br/>MobileNetV2]
    D -->|78 %| F[Fusión ponderada]
    E -->|22 %| F
    F -->|umbral 0.72| G[Letra + acción<br/>append · space · delete · ignore]
    G --> H[Interfaz: estabilidad, palabra y voz]
```

### Flujo de una predicción

1. El navegador recorta el **68 % central** del video a 224 × 224 px y lo envía en Base64 a `POST /camera_predict/`.
2. Django valida el método, el tipo de contenido, el tamaño (≤ 2 MiB, ≤ 2.000.000 px) y la frecuencia de solicitudes.
3. **MediaPipe** detecta la mano. Si no hay mano, responde `SIN MANO` y la acción `ignore`.
4. La **rama geométrica** normaliza los 21 puntos (63 valores) y los clasifica con un MLP; la **rama visual** recorta la mano y la clasifica con MobileNetV2.
5. Las probabilidades se fusionan: `0.78 × landmarks + 0.22 × imagen` (la clase `nothing` se anula).
6. Si la confianza supera **0.72**, la letra se marca como `append`; `del` y `space` se convierten en acciones.
7. El navegador aplica la sensibilidad, pide confirmaciones consecutivas, agrega la letra y programa la voz.

<details>
<summary>Ver diagramas detallados (estático y dinámico)</summary>

| Inferencia estática | Inferencia dinámica (experimental) |
|---|---|
| ![Flujo estático](docs/img/flujo_estatico.png) | ![Flujo dinámico](docs/img/flujo_dinamico.png) |

</details>

## Inicio rápido

### Requisitos

- Python **3.11** (64 bits), `pip` y Git.
- Navegador moderno con cámara (Chrome, Edge o Firefox).
- En Linux: bibliotecas gráficas para MediaPipe (ver abajo).
- ~2 GB libres para TensorFlow y MediaPipe.

### Instalación

**Windows (PowerShell)**

```powershell
git clone https://github.com/beyner62838/se-as-al-el-aire.git
cd se-as-al-el-aire
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

**Linux / macOS**

```bash
git clone https://github.com/beyner62838/se-as-al-el-aire.git
cd se-as-al-el-aire
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Solo Linux (Debian/Ubuntu): bibliotecas que necesita MediaPipe
sudo apt-get install -y libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libegl1 libgles2

python manage.py migrate
python manage.py runserver
```

Abre **http://127.0.0.1:8000/** y pulsa **Abrir cámara**. Los modelos ya vienen entrenados en `proyecto/models/`, no hace falta entrenar nada para empezar.

> [!TIP]
> El navegador solo permite la cámara en `localhost` o en sitios **HTTPS**. Para simular producción en local, inicia el servidor con `ALLOW_TRAINING=false`.

### Con Docker

```bash
docker build -t senas-al-aire .
docker run -p 7860:7860 \
  -e DEBUG=false -e ALLOW_TRAINING=false \
  -e SECRET_KEY=<clave-segura> -e ALLOWED_HOSTS=localhost,127.0.0.1 \
  senas-al-aire
```

## Uso de la aplicación

![Uso paso a paso](docs/img/uso_paso_a_paso.png)

1. Verifica que el indicador **Híbrido listo** esté en verde.
2. Pulsa **Abrir cámara** y permite el acceso.
3. Coloca la mano dentro del **recuadro punteado**, bien iluminada, a 40–60 cm.
4. Mantén la seña quieta: el estado pasa por *Confirmando seña 1/2* → *Letra aceptada*.
5. Pasa a la siguiente letra. Cada letra se agrega una sola vez: para escribir la misma letra dos veces (por ejemplo, «LL»), **baja la mano** un instante entre una y otra.
6. Haz una pausa de ~3,2 s (o la seña `space`) para escuchar la palabra. Usa `del` para borrar.

### Niveles de sensibilidad

| Nivel | Confianza mínima | Análisis cada | Confirmaciones | Úsalo cuando… |
|---|:---:|:---:|:---:|---|
| Precisa | 0.82 | 1,0 s | 3 | aparecen letras que no hiciste |
| **Normal** | 0.72 | 0,82 s | 2 | uso general (valor inicial) |
| Rápida | 0.60 | 0,62 s | 1 | practicas señas que ya dominas |

### Mensajes de estado

| Mensaje | Qué significa |
|---|---|
| `Mano no detectada en el recuadro` | No se ve una mano: céntrala y mejora la luz. |
| `Buscando una seña estable` | Hay mano, pero la confianza es baja. |
| `Confirmando seña: 1/2` | La letra se está confirmando. |
| `Letra aceptada: V` | La letra se agregó a la palabra. |
| `Cambia de seña o baja la mano para repetir la letra` | La letra ya se agregó; la seña sigue frente a la cámara. |
| `Esperando una seña nueva` | Se evita repetir la misma letra muy rápido. |
| `Espacio detectado y palabra pronunciada` | Se reconoció `space`. |

<p align="center"><img src="docs/img/demo_sin_mano.png" alt="Interfaz sin mano en el recuadro" width="560"></p>

## API REST

No hay Swagger ni OpenAPI; este es el contrato. Todas las solicitudes `POST` requieren la cookie `csrftoken` y el encabezado `X-CSRFToken` (se obtienen con `GET /`).

| Ruta | Método | Descripción |
|---|:---:|---|
| `/` y `/main/` | GET | Interfaz principal y cookie CSRF. |
| `/camera_predict/` | POST | Clasifica una imagen (letra estática). |
| `/sequence_predict/` | POST | Clasifica una secuencia de landmarks (seña dinámica, experimental). |
| `/prediccion/` | GET/POST | Entrena o evalúa los modelos estáticos si `ALLOW_TRAINING` está activo. |
| `/admin/` | GET/POST | Administración estándar de Django. |

### `POST /camera_predict/`

```bash
# 1. Obtener la cookie CSRF
curl -c cookies.txt http://127.0.0.1:8000/
# 2. Enviar la imagen (reemplaza <csrf-token> por el valor de csrftoken en cookies.txt)
curl -X POST http://127.0.0.1:8000/camera_predict/ \
  -b cookies.txt \
  -H "Content-Type: application/json" \
  -H "X-CSRFToken: <csrf-token>" \
  --data '{"image":"data:image/jpeg;base64,<imagen-base64>"}'
```

Respuesta real `200 OK` (prueba del 17/12/2026; `landmarks` abreviado):

```json
{
  "predicted": "V",
  "raw_label": "V",
  "confidence": "0.99",
  "action": "append",
  "token": "V",
  "hand_detected": true,
  "preprocess_mode": "mediapipe-landmarks",
  "prediction_mode": "hybrid-landmarks-image",
  "landmark_label": "V",
  "landmark_confidence": 0.99,
  "image_label": "V",
  "image_confidence": 0.97,
  "handedness": "Right",
  "landmarks": "[[x, y, z], … 21 puntos]"
}
```

| Campo | Descripción |
|---|---|
| `predicted` / `raw_label` | Etiqueta para mostrar (`V`, `BORRAR`, `ESPACIO`, `SIN MANO`) y etiqueta interna. |
| `confidence` | Probabilidad fusionada (texto, dos decimales). |
| `action` / `token` | `append`, `space`, `delete` o `ignore`, y el texto a agregar. |
| `landmark_*` / `image_*` | Resultado de cada rama antes de la fusión. |
| `hand_detected` / `handedness` | Si se detectó la mano y si es derecha o izquierda. |

### `POST /sequence_predict/`

Recibe `{"frames": [...]}`: una lista no vacía de frames, cada uno con **21 puntos `[x, y, z]`**. La secuencia se remuestrea a 32 frames.

```json
{ "predicted": "no_reconocida", "confidence": "0.17", "class_index": 2, "accepted": false }
```

Si la confianza es menor que **0.75**, `predicted` es `no_reconocida`. Si el modelo dinámico no existe, responde `503`.

### Códigos de error

| Código | Causa |
|:---:|---|
| `400` | JSON inválido, imagen ausente o inválida, > 2 MiB o > 2.000.000 px, frames vacíos o con forma incorrecta. |
| `403` | Falta el token CSRF. |
| `405` | Método distinto de `POST`. |
| `413` | Cuerpo mayor que 4 MiB. |
| `415` | `Content-Type` distinto de `application/json`. |
| `429` | Más de 10 solicitudes por segundo desde la misma IP. |
| `500` | Error interno (p. ej. faltan bibliotecas de MediaPipe en Linux). |
| `503` | Modelo dinámico no disponible. |

## Modelos de Machine Learning

| Componente | Arquitectura | Entrada | Salida |
|---|---|---|---|
| Detector de manos | MediaPipe Hand Landmarker | Imagen | 21 puntos `(x, y, z)` |
| Clasificador geométrico | MLP: BatchNorm → 256 → 128 → 64 → softmax (Dropout 0.30/0.25/0.20) | 63 valores | 28 clases (A–Z, `del`, `space`) |
| Clasificador visual | MobileNetV2 (transfer learning) → GAP → Dropout 0.2 → softmax | Recorte RGB 96×96 | 29 clases (incluye `nothing`) |
| Clasificador temporal *(experimental)* | Masking → GRU 96 → GRU 48 → softmax | 32 frames × 69 características | 10 señas dinámicas |

```text
probabilidad_final = 0.78 × probabilidad_landmarks + 0.22 × probabilidad_imagen
```

**Datos de entrenamiento:** [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) (Kaggle) para el modelo estático; videos de WLASL y del dataset [ZahidYasinMittha/American-Sign-Language-Dataset](https://huggingface.co/datasets/ZahidYasinMittha/American-Sign-Language-Dataset) (Hugging Face) para el dinámico.

<details>
<summary><b>Entrenar los modelos</b></summary>

**Estáticos:** con `ALLOW_TRAINING=true`, pulsa **Entrenar o evaluar modelo** en la página principal. Descarga el dataset de Kaggle si hace falta, entrena o carga la CNN (3 épocas + 1 de ajuste fino) y el MLP (24 épocas), y genera tres gráficas en `proyecto/static/images/`: matriz de confusión, precisión por clase y distribución de confianza.

**Dinámico:** prepara secuencias `.npz` con `sequences` de forma `(ejemplos, frames, 21, 3)` y `labels` de 0 a 9:

```bash
python -m proyecto.ml.prepare_wlasl --max-per-class 10 --frames 32
python -m proyecto.ml.prepare_hf_video_dataset --max-per-class 10 --frames 32
python -m proyecto.ml.train_dynamic --input data/dynamic_sequences.npz data/dynamic_sequences_hf.npz
```

El resultado se guarda en `proyecto/models/asl_dynamic_gru.keras`. Revisa la licencia de cada dataset antes de usarlo o publicar un modelo entrenado con él.

</details>

## Pruebas y evidencias

```bash
python manage.py test proyecto.tests --verbosity 2
```

```text
Ran 21 tests in 3.677s
OK
```

Las 21 pruebas cubren métodos HTTP, validación de JSON, CSRF, límite de frecuencia, base64 inválido, la acción de cada clase, la normalización de landmarks (invariante a posición y escala) y el endpoint dinámico. Además, la aplicación se verificó de punta a punta el **17/12/2026** (Python 3.11, TensorFlow 2.21, MediaPipe 0.10.35):

| Prueba | Resultado |
|---|---|
| Imagen de la letra V | `200` · **V** · confianza 0.99 (MLP 0.99, CNN 0.97) |
| Pulgar arriba (no es letra) | `200` · Y · 0.56 → `ignore` (bajo el umbral, no se agrega) |
| Índice hacia arriba (no es letra) | `200` · Z · 0.78 → aceptada: el modelo siempre elige una clase |
| Secuencia casi inmóvil | `200` · `no_reconocida` · 0.17 |
| GET, texto plano, sin CSRF, JSON roto | `405`, `415`, `403`, `400` |
| 14 solicitudes en menos de 1 s | `429` al superar 10 por segundo |
| Interfaz con cámara | Sostener la V 8 s → «V» (una sola vez); alternar mano y fondo vacío → «VV»; sin mano: *Mano no detectada en el recuadro* |

Primera predicción: ~4,6 s (carga de modelos); siguientes: ~0,15 s en CPU.

## Configuración y despliegue

### Variables de entorno

Puedes partir de [`.env.example`](.env.example) (el proyecto no lo carga solo: define las variables en tu plataforma o terminal).

| Variable | Por defecto | Recomendación en producción |
|---|---|---|
| `SECRET_KEY` | clave de desarrollo | Obligatoria, larga y fuera de Git. |
| `DEBUG` | `true` | `false` |
| `ALLOW_TRAINING` | igual que `DEBUG` | `false` |
| `ALLOWED_HOSTS` | hosts locales | Tu dominio (separados por comas). |
| `CSRF_TRUSTED_ORIGINS` | vacío | `https://tu-dominio` |
| `DATABASE_URL` | SQLite local | PostgreSQL (Render). |
| `PORT` | `7860` (Docker) | Lo define la plataforma. |

> [!WARNING]
> Si `DEBUG` no se define, vale `true` y el entrenamiento queda **habilitado**, y `/prediccion/` no exige inicio de sesión. En cualquier despliegue público define `DEBUG=false` y `ALLOW_TRAINING=false`.

### Render

- **Build:** `bash build.sh`
- **Start:** `python -m gunicorn proyecto.asgi:application -k uvicorn.workers.UvicornWorker`
- **Pre-deploy:** `python manage.py migrate`
- Variables: `PYTHON_VERSION=3.11.11`, `DEBUG=false`, `ALLOW_TRAINING=false`, `SECRET_KEY`, `ALLOWED_HOSTS=<servicio>.onrender.com`, `DATABASE_URL`.

Dirección configurada: https://se-as-al-aire-1.onrender.com (plan gratuito: la primera carga tras inactividad puede tardar 1–2 minutos).

### Hugging Face Spaces

Crea un Space de tipo **Docker** con este repositorio: el encabezado de este README ya declara `sdk: docker` y `app_port: 7860`. Configura `DEBUG=false`, `ALLOW_TRAINING=false`, `SECRET_KEY` y `ALLOWED_HOSTS=<tu-space>.hf.space` como secretos.

## Solución de problemas

| Problema | Solución |
|---|---|
| `/camera_predict/` responde `500` y el log dice `libGLESv2.so.2: cannot open shared object file` | Instala `libegl1 libgles2 libgl1` (Linux). El Dockerfile ya las incluye. |
| El navegador no pide la cámara | Usa `localhost` o HTTPS; revisa los permisos del sitio y cierra apps que usen la cámara. |
| `Mano: No detectada` | Centra la mano en el recuadro, mejora la luz y usa un fondo liso. |
| No puedo escribir dos letras iguales seguidas | Baja la mano o sácala del recuadro un instante entre las dos letras. |
| No se agrega ninguna letra | Espera las confirmaciones o cambia la sensibilidad a **Normal**. |
| No se oye la voz | Sube el volumen, verifica que exista una voz en español y haz clic en la página antes de empezar. |
| `403` al llamar la API | Envía la cookie `csrftoken` y el encabezado `X-CSRFToken`. |
| El chip dice `0 clases / 0 imágenes` | Es normal en modo despliegue: el dataset no se carga si el entrenamiento está desactivado. |

## Estructura del proyecto

```text
se-as-al-el-aire/
├── manage.py
├── requirements.txt
├── Dockerfile                    # python:3.11-slim + Gunicorn/Uvicorn
├── build.sh                      # Build para Render
├── .env.example                  # Variables de entorno de referencia
├── docs/                         # Manuales, carta de uso de IA e imágenes del README
└── proyecto/
    ├── settings.py               # Configuración por variables de entorno
    ├── urls.py                   # Rutas
    ├── views.py                  # Vistas, API, entrenamiento, fusión híbrida
    ├── tests.py                  # 21 pruebas
    ├── templates/index.html      # Interfaz (HTML + JavaScript)
    ├── static/css/style.css
    ├── ml/
    │   ├── constants.py          # Umbrales, pesos, rutas e hiperparámetros (fuente única)
    │   ├── hand_detector.py      # MediaPipe: detección, recorte y 63 características
    │   ├── dataset.py            # Descarga de dataset y verificación de modelos
    │   ├── utils.py              # Etiquetas, acciones y probabilidades
    │   ├── deps.py               # Importación diferida de TensorFlow/MediaPipe/Pillow
    │   ├── sequence_dataset.py   # Validación y 69 características por frame
    │   ├── sequence_inference.py
    │   ├── temporal_model.py     # Red GRU
    │   ├── train_dynamic.py
    │   ├── prepare_wlasl.py
    │   └── prepare_hf_video_dataset.py
    └── models/                   # Modelos ya entrenados
        ├── asl_alphabet_mobilenet_v2.keras   (2,7 MB)
        ├── asl_landmarks_mlp.keras           (0,8 MB)
        ├── asl_dynamic_gru.keras             (0,9 MB)
        ├── hand_landmarker.task              (7,8 MB)
        └── *_class_names.json / *_metadata.json
```

No se versionan: datasets (`proyecto/datasets/`), cachés, `db.sqlite3`, entornos virtuales, gráficas generadas ni `staticfiles/`.

## Alcance, limitaciones y privacidad

- Reconoce el **alfabeto ASL** y diez señas dinámicas experimentales; no traduce frases ni reconoce LSC.
- Las letras **J** y **Z** llevan movimiento, pero se evalúan como imagen fija.
- No se publican métricas de precisión generales: hace falta una evaluación con un conjunto independiente y separado por signante.
- La predicción puede fallar con poca luz, fondos cargados, la mano fuera del recuadro, movimiento rápido o mano izquierda. La confianza indica seguridad del modelo, no acierto.
- **Privacidad:** mientras la cámara está activa, las imágenes del recuadro se envían al servidor para analizarlas. El código no las guarda, pero el proveedor de alojamiento puede tener sus propios registros. Antes de usarla con estudiantes o menores, publica un aviso de privacidad (Ley 1581 de 2012).

## Documentación

| Documento | Contenido |
|---|---|
| [Manual técnico](docs/manual_tecnico_senas_al_aire.md) ([.docx](docs/manual_tecnico_senas_al_aire.docx)) | Arquitectura, módulos, instalación, API, modelos, errores y evidencias. |
| [Manual de usuario](docs/manual_usuario_senas_al_aire.md) ([.docx](docs/manual_usuario_senas_al_aire.docx)) | Uso paso a paso, interpretación de resultados y solución de problemas. |
| [Carta de uso de IA](docs/carta_uso_ia_senas_al_aire.md) | Declaración sobre el uso de inteligencia artificial en el proyecto. |

## Autores y créditos

- **Breyner José Pertuz Castro**, autor
- **Ing. José Miguel Llanos Mosquera**, docente

Ingeniería de Sistemas, Facultad de Ingeniería, **CORHUILA**.

**Recursos de terceros:** [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) (Kaggle), [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) (Google), [WLASL](https://dxli94.github.io/WLASL/) y [American Sign Language Dataset](https://huggingface.co/datasets/ZahidYasinMittha/American-Sign-Language-Dataset) (Hugging Face). Cada recurso conserva su propia licencia.
