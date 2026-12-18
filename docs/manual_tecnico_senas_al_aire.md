# Manual Técnico – Señas Al Aire

**Versión 4.0** · 17 de diciembre de 2026 · Autores: Breyner José Pertuz Castro, Ing. José Miguel Llanos Mosquera · Ingeniería de Sistemas, Facultad de Ingeniería, CORHUILA

> Versión en Markdown del manual. La versión con formato institucional está en [manual_tecnico_senas_al_aire.docx](manual_tecnico_senas_al_aire.docx).

## Tabla de contenido

- [1. Objeto y finalidad del software](#1-objeto-y-finalidad-del-software)
  - [1.1. Objeto del software](#11-objeto-del-software)
  - [1.2. Finalidad del software](#12-finalidad-del-software)
  - [1.3. Alcance y limitaciones](#13-alcance-y-limitaciones)
- [2. Arquitectura y componentes técnicos](#2-arquitectura-y-componentes-técnicos)
  - [2.1. Tecnologías utilizadas](#21-tecnologías-utilizadas)
  - [2.2. Estructura del proyecto en código fuente](#22-estructura-del-proyecto-en-código-fuente)
  - [2.3. Descripción de las capas y componentes](#23-descripción-de-las-capas-y-componentes)
  - [2.4. Flujo de ejecución de una predicción estática](#24-flujo-de-ejecución-de-una-predicción-estática)
  - [2.5. Flujo de ejecución de una predicción dinámica](#25-flujo-de-ejecución-de-una-predicción-dinámica)
- [3. Descripción de módulos y archivos fuente](#3-descripción-de-módulos-y-archivos-fuente)
- [4. Guía de despliegue y puesta en marcha](#4-guía-de-despliegue-y-puesta-en-marcha)
  - [4.1. Requisitos previos](#41-requisitos-previos)
  - [4.2. Instalación del sistema](#42-instalación-del-sistema)
  - [4.3. Ejecución de la aplicación](#43-ejecución-de-la-aplicación)
  - [4.4. Variables de entorno](#44-variables-de-entorno)
  - [4.5. Despliegue con Docker y en producción](#45-despliegue-con-docker-y-en-producción)
  - [4.6. Flujo de puesta en marcha](#46-flujo-de-puesta-en-marcha)
- [5. API y endpoints](#5-api-y-endpoints)
  - [5.1. GET / y GET /main/: interfaz principal](#51-get--y-get-main-interfaz-principal)
  - [5.2. GET y POST /prediccion/: entrenamiento y evaluación](#52-get-y-post-prediccion-entrenamiento-y-evaluación)
  - [5.3. POST /camera_predict/: clasificación de una imagen](#53-post-camera_predict-clasificación-de-una-imagen)
  - [5.4. POST /sequence_predict/: clasificación de una secuencia](#54-post-sequence_predict-clasificación-de-una-secuencia)
  - [5.5. Ejemplo de consumo con cURL](#55-ejemplo-de-consumo-con-curl)
- [6. Modelos de aprendizaje automático](#6-modelos-de-aprendizaje-automático)
  - [6.1. Clasificador estático híbrido](#61-clasificador-estático-híbrido)
  - [6.2. Clasificador dinámico experimental](#62-clasificador-dinámico-experimental)
  - [6.3. Artefactos del repositorio](#63-artefactos-del-repositorio)
  - [6.4. Entrenamiento](#64-entrenamiento)
  - [6.5. Alcance y limitaciones de los resultados](#65-alcance-y-limitaciones-de-los-resultados)
- [7. Manejo de errores](#7-manejo-de-errores)
- [8. Evidencias de funcionamiento](#8-evidencias-de-funcionamiento)
  - [8.1. Pruebas automatizadas](#81-pruebas-automatizadas)
  - [8.2. Pruebas de validación y seguridad](#82-pruebas-de-validación-y-seguridad)
  - [8.3. Prueba de inferencia estática exitosa (HTTP 200)](#83-prueba-de-inferencia-estática-exitosa-http-200)
  - [8.4. Prueba de umbral y de error de clasificación](#84-prueba-de-umbral-y-de-error-de-clasificación)
  - [8.5. Prueba de inferencia dinámica (HTTP 200)](#85-prueba-de-inferencia-dinámica-http-200)
  - [8.6. Prueba de la interfaz con cámara](#86-prueba-de-la-interfaz-con-cámara)
  - [8.7. Hallazgos y mejoras aplicadas en esta revisión](#87-hallazgos-y-mejoras-aplicadas-en-esta-revisión)
- [9. Mantenimiento y buenas prácticas](#9-mantenimiento-y-buenas-prácticas)
- [10. Consideraciones legales y de gobernanza](#10-consideraciones-legales-y-de-gobernanza)
- [11. Referencias](#11-referencias)

## Introducción

**Señas Al Aire** es una aplicación web desarrollada con Django que utiliza visión por computador y aprendizaje profundo para reconocer posturas estáticas del alfabeto de la Lengua de Señas Americana (ASL) a partir de la cámara del navegador. El sistema detecta la mano con MediaPipe Hand Landmarker y combina dos clasificadores: una red neuronal multicapa (MLP) que analiza los 21 puntos de referencia de la mano y una red convolucional MobileNetV2 que analiza el recorte de la imagen. Adicionalmente, incluye una ruta experimental basada en una red recurrente GRU para clasificar diez señas dinámicas.

La interfaz permite formar palabras letra por letra y pronunciarlas mediante la síntesis de voz del navegador. El servidor expone sus funciones a través de rutas HTTP que reciben y devuelven JSON, protegidas con el mecanismo CSRF de Django y con controles de tamaño, tipo de contenido y frecuencia de solicitudes.

El presente manual técnico describe la arquitectura del sistema, sus componentes, la organización del código fuente, los requisitos de instalación, el procedimiento de despliegue, el contrato de la API, los modelos de aprendizaje automático y las evidencias de funcionamiento obtenidas al ejecutar la aplicación. Está dirigido a desarrolladores y a las personas responsables de instalar, operar o mantener el sistema. Todas las especificaciones se verificaron contra el código fuente (rama main, diciembre de 2026, incluidas las mejoras de esa revisión) y las evidencias de la sección 8 se obtuvieron ejecutando la aplicación el 17 de diciembre de 2026.

## 1. Objeto y finalidad del software

### 1.1. Objeto del software

Señas Al Aire es una aplicación web de reconocimiento asistido de señas ASL. La interfaz captura imágenes desde la cámara del navegador y las envía al servidor Django, donde se detecta la mano, se extraen sus puntos de referencia (landmarks) y se clasifica la postura mediante un modelo híbrido. El resultado se devuelve como JSON y la interfaz lo convierte en letras, espacios o borrados sobre la palabra en construcción.

El clasificador visual tiene 29 salidas (A–Z, del, nothing y space) y el clasificador de landmarks tiene 28 (excluye nothing). Como la fusión híbrida anula la clase nothing, la salida final puede ser una de 28 etiquetas: las 26 letras, del (borrar) y space (espacio). La ruta dinámica cubre diez etiquetas: hello, thank_you, sorry, help, please, yes, no, water, good y bad.

### 1.2. Finalidad del software

La finalidad del sistema es ofrecer una demostración funcional de visión artificial aplicada al reconocimiento de señas: visualizar la captura, obtener predicciones estáticas, construir palabras letra por letra y pronunciar el texto. Para el entorno de desarrollo se incluyen además rutinas de preparación de datos, entrenamiento y evaluación de los modelos.

### 1.3. Alcance y limitaciones

- El sistema reconoce **ASL**, no la Lengua de Señas Colombiana (LSC). Ambas son lenguas distintas.
- No traduce conversaciones completas: trabaja con el alfabeto manual y con diez señas dinámicas experimentales.
- Sus predicciones no sustituyen la interpretación humana ni constituyen una herramienta certificada de comunicación.
- No se publican métricas de precisión generales: requieren una evaluación reproducible con un conjunto independiente y separado por signante (ver sección 6.5).

**Repositorio en GitHub:** https://github.com/beyner62838/se-as-al-el-aire

## 2. Arquitectura y componentes técnicos

Señas Al Aire sigue una arquitectura cliente-servidor. El navegador administra la cámara, la interfaz, la lógica de estabilidad y la voz; Django sirve la página y recibe las solicitudes de inferencia; los módulos de proyecto/ml realizan la detección, el preprocesamiento y la inferencia; y los artefactos entrenados se cargan bajo demanda desde proyecto/models y se conservan en la caché del proceso.

**Figura 1.** *Arquitectura general de Señas Al Aire y relación entre sus componentes.*

<p align="center"><img src="img/arquitectura.png" alt="Arquitectura general de Señas Al Aire y relación entre sus componentes." width="760"></p>

*Fuente: Autores.*

### 2.1. Tecnologías utilizadas

**Tabla 1.** *Tecnologías y dependencias principales (según requirements.txt).*

| Tecnología | Versión | Uso en el proyecto |
|---|---|---|
| Python | 3.11 | Lenguaje de la aplicación; la imagen Docker usa python:3.11-slim. |
| Django | 4.1 | Framework web: rutas, vistas, CSRF, plantillas y administración. |
| TensorFlow / Keras | 2.16–2.21 / 3.x | Definición, entrenamiento e inferencia de MobileNetV2, MLP y GRU. |
| MediaPipe | 0.10.33 o superior | Hand Landmarker: detección de la mano y 21 landmarks. |
| NumPy y Pillow | 1.26+ / 10+ | Procesamiento numérico y decodificación de imágenes. |
| scikit-learn y Matplotlib | 1.3+ / 3.8+ | Métricas y gráficas de evaluación del entrenamiento. |
| Gunicorn + Uvicorn | 23 / 0.34+ | Servidor ASGI de producción. |
| WhiteNoise | 6.9+ | Entrega de archivos estáticos en producción. |
| dj-database-url / psycopg2 | 2.2+ / 2.9+ | Base de datos por variable de entorno (PostgreSQL en producción, SQLite en local). |
| kagglehub / yt-dlp | 0.3+ / 2026.1+ | Descarga de datasets para entrenamiento (opcional). |
| Web Speech API | Navegador | Síntesis de voz en español (es-CO) en el cliente. |

### 2.2. Estructura del proyecto en código fuente

La organización del repositorio separa la configuración web, la interfaz, los módulos de aprendizaje automático, los artefactos entrenados y la documentación:

```
se-as-al-el-aire/
├── manage.py               # Utilidad de administración de Django
├── requirements.txt        # Dependencias de Python
├── Dockerfile              # Imagen de producción (Gunicorn + Uvicorn)
├── build.sh                # Script de build para Render
├── README.md
├── docs/                   # Manuales y carta de uso de IA (.md y .docx)
└── proyecto/
    ├── settings.py         # Configuración y variables de entorno
    ├── urls.py             # Rutas HTTP
    ├── views.py            # Páginas, API JSON, entrenamiento y evaluación
    ├── tests.py            # Pruebas de regresión
    ├── asgi.py / wsgi.py   # Puntos de entrada del servidor
    ├── templates/index.html# Interfaz web (HTML + JavaScript)
    ├── static/             # CSS e imágenes de gráficas
    ├── ml/                 # Detección, características, inferencia y entrenamiento
    └── models/             # Modelos Keras, clases y modelo de MediaPipe
```

Los datasets descargados, el entorno virtual, la base SQLite local y los archivos temporales se excluyen del control de versiones mediante .gitignore.

### 2.3. Descripción de las capas y componentes

#### 1. Capa de presentación (navegador)

Implementada en proyecto/templates/index.html y proyecto/static/css/style.css. Solicita permiso de cámara, muestra los indicadores de disponibilidad de los modelos, recorta el 68 % central del video a un lienzo de 224 × 224 píxeles y lo envía periódicamente a /camera_predict/. Del lado del cliente aplica el umbral de sensibilidad, exige varias predicciones iguales consecutivas antes de aceptar una letra, no vuelve a aceptar la misma letra mientras la seña siga frente a la cámara (hay que cambiar de seña o retirar la mano) y pronuncia la palabra con la Web Speech API tras 3,2 segundos sin nuevas letras.

**Figura 2.** *Interfaz web en funcionamiento: la letra V reconocida con confianza 1.00.*

<p align="center"><img src="img/demo_reconocimiento.png" alt="Interfaz web en funcionamiento: la letra V reconocida con confianza 1.00." width="592"></p>

*Fuente: Autores (captura de la aplicación ejecutada localmente; imagen de entrada: muestra pública de MediaPipe, con el rostro difuminado).*

#### 2. Capa de enrutamiento, validación y seguridad (Django)

proyecto/urls.py declara las rutas y proyecto/views.py implementa las vistas. Antes de ejecutar los modelos, la vista de cámara verifica el método HTTP (405), el tipo de contenido (415), el tamaño del cuerpo (413) y la frecuencia de solicitudes por dirección IP (429). El middleware CSRF de Django rechaza las solicitudes POST sin token válido (403). proyecto/settings.py controla la seguridad mediante variables de entorno (sección 4.4).

#### 3. Capa de detección y clasificación estática

MediaPipe Hand Landmarker (proyecto/ml/hand_detector.py y views.py) localiza la mano y obtiene 21 puntos (x, y, z). La rama geométrica normaliza origen, orientación y escala y produce 63 características para el MLP; la rama visual recorta la mano con un margen del 30 %, la redimensiona a 96 × 96 y la clasifica con MobileNetV2. Las probabilidades se fusionan con pesos 0.78 (landmarks) y 0.22 (imagen).

#### 4. Capa de clasificación dinámica (experimental)

proyecto/ml/sequence_dataset.py valida y remuestrea las secuencias de landmarks, sequence_inference.py prepara la entrada y temporal_model.py define la red GRU. Cada secuencia se representa con 32 frames y 69 características por frame.

#### 5. Capa de entrenamiento y datos

dataset.py y las funciones de views.py preparan el entrenamiento estático con el dataset grassknoted/asl-alphabet de Kaggle; prepare_wlasl.py y prepare_hf_video_dataset.py convierten videos en secuencias; train_dynamic.py entrena el clasificador temporal.

#### 6. Capa de despliegue

El Dockerfile construye una imagen python:3.11-slim con las bibliotecas gráficas que requiere MediaPipe, recoge los archivos estáticos y ejecuta Gunicorn con trabajadores Uvicorn. build.sh realiza el mismo proceso de build en Render.

### 2.4. Flujo de ejecución de una predicción estática

El procesamiento de una imagen se ejecuta de forma secuencial desde la captura en el navegador hasta la respuesta JSON. Cada etapa puede detener la solicitud con un código de error específico:

**Figura 3.** *Flujo de inferencia estática del endpoint POST /camera_predict/.*

<p align="center"><img src="img/flujo_estatico.png" alt="Flujo de inferencia estática del endpoint POST /camera_predict/." width="547"></p>

*Fuente: Autores.*

### 2.5. Flujo de ejecución de una predicción dinámica

**Figura 4.** *Flujo de inferencia dinámica experimental del endpoint POST /sequence_predict/.*

<p align="center"><img src="img/flujo_dinamico.png" alt="Flujo de inferencia dinámica experimental del endpoint POST /sequence_predict/." width="547"></p>

*Fuente: Autores.*

## 3. Descripción de módulos y archivos fuente

**proyecto/settings.py**

Configura Django a partir de variables de entorno: DEBUG, SECRET_KEY, ALLOWED_HOSTS, CSRF_TRUSTED_ORIGINS, DATABASE_URL y ALLOW_TRAINING (expuesta como TRAINING_ENABLED). Cuando DEBUG=false exige una SECRET_KEY propia y activa cookies seguras y redirección HTTPS.

**proyecto/urls.py**

Declara las rutas /, /main/, /prediccion/, /camera_predict/, /sequence_predict/ y /admin/.

**proyecto/views.py**

Vistas de la aplicación: página principal (main), entrenamiento y evaluación (prediccion) y endpoints JSON (camera_predict y sequence_predict). También contiene la carga y el entrenamiento de los modelos, la fusión híbrida y las gráficas de evaluación. Las utilidades de detección, descarga y etiquetas se importan desde proyecto/ml.

**proyecto/ml/constants.py**

Centraliza rutas de artefactos e hiperparámetros: tamaño de imagen 96 × 96, umbral estático 0.72, pesos de fusión 0.78/0.22, longitud de secuencia 32, 69 características, umbral dinámico 0.75, límite de 2 MiB y 10 solicitudes por segundo.

**proyecto/ml/hand_detector.py**

Crea el detector MediaPipe Hand Landmarker (una sola instancia en caché), elige la mano más grande, recorta la mano y normaliza los 21 landmarks en un vector de 63 valores invariante a posición, rotación y escala.

**proyecto/ml/sequence_dataset.py**

Valida la forma (frames, 21, 3), remuestrea a 32 frames y construye las 69 características por frame (63 coordenadas normalizadas, 3 de posición relativa de la muñeca y 3 de velocidad).

**proyecto/ml/sequence_inference.py**

Prepara una secuencia y obtiene la clase y la confianza del modelo dinámico.

**proyecto/ml/temporal_model.py**

Define la red Masking → GRU(96) → Dropout(0.25) → GRU(48) → Dropout(0.20) → Dense softmax, compilada con Adam (lr = 0.001).

**proyecto/ml/train_dynamic.py, prepare_wlasl.py, prepare_hf_video_dataset.py**

Scripts de línea de comandos para preparar secuencias a partir de videos (WLASL y Hugging Face) y entrenar el modelo dinámico.

**proyecto/ml/dataset.py**

Descarga del dataset de Kaggle y de hand_landmarker.task, y comprobación de que los archivos de modelo existen y tienen el tamaño mínimo.

**proyecto/ml/utils.py**

Etiquetas legibles, acción y token de cada predicción (append, space, delete, ignore) y normalización de probabilidades.

**proyecto/ml/deps.py**

Importación diferida de TensorFlow, Pillow y MediaPipe, para que la página cargue aunque falte alguna dependencia.

**proyecto/templates/index.html**

Interfaz completa: indicadores de estado, video, controles, sensibilidad, panel de resultados y la lógica JavaScript de captura, estabilidad y voz.

**proyecto/models/**

Artefactos entrenados y archivos de clases (sección 6.3).

**proyecto/tests.py**

21 pruebas: métodos HTTP, JSON, CSRF, límite de frecuencia, base64 inválido, acciones por clase, normalización de landmarks y modelo dinámico.

**Dockerfile, build.sh, requirements.txt y .env.example**

Construcción de la imagen, build en Render, dependencias de Python y variables de entorno de referencia.

## 4. Guía de despliegue y puesta en marcha

Esta sección describe el procedimiento para instalar, configurar y ejecutar Señas Al Aire en un entorno local y las precauciones para un despliegue público.

### 4.1. Requisitos previos

- Python 3.11 de 64 bits (la imagen Docker oficial usa python:3.11-slim).
- pip y Git.
- Navegador moderno con acceso a cámara (Chrome, Edge o Firefox).
- En Linux: bibliotecas gráficas para MediaPipe (libgl1, libglib2.0-0, libegl1, libgles2, libsm6, libxext6, libxrender1).
- Alrededor de 2 GB de espacio libre para TensorFlow y MediaPipe.
- Conexión a Internet para instalar dependencias y, si se entrena, descargar datasets.

### 4.2. Instalación del sistema

**Paso 1. Clonar el repositorio.**

```
git clone https://github.com/beyner62838/se-as-al-el-aire.git
cd se-as-al-el-aire
```

**Paso 2. Crear y activar el entorno virtual.**

En Windows (PowerShell):

```
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

En Linux o macOS:

```
python3.11 -m venv .venv
source .venv/bin/activate
```

**Paso 3. Instalar las dependencias.**

```
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

En Linux (Debian/Ubuntu) instale además las bibliotecas del sistema que necesita MediaPipe:

```
sudo apt-get install -y libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libegl1 libgles2
```

> [!WARNING]
> **Importante:** si faltan estas bibliotecas, la página carga normalmente pero cada solicitud a /camera_predict/ responde 500 y el registro del servidor muestra «OSError: libGLESv2.so.2: cannot open shared object file». Este error se reprodujo durante la verificación de este manual y se resolvió instalando los paquetes anteriores.

**Paso 4. Preparar la base de datos y verificar los artefactos.**

```
python manage.py migrate
```

Confirme que proyecto/models contiene los siete archivos de la Tabla 5. Si alguno falta, el indicador correspondiente de la interfaz aparecerá como pendiente.

### 4.3. Ejecución de la aplicación

```
python manage.py runserver
```

La aplicación queda disponible en http://127.0.0.1:8000/. El navegador solo permite la cámara en un origen seguro: localhost es válido para desarrollo, pero una instalación remota debe usar HTTPS. Para ejecutar en local en modo solo inferencia (como en producción), defina ALLOW_TRAINING=false antes de iniciar el servidor.

### 4.4. Variables de entorno

**Tabla 2.** *Variables de entorno de configuración.*

| Variable | Valor por defecto | Uso y recomendación |
|---|---|---|
| SECRET_KEY | Clave de desarrollo | Clave secreta de Django. Obligatoria y privada cuando DEBUG=false. |
| DEBUG | true | Modo depuración. En producción debe ser false. |
| ALLOW_TRAINING | Igual que DEBUG | Habilita el entrenamiento desde /prediccion/. En producción debe ser false. |
| ALLOWED_HOSTS | Hosts locales | Lista de dominios permitidos, separados por comas. |
| CSRF_TRUSTED_ORIGINS | Vacío | Orígenes HTTPS de confianza para solicitudes POST. |
| DATABASE_URL | SQLite local | Cadena de conexión (p. ej. PostgreSQL en Render). |
| PORT | 7860 (Docker) | Puerto de escucha del contenedor. |

### 4.5. Despliegue con Docker y en producción

```
docker build -t senas-al-aire .
docker run -p 7860:7860 -e DEBUG=false -e ALLOW_TRAINING=false \
  -e SECRET_KEY=<clave-segura> -e ALLOWED_HOSTS=<dominio> senas-al-aire
```

El contenedor recoge los estáticos con collectstatic y ejecuta Gunicorn con un trabajador Uvicorn y un tiempo de espera de 180 s. En Render, build.sh instala dependencias y recoge estáticos; las migraciones deben ejecutarse como paso de pre-deploy cuando la base de datos ya está disponible.

> [!WARNING]
> **Lista de verificación antes de publicar:** DEBUG=false · ALLOW_TRAINING=false · SECRET_KEY propia y fuera de Git · ALLOWED_HOSTS y CSRF_TRUSTED_ORIGINS con el dominio real · HTTPS activo · aviso de privacidad publicado (sección 10). Si DEBUG no se define, vale true y el entrenamiento queda habilitado, y la vista /prediccion/ no exige inicio de sesión.

### 4.6. Flujo de puesta en marcha

**Figura 5.** *Flujo de instalación y puesta en marcha local.*

<p align="center"><img src="img/puesta_en_marcha.png" alt="Flujo de instalación y puesta en marcha local." width="380"></p>

*Fuente: Autores.*

## 5. API y endpoints

Las rutas pertenecen a Django. No se expone Swagger UI, ReDoc ni un esquema OpenAPI; esta sección es la referencia del contrato. Todas las solicitudes POST deben incluir la cookie csrftoken y el encabezado X-CSRFToken, que se obtienen con un GET a la página principal.

**Tabla 3.** *Rutas expuestas por la aplicación.*

| Ruta | Método | Resultado |
|---|---|---|
| / y /main/ | GET | Interfaz principal (HTML) y cookie CSRF. |
| /prediccion/ | GET / POST | Interfaz; con POST entrena o evalúa si ALLOW_TRAINING está activo. |
| /camera_predict/ | POST | Clasificación estática de una imagen (JSON). |
| /sequence_predict/ | POST | Clasificación dinámica experimental (JSON). |
| /admin/ | GET / POST | Panel administrativo estándar de Django. |

### 5.1. GET / y GET /main/: interfaz principal

Renderizan index.html con el estado de los modelos (CNN, landmarks, híbrido y dinámico) y entregan la cookie CSRF necesaria para las solicitudes POST.

### 5.2. GET y POST /prediccion/: entrenamiento y evaluación

Con GET muestra la interfaz. Con POST, si ALLOW_TRAINING está activo, descarga el dataset grassknoted/asl-alphabet de Kaggle cuando falta, carga o entrena MobileNetV2 y el MLP, evalúa el MLP sobre validación, genera ejemplos y tres gráficas (matriz de confusión, precisión por clase y distribución de confianza). Si el entrenamiento está desactivado, la página muestra un aviso. No es un endpoint JSON.

### 5.3. POST /camera_predict/: clasificación de una imagen

**Solicitud:** Content-Type: application/json con la propiedad image (imagen en Base64, con o sin prefijo data:). La interfaz envía un PNG de 224 × 224 píxeles.

```
{ "image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA..." }
```

**Respuesta 200** (resultado real obtenido en la sección 8.3; landmarks abreviado):

```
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
  "landmarks": [[x, y, z], … 21 puntos]
}
```

**Tabla 4.** *Campos de la respuesta de /camera_predict/.*

| Campo | Descripción |
|---|---|
| predicted | Etiqueta para mostrar (letra, BORRAR, ESPACIO o SIN MANO). |
| raw_label | Etiqueta interna del modelo (A–Z, del, space o no_hand). |
| confidence | Probabilidad fusionada, como texto con dos decimales. |
| action / token | Acción sugerida (append, space, delete, ignore) y texto a agregar. ignore si la confianza es menor que 0.72 o no hay mano. |
| hand_detected / handedness | Si se detectó mano y su lateralidad (Right, Left o Unknown). |
| landmark_* / image_* | Etiqueta y confianza de cada rama antes de la fusión. |
| preprocess_mode / prediction_mode | Modo usado: mediapipe-landmarks / hybrid-landmarks-image o no-hand-detected. |
| landmarks | 21 ternas [x, y, z] normalizadas por MediaPipe. |

### 5.4. POST /sequence_predict/: clasificación de una secuencia

**Solicitud:** JSON con frames, una lista no vacía donde cada frame tiene exactamente 21 puntos [x, y, z]. La secuencia se remuestrea a 32 frames. Este endpoint no tiene límite propio de frecuencia ni de número de frames; aplican los límites de Django y del servidor frontal.

```
{ "frames": [ [[0.51, 0.62, 0.0], [0.53, 0.58, -0.01], … 21 puntos], … ] }
```

**Respuesta 200:** predicted (o no_reconocida si la confianza es menor que 0.75), confidence, class_index y accepted. Si el modelo no existe o pesa menos de 50.000 bytes responde 503.

```
{
  "predicted": "no_reconocida",
  "confidence": "0.17",
  "class_index": 2,
  "accepted": false
}
```

### 5.5. Ejemplo de consumo con cURL

```
# 1. Obtener la cookie CSRF
curl -c cookies.txt http://127.0.0.1:8000/
# 2. Leer el token (columna csrftoken de cookies.txt) y enviar la imagen
curl -X POST http://127.0.0.1:8000/camera_predict/ \
  -b cookies.txt \
  -H "Content-Type: application/json" \
  -H "X-CSRFToken: <csrf-token>" \
  --data "{\"image\":\"data:image/jpeg;base64,<imagen-base64>\"}"
```

En PowerShell use curl.exe y el acento grave (`) como continuación de línea.

## 6. Modelos de aprendizaje automático

### 6.1. Clasificador estático híbrido

**Tabla 5.** *Ramas del clasificador estático.*

| Rama | Artefacto | Entrada | Arquitectura | Clases |
|---|---|---|---|---|
| Visual | asl_alphabet_mobilenet_v2.keras | Recorte RGB 96 × 96 | MobileNetV2 (transfer learning) → GlobalAveragePooling → Dropout(0.2) → Dense softmax | 29: A–Z, del, nothing, space |
| Geométrica | asl_landmarks_mlp.keras | 63 coordenadas (21 × 3) | BatchNorm → Dense 256 → 128 → 64 (ReLU, Dropout 0.30/0.25/0.20) → softmax | 28 (sin nothing) |

La fusión definida en proyecto/ml/constants.py es:

**probabilidad_final = 0.78 × probabilidad_landmarks + 0.22 × probabilidad_imagen**

El servidor acepta la predicción si supera 0.72; en el navegador, el ajuste de sensibilidad puede exigir un mínimo distinto (0.82, 0.72 o 0.60). Las etiquetas del y space se convierten en acciones de borrado y espacio. Si MediaPipe no detecta una mano, la respuesta es SIN MANO con action = ignore.

### 6.2. Clasificador dinámico experimental

Red de dos capas GRU (96 y 48 unidades) con Dropout y salida softmax de diez clases, entrenada con Adam y entropía cruzada categórica dispersa. Su entrada tiene forma (32, 69). Las clases, en el orden de sus índices, son: hello, thank_you, sorry, help, please, yes, no, water, good y bad. El umbral de aceptación es 0.75. El modelo incluido se generó con un piloto de pocas muestras por clase y debe tratarse como experimental.

### 6.3. Artefactos del repositorio

**Tabla 6.** *Artefactos en proyecto/models.*

| Archivo | Tamaño | Función |
|---|---|---|
| asl_alphabet_mobilenet_v2.keras | 2,7 MB | Clasificador visual estático. |
| asl_alphabet_class_names.json | <1 KB | Orden de clases del clasificador visual. |
| asl_landmarks_mlp.keras | 0,8 MB | Clasificador de landmarks. |
| asl_landmarks_metadata.json | <1 KB | Clases compatibles y versión de caché del MLP. |
| asl_dynamic_gru.keras | 0,9 MB | Clasificador temporal experimental. |
| asl_dynamic_class_names.json | <1 KB | Orden de clases dinámicas. |
| hand_landmarker.task | 7,8 MB | Modelo de detección de manos de MediaPipe. |

La interfaz considera un modelo disponible si su archivo existe y supera un tamaño mínimo (100.000 bytes para la CNN y 50.000 para el MLP y la GRU). La presencia del archivo no constituye evidencia de precisión.

### 6.4. Entrenamiento

**Modelos estáticos:** con ALLOW_TRAINING=true, abra http://127.0.0.1:8000/ y pulse «Entrenar o evaluar modelo» (POST /prediccion/). Requiere credenciales de Kaggle para descargar el dataset. Hiperparámetros: 3 épocas base y 1 de ajuste fino para la CNN (lote 64, validación 10 %) y 24 épocas para el MLP (lote 512).

**Modelo dinámico:** los preparadores generan archivos .npz con sequences de forma (ejemplos, frames, 21, 3) y labels de 0 a 9. Revise la licencia de los videos antes de usarlos.

```
python -m proyecto.ml.prepare_wlasl --max-per-class 10 --frames 32
python -m proyecto.ml.prepare_hf_video_dataset --max-per-class 10 --frames 32
python -m proyecto.ml.train_dynamic --input data/dynamic_sequences.npz data/dynamic_sequences_hf.npz
```

El entrenamiento guarda proyecto/models/asl_dynamic_gru.keras y asl_dynamic_class_names.json.

### 6.5. Alcance y limitaciones de los resultados

El repositorio no incluye los datasets, particiones reproducibles ni métricas sobre un conjunto independiente; las gráficas de evaluación se generan localmente y están excluidas de Git. Para publicar resultados se debe registrar el origen y la licencia de los datos, las versiones de dependencias y modelos, una partición separada por signante, métricas por clase y una matriz de confusión sobre un conjunto de prueba independiente. Las pruebas de la sección 8 confirman el funcionamiento, no la precisión. La salida varía con la iluminación, el fondo, la distancia, la oclusión, la lateralidad y el signante.

## 7. Manejo de errores

Las vistas de inferencia devuelven un objeto JSON con la clave error para los errores que controlan. Las respuestas de Django para rutas inexistentes o fallos CSRF son HTML.

**Tabla 7.** *Códigos de respuesta HTTP.*

| Código | Situación | Mensaje de ejemplo |
|---|---|---|
| 400 | JSON inválido, cuerpo que no es objeto, imagen ausente o inválida, imagen > 2 MiB o > 2.000.000 píxeles, frames vacíos o con forma incorrecta. | «No se recibio ninguna imagen para procesar.» |
| 403 | POST sin token CSRF válido (página HTML de Django). | 403 Forbidden |
| 405 | Método distinto de POST en un endpoint de predicción. | «Se requiere una solicitud POST.» |
| 413 | Cuerpo de /camera_predict/ mayor que 4 MiB (Django o el proxy pueden rechazarlo antes). | «La imagen excede el tamaño permitido.» |
| 415 | Content-Type distinto de application/json. | «El contenido debe ser JSON.» |
| 429 | Más de 10 solicitudes por segundo desde la misma IP en /camera_predict/. | «Demasiadas solicitudes. Intenta nuevamente en un momento.» |
| 500 | Excepción inesperada (por ejemplo, faltan bibliotecas de MediaPipe). | «No fue posible procesar la imagen. Intenta nuevamente.» |
| 503 | Modelo dinámico ausente o menor que 50.000 bytes. | «El modelo de senas dinamicas aun no esta entrenado.» |

El límite de frecuencia usa REMOTE_ADDR y la caché de Django; con la caché local predeterminada no es compartido entre procesos o instancias, y detrás de un proxy todas las solicitudes pueden compartir la misma IP. Los detalles internos de las excepciones se registran en el servidor y no se exponen al usuario.

## 8. Evidencias de funcionamiento

Para validar el sistema se ejecutó la aplicación localmente el 17 de diciembre de 2026 (commit 34885f8 y la versión con las mejoras de esta revisión; Python 3.11.18, Django 4.1, TensorFlow 2.21.0, MediaPipe 0.10.35, ALLOW_TRAINING=false). Las solicitudes se enviaron con un cliente HTTP que obtiene la cookie CSRF de la página principal. Como imágenes de entrada se usaron fotografías de muestra publicadas por MediaPipe.

### 8.1. Pruebas automatizadas

```
$ python manage.py test proyecto.tests
CameraPredictTests ............ 6 pruebas  ok
CameraPredictLimitsTests ...... 3 pruebas  ok
PredictionActionTests ......... 4 pruebas  ok
LandmarkFeatureTests .......... 3 pruebas  ok
DynamicSequenceTests .......... 5 pruebas  ok
----------------------------------------------------------------------
Ran 21 tests in 3.677s
OK
```

Las 21 pruebas pasaron. Cubren métodos HTTP, validación de JSON, CSRF, límite de frecuencia (429), base64 inválido, cuerpos demasiado grandes, la acción asociada a cada clase, la invarianza de los landmarks a posición y escala, y el endpoint dinámico.

### 8.2. Pruebas de validación y seguridad

**Tabla 8.** *Resultados de las pruebas de validación y seguridad.*

| Prueba | Solicitud enviada | Resultado obtenido |
|---|---|---|
| Método no permitido | GET /camera_predict/ | 405 · Se requiere una solicitud POST. |
| Tipo de contenido | POST con Content-Type: text/plain | 415 · El contenido debe ser JSON. |
| Protección CSRF | POST sin encabezado X-CSRFToken | 403 · página 403 Forbidden de Django |
| JSON malformado | Cuerpo «{no es json» | 400 · error de análisis JSON |
| Imagen ausente | Cuerpo «{}» | 400 · No se recibio ninguna imagen para procesar. |
| Límite de frecuencia | 14 POST consecutivos en menos de un segundo | Las primeras respuestas fueron 400 (cuerpo vacío) y, al superar 10 solicitudes en la ventana de 1 s, el servidor respondió 429 a las 5 restantes. |
| Secuencia vacía | POST /sequence_predict/ con frames = [] | 400 · Se requiere una lista de frames de landmarks. |
| Forma inválida | frames = [[[0, 0]]] | 400 · La secuencia debe tener forma (frames, 21, 3). |

### 8.3. Prueba de inferencia estática exitosa (HTTP 200)

Se envió a /camera_predict/ una fotografía de una mano haciendo la postura correspondiente a la letra V. MediaPipe detectó la mano derecha y sus 21 landmarks; el MLP predijo V con confianza 0.99 y MobileNetV2 predijo V con 0.97. La fusión devolvió **predicted = V**, confidence = 0.99 y action = append. La primera solicitud tardó 4.65 s porque incluye la carga de los modelos en memoria; las siguientes tardaron alrededor de 0,15 s.

### 8.4. Prueba de umbral y de error de clasificación

Para comprobar el comportamiento ante posturas que no pertenecen al alfabeto se enviaron dos imágenes más. Un pulgar arriba produjo **Y con confianza 0.56**: como es menor que 0.72, la respuesta fue action = ignore y no se agregó texto, que es el comportamiento esperado. Un índice apuntando hacia arriba produjo **Z con confianza 0.78** (landmarks: Z 0.99; imagen: E 0.69), lo que se acepta como letra. Este caso ilustra que el sistema siempre elige una de sus clases y puede aceptar con confianza alta un gesto que no es una seña ASL; por eso los resultados deben confirmarse con la persona usuaria.

### 8.5. Prueba de inferencia dinámica (HTTP 200)

Se envió a /sequence_predict/ una secuencia sintética de 20 frames con una mano casi inmóvil. El modelo respondió class_index = 2 con confianza 0.17; como es inferior a 0.75, devolvió **predicted = no_reconocida** y accepted = false, confirmando que el umbral dinámico descarta secuencias sin un movimiento reconocible.

### 8.6. Prueba de la interfaz con cámara

Se abrió la interfaz en Chrome con una cámara simulada que transmitía la imagen de la letra V. Tras pulsar «Abrir cámara», el panel mostró Letra: V, Confianza: 1.00, Mano: Detectada y la palabra «V» (Figura 2). En la versión anterior, mantener la seña unos ocho segundos producía «VVVVV»; tras la mejora de esta revisión la letra se agrega una sola vez y el estado indica «Cambia de seña o baja la mano para repetir la letra». Con un video que alternaba la mano y un fondo vacío se obtuvo «VV», lo que confirma que las letras dobles siguen siendo posibles. Sin mano, el panel mostró «Mano no detectada en el recuadro».

**Figura 6.** *Interfaz con la cámara activa y sin mano en el recuadro.*

<p align="center"><img src="img/demo_sin_mano.png" alt="Interfaz con la cámara activa y sin mano en el recuadro." width="471"></p>

*Fuente: Autores (captura de la aplicación ejecutada localmente).*

### 8.7. Hallazgos y mejoras aplicadas en esta revisión

**Tabla 9.** *Hallazgos de la revisión y mejoras aplicadas.*

| Hallazgo | Mejora aplicada |
|---|---|
| views.py (1.682 líneas) duplicaba las constantes de ml/constants.py y las funciones de ml/hand_detector.py, dataset.py, utils.py y deps.py, que no se usaban. | views.py importa esos módulos y bajó a unas 1.280 líneas. Se verificó que las 12 respuestas de la API son idénticas antes y después del cambio. |
| Mantener una seña repetía la letra cada 1,5–2 s («VVVVV»). | La misma letra solo se acepta de nuevo tras cambiar de seña o retirar la mano. |
| La interfaz se titulaba «Traductor ASL con Cámara» y tenía textos sin tildes. | Título «Señas Al Aire», aviso de que no reemplaza a un intérprete y textos corregidos. |
| Solo 11 pruebas, sin cubrir el límite de frecuencia ni los landmarks. | 21 pruebas. |
| En Linux sin libgles2/libegl1 la inferencia falla con 500. | Documentado en la sección 4.2 y en el README. |
| No había referencia de variables de entorno. | Archivo .env.example y .gitignore ampliado. |

El chip «0 clases / 0 imágenes» aparece en modo despliegue porque el dataset no se carga cuando el entrenamiento está desactivado; no indica un fallo.

## 9. Mantenimiento y buenas prácticas

Antes de cada entrega o despliegue:

1. Ejecutar python manage.py test proyecto.tests y confirmar que todas las pruebas pasan.
2. Verificar que los archivos de clases JSON coinciden con las salidas de sus modelos.
3. Revisar las variables de seguridad de la sección 4.4.
4. Registrar el commit, las versiones de dependencias y la procedencia y licencia de los datos usados.
5. Actualizar este manual y el manual de usuario si cambian rutas, umbrales o la interfaz.

## 10. Consideraciones legales y de gobernanza

Esta sección es una identificación técnica preliminar de asuntos que el código y la documentación no resuelven por sí solos. No es un concepto jurídico ni una certificación de cumplimiento. Antes de un despliegue público o de su uso con estudiantes se recomienda revisión por asesoría jurídica y por el responsable de protección de datos (en Colombia, Ley 1581 de 2012).

**Tabla 10.** *Asuntos de gobernanza pendientes.*

| Prioridad | Asunto observado | Acción recomendada |
|---|---|---|
| Alta | La interfaz envía imágenes de la cámara al servidor y no muestra aviso de privacidad, responsable ni canal para ejercer derechos. | Publicar aviso y política de tratamiento; evaluar jurídicamente si imágenes y landmarks son datos biométricos sensibles. |
| Alta | No se documenta la conservación ni el borrado de imágenes y registros en el hosting, monitoreo o respaldos. | Mapear proveedores, fijar retención y borrado y minimizar registros. |
| Alta | Se descargan videos de WLASL y Hugging Face sin inventario de licencias. | Registrar fuente, versión, licencia y usos permitidos de cada dataset. |
| Media | La interfaz dice «traductor», pero cubre letras ASL y diez señas experimentales. | Describirla como reconocedor experimental y publicar sus límites. |
| Media | Falta una ficha del modelo con evaluación por signante y usos no permitidos. | Publicar ficha de modelo antes de ampliar el uso. |
| Alta si hay menores | No hay controles para uso con menores. | Revisar autorizaciones y salvaguardas antes de uso educativo. |

## 11. Referencias

- Repositorio del proyecto: https://github.com/beyner62838/se-as-al-el-aire

- Dataset estático ASL Alphabet: https://www.kaggle.com/datasets/grassknoted/asl-alphabet

- MediaPipe Hand Landmarker: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker

- Dataset dinámico en Hugging Face: https://huggingface.co/datasets/ZahidYasinMittha/American-Sign-Language-Dataset

- Documentación de Django 4.1: https://docs.djangoproject.com/en/4.1/

- Ley 1581 de 2012: https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=49981

- Manual de usuario de Señas Al Aire y carta de uso de IA (carpeta docs/ del repositorio).
