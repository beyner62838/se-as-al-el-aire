# Manual de usuario – Señas Al Aire

**Versión 2.0** · 17 de diciembre de 2026 · Autores: Breyner José Pertuz Castro, Ing. José Miguel Llanos Mosquera · Ingeniería de Sistemas, Facultad de Ingeniería, CORHUILA

> Versión en Markdown del manual. La versión con formato institucional está en [manual_usuario_senas_al_aire.docx](manual_usuario_senas_al_aire.docx).

## Tabla de contenido

- [1. Descripción de la aplicación](#1-descripción-de-la-aplicación)
- [2. Requisitos y acceso](#2-requisitos-y-acceso)
  - [2.1. Requisitos](#21-requisitos)
  - [2.2. Acceso a la aplicación](#22-acceso-a-la-aplicación)
- [3. Conocer la pantalla](#3-conocer-la-pantalla)
  - [3.1. Encabezado e indicadores de estado](#31-encabezado-e-indicadores-de-estado)
  - [3.2. Área de cámara y controles](#32-área-de-cámara-y-controles)
  - [3.3. Panel de resultados](#33-panel-de-resultados)
- [4. Uso de la aplicación paso a paso](#4-uso-de-la-aplicación-paso-a-paso)
  - [4.1. Iniciar el reconocimiento](#41-iniciar-el-reconocimiento)
  - [4.2. Reconocer una letra](#42-reconocer-una-letra)
  - [4.3. Formar y corregir una palabra](#43-formar-y-corregir-una-palabra)
  - [4.4. Ajustar la sensibilidad](#44-ajustar-la-sensibilidad)
  - [4.5. Escuchar la palabra](#45-escuchar-la-palabra)
  - [4.6. Captura manual](#46-captura-manual)
  - [4.7. Señas dinámicas (experimental)](#47-señas-dinámicas-experimental)
  - [4.8. Terminar](#48-terminar)
- [5. Interpretar los resultados](#5-interpretar-los-resultados)
  - [5.1. Mensajes de estado](#51-mensajes-de-estado)
  - [5.2. Cómo leer la confianza](#52-cómo-leer-la-confianza)
  - [5.3. Límites del reconocimiento](#53-límites-del-reconocimiento)
- [6. Solución de problemas](#6-solución-de-problemas)
- [7. Privacidad y uso responsable](#7-privacidad-y-uso-responsable)
- [8. Preguntas frecuentes](#8-preguntas-frecuentes)
- [9. Créditos y soporte](#9-créditos-y-soporte)
- [10. Consideraciones finales](#10-consideraciones-finales)

## Introducción

Las lenguas de señas son la forma natural de comunicación de muchas personas sordas, pero la mayoría de las personas oyentes no las conocen. La visión por computador y el aprendizaje automático permiten explorar herramientas que reconozcan algunos de sus elementos a partir de la cámara de un computador.

**Señas Al Aire** es una aplicación web que reconoce posturas estáticas del alfabeto manual de la Lengua de Señas Americana (ASL) con la cámara del dispositivo. A medida que la persona forma letras con la mano, la aplicación las muestra en pantalla, construye una palabra y la pronuncia en voz alta con la voz del navegador. Además, incluye una función experimental para reconocer diez señas dinámicas.

Este manual orienta a las personas usuarias en el acceso y uso de la aplicación: cómo abrirla, dar permiso a la cámara, reconocer letras, formar y corregir palabras, ajustar la sensibilidad, interpretar los resultados y resolver los problemas más comunes. No requiere conocimientos de programación. Las capturas de pantalla se tomaron de la aplicación en funcionamiento el 17 de diciembre de 2026.

> [!WARNING]
> **Antes de empezar, ten en cuenta:** Señas Al Aire es una demostración experimental. Reconoce el alfabeto ASL (no la Lengua de Señas Colombiana), puede equivocarse y no reemplaza a una persona intérprete. No la uses para decisiones médicas, legales, educativas o de emergencia.

## 1. Descripción de la aplicación

La aplicación analiza la imagen de la cámara, localiza la mano, identifica la letra que se está formando y la agrega a una palabra. Sus principales funciones son:

- **Reconocimiento en tiempo real:** analiza la imagen de la cámara cada 0,6 a 1 segundo, según la sensibilidad elegida.
- **Construcción de palabras:** las letras reconocidas de forma estable se agregan a la palabra en pantalla.
- **Voz:** el navegador pronuncia la palabra en español cuando haces una pausa.
- **Gestos especiales:** la seña space agrega un espacio y la seña del borra la última letra.
- **Sensibilidad ajustable:** tres niveles (Precisa, Normal y Rápida) para equilibrar rapidez y exactitud.
- **Señas dinámicas (experimental):** intenta reconocer diez señas con movimiento: hello, thank_you, sorry, help, please, yes, no, water, good y bad.

**Figura 1.** *Pantalla principal de Señas Al Aire reconociendo la letra V.*

<p align="center"><img src="img/demo_reconocimiento.png" alt="Pantalla principal de Señas Al Aire reconociendo la letra V." width="608"></p>

*Fuente: Autores (captura de la aplicación; imagen de entrada: muestra pública de MediaPipe, con el rostro difuminado).*

El reconocimiento combina dos técnicas: un detector de manos (MediaPipe) que ubica 21 puntos de los dedos y la palma, y dos modelos de inteligencia artificial que analizan esos puntos y la imagen de la mano. El resultado final indica la letra más probable y una confianza entre 0 y 1.

## 2. Requisitos y acceso

### 2.1. Requisitos

- Computador o portátil con cámara web (integrada o externa).
- Navegador actualizado: Google Chrome, Microsoft Edge o Mozilla Firefox.
- Conexión a Internet si usas la versión publicada.
- Altavoces o audífonos para escuchar la voz.
- Un lugar con buena iluminación y un fondo sencillo.

### 2.2. Acceso a la aplicación

Abre en el navegador la dirección que te entregue el responsable del servicio. El repositorio configura https://se-as-al-aire-1.onrender.com como dirección pública; su disponibilidad puede cambiar y, al ser un servicio gratuito, la primera carga tras un periodo de inactividad puede tardar uno o dos minutos.

La cámara solo funciona en direcciones seguras (que empiezan por https://) o en la dirección local http://127.0.0.1:8000/ si la aplicación se ejecuta en tu propio computador. Para instalarla localmente sigue la sección 4 del Manual Técnico; en resumen:

```
git clone https://github.com/beyner62838/se-as-al-el-aire.git
cd se-as-al-el-aire
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # en Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

## 3. Conocer la pantalla

### 3.1. Encabezado e indicadores de estado

En la parte superior aparecen unos indicadores que informan si los modelos están listos para usarse:

**Figura 2.** *Encabezado con los indicadores de estado de los modelos.*

<p align="center"><img src="img/indicadores.png" alt="Encabezado con los indicadores de estado de los modelos." width="722"></p>

*Fuente: Autores (captura de la aplicación ejecutada localmente).*

**Tabla 1.** *Indicadores de estado.*

| Indicador | Significado |
|---|---|
| Modo despliegue | La aplicación está en modo solo reconocimiento (sin entrenamiento). Es lo normal. |
| CNN lista / pendiente | Estado del modelo que analiza la imagen de la mano. |
| Landmarks listos / pendientes | Estado del modelo que analiza los puntos de la mano. |
| Híbrido listo / sin entrenar | Si está listo, el reconocimiento de letras funciona. |
| 0 clases / 0 imágenes | Información del conjunto de entrenamiento. En modo despliegue siempre muestra 0; no es un error. |

### 3.2. Área de cámara y controles

**Figura 3.** *Botones de control y barra de sensibilidad.*

<p align="center"><img src="img/controles.png" alt="Botones de control y barra de sensibilidad." width="722"></p>

*Fuente: Autores (captura de la aplicación ejecutada localmente).*

**Tabla 2.** *Controles de la interfaz.*

| Control | Para qué sirve |
|---|---|
| Recuadro punteado | Zona donde debes colocar la mano. Solo se analiza lo que está dentro. |
| Abrir cámara | Pide permiso, enciende la cámara e inicia el reconocimiento automático. |
| Detener cámara | Apaga la cámara y detiene el reconocimiento. La palabra sigue en pantalla. |
| Captura manual | Analiza una imagen adicional en ese momento. Requiere la cámara abierta. |
| Borrar palabra | Limpia la palabra y los resultados mostrados. |
| Sensibilidad | Barra con tres posiciones: Precisa, Normal y Rápida (sección 4.4). |

### 3.3. Panel de resultados

**Tabla 3.** *Campos del panel de resultados.*

| Campo | Qué muestra |
|---|---|
| Letra | La última letra reconocida (o BORRAR, ESPACIO, SIN MANO). |
| Seña dinámica | Resultado de la función experimental de señas con movimiento. |
| Palabra | Las letras aceptadas hasta el momento. |
| Confianza | Qué tan seguro está el modelo, de 0 a 1. |
| Mano | Detectada o No detectada. |
| Estado | Lo que está haciendo la aplicación (ver Tabla 5). |

## 4. Uso de la aplicación paso a paso

**Figura 4.** *Resumen del uso de la aplicación.*

<p align="center"><img src="img/uso_paso_a_paso.png" alt="Resumen del uso de la aplicación." width="760"></p>

*Fuente: Autores.*

### 4.1. Iniciar el reconocimiento

1. Abre la dirección de la aplicación y espera a que la página cargue por completo.
2. Verifica que el indicador **Híbrido listo** aparezca en verde.
3. Pulsa **Abrir cámara**.
4. Cuando el navegador lo pida, selecciona **Permitir** para usar la cámara.
5. Coloca la mano dentro del recuadro punteado, a unos 40–60 cm de la cámara, con la palma bien iluminada.
6. El campo Estado cambiará a «Reconocimiento automático activo». No necesitas pulsar ningún otro botón.

### 4.2. Reconocer una letra

Forma la letra con la mano y mantenla quieta. La aplicación necesita ver la misma letra varias veces seguidas antes de aceptarla; mientras tanto el Estado muestra «Confirmando seña: 1/2». Cuando la acepta, la letra aparece en Palabra y, si mantienes la seña, el Estado muestra «Cambia de seña o baja la mano para repetir la letra» (Figura 1).

> [!NOTE]
> **Importante:** cada letra se agrega una sola vez aunque mantengas la seña. Si necesitas la misma letra dos veces seguidas (por ejemplo, «LL»), baja la mano un instante o sácala del recuadro y vuelve a hacer la seña.

### 4.3. Formar y corregir una palabra

- Forma cada letra, espera a que se acepte y cambia claramente de postura para la siguiente.
- Para escribir dos letras iguales seguidas (por ejemplo, «LL»), baja la mano un instante entre una y otra.
- Haz la seña **del** para borrar la última letra. El Estado mostrará «Borrando último carácter».
- Haz la seña **space** para agregar un espacio; la aplicación pronuncia de inmediato la palabra terminada.
- Pulsa **Borrar palabra** para empezar de nuevo.

### 4.4. Ajustar la sensibilidad

Mueve la barra Sensibilidad para elegir entre tres niveles. Si cambias el nivel con la cámara abierta, el reconocimiento se reinicia con el nuevo ritmo.

**Tabla 4.** *Niveles de sensibilidad.*

| Nivel | Confianza mínima | Análisis cada | Confirmaciones | Cuándo usarlo |
|---|---|---|---|---|
| Precisa | 0.82 | 1,0 s | 3 | Cuando aparecen letras que no hiciste. |
| Normal | 0.72 | 0,82 s | 2 | Uso general (valor inicial). |
| Rápida | 0.60 | 0,62 s | 1 | Para practicar con señas ya dominadas; comete más errores. |

### 4.5. Escuchar la palabra

Cuando dejas de agregar letras durante unos **3,2 segundos**, el navegador pronuncia la palabra en español. También se pronuncia al hacer la seña space o al pulsar Detener cámara. Si no escuchas nada, revisa el volumen y la sección 6.

### 4.6. Captura manual

Con la cámara abierta, pulsa **Captura manual** para analizar la imagen en ese instante. Se aplican las mismas reglas de confianza y confirmación, por lo que una sola captura no siempre agrega la letra. En el uso normal no es necesario.

### 4.7. Señas dinámicas (experimental)

Si el modelo dinámico está disponible, la aplicación guarda los puntos de la mano mientras te mueves y analiza ventanas de 32 imágenes. El resultado aparece en «Seña dinámica» solo cuando supera una confianza de 0.75 y se repite de forma estable; en otro caso muestra «Analizando...» o «Sin suficiente confianza». Las señas posibles son hello, thank_you, sorry, help, please, yes, no, water, good y bad. Esta función es experimental y su resultado no debe tomarse como traducción.

### 4.8. Terminar

Pulsa **Detener cámara**: la cámara se apaga, el Estado muestra «Reconocimiento detenido» y la palabra permanece en pantalla. Pulsa **Borrar palabra** para limpiarla. Para retirar el permiso de la cámara, usa la configuración de permisos del sitio en el navegador.

## 5. Interpretar los resultados

### 5.1. Mensajes de estado

**Tabla 5.** *Mensajes del campo Estado.*

| Mensaje | Qué significa y qué hacer |
|---|---|
| Reconocimiento automático activo | La cámara está encendida y analizando. |
| Mano no detectada en el recuadro | No se ve una mano. Céntrala dentro del recuadro y mejora la luz. |
| Buscando una seña estable | Se ve la mano, pero la confianza es baja. Mantén la seña quieta y clara. |
| Confirmando seña: 1/2 | La letra se está confirmando. Mantén la postura un momento más. |
| Letra aceptada: V | La letra se agregó a la palabra. Cambia a la siguiente letra. |
| Cambia de seña o baja la mano para repetir la letra | La letra ya se agregó. Pasa a la siguiente o baja la mano para repetirla. |
| Esperando una seña nueva | Se está evitando repetir la misma letra muy rápido. |
| Palabra limpiada | Se pulsó Borrar palabra. |
| Espacio detectado y palabra pronunciada | Se agregó un espacio y se leyó la palabra. |
| Borrando último carácter | Se reconoció la seña del. |
| Reconocimiento detenido | La cámara se apagó. |

**Figura 5.** *Aplicación con la cámara activa y sin mano en el recuadro.*

<p align="center"><img src="img/demo_sin_mano.png" alt="Aplicación con la cámara activa y sin mano en el recuadro." width="471"></p>

*Fuente: Autores (captura de la aplicación ejecutada localmente).*

### 5.2. Cómo leer la confianza

- La confianza indica qué tan seguro está el modelo, no si acertó. En las pruebas, un dedo índice apuntando hacia arriba, que no es una letra del alfabeto, se reconoció como «Z» con confianza 0.78.
- Por debajo del mínimo del nivel elegido, la letra no se agrega aunque aparezca en pantalla.
- Confirma siempre la palabra final con la persona que está señando.

### 5.3. Límites del reconocimiento

- Puede fallar con poca luz, fondos con muchos objetos, mano parcialmente fuera del recuadro, movimiento rápido o mano izquierda.
- Las letras ASL J y Z llevan movimiento; el sistema las evalúa como una imagen fija y puede confundirlas.
- El alfabeto manual no incluye la gramática ni las expresiones faciales de una lengua de señas.

## 6. Solución de problemas

**Tabla 6.** *Problemas frecuentes y soluciones.*

| Problema | Qué probar |
|---|---|
| El navegador no pide la cámara o aparece «No se pudo acceder a la cámara» | Revisa los permisos del sitio (icono del candado), cierra otras aplicaciones que usen la cámara (Zoom, Teams) y verifica que la dirección use https:// o sea localhost. |
| La cámara se ve negra | Recarga la página, elige otra cámara en la configuración del navegador y comprueba que no tenga tapa. |
| Mano: No detectada | Centra la mano en el recuadro, acércala o aléjala y aumenta la iluminación frontal. |
| La letra cambia todo el tiempo | Usa el nivel Precisa, mantén la mano quieta y usa un fondo liso. |
| No se agrega ninguna letra | Espera las confirmaciones, prueba el nivel Normal y verifica que la confianza supere el mínimo (Tabla 4). |
| No puedo escribir dos letras iguales seguidas | Baja la mano o sácala del recuadro un instante entre las dos letras. |
| No se escucha la palabra | Sube el volumen, verifica que el navegador tenga una voz en español y haz clic en la página antes de empezar (algunos navegadores lo exigen). |
| La página tarda mucho en abrir | El servicio gratuito puede estar «despertando». Espera uno o dos minutos y recarga. |
| Aparece un error de solicitud | Recarga la página. Si el error continúa, informa al responsable del servicio indicando la hora y el mensaje, sin enviar imágenes privadas. |
| El panel muestra «Híbrido sin entrenar» | Los modelos no están disponibles en esa instalación. Contacta al responsable. |

## 7. Privacidad y uso responsable

La cámara solo se enciende cuando pulsas Abrir cámara. Mientras está activa, la aplicación envía periódicamente la imagen del recuadro al servidor para analizarla. El código no guarda esas imágenes de forma explícita, pero el proveedor de alojamiento o sus registros técnicos pueden tener reglas de conservación propias que esta interfaz no explica.

- No muestres documentos, pantallas ni a otras personas en la cámara sin su autorización.
- Pulsa Detener cámara cuando termines.
- Borrar palabra solo limpia la pantalla; no es una solicitud de borrado de datos.
- Antes de usar la aplicación con estudiantes o menores, consulta el aviso de privacidad y los términos del operador. En la versión revisada no se encontró un aviso con responsable, finalidades y canal de contacto (Ley 1581 de 2012).

## 8. Preguntas frecuentes

**¿Sirve para la Lengua de Señas Colombiana (LSC)?**

No. Está entrenada con el alfabeto ASL. Algunas letras coinciden visualmente, pero son lenguas distintas.

**¿Puedo usarla en el celular?**

La interfaz funciona en navegadores móviles con cámara, pero fue diseñada y probada en computador.

**¿Necesito crear una cuenta?**

No. La aplicación no tiene registro ni inicio de sesión.

**¿Por qué la voz habla en español si las señas son ASL?**

La voz solo lee las letras escritas con pronunciación en español; no traduce entre idiomas.

**¿La aplicación aprende de mí?**

No. Los modelos ya están entrenados y no se modifican con tu uso.

## 9. Créditos y soporte

**Tabla 7.** *Créditos.*

| Rol | Nombre |
|---|---|
| Autor | Breyner José Pertuz Castro |
| Docente | Ing. José Miguel Llanos Mosquera |
| Programa | Ingeniería de Sistemas, Facultad de Ingeniería, CORHUILA |
| Correo de soporte | (pendiente de completar por el equipo) |

**Documentos relacionados:** Manual Técnico de Señas Al Aire, carta de uso de IA y repositorio https://github.com/beyner62838/se-as-al-el-aire.

## 10. Consideraciones finales

Señas Al Aire muestra cómo la visión por computador puede apoyar el aprendizaje y la práctica del alfabeto manual ASL de forma accesible desde un navegador. Su valor está en la exploración y la práctica: los resultados deben verificarse con personas usuarias de la lengua de señas y no sustituyen la interpretación profesional. Las mejoras futuras previstas incluyen ampliar el vocabulario dinámico, evaluar los modelos con más signantes y publicar un aviso de privacidad.
