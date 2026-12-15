Aplicación Android de detección de objetos en tiempo real. Usa la cámara trasera, ejecuta un modelo TensorFlow Lite en el dispositivo y muestra las etiquetas, la confianza y los recuadros de los objetos detectados.

## Funciones
- Vista previa y análisis de cámara con CameraX.
- Inferencia local con TensorFlow Lite y el modelo `efficientdet_trimmed_float32.tflite`.
- Recuadros y etiquetas superpuestos en la vista de cámara.
- Aviso con vibración y sonido al detectar objetos, con un intervalo para evitar avisos repetidos.
- Contador de detecciones en pantalla.

El detector usa un umbral mínimo de confianza de 0.6. Las clases configuradas en el código son: Trabajo-terminal, Backpack, Bed, Book, Bottle, Chair, Cup, Desk, Keyboard, Laptop, Mouse, Pen, person, thermo flask y tv.

## Requisitos
- Android Studio con soporte para proyectos Android Gradle.
- JDK 11.
- Android SDK 36.
- Dispositivo Android con cámara y Android 7.0 (API 24) o posterior. La app solicita permiso para usar la cámara.

## Instrucciones
Abre el proyecto en Android Studio, sincroniza Gradle y ejecútalo en un dispositivo. Al iniciar, concede el permiso de cámara para activar la vista previa y el análisis.

## Modelos
Los modelos TensorFlow Lite y `labels.txt` están en `src/main/assets/`. El detector actualmente carga `efficientdet_trimmed_float32.tflite`; para cambiar el modelo, actualiza `MODEL_NAME` y comprueba que las formas de entrada y salida, el preprocesamiento y el orden de las clases coincidan con el nuevo modelo.

## Tecnologías

- Kotlin
- AndroidX y Material Components
- CameraX
- TensorFlow Lite 2.16.1
