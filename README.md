# Analisis de pose humana con MediaPipe

Proyecto de tesis para procesar videos localmente con MediaPipe Pose. Detecta
landmarks corporales, analiza el angulo configurado para el ejercicio seleccionado,
genera un video anotado y exporta coordenadas y mediciones.

## Requisitos

- Windows
- Python 3.11 de 64 bits
- Git

Python 3.11 es la version recomendada para instalaciones nuevas. El proyecto tambien
se probo correctamente con Python 3.14.6 en el entorno local existente.

Las dependencias de ejecucion estan fijadas en `requirements.txt`:

- MediaPipe para deteccion de pose.
- OpenCV y NumPy para video y procesamiento numerico.
- openpyxl para exportar las mediciones a Excel.
- PySide6, incluido QtCharts, para la interfaz y la grafica.

## Instalacion

Clona el repositorio y entra en su carpeta:

```powershell
git clone <URL_DEL_REPOSITORIO>
cd Tesis
```

Crea y activa un entorno virtual:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Uso

La instalacion local usa por defecto
`Videos Analisis Rom/Videos Analisis Rom/Hombro flexion  R_.MOV`. Este video no
se versiona; se puede seleccionar otro desde la interfaz o mediante `--input`.

### Interfaz grafica

Inicia la aplicacion de escritorio:

```powershell
python Tesis_gui.py
```

Selecciona uno de los ejercicios, el video y la carpeta de resultados, luego
presiona **Procesar video**. Las 44 opciones estan embebidas en el programa y
siempre aparecen sin depender de un archivo Excel externo. El
angulo se calcula con los tres landmarks configurados para la prueba. Si una
opcion no tiene los tres landmarks definidos, la aplicacion
lo muestra pero bloquea el procesamiento para evitar un resultado incorrecto.
`_Sistema analisis de movimiento.xlsx` se usa solo como referencia local para
actualizar manualmente el catalogo: se toman `Prueba` de la hoja `sistema de rom`
y `movimiento` de `sistema de mov. basico`. El libro no forma parte de la
ejecucion ni se versiona en el repositorio.
El selector conserva los colores pastel del Excel para distinguir visualmente
los grupos de ejercicios; la paleta tambien esta embebida en el codigo y el color
de la prueba seleccionada permanece visible al cerrar el desplegable.
La interfaz permanece disponible mientras MediaPipe trabaja y permite abrir la
carpeta de resultados al finalizar. La opcion **Mostrar video durante el
procesamiento** presenta la vista anotada dentro del cuadro de video de la misma
aplicacion, sin abrir una ventana adicional de OpenCV. Sobre la articulacion
medida se dibujan dos segmentos amarillos que llegan hasta los landmarks, un arco
y el valor angular; la misma marca queda guardada en el video MP4 generado. Un
segundo arco rojo, colocado por fuera del
amarillo, representa el cambio angular respecto a la primera medicion valida y
muestra su valor con signo. El arco rojo sigue la misma direccion del angulo
interno amarillo, incluso cuando el cambio mostrado es negativo.
La orientacion almacenada en los metadatos del video se aplica automaticamente,
por lo que la previsualizacion y el MP4 anotado mantienen la posicion normal del
archivo original.
Antes de procesar, la interfaz reserva un visor con la relacion de aspecto y la
resolucion orientada del video. Se usa la resolucion original cuando cabe o el
mayor tamano proporcional disponible, y el visor no cambia con cada frame.
Cuando MediaPipe obtiene la primera medicion, aparece debajo del video una grafica
de angulo contra frame. La curva se actualiza durante el procesamiento y permanece
visible al finalizar para revisar la evolucion del movimiento. El eje angular se
ajusta a los valores medidos para mostrar mejor variaciones pequenas, y la curva
usa marcadores dentro de un visor ampliado.
Una segunda grafica toma la primera medicion valida como referencia y muestra el
cambio angular firmado. Por ejemplo, si el video inicia en 90 grados, ese primer
punto aparece como 0 grados y una medicion posterior de 110 grados aparece como
+20 grados.

### Linea de comandos

Para procesar el video sin interfaz grafica, ejecuta:

```powershell
python Tesis.py
```

Para ver el video durante el procesamiento:

```powershell
python Tesis.py --display
```

Tambien puedes indicar otro video y directorio de salida:

```powershell
python Tesis.py --input ruta\video.mp4 --output-dir results --exercise "Hombro flexion  R"
```

Presiona `q` para detener la visualizacion. El procesamiento genera en `results/`:

- Un CSV con coordenadas normalizadas de los landmarks.
- Un MP4 con el esqueleto dibujado.
- Un Excel con el ejercicio, angulo medido y ROM objetivo por frame detectado.

Los tres nombres incluyen la fecha y hora de la ejecucion.

## Estructura

- `Tesis.py`: aplicacion local principal.
- `Tesis_gui.py`: interfaz grafica de escritorio creada con PySide6.
- `chapters/chapter02.tex`: capitulo modular de metodologia para incluir desde
  el documento principal de Overleaf con `\include{chapters/chapter02}`.
- `requirements.txt`: dependencias Python necesarias para ejecutar el proyecto.
- `Videos Analisis Rom/`: videos locales de referencia; no se versionan.
- `results/`: salidas generadas; no se versionan.

No se versionan `Dataset Raw/`, `Videos Analisis Rom/`, `results/`, entornos
virtuales, caches, archivos del agente ni el Excel usado como referencia. Puedes
seleccionar otro video desde la interfaz o indicarlo mediante `--input`.

### Capitulo de metodologia en Overleaf

El preambulo del documento principal debe cargar `amsmath`, `booktabs`,
`enumitem` y `siunitx`. Dentro de `document`, incluye el capitulo con:

```tex
\include{chapters/chapter02}
```