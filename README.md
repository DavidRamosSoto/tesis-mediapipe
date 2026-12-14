# Analisis de pose humana con MediaPipe

Proyecto de tesis para procesar videos localmente con MediaPipe Pose. Detecta
landmarks corporales, analiza el angulo configurado para el ejercicio seleccionado,
genera un video anotado y exporta coordenadas y mediciones.

## Requisitos

- Windows
- Python 3.11 de 64 bits
- Git

Usa Python 3.11 para instalar las versiones fijadas en `requirements.txt`.

Las dependencias de ejecucion estan fijadas en `requirements.txt`:

- MediaPipe para deteccion de pose.
- OpenCV y NumPy para video y procesamiento numerico.
- openpyxl para exportar las mediciones a Excel.
- PySide6, incluido QtCharts, para la interfaz y la grafica.

El modelo de pose viene con MediaPipe; no hay que descargarlo por separado.

## Instalacion

Clona el repositorio y entra en su carpeta:

```powershell
git clone https://github.com/DavidRamosSoto/tesis-mediapipe.git
cd tesis-mediapipe
```

Crea un entorno virtual e instala las dependencias:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Uso

El analisis individual y la linea de comandos usan el video local de flexion
de hombro si existe en `Videos Analisis Rom/Videos Analisis Rom/Hombro flexion  R_.MOV`.
En una copia nueva usan `mov.mp4`, incluido para probar **HOMBRO Flexion Derecho**.
Puedes seleccionar otro video desde la interfaz o mediante `--input`.

### Interfaz grafica

Inicia la aplicacion de escritorio:

```powershell
.\.venv\Scripts\python.exe Tesis_gui.py
```

La ventana principal lista los 28 ejercicios ROM. En cada fila puedes marcar
**Incluir** y usar **Cargar** para asociar un video al ejercicio.
Las casillas empiezan desmarcadas y sin videos asignados. Debajo del listado,
**Carpeta de resultados** muestra `results/` por defecto. Si aun no existe,
creala con `New-Item -ItemType Directory -Path .\results` o usa **Examinar...**
para elegir una carpeta existente. **Generar archivo** comprueba que haya ejercicios
marcados con video y una carpeta existente. Luego procesa los videos en segundo
plano y guarda un unico `resumen_ejercicios_<fecha y hora>.xlsx`. No genera CSV,
videos anotados ni libros individuales desde esta ventana.

El Excel contiene:
- **Resumen**: ejercicio, direccion del video, minimo y maximo del angulo
  filtrado por Kalman y estado del ejercicio, con el color de su intervalo.
- **Una hoja por ejercicio**: nombre, video, FPS, referencia inicial, pico del
  cambio/recorrido filtrado y una tabla con tres columnas: fotograma,
  cambio/recorrido registrado y cambio/recorrido Kalman (las dos series de la
  segunda grafica).

El estado se calcula con el maximo cambio/recorrido Kalman de la segunda
grafica, no con la ultima muestra. Se usa la referencia original promediada de
los primeros 40 fotogramas y los siete intervalos `Rojo -3`, `Amarillo -2`,
`Verde -1`, `Verde 0`, `Verde +1`, `Amarillo +2` y `Rojo +3`. En flexion de
hombro se conserva el desplazamiento de las lineas ROM. Los minimos y maximos
del resumen son angulos filtrados, no recorridos; cada hoja identifica el pico
de recorrido utilizado para clasificar el ejercicio. El estado es una
referencia de movimiento, no un diagnostico clinico.

Si un video no puede procesarse o no tiene mediciones validas, se indica el
ejercicio que fallo y no se guarda un Excel parcial. Espera a que termine el
procesamiento antes de cerrar la ventana.

El catalogo y los colores por grupo estan embebidos en el programa; ambas
ventanas los muestran sin depender de un archivo Excel externo. Todos los
ejercicios cuentan con los tres landmarks necesarios para calcular el angulo.
`_Sistema analisis de movimiento.xlsx` se usa solo como referencia local para
actualizar manualmente el catalogo y los siete intervalos angulares de la hoja
`sistema de rom` (columnas M a S). Las pruebas incompletas y los movimientos de
la segunda hoja no forman parte de la aplicacion. El libro no se usa durante la
ejecucion ni se versiona en el repositorio.

#### Analisis individual

Desde la ventana principal, pulsa **Abrir analisis individual**. En la ventana
secundaria, selecciona el ejercicio y el video, y pulsa **Procesar video**.
La casilla **Generar archivos CSV y video anotado** esta desactivada por defecto.
Al activarla aparece el cuadro para elegir la carpeta y se guardan el CSV de
landmarks, el CSV Kalman, el MP4 anotado y el Excel. Sin activarla se muestran
las graficas sin guardar archivos.

La ventana individual permanece disponible mientras MediaPipe trabaja y permite abrir la
carpeta de resultados al finalizar. La opcion **Mostrar video durante el
procesamiento** presenta la vista anotada dentro del cuadro de video de la misma
aplicacion, sin abrir una ventana adicional de OpenCV. Sobre la articulacion
medida se dibujan dos segmentos amarillos que llegan hasta los landmarks, un arco
y el valor angular; la misma marca queda guardada en el video MP4 generado. Un
segundo arco rojo, colocado por fuera del
amarillo, representa el cambio o recorrido angular respecto a la referencia
inicial. El arco rojo sigue la misma direccion del angulo
interno amarillo, incluso cuando el cambio mostrado es negativo.
La orientacion almacenada en los metadatos del video se aplica automaticamente,
por lo que la previsualizacion y el MP4 anotado mantienen la posicion normal del
archivo original.
Antes de procesar, la interfaz reserva un visor con la relacion de aspecto y la
resolucion orientada del video. Se usa la resolucion original cuando cabe o el
mayor tamano proporcional disponible, y el visor no cambia con cada frame.
Cuando MediaPipe obtiene la primera medicion, aparece debajo del video una grafica
de angulo contra frame. La curva se actualiza durante el procesamiento y permanece
visible al finalizar para revisar la evolucion del movimiento. Las lineas
verdes continuas delimitan el rango esperado (`Verde 0`); las discontinuas
amarillas y rojas marcan los demas umbrales de referencia. Todas las lineas ROM
se muestran unicamente en la segunda grafica; la primera conserva solo la curva
del angulo medido.
La segunda grafica usa el promedio de las mediciones validas de los primeros
40 fotogramas. Muestra el cambio firmado en flexion de hombro y el recorrido
absoluto en los demas ejercicios. Para flexion de hombro, se resta la misma
referencia inicial a cada umbral para mostrarlo en la escala del cambio. Las
referencias no modifican las mediciones ni constituyen una clasificacion clinica.

#### Recorrido de rotacion del hombro

En todos los ejercicios, la referencia inicial de la segunda grafica es el
promedio aritmetico de los angulos validos de los fotogramas 1 a 40 (unos
1.33 segundos a 30 fps). Los cuadros sin medicion no aportan ceros ni se
sustituyen por cuadros posteriores. Si el video es mas corto se promedian las
mediciones disponibles; si no hay ninguna en ese intervalo, se indica un error.
Durante los primeros 40 cuadros se actualiza la referencia provisional y la
segunda grafica recalcula sus puntos anteriores. Al terminar ese intervalo se
fija la referencia para el resto del video. El Excel usa el mismo promedio
definitivo; las etiquetas del video usan el promedio provisional mientras
transcurren los primeros cuadros. La primera grafica y los angulos medidos no
cambian.

Para **Rot. Int. HOMBRO Izquierdo**, los umbrales ROM se comparan solo con el
recorrido desde la referencia inicial. El recorrido es la diferencia
absoluta: si el angulo baja de 80 a 15 grados, se muestran 65 grados de
recorrido. Las lineas verdes permanecen en 60 y 70 grados, sin restar el
angulo inicial. Se fija el sentido para que el primer angulo sea positivo
y se conserva el signo al cruzar cero: de 80 a -10 grados se obtienen
90 grados de recorrido, no 70. La primera grafica y Kalman conservan el angulo medido;
la segunda grafica y la etiqueta roja del video muestran el recorrido.
El Excel agrega la columna `Angular Excursion (deg)` para esta prueba.
Se conserva la medicion 2D con los mismos landmarks; no es una medicion
directa del giro axial del hombro.

Para **Rot. Int. HOMBRO Derecho**, el sentido de referencia es el contrario:
el angulo inicial puede ser negativo y avanzar hacia valores positivos. Por
ejemplo, de -80 a 10 grados se registran 90 grados de recorrido. La primera
grafica conserva ambos signos; las referencias de 60 a 70 grados siguen
aplicandose unicamente al recorrido positivo de la segunda grafica. Para
mantener esta convención de signo, utiliza una toma en el mismo sentido de
vista lateral que el video derecho espejado de referencia.

Para **Rot. Ext. HOMBRO Izquierdo**, el angulo orientado conserva la continuidad
al cruzar 180 grados. Inicia la grabacion antes del giro, con el brazo separado
del tronco. El recorrido se calcula desde la referencia inicial: si el
angulo pasa de 100 a 185 grados, se muestran 85 grados de recorrido. Solo la
segunda grafica muestra las referencias ROM, con el intervalo verde fijo en
80 a 90 grados. El video y el Excel tambien incluyen el recorrido, y Kalman
recibe el angulo continuo.

Para **Rot. Ext. HOMBRO Derecho**, se conserva la misma continuidad y el mismo
recorrido desde el inicio, pero con el sentido angular opuesto: en la copia
espejada el angulo puede pasar de -178 a -183 grados. Las referencias de 80 a
90 grados se mantienen positivas en la grafica de recorrido; la primera
grafica, el video, el Excel y Kalman reciben el angulo negativo continuo.

Para **Flexion TRONCO Derecho** y **Flexion TRONCO Izquierdo**, la primera
grafica conserva el angulo medido entre 0 y 180 grados. La segunda grafica
muestra el recorrido absoluto desde la referencia inicial, por lo que
permanece positivo aunque el angulo medido disminuya durante la flexion. Las
lineas de colores y el rango ROM de 90 grados se muestran solo en esa segunda
grafica, con referencias positivas de 70, 80, 90, 100 y 110 grados. El
recorrido tambien se incluye en el video y en la columna
`Angular Excursion (deg)` del Excel.

Para **Extension TRONCO Derecho** y **Extension TRONCO Izquierdo**, la primera
grafica conserva el angulo medido y la segunda presenta el recorrido absoluto
desde la referencia inicial promedio. Las lineas ROM del catalogo embebido aparecen
solo en la segunda grafica: rojo a 10 y 50 grados, amarillo a 20 y 40 grados,
y verde a 30 grados. El video y el Excel tambien incluyen el recorrido.

Para **Lateralizacion TRONCO Derecha** e **Izquierda**, la primera grafica
conserva el angulo medido y la segunda muestra su recorrido absoluto desde la
referencia inicial. Las lineas ROM aparecen unicamente en la segunda
grafica.

**Flexion CADERA Derecha** e **Izquierda** conservan el angulo medido en la
primera grafica. La segunda muestra el recorrido absoluto desde la referencia
inicial y es la unica que incluye las lineas ROM.

**Extension CADERA Derecha** e **Izquierda** conservan el angulo medido en la
primera grafica. La segunda presenta el recorrido absoluto desde la
referencia inicial y es la unica que incluye las lineas ROM.

**Rot. Int.CADERA Derecha** e **Izquierda** conservan el angulo medido en la
primera grafica. La segunda presenta el recorrido absoluto desde la referencia
inicial y es la unica que incluye las lineas ROM.

**Rot. Ext. CADERA Derecha** e **Izquierda** conservan el angulo medido en la
primera grafica. La segunda presenta el recorrido absoluto desde la referencia
inicial y es la unica que incluye las lineas ROM.

**Flexion RODILLA Derecha** e **Izquierda** conservan el angulo medido en la
primera grafica. La segunda muestra el recorrido absoluto desde la referencia
inicial y es la unica que incluye las lineas ROM.

En **Flexion RODILLA Izquierda**, MediaPipe analiza el cuadro girado 90 grados
para mejorar la deteccion en la toma de perfil con la persona acostada. La
cadera (23), la rodilla (25) y el tobillo (27) se miden en las coordenadas
originales; el video anotado mantiene su orientacion.

**Tension QUAD Derecha** e **Izquierda** conservan el angulo medido en la
primera grafica. La segunda muestra el recorrido absoluto desde la referencia
inicial y es la unica que incluye las lineas ROM.

**Dorsiflexion TOBILLO Derecha** e **Izquierda** conservan el angulo medido en
la primera grafica. Solo la segunda muestra el recorrido absoluto y las
lineas ROM.

**Extension TOBILLO Derecha** e **Izquierda** conservan el angulo medido en la
primera grafica. Solo la segunda muestra el recorrido absoluto y las lineas
ROM.

#### Flexion de hombro por encima de 180 grados

**HOMBRO Flexion Derecho** y **HOMBRO Flexion Izquierdo** usan un angulo
orientado entre el segmento hombro-cadera y el segmento hombro-codo de su
lado, calculado sobre las mismas coordenadas 2D de MediaPipe. La elevacion
hacia delante es positiva: puede pasar de 175 a 180 y 185 grados sin plegarse
de vuelta a 175. Los valores ligeramente negativos representan movimiento
hacia atras desde la posicion con el brazo hacia abajo. Las pruebas sin
medicion orientada siguen usando el angulo interno de 0 a 180 grados.

Graba de perfil y manten la cara visible, mirando hacia el frente del cuerpo.
Se fija el sentido con la primera pose de perfil identificable, sin medir los
cuadros anteriores. Si no se puede determinar el sentido, el programa lo
indica en lugar de inventar valores. Evita girar hacia la camara durante la
prueba: es una estimacion 2D, no una medicion clinica ni un calculo 3D.
El mismo angulo se usa en el MP4, la primera grafica, el XLSX y la entrada de Kalman;
los intervalos ROM se conservan.

### Kalman experimental posterior al video

Kalman se aplica automaticamente en la interfaz, sin opcion de desactivarlo.
Durante el procesamiento, la segunda grafica muestra la curva
original sin filtrar. Al terminar, se superpone la curva Kalman en rosa,
con la misma referencia inicial, los mismos ejes y las lineas ROM. Solo hay
dos graficas. Si se activo la generacion de archivos, el CSV
`*_kalman_angles_*.csv` conserva los angulos originales
y filtrados. La primera grafica, las coordenadas, el Excel individual y el MP4
conservan los datos sin filtrar.
Si no hay angulos validos, se notifica el error y se conservan las salidas ya generadas.

El modulo independiente `angle_kalman.py` usa un modelo de angulo y velocidad
angular constante; observa solo el angulo. Calcula el tiempo entre muestras
con sus frames y los FPS del video, sin inventar mediciones en frames faltantes.
Los valores experimentales son varianza de aceleracion 5 000
grados cuadrados/segundo a la cuarta y varianza de medicion 4 grados cuadrados;
se registran en el CSV. Se ajustaron en el video de flexion de hombro derecho
para equilibrar suavizado y seguimiento de la curva original (retraso de un frame).
Antes de corregir, el filtro ignora una medicion que salta mas de 25 grados
respecto a la ultima aceptada (pose mal detectada) y solo predice; si el cambio
persiste mas de 1 segundo, se acepta. Con `Flexion TRONCO Derecho` en
`Flexión de cadera 2.mov` esto elimina los picos falsos de unos 60 grados. El filtro sigue siendo
causal, aunque se ejecuta despues del video: puede retrasar cambios y alterar
extremos en otras tomas. El ajuste no constituye una validacion clinica.

### Linea de comandos

Para procesar el video sin interfaz grafica, ejecuta:

```powershell
.\.venv\Scripts\python.exe Tesis.py
```

Para ver el video durante el procesamiento:

```powershell
.\.venv\Scripts\python.exe Tesis.py --display
```

Tambien puedes indicar otro video y directorio de salida:

```powershell
.\.venv\Scripts\python.exe Tesis.py --input ruta\video.mp4 --output-dir results --exercise "HOMBRO Flexion Derecho"
```

Presiona `q` para detener la visualizacion. El procesamiento genera en `results/`:

- Un CSV con coordenadas normalizadas de los landmarks.
- Un MP4 con el esqueleto dibujado.
- Un Excel con las mediciones por frame y la columna historica `ROM Target` en
  `Movement Angles`; la hoja `ROM Reference` incluye los siete intervalos
  actualizados del ejercicio.

Los tres nombres incluyen la fecha y hora de la ejecucion.

## Estructura

- `Tesis.py`: aplicacion local principal.
- `Tesis_gui.py`: interfaz grafica de escritorio creada con PySide6.
- `angle_kalman.py`: filtro de las mediciones angulares.
- `exercise_report.py`: generacion de los reportes Excel de la interfaz.
- `requirements.txt`: dependencias Python necesarias para ejecutar el proyecto.
- `mov.mp4`: video de ejemplo para probar el programa.
- `Videos Analisis Rom/`: videos locales de referencia; no se versionan.
- `results/`: salidas generadas; no se versionan.

No se versionan `Dataset Raw/`, `Videos Analisis Rom/`, `results/`, entornos
virtuales, caches, archivos del agente ni el Excel usado como referencia. Puedes
seleccionar otro video desde la interfaz o indicarlo mediante `--input`.
Tampoco se versionan la redaccion de la tesis ni la presentacion.