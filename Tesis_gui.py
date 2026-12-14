"""Interfaz grafica local para el analisis de pose humana."""

from __future__ import annotations

import csv
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PySide6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis
from PySide6.QtCore import QObject, QPointF, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QImage,
    QPainter,
    QPixmap,
    QResizeEvent,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from angle_kalman import (
    DEFAULT_ACCELERATION_VARIANCE,
    DEFAULT_MEASUREMENT_VARIANCE,
    filter_angles,
)
from Tesis import (
    DEFAULT_RESULTS_DIR,
    DEFAULT_VIDEO,
    EXERCISE_CONFIGS,
    EXERCISE_OPTION_COLORS,
    INITIAL_ANGLE_FRAMES,
    ExerciseConfig,
    RomReference,
    angle_change,
    initial_reference_angle,
    process_video,
    get_exercise_config,
)
from exercise_report import ExerciseResult, export_exercise_report


ROM_RED = "#AA3439"
ROM_YELLOW = "#9A6800"
ROM_GREEN = "#1C8036"
VIDEO_FILE_FILTER = "Videos (*.mp4 *.avi *.mov *.mkv);;Todos los archivos (*)"


def add_rom_lines(
    chart: QChart, frame_axis: QValueAxis, angle_axis: QValueAxis
) -> list[QLineSeries]:
    lines = []
    for index, color in enumerate(
        (ROM_RED, ROM_YELLOW, ROM_GREEN, ROM_GREEN, ROM_YELLOW, ROM_RED)
    ):
        line = QLineSeries()
        pen = line.pen()
        pen.setColor(QColor(color))
        if index in (2, 3):
            pen.setWidthF(2.5)
        else:
            pen.setWidthF(1.5)
            pen.setStyle(Qt.PenStyle.DashLine)
        line.setPen(pen)
        chart.addSeries(line)
        line.attachAxis(frame_axis)
        line.attachAxis(angle_axis)
        lines.append(line)
    return lines


def update_rom_lines(
    lines: list[QLineSeries], reference: RomReference, last_frame: int, offset: float
) -> None:
    for index, (line, angle) in enumerate(zip(lines, reference, strict=True)):
        level = angle - offset
        if line.count() == 0:
            line.append(0, level)
            line.append(last_frame, level)
            line.setVisible(index != 3 or reference.target_min != reference.target_max)
        else:
            line.replace(0, 0, level)
            line.replace(1, last_frame, level)


def rom_reference_text(reference: RomReference, offset: float) -> str:
    red_low, yellow_low, target_min, target_max, yellow_high, red_high = (
        f"{angle - offset:.1f}" if offset else str(angle) for angle in reference
    )
    degree = "&deg;"
    target = (
        f"{target_min}{degree}"
        if target_min == target_max
        else f"{target_min}{degree}&ndash;{target_max}{degree}"
    )
    return (
        f'<b style="color:{ROM_GREEN}">ROM esperado: {target}</b> (verde continuo)'
        f'<br>Limites discontinuos: <span style="color:{ROM_YELLOW}">'
        f'amarillo {yellow_low}{degree} / {yellow_high}{degree}</span>; '
        f'<span style="color:{ROM_RED}">rojo {red_low}{degree} / {red_high}{degree}</span>'
    )


def select_results_directory(parent: QWidget, output_edit: QLineEdit) -> None:
    selected_path = QFileDialog.getExistingDirectory(
        parent,
        "Seleccionar carpeta de resultados",
        output_edit.text(),
    )
    if selected_path:
        output_edit.setText(selected_path)


class ProcessWorker(QObject):
    finished = Signal()
    failed = Signal(str)
    frame_ready = Signal(object)
    measurement_ready = Signal(int, float)
    filtered_ready = Signal(object)

    def __init__(
        self,
        input_path: Path,
        output_dir: Path,
        show_preview: bool,
        exercise_name: str,
        export_files: bool = False,
    ) -> None:
        super().__init__()
        self.input_path = input_path
        self.output_dir = output_dir
        self.show_preview = show_preview
        self.exercise_name = exercise_name
        self.export_files = export_files

    @Slot()
    def run(self) -> None:
        try:
            measurements: list[tuple[int, float]] = []

            def receive_measurement(frame: int, angle: float) -> None:
                self.measurement_ready.emit(frame, angle)
                measurements.append((frame, angle))

            frame_callback = self.frame_ready.emit if self.show_preview else None
            process_video(
                self.input_path,
                self.output_dir,
                display=False,
                frame_callback=frame_callback,
                exercise_name=self.exercise_name,
                measurement_callback=receive_measurement,
                export_files=self.export_files,
            )
            filtered, fps = filter_video_measurements(self.input_path, measurements)
            if self.export_files:
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                path = self.output_dir / (
                    f"{self.input_path.stem}_kalman_angles_{timestamp}.csv"
                )
                with path.open("w", newline="", encoding="utf-8") as destination:
                    writer = csv.writer(destination)
                    writer.writerow(
                        ["Frame", "Measured Angle", "Filtered Angle",
                         "FPS", "Acceleration Variance", "Measurement Variance"]
                    )
                    for original, result in zip(measurements, filtered, strict=True):
                        writer.writerow(
                            [original[0], original[1], result[1], fps,
                             DEFAULT_ACCELERATION_VARIANCE, DEFAULT_MEASUREMENT_VARIANCE]
                        )
            self.filtered_ready.emit(filtered)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            self.failed.emit(str(error))
        else:
            self.finished.emit()


def filter_video_measurements(
    input_path: Path, measurements: list[tuple[int, float]]
) -> tuple[list[tuple[int, float]], float]:
    capture = cv2.VideoCapture(str(input_path))
    try:
        if not capture.isOpened():
            raise RuntimeError("No se pudo leer la frecuencia del video")
        fps = capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()
    filtered = filter_angles(measurements, fps)
    if not filtered:
        raise ValueError("El video se proceso, pero no hay angulos validos para filtrar.")
    return filtered, fps


class ReportWorker(QObject):
    finished = Signal(str)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(
        self, exercises: list[tuple[str, Path]], output_dir: Path
    ) -> None:
        super().__init__()
        self.exercises = exercises
        self.output_dir = output_dir

    @Slot()
    def run(self) -> None:
        current = "Excel"
        try:
            results: list[ExerciseResult] = []
            for index, (name, video) in enumerate(self.exercises, start=1):
                current = name
                self.progress.emit(f"Procesando {index}/{len(self.exercises)}: {name}")
                measurements: list[tuple[int, float]] = []
                process_video(
                    video, self.output_dir, exercise_name=name,
                    measurement_callback=lambda frame, angle: measurements.append((frame, angle)),
                    export_files=False,
                )
                filtered, fps = filter_video_measurements(video, measurements)
                results.append(ExerciseResult(
                    get_exercise_config(name), video, measurements, filtered, fps
                ))
            current = "Excel"
            self.progress.emit("Guardando el Excel...")
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
            path = self.output_dir / f"resumen_ejercicios_{timestamp}.xlsx"
            export_exercise_report(results, path)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            self.failed.emit(f"{current}: {error}")
        else:
            self.finished.emit(str(path))


class MainWindow(QMainWindow):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self._thread: QThread | None = None
        self._worker: ProcessWorker | None = None
        self._current_pixmap: QPixmap | None = None
        self._preview_source_size: tuple[int, int] | None = None
        self._compact_layout: bool | None = None
        self._selected_exercise = ""
        self._rom_reference: RomReference | None = None
        self._rom_from_initial = False
        self._minimum_angle: float | None = None
        self._maximum_angle: float | None = None
        self._initial_angle: float | None = None
        self._initial_angle_frames = INITIAL_ANGLE_FRAMES
        self._initial_measurements: list[tuple[int, float]] = []
        self._minimum_angle_delta: float | None = None
        self._maximum_angle_delta: float | None = None
        self.setWindowTitle("Analisis individual de pose")
        self.setMinimumSize(560, 520)
        self._build_interface()
        apply_window_style(self)
        self.resize(1000, 800)

    def _build_interface(self) -> None:
        content_widget = QWidget()
        content_widget.setObjectName("content")
        self.content_layout = QVBoxLayout(content_widget)
        self.content_layout.setContentsMargins(36, 32, 36, 32)
        self.content_layout.setSpacing(22)

        title = QLabel("Analisis de pose humana")
        title.setObjectName("title")
        title.setWordWrap(True)
        title.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        subtitle = QLabel(
            "Selecciona un video para detectar landmarks y exportar el analisis."
        )
        subtitle.setObjectName("subtitle")
        subtitle.setWordWrap(True)

        form = QGridLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(16)

        self.input_edit = QLineEdit(str(DEFAULT_VIDEO))
        self.input_edit.setPlaceholderText("Selecciona un archivo de video")
        input_button = self._browse_button(
            QStyle.StandardPixmap.SP_DialogOpenButton,
            "Seleccionar video",
            self._select_input,
        )

        self.output_edit = QLineEdit(str(DEFAULT_RESULTS_DIR))
        self.output_edit.setPlaceholderText("Selecciona la carpeta de resultados")
        output_button = self._browse_button(
            QStyle.StandardPixmap.SP_DirOpenIcon,
            "Seleccionar carpeta de resultados",
            self._select_output,
        )

        self.exercise_combo = QComboBox()
        self.exercise_combo.setToolTip("Seleccionar ejercicio para el analisis")
        self.exercise_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.exercise_combo.setMinimumContentsLength(28)
        first_configured_index = -1
        for configuration, option_color in zip(
            EXERCISE_CONFIGS, EXERCISE_OPTION_COLORS, strict=True
        ):
            option_index = self.exercise_combo.count()
            self.exercise_combo.addItem(configuration.name, configuration)
            self.exercise_combo.setItemData(
                option_index,
                QColor(option_color),
                Qt.ItemDataRole.BackgroundRole,
            )
            if (
                first_configured_index < 0
                and configuration.angle_landmarks is not None
            ):
                first_configured_index = self.exercise_combo.count() - 1
        if first_configured_index >= 0:
            self.exercise_combo.setCurrentIndex(first_configured_index)
        self.exercise_combo.currentIndexChanged.connect(
            self._update_exercise_selector_color
        )
        self._update_exercise_selector_color(self.exercise_combo.currentIndex())

        self.export_files_checkbox = QCheckBox("Generar archivos CSV y video anotado")
        self.export_files_checkbox.setChecked(False)
        self.output_label = QLabel("Carpeta para CSV y video")
        self.output_button = output_button

        form.addWidget(QLabel("Ejercicio"), 0, 0, 1, 2)
        form.addWidget(self.exercise_combo, 1, 0, 1, 2)
        form.addWidget(QLabel("Video de entrada"), 2, 0, 1, 2)
        form.addWidget(self.input_edit, 3, 0)
        form.addWidget(input_button, 3, 1)
        form.addWidget(self.export_files_checkbox, 4, 0, 1, 2)
        form.addWidget(self.output_label, 5, 0, 1, 2)
        form.addWidget(self.output_edit, 6, 0)
        form.addWidget(output_button, 6, 1)
        form.setColumnStretch(0, 1)
        self.export_files_checkbox.toggled.connect(self._update_export_controls)
        self._update_export_controls(self.export_files_checkbox.isChecked())

        self.display_checkbox = QCheckBox("Mostrar video en la interfaz")
        self.display_checkbox.setChecked(True)

        self.preview_label = QLabel("Vista previa")
        self.preview_label.setObjectName("preview")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setSizePolicy(
            QSizePolicy.Policy.Fixed,
            QSizePolicy.Policy.Fixed,
        )

        self.angle_series = QLineSeries()
        self.angle_series.setName("Angulo medido")
        angle_pen = self.angle_series.pen()
        angle_pen.setColor(QColor("#26734d"))
        angle_pen.setWidthF(2.5)
        self.angle_series.setPen(angle_pen)
        self.angle_series.setPointsVisible(True)
        self.angle_series.setMarkerSize(3)
        self.angle_chart = QChart()
        self.angle_chart.addSeries(self.angle_series)
        self.angle_chart.setTitle("Angulo vs frame")
        self.angle_chart.setBackgroundVisible(False)
        self.angle_chart.legend().hide()

        self.frame_axis = QValueAxis()
        self.frame_axis.setTitleText("Frame")
        self.frame_axis.setLabelFormat("%d")
        self.frame_axis.setRange(0, 1)
        self.angle_axis = QValueAxis()
        self.angle_axis.setTitleText("Angulo (grados)")
        self.angle_axis.setLabelFormat("%.1f")
        self.angle_axis.setTickCount(6)
        self.angle_axis.setRange(0, 180)
        self.angle_chart.addAxis(self.frame_axis, Qt.AlignmentFlag.AlignBottom)
        self.angle_chart.addAxis(self.angle_axis, Qt.AlignmentFlag.AlignLeft)
        self.angle_series.attachAxis(self.frame_axis)
        self.angle_series.attachAxis(self.angle_axis)
        self.angle_rom_lines = add_rom_lines(
            self.angle_chart, self.frame_axis, self.angle_axis
        )
        self.angle_rom_label = QLabel()
        self.angle_rom_label.setWordWrap(True)
        self.angle_rom_label.setVisible(False)

        self.angle_chart_view = QChartView(self.angle_chart)
        self.angle_chart_view.setObjectName("angleChart")
        self.angle_chart_view.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.angle_chart_view.setMinimumSize(320, 360)
        self.angle_chart_view.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Expanding,
        )
        self.angle_chart_view.setVisible(False)

        self.angle_delta_series = QLineSeries()
        self.angle_delta_series.setName("Original (sin filtro)")
        angle_delta_pen = self.angle_delta_series.pen()
        angle_delta_pen.setColor(QColor("#245c8a"))
        angle_delta_pen.setWidthF(2.5)
        self.angle_delta_series.setPen(angle_delta_pen)
        self.angle_delta_series.setPointsVisible(True)
        self.angle_delta_series.setMarkerSize(3)
        self.angle_delta_chart = QChart()
        self.angle_delta_chart.addSeries(self.angle_delta_series)
        self.angle_delta_chart.setTitle("Cambio angular desde el inicio")
        self.angle_delta_chart.setBackgroundVisible(False)
        self.angle_delta_chart.legend().hide()

        self.angle_delta_frame_axis = QValueAxis()
        self.angle_delta_frame_axis.setTitleText("Frame")
        self.angle_delta_frame_axis.setLabelFormat("%d")
        self.angle_delta_frame_axis.setRange(0, 1)
        self.angle_delta_axis = QValueAxis()
        self.angle_delta_axis.setTitleText("Diferencia (grados)")
        self.angle_delta_axis.setLabelFormat("%+.1f")
        self.angle_delta_axis.setTickCount(6)
        self.angle_delta_axis.setRange(-10, 10)
        self.angle_delta_chart.addAxis(
            self.angle_delta_frame_axis, Qt.AlignmentFlag.AlignBottom
        )
        self.angle_delta_chart.addAxis(
            self.angle_delta_axis, Qt.AlignmentFlag.AlignLeft
        )
        self.angle_delta_series.attachAxis(self.angle_delta_frame_axis)
        self.angle_delta_series.attachAxis(self.angle_delta_axis)
        self.angle_delta_rom_lines = add_rom_lines(
            self.angle_delta_chart, self.angle_delta_frame_axis, self.angle_delta_axis
        )
        self.kalman_filtered_series = QLineSeries()
        self.kalman_filtered_series.setName("Kalman")
        filtered_pen = self.kalman_filtered_series.pen()
        filtered_pen.setColor(QColor("#D9468D"))
        filtered_pen.setStyle(Qt.PenStyle.DashLine)
        filtered_pen.setWidthF(2.5)
        self.kalman_filtered_series.setPen(filtered_pen)
        self.kalman_filtered_series.setPointsVisible(True)
        self.kalman_filtered_series.setMarkerSize(3)
        self.angle_delta_chart.addSeries(self.kalman_filtered_series)
        self.kalman_filtered_series.attachAxis(self.angle_delta_frame_axis)
        self.kalman_filtered_series.attachAxis(self.angle_delta_axis)
        self.kalman_filtered_series.hide()

        self.angle_delta_rom_label = QLabel()
        self.angle_delta_rom_label.setWordWrap(True)
        self.angle_delta_rom_label.setVisible(False)

        self.angle_delta_chart_view = QChartView(self.angle_delta_chart)
        self.angle_delta_chart_view.setObjectName("angleChart")
        self.angle_delta_chart_view.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.angle_delta_chart_view.setMinimumSize(320, 360)
        self.angle_delta_chart_view.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Expanding,
        )
        self.angle_delta_chart_view.setVisible(False)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)

        self.status_label = QLabel("Listo para procesar")
        self.status_label.setObjectName("status")
        self.status_label.setWordWrap(True)

        self.actions_layout = QGridLayout()
        self.actions_layout.setHorizontalSpacing(12)
        self.actions_layout.setVerticalSpacing(8)
        self.open_results_button = QPushButton("Abrir resultados")
        self.open_results_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon)
        )
        self.open_results_button.clicked.connect(self._open_results)

        self.process_button = QPushButton("Procesar video")
        self.process_button.setObjectName("primaryButton")
        self.process_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
        )
        self.process_button.clicked.connect(self._start_processing)

        self.content_layout.addWidget(title)
        self.content_layout.addWidget(subtitle)
        self.content_layout.addSpacing(6)
        self.content_layout.addLayout(form)
        self.content_layout.addWidget(self.display_checkbox)
        self.content_layout.addWidget(
            self.preview_label,
            0,
            Qt.AlignmentFlag.AlignHCenter,
        )
        self.content_layout.addWidget(self.angle_rom_label)
        self.content_layout.addWidget(self.angle_chart_view, 1)
        self.content_layout.addWidget(self.angle_delta_rom_label)
        self.content_layout.addWidget(self.angle_delta_chart_view, 1)
        self.content_layout.addWidget(self.progress)
        self.content_layout.addWidget(self.status_label)
        self.content_layout.addLayout(self.actions_layout)

        self.scroll_area = QScrollArea()
        self.scroll_area.setObjectName("contentScroll")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.scroll_area.setWidget(content_widget)

        self.scroll_indicator = QPushButton("Ver mas contenido")
        self.scroll_indicator.setObjectName("scrollIndicator")
        self.scroll_indicator.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_ArrowDown)
        )
        self.scroll_indicator.setToolTip("Desplazar hacia el contenido oculto")
        self.scroll_indicator.clicked.connect(self._scroll_to_hidden_content)
        self.scroll_indicator.setVisible(False)

        root_widget = QWidget()
        root_layout = QVBoxLayout(root_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(self.scroll_area, 1)
        root_layout.addWidget(self.scroll_indicator)
        self.setCentralWidget(root_widget)

        vertical_scrollbar = self.scroll_area.verticalScrollBar()
        vertical_scrollbar.rangeChanged.connect(self._scroll_range_changed)
        vertical_scrollbar.valueChanged.connect(self._scroll_value_changed)
        self._set_preview_source_size(DEFAULT_VIDEO)
        self._update_responsive_layout()

    def _browse_button(
        self,
        icon: QStyle.StandardPixmap,
        tooltip: str,
        callback: object,
    ) -> QToolButton:
        button = QToolButton()
        button.setIcon(self.style().standardIcon(icon))
        button.setToolTip(tooltip)
        button.setFixedSize(40, 36)
        button.clicked.connect(callback)  # type: ignore[arg-type]
        return button

    @Slot(int)
    def _update_exercise_selector_color(self, index: int) -> None:
        color = self.exercise_combo.itemData(index, Qt.ItemDataRole.BackgroundRole)
        if not isinstance(color, QColor):
            return
        color_name = color.name()
        self.exercise_combo.setStyleSheet(
            f"QComboBox {{ background-color: {color_name}; }}"
            f"QComboBox:disabled {{ background-color: {color_name}; }}"
        )

    @Slot()
    def _select_input(self) -> None:
        selected_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar video",
            self.input_edit.text(),
            VIDEO_FILE_FILTER,
        )
        if selected_path:
            self.input_edit.setText(selected_path)
            self._set_preview_source_size(Path(selected_path))

    @Slot()
    def _select_output(self) -> None:
        select_results_directory(self, self.output_edit)

    @Slot()
    def _start_processing(self) -> None:
        input_path = Path(self.input_edit.text().strip()).expanduser()
        output_text = self.output_edit.text().strip()
        export_files = self.export_files_checkbox.isChecked()
        output_dir = (
            Path(output_text).expanduser()
            if output_text
            else DEFAULT_RESULTS_DIR
        )

        if not input_path.is_file():
            QMessageBox.warning(self, "Video no encontrado", "Selecciona un video valido.")
            return
        if export_files and not output_text:
            QMessageBox.warning(
                self, "Carpeta no valida", "Selecciona una carpeta de resultados."
            )
            return

        exercise_configuration = self.exercise_combo.currentData()
        if not isinstance(exercise_configuration, ExerciseConfig):
            QMessageBox.warning(
                self,
                "Ejercicio no disponible",
                "No se pudo cargar la configuracion del ejercicio.",
            )
            return
        if exercise_configuration.angle_landmarks is None:
            QMessageBox.warning(
                self,
                "Configuracion pendiente",
                f"El ejercicio '{exercise_configuration.name}' no tiene valores "
                "numericos completos en las columnas J, K y L.",
            )
            return

        self._set_preview_source_size(input_path)
        self._set_processing_state(True)
        self._selected_exercise = exercise_configuration.name
        self._rom_reference = exercise_configuration.rom_reference
        self._rom_from_initial = exercise_configuration.rom_from_initial
        self._initial_angle_frames = exercise_configuration.initial_angle_frames
        self.status_label.setText(
            f"Procesando {input_path.name}: {self._selected_exercise}..."
        )
        self._current_pixmap = None
        self.preview_label.clear()
        self.preview_label.setText("Preparando vista previa...")
        self.angle_series.clear()
        self.frame_axis.setRange(0, 1)
        self.angle_axis.setRange(0, 180)
        self._minimum_angle = None
        self._maximum_angle = None
        self.angle_delta_series.clear()
        self.angle_delta_frame_axis.setRange(0, 1)
        self.angle_delta_axis.setRange(0 if self._rom_from_initial else -10, 10)
        self.angle_delta_axis.setTitleText(
            "Recorrido (grados)" if self._rom_from_initial else "Diferencia (grados)"
        )
        self.angle_delta_axis.setLabelFormat("%.1f" if self._rom_from_initial else "%+.1f")
        self._initial_angle = None
        self._minimum_angle_delta = None
        self._maximum_angle_delta = None
        self.angle_chart.setTitle(f"{self._selected_exercise}: angulo vs frame")
        self.angle_delta_chart.setTitle(
            f"{self._selected_exercise}: cambio angular desde el inicio"
        )
        for line in (*self.angle_rom_lines, *self.angle_delta_rom_lines):
            line.clear()
        self.angle_rom_label.setVisible(False)
        self.angle_delta_rom_label.setVisible(False)
        self.angle_chart_view.setVisible(False)
        self.angle_delta_chart_view.setVisible(False)
        self.angle_delta_chart.legend().hide()
        self.kalman_filtered_series.hide()
        self.kalman_filtered_series.clear()

        self._thread = QThread(self)
        self._worker = ProcessWorker(
            input_path,
            output_dir,
            self.display_checkbox.isChecked(),
            self._selected_exercise,
            export_files,
        )
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._processing_succeeded)
        self._worker.failed.connect(self._processing_failed)
        self._worker.frame_ready.connect(self._update_preview)
        self._worker.measurement_ready.connect(self._update_angle_chart)
        self._worker.filtered_ready.connect(self._apply_filtered_angles)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread_finished)
        self._thread.start()

    @Slot()
    def _processing_succeeded(self) -> None:
        self._set_processing_state(False)
        self.status_label.setText("Procesamiento completado. Los archivos estan listos.")
        generated = (
            "Se generaron los CSV, el video anotado y el archivo Excel."
            if self.export_files_checkbox.isChecked()
            else "No se generaron archivos."
        )
        QMessageBox.information(
            self,
            "Proceso completado",
            f"Ejercicio: {self._selected_exercise}\n\n"
            f"{generated}"
            "\nSe superpuso la curva Kalman en la segunda grafica.",
        )

    @Slot(bool)
    def _update_export_controls(self, enabled: bool) -> None:
        self.output_label.setVisible(enabled)
        self.output_edit.setVisible(enabled)
        self.output_button.setVisible(enabled)

    @Slot(object)
    def _apply_filtered_angles(self, filtered: list[tuple[int, float]]) -> None:
        initial_angle = self._initial_angle
        minimum = self._minimum_angle_delta
        maximum = self._maximum_angle_delta
        assert initial_angle is not None and minimum is not None and maximum is not None
        points = [
            QPointF(
                frame, angle_change(angle, initial_angle, absolute=self._rom_from_initial)
            )
            for frame, angle in filtered
        ]
        self.kalman_filtered_series.replace(points)
        self._minimum_angle_delta = min(minimum, min(point.y() for point in points))
        self._maximum_angle_delta = max(maximum, max(point.y() for point in points))
        self._update_angle_delta_axis_range()
        self.kalman_filtered_series.show()
        legend = self.angle_delta_chart.legend()
        legend.show()
        for line in self.angle_delta_rom_lines:
            for marker in legend.markers(line):
                marker.setVisible(False)

    @Slot(str)
    def _processing_failed(self, message: str) -> None:
        self._set_processing_state(False)
        self.status_label.setText("No se pudo completar el procesamiento.")
        QMessageBox.critical(self, "Error de procesamiento", message)

    @Slot()
    def _thread_finished(self) -> None:
        if self._thread is not None:
            self._thread.deleteLater()
        self._thread = None
        self._worker = None

    def _set_processing_state(self, processing: bool) -> None:
        self.input_edit.setEnabled(not processing)
        self.output_edit.setEnabled(not processing)
        self.output_button.setEnabled(not processing)
        self.export_files_checkbox.setEnabled(not processing)
        self.exercise_combo.setEnabled(not processing)
        self.display_checkbox.setEnabled(not processing)
        self.process_button.setEnabled(not processing)
        self.open_results_button.setEnabled(not processing)
        self.progress.setRange(0, 0 if processing else 1)
        if not processing:
            self.progress.setValue(1)

    @Slot(object)
    def _update_preview(self, frame: NDArray[np.uint8]) -> None:
        height, width, channels = frame.shape
        bytes_per_line = channels * width
        image = QImage(
            frame.data,
            width,
            height,
            bytes_per_line,
            QImage.Format.Format_BGR888,
        ).copy()
        self._current_pixmap = QPixmap.fromImage(image)
        self._show_current_pixmap()

    def _show_current_pixmap(self) -> None:
        if self._current_pixmap is None:
            return
        scaled_pixmap = self._current_pixmap.scaled(
            self.preview_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_label.setPixmap(scaled_pixmap)

    def _set_preview_source_size(self, video_path: Path) -> None:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            self._preview_source_size = None
            self.preview_label.setFixedSize(320, 180)
            return
        try:
            capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            capture.release()
        if width <= 0 or height <= 0:
            self._preview_source_size = None
            self.preview_label.setFixedSize(320, 180)
            return
        self._preview_source_size = (width, height)
        self._update_preview_geometry()

    def _update_preview_geometry(self) -> None:
        if self._preview_source_size is None or not hasattr(self, "scroll_area"):
            return
        source_width, source_height = self._preview_source_size
        margins = self.content_layout.contentsMargins()
        viewport_size = self.scroll_area.viewport().size()
        available_width = max(
            1,
            viewport_size.width() - margins.left() - margins.right(),
        )
        available_height = max(1, viewport_size.height())
        scale = min(
            1.0,
            available_width / source_width,
            available_height / source_height,
        )
        target_width = max(1, round(source_width * scale))
        target_height = max(1, round(source_height * scale))
        self.preview_label.setFixedSize(target_width, target_height)
        self._show_current_pixmap()

    @Slot(int, float)
    def _update_angle_chart(self, frame: int, angle: float) -> None:
        last_frame = max(1, frame)
        self.angle_series.append(frame, angle)
        self.frame_axis.setRange(0, last_frame)
        self._minimum_angle = (
            angle if self._minimum_angle is None else min(self._minimum_angle, angle)
        )
        self._maximum_angle = (
            angle if self._maximum_angle is None else max(self._maximum_angle, angle)
        )
        self._update_angle_axis_range()
        if self._initial_angle is None:
            self._initial_measurements = []
        baseline_changed = False
        if frame <= self._initial_angle_frames or self._initial_angle is None:
            self._initial_measurements.append((frame, angle))
            baseline = initial_reference_angle(
                self._initial_measurements,
                self._initial_angle_frames,
            )
            baseline_changed = baseline != self._initial_angle
            self._initial_angle = baseline
        initial_angle = self._initial_angle
        assert initial_angle is not None
        rom_offset = 0.0 if self._rom_from_initial else initial_angle
        reference = self._rom_reference
        if baseline_changed:
            quantity = "recorrido" if self._rom_from_initial else "cambio"
            self.angle_delta_chart.setTitle(
                f"{self._selected_exercise}: {quantity} desde {initial_angle:.1f} grados"
            )
            if reference is not None:
                self.angle_delta_rom_label.setText(rom_reference_text(reference, rom_offset))
                self.angle_delta_rom_label.show()
        angle_delta = angle_change(angle, initial_angle, absolute=self._rom_from_initial)
        if baseline_changed and len(self._initial_measurements) > 1:
            # The warm-up baseline moved: recompute the few points already plotted.
            self.angle_delta_series.clear()
            self._minimum_angle_delta = None
            self._maximum_angle_delta = None
            for warmup_frame, warmup_angle in self._initial_measurements[:-1]:
                warmup_delta = angle_change(
                    warmup_angle, initial_angle, absolute=self._rom_from_initial
                )
                self.angle_delta_series.append(warmup_frame, warmup_delta)
                self._minimum_angle_delta = (
                    warmup_delta
                    if self._minimum_angle_delta is None
                    else min(self._minimum_angle_delta, warmup_delta)
                )
                self._maximum_angle_delta = (
                    warmup_delta
                    if self._maximum_angle_delta is None
                    else max(self._maximum_angle_delta, warmup_delta)
                )
        self.angle_delta_series.append(frame, angle_delta)
        self.angle_delta_frame_axis.setRange(0, last_frame)
        if reference is not None:
            update_rom_lines(self.angle_delta_rom_lines, reference, last_frame, rom_offset)
        self._minimum_angle_delta = (
            angle_delta
            if self._minimum_angle_delta is None
            else min(self._minimum_angle_delta, angle_delta)
        )
        self._maximum_angle_delta = (
            angle_delta
            if self._maximum_angle_delta is None
            else max(self._maximum_angle_delta, angle_delta)
        )
        self._update_angle_delta_axis_range()
        if not self.angle_chart_view.isVisible():
            self.angle_chart_view.setVisible(True)
            self.angle_delta_chart_view.setVisible(True)

    def _update_angle_axis_range(self) -> None:
        if self._minimum_angle is None or self._maximum_angle is None:
            return

        angle_span = self._maximum_angle - self._minimum_angle
        padding = max(2.0, angle_span * 0.1)
        if self._rom_from_initial:
            self.angle_axis.setRange(
                min(0.0, self._minimum_angle - padding),
                max(0.0, self._maximum_angle + padding),
            )
            return
        lower_bound = max(0.0, self._minimum_angle - padding)
        upper_bound = min(180.0, self._maximum_angle + padding)
        minimum_visible_span = 20.0
        if upper_bound - lower_bound < minimum_visible_span:
            center = (self._minimum_angle + self._maximum_angle) / 2
            lower_bound = max(0.0, center - minimum_visible_span / 2)
            upper_bound = min(180.0, center + minimum_visible_span / 2)
            if lower_bound == 0.0:
                upper_bound = minimum_visible_span
            elif upper_bound == 180.0:
                lower_bound = 180.0 - minimum_visible_span
        self.angle_axis.setRange(lower_bound, upper_bound)

    def _update_angle_delta_axis_range(self) -> None:
        if (
            self._minimum_angle_delta is None
            or self._maximum_angle_delta is None
        ):
            return

        data_lower = min(0.0, self._minimum_angle_delta)
        data_upper = max(0.0, self._maximum_angle_delta)
        reference = self._rom_reference
        initial_angle = self._initial_angle
        if reference is not None and initial_angle is not None:
            offset = 0.0 if self._rom_from_initial else initial_angle
            data_lower = min(data_lower, reference.red_low - offset)
            data_upper = max(data_upper, reference.red_high - offset)
        data_span = data_upper - data_lower
        if data_span < 20.0:
            center = (data_lower + data_upper) / 2
            lower_bound = center - 10.0
            upper_bound = center + 10.0
        else:
            padding = max(2.0, data_span * 0.1)
            lower_bound = data_lower - padding
            upper_bound = data_upper + padding
        self.angle_delta_axis.setRange(
            0.0 if self._rom_from_initial else lower_bound, upper_bound
        )

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._update_responsive_layout()
        QTimer.singleShot(0, self._update_preview_geometry)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self._update_preview_geometry)

    def _update_responsive_layout(self) -> None:
        if not hasattr(self, "content_layout"):
            return

        compact = self.width() < 760
        if compact:
            self.content_layout.setContentsMargins(12, 14, 12, 14)
            self.content_layout.setSpacing(10)
        else:
            self.content_layout.setContentsMargins(36, 32, 36, 32)
            self.content_layout.setSpacing(22)

        if compact == self._compact_layout:
            return

        self.actions_layout.removeWidget(self.open_results_button)
        self.actions_layout.removeWidget(self.process_button)
        if compact:
            self.actions_layout.setColumnStretch(1, 0)
            self.actions_layout.addWidget(self.process_button, 0, 0, 1, 3)
            self.actions_layout.addWidget(self.open_results_button, 1, 0, 1, 3)
        else:
            self.actions_layout.addWidget(self.open_results_button, 0, 0)
            self.actions_layout.setColumnStretch(1, 1)
            self.actions_layout.addWidget(self.process_button, 0, 2)
        self._compact_layout = compact

    @Slot(int, int)
    def _scroll_range_changed(self, minimum: int, maximum: int) -> None:
        self.scroll_indicator.setVisible(maximum > minimum)
        self._update_scroll_indicator()

    @Slot(int)
    def _scroll_value_changed(self, _value: int) -> None:
        self._update_scroll_indicator()

    def _update_scroll_indicator(self) -> None:
        scrollbar = self.scroll_area.verticalScrollBar()
        at_bottom = scrollbar.value() >= scrollbar.maximum()
        if at_bottom:
            text = "Ver contenido anterior"
            icon = QStyle.StandardPixmap.SP_ArrowUp
        else:
            text = "Ver mas contenido"
            icon = QStyle.StandardPixmap.SP_ArrowDown
        self.scroll_indicator.setText(text)
        self.scroll_indicator.setIcon(self.style().standardIcon(icon))

    @Slot()
    def _scroll_to_hidden_content(self) -> None:
        scrollbar = self.scroll_area.verticalScrollBar()
        if scrollbar.value() >= scrollbar.maximum():
            scrollbar.setValue(scrollbar.minimum())
        else:
            scrollbar.setValue(scrollbar.maximum())

    @Slot()
    def _open_results(self) -> None:
        output_dir = Path(self.output_edit.text().strip()).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        os.startfile(output_dir.resolve())

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._thread is not None and self._thread.isRunning():
            QMessageBox.information(
                self,
                "Procesamiento en curso",
                "Espera a que termine el procesamiento antes de cerrar la aplicacion.",
            )
            event.ignore()
            return
        event.accept()


class ExerciseListWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self._individual_window: MainWindow | None = None
        self._report_thread: QThread | None = None
        self._report_worker: ReportWorker | None = None
        self.exercise_rows: dict[str, tuple[QCheckBox, QLineEdit]] = {}
        self.setWindowTitle("Analisis de pose humana - Ejercicios")
        self.setMinimumSize(680, 480)
        self._build_interface()
        apply_window_style(self)
        self.resize(1000, 760)

    def _build_interface(self) -> None:
        content = QWidget()
        content.setObjectName("content")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(16)
        self.setCentralWidget(content)

        title = QLabel("Ejercicios de analisis ROM")
        title.setObjectName("title")
        title.setWordWrap(True)
        subtitle = QLabel(
            "Marca los ejercicios que quieras incluir y asigna un video a cada uno."
        )
        subtitle.setObjectName("subtitle")
        subtitle.setWordWrap(True)
        self.individual_button = QPushButton("Abrir analisis individual")
        self.individual_button.clicked.connect(self._open_individual)

        header = QGridLayout()
        header.addWidget(title, 0, 0)
        header.addWidget(self.individual_button, 0, 1)
        header.addWidget(subtitle, 1, 0, 1, 2)
        header.setColumnStretch(0, 1)
        layout.addLayout(header)

        exercises = QWidget()
        self.exercises_widget = exercises
        exercises.setObjectName("content")
        rows = QGridLayout(exercises)
        rows.setContentsMargins(0, 0, 12, 0)
        rows.setHorizontalSpacing(12)
        rows.setVerticalSpacing(8)
        rows.setColumnStretch(1, 1)
        rows.setColumnStretch(2, 1)
        rows.addWidget(QLabel("Incluir"), 0, 0)
        rows.addWidget(QLabel("Ejercicio"), 0, 1)
        video_header = QLabel("Video asociado")
        video_header.setWordWrap(True)
        rows.addWidget(video_header, 0, 2)
        for row, (configuration, color) in enumerate(
            zip(EXERCISE_CONFIGS, EXERCISE_OPTION_COLORS, strict=True), start=1
        ):
            name = configuration.name
            include = QCheckBox()
            include.setAccessibleName(f"Incluir {name}")

            exercise = QLabel(name)
            exercise.setWordWrap(True)
            exercise.setStyleSheet(
                f"background: {color}; border-radius: 6px; padding: 8px;"
            )

            video = QLineEdit()
            video.setAccessibleName(f"Video asociado a {name}")
            video.setReadOnly(True)
            video.setPlaceholderText("Sin video asignado")
            self.exercise_rows[name] = (include, video)

            browse = QPushButton("Cargar")
            browse.setAccessibleName(f"Seleccionar video para {name}")
            browse.clicked.connect(
                lambda _checked=False, exercise_name=name: self._select_video(exercise_name)
            )

            rows.addWidget(include, row, 0, Qt.AlignmentFlag.AlignHCenter)
            rows.addWidget(exercise, row, 1)
            rows.addWidget(video, row, 2)
            rows.addWidget(browse, row, 3)

        scroll_area = QScrollArea()
        scroll_area.setObjectName("contentScroll")
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(exercises)
        layout.addWidget(scroll_area, 1)

        self.status_label = QLabel("Listo para generar el Excel")
        self.status_label.setObjectName("status")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.output_edit = QLineEdit(str(DEFAULT_RESULTS_DIR))
        self.output_edit.setPlaceholderText("Selecciona la carpeta de resultados")
        output_label = QLabel("Carpeta de resultados")
        output_label.setBuddy(self.output_edit)
        self.output_button = QPushButton("Examinar...")
        self.output_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon)
        )
        self.output_button.clicked.connect(self._select_output)

        output = QGridLayout()
        output.setHorizontalSpacing(12)
        output.setColumnStretch(0, 1)
        output.addWidget(output_label, 0, 0, 1, 2)
        output.addWidget(self.output_edit, 1, 0)
        output.addWidget(self.output_button, 1, 1)
        layout.addLayout(output)

        self.generate_button = QPushButton("Generar archivo")
        self.generate_button.setObjectName("primaryButton")
        self.generate_button.setToolTip(
            "Procesar los ejercicios seleccionados y guardar un Excel"
        )
        self.generate_button.clicked.connect(self._check_generation_inputs)
        layout.addWidget(self.generate_button, alignment=Qt.AlignmentFlag.AlignRight)

    @Slot()
    def _check_generation_inputs(self) -> None:
        if self._report_thread is not None:
            return
        messages: list[str] = []
        output_path = self.output_edit.text().strip()
        if not output_path:
            messages.append("Selecciona una carpeta de resultados.")
        else:
            try:
                is_directory = Path(output_path).expanduser().is_dir()
            except (OSError, RuntimeError) as error:
                messages.append(f"No se pudo comprobar la carpeta de resultados: {error}")
            else:
                if not is_directory:
                    messages.append("La ruta de resultados no existe o no es una carpeta.")

        missing_videos = [
            name
            for name, (include, video) in self.exercise_rows.items()
            if include.isChecked() and not video.text().strip()
        ]
        if missing_videos:
            exercises = "\n".join(f"- {name}" for name in missing_videos)
            messages.append(
                f"Carga un video para estos ejercicios seleccionados:\n\n{exercises}"
            )
        selected: list[tuple[str, Path]] = []
        try:
            selected = [
                (name, Path(video.text().strip()).expanduser().resolve())
                for name, (include, video) in self.exercise_rows.items()
                if include.isChecked() and video.text().strip()
            ]
        except (OSError, RuntimeError, ValueError) as error:
            messages.append(f"No se pudieron comprobar las rutas de video: {error}")
        if not any(include.isChecked() for include, _ in self.exercise_rows.values()):
            messages.append("Selecciona al menos un ejercicio.")
        if messages:
            QMessageBox.warning(
                self,
                "Datos faltantes",
                "\n\n".join(messages),
            )
            return
        self._start_report(selected, Path(output_path).expanduser().resolve())

    def _start_report(self, exercises: list[tuple[str, Path]], output_dir: Path) -> None:
        self._set_report_running(True)
        self.status_label.setText("Preparando el analisis...")
        self._report_thread = QThread(self)
        self._report_worker = ReportWorker(exercises, output_dir)
        self._report_worker.moveToThread(self._report_thread)
        self._report_thread.started.connect(self._report_worker.run)
        self._report_worker.progress.connect(self.status_label.setText)
        self._report_worker.finished.connect(self._report_succeeded)
        self._report_worker.failed.connect(self._report_failed)
        self._report_worker.finished.connect(self._report_thread.quit)
        self._report_worker.failed.connect(self._report_thread.quit)
        self._report_thread.finished.connect(self._report_worker.deleteLater)
        self._report_thread.finished.connect(self._report_thread_finished)
        self._report_thread.start()

    def _set_report_running(self, running: bool) -> None:
        for widget in (
            self.exercises_widget, self.output_edit, self.output_button,
            self.generate_button, self.individual_button,
        ):
            widget.setEnabled(not running)

    @Slot(str)
    def _report_succeeded(self, path: str) -> None:
        self.status_label.setText(f"Excel generado: {path}")
        QMessageBox.information(self, "Excel generado", f"Se guardo el archivo:\n{path}")

    @Slot(str)
    def _report_failed(self, message: str) -> None:
        self.status_label.setText("No se pudo generar el Excel.")
        QMessageBox.critical(self, "Error al generar el Excel", message)

    @Slot()
    def _report_thread_finished(self) -> None:
        if self._report_thread is not None:
            self._report_thread.deleteLater()
        self._report_thread = None
        self._report_worker = None
        self._set_report_running(False)

    @Slot()
    def _select_output(self) -> None:
        select_results_directory(self, self.output_edit)

    def _select_video(self, exercise_name: str) -> None:
        _, video = self.exercise_rows[exercise_name]
        selected_path, _ = QFileDialog.getOpenFileName(
            self,
            f"Seleccionar video: {exercise_name}",
            video.text() or str(DEFAULT_VIDEO.parent),
            VIDEO_FILE_FILTER,
        )
        if selected_path:
            video.setText(selected_path)
            video.setToolTip(selected_path)

    @Slot()
    def _open_individual(self) -> None:
        if self._individual_window is None:
            self._individual_window = MainWindow(self)
        window = self._individual_window
        if window.isMinimized():
            window.showNormal()
        else:
            window.show()
        window.raise_()
        window.activateWindow()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._report_thread is not None:
            QMessageBox.information(
                self, "Procesamiento en curso",
                "Espera a que termine la generacion del Excel antes de cerrar.",
            )
            event.ignore()
            return
        if self._individual_window is not None and not self._individual_window.close():
            event.ignore()
            return
        super().closeEvent(event)


def apply_window_style(window: QMainWindow) -> None:
    window.setStyleSheet(
        """
        QMainWindow { background: #f4f6f3; }
        QScrollArea#contentScroll { border: 0; background: #f4f6f3; }
        QScrollBar:vertical {
            background: #dce2de;
            width: 14px;
            margin: 2px;
        }
        QScrollBar::handle:vertical {
            background: #26734d;
            border-radius: 5px;
            min-height: 36px;
        }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
            height: 0;
        }
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
            background: transparent;
        }
        QWidget#content { background: #f4f6f3; }
        QWidget { color: #202722; font-family: "Aptos"; font-size: 14px; }
        QMessageBox { background-color: #ffffff; }
        QMessageBox QLabel, QMessageBox QPushButton { color: #000000; }
        QLabel#title { font-size: 28px; font-weight: 700; color: #173b2c; }
        QLabel#subtitle { color: #58655d; font-size: 15px; }
        QLabel#status { color: #425149; }
        QLabel#preview {
            background: #141915;
            border: 1px solid #354239;
            border-radius: 6px;
            color: #aeb9b1;
        }
        QChartView#angleChart {
            background: #ffffff;
            border: 1px solid #b9c3bc;
            border-radius: 6px;
        }
        QLineEdit {
            background: #ffffff;
            border: 1px solid #b9c3bc;
            border-radius: 6px;
            padding: 8px 10px;
            selection-background-color: #26734d;
        }
        QComboBox {
            background: #ffffff;
            border: 1px solid #b9c3bc;
            border-radius: 6px;
            padding: 8px 10px;
        }
        QComboBox:focus { border: 2px solid #26734d; padding: 7px 9px; }
        QComboBox:disabled { color: #87928a; background: #e3e7e4; }
        QLineEdit:focus { border: 2px solid #26734d; padding: 7px 9px; }
        QToolButton, QPushButton {
            background: #ffffff;
            border: 1px solid #aeb9b1;
            border-radius: 6px;
            padding: 8px 14px;
        }
        QToolButton:hover, QPushButton:hover { background: #e7ece8; }
        QPushButton#primaryButton {
            background: #26734d;
            border-color: #26734d;
            color: #ffffff;
            font-weight: 600;
            padding: 9px 18px;
        }
        QPushButton#primaryButton:hover { background: #1f6040; }
        QPushButton#scrollIndicator {
            background: #e7ece8;
            border: 0;
            border-top: 1px solid #aeb9b1;
            border-radius: 0;
            color: #173b2c;
            font-weight: 600;
            padding: 7px 12px;
        }
        QPushButton#scrollIndicator:hover { background: #dce5df; }
        QPushButton:disabled { color: #87928a; background: #e3e7e4; }
        QProgressBar {
            background: #dce2de;
            border: 0;
            border-radius: 4px;
            min-height: 8px;
            max-height: 8px;
        }
        QProgressBar::chunk { background: #d9882b; border-radius: 4px; }
        """
    )


def main() -> None:
    application = QApplication(sys.argv)
    application.setApplicationName("Analisis de pose humana")
    window = ExerciseListWindow()
    window.show()
    raise SystemExit(application.exec())


if __name__ == "__main__":
    main()