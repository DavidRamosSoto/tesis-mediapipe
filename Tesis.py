"""Procesa un video local con MediaPipe Pose y exporta sus resultados."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import NamedTuple, cast

import cv2
import mediapipe.python.solutions.drawing_utils as drawing_utils
import mediapipe.python.solutions.pose as pose_module
import numpy as np
from numpy.typing import NDArray
from openpyxl import Workbook


PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_ROM_VIDEO = (
    PROJECT_ROOT
    / "Videos Analisis Rom"
    / "Videos Analisis Rom"
    / "Hombro flexion  R_.MOV"
)
DEFAULT_VIDEO = LOCAL_ROM_VIDEO if LOCAL_ROM_VIDEO.is_file() else PROJECT_ROOT / "mov.mp4"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_EXERCISE = "HOMBRO Flexion Derecho"
LANDMARK_NAMES = [landmark.name.lower() for landmark in pose_module.PoseLandmark]


@dataclass
class Point:
    x: float
    y: float
    visibility: float = 1.0


@dataclass
class Body:
    frame: int
    points: list[Point] = field(default_factory=list)

    def get_angle(
        self,
        point1: int,
        vertex: int,
        point3: int,
        *,
        flexion_direction: int | None = None,
        signed_direction: int | None = None,
    ) -> float:
        if min(point1, vertex, point3) < 0 or max(point1, vertex, point3) >= len(self.points):
            raise ValueError("Indice de landmark fuera de rango")

        first = self.points[point1]
        center = self.points[vertex]
        third = self.points[point3]
        vector1 = (first.x - center.x, first.y - center.y)
        vector2 = (third.x - center.x, third.y - center.y)
        magnitude1 = math.hypot(*vector1)
        magnitude2 = math.hypot(*vector2)

        if magnitude1 == 0 or magnitude2 == 0:
            raise ValueError("No se puede calcular un angulo con un vector de longitud cero")

        dot = vector1[0] * vector2[0] + vector1[1] * vector2[1]
        if flexion_direction is not None or signed_direction is not None:
            determinant = vector1[0] * vector2[1] - vector1[1] * vector2[0]
            direction = flexion_direction if flexion_direction is not None else signed_direction
            if direction is None:
                raise ValueError("Falta el sentido de medicion angular")
            angle = math.degrees(math.atan2(direction * determinant, dot))
            if signed_direction is not None:
                return angle
            # Move the branch cut away from arm-down (0) and overhead (180).
            return angle + 360.0 if angle < -90.0 else angle

        cosine = dot / (magnitude1 * magnitude2)
        return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))

    def get_flexion_direction(self, previous: int, vertex: int) -> int | None:
        trunk = self.points[previous]
        shoulder = self.points[vertex]
        nose = self.points[pose_module.PoseLandmark.NOSE]
        ears = (
            self.points[pose_module.PoseLandmark.LEFT_EAR],
            self.points[pose_module.PoseLandmark.RIGHT_EAR],
        )
        if nose.visibility < 0.5 or max(ear.visibility for ear in ears) < 0.5:
            return None

        trunk_x, trunk_y = trunk.x - shoulder.x, trunk.y - shoulder.y
        # The nose must project beyond both ears, at least 2% of trunk length.
        margin = 0.02 * (trunk_x * trunk_x + trunk_y * trunk_y)
        offsets = [
            trunk_x * (nose.y - ear.y) - trunk_y * (nose.x - ear.x) for ear in ears
        ]
        if min(offsets) > margin:
            return 1
        if max(offsets) < -margin:
            return -1
        return None


@dataclass
class ProcessingPhaseTimings:
    preparation_seconds: float = 0.0
    mediapipe_seconds: float = 0.0
    analysis_seconds: float = 0.0
    visualization_seconds: float = 0.0
    export_seconds: float = 0.0
    overhead_seconds: float = 0.0
    total_seconds: float = 0.0

    def finish(self, started_at: float) -> None:
        self.total_seconds = perf_counter() - started_at
        measured_seconds = (
            self.preparation_seconds
            + self.mediapipe_seconds
            + self.analysis_seconds
            + self.visualization_seconds
            + self.export_seconds
        )
        self.overhead_seconds = max(0.0, self.total_seconds - measured_seconds)


def draw_angle_indicator(
    frame: NDArray[np.uint8],
    body: Body,
    landmarks: tuple[int, int, int],
    angle: float,
    angle_delta: float,
    *,
    reflex_direction: int | None = None,
    absolute_change: bool = False,
) -> None:
    previous, vertex, following = landmarks
    height, width = frame.shape[:2]

    def to_pixel(point: Point) -> tuple[int, int]:
        return (
            int(round(point.x * (width - 1))),
            int(round(point.y * (height - 1))),
        )

    first_pixel = to_pixel(body.points[previous])
    vertex_pixel = to_pixel(body.points[vertex])
    third_pixel = to_pixel(body.points[following])
    first_direction = math.atan2(
        first_pixel[1] - vertex_pixel[1],
        first_pixel[0] - vertex_pixel[0],
    )
    third_direction = math.atan2(
        third_pixel[1] - vertex_pixel[1],
        third_pixel[0] - vertex_pixel[0],
    )
    if reflex_direction is not None:
        center = body.points[vertex]

        def screen_direction(index: int) -> float:
            point = body.points[index]
            return math.atan2(
                (point.y - center.y) * (height - 1),
                (point.x - center.x) * (width - 1),
            )

        first_direction = screen_direction(previous)
        third_direction = screen_direction(following)
    sweep = (third_direction - first_direction + math.pi) % (2 * math.pi) - math.pi
    if reflex_direction is not None:
        magnitude = math.tau - abs(sweep) if abs(angle) % 360.0 > 180.0 else abs(sweep)
        sweep = math.copysign(magnitude, angle) * reflex_direction
    radius = max(24, min(48, int(min(width, height) * 0.055)))

    def radial_point(direction: float, distance: int) -> tuple[int, int]:
        return (
            int(round(vertex_pixel[0] + math.cos(direction) * distance)),
            int(round(vertex_pixel[1] + math.sin(direction) * distance)),
        )

    indicator_color = (0, 215, 255)
    cv2.line(
        frame,
        vertex_pixel,
        first_pixel,
        indicator_color,
        3,
        cv2.LINE_AA,
    )
    cv2.line(
        frame,
        vertex_pixel,
        third_pixel,
        indicator_color,
        3,
        cv2.LINE_AA,
    )
    arc_points = np.array(
        [
            radial_point(first_direction + sweep * step / 24, radius)
            for step in range(25)
        ],
        dtype=np.int32,
    )
    cv2.polylines(frame, [arc_points], False, indicator_color, 3, cv2.LINE_AA)
    cv2.circle(frame, vertex_pixel, 5, indicator_color, -1, cv2.LINE_AA)

    middle_direction = first_direction + sweep / 2
    text_anchor = radial_point(middle_direction, radius + 24)
    label = f"{angle:.1f} deg"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(
        label, font, font_scale, thickness
    )
    text_x = min(max(4, text_anchor[0] - text_width // 2), width - text_width - 4)
    text_y = min(max(text_height + 4, text_anchor[1]), height - baseline - 4)
    label_rectangle = (
        text_x - 3,
        text_y - text_height - 3,
        text_x + text_width + 3,
        text_y + baseline + 3,
    )
    cv2.rectangle(
        frame,
        label_rectangle[:2],
        label_rectangle[2:],
        (20, 20, 20),
        -1,
    )
    cv2.putText(
        frame,
        label,
        (text_x, text_y),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )

    delta_color = (0, 0, 255)
    delta_radius = radius + 18
    delta_sweep = math.copysign(math.radians(abs(angle_delta)), sweep)
    delta_steps = max(2, int(abs(angle_delta) / 4) + 1)
    delta_arc_points = np.array(
        [
            radial_point(
                first_direction + delta_sweep * step / delta_steps,
                delta_radius,
            )
            for step in range(delta_steps + 1)
        ],
        dtype=np.int32,
    )
    cv2.polylines(frame, [delta_arc_points], False, delta_color, 3, cv2.LINE_AA)
    cv2.circle(frame, tuple(delta_arc_points[0]), 3, delta_color, -1, cv2.LINE_AA)
    cv2.circle(frame, tuple(delta_arc_points[-1]), 3, delta_color, -1, cv2.LINE_AA)

    delta_middle_direction = first_direction + delta_sweep / 2
    delta_text_anchor = radial_point(delta_middle_direction, delta_radius + 38)
    delta_label = (
        f"Recorrido {angle_delta:.1f} deg"
        if absolute_change
        else f"Delta {angle_delta:+.1f} deg"
    )
    (delta_text_width, delta_text_height), delta_baseline = cv2.getTextSize(
        delta_label, font, font_scale, thickness
    )
    delta_text_x = min(
        max(4, delta_text_anchor[0] - delta_text_width // 2),
        width - delta_text_width - 4,
    )
    delta_text_y = min(
        max(delta_text_height + 4, delta_text_anchor[1]),
        height - delta_baseline - 4,
    )
    delta_rectangle = (
        delta_text_x - 3,
        delta_text_y - delta_text_height - 3,
        delta_text_x + delta_text_width + 3,
        delta_text_y + delta_baseline + 3,
    )
    rectangles_overlap = not (
        delta_rectangle[2] < label_rectangle[0]
        or delta_rectangle[0] > label_rectangle[2]
        or delta_rectangle[3] < label_rectangle[1]
        or delta_rectangle[1] > label_rectangle[3]
    )
    if rectangles_overlap:
        below_label = label_rectangle[3] + delta_text_height + 8
        above_label = label_rectangle[1] - delta_baseline - 8
        if below_label <= height - delta_baseline - 4:
            delta_text_y = below_label
        else:
            delta_text_y = max(delta_text_height + 4, above_label)
        delta_rectangle = (
            delta_text_x - 3,
            delta_text_y - delta_text_height - 3,
            delta_text_x + delta_text_width + 3,
            delta_text_y + delta_baseline + 3,
        )
    cv2.rectangle(
        frame,
        delta_rectangle[:2],
        delta_rectangle[2:],
        (20, 20, 20),
        -1,
    )
    cv2.putText(
        frame,
        delta_label,
        (delta_text_x, delta_text_y),
        font,
        font_scale,
        delta_color,
        thickness,
        cv2.LINE_AA,
    )


class RomReference(NamedTuple):
    red_low: int
    yellow_low: int
    target_min: int
    target_max: int
    yellow_high: int
    red_high: int

    def intervals(self) -> tuple[str, ...]:
        ge = "\N{GREATER-THAN OR EQUAL TO}"
        return (
            f"<{self.red_low}",
            f"{ge}{self.red_low} a <{self.yellow_low}",
            f"{ge}{self.yellow_low} a <{self.target_min}",
            f"{self.target_min}\N{EN DASH}{self.target_max}",
            f">{self.target_max} a {self.yellow_high}",
            f">{self.yellow_high} a {self.red_high}",
            f">{self.red_high}",
        )


_SHOULDER_FLEXION_ROM = RomReference(150, 160, 170, 180, 190, 200)
_SHOULDER_INTERNAL_ROM = RomReference(40, 50, 60, 70, 80, 90)
_SHOULDER_EXTERNAL_ROM = RomReference(60, 70, 80, 90, 100, 110)
_TRUNK_FLEXION_ROM = RomReference(70, 80, 90, 90, 100, 110)
_TRUNK_30_ROM = RomReference(10, 20, 30, 30, 40, 50)
# Initial reference window shared by all exercises (~1.33 s at 30 fps).
INITIAL_ANGLE_FRAMES = 40
_HIP_FLEXION_ROM = RomReference(105, 115, 125, 130, 140, 150)
_HIP_EXTENSION_ROM = RomReference(0, 5, 10, 20, 25, 30)
_HIP_INTERNAL_ROM = RomReference(20, 30, 40, 50, 60, 70)
_HIP_EXTERNAL_ROM = RomReference(10, 20, 30, 45, 55, 65)
_KNEE_FLEXION_ROM = RomReference(110, 120, 130, 140, 150, 160)
_QUAD_TENSION_ROM = RomReference(100, 110, 120, 130, 140, 150)
_ANKLE_DORSIFLEXION_ROM = RomReference(25, 30, 35, 45, 50, 55)
_ANKLE_EXTENSION_ROM = RomReference(25, 35, 45, 50, 60, 70)

ROM_REFERENCE_CATEGORIES = (
    "Rojo -3",
    "Amarillo -2",
    "Verde -1",
    "Verde 0",
    "Verde +1",
    "Amarillo +2",
    "Rojo +3",
)


@dataclass(frozen=True)
class ExerciseConfig:
    name: str
    rom: float | None
    rom_reference: RomReference
    vertex: int | None = None
    previous: int | None = None
    following: int | None = None
    oriented_flexion: bool = False
    rom_from_initial: bool = False
    signed_angle: bool = False
    signed_angle_direction: int | None = None
    unwrap_signed_angle: bool = False
    initial_angle_frames: int = INITIAL_ANGLE_FRAMES
    rotate_pose_input_ccw: bool = False

    @property
    def angle_landmarks(self) -> tuple[int, int, int] | None:
        if self.previous is None or self.vertex is None or self.following is None:
            return None
        return self.previous, self.vertex, self.following


EXERCISE_CONFIGS: tuple[ExerciseConfig, ...] = (
    ExerciseConfig(
        "HOMBRO Flexion Derecho", 50, _SHOULDER_FLEXION_ROM,
        vertex=12, previous=24, following=14, oriented_flexion=True,
    ),
    ExerciseConfig(
        "Rot. Int. HOMBRO Derecho", 80, _SHOULDER_INTERNAL_ROM,
        vertex=12, previous=24, following=16, rom_from_initial=True,
        signed_angle=True,
        signed_angle_direction=1,
    ),
    ExerciseConfig(
        "Rot. Ext. HOMBRO Derecho", 55, _SHOULDER_EXTERNAL_ROM,
        vertex=12, previous=24, following=16, rom_from_initial=True,
        signed_angle=True,
        signed_angle_direction=1, unwrap_signed_angle=True,
    ),
    ExerciseConfig(
        "HOMBRO Flexion Izquierdo", 50, _SHOULDER_FLEXION_ROM,
        vertex=11, previous=23, following=15, oriented_flexion=True,
    ),
    ExerciseConfig(
        "Rot. Int.  HOMBRO Izquierdo", 80, _SHOULDER_INTERNAL_ROM,
        vertex=11, previous=23, following=15, rom_from_initial=True,
        signed_angle=True,
    ),
    ExerciseConfig(
        "Rot. Ext. HOMBRO Izquierdo", 55, _SHOULDER_EXTERNAL_ROM,
        vertex=11, previous=23, following=15, rom_from_initial=True,
        signed_angle=True,
        unwrap_signed_angle=True,
    ),
    ExerciseConfig(
        "Flexion TRONCO Derecho", None, _TRUNK_FLEXION_ROM,
        vertex=24, previous=26, following=12, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Flexion TRONCO Izquierdo", None, _TRUNK_FLEXION_ROM,
        vertex=23, previous=25, following=11, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Extension TRONCO Derecho", None, _TRUNK_30_ROM,
        vertex=24, previous=26, following=12, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Extension TRONCO Izquierdo", None, _TRUNK_30_ROM,
        vertex=23, previous=25, following=11, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Lateralizacion TRONCO Derecha", None, _TRUNK_30_ROM,
        vertex=24, previous=26, following=12, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Lateralizacion TRONCO Izquierda", None, _TRUNK_30_ROM,
        vertex=23, previous=25, following=11, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Flexion CADERA Derecha", 130, _HIP_FLEXION_ROM,
        vertex=24, previous=12, following=28, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Extension CADERA Derecha", 30, _HIP_EXTENSION_ROM,
        vertex=24, previous=12, following=28, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Rot. Int.CADERA Derecha", 50, _HIP_INTERNAL_ROM,
        vertex=24, previous=12, following=32, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Rot. Ext. CADERA Derecha", 45, _HIP_EXTERNAL_ROM,
        vertex=24, previous=12, following=32, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Flexion CADERA Izquierda", 130, _HIP_FLEXION_ROM,
        vertex=23, previous=11, following=27, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Extension CADERA Izquierda", 30, _HIP_EXTENSION_ROM,
        vertex=23, previous=11, following=27, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Rot. Int. CADERA Izquierda", 50, _HIP_INTERNAL_ROM,
        vertex=23, previous=11, following=31, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Rot. Ext. CADERA Izquierda", 45, _HIP_EXTERNAL_ROM,
        vertex=23, previous=11, following=31, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Flexion RODILLA Derecha", None, _KNEE_FLEXION_ROM,
        vertex=26, previous=28, following=24, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Tension QUAD Derecha", None, _QUAD_TENSION_ROM,
        vertex=26, previous=24, following=28, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Flexion RODILLA Izquierda", None, _KNEE_FLEXION_ROM,
        vertex=25, previous=23, following=27, rom_from_initial=True,
        rotate_pose_input_ccw=True,
    ),
    ExerciseConfig(
        "Tension QUAD Izquierda", None, _QUAD_TENSION_ROM,
        vertex=25, previous=23, following=27, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Dorsiflexion TOBILLO Derecha", 50, _ANKLE_DORSIFLEXION_ROM,
        vertex=30, previous=32, following=26, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Extension TOBILLO Derecha", 30, _ANKLE_EXTENSION_ROM,
        vertex=30, previous=32, following=26, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Dorsiflexion TOBILLO Izquierda", 50, _ANKLE_DORSIFLEXION_ROM,
        vertex=29, previous=31, following=25, rom_from_initial=True,
    ),
    ExerciseConfig(
        "Extension TOBILLO Izquierda", 30, _ANKLE_EXTENSION_ROM,
        vertex=29, previous=31, following=25, rom_from_initial=True,
    ),
)

EXERCISE_OPTION_COLORS: tuple[str, ...] = (
    ("#F4CCCC",) * 6
    + ("#FCE5CD",) * 6
    + ("#FFF2CC",) * 8
    + ("#D9EAD3",) * 4
    + ("#D0E0E3",) * 4
)


def get_exercise_config(exercise_name: str) -> ExerciseConfig:
    normalized_name = exercise_name.strip()
    for configuration in EXERCISE_CONFIGS:
        if configuration.name == normalized_name:
            return configuration
    raise ValueError(f"No se encontro el ejercicio: {exercise_name}")


def angle_change(angle: float, initial_angle: float, *, absolute: bool) -> float:
    delta = angle - initial_angle
    return abs(delta) if absolute else delta


def initial_reference_angle(
    measurements: Sequence[tuple[int, float]], frames: int = INITIAL_ANGLE_FRAMES
) -> float:
    """Average valid angles within the initial video frames, not later detections."""
    angles = [angle for frame, angle in measurements if 1 <= frame <= frames]
    if not angles:
        raise ValueError(
            f"No hay mediciones validas en los primeros {frames} fotogramas "
            "para calcular el angulo inicial."
        )
    return statistics.fmean(angles)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detecta pose humana en un video local con MediaPipe."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--exercise", default=DEFAULT_EXERCISE)
    parser.add_argument(
        "--display",
        action="store_true",
        help="Muestra el video durante el procesamiento; presiona q para detenerlo.",
    )
    return parser.parse_args()


def export_exercise_angles(
    measurements: list[tuple[int, float]],
    output_path: Path,
    configuration: ExerciseConfig,
    phase_timings: ProcessingPhaseTimings | None = None,
) -> None:
    export_started_at = perf_counter()
    workbook = Workbook()
    worksheet = workbook.active
    if worksheet is None:
        raise RuntimeError("No se pudo crear la hoja de Excel")
    worksheet.title = "Movement Angles"
    headers = ["Frame", "Exercise", "Measured Angle", "ROM Target"]
    if configuration.rom_from_initial:
        headers.append("Angular Excursion (deg)")
    worksheet.append(headers)
    initial_angle = (
        initial_reference_angle(
            measurements, configuration.initial_angle_frames
        )
        if measurements
        else None
    )
    for frame, angle in measurements:
        row = [frame, configuration.name, angle, configuration.rom]
        if configuration.rom_from_initial and initial_angle is not None:
            row.append(angle_change(angle, initial_angle, absolute=True))
        worksheet.append(row)

    reference_sheet = workbook.create_sheet("ROM Reference")
    reference_sheet.append(["Exercise", "Category", "Interval (deg)"])
    reference_sheet.column_dimensions["A"].width = 37
    reference_sheet.column_dimensions["B"].width = 16
    reference_sheet.column_dimensions["C"].width = 17
    for category, interval in zip(
        ROM_REFERENCE_CATEGORIES, configuration.rom_reference.intervals(), strict=True
    ):
        reference_sheet.append([configuration.name, category, interval])
    workbook.save(output_path)
    if phase_timings is not None:
        phase_timings.export_seconds += perf_counter() - export_started_at


def process_video(
    input_path: Path,
    output_dir: Path,
    display: bool = False,
    frame_callback: Callable[[NDArray[np.uint8]], None] | None = None,
    exercise_name: str = DEFAULT_EXERCISE,
    measurement_callback: Callable[[int, float], None] | None = None,
    phase_timings: ProcessingPhaseTimings | None = None,
    export_files: bool = True,
) -> ProcessingPhaseTimings:
    processing_started_at = perf_counter()
    timings = phase_timings if phase_timings is not None else ProcessingPhaseTimings()
    preparation_started_at = perf_counter()
    input_path = input_path.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"No se encontro el video de entrada: {input_path}")

    exercise_configuration = get_exercise_config(exercise_name)
    angle_landmarks = exercise_configuration.angle_landmarks
    if angle_landmarks is None:
        raise ValueError(
            f"El ejercicio '{exercise_configuration.name}' todavia no tiene una "
            "configuracion angular completa en las columnas J, K y L"
        )
    previous, vertex, _ = angle_landmarks
    oriented_flexion = exercise_configuration.oriented_flexion
    unwrap_signed_angle = exercise_configuration.unwrap_signed_angle
    initial_angle_frames = exercise_configuration.initial_angle_frames

    if export_files:
        output_dir.mkdir(parents=True, exist_ok=True)
    creation_date = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    csv_path = output_dir / f"{input_path.stem}_landmarks_{creation_date}.csv"
    annotated_video_path = output_dir / f"{input_path.stem}_annotated_{creation_date}.mp4"
    angles_path = output_dir / f"{input_path.stem}_movement_angles_{creation_date}.xlsx"

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {input_path}")

    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames_per_second = capture.get(cv2.CAP_PROP_FPS) or 30.0
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")

    writer: cv2.VideoWriter | None = None
    if export_files:
        writer = cv2.VideoWriter(
            str(annotated_video_path),
            fourcc,
            frames_per_second,
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(
                f"No se pudo crear el video de salida: {annotated_video_path}"
            )

    point_style = drawing_utils.DrawingSpec(
        color=(220, 100, 0), thickness=2, circle_radius=4
    )
    line_style = drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2)
    measurements: list[tuple[int, float]] = []
    detected_poses = 0
    frame_number = 0
    initial_angle: float | None = None
    flexion_direction: int | None = None
    signed_direction: int | None = None
    timings.preparation_seconds += perf_counter() - preparation_started_at

    try:
        export_started_at = perf_counter()
        with (
            csv_path.open("w", newline="", encoding="utf-8")
            if export_files
            else nullcontext()
        ) as csv_file:
            csv_writer = csv.writer(csv_file) if csv_file is not None else None
            if csv_writer is not None:
                csv_writer.writerow(["frame", "coordinate", *LANDMARK_NAMES])
            timings.export_seconds += perf_counter() - export_started_at

            preparation_started_at = perf_counter()
            with pose_module.Pose(static_image_mode=False) as pose:
                timings.preparation_seconds += (
                    perf_counter() - preparation_started_at
                )
                while True:
                    preparation_started_at = perf_counter()
                    success, frame = capture.read()
                    if not success:
                        timings.preparation_seconds += (
                            perf_counter() - preparation_started_at
                        )
                        break

                    frame_number += 1
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    if exercise_configuration.rotate_pose_input_ccw:
                        rgb_frame = cv2.rotate(rgb_frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    timings.preparation_seconds += (
                        perf_counter() - preparation_started_at
                    )

                    mediapipe_started_at = perf_counter()
                    results = pose.process(rgb_frame)
                    pose_landmarks = results.pose_landmarks
                    timings.mediapipe_seconds += (
                        perf_counter() - mediapipe_started_at
                    )

                    visualization_started_at = perf_counter()
                    annotated_frame = frame.copy()
                    timings.visualization_seconds += (
                        perf_counter() - visualization_started_at
                    )

                    if pose_landmarks:
                        analysis_started_at = perf_counter()
                        landmarks = pose_landmarks.landmark
                        if exercise_configuration.rotate_pose_input_ccw:
                            # Restore the original video coordinates before measuring or drawing.
                            for landmark in landmarks:
                                landmark.x, landmark.y = 1.0 - landmark.y, landmark.x
                        detected_poses += 1
                        body = Body(
                            frame_number,
                            [
                                Point(landmark.x, landmark.y, landmark.visibility)
                                for landmark in landmarks
                            ],
                        )
                        if oriented_flexion and flexion_direction is None:
                            flexion_direction = body.get_flexion_direction(previous, vertex)
                        angle = None
                        if not oriented_flexion or flexion_direction is not None:
                            try:
                                if exercise_configuration.signed_angle and signed_direction is None:
                                    signed_direction = exercise_configuration.signed_angle_direction
                                    if signed_direction is None:
                                        signed_angle = body.get_angle(
                                            *angle_landmarks, signed_direction=1
                                        )
                                        if abs(signed_angle) < 1e-6:
                                            raise ValueError("La posicion inicial no define el sentido angular")
                                        signed_direction = 1 if signed_angle > 0 else -1
                                angle = body.get_angle(
                                    *angle_landmarks,
                                    flexion_direction=flexion_direction,
                                    signed_direction=signed_direction,
                                )
                            except ValueError:
                                angle = None
                        if angle is not None:
                            if unwrap_signed_angle and measurements:
                                # atan2 wraps at +/-180; follow the shortest step between frames.
                                last_angle = measurements[-1][1]
                                angle = last_angle + math.remainder(angle - last_angle, 360.0)
                            measurements.append((frame_number, angle))
                            if frame_number <= initial_angle_frames or initial_angle is None:
                                initial_angle = initial_reference_angle(
                                    measurements,
                                    initial_angle_frames,
                                )
                            assert initial_angle is not None
                            angle_delta = angle_change(
                                angle,
                                initial_angle,
                                absolute=exercise_configuration.rom_from_initial,
                            )
                            if measurement_callback is not None:
                                measurement_callback(frame_number, angle)
                        timings.analysis_seconds += (
                            perf_counter() - analysis_started_at
                        )

                        if csv_writer is not None:
                            export_started_at = perf_counter()
                            csv_writer.writerow(
                                [frame_number, "x", *(landmark.x for landmark in landmarks)]
                            )
                            csv_writer.writerow(
                                [frame_number, "y", *(landmark.y for landmark in landmarks)]
                            )
                            timings.export_seconds += perf_counter() - export_started_at

                        visualization_started_at = perf_counter()
                        drawing_utils.draw_landmarks(
                            annotated_frame,
                            pose_landmarks,
                            pose_module.POSE_CONNECTIONS,
                            point_style,
                            line_style,
                        )
                        if angle is not None:
                            draw_angle_indicator(
                                annotated_frame,
                                body,
                                angle_landmarks,
                                angle,
                                angle_delta,
                                reflex_direction=(
                                    signed_direction if unwrap_signed_angle else flexion_direction
                                ),
                                absolute_change=exercise_configuration.rom_from_initial,
                            )
                        timings.visualization_seconds += (
                            perf_counter() - visualization_started_at
                        )

                    visualization_started_at = perf_counter()
                    if writer is not None:
                        writer.write(annotated_frame)
                    if frame_callback is not None:
                        frame_callback(cast(NDArray[np.uint8], annotated_frame))
                    if display:
                        cv2.imshow("MediaPipe Pose", annotated_frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    timings.visualization_seconds += (
                        perf_counter() - visualization_started_at
                    )
    finally:
        preparation_started_at = perf_counter()
        capture.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        timings.preparation_seconds += perf_counter() - preparation_started_at

    if oriented_flexion and flexion_direction is None:
        raise ValueError(
            f"No se pudo determinar el sentido de flexion para '{exercise_configuration.name}'. "
            "Graba de perfil con la cara visible y mirando hacia el frente del cuerpo."
        )
    if exercise_configuration.signed_angle and signed_direction is None:
        raise ValueError(
            "No se pudo establecer el sentido angular desde la posicion inicial. "
            "Inicia la prueba con un angulo distinto de cero y landmarks visibles."
        )

    if initial_angle is None:
        initial_reference_angle(measurements, initial_angle_frames)

    if export_files:
        export_exercise_angles(
            measurements,
            angles_path,
            exercise_configuration,
            phase_timings=timings,
        )
    timings.finish(processing_started_at)
    print(f"Frames procesados: {frame_number}")
    print(f"Poses detectadas: {detected_poses}")
    print(f"Ejercicio: {exercise_configuration.name}")
    if export_files:
        print(f"Landmarks: {csv_path}")
        print(f"Video anotado: {annotated_video_path}")
    if export_files:
        print(f"Angulos del movimiento: {angles_path}")
    return timings


def main() -> None:
    arguments = parse_arguments()
    process_video(
        arguments.input,
        arguments.output_dir,
        arguments.display,
        exercise_name=arguments.exercise,
    )


if __name__ == "__main__":
    main()