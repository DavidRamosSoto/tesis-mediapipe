"""Procesa un video local con MediaPipe Pose y exporta sus resultados."""

from __future__ import annotations

import argparse
import csv
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import cast

import cv2
import mediapipe.python.solutions.drawing_utils as drawing_utils
import mediapipe.python.solutions.pose as pose_module
import numpy as np
from numpy.typing import NDArray
from openpyxl import Workbook


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_VIDEO = (
    PROJECT_ROOT
    / "Videos Analisis Rom"
    / "Videos Analisis Rom"
    / "Hombro flexion  R_.MOV"
)
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_EXERCISE = "Hombro flexion  R"
LANDMARK_NAMES = [landmark.name.lower() for landmark in pose_module.PoseLandmark]


@dataclass
class Point:
    x: float
    y: float


@dataclass
class Body:
    frame: int
    points: list[Point] = field(default_factory=list)

    def get_angle(self, point1: int, vertex: int, point3: int) -> float:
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

        cosine = (vector1[0] * vector2[0] + vector1[1] * vector2[1]) / (
            magnitude1 * magnitude2
        )
        return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def draw_angle_indicator(
    frame: NDArray[np.uint8],
    body: Body,
    landmarks: tuple[int, int, int],
    angle: float,
    angle_delta: float,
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
    sweep = (third_direction - first_direction + math.pi) % (2 * math.pi) - math.pi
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
    delta_label = f"Delta {angle_delta:+.1f} deg"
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


@dataclass(frozen=True)
class ExerciseConfig:
    name: str
    rom: float | None
    vertex: int | None = None
    previous: int | None = None
    following: int | None = None

    @property
    def angle_landmarks(self) -> tuple[int, int, int] | None:
        if self.previous is None or self.vertex is None or self.following is None:
            return None
        return self.previous, self.vertex, self.following


EXERCISE_CONFIGS: tuple[ExerciseConfig, ...] = (
    ExerciseConfig("Hombro disosicion scap", None),
    ExerciseConfig("Hombro flexion  R", 50, vertex=12, previous=24, following=14),
    ExerciseConfig(
        "Rot. Int. HOMBRO Derecho", 80, vertex=12, previous=24, following=16
    ),
    ExerciseConfig(
        "Rot. Ext. HOMBRO Derecho", 55, vertex=12, previous=24, following=16
    ),
    ExerciseConfig("Hombro flexion  L", 50, vertex=11, previous=23, following=15),
    ExerciseConfig(
        "Rot. Int.  HOMBRO Izquierdo", 80, vertex=11, previous=23, following=15
    ),
    ExerciseConfig(
        "Rot. Ext. HOMBRO Izquierdo", 55, vertex=11, previous=23, following=15
    ),
    ExerciseConfig("Flexion   TRONCO fron", None),
    ExerciseConfig(
        "Flexion   TRONCO lat derecho",
        None,
        vertex=24,
        previous=26,
        following=12,
    ),
    ExerciseConfig(
        "Flexion   TRONCO lat izquierdo",
        None,
        vertex=23,
        previous=25,
        following=11,
    ),
    ExerciseConfig(
        "Extension  TRONCO derecho",
        None,
        vertex=24,
        previous=26,
        following=12,
    ),
    ExerciseConfig(
        "Extension  TRONCO izquierdo",
        None,
        vertex=23,
        previous=25,
        following=11,
    ),
    ExerciseConfig(
        "Lateralizacion Derecha TRONCO",
        None,
        vertex=24,
        previous=26,
        following=12,
    ),
    ExerciseConfig("Rotacion Derecha  TRONCO", None),
    ExerciseConfig(
        "LateralizacionIzquierda TRONCO",
        None,
        vertex=23,
        previous=25,
        following=11,
    ),
    ExerciseConfig("Rotacion Izquierda  TRONCO", None),
    ExerciseConfig(
        "Flexion CADERA Derecha", 130, vertex=24, previous=12, following=28
    ),
    ExerciseConfig(
        "Extension  CADERA Derecha", 30, vertex=24, previous=12, following=28
    ),
    ExerciseConfig(
        "Rot. Int.CADERA Derecha", 50, vertex=24, previous=12, following=32
    ),
    ExerciseConfig(
        "Rot. Ext. Cadera Derecha", 45, vertex=24, previous=12, following=32
    ),
    ExerciseConfig(
        "Flexion Cadera Izquierda", 130, vertex=23, previous=11, following=27
    ),
    ExerciseConfig(
        "Extension  Cadera Izquierda", 30, vertex=23, previous=11, following=27
    ),
    ExerciseConfig(
        "Rot. Int. Cadera Izquierda", 50, vertex=23, previous=11, following=31
    ),
    ExerciseConfig(
        "Rot. Ext. Cadera Izquierda", 45, vertex=23, previous=11, following=31
    ),
    ExerciseConfig(
        "Flexion Rodilla Derecha", None, vertex=26, previous=28, following=24
    ),
    ExerciseConfig(
        "Tencion QUAD  Derecha", None, vertex=26, previous=24, following=28
    ),
    ExerciseConfig(
        "Flexion Rodilla Izquierda", None, vertex=25, previous=23, following=27
    ),
    ExerciseConfig(
        "Tencion QUAD  Izquierda", None, vertex=25, previous=23, following=27
    ),
    ExerciseConfig(
        "Dorsiflexion TOBILLO Derecha", 50, vertex=30, previous=32, following=26
    ),
    ExerciseConfig(
        "Extension  Tobillo Derecha", 30, vertex=30, previous=32, following=26
    ),
    ExerciseConfig(
        "Dorsiflexion TOBILLO Izquierda", 50, vertex=29, previous=31, following=25
    ),
    ExerciseConfig(
        "Extension  Tobillo Izquierda", 30, vertex=29, previous=31, following=25
    ),
    ExerciseConfig("Test biering score H", None),
    ExerciseConfig("Plancha lat Der H", None),
    ExerciseConfig("Plancha lat Izq H", None),
    ExerciseConfig(
        "Flexion de tronco H", None, vertex=24, previous=26, following=12
    ),
    ExerciseConfig("Test biering score M", None),
    ExerciseConfig("Plancha lat Der M", None),
    ExerciseConfig("Plancha lat Izq M", None),
    ExerciseConfig(
        "Flexion de tronco M", None, vertex=24, previous=26, following=12
    ),
    ExerciseConfig("Squat", None),
    ExerciseConfig("Desplante", None),
    ExerciseConfig("Press pecho", None),
    ExerciseConfig("Marcha", None),
)

EXERCISE_OPTION_COLORS: tuple[str, ...] = (
    ("#F4CCCC",) * 7
    + ("#FCE5CD",) * 9
    + ("#FFF2CC",) * 8
    + ("#D9EAD3",) * 4
    + ("#D0E0E3",) * 4
    + ("#9FC5E8",) * 4
    + ("#EAD1DC",) * 4
    + ("#D9EAD3",) * 4
)


def get_exercise_config(exercise_name: str) -> ExerciseConfig:
    normalized_name = exercise_name.strip()
    for configuration in EXERCISE_CONFIGS:
        if configuration.name == normalized_name:
            return configuration
    raise ValueError(f"No se encontro el ejercicio: {exercise_name}")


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
    bodies: list[Body], output_path: Path, configuration: ExerciseConfig
) -> None:
    landmarks = configuration.angle_landmarks
    if landmarks is None:
        raise ValueError(
            f"El ejercicio '{configuration.name}' no tiene tres landmarks "
            "numericos completos en la configuracion embebida"
        )

    previous, vertex, following = landmarks
    workbook = Workbook()
    worksheet = workbook.active
    if worksheet is None:
        raise RuntimeError("No se pudo crear la hoja de Excel")
    worksheet.title = "Movement Angles"
    worksheet.append(["Frame", "Exercise", "Measured Angle", "ROM Target"])

    for body in bodies:
        try:
            angle = body.get_angle(previous, vertex, following)
        except ValueError:
            continue
        worksheet.append([body.frame, configuration.name, angle, configuration.rom])

    workbook.save(output_path)


def process_video(
    input_path: Path,
    output_dir: Path,
    display: bool = False,
    frame_callback: Callable[[NDArray[np.uint8]], None] | None = None,
    exercise_name: str = DEFAULT_EXERCISE,
    measurement_callback: Callable[[int, float], None] | None = None,
) -> None:
    input_path = input_path.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"No se encontro el video de entrada: {input_path}")

    exercise_configuration = get_exercise_config(exercise_name)
    if exercise_configuration.angle_landmarks is None:
        raise ValueError(
            f"El ejercicio '{exercise_configuration.name}' todavia no tiene una "
            "configuracion angular completa en las columnas J, K y L"
        )
    angle_landmarks = exercise_configuration.angle_landmarks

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

    writer = cv2.VideoWriter(
        str(annotated_video_path),
        fourcc,
        frames_per_second,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"No se pudo crear el video de salida: {annotated_video_path}")

    point_style = drawing_utils.DrawingSpec(
        color=(220, 100, 0), thickness=2, circle_radius=4
    )
    line_style = drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2)
    bodies: list[Body] = []
    frame_number = 0
    initial_angle: float | None = None

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(["frame", "coordinate", *LANDMARK_NAMES])

            with pose_module.Pose(static_image_mode=False) as pose:
                while True:
                    success, frame = capture.read()
                    if not success:
                        break

                    frame_number += 1
                    results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    annotated_frame = frame.copy()

                    if results.pose_landmarks:
                        landmarks = results.pose_landmarks.landmark
                        body = Body(
                            frame_number,
                            [Point(landmark.x, landmark.y) for landmark in landmarks],
                        )
                        bodies.append(body)
                        try:
                            angle = body.get_angle(*angle_landmarks)
                        except ValueError:
                            angle = None
                        if angle is not None:
                            if initial_angle is None:
                                initial_angle = angle
                            angle_delta = angle - initial_angle
                            if measurement_callback is not None:
                                measurement_callback(frame_number, angle)
                        csv_writer.writerow(
                            [frame_number, "x", *(landmark.x for landmark in landmarks)]
                        )
                        csv_writer.writerow(
                            [frame_number, "y", *(landmark.y for landmark in landmarks)]
                        )
                        drawing_utils.draw_landmarks(
                            annotated_frame,
                            results.pose_landmarks,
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
                            )

                    writer.write(annotated_frame)
                    if frame_callback is not None:
                        frame_callback(cast(NDArray[np.uint8], annotated_frame))
                    if display:
                        cv2.imshow("MediaPipe Pose", annotated_frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
    finally:
        capture.release()
        writer.release()
        if display:
            cv2.destroyAllWindows()

    export_exercise_angles(bodies, angles_path, exercise_configuration)
    print(f"Frames procesados: {frame_number}")
    print(f"Poses detectadas: {len(bodies)}")
    print(f"Ejercicio: {exercise_configuration.name}")
    print(f"Landmarks: {csv_path}")
    print(f"Video anotado: {annotated_video_path}")
    print(f"Angulos del movimiento: {angles_path}")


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