"""Excel consolidado de mediciones originales y filtradas por ejercicio."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import Workbook
from openpyxl.styles import PatternFill
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.worksheet.worksheet import Worksheet

from Tesis import (
    ROM_REFERENCE_CATEGORIES,
    ExerciseConfig,
    RomReference,
    angle_change,
    initial_reference_angle,
)


@dataclass(frozen=True)
class ExerciseResult:
    configuration: ExerciseConfig
    video_path: Path
    measurements: list[tuple[int, float]]
    filtered: list[tuple[int, float]]
    fps: float


def rom_status(value: float, reference: RomReference) -> tuple[str, str]:
    if value < reference.red_low:
        return "Rojo -3", "F4CCCC"
    if value < reference.yellow_low:
        return "Amarillo -2", "FFF2CC"
    if value < reference.target_min:
        return "Verde -1", "D9EAD3"
    if value <= reference.target_max:
        return "Verde 0", "D9EAD3"
    if value <= reference.yellow_high:
        return "Verde +1", "D9EAD3"
    if value <= reference.red_high:
        return "Amarillo +2", "FFF2CC"
    return "Rojo +3", "F4CCCC"


def _add_table(sheet: Worksheet, name: str, reference: str) -> None:
    table = Table(displayName=name, ref=reference)
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2", showRowStripes=True
    )
    sheet.add_table(table)


def export_exercise_report(results: list[ExerciseResult], output_path: Path) -> None:
    if not results:
        raise ValueError("Selecciona al menos un ejercicio para generar el Excel.")

    workbook = Workbook()
    summary = workbook.active
    if summary is None:
        raise RuntimeError("No se pudo crear la hoja de resumen.")
    summary.title = "Resumen"
    summary.append([
        "Ejercicio", "Direccion del video", "Minimo angulo Kalman (grados)",
        "Maximo angulo Kalman (grados)", "Estado del ejercicio",
    ])
    summary.freeze_panes = "A2"
    for column, width in (("A", 38), ("B", 75), ("C", 32), ("D", 32), ("E", 24)):
        summary.column_dimensions[column].width = width

    for index, result in enumerate(results, start=1):
        configuration = result.configuration
        if not result.filtered:
            raise ValueError(f"No hay angulos filtrados para {configuration.name}.")
        if [frame for frame, _ in result.measurements] != [
            frame for frame, _ in result.filtered
        ]:
            raise ValueError(f"Las mediciones no coinciden para {configuration.name}.")
        initial_angle = initial_reference_angle(
            result.measurements, configuration.initial_angle_frames
        )
        filtered_angles = [angle for _, angle in result.filtered]
        filtered_changes = [
            angle_change(angle, initial_angle, absolute=configuration.rom_from_initial)
            for angle in filtered_angles
        ]
        peak = max(filtered_changes)
        # Shoulder flexion uses signed changes and ROM lines offset by the initial angle.
        reference_value = peak if configuration.rom_from_initial else peak + initial_angle
        status, color = rom_status(reference_value, configuration.rom_reference)
        summary.append([
            configuration.name, str(result.video_path), min(filtered_angles),
            max(filtered_angles), status,
        ])
        summary.cell(index + 1, 5).fill = PatternFill("solid", fgColor=color)
        for column in (3, 4):
            summary.cell(index + 1, column).number_format = "0.00"

        title = configuration.name[:31]
        suffix = 1
        while title.casefold() in {name.casefold() for name in workbook.sheetnames}:
            ending = f" ({suffix})"
            title = configuration.name[:31 - len(ending)] + ending
            suffix += 1
        sheet = workbook.create_sheet(title)
        sheet.append(["Ejercicio", configuration.name])
        sheet.append(["Direccion del video", str(result.video_path)])
        sheet.append(["Angulo inicial (grados)", initial_angle])
        sheet.append(["FPS", result.fps])
        sheet.append(["Maximo cambio/recorrido Kalman (grados)", peak])
        interval = configuration.rom_reference.intervals()[
            ROM_REFERENCE_CATEGORIES.index(status)
        ]
        sheet.append(["Estado / intervalo ROM", status, interval])
        sheet.append([
            "Fotograma",
            "Cambio/recorrido registrado (grados)", "Cambio/recorrido Kalman (grados)",
        ])
        for (frame, angle), change in zip(
            result.measurements, filtered_changes, strict=True
        ):
            sheet.append([
                frame,
                angle_change(angle, initial_angle, absolute=configuration.rom_from_initial),
                change,
            ])
        sheet.freeze_panes = "A8"
        sheet.column_dimensions["A"].width = 43
        sheet.column_dimensions["B"].width = 50
        sheet.column_dimensions["C"].width = 40
        for row in sheet.iter_rows(min_row=8, min_col=2):
            for cell in row:
                cell.number_format = "0.00"
        _add_table(sheet, f"Angulos_{index}", f"A7:C{sheet.max_row}")

    _add_table(summary, "ResumenEjercicios", f"A1:E{summary.max_row}")
    with TemporaryDirectory(prefix="excel_rom_", dir=output_path.parent) as directory:
        temporary_path = Path(directory) / output_path.name
        workbook.save(temporary_path)
        temporary_path.replace(output_path)
