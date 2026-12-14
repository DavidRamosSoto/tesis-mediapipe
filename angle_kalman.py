"""Filtrado experimental posterior de angulos con un modelo de velocidad constante."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


DEFAULT_ACCELERATION_VARIANCE = 5_000.0
DEFAULT_MEASUREMENT_VARIANCE = 4.0
DEFAULT_MAX_JUMP_DEGREES = 25.0
DEFAULT_MAX_REJECTION_SECONDS = 1.0


def filter_angles(
    measurements: Sequence[tuple[int, float]],
    fps: float,
    acceleration_variance: float = DEFAULT_ACCELERATION_VARIANCE,
    measurement_variance: float = DEFAULT_MEASUREMENT_VARIANCE,
    max_jump_degrees: float = DEFAULT_MAX_JUMP_DEGREES,
    max_rejection_seconds: float = DEFAULT_MAX_REJECTION_SECONDS,
) -> list[tuple[int, float]]:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("El filtro requiere FPS positivos y finitos")
    if not math.isfinite(acceleration_variance) or acceleration_variance < 0:
        raise ValueError("La varianza de aceleracion debe ser finita y no negativa")
    if not math.isfinite(measurement_variance) or measurement_variance <= 0:
        raise ValueError("La varianza de medicion debe ser positiva y finita")
    if max_jump_degrees <= 0 or math.isnan(max_jump_degrees):
        raise ValueError("El salto maximo debe ser positivo")
    if not math.isfinite(max_rejection_seconds) or max_rejection_seconds < 0:
        raise ValueError("El tiempo maximo de rechazo debe ser finito y no negativo")
    previous_frame = 0
    for frame, angle in measurements:
        if frame <= previous_frame or not math.isfinite(angle):
            raise ValueError("El filtro requiere frames crecientes y angulos finitos")
        previous_frame = frame
    if not measurements:
        return []

    previous_frame, first_angle = measurements[0]
    state = np.array([first_angle, 0.0])
    covariance = np.diag([measurement_variance, 100.0])
    filtered = [(previous_frame, first_angle)]
    accepted_frame, accepted_angle = previous_frame, first_angle
    for frame, angle in measurements[1:]:
        dt = (frame - previous_frame) / fps
        transition = np.array([[1.0, dt], [0.0, 1.0]])
        acceleration = np.array([dt * dt / 2, dt])
        process_noise = acceleration_variance * np.outer(acceleration, acceleration)
        state = transition @ state
        covariance = transition @ covariance @ transition.T + process_noise
        # Un salto imposible respecto a la ultima medicion aceptada suele ser una
        # pose mal detectada: se omite y solo se predice, salvo que persista.
        is_outlier = (
            abs(angle - accepted_angle) > max_jump_degrees
            and (frame - accepted_frame) / fps <= max_rejection_seconds
        )
        if not is_outlier:
            gain = covariance[:, 0] / (covariance[0, 0] + measurement_variance)
            state = state + gain * (angle - state[0])
            # Forma de Joseph para preservar la estabilidad de la covarianza.
            correction = np.eye(2) - np.outer(gain, [1.0, 0.0])
            covariance = (
                correction @ covariance @ correction.T
                + measurement_variance * np.outer(gain, gain)
            )
            accepted_frame, accepted_angle = frame, angle
        if not np.all(np.isfinite(state)) or not np.all(np.isfinite(covariance)):
            raise ValueError("El filtro produjo un estado no finito")
        filtered.append((frame, float(state[0])))
        previous_frame = frame
    return filtered
