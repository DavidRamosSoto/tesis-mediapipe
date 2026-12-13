"""Filtrado experimental posterior de angulos con un modelo de velocidad constante."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def filter_angles(
    measurements: Sequence[tuple[int, float]],
    fps: float,
    acceleration_variance: float = 100.0,
    measurement_variance: float = 4.0,
) -> list[tuple[int, float]]:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("El filtro requiere FPS positivos y finitos")
    if not math.isfinite(acceleration_variance) or acceleration_variance < 0:
        raise ValueError("La varianza de aceleracion debe ser finita y no negativa")
    if not math.isfinite(measurement_variance) or measurement_variance <= 0:
        raise ValueError("La varianza de medicion debe ser positiva y finita")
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
    for frame, angle in measurements[1:]:
        dt = (frame - previous_frame) / fps
        transition = np.array([[1.0, dt], [0.0, 1.0]])
        acceleration = np.array([dt * dt / 2, dt])
        process_noise = acceleration_variance * np.outer(acceleration, acceleration)
        state = transition @ state
        covariance = transition @ covariance @ transition.T + process_noise
        gain = covariance[:, 0] / (covariance[0, 0] + measurement_variance)
        state = state + gain * (angle - state[0])
        # Forma de Joseph para preservar la estabilidad de la covarianza.
        correction = np.eye(2) - np.outer(gain, [1.0, 0.0])
        covariance = (
            correction @ covariance @ correction.T
            + measurement_variance * np.outer(gain, gain)
        )
        if not np.all(np.isfinite(state)) or not np.all(np.isfinite(covariance)):
            raise ValueError("El filtro produjo un estado no finito")
        filtered.append((frame, float(state[0])))
        previous_frame = frame
    return filtered
