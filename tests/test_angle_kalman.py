import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from angle_kalman import (
    DEFAULT_ACCELERATION_VARIANCE,
    DEFAULT_MEASUREMENT_VARIANCE,
    filter_angles,
)
from Tesis_gui import ProcessWorker


class AngleKalmanTest(unittest.TestCase):
    def test_constant_signal_and_single_measurement(self) -> None:
        samples = [(frame, 90.0) for frame in range(1, 31)]
        self.assertEqual(filter_angles(samples, 30), samples)
        self.assertEqual(filter_angles([(5, 42.0)], 30), [(5, 42.0)])
        self.assertEqual(filter_angles([], 30), [])

    def test_reduces_stationary_noise_without_changing_original(self) -> None:
        samples = [(frame, 90.0 + (2 if frame % 2 else -2)) for frame in range(1, 121)]
        copy = samples.copy()
        filtered = filter_angles(samples, 30)
        self.assertEqual(samples, copy)
        self.assertEqual([frame for frame, _ in filtered], [frame for frame, _ in samples])
        raw_error = np.mean([(angle - 90) ** 2 for _, angle in samples[30:]])
        filtered_error = np.mean([(angle - 90) ** 2 for _, angle in filtered[30:]])
        self.assertLess(filtered_error, raw_error / 2)

    def test_elapsed_time_accounts_for_missing_frames(self) -> None:
        sparse = filter_angles([(1, 90.0), (31, 100.0)], 30)
        slower = filter_angles([(1, 90.0), (2, 100.0)], 1)
        self.assertEqual(sparse[-1][1], slower[-1][1])
        self.assertNotEqual(sparse[-1][1], filter_angles([(1, 90.0), (2, 100.0)], 30)[-1][1])

    def test_tracks_motion_peak_while_reducing_jitter(self) -> None:
        frames = np.arange(1, 142)
        phase = np.clip((frames - 26) / 100, 0, 1)
        motion = 85 * (1 - np.cos(2 * np.pi * phase))
        noisy = motion + np.where(frames % 2, 2.0, -2.0)
        samples = list(zip(frames.tolist(), noisy.tolist(), strict=True))
        filtered = np.array([angle for _, angle in filter_angles(samples, 30)])
        self.assertLessEqual(abs(int(filtered.argmax()) - int(motion.argmax())), 1)
        self.assertLess(np.sqrt(np.mean((filtered - motion) ** 2)), 5.0)
        self.assertLess(np.mean(np.abs(np.diff(filtered, 2))), np.mean(np.abs(np.diff(noisy, 2))) / 4)

    def test_ignores_brief_jumps_but_accepts_persistent_change(self) -> None:
        spike = [(frame, 170.0 if 10 <= frame < 20 else 115.0) for frame in range(1, 41)]
        filtered = filter_angles(spike, 30)
        self.assertLess(max(abs(angle - 115.0) for _, angle in filtered), 0.5)
        step = [(frame, 170.0 if frame >= 10 else 115.0) for frame in range(1, 91)]
        self.assertAlmostEqual(filter_angles(step, 30)[-1][1], 170.0, delta=1.0)

    def test_rejects_invalid_input(self) -> None:
        for samples, fps in (
            ([(1, 90)], 0), ([(1, 90)], float("nan")),
            ([(2, 90), (1, 91)], 30), ([(1, float("nan"))], 30),
        ):
            with self.subTest(samples=samples, fps=fps), self.assertRaises(ValueError):
                filter_angles(samples, fps)

    def test_worker_reports_missing_measurements_without_success(self) -> None:
        worker = ProcessWorker(Path("video.mp4"), Path("results"), False, "exercise")
        errors = []
        finished = []
        worker.failed.connect(errors.append)
        worker.finished.connect(lambda: finished.append(True))
        with patch("Tesis_gui.process_video"), patch("Tesis_gui.cv2.VideoCapture") as capture:
            capture.return_value.isOpened.return_value = True
            capture.return_value.get.return_value = 30
            worker.run()
        self.assertEqual(finished, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("no hay angulos validos", errors[0])

    def test_worker_always_filters_after_processing(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "input.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"mp4v"), 30, (64, 64))
            self.assertTrue(writer.isOpened())
            writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
            writer.release()
            for run, export_files in enumerate((True, True, False)):
                output = root / str(run)
                output.mkdir()
                worker = ProcessWorker(
                    video, output, False, "HOMBRO Flexion Derecho", export_files
                )
                events = []
                failures = []
                worker.filtered_ready.connect(lambda result: events.append(("filtered", result)))
                worker.finished.connect(lambda: events.append(("finished",)))
                worker.failed.connect(failures.append)

                def process(*args, **kwargs):
                    self.assertEqual(events, [])
                    self.assertEqual(kwargs["export_files"], export_files)
                    kwargs["measurement_callback"](1, 90.0)
                    kwargs["measurement_callback"](4, 94.0)
                    events.append(("processed",))

                with patch("Tesis_gui.process_video", side_effect=process):
                    worker.run()
                self.assertEqual(failures, [])
                self.assertEqual([event[0] for event in events],
                                 ["processed", "filtered", "finished"])
                self.assertEqual(events[1][1], filter_angles([(1, 90.0), (4, 94.0)], 30))
                exports = list(output.glob("*kalman_angles*.csv"))
                if not export_files:
                    self.assertEqual(exports, [])
                    continue
                self.assertEqual(len(exports), 1)
                with exports[0].open(newline="", encoding="utf-8") as source:
                    rows = list(csv.reader(source))
                self.assertEqual([row[:2] for row in rows[1:]], [["1", "90.0"], ["4", "94.0"]])
                self.assertEqual(
                    [tuple(map(float, row[4:])) for row in rows[1:]],
                    [(DEFAULT_ACCELERATION_VARIANCE, DEFAULT_MEASUREMENT_VARIANCE)] * 2,
                )
