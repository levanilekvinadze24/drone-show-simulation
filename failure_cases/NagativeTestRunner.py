from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np


class NegativeTestRunner:
    """


    """

    def __init__(
        self,
        cfg,
        project_root: Path,
        extractor: Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> None:
        self.cfg = cfg
        self.project_root = project_root
        self.extractor = extractor

    def run(self) -> None:
        print("\n=== NEGATIVE TESTS (expected failures) ===")
        self._test_missing_image()
        self._test_too_many_points()
        self._test_empty_skeleton_by_min_area()
        self._test_low_contrast_image()
        print("=== NEGATIVE TESTS DONE ===\n")

    def _test_missing_image(self) -> None:
        print("[CASE] Missing image path → should fail")
        bad_path = self.project_root / "failure_cases" / "NO_FILE.png"

        try:
            _ = self.extractor(
                image_path=str(bad_path),
                n_points=self.cfg.n_drones,
                block_size=self.cfg.block_size,
                C=self.cfg.C,
                close_ksize=self.cfg.close_ksize,
                min_area=self.cfg.min_area,
                seed=self.cfg.seed,
                max_width=self.cfg.max_width,
                fps_pool=self.cfg.fps_pool,
            )
            print("[FAIL] Missing image did NOT fail")
        except ValueError as e:
            print(f"[PASS] Expected fail: {e}")

    def _test_too_many_points(self) -> None:
        print("[CASE] Request too many points → should fail")
        img_path = self.project_root / "data" / "sub1" / "name.jpg"

        try:
            _ = self.extractor(
                image_path=str(img_path),
                n_points=5000,  # intentionally impossible
                block_size=self.cfg.block_size,
                C=self.cfg.C,
                close_ksize=self.cfg.close_ksize,
                min_area=self.cfg.min_area,
                seed=self.cfg.seed,
                max_width=self.cfg.max_width,
                fps_pool=self.cfg.fps_pool,
            )
            print("[FAIL] Too many points did NOT fail")
        except ValueError as e:
            print(f"[PASS] Expected fail: {e}")

    def _test_empty_skeleton_by_min_area(self) -> None:
        print("[CASE] Over-strict min_area → should fail")
        img_path = self.project_root / "data" / "sub1" / "name.jpg"

        try:
            _ = self.extractor(
                image_path=str(img_path),
                n_points=self.cfg.n_drones,
                block_size=self.cfg.block_size,
                C=self.cfg.C,
                close_ksize=self.cfg.close_ksize,
                min_area=999999,  # kills all components
                seed=self.cfg.seed,
                max_width=self.cfg.max_width,
                fps_pool=self.cfg.fps_pool,
            )
            print("[FAIL] Empty skeleton did NOT fail")
        except ValueError as e:
            print(f"[PASS] Expected fail: {e}")

    def _test_low_contrast_image(self) -> None:
        print("[CASE] Low-contrast handwritten image → should fail")
        img_path = self.project_root / "failure_cases" / "handwritten_low_contrast.png"

        try:
            _ = self.extractor(
                image_path=str(img_path),
                n_points=self.cfg.n_drones,
                block_size=self.cfg.block_size,
                C=self.cfg.C,
                close_ksize=self.cfg.close_ksize,
                min_area=self.cfg.min_area,
                seed=self.cfg.seed,
                max_width=self.cfg.max_width,
                fps_pool=self.cfg.fps_pool,
            )
            print("[FAIL] Low-contrast image did NOT fail")
        except ValueError as e:
            print(f"[PASS] Expected fail: {e}")
