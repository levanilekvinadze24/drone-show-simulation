#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
import numpy as np


# ---------- Your outputs ----------
OUT = "out"

P1_TRAJ = os.path.join(OUT, "sub1", "trajectories_part1.npy")
P1_TGT  = os.path.join(OUT, "sub1", "targets_part1.npy")

P2_TRAJ = os.path.join(OUT, "sub2", "trajectories_part2.npy")
P2_TGT  = os.path.join(OUT, "sub2", "targets_part2.npy")

P3_TRAJ = os.path.join(OUT, "sub3", "trajectories_part3_carshape.npy")


# ---------- Helpers ----------
class TestFail(Exception):
    pass

def ok(msg: str) -> None:
    print(f"[PASS] {msg}")

def warn(msg: str) -> None:
    print(f"[WARN] {msg}")

def fail(msg: str) -> None:
    raise TestFail(msg)

def assert_exists(path: str, what: str) -> None:
    if not os.path.exists(path):
        fail(f"{what} not found: {path}")
    ok(f"{what} exists")

def load_npy(path: str, what: str) -> np.ndarray:
    arr = np.load(path)
    ok(f"{what} readable")
    return arr

def check_finite(arr: np.ndarray, what: str) -> None:
    if not np.isfinite(arr).all():
        bad = np.argwhere(~np.isfinite(arr))
        idx = bad[0] if len(bad) else None
        fail(f"{what} contains NaN/Inf. Example bad index: {idx}")
    ok(f"{what} all finite")

def check_traj_shape(traj: np.ndarray, what: str) -> tuple[int, int]:
    if traj.ndim != 3 or traj.shape[2] != 2:
        fail(f"{what} must have shape (T,N,2). Got {traj.shape}")
    T, N, _ = traj.shape
    if T < 2:
        fail(f"{what} T too small: {T}")
    ok(f"{what} shape OK: (T={T}, N={N}, 2)")
    return T, N

def check_targets_shape(tgt: np.ndarray, N: int, what: str) -> None:
    if tgt.ndim != 2 or tgt.shape[1] != 2:
        fail(f"{what} must have shape (N,2). Got {tgt.shape}")
    if tgt.shape[0] != N:
        fail(f"{what} N mismatch: targets N={tgt.shape[0]} vs expected N={N}")
    ok(f"{what} shape OK: (N={N}, 2)")

def check_reasonable_scale(arr: np.ndarray, what: str, max_abs: float = 1e3) -> None:
    m = float(np.max(np.abs(arr)))
    if m > max_abs:
        fail(f"{what} values too large (max abs {m:.3g} > {max_abs}). Likely exploding.")
    ok(f"{what} scale OK (max abs {m:.3g})")

def min_pairwise_distance(points: np.ndarray) -> float:
    n = points.shape[0]
    if n < 2:
        return float("inf")
    d = points[:, None, :] - points[None, :, :]
    d2 = np.sum(d * d, axis=2)
    np.fill_diagonal(d2, np.inf)
    return float(np.sqrt(np.min(d2)))

def check_motion_smooth(traj: np.ndarray, what: str) -> None:
    step = np.linalg.norm(traj[1:] - traj[:-1], axis=2)  # (T-1,N)
    mean_step = float(np.mean(step))
    max_step = float(np.max(step))
    if max_step > 50 * max(1e-9, mean_step) and max_step > 1.0:
        warn(f"{what}: large jump (max={max_step:.3g}, mean={mean_step:.3g})")
    else:
        ok(f"{what}: smooth enough (mean={mean_step:.3g}, max={max_step:.3g})")

def check_collisions_sampled(traj: np.ndarray, what: str) -> None:
    T = traj.shape[0]
    sample = [0, T // 2, T - 1] if T >= 3 else list(range(T))
    worst = float("inf")
    for fi in sample:
        worst = min(worst, min_pairwise_distance(traj[fi]))
    if worst < 1e-4:
        warn(f"{what}: extreme overlap (min dist ~ {worst:.2e})")
    else:
        ok(f"{what}: min pairwise dist (sampled) = {worst:.3g}")


# ---------- Tests ----------
def test_part1() -> int:
    print("\n=== Part 1 Tests ===")
    assert_exists(P1_TRAJ, "Part1 trajectories")
    assert_exists(P1_TGT,  "Part1 targets")

    traj = load_npy(P1_TRAJ, "Part1 trajectories")
    T, N = check_traj_shape(traj, "Part1 trajectories")
    check_finite(traj, "Part1 trajectories")
    check_reasonable_scale(traj, "Part1 trajectories")

    tgt = load_npy(P1_TGT, "Part1 targets")
    check_targets_shape(tgt, N, "Part1 targets")
    check_finite(tgt, "Part1 targets")
    check_reasonable_scale(tgt, "Part1 targets")

    check_motion_smooth(traj, "Part1 motion")
    check_collisions_sampled(traj, "Part1 collisions")
    return N

def test_part2(n_expected: int | None) -> int:
    print("\n=== Part 2 Tests ===")
    assert_exists(P2_TRAJ, "Part2 trajectories")
    assert_exists(P2_TGT,  "Part2 targets")

    traj = load_npy(P2_TRAJ, "Part2 trajectories")
    T, N = check_traj_shape(traj, "Part2 trajectories")
    check_finite(traj, "Part2 trajectories")
    check_reasonable_scale(traj, "Part2 trajectories")

    tgt = load_npy(P2_TGT, "Part2 targets")
    check_targets_shape(tgt, N, "Part2 targets")
    check_finite(tgt, "Part2 targets")
    check_reasonable_scale(tgt, "Part2 targets")

    if n_expected is not None and N != n_expected:
        fail(f"Part2 N={N} does not match Part1 N={n_expected}")
    ok("Part2 N consistent")

    check_motion_smooth(traj, "Part2 motion")
    check_collisions_sampled(traj, "Part2 collisions")
    return N

def test_part3(n_expected: int | None) -> int:
    print("\n=== Part 3 Tests ===")
    assert_exists(P3_TRAJ, "Part3 trajectories")

    traj = load_npy(P3_TRAJ, "Part3 trajectories")
    T, N = check_traj_shape(traj, "Part3 trajectories")
    check_finite(traj, "Part3 trajectories")
    check_reasonable_scale(traj, "Part3 trajectories")

    if n_expected is not None and N != n_expected:
        fail(f"Part3 N={N} does not match expected N={n_expected}")
    ok("Part3 N consistent")

    check_motion_smooth(traj, "Part3 motion")
    check_collisions_sampled(traj, "Part3 collisions")
    return N


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--part", type=int, choices=[1, 2, 3], help="Run only one part")
    args = p.parse_args()

    failures = 0
    n1 = None
    n2 = None

    try:
        if args.part in (None, 1):
            n1 = test_part1()
        if args.part in (None, 2):
            n2 = test_part2(n1)
        if args.part in (None, 3):
            n_expected = n2 if n2 is not None else n1
            _ = test_part3(n_expected)
    except TestFail as e:
        print(f"\n[FAIL] {e}")
        failures += 1
    except Exception as e:
        print(f"\n[ERROR] {type(e).__name__}: {e}")
        failures += 1

    if failures == 0:
        print("\nALL TESTS PASSED ✅")
        sys.exit(0)
    print("\nSOME TESTS FAILED ❌")
    sys.exit(1)

if __name__ == "__main__":
    main()
