import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def inspect_npy(path: Path, description: str) -> None:
    print("=" * 60)
    print(f"FILE: {path}")
    print(f"PURPOSE: {description}")
    data = np.load(path)
    print(f"SHAPE: {data.shape}")
    print(f"DTYPE: {data.dtype}")

    # small preview (safe)
    if data.ndim >= 2:
        print("SAMPLE [0, :5]:")
        print(data[0, :5])
    else:
        print("SAMPLE [:10]:")
        print(data[:10])

    print("=" * 60)
    print()


# -----------------------------
# PART 1
# -----------------------------
inspect_npy(
    ROOT / "out" / "sub1" / "trajectories_part1.npy",
    "Drone trajectories for Part 1 (time, drone_id, x/y)",
)

inspect_npy(
    ROOT / "out" / "sub1" / "targets_part1.npy",
    "Final target positions for handwritten name",
)

# -----------------------------
# PART 2
# -----------------------------
inspect_npy(
    ROOT / "out" / "sub2" / "trajectories_part2.npy",
    "Drone trajectories for Part 2 (name → HAPPY NEW YEAR)",
)

inspect_npy(
    ROOT / "out" / "sub2" / "targets_part2.npy",
    "Final target positions for HAPPY NEW YEAR outline",
)

# -----------------------------
# PART 3
# -----------------------------
inspect_npy(
    ROOT / "out" / "sub3" / "trajectories_part3_carshape.npy",
    "Drone trajectories following car contour over video",
)

print("All .npy files loaded successfully ✅")
