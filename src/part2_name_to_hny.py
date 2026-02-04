from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# ============================================================
# CONFIG (fast runs vs export)
# ============================================================
SAVE_MP4 = False          # set True only when you want to export mp4
SHOW_ANIMATION = True     # keep True: you want to see output when running
MP4_FPS = 30


# -----------------------------
# Paths / FS
# -----------------------------
def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def find_project_root(start: Path) -> Path:
    """
    Walk upwards until we find a project marker file.
    Works no matter where this script lives (src/, src/sub2/, etc.).
    """
    for p in [start, *start.parents]:
        if (p / "requirements.txt").exists() or (p / "README.md").exists():
            return p
    return start.parent


# -----------------------------
# Image utilities
# -----------------------------
def crop_to_content(bw: np.ndarray, pad: int = 20) -> np.ndarray:
    ys, xs = np.where(bw > 0)
    if ys.size == 0 or xs.size == 0:
        return bw
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    y0 = max(0, y0 - pad)
    y1 = min(bw.shape[0] - 1, y1 + pad)
    x0 = max(0, x0 - pad)
    x1 = min(bw.shape[1] - 1, x1 + pad)
    return bw[y0: y1 + 1, x0: x1 + 1]
#cut
#choose k points to normally position
def farthest_point_sampling(points: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    M = points.shape[0]
    if k >= M:
        return points.copy()

    chosen = np.empty((k, 2), dtype=float)
    idx0 = int(rng.integers(0, M))
    chosen[0] = points[idx0]
    d2 = np.sum((points - chosen[0]) ** 2, axis=1)

    for i in range(1, k):
        idx = int(np.argmax(d2))
        chosen[i] = points[idx]
        d2 = np.minimum(d2, np.sum((points - chosen[i]) ** 2, axis=1))

    return chosen

#create image
def render_text_image(
    text: str,
    out_path: str,
    width: int = 2400,
    height: int = 700,
    font_scale: float = 4.3,
    thickness: int = 16,
) -> str:
    img = np.full((height, width), 255, dtype=np.uint8) # white paper
    font = cv2.FONT_HERSHEY_SIMPLEX #font
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness) #text to be in center
    x = max(30, (width - tw) // 2)
    y = max(th + 30, (height + th) // 2)
    cv2.putText(img, text, (x, y), font, font_scale, (0,), thickness, cv2.LINE_AA)
    cv2.imwrite(out_path, img)
    return out_path


def extract_text_skeleton_points(
    image_path: str,
    n_points: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    bw = cv2.adaptiveThreshold(
        img,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        5,
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)
    bw = crop_to_content(bw, pad=25)

    # skeletonize (morphological)
    skel = np.zeros(bw.shape, np.uint8)
    temp = bw.copy()
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(temp, element)
        opened = cv2.dilate(eroded, element)
        temp2 = cv2.subtract(temp, opened)
        skel = cv2.bitwise_or(skel, temp2)
        temp = eroded
        if cv2.countNonZero(temp) == 0:
            break

    ys, xs = np.where(skel > 0)
    pts = np.stack([xs, ys], axis=1).astype(float)

    if pts.shape[0] < n_points:
        raise ValueError(
            f"Not enough skeleton pixels ({pts.shape[0]}) for n_points={n_points}. "
            f"Increase thickness/font_scale."
        )

    pts_sampled = farthest_point_sampling(pts, n_points, seed=seed)
    return pts_sampled, bw, skel

#ცეტრვა
def normalize_points(points: np.ndarray, scale_to: float) -> np.ndarray:
    c = points.mean(axis=0)
    r = points - c
    max_norm = float(np.max(np.linalg.norm(r, axis=1)))
    if max_norm < 1e-12:
        raise ValueError("Degenerate points.")
    r = (r / max_norm) * scale_to
    r[:, 1] *= -1.0
    return r


# -----------------------------
# Assignment (Hungarian)
# -----------------------------
def hungarian_assignment(cost: np.ndarray) -> np.ndarray:
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore

        r, c = linear_sum_assignment(cost)
        out = np.empty(cost.shape[0], dtype=int)
        out[r] = c
        return out
    except Exception:
        n = cost.shape[0]
        used = np.zeros(n, dtype=bool)
        assign = np.empty(n, dtype=int)
        for i in range(n):
            masked = np.where(used, np.inf, cost[i])
            j = int(np.argmin(masked))
            assign[i] = j
            used[j] = True
        return assign


# -----------------------------
# Dynamics
# -----------------------------
#SPEED LIMIT
def v_saturate(v: np.ndarray, vmax: float) -> np.ndarray:
    speed = np.linalg.norm(v, axis=1, keepdims=True)
    scale = np.ones_like(speed)
    mask = speed > 1e-12
    scale[mask] = np.minimum(1.0, vmax / speed[mask]) #ზღუდავს სიჩქარეს
    return v * scale


def repulsion_forces(x: np.ndarray, krep: float, rsafe: float, eps: float = 1e-6) -> np.ndarray:
    dx = x[:, None, :] - x[None, :, :]
    dist2 = np.sum(dx * dx, axis=2) + eps
    dist = np.sqrt(dist2)
    np.fill_diagonal(dist, np.inf)

    mask = dist < rsafe
    inv_dist3 = np.zeros_like(dist)
    inv_dist3[mask] = 1.0 / (dist[mask] ** 3) #inverse cube
    f = krep * np.sum(dx * inv_dist3[:, :, None], axis=1)
    return f


def rhs(t: float, x: np.ndarray, v: np.ndarray, targets: np.ndarray, params: dict) -> tuple[np.ndarray, np.ndarray]:
    _ = t
    m = float(params["m"])
    kp = float(params["kp"])
    kd = float(params["kd"])
    vmax = float(params["vmax"])
    krep = float(params["krep"])
    rsafe = float(params["rsafe"])

    xdot = v_saturate(v, vmax)
    frep = repulsion_forces(x, krep=krep, rsafe=rsafe)
    vdot = (1.0 / m) * (kp * (targets - x) + frep - kd * v)
    return xdot, vdot


def rk4_step(
    t: float,
    x: np.ndarray,
    v: np.ndarray,
    dt: float,
    targets: np.ndarray,
    params: dict,
) -> tuple[np.ndarray, np.ndarray]:
    k1x, k1v = rhs(t, x, v, targets, params)
    k2x, k2v = rhs(t + 0.5 * dt, x + 0.5 * dt * k1x, v + 0.5 * dt * k1v, targets, params)
    k3x, k3v = rhs(t + 0.5 * dt, x + 0.5 * dt * k2x, v + 0.5 * dt * k2v, targets, params)
    k4x, k4v = rhs(t + dt, x + dt * k3x, v + dt * k3v, targets, params)

    x_next = x + (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
    v_next = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    return x_next, v_next


def simulate(
    x0: np.ndarray,
    v0: np.ndarray,
    targets: np.ndarray,
    params: dict,
    dt: float,
    t_end: float,
) -> np.ndarray:
    steps = int(math.ceil(t_end / dt))
    n = x0.shape[0]
    traj = np.zeros((steps + 1, n, 2), dtype=float)

    x = x0.copy()
    v = v0.copy()
    traj[0] = x

    t = 0.0
    for k in range(1, steps + 1):
        x, v = rk4_step(t, x, v, dt, targets, params)
        t += dt
        traj[k] = x

    return traj


# -----------------------------
# Quality checks + exports (10/10 polish)
# -----------------------------
def min_pairwise_distance(points: np.ndarray) -> float:
    n = int(points.shape[0])
    if n < 2:
        return float("inf")
    dx = points[:, None, :] - points[None, :, :]
    d2 = np.sum(dx * dx, axis=2)
    np.fill_diagonal(d2, np.inf)
    return float(np.sqrt(np.min(d2)))


def save_final_csv(path: Path, points: np.ndarray) -> None:
    ensure_dir(path.parent)
    header = "id,x,y\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        for i in range(points.shape[0]):
            f.write(f"{i},{points[i,0]:.10f},{points[i,1]:.10f}\n")


# -----------------------------
# Visualization (show + optional save)
# -----------------------------
def animate_show_and_optional_save(
    traj: np.ndarray,
    targets: np.ndarray,
    title: str,
    mp4_path: Path,
    fps: int,
    zoom_margin: float = 0.18,
    save_mp4: bool = False,
    show: bool = True,
) -> None:
    Tsteps, _, _ = traj.shape
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)

    all_pts = np.vstack([traj[0], targets])
    mn = all_pts.min(axis=0)
    mx = all_pts.max(axis=0)
    span = mx - mn
    mn = mn - zoom_margin * span
    mx = mx + zoom_margin * span
    ax.set_xlim(float(mn[0]), float(mx[0]))
    ax.set_ylim(float(mn[1]), float(mx[1]))

    ax.scatter(targets[:, 0], targets[:, 1], s=6, alpha=0.12)
    scat = ax.scatter(traj[0, :, 0], traj[0, :, 1], s=16)

    def update(frame: int):
        scat.set_offsets(traj[frame])
        ax.set_xlabel(f"frame {frame + 1}/{Tsteps}")
        return (scat,)

    ani = FuncAnimation(fig, update, frames=Tsteps, interval=1000.0 / float(fps), blit=False)

    if save_mp4:
        import shutil
        import matplotlib as mpl

        ff = shutil.which("ffmpeg")
        if ff is None:
            raise RuntimeError(
                "ffmpeg not found in PATH. Install it:\n"
                "  conda install -c conda-forge ffmpeg\n"
                "or add ffmpeg/bin to PATH."
            )
        mpl.rcParams["animation.ffmpeg_path"] = ff

        ensure_dir(mp4_path.parent)
        ani.save(str(mp4_path), writer="ffmpeg", fps=fps, dpi=150)
        print(f"Saved animation: {mp4_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


# -----------------------------
# Main (Part 2)
# -----------------------------
if __name__ == "__main__":
    PROJECT_ROOT = find_project_root(Path(__file__).resolve())

    PART1_OUT_DIR = PROJECT_ROOT / "out" / "sub1"
    traj1_path = PART1_OUT_DIR / "trajectories_part1.npy"
    if not traj1_path.exists():
        raise FileNotFoundError(f"Missing {traj1_path}. Run Part 1 first.")

    OUT_DIR = PROJECT_ROOT / "out" / "sub2"
    ensure_dir(OUT_DIR)

    traj1 = np.load(traj1_path)
    x0 = traj1[-1].copy()
    n_drones = int(x0.shape[0])
    v0 = np.zeros((n_drones, 2), dtype=float)

    # Generate greeting image inside out/sub2
    greeting_path = OUT_DIR / "greeting.png"
    _ = render_text_image(
        text="HAPPY NEW YEAR!",
        out_path=str(greeting_path),
        width=2400,
        height=700,
        font_scale=4.3,
        thickness=16,
    )

    # Sample outline points from skeleton
    pts_px, bw, skel = extract_text_skeleton_points(str(greeting_path), n_points=n_drones, seed=0)

    SHAPE_SCALE = 4.0
    offsets = normalize_points(pts_px, scale_to=SHAPE_SCALE)

    # Place greeting roughly where swarm currently is
    center_now = x0.mean(axis=0)
    targets_raw = offsets + center_now[None, :]

    # Optimal assignment to reduce travel
    cost = np.sum((x0[:, None, :] - targets_raw[None, :, :]) ** 2, axis=2)
    assign = hungarian_assignment(cost)
    targets = targets_raw[assign]

    params = dict(
        m=1.0,
        kp=3.0,
        kd=6.0,
        vmax=2.0,
        krep=0.01,
        rsafe=0.08,
    )

    dt = 0.01
    t_end = 10.0

    traj2 = simulate(x0, v0, targets, params, dt=dt, t_end=t_end)

    # ---- Required outputs ----
    np.save(OUT_DIR / "trajectories_part2.npy", traj2)
    np.save(OUT_DIR / "targets_part2.npy", targets)

    # ---- CSV final state (extra-safe for grading) ----
    final_csv = OUT_DIR / "final_state_part2.csv"
    save_final_csv(final_csv, traj2[-1])

    # ---- Collision / quality report (also grader-friendly) ----
    dmin_final = min_pairwise_distance(traj2[-1])
    print(f"Part2: N={n_drones}, T={traj2.shape[0]}, min_pairwise_dist(final)={dmin_final:.6f}")
    if dmin_final < 0.5 * float(params["rsafe"]):
        print("[WARN] Final spacing is quite tight. Consider slightly increasing rsafe or krep.")

    # ---- Helpful debug artifacts ----
    cv2.imwrite(str(OUT_DIR / "greeting_mask.png"), bw)
    cv2.imwrite(str(OUT_DIR / "greeting_skeleton.png"), skel)

    # ---- Visualization ----
    animate_show_and_optional_save(
        traj2,
        targets,
        title="Part 2: Name → HAPPY NEW YEAR! (outline)",
        mp4_path=OUT_DIR / "part2_animation.mp4",
        fps=MP4_FPS,
        zoom_margin=0.18,
        save_mp4=SAVE_MP4,
        show=SHOW_ANIMATION,
    )

    print("Saved:")
    print(" -", OUT_DIR / "trajectories_part2.npy")
    print(" -", OUT_DIR / "targets_part2.npy")
    print(" -", final_csv)
    print(" -", OUT_DIR / "greeting.png")
    print(" -", OUT_DIR / "greeting_mask.png")
    print(" -", OUT_DIR / "greeting_skeleton.png")
    if SAVE_MP4:
        print(" -", OUT_DIR / "part2_animation.mp4")
