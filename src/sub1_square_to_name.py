from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# ============================================================
# CONFIG (one place for all knobs)
# ============================================================
@dataclass(frozen=True)
class Config:
    # runtime behavior
    show_animation: bool = True
    save_mp4: bool = False          # flip True only for final export
    mp4_fps: int = 30

    # drones / shape
    n_drones: int = 280
    shape_scale: float = 3.0

    # simulation timing
    dt: float = 0.01
    hold_seconds: float = 2.0
    move_seconds: float = 12.0

    # dynamics params
    m: float = 1.0
    kp: float = 3.0 #proportional gain
    kd: float = 6.0
    vmax: float = 2.0
    krep: float = 0.02
    rsafe: float = 0.10

    # repulsion safety (prevents blow-ups)
    repulsion_eps: float = 1e-6
    repulsion_clip: float = 200.0   # clamp per-pair contribution magnitude (stability)

    # image extraction
    block_size: int = 31
    C: int = 5
    close_ksize: int = 3
    min_area: int = 300
    max_width: int = 1200
    fps_pool: int = 20000
    seed: int = 0


CFG = Config()


# -----------------------------
# Utilities
# -----------------------------
def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
# Check if out folder exists

def find_project_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "requirements.txt").exists() or (p / "README.md").exists():
            return p
    return start.parent
# Find project root to then find image


def keep_components_area_or_span(bw: np.ndarray, min_area: int = 500, min_span: int = 120) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    out = np.zeros_like(bw)
    for k in range(1, num):
        area = int(stats[k, cv2.CC_STAT_AREA])
        w = int(stats[k, cv2.CC_STAT_WIDTH])
        h = int(stats[k, cv2.CC_STAT_HEIGHT])
        if area >= min_area or max(w, h) >= min_span:
            out[labels == k] = 255
    return out
#deletes all little things in image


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
    return bw[y0 : y1 + 1, x0 : x1 + 1]
#cuts image to stay only name

def remove_outliers_radius(pts: np.ndarray, z: float = 3.0) -> np.ndarray:
    c = np.median(pts, axis=0)
    d = np.linalg.norm(pts - c, axis=1)
    med = np.median(d)
    mad = np.median(np.abs(d - med)) + 1e-12
    keep = d <= (med + z * 1.4826 * mad)
    return pts[keep]
#removes extra no needed points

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
# k points to place drones correctly

# -----------------------------
# Step 1: Image -> shape points
# -----------------------------

#imeage read - > resize if its big -> black and white -> writngs bacome 1 pixel. - > namemask skeleeton
def extract_shape_points_skeleton(
    image_path: str,
    n_points: int,
    block_size: int,
    C: int,
    close_ksize: int,
    min_area: int,
    seed: int,
    max_width: int,
    fps_pool: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    h, w = img.shape
    if w > max_width:
        scale = max_width / float(w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    bw = cv2.adaptiveThreshold(#დეტექცია
        img,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        C,
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)
    bw = cv2.medianBlur(bw, 3)

    bw = keep_components_area_or_span(bw, min_area=min_area, min_span=120)
    bw = crop_to_content(bw, pad=10)

    # Skeletonize (morphological)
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
        raise ValueError(f"Not enough skeleton pixels ({pts.shape[0]}) for n_points={n_points}.")

    if pts.shape[0] > fps_pool:
        rng = np.random.default_rng(seed)
        pts = pts[rng.choice(pts.shape[0], size=fps_pool, replace=False)]

    pts = remove_outliers_radius(pts, z=2.0)
    pts_sampled = farthest_point_sampling(pts, n_points, seed=seed)
    return pts_sampled, bw, skel

#centrshi gadadis yvela wertili
def normalize_points(points: np.ndarray, scale_to: float) -> np.ndarray:
    c = points.mean(axis=0)#ყველას ცენტროიდ
    r = points - c#თითო წერტილს აკლებს ცენტროიდს
    max_norm = float(np.max(np.linalg.norm(r, axis=1)))
    if max_norm < 1e-12:
        raise ValueError("Degenerate shape points.")
    r = (r / max_norm) * scale_to
    r[:, 1] *= -1.0
    return r

#initial spot like square
def init_drones_small_square_corner(
    n: int,
    side: float = 1.0,
    corner: tuple[float, float] = (-3.2, 1.2),
) -> np.ndarray:
    k = int(math.ceil(math.sqrt(n)))
    xs = np.linspace(corner[0], corner[0] + side, k)
    ys = np.linspace(corner[1] - side, corner[1], k)
    grid = np.array([(x, y) for y in ys for x in xs], dtype=float)
    return grid[:n]

#titoeuli drois minicheba poziciastan
def hungarian_assignment(cost: np.ndarray) -> np.ndarray:
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore
#minimal effort + n drone n postion n->n
        r, c = linear_sum_assignment(cost) #index and positions
        out = np.empty(cost.shape[0], dtype=int)
        out[r] = c
        return out
    except Exception: #if not
        n = cost.shape[0]
        used = np.zeros(n, dtype=bool)
        assign = np.empty(n, dtype=int)
        for i in range(n):
            masked = np.where(used, np.inf, cost[i])
            j = int(np.argmin(masked))
            assign[i] = j
            used[j] = True
        return assign


# --------------------------
# Dynamics
# --------------------------
#controls max speed
def v_saturate(v: np.ndarray, vmax: float) -> np.ndarray:
    speed = np.linalg.norm(v, axis=1, keepdims=True)
    scale = np.ones_like(speed)
    mask = speed > 1e-12
    scale[mask] = np.minimum(1.0, vmax / speed[mask])
    return v * scale

#if 2 drones are near , collision avoidance
def repulsion_forces(
    x: np.ndarray,
    krep: float,
    rsafe: float,
    eps: float,
    clip: float,
) -> np.ndarray:
    """
    Same O(N^2) repulsion, but safer:
    - eps avoids division by 0
    - clip avoids insane force spikes when two points get extremely close
    """
    dx = x[:, None, :] - x[None, :, :] # yvelas sxvaoba
    dist2 = np.sum(dx * dx, axis=2) + eps
    dist = np.sqrt(dist2) #maznilebi
    np.fill_diagonal(dist, np.inf)

    mask = dist < rsafe
    inv_dist3 = np.zeros_like(dist)
    inv_dist3[mask] = 1.0 / (dist[mask] ** 3)  #repulsion

    contrib = dx * inv_dist3[:, :, None]  # (N,N,2)
    # clip each pair contribution (stability boost)
    contrib = np.clip(contrib, -clip, clip)

    f = krep * np.sum(contrib, axis=1)
    return f

#xdot vdot returns
def rhs(t: float, x: np.ndarray, v: np.ndarray, targets: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    _ = t
    xdot = v_saturate(v, cfg.vmax)
    frep = repulsion_forces(
        x,
        krep=cfg.krep,
        rsafe=cfg.rsafe,
        eps=cfg.repulsion_eps,
        clip=cfg.repulsion_clip,
    )
    vdot = (1.0 / cfg.m) * (cfg.kp * (targets - x) + frep - cfg.kd * v)
    return xdot, vdot

#runge-kutta4 method
def rk4_step(
    t: float,
    x: np.ndarray,
    v: np.ndarray,
    dt: float,
    targets: np.ndarray,
    cfg: Config,
) -> tuple[np.ndarray, np.ndarray]:
    k1x, k1v = rhs(t, x, v, targets, cfg)
    k2x, k2v = rhs(t + 0.5 * dt, x + 0.5 * dt * k1x, v + 0.5 * dt * k1v, targets, cfg)
    k3x, k3v = rhs(t + 0.5 * dt, x + 0.5 * dt * k2x, v + 0.5 * dt * k2v, targets, cfg)
    k4x, k4v = rhs(t + dt, x + dt * k3x, v + dt * k3v, targets, cfg)

    x_next = x + (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
    v_next = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    return x_next, v_next


def simulate(
    x0: np.ndarray,
    v0: np.ndarray,
    targets: np.ndarray,
    cfg: Config,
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
        x, v = rk4_step(t, x, v, dt, targets, cfg)
        t += dt
        traj[k] = x

    return traj


# --------------------------
# Animation: show + optional MP4 save
# --------------------------
def animate_show_and_optional_save(
    traj: np.ndarray,
    targets: np.ndarray,
    title: str,
    mp4_path: Path,
    fps: int,
    zoom_margin: float = 0.20,
    show: bool = True,
    save_mp4: bool = False,
) -> None:
    Tsteps, _, _ = traj.shape
    fig, ax = plt.subplots(figsize=(8, 5))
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

    ax.scatter(targets[:, 0], targets[:, 1], s=6, alpha=0.18)
    scat = ax.scatter(traj[0, :, 0], traj[0, :, 1], s=18)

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


def min_pairwise_distance(points: np.ndarray) -> float:
    dx = points[:, None, :] - points[None, :, :]
    d2 = np.sum(dx * dx, axis=2)
    np.fill_diagonal(d2, np.inf)
    return float(np.sqrt(np.min(d2)))


# ============================================================
# MAIN (Part 1)
# ============================================================
if __name__ == "__main__":
    PROJECT_ROOT = find_project_root(Path(__file__).resolve())

    IMAGE_PATH = PROJECT_ROOT / "data" / "sub1" / "name.jpg"
    OUT_DIR = PROJECT_ROOT / "out" / "sub1"
    ensure_dir(OUT_DIR)

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Cannot find image at: {IMAGE_PATH}")

    pts, bw, skel = extract_shape_points_skeleton(
        str(IMAGE_PATH),
        n_points=CFG.n_drones,
        block_size=CFG.block_size,
        C=CFG.C,
        close_ksize=CFG.close_ksize,
        min_area=CFG.min_area,
        seed=CFG.seed,
        max_width=CFG.max_width,
        fps_pool=CFG.fps_pool,
    )
    name_offsets = normalize_points(pts, scale_to=CFG.shape_scale)

    x0 = init_drones_small_square_corner(CFG.n_drones, side=1.0, corner=(-3.2, 1.2))
    v0 = np.zeros((CFG.n_drones, 2), dtype=float)

    cost = np.sum((x0[:, None, :] - name_offsets[None, :, :]) ** 2, axis=2)
    assign = hungarian_assignment(cost)
    targets = name_offsets[assign]

    hold_frames = int(CFG.hold_seconds / CFG.dt)
    traj_hold = np.repeat(x0[None, :, :], hold_frames, axis=0)

    traj_move = simulate(x0, v0, targets, CFG, dt=CFG.dt, t_end=CFG.move_seconds)
    traj = np.concatenate([traj_hold, traj_move], axis=0)

    # Required outputs
    np.save(OUT_DIR / "trajectories_part1.npy", traj)
    np.save(OUT_DIR / "targets_part1.npy", targets)

    # Helpful debug artifacts
    cv2.imwrite(str(OUT_DIR / "name_mask.png"), bw)
    cv2.imwrite(str(OUT_DIR / "name_skeleton.png"), skel)

    # quick sanity prints (nice for graders + you)
    print(f"N drones: {CFG.n_drones}")
    print(f"Trajectory shape: {traj.shape}  (T, N, 2)")
    print(f"Final min pairwise distance: {min_pairwise_distance(traj[-1]):.4f}")

    # Visualization: always show; only save MP4 if CFG.save_mp4=True
    animate_show_and_optional_save(
        traj,
        targets,
        title="Part 1: Small square → Handwritten name (2D)",
        mp4_path=OUT_DIR / "part1_animation.mp4",
        fps=CFG.mp4_fps,
        zoom_margin=0.20,
        show=CFG.show_animation,
        save_mp4=CFG.save_mp4,
    )

    print("Saved:")
    print(" -", OUT_DIR / "trajectories_part1.npy")
    print(" -", OUT_DIR / "targets_part1.npy")
    print(" -", OUT_DIR / "name_mask.png")
    print(" -", OUT_DIR / "name_skeleton.png")
    if CFG.save_mp4:
        print(" -", OUT_DIR / "part1_animation.mp4")
