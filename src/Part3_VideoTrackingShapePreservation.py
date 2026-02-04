from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


"""
============================================================
SUB-PROBLEM 3
Part2 HOLD -> FLY TO CAR -> BECOME CAR SHAPE -> FOLLOW
(REAL video background + stable contour sampling)
============================================================
"""

# ============================================================
# EXPORT CONFIG
# ============================================================
SHOW_ANIMATION = True                 # keep True -> you see output window
SAVE_OVERLAY_MP4 = False              # writes overlay_sub3.mp4 using OpenCV (recommended)
SAVE_MATPLOTLIB_MP4 = False          # writes part3_animation.mp4 via matplotlib+ffmpeg (optional)
MP4_FPS = 30                         # used for matplotlib mp4; overlay uses video fps


# -----------------------------
# CONFIG
# -----------------------------
HOLD_SECONDS = 1.2
JOIN_SECONDS = 2.0

# dynamics
DT_FALLBACK = 1.0 / 30.0
K_POS = 34.0
K_VEL = 16.0
K_DAMP = 7.0
V_MAX = 3.6

# tracking / segmentation (segment NON-GREEN)
HSV_GREEN_LO = (35, 60, 60)
HSV_GREEN_HI = (85, 255, 255)

MIN_AREA = 700
MORPH_K = 9
EMA_ALPHA = 0.35

# world mapping for overlay (tune if needed)
WX_MIN, WX_MAX = -4.0, 4.0
WY_MIN, WY_MAX = -2.0, 2.0

# shape sampling
SMOOTH_CONTOUR = True
RESAMPLE_N = None   # None => use N drones

# stable ordering tuning
SHIFT_SEARCH_STRIDE = 5
SHIFT_SEARCH_WINDOW = 80
USE_PREDICT_CENTER = True
PREDICT_TIME = 0.12

# collision avoidance (ADD)
K_REP = 0.06          # repulsion strength
R_SAFE = 0.10         # safety distance in WORLD units (tune 0.08–0.15)
REP_EPS = 1e-6

# -----------------------------
# Paths / FS
# -----------------------------
def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def find_project_root(start: Path) -> Path:
    """
    Walk upwards until we find a project marker file.
    Works no matter where this script lives (src/, src/sub3/, etc.).
    """
    for p in [start, *start.parents]:
        if (p / "requirements.txt").exists() or (p / "README.md").exists():
            return p
    return start.parent


# -----------------------------
# Helpers
# -----------------------------
def ema_smooth(x: np.ndarray, alpha: float) -> np.ndarray:
    y = x.copy()
    for i in range(1, x.shape[0]):
        y[i] = alpha * x[i] + (1.0 - alpha) * y[i - 1]
    return y
#ხდის გლუვს წინა დროის მონკავეთიდან გამომდინარე yi​=αxi​+(1−α)yi−1​

def fill_missing_track(centers: np.ndarray) -> np.ndarray:
    out = centers.copy()

    last = None
    for i in range(out.shape[0]):
        if np.isfinite(out[i, 0]) and np.isfinite(out[i, 1]):
            last = out[i].copy()
        else:
            if last is not None:
                out[i] = last

    last = None
    for i in range(out.shape[0] - 1, -1, -1):
        if np.isfinite(out[i, 0]) and np.isfinite(out[i, 1]):
            last = out[i].copy()
        else:
            if last is not None:
                out[i] = last

    if not np.isfinite(out).all():
        raise ValueError("Tracking failed: no detections at all.")
    return out
#ობიექტის პოზიიცია თუ არსებობს იმ კადრში

def px_to_world_pts(pxy: np.ndarray, W: int, H: int) -> np.ndarray:
    xn = pxy[:, 0] / float(W)
    yn = pxy[:, 1] / float(H)
    wx = WX_MIN + xn * (WX_MAX - WX_MIN)
    wy = WY_MAX - yn * (WY_MAX - WY_MIN)
    return np.stack([wx, wy], axis=1)
#tracking ობიექტის და კოორდინატები გადაყავს xy ზე

def world_to_px_pts(wxy: np.ndarray, W: int, H: int) -> np.ndarray:
    xn = (wxy[:, 0] - WX_MIN) / (WX_MAX - WX_MIN)
    yn = (WY_MAX - wxy[:, 1]) / (WY_MAX - WY_MIN)
    px = xn * float(W)
    py = yn * float(H)
    return np.stack([px, py], axis=1)
#პიქელებად გადაყავს რომ სწორად დაიხატოს ამათუიმ დროში

def limit_speed(v: np.ndarray, vmax: float) -> np.ndarray:
    s = np.linalg.norm(v, axis=1, keepdims=True)
    scale = np.minimum(1.0, vmax / (s + 1e-12))
    return v * scale

def repulsion_forces(x: np.ndarray, krep: float, rsafe: float, eps: float = 1e-6) -> np.ndarray:
    """
    Pairwise repulsion: pushes drones apart when closer than rsafe.
    x: (N,2) world positions
    returns: (N,2) repulsion force
    """
    dx = x[:, None, :] - x[None, :, :]          # (N,N,2)
    dist2 = np.sum(dx * dx, axis=2) + eps       # (N,N)
    dist = np.sqrt(dist2)
    np.fill_diagonal(dist, np.inf)

    mask = dist < rsafe
    inv_dist3 = np.zeros_like(dist)
    inv_dist3[mask] = 1.0 / (dist[mask] ** 3)

    frep = krep * np.sum(dx * inv_dist3[:, :, None], axis=1)  # (N,2)
    return frep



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
# Contour -> N evenly spaced points (pixel space)
# -----------------------------
def resample_closed_polyline(points: np.ndarray, n: int) -> np.ndarray:
    if points.shape[0] < 3:
        raise ValueError("Contour too small.")

    p = np.vstack([points, points[0]])
    seg = np.linalg.norm(p[1:] - p[:-1], axis=1)
    L = float(np.sum(seg))
    if L < 1e-9:
        return np.repeat(points[:1], n, axis=0)

    s = np.cumsum(np.hstack([[0.0], seg]))
    t = np.linspace(0.0, L, n, endpoint=False)

    out = np.zeros((n, 2), dtype=float)
    j = 0
    for i in range(n):
        while j + 1 < s.size and s[j + 1] < t[i]:
            j += 1
        u = (t[i] - s[j]) / (seg[j] + 1e-12)
        out[i] = (1.0 - u) * p[j] + u * p[j + 1]
    return out
#n წერტილს აწყობს კონტურის გარშემო

def extract_car_contour_points_px(frame_bgr: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    green = cv2.inRange(hsv, np.array(HSV_GREEN_LO, np.uint8), np.array(HSV_GREEN_HI, np.uint8))
    mask = cv2.bitwise_not(green)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_K, MORPH_K))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise ValueError("No contour")

    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < float(MIN_AREA):
        raise ValueError("Contour too small")

    if SMOOTH_CONTOUR:
        eps = 0.0018 * cv2.arcLength(c, True)
        c = cv2.approxPolyDP(c, eps, True)

    pts = c.reshape(-1, 2).astype(float)

    M = cv2.moments(c)
    if abs(M["m00"]) > 1e-12:
        cx = float(M["m10"] / M["m00"])
        cy = float(M["m01"] / M["m00"])
    else:
        cx = float(np.mean(pts[:, 0]))
        cy = float(np.mean(pts[:, 1]))

    pts_res = resample_closed_polyline(pts, n)
    return pts_res, np.array([cx, cy], dtype=float)
#მანქანის ფორმაზე უზრონელყოფა

def best_cyclic_shift(prev: np.ndarray, curr: np.ndarray) -> int:
    n = prev.shape[0]
    stride = max(1, SHIFT_SEARCH_STRIDE)
    idx = np.arange(0, n, stride, dtype=int)

    prev_s = prev[idx]
    best_s = 0
    best_val = float("inf")

    w = min(SHIFT_SEARCH_WINDOW, n // 2)
    for s in range(-w, w + 1, stride):
        rolled = np.roll(curr, s, axis=0)[idx]
        val = float(np.sum((prev_s - rolled) ** 2))
        if val < best_val:
            best_val = val
            best_s = s
    return best_s
#დრონეიბ მოულოდნელად მოძრაობას აგვარებენ

# -----------------------------
# Dynamics step
# -----------------------------
#explicit Euler (for speed )
def step_dynamics(
    x: np.ndarray,
    v: np.ndarray,
    target: np.ndarray,
    target_v: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    frep = repulsion_forces(x, krep=K_REP, rsafe=R_SAFE, eps=REP_EPS)
    force = K_POS * (target - x) + K_VEL * (target_v - v) + frep - K_DAMP * v
    v = v + dt * force
    v = limit_speed(v, V_MAX)
    x = x + dt * v
    return x, v
#ანახლებს სიჩქარეს
#იყენებს მიმდინარე კადრის ინფომარფაციას და ა

# -----------------------------
# Save overlay video (no ffmpeg needed)
# -----------------------------
def save_overlay_video(
    out_path: Path,
    frames_bgr: list[np.ndarray],
    traj_world: np.ndarray,
    centers_px: np.ndarray,
    W: int,
    H: int,
    fps: float,
) -> None:
    ensure_dir(out_path.parent)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter failed. Try installing opencv-python properly.")

    for k in range(len(frames_bgr)):
        fr = frames_bgr[k].copy()

        pts_px = world_to_px_pts(traj_world[k], W, H).astype(int)
        for p in pts_px:
            cv2.circle(fr, (int(p[0]), int(p[1])), 3, (0, 0, 255), -1)  # red drones

        c = centers_px[k]
        cv2.circle(fr, (int(c[0]), int(c[1])), 6, (255, 255, 255), -1)  # white car center

        writer.write(fr)

    writer.release()


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    PROJECT_ROOT = find_project_root(Path(__file__).resolve())

    VIDEO_PATH = PROJECT_ROOT / "data" / "sub3" / "Part3_InputVideo_ObjectTracking.mp4"
    if not VIDEO_PATH.exists():
        alt = PROJECT_ROOT / "Part3_InputVideo_ObjectTracking.mp4"
        if alt.exists():
            VIDEO_PATH = alt
        else:
            raise FileNotFoundError(f"Missing video: {VIDEO_PATH}")

    PART2_OUT_DIR = PROJECT_ROOT / "out" / "sub2"
    PART2_TGT = PART2_OUT_DIR / "targets_part2.npy"
    if not PART2_TGT.exists():
        raise FileNotFoundError(f"Missing {PART2_TGT} (run Part2 first).")

    OUT_DIR = PROJECT_ROOT / "out" / "sub3"
    ensure_dir(OUT_DIR)

    x_part2 = np.load(PART2_TGT).astype(float)
    N = x_part2.shape[0]
    nshape = int(RESAMPLE_N) if RESAMPLE_N is not None else int(N)

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1e-6:
        fps = 30.0
    dt = 1.0 / fps if fps > 1e-6 else DT_FALLBACK

    ok, frame0 = cap.read()
    if not ok or frame0 is None:
        raise RuntimeError("Cannot read first frame")
    H, W = frame0.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    frames: list[np.ndarray] = []
    car_pts_px_list: list[np.ndarray] = []
    car_center_px_list: list[np.ndarray] = []

    last_pts = None
    last_center = None

    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break

        frames.append(fr.copy())

        try:
            pts_px, c_px = extract_car_contour_points_px(fr, nshape)
            if last_pts is not None:
                s = best_cyclic_shift(last_pts, pts_px)
                pts_px = np.roll(pts_px, s, axis=0)
            last_pts = pts_px
            last_center = c_px
        except Exception:
            if last_pts is None or last_center is None:
                last_center = np.array([W / 2.0, H / 2.0], dtype=float)
                theta = np.linspace(0, 2 * np.pi, nshape, endpoint=False)
                rr = 50.0
                last_pts = np.column_stack([
                    last_center[0] + rr * np.cos(theta),
                    last_center[1] + rr * np.sin(theta),
                ])
            pts_px = last_pts.copy()
            c_px = last_center.copy()

        car_pts_px_list.append(pts_px)
        car_center_px_list.append(c_px)

    cap.release()

    T = len(frames)
    if T < 2:
        raise RuntimeError("Video too short or failed to read frames.")

    car_pts_px = np.stack(car_pts_px_list, axis=0)
    car_center_px = np.stack(car_center_px_list, axis=0)

    car_center_px = fill_missing_track(car_center_px)
    car_center_px = ema_smooth(car_center_px, alpha=EMA_ALPHA)

    car_center_world = px_to_world_pts(car_center_px, W, H)
    car_pts_world = np.zeros((T, nshape, 2), dtype=float)
    for i in range(T):
        car_pts_world[i] = px_to_world_pts(car_pts_px[i], W, H)

    car_vel = np.zeros_like(car_center_world)
    car_vel[1:] = (car_center_world[1:] - car_center_world[:-1]) / dt

    if USE_PREDICT_CENTER:
        pred_shift = (PREDICT_TIME * car_vel)
        car_pts_world = car_pts_world + pred_shift[:, None, :]

    hold_frames = int(round(HOLD_SECONDS / dt))
    join_frames = int(round(JOIN_SECONDS / dt))
    hold_frames = max(0, min(T - 1, hold_frames))
    join_frames = max(1, min(T - 1 - hold_frames, join_frames))

    car_shape_join_target = car_pts_world[min(T - 1, hold_frames + join_frames)].copy()

    if nshape != N:
        raise ValueError("Set RESAMPLE_N=None so contour is sampled with exactly N drones.")

    cost = np.sum((x_part2[:, None, :] - car_shape_join_target[None, :, :]) ** 2, axis=2)
    assign = hungarian_assignment(cost)
    car_pts_world = car_pts_world[:, assign, :]

    traj = np.zeros((T, N, 2), dtype=float)
    x = x_part2.copy()
    v = np.zeros_like(x)
    traj[0] = x

    prev_target = x_part2.copy()

    for i in range(1, T):
        if i <= hold_frames:
            target = x_part2
            target_v = np.zeros_like(target)
        elif i <= hold_frames + join_frames:
            s = (i - hold_frames) / float(join_frames)
            s = float(np.clip(s, 0.0, 1.0))
            target = (1.0 - s) * x_part2 + s * car_pts_world[i]
            target_v = (target - prev_target) / dt
        else:
            target = car_pts_world[i]
            target_v = (target - prev_target) / dt

        x, v = step_dynamics(x, v, target, target_v, dt)
        traj[i] = x
        prev_target = target.copy()

    traj_path = OUT_DIR / "trajectories_part3_carshape.npy"
    np.save(traj_path, traj)
    print("Saved:", traj_path)

    # --- Save overlay video (recommended) ---
    if SAVE_OVERLAY_MP4:
        overlay_path = OUT_DIR / "overlay_sub3.mp4"
        save_overlay_video(
            overlay_path,
            frames,
            traj,
            car_center_px,
            W,
            H,
            fps,
        )
        print("Saved:", overlay_path)

    # ============================================================
    # VISUALIZATION: REAL VIDEO + drones overlay (SHOW)
    # ============================================================
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_axis_off()
    ax.set_title("Part3: Part2 hold → morph to CAR shape → follow (video overlay)")

    im = ax.imshow(cv2.cvtColor(frames[0], cv2.COLOR_BGR2RGB))

    drones_px0 = world_to_px_pts(traj[0], W, H)
    car_center_px0 = car_center_px[0:1]

    scat = ax.scatter(drones_px0[:, 0], drones_px0[:, 1], s=18)
    car_dot = ax.scatter(car_center_px0[:, 0], car_center_px0[:, 1], s=70)

    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)

    def update(k: int):
        im.set_data(cv2.cvtColor(frames[k], cv2.COLOR_BGR2RGB))
        dpx = world_to_px_pts(traj[k], W, H)
        scat.set_offsets(dpx)
        cpx = car_center_px[k:k + 1]
        car_dot.set_offsets(cpx)
        return (im, scat, car_dot)

    ani = FuncAnimation(fig, update, frames=T, interval=1000.0 / fps, blit=False)

    # Optional matplotlib MP4 (requires ffmpeg)
    if SAVE_MATPLOTLIB_MP4:
        import shutil
        import matplotlib as mpl

        ff = shutil.which("ffmpeg")
        if ff is None:
            raise RuntimeError(
                "ffmpeg not found in PATH. Install it (recommended) or keep SAVE_MATPLOTLIB_MP4=False.\n"
                "Overlay video (OpenCV) still works without ffmpeg."
            )
        mpl.rcParams["animation.ffmpeg_path"] = ff

        mp4_path = OUT_DIR / "part3_animation.mp4"
        ani.save(str(mp4_path), writer="ffmpeg", fps=int(round(fps)), dpi=150)
        print("Saved:", mp4_path)

    if SHOW_ANIMATION:
        plt.show()
    else:
        plt.close(fig)
