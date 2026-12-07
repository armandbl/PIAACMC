"""Test whether the 4 sparkles and the central star move together frame-to-frame.

The whole sparkle-based alignment plan rests on one premise: the calibration
sparkles (injected inside the instrument) move *with* the science target. If
they do, registering on sparkles also registers the star. If they don't, the
sparkles only track instrument flexure and are blind to the star's jitter.

We test it on the *unsat* cube (FPM out) of one target, where BOTH the star
and the sparkles are visible simultaneously. For each frame we centroid the
star and the 4 sparkles, then ask: does star motion equal sparkle-pattern
motion?

Output: a plot + a printed verdict (Pearson r and residual RMS).

Usage (from the project root):
    python tests/test_sparkle_star_motion.py --target HD67945 --n 150
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
DARKSUB_DIR = ROOT / "magaox_data" / "dark_subtracted"


def _load_frames(path, n):
    """Read only the first `n` frames of a 3D FITS cube (avoids loading GBs)."""
    with fits.open(path) as hdul:
        return hdul[0].section[0:n].astype(np.float64)


def detect_sparkles(ref, n=4, r_min=60, r_max=180, sep=10):
    """Brightest local maxima of `ref` in the annulus r_min..r_max -> [(y, x)]."""
    H, W = ref.shape
    cy, cx = H / 2, W / 2
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot(xx - cx, yy - cy)
    mx = ndimage.maximum_filter(ref, size=9)
    mask = (r > r_min) & (r < r_max) & (ref == mx) & (ref > 0)
    ys, xs = np.where(mask)
    kept = []
    for p in sorted(zip(ys, xs), key=lambda p: -ref[p]):
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) > sep for q in kept):
            kept.append(p)
        if len(kept) == n:
            break
    return kept


def detect_star(ref):
    """Position of the central star = global brightest pixel."""
    return np.unravel_index(np.argmax(ref), ref.shape)


def centroid(frame, y0, x0, half=10):
    """Local-background-subtracted flux centroid in a box around (y0, x0).

    Returns (y, x) or (nan, nan) if the box is empty.
    """
    H, W = frame.shape
    y1, y2 = max(0, int(y0) - half), min(H, int(y0) + half + 1)
    x1, x2 = max(0, int(x0) - half), min(W, int(x0) + half + 1)
    sub = frame[y1:y2, x1:x2].astype(np.float64)
    sub -= np.median(sub)          # remove local background (star halo / pedestal)
    sub[sub < 0] = 0.0
    tot = sub.sum()
    if tot <= 0:
        return np.nan, np.nan
    yy, xx = np.mgrid[y1:y2, x1:x2]
    return (yy * sub).sum() / tot, (xx * sub).sum() / tot


def _pearson(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return np.nan
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def _fit_slope(a, b):
    """Least-squares slope b ~= slope * a (through origin, since both are deltas)."""
    m = np.isfinite(a) & np.isfinite(b)
    a, b = np.asarray(a)[m], np.asarray(b)[m]
    if a.size < 3:
        return np.nan
    return float((a * b).sum() / (a * a).sum())


def main(target="HD67945", n=150, out_dir=None):
    out_dir = Path(out_dir) if out_dir else ROOT / "tests"
    cube_path = DARKSUB_DIR / f"{target}__unsat__em200__darksub.fits"
    if not cube_path.exists():
        # TYC8582 uses em400, HD67945/HIP36985 use em200
        cand = sorted(DARKSUB_DIR.glob(f"{target}__unsat__*.fits"))
        if not cand:
            raise SystemExit(f"no unsat dark-subtracted cube for {target}")
        cube_path = cand[0]
    print(f"using {cube_path}")

    frames = _load_frames(cube_path, n)
    n_frames = frames.shape[0]
    print(f"loaded {n_frames} frames, shape {frames.shape[1:]}")

    # Reference = median of the first 30 frames.
    ref = np.median(frames[:30], axis=0)

    # Locate the 4 sparkles and the star in the reference.
    spark_ref = detect_sparkles(ref)
    star_ref = detect_star(ref)
    print(f"star ref (y,x) = ({star_ref[0]:.1f}, {star_ref[1]:.1f})")
    for i, (sy, sx) in enumerate(spark_ref):
        r = np.hypot(sx - ref.shape[1] / 2, sy - ref.shape[0] / 2)
        print(f"  sparkle {i}: (y,x)=({sy:.1f},{sx:.1f})  r={r:.1f}px")
    if len(spark_ref) < 4:
        raise SystemExit(f"only found {len(spark_ref)} sparkles; check detection")

    # Per-frame centroids.
    star_yx = np.full((n_frames, 2), np.nan)
    spark_yx = np.full((n_frames, 4, 2), np.nan)
    for f in range(n_frames):
        star_yx[f] = centroid(frames[f], *star_ref, half=8)
        for i, (sy, sx) in enumerate(spark_ref):
            spark_yx[f, i] = centroid(frames[f], sy, sx, half=10)

    # Sparkle-pattern position = mean of the 4 sparkle centroids (translation).
    spark_mean = np.nanmean(spark_yx, axis=1)          # (n_frames, 2)

    # Motion relative to the reference frame.
    star_d = star_yx - np.nanmedian(star_yx[:30], axis=0)
    spark_d = spark_mean - np.nanmedian(spark_mean[:30], axis=0)

    r_x = _pearson(star_d[:, 1], spark_d[:, 1])
    r_y = _pearson(star_d[:, 0], spark_d[:, 0])
    slope_x = _fit_slope(spark_d[:, 1], star_d[:, 1])
    slope_y = _fit_slope(spark_d[:, 0], star_d[:, 0])
    resid = star_d - spark_d
    resid_rms = np.sqrt(np.nanmean(resid[:, 0] ** 2 + resid[:, 1] ** 2))
    star_rms = np.sqrt(np.nanmean(star_d[:, 0] ** 2 + star_d[:, 1] ** 2))

    print("\n===== RESULT =====")
    print(f"star motion RMS       : {star_rms:.3f} px")
    print(f"residual after sparkle-subtraction RMS: {resid_rms:.3f} px")
    print(f"Pearson r (x)         : {r_x:+.3f}")
    print(f"Pearson r (y)         : {r_y:+.3f}")
    print(f"slope star~sparkle (x): {slope_x:+.3f}   (y): {slope_y:+.3f}")

    if r_x > 0.9 and r_y > 0.9 and abs(slope_x - 1) < 0.2 and abs(slope_y - 1) < 0.2:
        verdict = "SPARKLES TRACK THE STAR (lockstep, ~1:1) -> sparkle alignment is a valid proxy"
    elif r_x > 0.6 and r_y > 0.6:
        verdict = "PARTIAL tracking -> sparkles capture some but not all star motion"
    else:
        verdict = "WEAK/NO tracking -> sparkles do NOT follow the star (flexure-only proxy)"
    print(f"VERDICT: {verdict}")

    # Plot.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    t = np.arange(n_frames)
    ax[0].plot(t, star_d[:, 1], "C0", label="star dx")
    ax[0].plot(t, spark_d[:, 1], "C1", ls="--", label="sparkle dx")
    ax[0].plot(t, star_d[:, 0], "C2", label="star dy")
    ax[0].plot(t, spark_d[:, 0], "C3", ls="--", label="sparkle dy")
    ax[0].set_xlabel("frame"); ax[0].set_ylabel("motion [px]")
    ax[0].set_title("star vs sparkle motion (dx, dy)"); ax[0].legend()

    ax[1].scatter(spark_d[:, 1], star_d[:, 1], s=6, label="x")
    ax[1].scatter(spark_d[:, 0], star_d[:, 0], s=6, label="y")
    lim = np.nanmax(np.abs(np.concatenate([star_d, spark_d])))
    ax[1].plot([-lim, lim], [-lim, lim], "k--", lw=1)
    ax[1].set_xlabel("sparkle motion [px]"); ax[1].set_ylabel("star motion [px]")
    ax[1].set_title("1:1 line = lockstep"); ax[1].legend(); ax[1].set_aspect("equal")

    fig.suptitle(f"{target} unsat: do sparkles track the star?  r_x={r_x:.2f} r_y={r_y:.2f}")
    out = out_dir / f"sparkle_star_motion_{target}.png"
    fig.tight_layout(); fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="HD67945")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    main(args.target, args.n, args.out_dir)
