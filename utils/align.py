"""Locate the four calibration sparkles in a MagAO-X science frame.

A PIAACMC alignment frame contains four bright "sparkle" spots arranged on a
circle around the image centre (at roughly 45 deg and orthogonal positions).
This module cuts the frame into quadrants, isolates the annulus that contains
the sparkles, peak-picks once per quadrant and refines each pick to sub-pixel
precision with a 2D Gaussian fit to the *unsaturated wings* of the spot.

All positions are ``(y, x)`` i.e. ``(row, col)`` pixel coordinates in the full
image, and the returned list is ordered top-left, top-right, bottom-left,
bottom-right.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parent.parent
DARKSUB_DIR = ROOT / "magaox_data" / "dark_subtracted"


def _load_frames(cube_path, frame_count):
    """Read only the first `frame_count` frames of a 3D FITS cube.

    Uses ``section`` so astropy touches only the requested slices instead of
    pulling a multi-GB cube into memory.
    """
    with fits.open(cube_path) as hdul:
        return hdul[0].section[0:frame_count].astype(np.float64)


def mask_donut(image, inner_radius, outer_radius):
    """Boolean mask selecting the annulus (donut) between two radii, in pixels.

    The annulus is centred on the full-image centre, which is also where the
    star sits. Only pixels with ``inner_radius <= r <= outer_radius`` are True;
    the mask is used to throw away the bright core and everything far away
    before searching for a sparkle.
    """
    row_grid, col_grid = np.mgrid[:image.shape[0], :image.shape[1]]
    # Image centre as (col, row) to match the x/y ordering used below.
    image_center = (image.shape[1] // 2, image.shape[0] // 2)
    radial_distance = np.sqrt((col_grid - image_center[0])**2 + (row_grid - image_center[1])**2)
    return (radial_distance >= inner_radius) & (radial_distance <= outer_radius)


def gauss_2d(x_coord, y_coord, center_x, center_y, sigma_x, sigma_y, amplitude):
    """Evaluate a 2D Gaussian at ``(x_coord, y_coord)``.

    ``center_x``/``center_y`` are in the same units as the coordinate arrays
    (here: pixel indices), and ``sigma_x``/``sigma_y`` set the two widths.
    Used both directly and as the model handed to ``curve_fit``.
    """
    return amplitude * np.exp(
        -0.5 * ((x_coord - center_x) / sigma_x)**2
        - 0.5 * ((y_coord - center_y) / sigma_y)**2
    )


def cut_quarters(image):
    """Split an image into four quadrants.

    Returns ``[top_left, top_right, bottom_left, bottom_right]``. This order is
    relied upon by ``find_sparkle`` when it maps each quadrant back to
    full-image coordinates, so do not reorder the list.
    """
    height, width = image.shape
    return [image[:height // 2, :width // 2], image[:height // 2, width // 2:],
            image[height // 2:, :width // 2], image[height // 2:, width // 2:]]


def fit_sparkle(image, center_row, center_col, half_box=10, saturation_fraction=0.9):
    """Sub-pixel sparkle centre from a 2D-Gaussian fit to the *unsaturated* wings.

    A spot whose core saturates is a flat-topped plateau. Both peak-picking and
    a full-box Gaussian fit are biased by that plateau, so pixels at or above
    ``saturation_fraction`` of the box maximum are masked and only the
    (symmetric) wings are fitted. Returns ``(y, x)`` in pixels; falls back to a
    wing centroid if the fit fails.
    """
    height, width = image.shape

    # Pixel bounds of the fit box, clipped to the image edges. `+ 1` makes the
    # slice inclusive of the nominal centre pixel.
    row_start, row_stop = max(0, int(center_row) - half_box), min(height, int(center_row) + half_box + 1)
    col_start, col_stop = max(0, int(center_col) - half_box), min(width, int(center_col) + half_box + 1)
    box = image[row_start:row_stop, col_start:col_stop].astype(np.float64)

    # Background from the one-pixel border ring of the box: those pixels sit on
    # the smooth stellar halo rather than on the sparkle, so their median is a
    # robust local sky level that removes the halo gradient without needing to
    # model it. Subtract it so the Gaussian amplitude is measured from zero.
    border_pixels = np.concatenate([box[0], box[-1], box[:, 0], box[:, -1]])
    box = box - np.median(border_pixels)

    # Full-image (row, col) coordinate arrays for the box.
    row_coords, col_coords = np.mgrid[row_start:row_stop, col_start:col_stop]

    # Keep only the wings: drop non-positive pixels (background/noise) and the
    # possibly saturated core, leaving the clean Gaussian flanks to fit.
    wing_mask = (box > 0) & (box < saturation_fraction * box.max())
    wing_cols = col_coords[wing_mask].ravel()
    wing_rows = row_coords[wing_mask].ravel()
    wing_flux = box[wing_mask].ravel()

    total_flux = wing_flux.sum()
    if total_flux <= 0 or wing_flux.size < 5:
        # Too few usable pixels to constrain a fit: trust the input position.
        return float(center_row), float(center_col)

    # Moment-based initial guess from the wing pixels. The sigma floor of 0.5 px
    # keeps curve_fit away from a degenerate zero-width start.
    guess_col = (wing_cols * wing_flux).sum() / total_flux
    guess_row = (wing_rows * wing_flux).sum() / total_flux
    guess_sigma = max(np.sqrt(((wing_cols - guess_col) ** 2 * wing_flux).sum() / total_flux), 0.5)

    def model(coordinates, fit_center_col, fit_center_row, sigma_x, sigma_y, amplitude):
        return gauss_2d(coordinates[0], coordinates[1], fit_center_col, fit_center_row,
                        sigma_x, sigma_y, amplitude)

    try:
        fit_params, _ = curve_fit(model, np.vstack([wing_cols, wing_rows]), wing_flux,
                                  p0=[guess_col, guess_row, guess_sigma, guess_sigma, wing_flux.max()],
                                  maxfev=4000)
        return float(fit_params[1]), float(fit_params[0])   # (y, x)
    except Exception:
        return float(guess_row), float(guess_col)           # wing-centroid fallback


def find_sparkle(image, sparkle_radius=95, annulus_width=40):
    """Find the four sparkle positions ``[(y, x), ...]`` in a frame.

    Each quadrant contains exactly one sparkle, so the search is done one
    quadrant at a time: mask everything outside the annulus
    ``sparkle_radius +/- annulus_width/2`` (px) around the image centre,
    take the brightest pixel in the masked quadrant, then refine it with
    ``fit_sparkle``. Positions are in full-image pixel coordinates, ordered
    top-left, top-right, bottom-left, bottom-right.
    """
    height, width = image.shape
    half_height, half_width = height // 2, width // 2
    inner_radius, outer_radius = sparkle_radius - annulus_width // 2, sparkle_radius + annulus_width // 2

    # (row, col) offsets that place each quadrant back into the full image.
    quadrant_offsets = [(0, 0), (0, half_width), (half_height, 0), (half_height, half_width)]  # TL, TR, BL, BR

    sparkle_positions = []
    for quadrant_image, (row_offset, col_offset) in zip(cut_quarters(image), quadrant_offsets):
        # Build the annulus in *full-image* coordinates. The annulus centre is
        # the full-image centre, which lies at the inner corner of this
        # quadrant, not at the quadrant's own centre: adding the quadrant
        # offset maps each local pixel back to the shared image frame, so the
        # same annulus applies to every quadrant.
        row_coords, col_coords = np.mgrid[:quadrant_image.shape[0], :quadrant_image.shape[1]]
        radial_distance = np.hypot((col_coords + col_offset) - width / 2,
                                   (row_coords + row_offset) - height / 2)
        # Outside the annulus becomes -inf so argmax can never pick it.
        masked_quadrant = np.where((radial_distance >= inner_radius) & (radial_distance <= outer_radius),
                                   quadrant_image, -np.inf)

        # Brightest pixel in the masked annulus, mapped back to full-image coords.
        peak_row, peak_col = np.unravel_index(np.argmax(masked_quadrant), quadrant_image.shape)
        sparkle_positions.append(
            fit_sparkle(image, peak_row + row_offset, peak_col + col_offset)
        )

    return sparkle_positions
