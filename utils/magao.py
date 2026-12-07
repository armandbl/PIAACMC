"""Organise raw MagAO-X camsci1 data in magaox_data/ into a clean catalog.

Facts (from headers + observing notes):
- Darks are matched to data by (EXPTIME, CAMSCI1 EMGAIN), NOT by target. They are
  shared across targets and are just the underlying noise to subtract.
- "PIAACMC_zp_sparkles"        -> science, coronagraph aligned, focal-plane mask IN.
- "PIAACMC_zp_sparkles_unsats" -> focal-plane mask OUT (unocculted photometric ref).
- Two science folders for the same target = one dataset split into two acquisitions
  (took data, stopped, recorded more) -> combined into one cube.
- The trailing number in "darksNNN" is the EM gain, not a frame count.
- Directory names are unreliable (some HIP36985-labelled darks are HD67945); always
  key off the header.

catalog shape:
    {"darks":   {(exptime, emgain): [Path, ...]},
     "targets": {target: {kind: {(exptime, emgain): [Path, ...]}}}}
    kind in {"science", "unsat"}
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

DATADIR = Path(__file__).resolve().parent.parent / "magaox_data"
OUTDIR = DATADIR / "dark_subtracted"


def _read_group(subdirectory: Path) -> dict | None:
    """Read the identifying header keywords of one subdirectory (assumed uniform)."""
    frame_paths = sorted(subdirectory.glob("*.fits"))
    if not frame_paths:
        return None
    header = fits.getheader(frame_paths[0])
    return {
        "frame_paths": frame_paths,
        "exptime": round(float(header["CAMSCI1 EXPTIME"]), 6),
        "emgain": int(header["CAMSCI1 EMGAIN"]),
        "shutter": header.get("CAMSCI1 SHUTTER"),
        "target": header["TARGET NAME"],
        "observation_name": header.get("OBSERVATION NAME", ""),
    }


def build_catalog(datadir: Path = DATADIR) -> dict:
    """Scan datadir into {darks, targets}, keyed by (exptime, emgain)."""
    darks: dict = {}
    targets: dict = {}
    for subdirectory in sorted(Path(datadir).iterdir()):
        if not subdirectory.is_dir() or subdirectory == OUTDIR:
            continue
        group = _read_group(subdirectory)
        if group is None:
            continue
        exposure_key = (group["exptime"], group["emgain"])
        if group["shutter"] == "SHUT":
            darks.setdefault(exposure_key, []).extend(group["frame_paths"])
        else:
            frame_type = "unsat" if "unsat" in group["observation_name"].lower() else "science"
            (targets.setdefault(group["target"], {})
                    .setdefault(frame_type, {})
                    .setdefault(exposure_key, [])
                    .extend(group["frame_paths"]))
    return {"darks": darks, "targets": targets}


def load(file_paths) -> np.ndarray:
    """Stack FITS frames into a float32 cube (n_frames, height, width)."""
    return np.stack([fits.getdata(path) for path in file_paths]).astype(np.float32)


def dark_for(catalog: dict, exposure_key: tuple) -> list[Path] | None:
    """Dark frames matching a science/unsat (exptime, emgain) key."""
    return catalog["darks"].get(exposure_key)


def mean_frame(file_paths) -> np.ndarray:
    """Mean over frames, streamed through a float64 accumulator (no full-cube load)."""
    accumulator = None
    frame_count = 0
    for path in file_paths:
        frame = fits.getdata(path).astype(np.float64)
        accumulator = frame if accumulator is None else accumulator + frame
        frame_count += 1
    return (accumulator / frame_count).astype(np.float32)


def _clean_header(header, note: str):
    """Copy a raw header, drop uint16/2D structural keys, tag as dark-subtracted."""
    cleaned = header.copy()
    for keyword in ("BITPIX", "BZERO", "BSCALE", "NAXIS", "NAXIS1", "NAXIS2", "NAXIS3", "EXTEND"):
        cleaned.pop(keyword, None)
    cleaned["BUNIT"] = "ADU"
    cleaned.add_history(f"mean dark subtracted (matched by EXPTIME+EMGAIN); {note}")
    return cleaned


def dark_subtract(catalog: dict, outdir=OUTDIR) -> list[Path]:
    """Subtract the mean of the matching dark (by exptime+EM gain) from every
    science/unsat cube -> 3D FITS; mean darks -> 2D FITS. Frames are written
    big-endian through a disk memmap so full cubes never sit in RAM."""
    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mean_darks = {key: mean_frame(frame_paths) for key, frame_paths in catalog["darks"].items()}
    written_paths = []

    for (exptime, emgain), mean_dark in sorted(mean_darks.items()):
        dark_paths = catalog["darks"][(exptime, emgain)]
        header = _clean_header(fits.getheader(dark_paths[0]), f"mean of {len(dark_paths)} darks")
        output_path = output_dir / f"mean_dark__expt{exptime}_em{emgain}.fits"
        fits.PrimaryHDU(data=mean_dark.astype(">f4"), header=header).writeto(
            output_path, overwrite=True, output_verify="silentfix")
        written_paths.append(output_path)

    for target, frame_types in catalog["targets"].items():
        for frame_type, gain_cubes in frame_types.items():
            for (exptime, emgain), frame_paths in gain_cubes.items():
                mean_dark = mean_darks[(exptime, emgain)]
                cube_shape = (len(frame_paths),) + fits.getdata(frame_paths[0]).shape
                header = _clean_header(fits.getheader(frame_paths[0]), f"{target} {frame_type}")
                output_path = output_dir / f"{target}__{frame_type}__em{emgain}__darksub.fits"
                temp_path = output_path.with_suffix(".raw")
                cube = np.memmap(temp_path, dtype=">f4", mode="w+", shape=cube_shape)
                for frame_index, path in enumerate(frame_paths):
                    cube[frame_index] = fits.getdata(path).astype(np.float32) - mean_dark
                cube.flush()
                fits.PrimaryHDU(data=cube, header=header).writeto(
                    output_path, overwrite=True, output_verify="silentfix")
                del cube
                temp_path.unlink(missing_ok=True)
                written_paths.append(output_path)

    return written_paths


def summary(catalog: dict) -> None:
    print("darks (shared, matched by exptime + EM gain):")
    for (exptime, emgain), frame_paths in sorted(catalog["darks"].items()):
        print(f"  expt={exptime}  EMGAIN={emgain:4d}  n={len(frame_paths):5d}  "
              f"({frame_paths[0].parent.name})")
    for target in sorted(catalog["targets"]):
        print(target)
        for frame_type in ("science", "unsat"):
            for (exptime, emgain), frame_paths in sorted(catalog["targets"][target].get(frame_type, {}).items()):
                print(f"  {frame_type:8s} expt={exptime}  EMGAIN={emgain:4d}  n={len(frame_paths):5d}  "
                      f"({frame_paths[0].parent.name})")


if __name__ == "__main__":
    summary(build_catalog())
