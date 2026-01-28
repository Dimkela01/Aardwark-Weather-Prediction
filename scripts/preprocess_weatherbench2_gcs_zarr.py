"""Preprocess WeatherBench2 ERA5 Zarr (GCS) into daily .npz files.

How to run in Colab:
  pip install xarray zarr fsspec gcsfs
  python scripts/preprocess_weatherbench2_gcs_zarr.py --zarr-path <...> --out-root data --dry-run
  python scripts/preprocess_weatherbench2_gcs_zarr.py --zarr-path <...> --out-root data

Pipeline overview:
- Open a public WB2 Zarr dataset on GCS via xarray (streaming, no full download).
- For each day at the requested time-of-day:
  - Select the exact timestamp (skip if missing).
  - Crop to Europe region (lat 35..70, lon -10..40).
  - Select Z500 and T850 (either from z/t + level or z500/t850 variables).
  - Downsample to ~5° using coarsen or stride.
  - Convert to float32, replace NaNs with 0 (log count), and save .npz.

Output format per day:
- x: float32 array (H, W, 2) with channels [Z500, T850]
- lat: float32 array (H,)
- lon: float32 array (W,)
- time: ISO string
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import xarray as xr

G = 9.80665


def _detect_coord_name(ds: xr.Dataset, candidates: Tuple[str, ...]) -> str:
    for name in candidates:
        if name in ds.coords or name in ds.dims:
            return name
    raise KeyError(f"Could not find any of {candidates} in dataset coords/dims.")


def _normalize_longitudes(ds: xr.Dataset, lon_name: str) -> xr.Dataset:
    lon = ds[lon_name]
    if lon.max() > 180:
        lon_new = ((lon + 180) % 360) - 180
        ds = ds.assign_coords({lon_name: lon_new})
        ds = ds.sortby(lon_name)
        print("Converted longitudes from [0, 360] to [-180, 180].")
    return ds


def _ensure_lat_ascending(ds: xr.Dataset, lat_name: str) -> xr.Dataset:
    lat = ds[lat_name]
    if lat[0] > lat[-1]:
        ds = ds.sortby(lat_name)
        print("Reordered latitude to ascending.")
    return ds


def _detect_level_name(var: xr.DataArray) -> str | None:
    for name in ("level", "pressure", "plev", "isobaricInhPa"):
        if name in var.dims:
            return name
    return None


def _select_variable(
    ds: xr.Dataset, var_name: str, level: int | None, time_name: str, lat_name: str, lon_name: str
) -> xr.DataArray:
    da = ds[var_name]
    level_name = _detect_level_name(da)
    if level is not None and level_name is not None:
        da = da.sel({level_name: level})
    return da


def _pick_z_t_vars(ds: xr.Dataset) -> Tuple[str, str, bool]:
    """Return (z_name, t_name, has_level) and prefer z/t if present."""
    vars_set = set(ds.data_vars)
    if "z" in vars_set and "t" in vars_set:
        return "z", "t", True
    if "z500" in vars_set and "t850" in vars_set:
        return "z500", "t850", False
    # Fall back to any variable containing z500/t850
    for z_name in ("zg", "geopotential", "z500"):
        if z_name in vars_set:
            for t_name in ("t", "temperature", "t850"):
                if t_name in vars_set:
                    return z_name, t_name, True
    raise KeyError("Could not find suitable Z/T variables in dataset.")


def _maybe_convert_geopotential(z_da: xr.DataArray) -> xr.DataArray:
    units = str(z_da.attrs.get("units", "")).lower()
    if "m**2" in units and ("s**-2" in units or "s^-2" in units):
        print("Converting geopotential from m^2/s^2 to meters (divide by g).")
        return z_da / G
    print(f"Geopotential units: '{units or 'unknown'}' (no conversion applied)")
    return z_da


def _estimate_step(coord: xr.DataArray) -> float:
    vals = coord.values
    if len(vals) < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(vals))))


def _downsample(
    da: xr.DataArray,
    lat_name: str,
    lon_name: str,
    method: str,
    target_step: float = 5.0,
) -> xr.DataArray:
    lat_step = _estimate_step(da[lat_name])
    lon_step = _estimate_step(da[lon_name])

    if lat_step <= 0 or lon_step <= 0:
        return da

    factor_lat = max(1, int(round(target_step / lat_step))) if lat_step < 4.0 else 1
    factor_lon = max(1, int(round(target_step / lon_step))) if lon_step < 4.0 else 1

    if factor_lat == 1 and factor_lon == 1:
        print(f"No downsampling needed (lat_step={lat_step:.2f}, lon_step={lon_step:.2f}).")
        return da

    if method == "auto":
        method = "coarsen"

    if method == "coarsen":
        print(
            f"Downsampling with coarsen (lat x{factor_lat}, lon x{factor_lon})."
        )
        return da.coarsen(
            {lat_name: factor_lat, lon_name: factor_lon}, boundary="trim"
        ).mean()

    if method == "stride":
        print(
            f"Downsampling with stride (lat x{factor_lat}, lon x{factor_lon})."
        )
        return da.isel(
            {
                lat_name: slice(None, None, factor_lat),
                lon_name: slice(None, None, factor_lon),
            }
        )

    raise ValueError(f"Unknown downsample method: {method}")


def _split_for_date(date: pd.Timestamp) -> str | None:
    year = date.year
    if 2014 <= year <= 2017:
        return "train"
    if year == 2018:
        return "val"
    if year == 2019:
        return "test"
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zarr-path", type=str, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("data"))
    parser.add_argument("--start-date", type=str, default="2014-01-01")
    parser.add_argument("--end-date", type=str, default="2019-12-31")
    parser.add_argument("--time-of-day", type=str, default="00:00")
    parser.add_argument(
        "--downsample-method",
        type=str,
        choices=["coarsen", "stride", "auto"],
        default="auto",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print("Opening Zarr dataset...")
    ds = xr.open_zarr(
        args.zarr_path, consolidated=True, storage_options={"token": "anon"}
    )

    time_name = "time" if "time" in ds.coords else None
    if time_name is None:
        raise KeyError("Dataset has no 'time' coordinate.")

    lat_name = _detect_coord_name(ds, ("latitude", "lat"))
    lon_name = _detect_coord_name(ds, ("longitude", "lon"))

    print("Dataset variables:", list(ds.data_vars))
    print("Dataset dims:", dict(ds.dims))
    print("Coords:", list(ds.coords))

    if args.dry_run:
        print("Dry run requested; exiting.")
        return

    ds = _normalize_longitudes(ds, lon_name)
    ds = _ensure_lat_ascending(ds, lat_name)

    z_name, t_name, has_level = _pick_z_t_vars(ds)
    print(f"Using variables: Z='{z_name}', T='{t_name}', has_level={has_level}")

    date_range = pd.date_range(args.start_date, args.end_date, freq="D")
    time_of_day = args.time_of_day

    for date in date_range:
        split = _split_for_date(date)
        if split is None:
            continue

        timestamp = pd.to_datetime(f"{date.date()} {time_of_day}")

        try:
            ds_t = ds.sel({time_name: timestamp})
        except (KeyError, ValueError):
            print(f"Missing time {timestamp.isoformat()}; skipping.")
            continue

        # Region crop
        ds_t = ds_t.sel(
            {
                lat_name: slice(35, 70),
                lon_name: slice(-10, 40),
            }
        )

        z_da = _select_variable(ds_t, z_name, 500 if has_level else None, time_name, lat_name, lon_name)
        t_da = _select_variable(ds_t, t_name, 850 if has_level else None, time_name, lat_name, lon_name)

        z_da = _maybe_convert_geopotential(z_da)

        # Downsample to ~5 degrees.
        z_da = _downsample(z_da, lat_name, lon_name, args.downsample_method)
        t_da = _downsample(t_da, lat_name, lon_name, args.downsample_method)

        # Align coords if needed.
        z_da, t_da = xr.align(z_da, t_da, join="exact")

        lat = z_da[lat_name].values.astype(np.float32)
        lon = z_da[lon_name].values.astype(np.float32)

        z_np = z_da.values.astype(np.float32)
        t_np = t_da.values.astype(np.float32)

        nan_count = int(np.isnan(z_np).sum() + np.isnan(t_np).sum())
        if nan_count > 0:
            print(f"NaNs found ({nan_count}); replacing with 0.")
            z_np = np.nan_to_num(z_np)
            t_np = np.nan_to_num(t_np)

        if z_np.ndim != 2 or t_np.ndim != 2:
            raise ValueError("Expected 2D arrays after slicing and level selection.")

        x = np.stack([z_np, t_np], axis=-1)
        if x.shape[-1] != 2:
            raise ValueError(f"Final x shape invalid: {x.shape}")

        out_dir = args.out_root / split
        out_dir.mkdir(parents=True, exist_ok=True)
        date_str = date.strftime("%Y%m%d")
        time_str = time_of_day.replace(":", "")
        out_path = out_dir / f"{date_str}_{time_str}.npz"

        np.savez(
            out_path,
            x=x,
            lat=lat,
            lon=lon,
            time=timestamp.isoformat(),
        )
        print(f"Wrote {out_path} | x shape {x.shape}")


if __name__ == "__main__":
    main()
