"""Preprocess WeatherBench2 ERA5 Zarr (GCS) into 6-hourly .npz files (global grid).

How to run in Colab:
  pip install xarray zarr fsspec gcsfs
  python scripts/preprocess_weatherbench2_global_gcs_zarr.py --zarr-path <...> --out-root data --dry-run
  python scripts/preprocess_weatherbench2_global_gcs_zarr.py --zarr-path <...> --out-root data

Pipeline overview:
- Open a public WB2 Zarr dataset on GCS via xarray (streaming, no full download).
- For each 6-hourly timestamp in the requested range:
  - Select the exact timestamp (skip if missing).
  - No regional crop by default (global grid).
  - Inputs: MSLP, T2M, TCWV.
  - Targets: Z500 (geopotential height), T850.
  - Downsample to ~5° using coarsen or stride.
  - Convert to float32, replace NaNs with 0 (log count), and save .npz.

Output format per timestep:
- inputs: float32 array (H, W, 3) for [MSLP, T2M, TCWV]
- targets: float32 array (H, W, 2) for [Z500, T850]
- lat: float32 array (H,)
- lon: float32 array (W,)
- time: ISO string
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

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


def _find_var(ds: xr.Dataset, candidates: Tuple[str, ...]) -> str | None:
    for name in candidates:
        if name in ds.data_vars:
            return name
    return None


def _select_level(da: xr.DataArray, level: int) -> xr.DataArray:
    level_name = _detect_level_name(da)
    if level_name is None:
        return da
    return da.sel({level_name: level})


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
        print(f"Downsampling with coarsen (lat x{factor_lat}, lon x{factor_lon}).")
        return da.coarsen({lat_name: factor_lat, lon_name: factor_lon}, boundary="trim").mean()

    if method == "stride":
        print(f"Downsampling with stride (lat x{factor_lat}, lon x{factor_lon}).")
        return da.isel({lat_name: slice(None, None, factor_lat), lon_name: slice(None, None, factor_lon)})

    raise ValueError(f"Unknown downsample method: {method}")


def _split_for_time(ts: pd.Timestamp) -> str | None:
    year = ts.year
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
    parser.add_argument(
        "--time-of-day",
        type=str,
        default=None,
        help="Optional HH:MM filter (e.g., 00:00). If omitted, use all 6-hourly times.",
    )
    parser.add_argument(
        "--downsample-method",
        type=str,
        choices=["coarsen", "stride", "auto"],
        default="auto",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Split time steps into N shards for parallel runs.",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Which shard to process (0..num-shards-1).",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print("Opening Zarr dataset...")
    ds = xr.open_zarr(args.zarr_path, consolidated=True, storage_options={"token": "anon"})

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

    # Inputs
    mslp_name = _find_var(ds, ("mean_sea_level_pressure", "msl", "mslp"))
    t2m_name = _find_var(ds, ("2m_temperature", "t2m"))
    tcwv_name = _find_var(ds, ("total_column_water_vapour", "tcwv"))

    if mslp_name is None or t2m_name is None or tcwv_name is None:
        raise KeyError("Could not find MSLP, T2M, or TCWV variables in dataset.")

    # Targets
    z_name = _find_var(ds, ("geopotential", "z"))
    t_name = _find_var(ds, ("temperature", "t"))
    if z_name is None or t_name is None:
        raise KeyError("Could not find geopotential or temperature variables in dataset.")

    print(f"Using inputs: MSLP='{mslp_name}', T2M='{t2m_name}', TCWV='{tcwv_name}'")
    print(f"Using targets: Z='{z_name}', T='{t_name}'")

    start = pd.to_datetime(args.start_date)
    end = pd.to_datetime(args.end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    ds_time = ds.sel({time_name: slice(start, end)})
    times = pd.to_datetime(ds_time[time_name].values)

    if args.time_of_day is not None:
        hour, minute = [int(x) for x in args.time_of_day.split(":")]
        times = [t for t in times if t.hour == hour and t.minute == minute]

    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError("--shard-index must be in [0, num-shards)")
    if args.num_shards > 1:
        times = [t for i, t in enumerate(times) if i % args.num_shards == args.shard_index]
        print(f"Shard {args.shard_index}/{args.num_shards}: {len(times)} timesteps")

    for ts in times:
        split = _split_for_time(ts)
        if split is None:
            continue

        try:
            ds_t = ds.sel({time_name: ts})
        except (KeyError, ValueError):
            print(f"Missing time {ts.isoformat()}; skipping.")
            continue

        mslp = ds_t[mslp_name]
        t2m = ds_t[t2m_name]
        tcwv = ds_t[tcwv_name]

        z500 = _select_level(ds_t[z_name], 500)
        t850 = _select_level(ds_t[t_name], 850)
        z500 = _maybe_convert_geopotential(z500)

        # Downsample to ~5 degrees.
        mslp = _downsample(mslp, lat_name, lon_name, args.downsample_method)
        t2m = _downsample(t2m, lat_name, lon_name, args.downsample_method)
        tcwv = _downsample(tcwv, lat_name, lon_name, args.downsample_method)
        z500 = _downsample(z500, lat_name, lon_name, args.downsample_method)
        t850 = _downsample(t850, lat_name, lon_name, args.downsample_method)

        mslp, t2m, tcwv, z500, t850 = xr.align(mslp, t2m, tcwv, z500, t850, join="exact")

        lat = mslp[lat_name].values.astype(np.float32)
        lon = mslp[lon_name].values.astype(np.float32)

        mslp_np = mslp.values.astype(np.float32)
        t2m_np = t2m.values.astype(np.float32)
        tcwv_np = tcwv.values.astype(np.float32)
        z500_np = z500.values.astype(np.float32)
        t850_np = t850.values.astype(np.float32)

        nan_count = int(
            np.isnan(mslp_np).sum()
            + np.isnan(t2m_np).sum()
            + np.isnan(tcwv_np).sum()
            + np.isnan(z500_np).sum()
            + np.isnan(t850_np).sum()
        )
        if nan_count > 0:
            print(f"NaNs found ({nan_count}); replacing with 0.")
            mslp_np = np.nan_to_num(mslp_np)
            t2m_np = np.nan_to_num(t2m_np)
            tcwv_np = np.nan_to_num(tcwv_np)
            z500_np = np.nan_to_num(z500_np)
            t850_np = np.nan_to_num(t850_np)

        if any(arr.ndim != 2 for arr in (mslp_np, t2m_np, tcwv_np, z500_np, t850_np)):
            raise ValueError("Expected 2D arrays after slicing and level selection.")

        inputs = np.stack([mslp_np, t2m_np, tcwv_np], axis=-1)
        targets = np.stack([z500_np, t850_np], axis=-1)

        if inputs.shape[-1] != 3 or targets.shape[-1] != 2:
            raise ValueError(f"Invalid shapes inputs {inputs.shape}, targets {targets.shape}")

        out_dir = args.out_root / f"{split}_global"
        out_dir.mkdir(parents=True, exist_ok=True)
        date_str = ts.strftime("%Y%m%d")
        time_str = ts.strftime("%H%M")
        out_path = out_dir / f"{date_str}_{time_str}.npz"

        np.savez(
            out_path,
            inputs=inputs,
            targets=targets,
            lat=lat,
            lon=lon,
            time=ts.isoformat(),
        )
        print(f"Wrote {out_path} | inputs {inputs.shape} | targets {targets.shape}")


if __name__ == "__main__":
    main()
