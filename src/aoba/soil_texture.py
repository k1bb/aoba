"""Optional Geographic Mineral Soil Texture Boundary Condition (ISRIC SoilGrids v2.0).

Decodes openly licensed CC-BY 4.0 ISRIC SoilGrids v2.0 5000 m aggregated global GeoTIFFs
(Poggio et al., 2021) using pure Python stdlib (`struct`, `zlib`) + NumPy, projects from
Interrupted Goode Homolosine (`+proj=igh`, Snyder, 1987) onto a 6-arc-min geographic grid,
aggregates six depth intervals onto AOBA's five soil layers (`0.05, 0.15, 0.40, 0.80, 1.60 m`),
fills ocean/glaciated/unmapped cells via nearest-land Euclidean distance transform, and caches
the compact `[5, 1800, 3600]` int16 archive as Zarr v3 (`soilgrids_v2_5layer_6min.zarr`).

Universal pedotransfer relations map mineral `(sand_frac, clay_frac)` to hydraulic, thermal,
bare-soil mineral albedo, and dust mobilization parameters:
- Cosby et al. (1984, Water Resour. Res., 20, 682-690, Table 4): `porosity`, `b`, `psi_sat`, `K_sat`.
- Lawrence & Slater (2008) / CLM5 Tech. Note (Lawrence et al., 2020, Sec. 6.1 & Eq. 6.26):
  dry mineral volumetric heat capacity `C_s,dry` and organic-peat blending.
- Johansen (1975) / Peters-Lidard et al. (1998): dry mineral thermal conductivity `kappa_dry`.
- Post et al. (2000) / Oleson et al. (2013): quartz-sand vs. clay/organic bare-soil VIS/NIR albedo.
- Marticorena & Bergametti (1995) & Fecan et al. (1999): dust sandblasting efficiency and moisture threshold.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import struct
import uuid
import zlib

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
import torch

from aoba.runtime import SOILGRIDS_DEPTHS, SOIL_TEXTURE_ZARR_NAME, ensure_soil_texture_data

# SoilGrids depth intervals [m] paired with SOILGRIDS_DEPTHS order
_SOILGRIDS_INTERVALS_M: tuple[tuple[float, float], ...] = (
    (0.00, 0.05),
    (0.05, 0.15),
    (0.15, 0.30),
    (0.30, 0.60),
    (0.60, 1.00),
    (1.00, 2.00),
)

# AOBA 5 soil-layer boundaries [m]: 0.05, 0.15, 0.40, 0.80, 1.60 m (3.00 m total)
_AOBA_LAYER_BOUNDS_M: tuple[tuple[float, float], ...] = (
    (0.00, 0.05),
    (0.05, 0.20),
    (0.20, 0.60),
    (0.60, 1.40),
    (1.40, 3.00),
)

_GRID_NY = 1800  # 0.1 deg = 6 arc-min latitude
_GRID_NX = 3600  # 0.1 deg = 6 arc-min longitude

# Reference medium loam matching legacy AOBA scalar constants when sand=0.40, clay=0.20
DEFAULT_SAND_FRAC: float = 0.40
DEFAULT_CLAY_FRAC: float = 0.20


def _decode_tiled_int16_geotiff(tif_path: Path) -> tuple[np.ndarray, float, float, float, float, float, int]:
    """Decode tiled Deflate/LZW-free (`Compression=8`, `Predictor=2`) int16 GeoTIFF using stdlib + NumPy."""
    buf = tif_path.read_bytes()
    if len(buf) < 16:
        raise ValueError(f"GeoTIFF too small: {tif_path}")
    magic2 = buf[:2]
    if magic2 == b"II":
        endian = "<"
    elif magic2 == b"MM":
        endian = ">"
    else:
        raise ValueError(f"Invalid TIFF byte-order header in {tif_path}: {magic2!r}")

    tiff_id, ifd_off = struct.unpack(endian + "HI", buf[2:8])
    if tiff_id != 42:
        raise ValueError(f"Unsupported TIFF magic {tiff_id} (expected classic TIFF 42) in {tif_path}")

    n_entries = struct.unpack(endian + "H", buf[ifd_off : ifd_off + 2])[0]
    type_sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
    type_fmt = {1: "B", 3: "H", 4: "I", 8: "h", 9: "i", 11: "f", 12: "d"}

    tags: dict[int, tuple | str] = {}
    for i in range(n_entries):
        off = ifd_off + 2 + 12 * i
        tag, typ, cnt, val_off = struct.unpack(endian + "HHII", buf[off : off + 12])
        sz = type_sizes.get(typ, 1) * cnt
        raw = buf[off + 8 : off + 12][:sz] if sz <= 4 else buf[val_off : val_off + sz]
        if typ == 2:
            tags[tag] = raw.decode("latin1", errors="replace").rstrip("\x00")
        elif typ in type_fmt:
            tags[tag] = struct.unpack(endian + str(cnt) + type_fmt[typ], raw)

    width = int(tags[256][0])  # type: ignore[index]
    height = int(tags[257][0])  # type: ignore[index]
    bps = int(tags[258][0])  # type: ignore[index]
    comp = int(tags[259][0])  # type: ignore[index]
    predictor = int(tags.get(317, (1,))[0])  # type: ignore[index]
    tw = int(tags[322][0])  # type: ignore[index]
    th = int(tags[323][0])  # type: ignore[index]
    offsets = tags[324]
    counts = tags[325]
    pixel_scale = tags[33550]
    tiepoint = tags[33922]
    ellipsoid = tags.get(34736, (298.257223563, 6378137.0))
    nodata_str = str(tags.get(42113, "-32768")).strip()
    nodata = int(round(float(nodata_str))) if nodata_str else -32768

    if bps != 16 or comp != 8:
        raise ValueError(f"Unsupported SoilGrids GeoTIFF format in {tif_path}: bps={bps}, compression={comp}")

    dx = float(pixel_scale[0])  # type: ignore[index]
    dy = float(pixel_scale[1])  # type: ignore[index]
    x0 = float(tiepoint[3])  # type: ignore[index]
    y0 = float(tiepoint[4])  # type: ignore[index]
    # Tag 34736 stores GeoDoubleParams (inv_flattening, semi_major_axis) for SoilGrids WGS84 Homolosine
    radius_m = float(ellipsoid[1]) if len(ellipsoid) >= 2 and float(ellipsoid[1]) > 1.0e6 else 6378137.0  # type: ignore[arg-type,index]

    ntx = (width + tw - 1) // tw
    nty = (height + th - 1) // th
    img = np.full((height, width), nodata, dtype=np.int16)
    dt_i2 = np.dtype("<i2" if endian == "<" else ">i2")
    for ty in range(nty):
        for tx in range(ntx):
            idx = ty * ntx + tx
            cnt = int(counts[idx])  # type: ignore[index]
            if cnt <= 0:
                continue
            off = int(offsets[idx])  # type: ignore[index]
            raw_tile = zlib.decompress(buf[off : off + cnt])
            tile = np.frombuffer(raw_tile, dtype=dt_i2).reshape(th, tw)
            if predictor == 2:
                tile = np.cumsum(tile.astype(np.int32), axis=1).astype(np.int16)
            y0_t, y1_t = ty * th, min((ty + 1) * th, height)
            x0_t, x1_t = tx * tw, min((tx + 1) * tw, width)
            img[y0_t:y1_t, x0_t:x1_t] = tile[: y1_t - y0_t, : x1_t - x0_t]

    return img, x0, y0, dx, dy, radius_m, nodata


def _igh_forward_xy(lat_deg: np.ndarray, lon_deg: np.ndarray, radius_m: float = 6378137.0) -> tuple[np.ndarray, np.ndarray]:
    """Interrupted Goode Homolosine forward projection (Snyder, 1987, p. 251; PROJ `+proj=igh`)."""
    phi = np.deg2rad(lat_deg.astype(np.float64))
    lam = np.deg2rad(lon_deg.astype(np.float64))
    phi_join = math.radians(40.0 + 44.0 / 60.0 + 11.8 / 3600.0)
    y_corr = 0.0528035274542 * radius_m

    lam0 = np.where(
        phi >= 0.0,
        np.where(lon_deg < -40.0, math.radians(-100.0), math.radians(30.0)),
        np.where(
            lon_deg < -100.0,
            math.radians(-160.0),
            np.where(
                lon_deg < -20.0,
                math.radians(-60.0),
                np.where(lon_deg < 80.0, math.radians(20.0), math.radians(140.0)),
            ),
        ),
    )

    # Sinusoidal zone (|phi| <= 40d44'11.8")
    x_sin = radius_m * (lam0 + (lam - lam0) * np.cos(phi))
    y_sin = radius_m * phi

    # Mollweide polar zones: solve 2*theta + sin(2*theta) = pi * sin(|phi|) via Newton iteration
    abs_phi = np.abs(phi)
    rhs = math.pi * np.sin(abs_phi)
    th_m = abs_phi.copy()
    for _ in range(7):
        f = 2.0 * th_m + np.sin(2.0 * th_m) - rhs
        df = 2.0 * (1.0 + np.cos(2.0 * th_m)) + 1.0e-12
        th_m = th_m - f / df
    sqrt2 = math.sqrt(2.0)
    x_mol = radius_m * lam0 + (radius_m * 2.0 * sqrt2 / math.pi) * (lam - lam0) * np.cos(th_m)
    y_mol = np.sign(phi) * (radius_m * sqrt2 * np.sin(th_m) - y_corr)

    is_sin = abs_phi <= phi_join
    return np.where(is_sin, x_sin, x_mol), np.where(is_sin, y_sin, y_mol)


def _sample_igh_to_latlon(tif_path: Path, lat_1d: np.ndarray, lon_1d: np.ndarray) -> np.ndarray:
    """Reproject one Goode Homolosine SoilGrids GeoTIFF to `[ny, nx]` float32 (`NaN` where nodata)."""
    img, x0, y0, dx, dy, radius_m, nodata = _decode_tiled_int16_geotiff(tif_path)
    h, w = img.shape
    lat2, lon2 = np.meshgrid(lat_1d, lon_1d, indexing="ij")
    out = np.full((lat_1d.shape[0], lon_1d.shape[0]), np.nan, dtype=np.float32)

    chunk = 300
    for j0 in range(0, lat_1d.shape[0], chunk):
        j1 = min(j0 + chunk, lat_1d.shape[0])
        x, y = _igh_forward_xy(lat2[j0:j1], lon2[j0:j1], radius_m=radius_m)
        col = np.rint((x - x0) / dx).astype(np.int32)
        row = np.rint((y0 - y) / dy).astype(np.int32)
        in_b = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        vals = np.full(col.shape, np.nan, dtype=np.float32)
        raw_v = img[np.clip(row, 0, h - 1), np.clip(col, 0, w - 1)]
        ok = in_b & (raw_v != nodata) & (raw_v >= 0) & (raw_v <= 1000)
        vals[ok] = raw_v[ok].astype(np.float32)
        out[j0:j1] = vals
    return out


def _nearest_land_fill_2d(field: np.ndarray, fallback_gkg: float) -> np.ndarray:
    """Fill ocean/glaciated/unmapped NaNs from nearest valid land cell (periodic in longitude)."""
    valid = np.isfinite(field)
    if not np.any(valid):
        return np.full_like(field, fallback_gkg, dtype=np.float32)
    if np.all(valid):
        return field.astype(np.float32, copy=False)
    # Pad longitude periodically by 1/4 globe so EDT wraps cleanly across +-180 deg
    ny, nx = field.shape
    pad = nx // 4
    ext = np.concatenate([field[:, -pad:], field, field[:, :pad]], axis=1)
    ext_invalid = ~np.isfinite(ext)
    _, inds = distance_transform_edt(ext_invalid, return_indices=True)
    filled_ext = ext[inds[0], inds[1]]
    return filled_ext[:, pad : pad + nx].astype(np.float32)


def build_soilgrids_zarr_cache(raw_tif_dir: Path, zarr_out_path: Path) -> Path:
    """Aggregate 12 SoilGrids v2.0 5000 m GeoTIFFs into a 5-layer `[5, 1800, 3600]` Zarr v3 store."""
    import zarr

    lat_1d = -90.0 + (np.arange(_GRID_NY, dtype=np.float64) + 0.5) * (180.0 / _GRID_NY)
    lon_1d = -180.0 + (np.arange(_GRID_NX, dtype=np.float64) + 0.5) * (360.0 / _GRID_NX)

    arrays_out: dict[str, np.ndarray] = {}
    for var, fallback in (("sand", DEFAULT_SAND_FRAC * 1000.0), ("clay", DEFAULT_CLAY_FRAC * 1000.0)):
        src_layers: list[np.ndarray] = []
        for depth in SOILGRIDS_DEPTHS:
            tif = raw_tif_dir / f"{var}_{depth}_mean_5000.tif"
            if not tif.is_file():
                raise FileNotFoundError(f"Missing SoilGrids GeoTIFF: {tif}")
            src_layers.append(_sample_igh_to_latlon(tif, lat_1d, lon_1d))

        out_5l = np.empty((len(_AOBA_LAYER_BOUNDS_M), _GRID_NY, _GRID_NX), dtype=np.int16)
        prev_filled: np.ndarray | None = None
        for k, (z0, z1) in enumerate(_AOBA_LAYER_BOUNDS_M):
            w_sum = np.zeros((_GRID_NY, _GRID_NX), dtype=np.float32)
            v_sum = np.zeros((_GRID_NY, _GRID_NX), dtype=np.float32)
            for s_idx, (sz0, sz1) in enumerate(_SOILGRIDS_INTERVALS_M):
                ov = max(0.0, min(z1, sz1) - max(z0, sz0))
                if ov <= 0.0:
                    continue
                arr = src_layers[s_idx]
                ok = np.isfinite(arr)
                v_sum[ok] += ov * arr[ok]
                w_sum[ok] += ov
            layer_f = np.full((_GRID_NY, _GRID_NX), np.nan, dtype=np.float32)
            has_w = w_sum > 0.0
            layer_f[has_w] = v_sum[has_w] / w_sum[has_w]
            if prev_filled is not None:
                # Where depth-partial pixels lack deeper horizons, carry down deepest valid layer
                miss = ~np.isfinite(layer_f)
                layer_f[miss] = prev_filled[miss]
            filled = _nearest_land_fill_2d(layer_f, fallback)
            filled = np.clip(filled, 10.0, 980.0)
            prev_filled = filled
            out_5l[k] = np.rint(filled).astype(np.int16)
        arrays_out[f"{var}_gkg"] = out_5l

    # Enforce sand + clay <= 980 g/kg per layer & pixel
    s_arr = arrays_out["sand_gkg"].astype(np.int32)
    c_arr = arrays_out["clay_gkg"].astype(np.int32)
    tot = s_arr + c_arr
    over = tot > 980
    if np.any(over):
        scale = 980.0 / tot[over].astype(np.float64)
        s_arr[over] = np.rint(s_arr[over] * scale).astype(np.int32)
        c_arr[over] = np.rint(c_arr[over] * scale).astype(np.int32)
        arrays_out["sand_gkg"] = s_arr.astype(np.int16)
        arrays_out["clay_gkg"] = c_arr.astype(np.int16)

    tmp_zarr = zarr_out_path.with_name(f".{zarr_out_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        root = zarr.open_group(str(tmp_zarr), mode="w", zarr_format=3)
        root.attrs.update(
            {
                "source": "ISRIC SoilGrids v2.0 5000m aggregated (Poggio et al., 2021, CC-BY 4.0)",
                "projection": "WGS84 lat-lon 6-arc-min (0.1 deg)",
                "units": "g kg-1",
                "aoba_layer_depths_m": [0.05, 0.15, 0.40, 0.80, 1.60],
                "nearest_land_filled": True,
            }
        )
        root.create_array("lat", data=lat_1d.astype(np.float32), chunks=(_GRID_NY,))
        root.create_array("lon", data=lon_1d.astype(np.float32), chunks=(_GRID_NX,))
        root.create_array("sand_gkg", data=arrays_out["sand_gkg"], chunks=(1, 450, 900))
        root.create_array("clay_gkg", data=arrays_out["clay_gkg"], chunks=(1, 450, 900))
        (tmp_zarr / "_COMPLETE").write_text("ok\n", encoding="utf-8")
        if zarr_out_path.exists():
            shutil.rmtree(zarr_out_path)
        os.replace(tmp_zarr, zarr_out_path)
    finally:
        if tmp_zarr.exists():
            shutil.rmtree(tmp_zarr, ignore_errors=True)
    return zarr_out_path


def load_soilgrids_zarr(soil_texture_dir: str | Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load cached `(sand_gkg, clay_gkg)` int16 arrays of shape `[5, 1800, 3600]`."""
    import zarr

    base_dir = ensure_soil_texture_data(soil_texture_dir, auto_download=True, verbose=True)
    zp = base_dir / SOIL_TEXTURE_ZARR_NAME
    if not (zp / "_COMPLETE").is_file():
        raise FileNotFoundError(
            f"SoilGrids Zarr v3 cache missing at {zp}. Run `setup_aoba.py` or enable auto-download."
        )
    root = zarr.open_group(str(zp), mode="r")
    sand = np.asarray(root["sand_gkg"][:], dtype=np.int16)
    clay = np.asarray(root["clay_gkg"][:], dtype=np.int16)
    return sand, clay


def sample_soil_texture_for_mesh(
    mesh: object,
    soil_texture_dir: str | Path | None = None,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Area-average 5-layer ISRIC SoilGrids v2.0 mineral `(sand_frac, clay_frac)` onto SCVT cells `[5, N_cells]`."""
    sand_gkg, clay_gkg = load_soilgrids_zarr(soil_texture_dir)
    n_layers, ny_full, nx_full = sand_gkg.shape

    xyz_cell = np.asarray(mesh.xyz_cell.detach().cpu().to(torch.float64).numpy())  # type: ignore[attr-defined]
    n_cells = int(xyz_cell.shape[0])
    surf_type_np = np.asarray(mesh.surf_type.detach().cpu().numpy(), dtype=np.int64)  # type: ignore[attr-defined]

    # Choose stride so coarse meshes (AG0..AG5) aggregate smoothly and fast while AG6+ uses full 6-arc-min grid
    mean_dx_deg = math.sqrt(41252.96 / max(n_cells, 1))
    stride = 1 if mean_dx_deg < 1.2 else (2 if mean_dx_deg < 2.8 else 4)
    s_sub = sand_gkg[:, ::stride, ::stride].astype(np.float32) * 1.0e-3
    c_sub = clay_gkg[:, ::stride, ::stride].astype(np.float32) * 1.0e-3
    ny, nx = s_sub.shape[1], s_sub.shape[2]

    dlat_rad = math.pi / ny
    dlon_rad = 2.0 * math.pi / nx
    lats = -0.5 * math.pi + (np.arange(ny, dtype=np.float64) + 0.5) * dlat_rad
    lons = -math.pi + (np.arange(nx, dtype=np.float64) + 0.5) * dlon_rad
    cos_lat = np.maximum(np.cos(lats), 1.0e-5)
    cos_lon = np.cos(lons)
    sin_lon = np.sin(lons)

    tree = cKDTree(xyz_cell)
    w_tot = np.zeros(n_cells, dtype=np.float64)
    sand_sum = np.zeros((n_layers, n_cells), dtype=np.float64)
    clay_sum = np.zeros((n_layers, n_cells), dtype=np.float64)

    chunk = 180
    for j0 in range(0, ny, chunk):
        j1 = min(j0 + chunk, ny)
        clat = np.cos(lats[j0:j1])[:, None]
        slat = np.sin(lats[j0:j1])[:, None]
        px_xyz = np.column_stack(
            [
                (clat * cos_lon[None, :]).ravel(),
                (clat * sin_lon[None, :]).ravel(),
                np.broadcast_to(slat, (j1 - j0, nx)).ravel(),
            ]
        )
        _, cid = tree.query(px_xyz, workers=-1)
        w_px = np.broadcast_to(cos_lat[j0:j1, None], (j1 - j0, nx)).ravel()
        np.add.at(w_tot, cid, w_px)
        for k in range(n_layers):
            np.add.at(sand_sum[k], cid, w_px * s_sub[k, j0:j1].ravel())
            np.add.at(clay_sum[k], cid, w_px * c_sub[k, j0:j1].ravel())

    has_px = w_tot > 0.0
    sand_cell = np.full((n_layers, n_cells), DEFAULT_SAND_FRAC, dtype=np.float32)
    clay_cell = np.full((n_layers, n_cells), DEFAULT_CLAY_FRAC, dtype=np.float32)
    if np.any(has_px):
        sand_cell[:, has_px] = (sand_sum[:, has_px] / w_tot[None, has_px]).astype(np.float32)
        clay_cell[:, has_px] = (clay_sum[:, has_px] / w_tot[None, has_px]).astype(np.float32)

    # Nearest-pixel fallback for ultra-fine cells containing zero subsampled grid points
    if np.any(~has_px):
        miss_idx = np.flatnonzero(~has_px)
        m_xyz = xyz_cell[miss_idx]
        m_lat = np.arcsin(np.clip(m_xyz[:, 2], -1.0, 1.0))
        m_lon = np.arctan2(m_xyz[:, 1], m_xyz[:, 0])
        ri = np.clip(np.rint((m_lat + 0.5 * math.pi) / (math.pi / ny_full) - 0.5).astype(np.int32), 0, ny_full - 1)
        ci = np.mod(np.rint((m_lon + math.pi) / (2.0 * math.pi / nx_full) - 0.5).astype(np.int32), nx_full)
        sand_cell[:, miss_idx] = sand_gkg[:, ri, ci].astype(np.float32) * 1.0e-3
        clay_cell[:, miss_idx] = clay_gkg[:, ri, ci].astype(np.float32) * 1.0e-3

    # Enforce physical simplex bounds and reset ocean cells to neutral medium loam
    sand_cell = np.clip(sand_cell, 0.01, 0.97)
    clay_cell = np.clip(clay_cell, 0.01, 0.97)
    tot = sand_cell + clay_cell
    over = tot > 0.98
    if np.any(over):
        sand_cell[over] = sand_cell[over] * (0.98 / tot[over])
        clay_cell[over] = clay_cell[over] * (0.98 / tot[over])
    is_ocn = surf_type_np == 0
    if np.any(is_ocn):
        sand_cell[:, is_ocn] = DEFAULT_SAND_FRAC
        clay_cell[:, is_ocn] = DEFAULT_CLAY_FRAC

    out_dev = torch.device(device) if device is not None else mesh.xyz_cell.device  # type: ignore[attr-defined]
    return (
        torch.tensor(sand_cell, device=out_dev, dtype=dtype),
        torch.tensor(clay_cell, device=out_dev, dtype=dtype),
    )


def pedotransfer_mineral_properties(
    sand_frac: torch.Tensor,
    clay_frac: torch.Tensor,
    *,
    kappa_dry_ref: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute mineral soil `(porosity, b_clapp, psi_sat_m, k_sat_ms, cs_dry, kappa_dry)`.

    Uses Cosby et al. (1984, Table 4) for hydraulics, CLM5 Eq. 6.26 (Lawrence et al., 2020)
    for dry mineral heat capacity, and Johansen (1975) density/quartz scaling for dry thermal
    conductivity anchored to `kappa_dry_ref` at medium loam `(0.40, 0.20)`.
    """
    fs = torch.clamp(sand_frac, 0.01, 0.97)
    fc = torch.clamp(clay_frac, 0.01, 0.97)
    tot = fs + fc
    over = tot > 0.98
    scale = torch.where(over, 0.98 / torch.clamp(tot, min=1.0e-6), torch.ones_like(tot))
    fs = fs * scale
    fc = fc * scale
    f_silt = torch.clamp(1.0 - fs - fc, min=0.0)

    por = torch.clamp(0.489 - 0.126 * fs, 0.32, 0.55)
    b_clapp = torch.clamp(2.91 + 11.5 * fc, 2.5, 14.0)
    ln10 = math.log(10.0)
    psi_sat = -0.01 * torch.exp((1.88 - 1.31 * fs) * ln10)
    k_sat = 7.0556e-6 * torch.exp((-0.884 + 1.53 * fs) * ln10)

    cs_solid = (2.128 * fs + 2.385 * fc + 2.25 * f_silt) * 1.0e6
    cs_dry = cs_solid * (1.0 - por)

    rho_d = 2700.0 * (1.0 - por)
    rho_d0 = 2700.0 * (1.0 - (0.489 - 0.126 * DEFAULT_SAND_FRAC))
    f_joh = (0.135 * rho_d + 64.7) / (2700.0 - 0.947 * rho_d)
    f_joh0 = (0.135 * rho_d0 + 64.7) / (2700.0 - 0.947 * rho_d0)
    kappa_dry = float(kappa_dry_ref) * (f_joh / f_joh0) * torch.exp(0.45 * (fs - DEFAULT_SAND_FRAC))
    return por, b_clapp, psi_sat, k_sat, cs_dry, kappa_dry


def bare_soil_mineral_albedo_bounds(
    sand_top: torch.Tensor,
    clay_top: torch.Tensor,
    f_org_top: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(alb_vis_wet, alb_vis_dry, alb_nir_wet, alb_nir_dry)` from mineral texture & organic fraction.

    Reproduces exact medium-loam baseline `(0.10, 0.20, 0.20, 0.36)` at `(0.40, 0.20, 0.0)` while
    brightening quartz-rich desert sands and darkening clay- and organic-rich soils (Post et al., 2000).
    """
    fo = torch.clamp(f_org_top, 0.0, 0.85) if f_org_top is not None else torch.zeros_like(sand_top)
    d_qtz = (sand_top - DEFAULT_SAND_FRAC) - 0.35 * (clay_top - DEFAULT_CLAY_FRAC) - 0.60 * fo
    vis_wet = torch.clamp(0.10 + 0.08 * d_qtz, 0.05, 0.18)
    vis_dry = torch.clamp(0.20 + 0.20 * d_qtz, 0.11, 0.34)
    nir_wet = torch.clamp(0.20 + 0.14 * d_qtz, 0.10, 0.32)
    nir_dry = torch.clamp(0.36 + 0.24 * d_qtz, 0.20, 0.52)
    return vis_wet, vis_dry, nir_wet, nir_dry
