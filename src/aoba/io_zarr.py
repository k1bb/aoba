"""Unified Zarr v3 model I/O module (CF-1.11 / UGRID-1.0 compliant).

All simulation history streams, restart checkpoints, and preprocessed mesh caches
use Zarr v3 exclusively (`zarr_format=3`, `consolidated=False` per Zarr v3 spec).
Standalone NetCDF4 conversion is provided out-of-core in `scripts/zarr_to_netcdf.py`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any
import math
import numpy as np
import xarray as xr

from aoba._version import get_aoba_provenance

if TYPE_CHECKING:
    from aoba.coupled_model import AOBAState


def build_output_provenance_attrs(
    aoba_cfg: Any = None,
    out_cfg: Any = None,
    *,
    device: Any = None,
) -> dict[str, Any]:
    """Build Zarr-serializable version, git revision, hardware, and resolved-config attrs."""
    attrs: dict[str, Any] = get_aoba_provenance()
    attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
    if device is not None:
        try:
            from aoba.autotune import get_hardware_key

            attrs["hardware_key"] = get_hardware_key(device)
        except Exception:
            pass
    if aoba_cfg is not None:
        try:
            from aoba.params import extract_current_config_dict

            cfg_dict = extract_current_config_dict(aoba_cfg, out_cfg)
            attrs["config_json"] = json.dumps(cfg_dict, sort_keys=True, default=str)
        except Exception:
            pass
    return attrs


def write_run_provenance_toml(
    out_dir: str | Path,
    aoba_cfg: Any,
    out_cfg: Any = None,
    *,
    device: Any = None,
    filename: str = "run_config_resolved.toml",
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Write resolved TOML configuration with leading version and git-revision header comments."""
    from aoba.params import dump_aoba_toml, extract_current_config_dict

    out_path = Path(out_dir).expanduser() / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prov = get_aoba_provenance()
    created_utc = datetime.now(timezone.utc).isoformat()
    hw_key = ""
    if device is not None:
        try:
            from aoba.autotune import get_hardware_key

            hw_key = get_hardware_key(device)
        except Exception:
            hw_key = str(device)

    header_lines = [
        f"# aoba_version = {prov['aoba_version']}",
        f"# git_commit = {prov['git_commit']}",
        f"# git_commit_short = {prov['git_commit_short']}",
        f"# git_branch = {prov['git_branch']}",
        f"# git_dirty = {str(bool(prov['git_dirty'])).lower()}",
        f"# created_utc = {created_utc}",
    ]
    if hw_key:
        header_lines.append(f"# hardware_key = {hw_key}")
    if extra_meta:
        for k, v in extra_meta.items():
            header_lines.append(f"# {k} = {v}")

    cfg_dict = extract_current_config_dict(aoba_cfg, out_cfg)
    toml_body = dump_aoba_toml(cfg_dict)
    out_path.write_text("\n".join(header_lines) + "\n\n" + toml_body, encoding="utf-8")
    return out_path


_VALID_ZARR_COMPRESSORS = ("blosc_zstd", "blosc_lz4", "zstd", "none")
_VALID_ZARR_SHUFFLES = ("bitshuffle", "shuffle", "noshuffle")

_ZARR_COMP_SETTINGS: dict[str, Any] = {
    "compressor": "blosc_zstd",
    "clevel": 3,
    "shuffle": "bitshuffle",
    "keepbits": 16,
    "time_chunk_max": 24,
}


def configure_zarr_compression(
    *,
    compressor: str = "blosc_zstd",
    clevel: int = 3,
    shuffle: str = "bitshuffle",
    keepbits: int = 16,
    time_chunk_max: int = 24,
) -> dict[str, Any]:
    """Configure process-wide default Zarr v3 codec, shuffle, BitRound, and time chunking."""
    comp_norm = str(compressor or "blosc_zstd").strip().lower()
    if comp_norm not in _VALID_ZARR_COMPRESSORS:
        raise ValueError(f"Unsupported zarr_compressor={compressor!r}; expected one of {_VALID_ZARR_COMPRESSORS}")
    shuf_norm = str(shuffle or "bitshuffle").strip().lower()
    if shuf_norm not in _VALID_ZARR_SHUFFLES:
        raise ValueError(f"Unsupported zarr_shuffle={shuffle!r}; expected one of {_VALID_ZARR_SHUFFLES}")
    cl = max(1, min(9, int(clevel)))
    kb = int(keepbits)
    if kb != 0:
        kb = max(10, min(23, kb))
    tcm = max(1, int(time_chunk_max))
    _ZARR_COMP_SETTINGS.update(
        compressor=comp_norm, clevel=cl, shuffle=shuf_norm, keepbits=kb, time_chunk_max=tcm,
    )
    return dict(_ZARR_COMP_SETTINGS)


def get_zarr_compression_settings() -> dict[str, Any]:
    """Return a copy of active process-wide Zarr v3 compression settings."""
    return dict(_ZARR_COMP_SETTINGS)


def _build_zarr_encoding(
    ds: xr.Dataset,
    max_chunk_bytes: int = 64 * 1024 * 1024,
    *,
    compressor: str | None = None,
    clevel: int | None = None,
    shuffle: str | None = None,
    keepbits: int | None = None,
    time_chunk_max: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-variable Zarr v3 chunk shapes, codecs, optional BitRound, and bounded chunk bytes."""
    from zarr import codecs as zc

    comp_mode = str(_ZARR_COMP_SETTINGS["compressor"] if compressor is None else compressor).strip().lower()
    lvl = max(1, min(9, int(_ZARR_COMP_SETTINGS["clevel"] if clevel is None else clevel)))
    shuf = str(_ZARR_COMP_SETTINGS["shuffle"] if shuffle is None else shuffle).strip().lower()
    kb = int(_ZARR_COMP_SETTINGS["keepbits"] if keepbits is None else keepbits)
    t_max = max(1, int(_ZARR_COMP_SETTINGS["time_chunk_max"] if time_chunk_max is None else time_chunk_max))

    coord_names = set(ds.coords)
    enc: dict[str, dict[str, Any]] = {}
    for name in list(ds.data_vars) + list(ds.coords):
        var = ds[name]
        if var.ndim == 0 or int(var.size) == 0:
            continue
        itemsize = max(int(var.dtype.itemsize), 1)
        shape = tuple(int(s) for s in var.shape)
        chunks = list(shape)
        if "time" in var.dims:
            t_ax = var.dims.index("time")
            chunks[t_ax] = min(chunks[t_ax], t_max)
        # Split largest spatial dimension until total chunk bytes <= max_chunk_bytes
        split_dim = next((i for i, d in enumerate(var.dims) if d in ("n_cell", "n_cell_ocn", "n_edge", "n_vert")), var.ndim - 1)
        other_bytes = itemsize * max(1, math.prod(c for i, c in enumerate(chunks) if i != split_dim))
        max_len = max(1, int(max_chunk_bytes // other_bytes))
        if chunks[split_dim] > max_len:
            chunks[split_dim] = max_len

        var_enc: dict[str, Any] = {"chunks": tuple(chunks)}
        if comp_mode == "blosc_zstd":
            var_enc["compressors"] = [zc.BloscCodec(typesize=itemsize, cname="zstd", clevel=lvl, shuffle=shuf)]
        elif comp_mode == "blosc_lz4":
            var_enc["compressors"] = [zc.BloscCodec(typesize=itemsize, cname="lz4", clevel=lvl, shuffle=shuf)]
        elif comp_mode == "zstd":
            var_enc["compressors"] = [zc.ZstdCodec(level=lvl)]
        elif comp_mode == "none":
            var_enc["compressors"] = []
        else:
            raise ValueError(f"Unsupported zarr_compressor={comp_mode!r}")

        # Keep coordinates, static mesh/geometry fields (no time dim), and integer/boolean arrays strictly lossless;
        # apply BitRound only to time-dependent floating-point history data_vars.
        if kb > 0 and name not in coord_names and "time" in var.dims and np.issubdtype(var.dtype, np.floating):
            var_enc["filters"] = [zc.BitRound(keepbits=max(10, min(23, kb)))]
        enc[name] = var_enc
    return enc


def save_zarr(
    dataset: xr.Dataset,
    store_path: str | Path,
    overwrite: bool = True,
    *,
    compressor: str | None = None,
    clevel: int | None = None,
    shuffle: str | None = None,
    keepbits: int | None = None,
    time_chunk_max: int | None = None,
) -> Path:
    """Write an xarray.Dataset to a CF/UGRID-compliant Zarr v3 store."""
    path = Path(store_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "w-"
    ds = dataset.copy(deep=False)
    ds.attrs.setdefault("Conventions", "CF-1.11 UGRID-1.0")
    for k, v in build_output_provenance_attrs().items():
        ds.attrs.setdefault(k, v)
    enc = _build_zarr_encoding(
        ds,
        compressor=compressor,
        clevel=clevel,
        shuffle=shuffle,
        keepbits=keepbits,
        time_chunk_max=time_chunk_max,
    )
    ds.to_zarr(path, mode=mode, encoding=enc if enc else None, zarr_format=3, consolidated=False)
    return path


def append_zarr(
    dataset: xr.Dataset,
    store_path: str | Path,
    append_dim: str = "time",
    *,
    compressor: str | None = None,
    clevel: int | None = None,
    shuffle: str | None = None,
    keepbits: int | None = None,
    time_chunk_max: int | None = None,
) -> Path:
    """Atomically append a new time chunk to an existing Zarr v3 history store.

    Creates the store automatically if it does not yet exist.
    """
    path = Path(store_path).expanduser()
    if not path.exists():
        return save_zarr(
            dataset,
            path,
            overwrite=True,
            compressor=compressor,
            clevel=clevel,
            shuffle=shuffle,
            keepbits=keepbits,
            time_chunk_max=time_chunk_max,
        )
    existing_ds = xr.open_zarr(path, consolidated=False)
    existing_attrs = dict(existing_ds.attrs)
    drop_vars = [c for c in dataset.coords if c != append_dim and append_dim not in dataset[c].dims]
    # Keep schema compatibility when appending into an older Zarr store lacking newly added variables
    extra_vars = [v for v in dataset.data_vars if v not in existing_ds.data_vars]
    ds_step = dataset.drop_vars(drop_vars + extra_vars, errors="ignore").copy(deep=False)
    merged_attrs = {**existing_attrs, **ds_step.attrs}
    merged_attrs.setdefault("Conventions", "CF-1.11 UGRID-1.0")
    ds_step.attrs = merged_attrs
    ds_step.to_zarr(path, mode="a", append_dim=append_dim, zarr_format=3, consolidated=False)
    return path


def load_zarr(store_path: str | Path) -> xr.Dataset:
    """Open a Zarr v3 dataset lazily or eagerly via xarray."""
    path = Path(store_path).expanduser()
    return xr.open_zarr(path, consolidated=False)


def diagnose_subgrid_2d_fields(model: "AOBAState") -> dict[str, tuple]:
    """Compute column-integrated CRM, ICA radiative, and MAML surface 2D subgrid fields `[n_cell, ny, nx]`."""
    from aoba import constants as C
    from aoba.surface import SURF_OCEAN

    crm = model.crm
    nz, nc, ny, nx = crm.rho_d.shape
    m_sub = nc * ny * nx
    dz_4 = model.atmos.dz_c[:, :, None, None]

    def _rsub(t):
        n_t = int(t.numel()) // max(nc, 1)
        if n_t == ny * nx:
            return t.reshape(nc, ny, nx)
        if n_t > ny * nx and (n_t % max(ny * nx, 1) == 0):
            return t.reshape(nc, ny, nx, n_t // (ny * nx)).mean(dim=-1)
        if n_t > 0 and ((ny * nx) % n_t == 0):
            from aoba.coupled_model import _sfc_tile_to_crm, resolve_crm_sfc_tile_grid

            ny_t, nx_t = resolve_crm_sfc_tile_grid(ny, nx, n_t)
            return _sfc_tile_to_crm(t, nc, ny_t * nx_t, ny * nx, ny=ny, nx=nx, ny_t=ny_t, nx_t=nx_t).reshape(nc, ny, nx)
        return t.reshape(nc, -1).mean(dim=-1, keepdim=True).unsqueeze(-1).expand(nc, ny, nx)

    rc = model.rad_cache
    z_sub = _rsub(crm.rho_d[0].new_zeros(m_sub))
    rain_s = _rsub(rc["rain_sub"]) if "rain_sub" in rc else z_sub
    snow_s = _rsub(rc["snow_sub"]) if "snow_sub" in rc else z_sub
    sw1_dir_s = _rsub(rc["sw1_dir_sub"]) if "sw1_dir_sub" in rc else z_sub
    sw1_dif_s = _rsub(rc["sw1_dif_sub"]) if "sw1_dif_sub" in rc else z_sub
    sw2_dir_s = _rsub(rc["sw2_dir_sub"]) if "sw2_dir_sub" in rc else z_sub
    sw2_dif_s = _rsub(rc["sw2_dif_sub"]) if "sw2_dif_sub" in rc else z_sub
    lw_dn_s = _rsub(rc["lw_dn_sub"]) if "lw_dn_sub" in rc else z_sub
    olr_s = _rsub(rc["olr_sub"]) if "olr_sub" in rc else z_sub
    shf_s = _rsub(rc["shf_sub"]) if "shf_sub" in rc else z_sub
    evap_s = _rsub(rc["evap_sub"]) if "evap_sub" in rc else z_sub
    gpp_s = _rsub(rc["gpp_sub"]) if "gpp_sub" in rc else z_sub

    fields: dict[str, tuple] = {
        "lwp_sub": ((crm.rho_d * crm.q_c * dz_4).sum(dim=0), "kg m-2"),
        "iwp_sub": ((crm.rho_d * crm.q_i * dz_4).sum(dim=0), "kg m-2"),
        "w_max_sub": (crm.w.max(dim=0).values, "m s-1"),
        "precip_mm_day_sub": ((rain_s + snow_s) * C.SECONDS_PER_DAY, "mm day-1"),
        "sw1_dir_sub": (sw1_dir_s, "W m-2"),
        "sw1_dif_sub": (sw1_dif_s, "W m-2"),
        "sw_dn_sub": (sw1_dir_s + sw1_dif_s + sw2_dir_s + sw2_dif_s, "W m-2"),
        "lw_dn_sub": (lw_dn_s, "W m-2"),
        "olr_sub": (olr_s, "W m-2"),
        "shf_sub": (shf_s, "W m-2"),
        "evap_mm_day_sub": (evap_s * C.SECONDS_PER_DAY, "mm day-1"),
        "gpp_sub": (gpp_s, "umol m-2 s-1"),
    }

    if model.sfc_sub is not None:
        ss = model.sfc_sub
        t_sfc_s = _rsub(ss.t_ocean_ml.where(ss.surf_type == SURF_OCEAN, ss.t_canopy))
        fields["t_sfc_sub"] = (t_sfc_s, "K")
        fields["m_seaice_sub"] = (_rsub(ss.m_seaice), "kg m-2")
        fields["swe_land_sub"] = (_rsub(ss.swe_land), "kg m-2")
        fields["w_root_sub"] = (_rsub(ss.w_root), "kg m-2")
        fields["lai_sub"] = (_rsub(ss.bio.lai), "m2 m-2")

    return fields


def export_aoba_snapshot_xarray(
    model: "AOBAState",
    include_2d: bool = True,
    include_3d: bool = True,
    include_subgrid_2d: bool = True,
) -> xr.Dataset:
    """Package the current global `AOBAState` into a CF-1.11 / UGRID-1.0 `xarray.Dataset`."""
    from aoba import constants as C
    from aoba.coupled_model import diagnose_model_koppen_geiger
    from aoba.scvt_mesh import reconstruct_cell_winds
    from aoba.thermodynamics import diagnose_pressure_temperature

    mesh = model.mesh
    atmos = model.atmos
    sfc = model.sfc

    t_days = np.array([model.sim_time_sec / C.SECONDS_PER_DAY], dtype=np.float64)
    lat_deg = np.rad2deg(mesh.lat_cell.detach().cpu().numpy())
    lon_deg = np.rad2deg(mesh.lon_cell.detach().cpu().numpy())

    def _c1(t):
        return t.detach().cpu().numpy()[None, :]

    def _c2(t):
        # [nz, n_cell] -> [1, nz, n_cell]
        return t.detach().cpu().numpy()[None, :, :]

    def _c3(t):
        # [n_cell, ny, nx] -> [1, n_cell, ny, nx]
        return t.detach().cpu().numpy()[None, :, :, :]

    _, _, ny, nx = model.crm.rho_d.shape

    data_vars: dict[str, Any] = {
        "mesh2d": xr.DataArray(
            np.int32(0),
            attrs={
                "cf_role": "mesh_topology",
                "topology_dimension": 2,
                "face_dimension": "n_cell",
                "edge_dimension": "n_edge",
                "face_coordinates": "lon_cell lat_cell",
            },
        ),
        "area_cell": (("n_cell",), mesh.area_cell.detach().cpu().numpy(), {"units": "m2"}),
        "surf_type": (("n_cell",), mesh.surf_type.detach().cpu().numpy(), {"long_name": "0=Ocean, 1=Land, 2=IceSheet"}),
        "z_topo": (("n_cell",), mesh.z_topo.detach().cpu().numpy(), {"units": "m"}),
    }
    if include_2d:
        kg30, kg5 = diagnose_model_koppen_geiger(model)
        data_vars.update({
            "t_ocean_ml": (("time", "n_cell"), _c1(sfc.t_ocean_ml), {"units": "K"}),
            "t_canopy": (("time", "n_cell"), _c1(sfc.t_canopy), {"units": "K"}),
            "m_seaice": (("time", "n_cell"), _c1(sfc.m_seaice), {"units": "kg m-2"}),
            "swe_land": (("time", "n_cell"), _c1(sfc.swe_land), {"units": "kg m-2"}),
            "w_root": (("time", "n_cell"), _c1(sfc.w_root), {"units": "kg m-2"}),
            "lai": (("time", "n_cell"), _c1(sfc.bio.lai), {"units": "m2 m-2"}),
            "h_canopy": (("time", "n_cell"), _c1(sfc.bio.h_canopy), {"units": "m"}),
            "vcmax25_c3": (("time", "n_cell"), _c1(sfc.bio.vcmax25_c3), {"units": "umol m-2 s-1"}),
            "f_c4": (("time", "n_cell"), _c1(sfc.bio.f_c4), {"units": "1"}),
            "f_evg": (("time", "n_cell"), _c1(sfc.bio.f_evg if sfc.bio.f_evg is not None else sfc.bio.f_c4 * 0.0), {"units": "1"}),
            "chi_leaf": (("time", "n_cell"), _c1(sfc.bio.chi_leaf if sfc.bio.chi_leaf is not None else sfc.bio.f_c4 * 0.0), {"units": "1"}),
            "koppen_code": (("time", "n_cell"), _c1(kg30), {"long_name": "Beck et al. (2018) 1..30 class"}),
            "koppen_major": (("time", "n_cell"), _c1(kg5), {"long_name": "1=A, 2=B, 3=C, 4=D, 5=E"}),
        })
        if model.ozone is not None:
            data_vars["o3_tco_du"] = (("time", "n_cell"), _c1(model.ozone.tco_du), {"units": "DU"})
            data_vars["o3_sfc_ppbv"] = (("time", "n_cell"), _c1(model.ozone.o3_sfc_ppbv), {"units": "ppbv"})
        if getattr(model, "last_lightning", None) is not None:
            data_vars["lightning_flash_rate"] = (("time", "n_cell"), _c1(model.last_lightning.flash_tot_cell), {"units": "fl m-2 s-1"})
        if getattr(model, "last_red_sprites", None) is not None:
            data_vars["red_sprite_rate"] = (("time", "n_cell"), _c1(model.last_red_sprites.sprite_rate_cell), {"units": "sprites m-2 s-1"})
            data_vars["sprite_halo_rate"] = (("time", "n_cell"), _c1(model.last_red_sprites.halo_rate_cell), {"units": "halos m-2 s-1"})
            data_vars["sprite_red_1pn2_kr"] = (("time", "n_cell"), _c1(model.last_red_sprites.red_1pn2_kr_cell), {"units": "kR"})
            data_vars["sprite_z_init_km"] = (("time", "n_cell"), _c1(model.last_red_sprites.z_init_km_cell), {"units": "km"})
            data_vars["sprite_z_stop_km"] = (("time", "n_cell"), _c1(model.last_red_sprites.z_stop_km_cell), {"units": "km"})
            if getattr(model.last_red_sprites, "elves_rate_cell", None) is not None:
                data_vars["elves_rate"] = (("time", "n_cell"), _c1(model.last_red_sprites.elves_rate_cell), {"units": "elves m-2 s-1"})
            if getattr(model.last_red_sprites, "blue_jet_rate_cell", None) is not None:
                data_vars["blue_jet_rate"] = (("time", "n_cell"), _c1(model.last_red_sprites.blue_jet_rate_cell), {"units": "jets m-2 s-1"})
            if getattr(model.last_red_sprites, "gigantic_jet_rate_cell", None) is not None:
                data_vars["gigantic_jet_rate"] = (("time", "n_cell"), _c1(model.last_red_sprites.gigantic_jet_rate_cell), {"units": "jets m-2 s-1"})
        if getattr(model, "meso_nox", None) is not None:
            data_vars["nox_meso_ppbv"] = (("time", "n_cell"), _c1(model.meso_nox.nox_meso_ppbv), {"units": "ppbv"})
            data_vars["nlc_frac"] = (("time", "n_cell"), _c1(model.meso_nox.nlc_frac), {"units": "1"})
            data_vars["nlc_iwc_mg_m3"] = (("time", "n_cell"), _c1(model.meso_nox.nlc_iwc_mg_m3), {"units": "mg m-3"})
            data_vars["t_mesopause_k"] = (("time", "n_cell"), _c1(model.meso_nox.t_mesopause_k), {"units": "K"})
        if getattr(model, "volcanic_solar", None) is not None:
            from aoba.volcanic_solar import K_EXT_SW_M2_KG

            data_vars["volc_aod"] = (("time", "n_cell"), _c1(model.volcanic_solar.h2so4_strat_kgm2 * K_EXT_SW_M2_KG), {"units": "1"})
        if getattr(model, "maml_land", None) is not None:
            fw_c = model.maml_land.f_wetland.reshape(mesh.n_cells, -1).mean(dim=-1)
            data_vars["f_wetland"] = (("time", "n_cell"), _c1(fw_c), {"units": "1"})
        if getattr(model, "lakes", None) is not None:
            data_vars["f_lake"] = (("time", "n_cell"), _c1(model.lakes.f_lake), {"units": "1"})
            data_vars["h_lake"] = (("time", "n_cell"), _c1(model.lakes.h_lake), {"units": "m"})
            data_vars["t_lake_ml"] = (("time", "n_cell"), _c1(model.lakes.t_ml), {"units": "K"})
            data_vars["h_lake_ice"] = (("time", "n_cell"), _c1(model.lakes.h_ice), {"units": "m"})
        if getattr(model, "water_isotopes", None) is not None:
            data_vars["d18o_precip_permil"] = (("time", "n_cell"), _c1(model.water_isotopes.d18o_precip_permil), {"units": "permil"})
            data_vars["d18o_snow_permil"] = (("time", "n_cell"), _c1(model.water_isotopes.d18o_snow_permil), {"units": "permil"})
        if getattr(model, "prognostic_co2", None) is not None and model.prognostic_co2.co2_vmr is not None:
            data_vars["co2_sfc_ppmv"] = (("time", "n_cell"), _c1(model.prognostic_co2.co2_vmr[0] * 1.0e6), {"units": "ppmv"})
        if model.icesheet is not None:
            data_vars["h_ice"] = (("time", "n_cell"), _c1(model.icesheet.h_ice), {"units": "m"})
            data_vars["z_topo_dyn"] = (("time", "n_cell"), _c1(mesh.z_topo), {"units": "m"})
        if getattr(model, "river", None) is not None and getattr(model.river, "w_gw_ren", None) is not None:
            data_vars["w_gw_ren_kg"] = (("time", "n_cell"), _c1(model.river.w_gw_ren), {"units": "kg"})
            data_vars["w_gw_nonren_kg"] = (("time", "n_cell"), _c1(model.river.w_gw_nonren), {"units": "kg"})
            data_vars["gw_pumping_cost_mult"] = (("time", "n_cell"), _c1(model.river.pumping_cost_mult), {"units": "1"})
            data_vars["dam_hydro_cap_factor"] = (("time", "n_cell"), _c1(model.river.hydro_cap_factor), {"units": "1"})
        if getattr(model, "terrestrial_fauna", None) is not None:
            _nc_z = int(mesh.n_cells)
            _fm_s = model.terrestrial_fauna.fauna_mass.sum(dim=-1)
            data_vars["fauna_mass_tot_kgc_m2"] = (("time", "n_cell"), _c1(_fm_s if int(_fm_s.shape[0]) == _nc_z else _fm_s.view(_nc_z, -1).mean(dim=1)), {"units": "kg C m-2"})
        if model.land_carbon is not None and getattr(model.land_carbon, "c_som_p", None) is not None:
            _nc_z = int(mesh.n_cells)
            _lcp_s = model.land_carbon.c_som_p
            data_vars["soil_c_som_p"] = (("time", "n_cell"), _c1(_lcp_s if int(_lcp_s.shape[0]) == _nc_z else _lcp_s.view(_nc_z, -1).mean(dim=1)), {"units": "kg C m-2"})
        if model.land_carbon is not None and getattr(model.land_carbon, "p_sol", None) is not None:
            _nc_z = int(mesh.n_cells)
            _lpp_s = model.land_carbon.p_sol
            data_vars["soil_p_sol"] = (("time", "n_cell"), _c1(_lpp_s if int(_lpp_s.shape[0]) == _nc_z else _lpp_s.view(_nc_z, -1).mean(dim=1)), {"units": "kg P m-2"})
        if model.aerosols is not None and getattr(model.aerosols, "mam4_aged_frac", None) is not None:
            data_vars["mam4_aged_frac_sfc"] = (("time", "n_cell"), _c1(model.aerosols.mam4_aged_frac[0]), {"units": "1"})
        if getattr(model, "socioecon", None) is not None:
            se = model.socioecon
            nid_np = se.nation_id.detach().cpu().numpy()
            w_cell_np = np.where(
                nid_np >= 0,
                se.bargaining_power_w[np.clip(nid_np, 0, max(se.n_nations - 1, 0))] if se.n_nations > 0 else 0.0,
                0.0,
            ).astype(np.float32)
            data_vars["nation_id"] = (("time", "n_cell"), nid_np.astype(np.int32)[None, :], {"long_name": "Contiguous HESM nation ID (-1 non-land)"})
            data_vars["population"] = (("time", "n_cell"), _c1(se.population), {"units": "persons"})
            data_vars["gdp"] = (("time", "n_cell"), _c1(se.gdp_cell), {"units": "TUSD_2015 yr-1"})
            data_vars["bargaining_power_w"] = (("time", "n_cell"), w_cell_np[None, :], {"units": "1", "long_name": "National bargaining power W_b mapped to cells"})
            data_vars["tfp_climate_level_mult"] = (("time", "n_cell"), _c1(se.tfp_climate_mult), {"units": "1", "long_name": "Contemporary TFP climate level multiplier Omega_i"})
            data_vars["capital_disaster_depr"] = (("time", "n_cell"), _c1(se.capital_disaster_depr), {"units": "yr-1", "long_name": "Direct flood/surge disaster capital depreciation rate"})
            if getattr(se, "f_solar_pv_cell", None) is not None:
                data_vars["f_solar_pv"] = (("time", "n_cell"), _c1(se.f_solar_pv_cell), {"units": "1", "long_name": "Utility-scale solar PV ground-cover fraction"})
            if se.n_nations > 0:
                lev = se.levers
                data_vars["nation_bargaining_power_w"] = (("time", "n_nation"), np.asarray(se.bargaining_power_w, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_carbon_tax_usd_tco2"] = (("time", "n_nation"), np.asarray(lev.carbon_tax_usd_tco2, dtype=np.float32)[None, :], {"units": "USD (tCO2)-1"})
                data_vars["nation_desulfurization_rate"] = (("time", "n_nation"), np.asarray(lev.desulfurization_rate, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_clean_subsidy_rate"] = (("time", "n_nation"), np.asarray(lev.clean_subsidy_rate, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_fossil_subsidy_rate"] = (("time", "n_nation"), np.asarray(lev.fossil_subsidy_rate, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_adaptation_invest_rate"] = (("time", "n_nation"), np.asarray(lev.adaptation_invest_rate, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_ndc_target_frac"] = (("time", "n_nation"), np.asarray(lev.ndc_target_frac, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_join_cbam"] = (("time", "n_nation"), np.asarray(lev.join_cbam, dtype=np.int8)[None, :], {"units": "1"})
                data_vars["nation_sai_so2_tg_yr"] = (("time", "n_nation"), np.asarray(lev.sai_so2_tg_yr, dtype=np.float32)[None, :], {"units": "Tg SO2 yr-1"})
                data_vars["nation_sai_moratorium_vote"] = (("time", "n_nation"), np.asarray(lev.sai_moratorium_vote, dtype=np.int8)[None, :], {"units": "1"})
                data_vars["nation_voter_approval"] = (("time", "n_nation"), np.asarray(se.voter_approval, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_oilgas_reserve_pgc"] = (("time", "n_nation"), np.asarray(se.nation_oilgas_reserve_pgc, dtype=np.float32)[None, :], {"units": "Pg C"})
                data_vars["nation_coal_reserve_pgc"] = (("time", "n_nation"), np.asarray(se.nation_coal_reserve_pgc, dtype=np.float32)[None, :], {"units": "Pg C"})
                data_vars["nation_fuel_trade_balance_tusd"] = (("time", "n_nation"), np.asarray(se.nation_fuel_trade_balance_tusd, dtype=np.float32)[None, :], {"units": "TUSD_2015 yr-1"})
                data_vars["nation_public_health_index"] = (("time", "n_nation"), np.asarray(se.nation_public_health_index, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_water_security_index"] = (("time", "n_nation"), np.asarray(se.nation_water_security_index, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_poverty_rate_pct"] = (("time", "n_nation"), np.asarray(se.nation_poverty_rate_pct, dtype=np.float32)[None, :], {"units": "%"})
                data_vars["nation_old_age_dependency"] = (("time", "n_nation"), np.asarray(se.nation_old_age_dep, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_debt_to_gdp"] = (("time", "n_nation"), np.asarray(se.nation_debt_to_gdp, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_unemployment_rate"] = (("time", "n_nation"), np.asarray(se.nation_unemployment_rate, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_income_tax_rate"] = (("time", "n_nation"), np.asarray(lev.income_tax_rate, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_import_tariff_rate"] = (("time", "n_nation"), np.asarray(lev.import_tariff_rate, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_social_transfer_rate"] = (("time", "n_nation"), np.asarray(lev.social_transfer_rate, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_biofuel_cropland_share"] = (("time", "n_nation"), np.asarray(lev.biofuel_cropland_share, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_biofuel_ej_yr"] = (("time", "n_nation"), np.asarray(se.nation_biofuel_ej_yr, dtype=np.float32)[None, :], {"units": "EJ yr-1"})
                data_vars["nation_align_with_id"] = (("time", "n_nation"), np.asarray(lev.align_with_nation_id, dtype=np.int16)[None, :], {"units": "1"})
                data_vars["nation_policy_alignment_strength"] = (("time", "n_nation"), np.asarray(lev.policy_alignment_strength, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_bloc_leader_id"] = (("time", "n_nation"), np.asarray(se.nation_bloc_leader_id, dtype=np.int16)[None, :], {"units": "1"})
                data_vars["nation_market_integration"] = (("time", "n_nation"), np.asarray(se.nation_market_integration, dtype=np.float32)[None, :], {"units": "1"})
                ct_arr = getattr(se, "cabinet_traits", None)
                if isinstance(ct_arr, np.ndarray) and ct_arr.shape == (se.n_nations, 3):
                    data_vars["nation_trait_horizon"] = (("time", "n_nation"), np.asarray(ct_arr[:, 0], dtype=np.float32)[None, :], {"units": "1"})
                    data_vars["nation_trait_openness"] = (("time", "n_nation"), np.asarray(ct_arr[:, 1], dtype=np.float32)[None, :], {"units": "1"})
                    data_vars["nation_trait_redistribution"] = (("time", "n_nation"), np.asarray(ct_arr[:, 2], dtype=np.float32)[None, :], {"units": "1"})
        if model.ogcm is not None:
            og = model.ogcm
            ocn_dim = "n_cell_ocn" if model.ocn_mesh is not None else "n_cell"
            data_vars["ocn_eta"] = (("time", ocn_dim), _c1(og.eta), {"units": "m"})
            data_vars["ocn_sss"] = (("time", ocn_dim), _c1(og.sal[0]), {"units": "psu"})
            if og.bgc is not None:
                data_vars["ocn_chl_sfc"] = (("time", ocn_dim), _c1(og.bgc.chl[0]), {"units": "mg m-3"})
                if og.bgc.o2 is not None:
                    data_vars["ocn_o2_sfc"] = (("time", ocn_dim), _c1(og.bgc.o2[0]), {"units": "mmol m-3"})
                if og.bgc.omz_col_frac is not None:
                    data_vars["ocn_omz_frac"] = (("time", ocn_dim), _c1(og.bgc.omz_col_frac), {"units": "1"})
                if getattr(og.bgc, "doc_sl", None) is not None:
                    data_vars["ocn_doc_sl_sfc"] = (("time", ocn_dim), _c1(og.bgc.doc_sl[0]), {"units": "mmol C m-3"})
                    data_vars["ocn_nh4_sfc"] = (("time", ocn_dim), _c1(og.bgc.nh4[0]), {"units": "mmol N m-3"})
                    data_vars["ocn_no2_sfc"] = (("time", ocn_dim), _c1(og.bgc.no2[0]), {"units": "mmol N m-3"})
                if getattr(og.bgc, "n2o_ocn_moln_m2s", None) is not None:
                    data_vars["ocn_n2o_flux"] = (("time", ocn_dim), _c1(og.bgc.n2o_ocn_moln_m2s), {"units": "mol N m-2 s-1"})
            if getattr(model, "marine_fish", None) is not None:
                data_vars["fish_biomass_gm2"] = (("time", ocn_dim), _c1(model.marine_fish.fish_biomass_gm2), {"units": "g C m-2"})
                data_vars["fish_catch_kgc_m2s"] = (("time", ocn_dim), _c1(model.marine_fish.fish_catch_kgc_m2s), {"units": "kg C m-2 s-1"})
                data_vars["fish_metabolic_o2_phi"] = (("time", ocn_dim), _c1(model.marine_fish.metabolic_o2_phi), {"units": "1"})
            if getattr(model, "icebergs", None) is not None:
                data_vars["berg_mass_tot_kgm2"] = (("time", ocn_dim), _c1(model.icebergs.berg_mass_tot_kgm2), {"units": "kg m-2"})
                data_vars["berg_fw_melt_kgm2s"] = (("time", ocn_dim), _c1(model.icebergs.fw_melt_kgm2s), {"units": "kg m-2 s-1"})
            if getattr(model, "ocean_waves", None) is not None:
                data_vars["wave_hs_m"] = (("time", ocn_dim), _c1(model.ocean_waves.hs_m), {"units": "m"})
            if og.h_bl is not None:
                data_vars["ocn_h_bl"] = (("time", ocn_dim), _c1(og.h_bl), {"units": "m"})
            from aoba.ocean_ogcm import diagnose_ocean_mld_003
            data_vars["ocn_mld"] = (("time", ocn_dim), _c1(diagnose_ocean_mld_003(og)), {"units": "m"})
    if include_3d:
        from aoba.scvt_ac_grid import get_atmos_cell_winds

        u_c, v_c = get_atmos_cell_winds(mesh, atmos)
        pres_c, _, temp_c = diagnose_pressure_temperature(atmos.rho_d, atmos.theta_m, atmos.q_v)
        data_vars.update({
            "temp": (("time", "nz", "n_cell"), _c2(temp_c), {"units": "K"}),
            "pres": (("time", "nz", "n_cell"), _c2(pres_c), {"units": "Pa"}),
            "q_v": (("time", "nz", "n_cell"), _c2(atmos.q_v), {"units": "kg kg-1"}),
            "u_zonal": (("time", "nz", "n_cell"), _c2(u_c), {"units": "m s-1"}),
            "v_merid": (("time", "nz", "n_cell"), _c2(v_c), {"units": "m s-1"}),
        })
        if model.ozone is not None:
            data_vars["o3_vmr"] = (("time", "nz", "n_cell"), _c2(model.ozone.o3_vmr), {"units": "mol mol-1"})
        if model.ogcm is not None:
            og = model.ogcm
            ocn_mesh_z = model.ocn_mesh if model.ocn_mesh is not None else mesh
            ocn_dim = "n_cell_ocn" if model.ocn_mesh is not None else "n_cell"
            uo_c, vo_c = reconstruct_cell_winds(ocn_mesh_z, og.u_edge * og.wet_e.to(og.u_edge.dtype))
            wo_c = 0.5 * (og.w_vel[:-1] + og.w_vel[1:])
            data_vars.update({
                "ocn_temp": (("time", "nz_ocn", ocn_dim), _c2(og.temp), {"units": "K"}),
                "ocn_sal": (("time", "nz_ocn", ocn_dim), _c2(og.sal), {"units": "psu"}),
                "ocn_u_zonal": (("time", "nz_ocn", ocn_dim), _c2(uo_c), {"units": "m s-1"}),
                "ocn_v_merid": (("time", "nz_ocn", ocn_dim), _c2(vo_c), {"units": "m s-1"}),
                "ocn_w_vel": (("time", "nz_ocn", ocn_dim), _c2(wo_c), {"units": "m s-1"}),
            })
    if include_subgrid_2d:
        for k, (val, unit) in diagnose_subgrid_2d_fields(model).items():
            data_vars[k] = (("time", "n_cell", "crm_y", "crm_x"), _c3(val), {"units": unit})

    cal_units = f"days since {model.calendar.start_date} 00:00:00"
    cal_attr = str(model.calendar.calendar_type)
    coords: dict[str, Any] = {
        "time": ("time", t_days, {"units": cal_units, "calendar": cal_attr}),
        "lat_cell": ("n_cell", lat_deg, {"units": "degrees_north", "standard_name": "latitude"}),
        "lon_cell": ("n_cell", lon_deg, {"units": "degrees_east", "standard_name": "longitude"}),
    }
    if getattr(model.mesh, "is_planar", False) and hasattr(model.mesh, "planar_x_m"):
        coords["x_cell_km"] = ("n_cell", model.mesh.planar_x_m.detach().cpu().numpy() * 1.0e-3, {"units": "km", "long_name": "Planar hexagon x coordinate"})
        coords["y_cell_km"] = ("n_cell", model.mesh.planar_y_m.detach().cpu().numpy() * 1.0e-3, {"units": "km", "long_name": "Planar hexagon y coordinate"})
    if model.ocn_mesh is not None:
        coords["lat_cell_ocn"] = ("n_cell_ocn", np.rad2deg(model.ocn_mesh.lat_cell.detach().cpu().numpy()), {"units": "degrees_north"})
        coords["lon_cell_ocn"] = ("n_cell_ocn", np.rad2deg(model.ocn_mesh.lon_cell.detach().cpu().numpy()), {"units": "degrees_east"})
    if include_3d:
        coords["nz"] = ("nz", model.vgrid.zeta_c.detach().cpu().numpy(), {"units": "m", "positive": "up"})
        if model.ogcm is not None:
            coords["nz_ocn"] = ("nz_ocn", model.ogcm.z_c.detach().cpu().numpy(), {"units": "m", "positive": "down"})
    if include_subgrid_2d:
        coords["crm_y"] = ("crm_y", np.arange(ny, dtype=np.float32) * model.crm.dy, {"units": "m"})
        coords["crm_x"] = ("crm_x", np.arange(nx, dtype=np.float32) * model.crm.dx, {"units": "m"})
    if getattr(model, "socioecon", None) is not None and model.socioecon.n_nations > 0:
        coords["n_nation"] = ("n_nation", np.arange(model.socioecon.n_nations, dtype=np.int32), {"long_name": "Contiguous HESM nation index"})

    attrs = build_output_provenance_attrs(model.cfg, device=model.atmos.rho_d.device)
    attrs.update({
        "Conventions": "CF-1.11 UGRID-1.0",
        "model": "AOBA (Ab initio Ocean-Biosphere-Atmosphere model)",
        "glevel": model.cfg.glevel,
        "co2_ppmv": float(model.current_co2_ppmv()),
    })
    if getattr(model, "socioecon", None) is not None:
        gmeta = getattr(model.socioecon, "governance_meta", {}) or {}
        attrs.update({
            "hesm_enabled": 1,
            "hesm_init_mode": str(model.socioecon.init_mode),
            "hesm_n_nations": int(model.socioecon.n_nations),
            "hesm_governance_mode": str(getattr(model.cfg, "governance_mode", "heuristic")),
            "hesm_governance_backend": str(gmeta.get("backend_used", gmeta.get("backend", "heuristic"))),
            "hesm_gemma_model_path": str(getattr(model.cfg, "gemma_model_path", "")),
            "hesm_gemma_seed": int(getattr(model.cfg, "gemma_seed", 42)),
            "hesm_cop_max_rounds": int(getattr(model.cfg, "cop_max_rounds", 4)),
            "hesm_dominant_bloc_leader_id": int(getattr(model.socioecon, "dominant_bloc_leader_id", 0)),
            "hesm_dominant_bloc_power_share": float(getattr(model.socioecon, "dominant_bloc_power_share", 1.0)),
            "hesm_mean_market_integration": float(getattr(model.socioecon, "mean_market_integration", 0.0)),
            "hesm_global_trust": float(getattr(model.socioecon, "global_trust", 0.45)),
            "hesm_fallback_count": int(gmeta.get("fallback_count", 0)),
        })
    ds = xr.Dataset(
        data_vars=data_vars,
        coords=coords,
        attrs=attrs,
    )
    return ds


def export_scvt_mesh_xarray(model: "AOBAState") -> xr.Dataset:
    """Export UGRID-1.0 SCVT Voronoi polygon topology for direct native-grid Cartopy plotting."""
    import torch

    mesh = model.mesh
    ev = mesh.edges_on_vert
    ce_on_v = mesh.cells_on_edge[ev]
    xyz_sum = mesh.xyz_cell[ce_on_v].sum(dim=(1, 2))
    xyz_vert = xyz_sum / torch.clamp(torch.norm(xyz_sum, dim=-1, keepdim=True), min=1.0e-12)
    lat_vert_deg = torch.rad2deg(torch.asin(torch.clamp(xyz_vert[:, 2], -1.0, 1.0))).detach().cpu().numpy()
    lon_vert_deg = torch.rad2deg(torch.atan2(xyz_vert[:, 1], xyz_vert[:, 0])).detach().cpu().numpy()

    e_cell = mesh.edges_on_cell
    sgn_cell = mesh.edge_sign_on_cell
    verts_on_cell = torch.where(
        sgn_cell >= 0.0,
        mesh.verts_on_edge[e_cell, 0],
        mesh.verts_on_edge[e_cell, 1],
    ).detach().cpu().numpy()

    data_vars: dict[str, Any] = {
        "area_cell": (("n_cell",), mesh.area_cell.detach().cpu().numpy(), {"units": "m2"}),
        "surf_type": (("n_cell",), mesh.surf_type.detach().cpu().numpy(), {"long_name": "0=Ocean, 1=Land, 2=IceSheet"}),
        "z_topo": (("n_cell",), mesh.z_topo.detach().cpu().numpy(), {"units": "m"}),
        "verts_on_cell": (("n_cell", "max_n_vert"), verts_on_cell),
        "n_edges_on_cell": (("n_cell",), mesh.n_edges_on_cell.detach().cpu().numpy()),
    }
    coords: dict[str, Any] = {
        "lat_cell": ("n_cell", np.rad2deg(mesh.lat_cell.detach().cpu().numpy()), {"units": "degrees_north"}),
        "lon_cell": ("n_cell", np.rad2deg(mesh.lon_cell.detach().cpu().numpy()), {"units": "degrees_east"}),
        "lat_vert_deg": ("n_vert", lat_vert_deg, {"units": "degrees_north"}),
        "lon_vert_deg": ("n_vert", lon_vert_deg, {"units": "degrees_east"}),
        "zeta_c": ("nz", model.vgrid.zeta_c.detach().cpu().numpy(), {"units": "m"}),
        "zeta_w": ("nz_w", model.vgrid.zeta_w.detach().cpu().numpy(), {"units": "m"}),
    }
    if getattr(mesh, "is_planar", False) and hasattr(mesh, "planar_x_m"):
        data_vars["planar_x_km"] = (("n_cell",), mesh.planar_x_m.detach().cpu().numpy() * 1.0e-3, {"units": "km"})
        data_vars["planar_y_km"] = (("n_cell",), mesh.planar_y_m.detach().cpu().numpy() * 1.0e-3, {"units": "km"})
        data_vars["planar_hex_verts_km"] = (("n_cell", "hex_vert", "xy"), mesh.planar_hex_verts_m.detach().cpu().numpy() * 1.0e-3, {"units": "km"})
        data_vars["planar_outer_hex_km"] = (("hex_vert", "xy"), mesh.planar_outer_hex_m.detach().cpu().numpy() * 1.0e-3, {"units": "km"})
    if mesh.z_bed is not None:
        data_vars["z_bed"] = (("n_cell",), mesh.z_bed.detach().cpu().numpy(), {"units": "m"})
    if getattr(model.sfc, "soil_sand", None) is not None and getattr(model.sfc, "soil_clay", None) is not None:
        data_vars["soil_sand_frac"] = (("n_cell",), model.sfc.soil_sand[0].detach().cpu().numpy(), {"units": "1", "long_name": "Topsoil mineral sand mass fraction"})
        data_vars["soil_clay_frac"] = (("n_cell",), model.sfc.soil_clay[0].detach().cpu().numpy(), {"units": "1", "long_name": "Topsoil mineral clay mass fraction"})
    if model.ogcm is not None:
        og = model.ogcm
        ocn_dim = "n_cell_ocn" if model.ocn_mesh is not None else "n_cell"
        data_vars["ocn_h_c"] = (("nz_ocn", ocn_dim), og.h_c.detach().cpu().numpy(), {"units": "m"})
        data_vars["ocn_h_col"] = ((ocn_dim,), og.h_col.detach().cpu().numpy(), {"units": "m"})
        data_vars["ocn_wet_c"] = (("nz_ocn", ocn_dim), og.wet_c.detach().cpu().numpy().astype(np.int8))
        coords["nz_ocn"] = ("nz_ocn", og.z_c.detach().cpu().numpy(), {"units": "m", "positive": "down"})
        coords["nz_ocn_w"] = ("nz_ocn_w", og.z_w.detach().cpu().numpy(), {"units": "m", "positive": "down"})
        if model.ocn_mesh is not None:
            data_vars["area_cell_ocn"] = (("n_cell_ocn",), model.ocn_mesh.area_cell.detach().cpu().numpy(), {"units": "m2"})
            coords["lat_cell_ocn"] = ("n_cell_ocn", np.rad2deg(model.ocn_mesh.lat_cell.detach().cpu().numpy()), {"units": "degrees_north"})
            coords["lon_cell_ocn"] = ("n_cell_ocn", np.rad2deg(model.ocn_mesh.lon_cell.detach().cpu().numpy()), {"units": "degrees_east"})

    scvt_attrs = build_output_provenance_attrs(model.cfg, device=model.atmos.rho_d.device)
    scvt_attrs.update({
        "Conventions": "CF-1.11 UGRID-1.0",
        "glevel": model.cfg.glevel,
        "use_soil_texture": bool(getattr(model.cfg, "use_soil_texture", True) and getattr(model.sfc, "soil_sand", None) is not None),
    })
    return xr.Dataset(
        data_vars=data_vars,
        coords=coords,
        attrs=scvt_attrs,
    )


class AsyncZarrWriter:
    """Non-blocking single-worker background writer for `save_zarr` / `append_zarr`."""

    def __init__(self, max_pending: int = 4) -> None:
        import queue
        import threading

        self._q: queue.Queue[tuple[str, tuple[Any, ...], dict[str, Any]] | None] = queue.Queue(
            maxsize=max(int(max_pending), 1)
        )
        self._err: BaseException | None = None
        self._closed = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._worker, name="aoba-zarr-writer", daemon=True)
        self._thread.start()

    def _check_err(self) -> None:
        if self._err is not None:
            err = self._err
            self._err = None
            raise err

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                op, args, kwargs = item
                if self._err is None:
                    if op == "save":
                        save_zarr(*args, **kwargs)
                    elif op == "append":
                        append_zarr(*args, **kwargs)
            except BaseException as exc:  # pragma: no cover - propagated to caller
                if self._err is None:
                    self._err = exc
            finally:
                self._q.task_done()

    def submit_save(self, dataset: xr.Dataset, store_path: str | Path, overwrite: bool = True) -> None:
        self._check_err()
        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncZarrWriter is already closed")
            self._q.put(("save", (dataset, store_path, overwrite), {}))

    def submit_append(self, dataset: xr.Dataset, store_path: str | Path, append_dim: str = "time") -> None:
        self._check_err()
        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncZarrWriter is already closed")
            self._q.put(("append", (dataset, store_path, append_dim), {}))

    def flush(self) -> None:
        self._q.join()
        self._check_err()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._q.put(None)
        self._thread.join()
        self._check_err()

    def __enter__(self) -> "AsyncZarrWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
