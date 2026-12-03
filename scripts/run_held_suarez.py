#!/usr/bin/env python3
"""Run the Held & Suarez (1994) global SCVT Voronoi nonhydrostatic dynamical-core benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import torch
import xarray as xr

from aoba.io_zarr import append_zarr
from aoba.runtime import get_device, get_output_dir
from aoba.scvt_ac_grid import VALID_ATMOS_GRID_MODES, get_atmos_cell_winds, normalize_atmos_grid_mode
from aoba.scvt_dynamics import compute_held_suarez_forcing, init_global_hydrostatic_atmosphere, step_scvt_rk3_hevi
from aoba.scvt_mesh import build_scvt_mesh
from aoba.thermodynamics import diagnose_pressure_temperature
from aoba.vertical_grid import build_vertical_grid


def main() -> None:
    parser = argparse.ArgumentParser(description="AOBA Held-Suarez SCVT Voronoi benchmark (C / A / A-C grid)")
    parser.add_argument("--glevel", type=int, default=3, help="SCVT mesh level (3 -> 642 cells)")
    parser.add_argument(
        "--atmos-grid-mode",
        "--grid-mode",
        dest="atmos_grid_mode",
        type=str,
        default="ac",
        choices=VALID_ATMOS_GRID_MODES,
        help="Atmospheric horizontal grid mode: 'ac' (Helmholtz-coupled A-C grid, default), 'c' (C-grid), or 'a' (A-grid)",
    )
    parser.add_argument("--days", type=float, default=5.0, help="Duration [days]")
    parser.add_argument("--dt", type=float, default=150.0, help="Dynamical step [s]")
    parser.add_argument("--out", type=str, default="", help="Output Zarr v3 store path")
    parser.add_argument("--device", type=str, default="", help="cpu, cuda, or mps")
    args = parser.parse_args()

    grid_mode = normalize_atmos_grid_mode(args.atmos_grid_mode)
    dev = torch.device(args.device) if args.device else get_device()
    mesh = build_scvt_mesh(glevel=args.glevel, n_lloyd_iter=10, use_earth2014=False, device=dev)
    vgrid = build_vertical_grid(device=dev)
    state = init_global_hydrostatic_atmosphere(
        mesh, vgrid, moist=False, baroclinic_pert=True, grid_mode=grid_mode,
    )

    n_steps = max(int(round(args.days * 86400.0 / args.dt)), 1)
    out_stride = max(int(round(21600.0 / args.dt)), 1)
    suffix = "" if grid_mode == "c" else f"_{grid_mode}"
    out_path = Path(args.out) if args.out else (get_output_dir() / f"held_suarez_g{args.glevel}{suffix}.zarr")

    for step in range(n_steps):
        if grid_mode == "c":
            du_hs, dth_hs = compute_held_suarez_forcing(state, mesh, return_xyz=False)
            step_scvt_rk3_hevi(
                state, mesh, vgrid, dt_dyn=args.dt,
                du_phys_edge=du_hs, dtheta_m_phys=dth_hs,
            )
        else:
            du_hs_xyz, dth_hs = compute_held_suarez_forcing(state, mesh, return_xyz=True)
            step_scvt_rk3_hevi(
                state, mesh, vgrid, dt_dyn=args.dt,
                dtheta_m_phys=dth_hs, du_phys_xyz=du_hs_xyz, grid_mode=grid_mode,
            )

        if (step + 1) % out_stride == 0 or step == n_steps - 1:
            t_day = (step + 1) * args.dt / 86400.0
            uc, vc = get_atmos_cell_winds(mesh, state)
            _, _, temp = diagnose_pressure_temperature(state.rho_d, state.theta_m, state.q_v)
            ds = xr.Dataset(
                data_vars={
                    "u_zonal": (("time", "nz", "n_cell"), uc.detach().cpu().numpy()[None, :, :]),
                    "v_merid": (("time", "nz", "n_cell"), vc.detach().cpu().numpy()[None, :, :]),
                    "temp": (("time", "nz", "n_cell"), temp.detach().cpu().numpy()[None, :, :]),
                },
                coords={
                    "time": ("time", np.array([t_day], dtype=np.float64), {"units": "days"}),
                    "nz": ("nz", vgrid.zeta_c.detach().cpu().numpy()),
                    "lat_cell": ("n_cell", np.rad2deg(mesh.lat_cell.detach().cpu().numpy())),
                    "lon_cell": ("n_cell", np.rad2deg(mesh.lon_cell.detach().cpu().numpy())),
                },
            )
            append_zarr(ds, out_path)
            ac_tag = (
                f" | ac_rms={float(state.ac_diff_rms_t.item()):5.3f} m/s"
                if state.ac_diff_rms_t is not None
                else ""
            )
            print(f"[Held-Suarez {grid_mode} {dev}] day={t_day:6.2f} | max|u|={uc.abs().max().item():6.2f} m/s{ac_tag}")


if __name__ == "__main__":
    main()
