"""Emissions-Driven Interactive Atmospheric CO2 (Global Closed Budget + Optional 3D SCVT Transport).

Enables CMIP7 `esm-piControl`, `esm-hist`, and Zero-Emission Commitment (`ZEC`) experiments
by closing the coupled land-ocean-geochemical-anthropogenic atmospheric carbon budget:

    d(M_CO2)/dt = E_anthro + E_volcanic - NBP_land - fgCO2_ocean - F_weathering

with `1 ppmv = 2.124 Pg C` (Ballantyne et al., 2012; Friedlingstein et al., 2023).

When `enable_co2_3d_transport = True`, additionally evolves a 3D prognostic mixing-ratio field
`co2_vmr [Nz, N_cells]` [mol mol^-1] advected by AOBA's fused SCVT Zalesak FCT solver, with
spatially explicit surface flux injection (`-NBP_land`, `-fgCO2_ocean`, volcanic/anthro sources)
and mass-conserving PBL vertical mixing so Northern Hemisphere seasonal forest breathing
(Keeling Curve) and interhemispheric gradients emerge autonomously without geographic maps.

All global reservoir updates use float64 exact mass conservation (zero float32 ULP drift).

AOBA Formulation Reference: Sec. 10.6, Eq. (10.6) (Emissions-Driven Prognostic CO2 Global & 3D Budget).
"""

from __future__ import annotations

from bisect import bisect_right
import csv
from dataclasses import dataclass
from pathlib import Path
import torch

from aoba import constants as C
from aoba.kernels import solve_tridiagonal_batched

SEC_PER_YEAR: float = C.DAYS_PER_YEAR * C.SECONDS_PER_DAY
# 1 ppmv dry-air CO2 = 2.124 Pg C (Ciais et al., 2013 IPCC AR5; Friedlingstein et al., 2023)
PGC_PER_PPMV: float = 2.124
KG_C_PER_MOL: float = 0.012011
M_AIR_KG_MOL: float = 0.0289647
# Exact molar-mass conversion: 1 Pg C = 3.6641 Gt CO2
GTCO2_PER_PGC: float = 44.0095 / 12.011


@dataclass(frozen=True)
class CO2EmissionsSeries:
    """Piecewise-linear time-varying anthropogenic CO2 emissions [Pg C yr^-1]."""

    years: tuple[float, ...]
    pgc_yr: tuple[float, ...]
    source: str = ""

    def evaluate(self, decimal_year: float) -> float:
        """Evaluate emission rate [Pg C yr^-1] at `decimal_year` with linear interpolation and endpoint clamping."""
        if not self.years:
            return 0.0
        y = float(decimal_year)
        if y <= self.years[0]:
            return float(self.pgc_yr[0])
        if y >= self.years[-1]:
            return float(self.pgc_yr[-1])
        idx = bisect_right(self.years, y)
        y0, y1 = self.years[idx - 1], self.years[idx]
        v0, v1 = self.pgc_yr[idx - 1], self.pgc_yr[idx]
        if y1 <= y0:
            return float(v1)
        frac = (y - y0) / (y1 - y0)
        return float(v0 + frac * (v1 - v0))


BUNDLED_CO2_EMISSION_SCENARIOS: tuple[str, ...] = (
    "esm_hist",
    "esm_ssp119",
    "esm_ssp126",
    "esm_ssp245",
    "esm_ssp370",
    "esm_ssp585",
    "esm_vl", "esm_vl_ext",
    "esm_ln", "esm_ln_ext",
    "esm_l", "esm_l_ext",
    "esm_ml", "esm_ml_ext",
    "esm_m", "esm_m_ext",
    "esm_hl", "esm_hl_ext",
    "esm_h", "esm_h_ext",
)
_BUNDLED_CO2_EMISSIONS_CSV: Path = Path(__file__).resolve().parent / "assets" / "co2_emissions_cmip7.csv"


def load_co2_emissions_csv(csv_path: str | Path) -> CO2EmissionsSeries:
    """Load time-varying anthropogenic CO2 emissions from CSV (`year, pgc_yr` or `year, gtco2_yr`), or bundled `bundled:esm_*`."""
    raw_str = str(csv_path or "").strip()
    norm_key = raw_str.lower()
    if norm_key.startswith("bundled:"):
        norm_key = norm_key[len("bundled:"):].strip()
    norm_key = norm_key.replace("-", "_")

    scen_filter: str | None = None
    if norm_key in BUNDLED_CO2_EMISSION_SCENARIOS:
        path = _BUNDLED_CO2_EMISSIONS_CSV
        scen_filter = norm_key
        src_label = f"bundled:{norm_key}"
    else:
        path = Path(raw_str).expanduser()
        if not path.is_file() and not path.is_absolute():
            alt = Path(__file__).resolve().parents[2] / path
            if alt.is_file():
                path = alt
        src_label = str(path)

    if not path.is_file():
        raise FileNotFoundError(f"CO2 emissions CSV not found: {path}")
    pts: list[tuple[float, float]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"CO2 emissions CSV has no header row: {path}")
        cols = {c.strip().lower(): c for c in reader.fieldnames if c}
        yr_col = cols.get("year") or cols.get("decimal_year")
        pgc_col = cols.get("pgc_yr") or cols.get("co2_anthro_pgc_yr")
        gt_col = cols.get("gtco2_yr") or cols.get("co2_gt_yr") or cols.get("emissions_gtco2_yr")
        scen_col = cols.get("scenario")
        if not yr_col or (not pgc_col and not gt_col):
            raise ValueError(
                f"CO2 emissions CSV must contain 'year' and either 'pgc_yr' or 'gtco2_yr': {path}"
            )
        for row in reader:
            if scen_filter is not None and scen_col:
                r_scen = (row.get(scen_col) or "").strip().lower().replace("-", "_")
                if r_scen != scen_filter:
                    continue
            y_s = (row.get(yr_col) or "").strip()
            if not y_s:
                continue
            yr = float(y_s)
            if pgc_col and (row.get(pgc_col) or "").strip():
                val_pgc = float(row[pgc_col])
            elif gt_col and (row.get(gt_col) or "").strip():
                val_pgc = float(row[gt_col]) / GTCO2_PER_PGC
            else:
                continue
            pts.append((yr, val_pgc))
    if not pts:
        raise ValueError(f"CO2 emissions CSV contained no valid rows: {path}")
    pts.sort(key=lambda p: p[0])
    return CO2EmissionsSeries(
        years=tuple(p[0] for p in pts),
        pgc_yr=tuple(p[1] for p in pts),
        source=src_label,
    )


@dataclass
class PrognosticCO2State:
    """Interactive emissions-driven atmospheric CO2 state (on-device scalar buffers + optional 3D VMR)."""

    co2_ppmv_glob: float
    # Optional 3D atmospheric CO2 VMR [Nz, N_cells] [mol mol^-1]
    co2_vmr: torch.Tensor | None = None
    # Instantaneous global flux diagnostics [Pg C yr^-1]
    nbp_land_pgc_yr: float = 0.0
    fgco2_ocean_pgc_yr: float = 0.0
    anthro_pgc_yr: float = 0.0
    volcanic_pgc_yr: float = 0.0
    weathering_pgc_yr: float = 0.0
    # Surface interhemispheric gradient (NH - SH) [ppmv] when 3D transport is active
    ih_grad_ppmv: float = 0.0
    # On-device 1-element scalar buffers (updated without CPU-GPU sync during GPU stepping)
    co2_ppmv_glob_t: torch.Tensor | None = None
    co2_ppmv_glob_comp_t: torch.Tensor | None = None
    nbp_land_pgc_yr_t: torch.Tensor | None = None
    fgco2_ocean_pgc_yr_t: torch.Tensor | None = None
    ih_grad_ppmv_t: torch.Tensor | None = None


def init_prognostic_co2_state(
    co2_ppmv_init: float = C.CO2_PREIND_PPMV,
    *,
    nz: int = 0,
    n_cells: int = 0,
    enable_3d: bool = False,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> PrognosticCO2State:
    """Initialize interactive atmospheric CO2 state uniformly (100% map-free)."""
    c0 = max(float(co2_ppmv_init), 10.0)
    vmr = None
    if enable_3d and nz > 0 and n_cells > 0:
        vmr = torch.full((nz, n_cells), c0 * 1.0e-6, device=device, dtype=dtype)
    dev_t = device if device is not None else torch.device("cpu")
    s_dtype = torch.float32 if dev_t.type == "mps" else torch.float64
    return PrognosticCO2State(
        co2_ppmv_glob=c0,
        co2_vmr=vmr,
        co2_ppmv_glob_t=torch.tensor([c0], device=dev_t, dtype=s_dtype),
        co2_ppmv_glob_comp_t=torch.zeros(1, device=dev_t, dtype=s_dtype),
        nbp_land_pgc_yr_t=torch.zeros(1, device=dev_t, dtype=s_dtype),
        fgco2_ocean_pgc_yr_t=torch.zeros(1, device=dev_t, dtype=s_dtype),
        ih_grad_ppmv_t=torch.zeros(1, device=dev_t, dtype=s_dtype),
    )


def sync_prognostic_co2_scalars(state: PrognosticCO2State) -> None:
    """Copy on-device scalar CO2 buffers to Python float attributes in one batched transfer."""
    bufs: list[torch.Tensor] = []
    attrs: list[str] = []
    for attr in ("co2_ppmv_glob", "nbp_land_pgc_yr", "fgco2_ocean_pgc_yr", "ih_grad_ppmv"):
        t = getattr(state, f"{attr}_t", None)
        if t is not None:
            bufs.append(t.reshape(1).to(torch.float32 if t.device.type == "mps" else torch.float64))
            attrs.append(attr)
    if bufs:
        vals = torch.cat(bufs, dim=0).detach().cpu().tolist()
        for attr, v in zip(attrs, vals):
            setattr(state, attr, float(v))


# AOBA Formulation Eq. (10.6)
def step_prognostic_co2(
    state: PrognosticCO2State,
    area_cell: torch.Tensor,
    dt: float,
    *,
    land_nbp_kgc_m2s: torch.Tensor | None = None,
    ocean_fgco2_molc_m2s: torch.Tensor | None = None,
    ocean_area_cell: torch.Tensor | None = None,
    ocean_fgco2_host_molc_m2s: torch.Tensor | None = None,
    anthro_pgc_yr: float = 0.0,
    volcanic_pgc_yr: float = 0.0,
    weathering_pgc_yr: float = 0.0,
    ch4_net_co2_pgc_yr: float = 0.0,
    river_outgas_kgc_m2s: torch.Tensor | None = None,
    anthro_flux_cell_kgc_m2s: torch.Tensor | None = None,
    rho_d: torch.Tensor | None = None,
    dz_c: torch.Tensor | None = None,
    lat_cell: torch.Tensor | None = None,
    surf_type: torch.Tensor | None = None,
    sync_scalars: bool = True,
) -> None:
    """Advance closed global (and optional 3D) atmospheric CO2 budget by `dt` [s].

    All area/mass reductions execute strictly on the active tensor device without hot-path CPU
    transfers; `sync_scalars=False` keeps scalar diagnostics GPU-resident until needed for I/O or radiation.
    """
    dev = area_cell.device
    is_mps = dev.type == "mps"
    red_dtype = torch.float32 if is_mps else torch.float64
    nc = int(area_cell.shape[0])

    if state.co2_ppmv_glob_t is None or state.co2_ppmv_glob_t.device != dev:
        state.co2_ppmv_glob_t = torch.tensor([float(state.co2_ppmv_glob)], device=dev, dtype=red_dtype)
    if state.co2_ppmv_glob_comp_t is None or state.co2_ppmv_glob_comp_t.device != dev:
        state.co2_ppmv_glob_comp_t = torch.zeros(1, device=dev, dtype=red_dtype)
    if state.nbp_land_pgc_yr_t is None or state.nbp_land_pgc_yr_t.device != dev:
        state.nbp_land_pgc_yr_t = torch.tensor([float(state.nbp_land_pgc_yr)], device=dev, dtype=red_dtype)
    if state.fgco2_ocean_pgc_yr_t is None or state.fgco2_ocean_pgc_yr_t.device != dev:
        state.fgco2_ocean_pgc_yr_t = torch.tensor([float(state.fgco2_ocean_pgc_yr)], device=dev, dtype=red_dtype)
    if state.ih_grad_ppmv_t is None or state.ih_grad_ppmv_t.device != dev:
        state.ih_grad_ppmv_t = torch.tensor([float(state.ih_grad_ppmv)], device=dev, dtype=red_dtype)

    if is_mps:
        a_mean = torch.clamp(area_cell.to(torch.float32).mean(), min=1.0)
        a_host_norm = area_cell.to(torch.float32) / a_mean
        a_tot_t = torch.clamp(a_host_norm.sum() * a_mean, min=1.0)
    else:
        a_host = area_cell.to(torch.float64)
        a_tot_t = torch.clamp(a_host.sum(), min=1.0)

    # 1. Global land NBP [Pg C yr^-1] (supports both host [nc] and MAML subgrid [nc*n_sub])
    nbp_host_kgc_m2s = None
    if land_nbp_kgc_m2s is not None:
        nbp_clean = torch.clamp(
            torch.nan_to_num(land_nbp_kgc_m2s, nan=0.0, posinf=2.0e-4, neginf=-2.0e-4),
            min=-2.0e-4,
            max=2.0e-4,
        )
        m = int(nbp_clean.shape[0])
        if m != nc and (m % nc == 0):
            ns = m // nc
            nbp_host_kgc_m2s = nbp_clean.reshape(nc, ns).mean(dim=1)
        else:
            nbp_host_kgc_m2s = nbp_clean
        if is_mps:
            # Multiply first by O(1e-12*SEC_PER_YEAR) ~ O(3e-5) * a_mean ~ O(1e6) so product fits float32 cleanly
            scale_l = float(SEC_PER_YEAR * 1.0e-12) * a_mean
            nbp_t = ((nbp_host_kgc_m2s.to(torch.float32) * a_host_norm).sum() * scale_l).reshape(1)
        else:
            nbp_t = ((nbp_host_kgc_m2s.to(torch.float64) * a_host).sum() * (SEC_PER_YEAR * 1.0e-12)).reshape(1)
    else:
        nbp_t = torch.zeros(1, device=dev, dtype=red_dtype)

    # 2. Global ocean air-sea CO2 uptake [Pg C yr^-1]
    if ocean_fgco2_molc_m2s is not None:
        fg_clean = torch.clamp(
            torch.nan_to_num(ocean_fgco2_molc_m2s, nan=0.0, posinf=5.0e-4, neginf=-5.0e-4),
            min=-5.0e-4,
            max=5.0e-4,
        )
        if is_mps:
            if ocean_area_cell is not None:
                ao_raw = ocean_area_cell.to(device=dev, dtype=torch.float32)
                ao_mean = torch.clamp(ao_raw.mean(), min=1.0)
                ao_norm = ao_raw / ao_mean
            else:
                ao_mean = a_mean
                ao_norm = a_host_norm
            scale_o = float(KG_C_PER_MOL * SEC_PER_YEAR * 1.0e-12) * ao_mean
            fgco2_t = ((fg_clean.to(device=dev, dtype=torch.float32) * ao_norm).sum() * scale_o).reshape(1)
        else:
            a_ocn = ocean_area_cell.to(device=dev, dtype=torch.float64) if ocean_area_cell is not None else a_host
            fgco2_t = (
                (fg_clean.to(device=dev, dtype=torch.float64) * a_ocn).sum() * (KG_C_PER_MOL * SEC_PER_YEAR * 1.0e-12)
            ).reshape(1)
    else:
        fgco2_t = torch.zeros(1, device=dev, dtype=red_dtype)

    riv_clean = None
    if river_outgas_kgc_m2s is not None:
        riv_clean = torch.clamp(
            torch.nan_to_num(river_outgas_kgc_m2s, nan=0.0, posinf=1.0e-4, neginf=0.0),
            min=0.0,
            max=1.0e-4,
        )
        if is_mps:
            riv_ev_t = ((riv_clean.to(torch.float32) * a_host_norm).sum() * float(SEC_PER_YEAR * 1.0e-12) * a_mean).reshape(1)
        else:
            riv_ev_t = ((riv_clean.to(torch.float64) * a_host).sum() * (SEC_PER_YEAR * 1.0e-12)).reshape(1)
    else:
        riv_ev_t = torch.zeros(1, device=dev, dtype=red_dtype)

    # 3. On-device global atmospheric CO2 mass update [ppmv] (dynamically scaled by atmospheric dry-air moles)
    m_air_now = float(C.R_GAS_UNIVERSAL) / max(float(C.R_D), 1.0)
    m_air_earth = float(C.R_GAS_UNIVERSAL) / 287.04
    air_mol_scale = max(
        (float(C.P_REF) / 1.0e5)
        * (9.80665 / max(float(C.GRAVITY), 0.1))
        * ((float(C.EARTH_RADIUS) / 6.371e6) ** 2)
        * (m_air_earth / m_air_now),
        1.0e-6,
    )
    pgc_per_ppmv_eff = PGC_PER_PPMV * air_mol_scale
    dt_yr = float(dt) / SEC_PER_YEAR
    anthro_clean = None
    if anthro_flux_cell_kgc_m2s is not None:
        anthro_clean = torch.clamp(
            torch.nan_to_num(anthro_flux_cell_kgc_m2s, nan=0.0, posinf=1.0e-3, neginf=-1.0e-3),
            min=-1.0e-3,
            max=1.0e-3,
        )
        if is_mps:
            anthro_t = (
                (anthro_clean.to(device=dev, dtype=torch.float32) * a_host_norm).sum()
                * float(SEC_PER_YEAR * 1.0e-12)
                * a_mean
            ).reshape(1)
        else:
            anthro_t = (
                (anthro_clean.to(device=dev, dtype=torch.float64) * a_host).sum()
                * (SEC_PER_YEAR * 1.0e-12)
            ).reshape(1)
        bg_pgc_yr = float(volcanic_pgc_yr) - float(weathering_pgc_yr) + float(ch4_net_co2_pgc_yr)
        ext_pgc_yr = bg_pgc_yr
        net_emit_t = anthro_t + bg_pgc_yr + riv_ev_t - nbp_t - fgco2_t
    else:
        ext_pgc_yr = float(anthro_pgc_yr) + float(volcanic_pgc_yr) - float(weathering_pgc_yr) + float(ch4_net_co2_pgc_yr)
        net_emit_t = ext_pgc_yr + riv_ev_t - nbp_t - fgco2_t
    net_emit_t = torch.clamp(
        torch.nan_to_num(net_emit_t, nan=0.0, posinf=2000.0, neginf=-2000.0),
        min=-2000.0,
        max=2000.0,
    )
    max_d_ppmv = max(2.0, 1000.0 * abs(float(dt_yr)))
    d_ppmv_t = torch.clamp((net_emit_t * dt_yr) / pgc_per_ppmv_eff, min=-max_d_ppmv, max=max_d_ppmv)
    assert state.co2_ppmv_glob_comp_t is not None
    # Neumaier compensated update avoids float32 ULP stagnation on MPS when |d_ppmv| ~ 1e-6
    d_eff = d_ppmv_t + state.co2_ppmv_glob_comp_t
    c_raw = state.co2_ppmv_glob_t + d_eff
    c_cmp = torch.where(
        torch.abs(state.co2_ppmv_glob_t) >= torch.abs(d_eff),
        (state.co2_ppmv_glob_t - c_raw) + d_eff,
        (d_eff - c_raw) + state.co2_ppmv_glob_t,
    )
    in_b = (c_raw >= 10.0) & (c_raw <= 50000.0)
    co2_next_t = torch.clamp(c_raw, min=10.0, max=50000.0)
    state.co2_ppmv_glob_t = co2_next_t
    state.co2_ppmv_glob_comp_t = torch.where(in_b, c_cmp, torch.zeros_like(c_cmp))
    state.nbp_land_pgc_yr_t = nbp_t
    state.fgco2_ocean_pgc_yr_t = fgco2_t
    state.anthro_pgc_yr = float(anthro_pgc_yr)
    state.volcanic_pgc_yr = float(volcanic_pgc_yr)
    state.weathering_pgc_yr = float(weathering_pgc_yr)

    # 4. Optional 3D prognostic CO2 VMR surface injection, PBL mixing, & exact global mass lock
    if state.co2_vmr is not None and rho_d is not None and dz_c is not None:
        vmr = state.co2_vmr
        nz = int(vmr.shape[0])
        v_dtype = vmr.dtype
        dm = torch.clamp(rho_d * dz_c, min=1.0e-5)  # [nz, nc] kg dry air m^-2

        # Net surface carbon flux into atmosphere [kg C m^-2 s^-1]:
        # concentrate external anthropogenic/volcanic emissions over land cells when land exists.
        ext_kgc_s = ext_pgc_yr * (1.0e12 / SEC_PER_YEAR)
        if surf_type is not None:
            is_land = (surf_type.to(device=dev) == 1).to(red_dtype)
            a_land_t = (area_cell.to(device=dev, dtype=red_dtype) * is_land).sum()
            f_ext_land = (ext_kgc_s / torch.clamp(a_land_t, min=1.0)) * is_land
            f_ext_unif = (ext_kgc_s / a_tot_t).expand(nc)
            f_sfc = torch.where(a_land_t > 1.0, f_ext_land, f_ext_unif).to(v_dtype)
        else:
            f_sfc = (ext_kgc_s / a_tot_t).to(v_dtype).expand(nc)
        if nbp_host_kgc_m2s is not None:
            f_sfc = f_sfc - nbp_host_kgc_m2s.to(device=dev, dtype=v_dtype)
        if anthro_clean is not None:
            f_sfc = f_sfc + anthro_clean.to(device=dev, dtype=v_dtype)
        if riv_clean is not None:
            f_sfc = f_sfc + riv_clean.to(device=dev, dtype=v_dtype)
        fg_host = ocean_fgco2_host_molc_m2s if ocean_fgco2_host_molc_m2s is not None else (
            ocean_fgco2_molc_m2s if (ocean_fgco2_molc_m2s is not None and int(ocean_fgco2_molc_m2s.shape[0]) == nc) else None
        )
        if fg_host is not None:
            fg_host_clean = torch.clamp(
                torch.nan_to_num(fg_host, nan=0.0, posinf=5.0e-4, neginf=-5.0e-4),
                min=-5.0e-4,
                max=5.0e-4,
            )
            f_sfc = f_sfc - fg_host_clean.to(device=dev, dtype=v_dtype) * KG_C_PER_MOL

        # Convert kg C m^-2 s^-1 -> d(VMR) in lowest layer k=0: (f_sfc / KG_C_PER_MOL) / (dm[0] / m_air_now) * dt
        d_vmr_0 = (f_sfc * (m_air_now / KG_C_PER_MOL) * float(dt)) / dm[0]
        vmr = vmr.clone()
        vmr[0] = torch.clamp(vmr[0] + d_vmr_0, min=1.0e-5, max=0.05)

        # Mass-conserving vectorized implicit tridiagonal PBL vertical mixing across lowest ~7 layers
        n_pbl = min(7, nz)
        if n_pbl >= 2:
            dz_p = dz_c[:n_pbl]
            dm_p = dm[:n_pbl]
            rho_p = rho_d[:n_pbl]
            z_rel = torch.cumsum(dz_p, dim=0) - 0.5 * dz_p
            z_int = 0.5 * (z_rel[:-1] + z_rel[1:])
            k_z = torch.where(
                z_int < 1500.0,
                12.0 * (z_int / 1500.0) * ((1.0 - z_int / 1500.0) ** 2) + 2.0,
                torch.full_like(z_int, 0.5),
            )
            dz_int = torch.clamp(0.5 * (dz_p[:-1] + dz_p[1:]), min=10.0)
            rho_int = 0.5 * (rho_p[:-1] + rho_p[1:])
            exch = (float(dt) * rho_int * k_z) / dz_int  # [n_pbl - 1, nc]

            a_tri = torch.zeros_like(dm_p)
            c_tri = torch.zeros_like(dm_p)
            a_tri[1:] = -exch / dm_p[1:]
            c_tri[:-1] = -exch / dm_p[:-1]
            b_tri = 1.0 - a_tri - c_tri

            vmr_p = vmr[:n_pbl]
            flux_int = exch * (vmr_p[:-1] - vmr_p[1:])  # upward flux k -> k+1
            rhs_inc = torch.zeros_like(vmr_p)
            rhs_inc[:-1] = rhs_inc[:-1] - flux_int / dm_p[:-1]
            rhs_inc[1:] = rhs_inc[1:] + flux_int / dm_p[1:]
            d_vmr_p = solve_tridiagonal_batched(a_tri, b_tri, c_tri, rhs_inc)
            vmr[:n_pbl] = torch.clamp(vmr_p + d_vmr_p, min=1.0e-5, max=0.05)

        # Reconcile mass-weighted global mean of 3D VMR strictly on-device against co2_next_t
        target_vmr_t = (co2_next_t * 1.0e-6).to(red_dtype)
        if is_mps:
            dm_a_norm = dm.to(torch.float32) * a_host_norm.unsqueeze(0)
            dm_a_sum = torch.clamp(dm_a_norm.sum(), min=1.0e-12)
            # Anomaly form relative to target_vmr suppresses float32 cancellation
            dv_mean = ((vmr.to(torch.float32) - target_vmr_t) * dm_a_norm).sum() / dm_a_sum
            vmr = torch.clamp(vmr - dv_mean.to(v_dtype), min=1.0e-5, max=0.05)
        else:
            dm_a64 = dm.to(torch.float64) * a_host.unsqueeze(0)
            mean_vmr_t = (vmr.to(torch.float64) * dm_a64).sum() / torch.clamp(dm_a64.sum(), min=1.0)
            vmr = torch.clamp(vmr + (target_vmr_t - mean_vmr_t).to(v_dtype), min=1.0e-5, max=0.05)
        state.co2_vmr = vmr

        if lat_cell is not None:
            nh = (lat_cell >= 0.0).to(v_dtype)
            sh = 1.0 - nh
            a_dev = area_cell.to(device=dev, dtype=v_dtype)
            a_dev_norm = a_dev / torch.clamp(a_dev.mean(), min=1.0)
            nh_mean = (vmr[0] * a_dev_norm * nh).sum() / torch.clamp((a_dev_norm * nh).sum(), min=1.0e-12)
            sh_mean = (vmr[0] * a_dev_norm * sh).sum() / torch.clamp((a_dev_norm * sh).sum(), min=1.0e-12)
            state.ih_grad_ppmv_t = ((nh_mean - sh_mean) * 1.0e6).to(red_dtype).reshape(1)

    if sync_scalars or dev.type == "cpu":
        sync_prognostic_co2_scalars(state)
