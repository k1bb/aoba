"""Interactive Stratospheric Volcanic Aerosols (SO2 -> H2SO4) & 11-Year Solar Cycle Module.

Provides two map-free external/natural climate forcing mechanisms toggleable via `config/aoba_default.toml`:

1. **Prognostic Stratospheric Volcanic / SAI Sulfate Aerosols (`enable_volcanic_aerosols`)**:
   - Evolves column-integrated stratospheric sulfur dioxide `so2_strat [N_cells]` [kg S m^-2] and
     sulfate aerosol `h2so4_strat [N_cells]` [kg H2SO4 m^-2] on the SCVT sphere using exact
     analytical 2-stage Bateman exponential kinetics (`SO2 -> H2SO4` with `tau_ox = 35 days`,
     gravitational settling & stratosphere-troposphere removal with `tau_set = 1.1 yr`;
     Stenchikov et al., 1998, *JGR*, 103, 13837; Toohey et al., 2016, *GMD*, 9, 4049).
   - Supports BOTH discrete Pinatubo-class volcanic eruption pulses (`volcanic_eruption_year`,
     `volcanic_so2_tg`, `volcanic_eruption_lat_deg`) AND continuous stratospheric aerosol injection
     (`sai_so2_tg_yr`, `sai_lat_band_deg`).
   - Spreads plumes horizontally across the sphere via conservative SCVT Laplacian mixing
     (representing Brewer-Dobson meridional dispersion), maps vertically onto `15-100 hPa`
     (centered at `~40 hPa`) to produce SW scattering + LW IR absorption (`aero_opt` delta)
     AND stratospheric sulfate surface area density `sad_um2_cm3` for heterogeneous ozone depletion!

2. **11-Year Schwabe Solar Activity Cycle (`enable_solar_cycle`)**:
   - Modulates total solar irradiance (`s_toa` by `+/- solar_cycle_amp_wm2`, default `1.0 W m^-2`,
     Lean et al., 2005, *Solar Phys.*, 230, 27) AND stratospheric UV O2 photolysis `J_O2`
     (`+/- 3%` UV modulation, Gray et al., 2010, *Rev. Geophys.*, 48, RG4001).

AOBA Formulation Reference: Sec. 10.5, Eq. (10.5) (2-Stage Bateman Volcanic SO2->H2SO4, SAI & 11-yr Solar Cycle).
"""

from __future__ import annotations

from bisect import bisect_left
import csv
from dataclasses import dataclass, field
import math
from pathlib import Path
import torch

from aoba import constants as C

SEC_PER_YEAR: float = C.DAYS_PER_YEAR * C.SECONDS_PER_DAY
TAU_SO2_OX_S: float = 35.0 * C.SECONDS_PER_DAY     # SO2 + OH -> H2SO4 e-folding time [s]
TAU_H2SO4_SET_S: float = 1.10 * SEC_PER_YEAR       # Stratospheric aerosol removal e-folding time [s]
M_H2SO4_OVER_SO2: float = 98.08 / 64.066           # Mass conversion SO2 -> pure H2SO4 (~1.531)
# Wet H2SO4/H2O (75 wt%) stratospheric aerosol optical properties (Stenchikov et al., 1998)
K_EXT_SW_M2_KG: float = 3400.0                     # 550 nm mass extinction [m^2 / kg H2SO4]
SSA_SW_SULFATE: float = 0.998                      # Nearly pure scattering in SW
ASYM_SW_SULFATE: float = 0.72                      # Accumulation-mode r_eff ~ 0.4-0.5 um
K_ABS_LW_M2_KG: float = 135.0                      # Broadband LW IR absorption [m^2 / kg H2SO4]
# Surface area density conversion: ~1.8e4 um^2 cm^-3 per (kg H2SO4 m^-3) -> Pinatubo peak ~30-40 um^2/cm^3
SAD_PER_KG_M3: float = 1.8e9

VOLCANIC_MODES: tuple[str, ...] = ("pulse", "cmip7_historical", "cmip7_background", "csv")
CMIP7_BG_SAOD_550: float = 0.0135                   # CMIP7 1850-2021 mean background 550 nm SAOD (Aubry et al., 2026)


@dataclass(frozen=True)
class VolcanicEruptionEvent:
    """Single stratospheric volcanic SO2 eruption record (CMIP7 v2.2.1 / custom CSV)."""

    year: int
    month: int
    day: int
    decimal_year: float
    volcano_name: str
    lat_deg: float
    lon_deg: float | None
    so2_tg: float
    inj_height_km: float = 20.0
    inj_sigma_km: float = 1.5
    vei: int | None = None
    source_dataset: str = ""


@dataclass(frozen=True)
class VolcanicEruptionCatalog:
    """Chronologically sorted catalog of historical stratospheric volcanic SO2 eruptions."""

    source: str
    events: tuple[VolcanicEruptionEvent, ...]
    _decimal_years: tuple[float, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_decimal_years", tuple(ev.decimal_year for ev in self.events))

    def __len__(self) -> int:
        return len(self.events)

    def events_in_window(
        self,
        start_decimal_year: float,
        end_decimal_year: float,
        fired_indices: set[int] | None = None,
    ) -> list[tuple[int, VolcanicEruptionEvent]]:
        """Return unfired `(index, event)` pairs with `start_decimal_year <= decimal_year < end_decimal_year`."""
        lo = bisect_left(self._decimal_years, float(start_decimal_year))
        hi = bisect_left(self._decimal_years, float(end_decimal_year))
        out: list[tuple[int, VolcanicEruptionEvent]] = []
        for idx in range(lo, hi):
            if fired_indices is not None and idx in fired_indices:
                continue
            out.append((idx, self.events[idx]))
        return out


def bundled_volcanic_table_path() -> Path:
    """Return path to the bundled CMIP7 v2.2.1 (1750-2023) volcanic SO2 eruption CSV.

    Data source: Aubry et al. (2026), Geosci. Model Dev., 19, 10155-10184
    (CMIP7 Stratospheric Aerosol Forcing v2.2.1; Zenodo DOI: 10.5281/zenodo.18412288).
    """
    return Path(__file__).resolve().parent / "assets" / "volcanic_eruptions_cmip7.csv"


def _parse_optional_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = val.strip()
    if not s:
        return None
    return float(s)


def _parse_optional_int(val: str | None) -> int | None:
    if val is None:
        return None
    s = val.strip()
    if not s:
        return None
    return int(float(s))


def load_volcanic_eruption_catalog(
    csv_path: str | Path | None = None,
    *,
    min_so2_tg: float = 0.0,
) -> VolcanicEruptionCatalog:
    """Load a volcanic SO2 eruption catalog from the bundled CMIP7 CSV or a custom CSV."""
    path = Path(csv_path) if (csv_path is not None and str(csv_path).strip()) else bundled_volcanic_table_path()
    if not path.exists():
        raise FileNotFoundError(f"Volcanic eruption catalog CSV not found: {path}")

    events: list[VolcanicEruptionEvent] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Volcanic eruption CSV has no header row: {path}")
        for row in reader:
            so2_val = _parse_optional_float(row.get("so2_tg"))
            if so2_val is None or so2_val <= float(min_so2_tg):
                continue
            lat_val = _parse_optional_float(row.get("lat_deg"))
            if lat_val is None:
                continue
            yr = _parse_optional_int(row.get("year"))
            mo = _parse_optional_int(row.get("month")) or 1
            dy = _parse_optional_int(row.get("day")) or 1
            dec_yr = _parse_optional_float(row.get("decimal_year"))
            if dec_yr is None:
                if yr is None:
                    continue
                dec_yr = float(yr) + (float(max(1, mo) - 1) * 30.4375 + float(max(1, dy) - 1)) / 365.25
            if yr is None:
                yr = int(math.floor(dec_yr))
            inj_z = _parse_optional_float(row.get("inj_height_km"))
            inj_sig = _parse_optional_float(row.get("inj_sigma_km"))
            events.append(
                VolcanicEruptionEvent(
                    year=yr,
                    month=mo,
                    day=dy,
                    decimal_year=dec_yr,
                    volcano_name=(row.get("volcano_name") or "Unknown").strip() or "Unknown",
                    lat_deg=lat_val,
                    lon_deg=_parse_optional_float(row.get("lon_deg")),
                    so2_tg=so2_val,
                    inj_height_km=20.0 if inj_z is None else inj_z,
                    inj_sigma_km=1.5 if inj_sig is None else inj_sig,
                    vei=_parse_optional_int(row.get("vei")),
                    source_dataset=(row.get("source_dataset") or "").strip(),
                )
            )
    events.sort(key=lambda e: e.decimal_year)
    src = "cmip7_v2.2.1" if path.resolve() == bundled_volcanic_table_path().resolve() else f"csv:{path}"
    return VolcanicEruptionCatalog(source=src, events=tuple(events))


def resolve_volcanic_catalog(
    volcanic_mode: str = "pulse",
    volcanic_csv_path: str = "",
) -> VolcanicEruptionCatalog | None:
    """Resolve the active volcanic eruption catalog from `AOBAConfig` settings."""
    mode = str(volcanic_mode or "pulse").strip().lower()
    if mode in ("pulse", "cmip7_background", "pi_background", "constant_1850", "", "none"):
        return None
    if mode in ("cmip7_historical", "cmip7", "historical"):
        return load_volcanic_eruption_catalog(bundled_volcanic_table_path())
    if mode == "csv":
        if not str(volcanic_csv_path).strip():
            raise ValueError("volcanic_mode='csv' requires a non-empty volcanic_csv_path")
        return load_volcanic_eruption_catalog(volcanic_csv_path)
    raise ValueError(f"Unsupported volcanic_mode={volcanic_mode!r}; expected one of {VOLCANIC_MODES}")


@dataclass
class VolcanicSolarState:
    """Prognostic stratospheric SO2 / H2SO4 aerosol columns and solar-cycle phase state."""

    so2_strat_kgm2: torch.Tensor       # [N_cells] stratospheric SO2 mass column [kg SO2 m^-2]
    h2so4_strat_kgm2: torch.Tensor     # [N_cells] stratospheric H2SO4 aerosol column [kg H2SO4 m^-2]
    eruption_fired: bool = False       # Ensures configured single eruption pulse fires exactly once
    fired_event_indices: set[int] = field(default_factory=set)  # Catalog eruption indices already injected
    # Diagnostics (computed lazily on access so stepping requires zero GPU->CPU syncs)
    tsi_delta_wm2: float = 0.0         # Instantaneous solar-cycle TSI anomaly [W m^-2]
    uv_j_o2_scale: float = 1.0         # Instantaneous UV photolysis scaling factor for ozone [-]
    last_eruption_name: str = ""       # Name of most recently injected catalog eruption
    last_eruption_so2_tg: float = 0.0  # SO2 mass [Tg] of most recently injected catalog eruption
    n_eruptions_fired: int = 0         # Cumulative number of catalog eruptions injected
    bg_initialized: bool = False       # Whether cmip7_background steady loading has been initialized
    _aod_volc_mean_val: float | None = field(default=0.0, repr=False)
    _burden_so2_tg_val: float | None = field(default=0.0, repr=False)
    _burden_h2so4_tg_val: float | None = field(default=0.0, repr=False)
    _last_area_ref: torch.Tensor | None = field(default=None, repr=False)
    _last_so2_ref: torch.Tensor | None = field(default=None, repr=False)
    _last_h2so4_ref: torch.Tensor | None = field(default=None, repr=False)
    _is_uniform: bool = field(default=False, repr=False)

    def _refresh_burdens(self) -> None:
        if self._last_area_ref is not None:
            a64 = self._last_area_ref.detach().cpu().to(torch.float64)
            a_sum = max(float(a64.sum().item()), 1.0)
            s_tot = float((self.so2_strat_kgm2.detach().cpu().to(torch.float64) * a64).sum().item())
            h_tot = float((self.h2so4_strat_kgm2.detach().cpu().to(torch.float64) * a64).sum().item())
            self._burden_so2_tg_val = s_tot * 1.0e-9
            self._burden_h2so4_tg_val = h_tot * 1.0e-9
            self._aod_volc_mean_val = (h_tot / a_sum) * K_EXT_SW_M2_KG
        else:
            if self._burden_so2_tg_val is None:
                self._burden_so2_tg_val = 0.0
            if self._burden_h2so4_tg_val is None:
                self._burden_h2so4_tg_val = 0.0
            if self._aod_volc_mean_val is None:
                self._aod_volc_mean_val = float(self.h2so4_strat_kgm2.detach().mean().item()) * K_EXT_SW_M2_KG if self.h2so4_strat_kgm2.numel() > 0 else 0.0

    @property
    def aod_volc_mean(self) -> float:
        if self._aod_volc_mean_val is None:
            self._refresh_burdens()
        assert self._aod_volc_mean_val is not None
        return self._aod_volc_mean_val

    @aod_volc_mean.setter
    def aod_volc_mean(self, val: float) -> None:
        self._aod_volc_mean_val = float(val)

    @property
    def burden_so2_tg(self) -> float:
        if self._burden_so2_tg_val is None:
            self._refresh_burdens()
        assert self._burden_so2_tg_val is not None
        return self._burden_so2_tg_val

    @burden_so2_tg.setter
    def burden_so2_tg(self, val: float) -> None:
        self._burden_so2_tg_val = float(val)

    @property
    def burden_h2so4_tg(self) -> float:
        if self._burden_h2so4_tg_val is None:
            self._refresh_burdens()
        assert self._burden_h2so4_tg_val is not None
        return self._burden_h2so4_tg_val

    @burden_h2so4_tg.setter
    def burden_h2so4_tg(self, val: float) -> None:
        self._burden_h2so4_tg_val = float(val)


def _cmip7_background_eq_columns() -> tuple[float, float]:
    """Return equilibrium `(so2_eq_kgm2, h2so4_eq_kgm2)` maintaining `SAOD_550 == CMIP7_BG_SAOD_550`."""
    a_eq = CMIP7_BG_SAOD_550 / K_EXT_SW_M2_KG
    k1 = 1.0 / TAU_SO2_OX_S
    k2 = 1.0 / TAU_H2SO4_SET_S
    s_eq = (k2 / (M_H2SO4_OVER_SO2 * k1)) * a_eq
    return s_eq, a_eq


def ensure_cmip7_background_volcanic_state(vs: VolcanicSolarState) -> None:
    """Initialize steady CMIP7 pre-industrial background SAOD (`0.0135`) on zero/cold-start states."""
    if getattr(vs, "bg_initialized", False):
        return
    s_eq, a_eq = _cmip7_background_eq_columns()
    max_a = float(vs.h2so4_strat_kgm2.detach().max().item()) if int(vs.h2so4_strat_kgm2.numel()) > 0 else 0.0
    if max_a <= 1.0e-12:
        vs.so2_strat_kgm2.fill_(s_eq)
        vs.h2so4_strat_kgm2.fill_(a_eq)
        vs.aod_volc_mean = CMIP7_BG_SAOD_550
        vs._is_uniform = True
        vs._last_so2_ref = vs.so2_strat_kgm2
        vs._last_h2so4_ref = vs.h2so4_strat_kgm2
    vs.bg_initialized = True


def init_volcanic_solar_state(
    n_cells: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> VolcanicSolarState:
    """Initialize clean background stratospheric volcanic/solar state (zero initial plume)."""
    z = torch.zeros((n_cells,), device=device, dtype=dtype)
    s0 = z.clone()
    h0 = z.clone()
    return VolcanicSolarState(
        so2_strat_kgm2=s0,
        h2so4_strat_kgm2=h0,
        _last_so2_ref=s0,
        _last_h2so4_ref=h0,
        _is_uniform=True,
    )


# AOBA Formulation Sec. 10.5
def compute_solar_cycle_modulation(
    sim_time_days: float,
    amp_wm2: float = 1.0,
    period_yr: float = 11.0,
    phase_yr: float = 0.0,
) -> tuple[float, float]:
    """Return `(tsi_delta_wm2, uv_j_o2_scale)` for the Schwabe solar cycle (Lean et al., 2005)."""
    t_yr = float(sim_time_days) / C.DAYS_PER_YEAR
    phase = 2.0 * math.pi * ((t_yr - float(phase_yr)) / max(float(period_yr), 0.1))
    s = math.sin(phase)
    tsi_delta = 0.5 * float(amp_wm2) * s
    # Stratospheric UV (200-242 nm Herzberg) varies ~3% peak-to-trough per 1 W/m^2 TSI
    uv_scale = max(0.85, min(1.15, 1.0 + 0.015 * float(amp_wm2) * s))
    return tsi_delta, uv_scale


DEFAULT_SOLAR_TSI_CSV: Path = Path(__file__).resolve().parent / "assets" / "solar_tsi_cmip7.csv"


@dataclass
class SolarTSISeries:
    """Historical/CMIP7 SOLARIS-HEPPA annual TSI & UV modulation time series."""

    years: list[float]
    tsi_wm2: list[float]
    uv_scale: list[float]

    def evaluate(self, decimal_year: float, base_solar_constant: float = 1361.0) -> tuple[float, float]:
        """Return `(tsi_delta_wm2, uv_j_o2_scale)` linearly interpolated at `decimal_year`."""
        if not self.years:
            return 0.0, 1.0
        yr = float(decimal_year)
        if yr <= self.years[0]:
            return self.tsi_wm2[0] - float(base_solar_constant), self.uv_scale[0]
        if yr >= self.years[-1]:
            return self.tsi_wm2[-1] - float(base_solar_constant), self.uv_scale[-1]
        i = bisect_left(self.years, yr)
        y0, y1 = self.years[i - 1], self.years[i]
        w = (yr - y0) / max(y1 - y0, 1.0e-9)
        tsi = (1.0 - w) * self.tsi_wm2[i - 1] + w * self.tsi_wm2[i]
        uv = (1.0 - w) * self.uv_scale[i - 1] + w * self.uv_scale[i]
        return tsi - float(base_solar_constant), max(0.85, min(1.15, uv))


def resolve_solar_tsi_series(solar_mode: str = "analytic", solar_csv_path: str = "") -> SolarTSISeries | None:
    """Load bundled CMIP7 historical TSI CSV or user CSV when `solar_mode` is not 'analytic'."""
    m = str(solar_mode or "analytic").strip().lower()
    if m in ("", "analytic", "sine", "schwabe"):
        return None
    cp = Path(str(solar_csv_path).strip()).expanduser() if str(solar_csv_path or "").strip() else None
    path = cp if (cp is not None and cp.is_file()) else DEFAULT_SOLAR_TSI_CSV
    if not path.is_file():
        return None
    yrs: list[float] = []
    tsis: list[float] = []
    uvs: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                yrs.append(float(row["year"]))
                tsi_v = float(row["tsi_wm2"])
                tsis.append(tsi_v)
                uv_v = float(row.get("uv_scale", 1.0 + 0.03 * (tsi_v - 1361.0)) or (1.0 + 0.03 * (tsi_v - 1361.0)))
                uvs.append(uv_v)
            except (KeyError, ValueError, TypeError):
                continue
    order = sorted(range(len(yrs)), key=lambda k: yrs[k])
    return SolarTSISeries(
        years=[yrs[k] for k in order],
        tsi_wm2=[tsis[k] for k in order],
        uv_scale=[uvs[k] for k in order],
    )


# AOBA Formulation Eq. (10.5)
def step_volcanic_aerosols(
    vs: VolcanicSolarState,
    mesh,
    sim_time_days: float,
    dt: float,
    *,
    eruption_year: float = -1.0,
    eruption_so2_tg: float = 0.0,
    eruption_lat_deg: float = 15.0,
    eruption_width_deg: float = 15.0,
    sai_so2_tg_yr: float = 0.0,
    sai_lat_band_deg: float = 20.0,
    volcanic_mode: str = "pulse",
    volcanic_catalog: VolcanicEruptionCatalog | None = None,
    prev_decimal_year: float | None = None,
    curr_decimal_year: float | None = None,
) -> None:
    """Advance stratospheric SO2 -> H2SO4 oxidation, settling, and horizontal Brewer-Dobson spreading.

    Uses exact 2-stage Bateman analytical exponential integration (zero Forward Euler!).
    Supports single eruption pulses (`volcanic_mode="pulse"`), the bundled CMIP7 v2.2.1
    historical eruption inventory (`volcanic_mode="cmip7_historical"`), custom CSV catalogs
    (`volcanic_mode="csv"`), and continuous SAI injection (`sai_so2_tg_yr > 0`).
    """
    dev = vs.so2_strat_kgm2.device
    dtype = vs.so2_strat_kgm2.dtype
    lat_deg = torch.rad2deg(mesh.lat_cell.to(device=dev, dtype=dtype))
    area = mesh.area_cell.to(device=dev, dtype=dtype)
    width_deg = max(float(eruption_width_deg), 5.0)

    # 1. Explosive volcanic eruption injection (CMIP7/CSV multi-eruption catalog, steady background, OR single pulse)
    mode = str(volcanic_mode or "pulse").strip().lower()
    is_cmip7_bg = mode in ("cmip7_background", "pi_background", "constant_1850")
    is_hist_cat = mode in ("cmip7_historical", "cmip7", "historical", "csv")
    if is_cmip7_bg:
        ensure_cmip7_background_volcanic_state(vs)
    if is_hist_cat:
        if (
            volcanic_catalog is not None
            and prev_decimal_year is not None
            and curr_decimal_year is not None
            and float(curr_decimal_year) > float(prev_decimal_year)
        ):
            due_events = volcanic_catalog.events_in_window(
                float(prev_decimal_year),
                float(curr_decimal_year),
                vs.fired_event_indices,
            )
            for idx, ev in due_events:
                w_lat = torch.exp(-0.5 * ((lat_deg - float(ev.lat_deg)) / width_deg) ** 2)
                denom = torch.clamp((w_lat * area).sum(), min=1.0)
                # 1 Tg = 1e9 kg SO2
                vs.so2_strat_kgm2 = vs.so2_strat_kgm2 + (float(ev.so2_tg) * 1.0e9 / denom) * w_lat
                vs.fired_event_indices.add(idx)
                vs.n_eruptions_fired += 1
                vs.last_eruption_name = ev.volcano_name
                vs.last_eruption_so2_tg = float(ev.so2_tg)
                vs._is_uniform = False
    else:
        # Single discrete volcanic eruption pulse (active in both "pulse" and "cmip7_background" modes when specified)
        use_calendar = float(eruption_year) >= 1000.0 and curr_decimal_year is not None
        yr_cmp = float(curr_decimal_year) if use_calendar else (float(sim_time_days) / C.DAYS_PER_YEAR)
        if (
            (not vs.eruption_fired)
            and float(eruption_year) >= 0.0
            and float(eruption_so2_tg) > 0.0
            and yr_cmp >= float(eruption_year)
        ):
            w_lat = torch.exp(-0.5 * ((lat_deg - float(eruption_lat_deg)) / width_deg) ** 2)
            denom = torch.clamp((w_lat * area).sum(), min=1.0)
            # 1 Tg = 1e9 kg SO2
            vs.so2_strat_kgm2 = vs.so2_strat_kgm2 + (float(eruption_so2_tg) * 1.0e9 / denom) * w_lat
            vs.eruption_fired = True
            vs._is_uniform = False

    # 2. Optional continuous stratospheric aerosol injection (SAI geoengineering / persistent volcanism)
    if float(sai_so2_tg_yr) > 0.0:
        w_sai = torch.exp(-0.5 * (lat_deg / max(float(sai_lat_band_deg), 5.0)) ** 2)
        denom = torch.clamp((w_sai * area).sum(), min=1.0)
        kg_step = float(sai_so2_tg_yr) * 1.0e9 * (float(dt) / SEC_PER_YEAR)
        vs.so2_strat_kgm2 = vs.so2_strat_kgm2 + (kg_step / denom) * w_sai
        vs._is_uniform = False

    # 3. Exact 2-stage Bateman analytical solution for:
    #    dS/dt = q_bg - k1 * S,   dA/dt = alpha * k1 * S - k2 * A
    k1 = 1.0 / TAU_SO2_OX_S
    k2 = 1.0 / TAU_H2SO4_SET_S
    e1 = math.exp(-k1 * float(dt))
    e2 = math.exp(-k2 * float(dt))
    s0 = torch.clamp(vs.so2_strat_kgm2, min=0.0)
    a0 = torch.clamp(vs.h2so4_strat_kgm2, min=0.0)
    s_new = s0 * e1
    # Exact Bateman transfer factor (cancellation-free since k1 >> k2)
    bateman = M_H2SO4_OVER_SO2 * (k1 / (k1 - k2)) * (e2 - e1)
    a_new = a0 * e2 + s0 * bateman
    if is_cmip7_bg:
        s_eq, a_eq = _cmip7_background_eq_columns()
        # Exact inhomogeneous Bateman integral for constant background source q_bg = k1 * s_eq
        s_bg_src = s_eq * (-math.expm1(-k1 * float(dt)))
        a_bg_src = a_eq * (-math.expm1(-k2 * float(dt))) - s_eq * bateman
        s_new = s_new + s_bg_src
        a_new = a_new + a_bg_src

    # 4. Meridional Brewer-Dobson horizontal eddy diffusion of both SO2 and H2SO4 (stability-bounded by min dc_edge)
    is_unif_cur = (
        bool(getattr(vs, "_is_uniform", False))
        and getattr(vs, "_last_so2_ref", None) is vs.so2_strat_kgm2
        and getattr(vs, "_last_h2so4_ref", None) is vs.h2so4_strat_kgm2
    )
    dx_min = getattr(mesh, "_volc_dx_min", None)
    if dx_min is None:
        dx_min = float(mesh.dc_edge.min().item())
        mesh._volc_dx_min = dx_min
    k_h = min(6.0e5, 0.15 * dx_min * dx_min / max(float(dt), 1.0))
    if k_h > 0.0 and not is_unif_cur:
        from aoba.scvt_dynamics import compute_scalar_laplacian_cell

        dt_f = float(dt)
        n_sub = max(1, int(math.ceil((4.0 * k_h * dt_f) / max(0.25 * dx_min * dx_min, 1.0))))
        dt_sub = dt_f / float(n_sub)
        for _ in range(n_sub):
            lap_s = compute_scalar_laplacian_cell(mesh, s_new.unsqueeze(0)).squeeze(0)
            lap_a = compute_scalar_laplacian_cell(mesh, a_new.unsqueeze(0)).squeeze(0)
            s_new = torch.clamp(s_new + (k_h * dt_sub) * lap_s, min=0.0)
            a_new = torch.clamp(a_new + (k_h * dt_sub) * lap_a, min=0.0)

    vs.so2_strat_kgm2 = s_new
    vs.h2so4_strat_kgm2 = a_new
    vs._last_so2_ref = s_new
    vs._last_h2so4_ref = a_new
    vs._is_uniform = is_unif_cur
    vs._last_area_ref = area
    vs._aod_volc_mean_val = None
    vs._burden_so2_tg_val = None
    vs._burden_h2so4_tg_val = None


def compute_volcanic_rad_optics_and_sad(
    vs: VolcanicSolarState,
    pres_c: torch.Tensor,  # [Nz, N_cells] Pa
    dz_c: torch.Tensor,    # [Nz, N_cells] m
    *,
    only_sad: bool = False,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None, torch.Tensor]:
    """Map stratospheric H2SO4 column onto 15-100 hPa vertical Gaussian profile -> `(aero_opt, sad_um2_cm3)`.

    Returns:
    - `aero_opt = (tau_sw, scat_sw, asym_sw, tau_lw)` `[Nz, N_cells]` (or `None` when `only_sad=True`).
    - `sad_um2_cm3 [Nz, N_cells]` stratospheric sulfate aerosol surface area density [um^2 cm^-3]
      for heterogeneous ozone destruction in `ozone_chemistry.py`.
    """
    p_hpa = torch.clamp(pres_c * 0.01, min=0.5)
    # Log-pressure Gaussian plume centered at 40 hPa (sigma = 0.55 in ln p -> spans ~18-90 hPa)
    w_z = torch.exp(-0.5 * ((torch.log(p_hpa / 40.0)) / 0.55) ** 2)
    w_norm = w_z / torch.clamp(w_z.sum(dim=0, keepdim=True), min=1.0e-12)
    dm_h2so4 = vs.h2so4_strat_kgm2.unsqueeze(0) * w_norm  # [Nz, N_cells] kg H2SO4 m^-2 per layer

    conc_kg_m3 = dm_h2so4 / torch.clamp(dz_c, min=50.0)
    sad_um2_cm3 = torch.clamp(conc_kg_m3 * SAD_PER_KG_M3, max=150.0)
    if only_sad:
        return None, sad_um2_cm3

    tau_sw = dm_h2so4 * K_EXT_SW_M2_KG
    scat_sw = tau_sw * SSA_SW_SULFATE
    asym_sw = scat_sw * ASYM_SW_SULFATE
    tau_lw = dm_h2so4 * K_ABS_LW_M2_KG
    return (tau_sw, scat_sw, asym_sw, tau_lw), sad_um2_cm3
