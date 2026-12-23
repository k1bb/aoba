"""Well-Mixed Non-CO2 Greenhouse Gases (CH4, N2O, CFC-12eq) & Stratospheric EESC Forcing.

Provides calendar-driven CMIP6/CMIP7 historical (1850-2025) and SSP (ssp119 / ssp245 / ssp585)
time series for:
- `ch4_ppmv`: atmospheric methane mole fraction `[ppmv]`
- `n2o_ppmv`: atmospheric nitrous oxide mole fraction `[ppmv]`
- `cfc12eq_ppbv`: aggregated halocarbon CFC-12 equivalent mole fraction `[ppbv]`
- `eesc_ppbv`: Equivalent Effective Stratospheric Chlorine `[ppbv]` driving polar PSC ozone loss

Also provides the IPCC AR6 / Hodnebrog et al. (2020) linear LW-window radiative forcing for
halocarbons (`0.32 W m^-2 ppbv^-1` CFC-12eq -> `+0.36 W m^-2` at 2000 peak).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_WMGHG_CSV = _ASSETS_DIR / "wmghg_eesc_cmip7.csv"

# IPCC AR6 / Hodnebrog et al. (2020) CFC-12 effective radiative efficiency [W m^-2 ppbv^-1]
CFC12EQ_RAD_EFF_WM2_PPBV: float = 0.32
# Fraction of halocarbon LW-window forcing manifested as downward surface LW vs. TOA OLR reduction
CFC12EQ_SFC_LW_FRAC: float = 0.65


@dataclass
class WMGHGForcingSeries:
    """Linearly interpolated well-mixed non-CO2 GHG & EESC forcing time series."""

    mode: str
    scenario: str
    years: np.ndarray
    ch4_ppmv: np.ndarray
    n2o_ppmv: np.ndarray
    cfc12eq_ppbv: np.ndarray
    eesc_ppbv: np.ndarray

    @property
    def is_time_varying(self) -> bool:
        return self.mode in ("scenario", "csv") and self.years.size >= 2

    def evaluate(self, decimal_year: float) -> tuple[float, float, float, float]:
        """Return `(ch4_ppmv, n2o_ppmv, cfc12eq_ppbv, eesc_ppbv)` at `decimal_year`."""
        from aoba.cmip7_scenarios import normalize_forcing_scenario

        yr = float(decimal_year)
        if self.scenario in ("constant_1850", "const_1850", "picontrol"):
            yr = 1850.0
        elif self.scenario in ("constant_2020", "const_2020", "present"):
            yr = 2020.0
        elif self.scenario.startswith(("constant_", "const_")):
            norm = normalize_forcing_scenario(self.scenario, allow_unknown=True)
            if norm.fixed_year is not None:
                yr = float(norm.fixed_year)
        if self.years.size == 0:
            return 0.80825, 0.27302, 0.0, 0.55
        if self.years.size == 1:
            return (
                float(self.ch4_ppmv[0]),
                float(self.n2o_ppmv[0]),
                float(self.cfc12eq_ppbv[0]),
                float(self.eesc_ppbv[0]),
            )
        ch4 = float(np.interp(yr, self.years, self.ch4_ppmv))
        n2o = float(np.interp(yr, self.years, self.n2o_ppmv))
        cfc = float(np.interp(yr, self.years, self.cfc12eq_ppbv))
        eesc = float(np.interp(yr, self.years, self.eesc_ppbv))
        return max(ch4, 0.0), max(n2o, 0.0), max(cfc, 0.0), max(eesc, 0.0)


def init_wmghg_series(
    mode: str = "constant",
    scenario: str = "historical",
    csv_path: str = "",
    *,
    ch4_const: float = 0.80825,
    n2o_const: float = 0.27302,
    cfc12eq_const: float = 0.0,
    eesc_const: float = 0.55,
) -> WMGHGForcingSeries:
    """Initialize WMGHG/EESC forcing series from constant values, bundled CSV, or custom CSV."""
    from aoba.cmip7_scenarios import merge_historical_and_future_rows, normalize_forcing_scenario

    m = str(mode or "constant").strip().lower()
    norm = normalize_forcing_scenario(scenario or "historical")
    sc = norm.key

    if m == "constant":
        return WMGHGForcingSeries(
            mode="constant",
            scenario=sc,
            years=np.array([1850.0], dtype=np.float64),
            ch4_ppmv=np.array([float(ch4_const)], dtype=np.float64),
            n2o_ppmv=np.array([float(n2o_const)], dtype=np.float64),
            cfc12eq_ppbv=np.array([float(cfc12eq_const)], dtype=np.float64),
            eesc_ppbv=np.array([float(eesc_const)], dtype=np.float64),
        )

    cp = Path(str(csv_path).strip()).expanduser() if str(csv_path or "").strip() else None
    path = cp if (cp is not None and cp.is_file()) else DEFAULT_WMGHG_CSV

    hist_rows: dict[float, tuple[float, float, float, float]] = {}
    fut_rows: dict[float, tuple[float, float, float, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        has_scen = "scenario" in (reader.fieldnames or [])
        for row in reader:
            try:
                yr = float(row["year"])
                ch4 = float(row.get("ch4_ppmv", ch4_const) or ch4_const)
                n2o = float(row.get("n2o_ppmv", n2o_const) or n2o_const)
                cfc = float(row.get("cfc12eq_ppbv", cfc12eq_const) or cfc12eq_const)
                eesc = float(row.get("eesc_ppbv", eesc_const) or eesc_const)
            except (KeyError, ValueError, TypeError):
                continue
            r_sc = str(row.get("scenario", "historical")).strip().lower() if has_scen else "historical"
            if r_sc == "historical" or not has_scen:
                hist_rows[yr] = (ch4, n2o, cfc, eesc)
            elif r_sc == sc:
                fut_rows[yr] = (ch4, n2o, cfc, eesc)

    merged = merge_historical_and_future_rows(hist_rows, fut_rows, norm)
    yrs = np.array(sorted(merged.keys()), dtype=np.float64)
    return WMGHGForcingSeries(
        mode=m,
        scenario=sc,
        years=yrs,
        ch4_ppmv=np.array([merged[y][0] for y in yrs], dtype=np.float64),
        n2o_ppmv=np.array([merged[y][1] for y in yrs], dtype=np.float64),
        cfc12eq_ppbv=np.array([merged[y][2] for y in yrs], dtype=np.float64),
        eesc_ppbv=np.array([merged[y][3] for y in yrs], dtype=np.float64),
    )


def cfc12eq_lw_forcing_wm2(cfc12eq_ppbv: float) -> float:
    """Return instantaneous clear-sky/all-sky halocarbon LW radiative forcing [W m^-2]."""
    return CFC12EQ_RAD_EFF_WM2_PPBV * max(float(cfc12eq_ppbv), 0.0)
