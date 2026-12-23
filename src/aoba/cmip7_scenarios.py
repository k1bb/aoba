"""Canonical ScenarioMIP-CMIP7 and legacy CMIP6 forcing scenario normalization and synchronization.

Centralizes scenario identifier normalization across AOBA's forcing loaders
(`lulcc_forcing.py`, `anthro_aerosols.py`, `ghg_forcing.py`, `co2_forcing.py`,
`prognostic_co2.py`) so ScenarioMIP-CMIP7 pathways (`vl`, `ln`, `l`, `ml`, `m`,
`hl`, `h`, and post-2100 extensions `*_ext`, with optional `esm-` emissions-driven
prefix) work uniformly without breaking legacy CMIP6 `ssp*` identifiers.

Design invariants:
- Legacy `ssp119`, `ssp126`, `ssp245`, `ssp370`, `ssp585` keys remain distinct
  and are never silently rewritten to ScenarioMIP-CMIP7 keys, preserving 0-ULP
  reproducibility for existing configurations and tests.
- Unrecognized scenario identifiers raise `ValueError` explicitly rather than
  silently freezing forcing at the last historical year.
- For ScenarioMIP-CMIP7 future keys, `historical` rows through 2024 are spliced
  to future rows from 2025 onward (matching `UofMD-landState-3-1-2` and
  `ScenarioMIP` harmonization).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

CMIP7_CORE_KEYS: tuple[str, ...] = ("vl", "ln", "l", "ml", "m", "hl", "h")
CMIP7_EXT_KEYS: tuple[str, ...] = tuple(f"{k}_ext" for k in CMIP7_CORE_KEYS)
CMIP7_FUTURE_KEYS: frozenset[str] = frozenset(CMIP7_CORE_KEYS + CMIP7_EXT_KEYS)

CMIP6_FUTURE_KEYS: frozenset[str] = frozenset({
    "ssp119",
    "ssp126",
    "ssp245",
    "ssp370",
    "ssp585",
})

STATIC_KEYS: frozenset[str] = frozenset({
    "historical",
    "constant_1850",
    "constant_2020",
})

ALL_FUTURE_KEYS: frozenset[str] = CMIP7_FUTURE_KEYS | CMIP6_FUTURE_KEYS
ALL_SCENARIO_KEYS: frozenset[str] = STATIC_KEYS | ALL_FUTURE_KEYS

_DESCRIPTIVE_ALIASES: dict[str, str] = {
    # Static / DECK
    "hist": "historical",
    "cmip7_historical": "historical",
    "cmip6_historical": "historical",
    "cmip7_hist": "historical",
    "obs_historical_noaa": "historical",
    "picontrol": "constant_1850",
    "pi_1850": "constant_1850",
    "const_1850": "constant_1850",
    "cmip6_picontrol": "constant_1850",
    "cmip7_picontrol": "constant_1850",
    "present_day": "constant_2020",
    "const_2020": "constant_2020",
    "constant_present": "constant_2020",
    # ScenarioMIP-CMIP7 descriptive aliases
    "very_low": "vl",
    "very_low_ext": "vl_ext",
    "low_to_negative": "ln",
    "low_to_negative_ext": "ln_ext",
    "low": "l",
    "low_ext": "l_ext",
    "medium_to_low": "ml",
    "medium_to_low_ext": "ml_ext",
    "medium": "m",
    "medium_ext": "m_ext",
    "high_to_low": "hl",
    "high_to_low_ext": "hl_ext",
    "high": "h",
    "high_ext": "h_ext",
    # Legacy CMIP6 SSP aliases (never remapped to CMIP7 keys!)
    "ssp119": "ssp119",
    "ssp1_19": "ssp119",
    "ssp1_1_9": "ssp119",
    "ssp126": "ssp126",
    "ssp1_26": "ssp126",
    "ssp1_2_6": "ssp126",
    "ssp245": "ssp245",
    "ssp2_45": "ssp245",
    "ssp2_4_5": "ssp245",
    "ssp370": "ssp370",
    "ssp3_70": "ssp370",
    "ssp3_7_0": "ssp370",
    "ssp585": "ssp585",
    "ssp5_85": "ssp585",
    "ssp5_8_5": "ssp585",
    "cmip6_ssp119": "ssp119",
    "cmip6_ssp126": "ssp126",
    "cmip6_ssp245": "ssp245",
    "cmip6_ssp370": "ssp370",
    "cmip6_ssp585": "ssp585",
}

# Maps ScenarioMIP-CMIP7 keys to their bundled `co2_scenarios.csv` keys.
CMIP7_CO2_CONC_KEY: dict[str, str] = {
    "historical": "obs_historical_noaa",
    "constant_1850": "cmip6_picontrol",
    "constant_2020": "obs_historical_noaa",
    "ssp119": "cmip6_ssp119",
    "ssp126": "cmip6_ssp126",
    "ssp245": "cmip6_ssp245",
    "ssp370": "cmip6_ssp370",
    "ssp585": "cmip6_ssp585",
    **{k: f"cmip7_{k}" for k in CMIP7_CORE_KEYS + CMIP7_EXT_KEYS},
}


@dataclass(frozen=True)
class NormalizedScenario:
    """Normalized forcing scenario metadata returned by `normalize_forcing_scenario`."""

    key: str                  # Canonical key, e.g. "vl", "vl_ext", "historical", "ssp245"
    raw: str                  # Original caller string
    is_emissions_driven: bool # True when prefixed with `esm-` / `esm_`
    is_cmip7: bool            # True for vl..h and *_ext
    is_extension: bool        # True for *_ext
    is_future: bool           # True for any future pathway (CMIP7 or legacy SSP)
    base_key: str             # Key without `_ext` suffix (e.g. "vl_ext" -> "vl")
    fixed_year: float | None = None  # Non-None for `constant_<YYYY>` time-slice keys


_CONST_YEAR_RE = re.compile(r"^(?:constant|const)_(\d{4})$")


def normalize_forcing_scenario(
    raw: str,
    *,
    allow_unknown: bool = False,
) -> NormalizedScenario:
    """Normalize a CMIP7 or legacy CMIP6 scenario string to its canonical AOBA key.

    Supports arbitrary 4-digit constant-year time-slice keys (`constant_1850`,
    `constant_2014`, `constant_2020`, etc., for `1850 <= YYYY <= 2150`) and
    `esm-` emissions-driven prefixes (including `esm-historical` / `esm-hist`).
    Raises `ValueError` for unknown identifiers unless `allow_unknown=True`.
    """
    orig = str(raw or "").strip()
    s = orig.lower()
    if not s:
        s = "historical"

    is_esm = False
    if s.startswith("esm-") or s.startswith("esm_"):
        is_esm = True
        s = s[4:]

    # Strip `cmip7_` prefix for ScenarioMIP keys when not a static alias
    if s.startswith("cmip7-") or s.startswith("cmip7_"):
        cand = s[6:].replace("-", "_").replace(".", "_")
        if cand in ALL_SCENARIO_KEYS or cand in _DESCRIPTIVE_ALIASES or _CONST_YEAR_RE.match(cand):
            s = cand

    s_norm = s.replace("-", "_").replace(".", "_")
    fixed_year: float | None = None
    # Handle hyphenated SSP notation like `ssp2-4.5` -> `ssp2_4_5`
    if s_norm in _DESCRIPTIVE_ALIASES:
        key = _DESCRIPTIVE_ALIASES[s_norm]
    elif s_norm in ALL_SCENARIO_KEYS:
        key = s_norm
    elif s.replace("-", "").replace(".", "") in _DESCRIPTIVE_ALIASES:
        key = _DESCRIPTIVE_ALIASES[s.replace("-", "").replace(".", "")]
    elif (m_cy := _CONST_YEAR_RE.match(s_norm)) is not None:
        yr_int = int(m_cy.group(1))
        if not (1850 <= yr_int <= 2150):
            raise ValueError(
                f"Constant-year forcing scenario {orig!r} out of supported range [1850, 2150]."
            )
        key = f"constant_{yr_int:04d}"
        fixed_year = float(yr_int)
    elif allow_unknown:
        key = s_norm
    else:
        raise ValueError(
            f"Unknown CMIP forcing scenario {orig!r}. Expected one of: "
            f"{sorted(ALL_SCENARIO_KEYS)} or 'constant_<YYYY>' (with optional 'esm-' prefix)."
        )

    if fixed_year is None:
        m_kf = _CONST_YEAR_RE.match(key)
        if m_kf is not None:
            fixed_year = float(int(m_kf.group(1)))

    is_ext = key.endswith("_ext")
    base = key[:-4] if is_ext else key
    is_cmip7 = key in CMIP7_FUTURE_KEYS
    is_fut = key in ALL_FUTURE_KEYS
    return NormalizedScenario(
        key=key,
        raw=orig,
        is_emissions_driven=is_esm,
        is_cmip7=is_cmip7,
        is_extension=is_ext,
        is_future=is_fut,
        base_key=base,
        fixed_year=fixed_year,
    )


def merge_historical_and_future_rows(
    hist_rows: dict[float, Any],
    fut_rows: dict[float, Any],
    norm: NormalizedScenario,
    *,
    require_future: bool = True,
) -> dict[float, Any]:
    """Splice historical and future rows with CMIP7 2024/2025 harmonization.

    For legacy CMIP6 `ssp*` keys, preserves exact `dict(hist_rows) | fut_rows`
    semantics so existing trajectories remain bit-identical. Raises `ValueError`
    when `norm.is_future` is True and `fut_rows` is empty (preventing silent
    freezing at the last historical year).
    """
    if norm.is_future and not fut_rows and require_future:
        raise ValueError(
            f"Missing future forcing rows for scenario {norm.key!r} (raw={norm.raw!r}); "
            "refusing to silently freeze at the last historical year."
        )
    if norm.is_cmip7:
        # UofMD-landState-3-1-2 covers 850..2024; ScenarioMIP projections start in 2025.
        merged = {yr: val for yr, val in hist_rows.items() if yr <= 2024.5}
        for yr, val in fut_rows.items():
            if yr >= 2025.0:
                merged[yr] = val
        return merged

    merged = dict(hist_rows)
    if norm.key in CMIP6_FUTURE_KEYS:
        merged.update(fut_rows)
    return merged


def sync_cmip_scenario_dict(
    cfg_dict: dict[str, dict[str, Any]],
    explicit_keys: frozenset[str] = frozenset(),
) -> dict[str, dict[str, Any]]:
    """Expand parent `[forcing].cmip_scenario` into coordinated sub-module scenarios.

    Individual keys present in `explicit_keys` always take precedence. When
    `[socioecon].enable_socioecon` is True, endogenous human emissions and LULCC
    ownership is preserved rather than overwritten.
    """
    forcing = cfg_dict.get("forcing")
    if not isinstance(forcing, dict):
        return cfg_dict
    raw_parent = str(forcing.get("cmip_scenario", "") or "").strip()
    if not raw_parent:
        return cfg_dict

    norm = normalize_forcing_scenario(raw_parent)
    se = cfg_dict.get("socioecon", {})
    se_on = bool(isinstance(se, dict) and se.get("enable_socioecon", False))

    if norm.fixed_year is not None and abs(norm.fixed_year - 1850.0) < 0.01:
        if "co2_mode" not in explicit_keys and not se_on:
            forcing["co2_mode"] = "constant"
        if "co2_ppmv" not in explicit_keys:
            forcing["co2_ppmv"] = 284.3
        if "ghg_mode" not in explicit_keys:
            forcing["ghg_mode"] = "constant"
        if "ghg_scenario" not in explicit_keys:
            forcing["ghg_scenario"] = "constant_1850"
        if "anthro_aerosol_scenario" not in explicit_keys and not se_on:
            forcing["anthro_aerosol_scenario"] = "constant_1850"
        if "lulcc_scenario" not in explicit_keys and not se_on:
            forcing["lulcc_scenario"] = "constant_1850"
        return cfg_dict

    if norm.is_emissions_driven and not se_on:
        if "co2_mode" not in explicit_keys:
            forcing["co2_mode"] = "prognostic"
        if "co2_emissions_csv_path" not in explicit_keys:
            esm_key = "esm_hist" if norm.key == "historical" else f"esm_{norm.key}"
            forcing["co2_emissions_csv_path"] = f"bundled:{esm_key}"
    elif not se_on:
        if "co2_mode" not in explicit_keys:
            forcing["co2_mode"] = "scenario"
        if "co2_scenario" not in explicit_keys:
            if norm.fixed_year is not None:
                forcing["co2_scenario"] = norm.key
            else:
                forcing["co2_scenario"] = CMIP7_CO2_CONC_KEY.get(norm.key, f"cmip7_{norm.key}")

    if "ghg_mode" not in explicit_keys:
        forcing["ghg_mode"] = "scenario"
    if "ghg_scenario" not in explicit_keys:
        forcing["ghg_scenario"] = norm.key
    if "anthro_aerosol_scenario" not in explicit_keys and not se_on:
        forcing["anthro_aerosol_scenario"] = norm.key
    if "lulcc_scenario" not in explicit_keys and not se_on:
        forcing["lulcc_scenario"] = norm.key
    return cfg_dict
