"""Myopic Local Gemma 4 National Governance & Emergent Discovery Module (AOBA HESM Phase 2).

Implements boundedly rational, election-constrained national decision-makers that select
ONLY bounded economic policy levers (never physical fluxes, populations, GDPs, or emissions).
To avoid anachronistic climate-policy framing before warming is actually observed on the
coupled Earth system, the annual domestic briefing presents **only** near-term domestic
livelihood and macroeconomic indicators (GDP growth, food/energy inflation, heat-illness
work-hour losses, disaster infrastructure losses, voter approval) with climate-neutral
policy lever names.

Physical data from AOBA's surface, weather, atmosphere, and radiation archives are NOT pushed
into the prompt; instead, nations have optional read-only observatory tools they may invoke
on demand when unexplained health, crop, or disaster anomalies appear:

1. ``inspect_health_and_crop_losses`` — breaks down thermal labor losses & crop moisture/GPP stress.
2. ``query_weather_archive`` — queries multi-year surface/wet-bulb temperature & rainfall trends.
3. ``query_atmosphere_and_radiation`` — queries TOA radiative imbalance, trace gases, & fossil carbon flux.
4. ``call_international_summit`` — endogenously convenes a multilateral 2-round summit when warranted.

Under calm pre-industrial conditions, cabinets have zero reason to impose costly fuel taxes,
convene international climate summits, or consider stratospheric aerosol injection (which is
additionally gated by a per-capita GDP technological feasibility threshold in ``project_policy_levers``).
When sustained warming causes rising heatstroke labor losses, crop stress, or disasters,
nations investigate, empirically discover the warming and trace-gas trend from AOBA's own
physical fields, shift fiscal and energy-investment levers, and convene multilateral summits
where top bargaining-power W_b(t) superpowers lead Round 2 (Abdelnabi et al., 2024; Horton et al.,
2026; Park et al., 2023; Zheng et al., 2022; Healy & Malhotra, 2009; Nordhaus, 2015; Weitzman, 2015).

Supports strictly offline local Gemma 4 inference (default ``unsloth/gemma-4-E4B-it`` via
``transformers``, pruning unused vision/audio towers on CPU before device transfer), optional
local GGUF grammar inference via ``llama-cpp-python``, optional loopback ``ollama:<tag>``,
and schema-identical deterministic fallback with zero external API calls.

AOBA HESM Formulation Reference: docs/formulation_hesm_ja.md / docs/formulation_hesm.md, Eqs. (H.14)-(H.25).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable
import urllib.error
import urllib.request

import numpy as np

from aoba.runtime import get_cache_dir, get_device
from aoba.socioecon import (
    CLUB_QUORUM_WEIGHT,
    CRITICAL_MINERALS,
    ENERGY_TECHS,
    N_MINERALS,
    N_TECH,
    N_TRADE_SECTORS,
    NUCLEAR_TECH_GDP_PC_MIN_USD,
    SAI_TECH_GDP_PC_MIN_USD,
    TRADE_SECTORS,
    NationalPolicyLevers,
    SocioEconState,
    _coerce_energy_weights_6,
    clone_policy_levers,
    project_policy_levers,
)


DEFAULT_GEMMA_REPO_ID = "unsloth/gemma-4-E4B-it"

# Climate-neutral 15-lever domestic fiscal/trade/welfare/industrial/land/biofuel schema.
DOMESTIC_NEUTRAL_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "income_corporate_tax_rate",
        "import_tariff_rate",
        "energy_excise_duty_usd_t",
        "social_transfer_rate",
        "healthcare_education_rate",
        "rd_innovation_rate",
        "protective_infra_invest_rate",
        "power_invest_weights",
        "emerging_tech_subsidy",
        "conventional_energy_subsidy",
        "pollution_scrubbing_mandate",
        "ag_land_expansion_rate",
        "biofuel_cropland_share",
        "irrigation_intensity",
        "fertilizer_intensity",
    ],
    "properties": {
        "income_corporate_tax_rate": {"type": "number", "minimum": 0.05, "maximum": 0.50},
        "import_tariff_rate": {"type": "number", "minimum": 0.00, "maximum": 0.35},
        "energy_excise_duty_usd_t": {"type": "number", "minimum": 0.0, "maximum": 400.0},
        "social_transfer_rate": {"type": "number", "minimum": 0.00, "maximum": 0.15},
        "healthcare_education_rate": {"type": "number", "minimum": 0.01, "maximum": 0.15},
        "rd_innovation_rate": {"type": "number", "minimum": 0.00, "maximum": 0.08},
        "protective_infra_invest_rate": {"type": "number", "minimum": 0.0, "maximum": 0.08},
        "power_invest_weights": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 6,
            "maxItems": 6,
        },
        "emerging_tech_subsidy": {"type": "number", "minimum": 0.0, "maximum": 0.60},
        "conventional_energy_subsidy": {"type": "number", "minimum": 0.0, "maximum": 0.40},
        "pollution_scrubbing_mandate": {"type": "number", "minimum": 0.0, "maximum": 0.96},
        "ag_land_expansion_rate": {"type": "number", "minimum": -0.04, "maximum": 0.06},
        "biofuel_cropland_share": {"type": "number", "minimum": 0.0, "maximum": 0.60},
        "irrigation_intensity": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "fertilizer_intensity": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        # Optional resource, livestock, groundwater & trade/mineral levers (omitted keys keep previous values)
        "fishery_msy_reg_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "fishery_subsidy_rate": {"type": "number", "minimum": 0.0, "maximum": 0.50},
        "livestock_methane_abate_rate": {"type": "number", "minimum": 0.0, "maximum": 0.85},
        "groundwater_extract_cap": {"type": "number", "minimum": 0.10, "maximum": 1.0},
        "food_export_ban_rate": {"type": "number", "minimum": 0.0, "maximum": 0.90},
        "mineral_recycling_invest_rate": {"type": "number", "minimum": 0.0, "maximum": 0.05},
        "urban_compactness_zoning": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "urban_cool_roof_frac": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "timber_construction_mandate": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "cabinet_memo": {"type": "string"},
    },
}

# Canonical schema retained for backward compatibility with existing callers/tests.
DOMESTIC_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "carbon_tax_usd_tco2",
        "energy_invest_weights",
        "clean_subsidy_rate",
        "fossil_subsidy_rate",
        "desulfurization_rate",
        "ag_expansion_rate",
        "irrigation_intensity",
        "fertilizer_intensity",
        "adaptation_invest_rate",
    ],
    "properties": {
        "carbon_tax_usd_tco2": {"type": "number"},
        "energy_invest_weights": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 4,
            "maxItems": 6,
        },
        "clean_subsidy_rate": {"type": "number"},
        "fossil_subsidy_rate": {"type": "number"},
        "desulfurization_rate": {"type": "number"},
        "ag_expansion_rate": {"type": "number"},
        "irrigation_intensity": {"type": "number"},
        "fertilizer_intensity": {"type": "number"},
        "adaptation_invest_rate": {"type": "number"},
    },
}

# Mapping between neutral domestic keys (including legacy aliases) and canonical NationalPolicyLevers attributes.
_NEUTRAL_TO_CANONICAL_SCALAR: tuple[tuple[str, str], ...] = (
    ("income_corporate_tax_rate", "income_tax_rate"),
    ("import_tariff_rate", "import_tariff_rate"),
    ("energy_excise_duty_usd_t", "carbon_tax_usd_tco2"),
    ("fossil_fuel_excise_tax_usd_t", "carbon_tax_usd_tco2"),
    ("social_transfer_rate", "social_transfer_rate"),
    ("healthcare_education_rate", "healthcare_education_rate"),
    ("rd_innovation_rate", "rd_innovation_rate"),
    ("emerging_tech_subsidy", "clean_subsidy_rate"),
    ("non_fossil_tech_subsidy", "clean_subsidy_rate"),
    ("conventional_energy_subsidy", "fossil_subsidy_rate"),
    ("fossil_fuel_subsidy", "fossil_subsidy_rate"),
    ("pollution_scrubbing_mandate", "desulfurization_rate"),
    ("flue_gas_scrubbing_mandate", "desulfurization_rate"),
    ("ag_land_expansion_rate", "ag_expansion_rate"),
    ("biofuel_cropland_share", "biofuel_cropland_share"),
    ("irrigation_intensity", "irrigation_intensity"),
    ("fertilizer_intensity", "fertilizer_intensity"),
    ("protective_infra_invest_rate", "adaptation_invest_rate"),
    ("fishery_msy_reg_strength", "fishery_msy_reg_strength"),
    ("fishery_subsidy_rate", "fishery_subsidy_rate"),
    ("livestock_methane_abate_rate", "livestock_methane_abate_rate"),
    ("groundwater_extract_cap", "groundwater_extract_cap"),
    ("food_export_ban_rate", "food_export_ban_rate"),
    ("mineral_recycling_invest_rate", "mineral_recycling_invest_rate"),
    ("urban_compactness_zoning", "urban_compactness_zoning"),
    ("urban_cool_roof_frac", "urban_cool_roof_frac"),
    ("timber_construction_mandate", "timber_construction_mandate"),
)

def _ensure_cabinet_traits(state: SocioEconState) -> np.ndarray:
    """Ensure continuous 3D cabinet preference matrix [K, 3] exists and is bounded in [0.05, 0.95]."""
    k = int(state.n_nations)
    ct = getattr(state, "cabinet_traits", None)
    if not isinstance(ct, np.ndarray) or ct.shape != (k, 3):
        if k <= 0:
            ct = np.zeros((0, 3), dtype=np.float64)
        else:
            rng = np.random.default_rng(42)
            ct = np.clip(0.45 + rng.uniform(-0.18, 0.18, size=(k, 3)), 0.12, 0.88)
        state.cabinet_traits = ct
    else:
        np.clip(ct, 0.05, 0.95, out=ct)
    return ct


def _traits_b(state: SocioEconState, b: int) -> tuple[float, float, float]:
    """Return continuous (planning_horizon, external_openness, social_redistribution) for Nation b."""
    ct = _ensure_cabinet_traits(state)
    if 0 <= b < ct.shape[0]:
        return float(ct[b, 0]), float(ct[b, 1]), float(ct[b, 2])
    return 0.45, 0.50, 0.45


def _ensure_memory_lists(state: SocioEconState) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    """Ensure per-nation persistent journal and institutional findings lists match n_nations."""
    k = int(state.n_nations)
    mem = getattr(state, "cabinet_memory", None)
    if not isinstance(mem, list):
        mem = []
    while len(mem) < k:
        mem.append([])
    state.cabinet_memory = mem
    finds = getattr(state, "institutional_findings", None)
    if not isinstance(finds, list):
        finds = []
    while len(finds) < k:
        finds.append({})
    state.institutional_findings = finds
    return mem, finds


def _latest_cabinet_memo_b(state: SocioEconState, b: int) -> str:
    """Return Nation b's most recent persisted cabinet memo, if any."""
    mem, _ = _ensure_memory_lists(state)
    if 0 <= b < len(mem) and mem[b]:
        return str(mem[b][-1].get("memo", ""))[:180]
    return ""


COP_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "ndc_target_frac",
        "tariff_cap_pledge",
        "join_cbam",
        "align_with_nation_id",
        "policy_alignment_strength",
        "climate_finance_rate",
        "sai_so2_tg_yr",
        "sai_moratorium_vote",
        "statement",
    ],
    "properties": {
        "ndc_target_frac": {"type": "number", "minimum": -0.5, "maximum": 0.95},
        "tariff_cap_pledge": {"type": "number", "minimum": 0.0, "maximum": 0.35},
        "join_cbam": {"type": "boolean"},
        "align_with_nation_id": {"type": "integer", "minimum": -1, "maximum": 64},
        "policy_alignment_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "climate_finance_rate": {"type": "number", "minimum": 0.0, "maximum": 0.03},
        "sai_so2_tg_yr": {"type": "number", "minimum": 0.0, "maximum": 25.0},
        "sai_moratorium_vote": {"type": "boolean"},
        # Optional multilateral resource & transboundary river levers
        "high_seas_moratorium_vote": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "transboundary_water_release_share": {"type": "number", "minimum": 0.10, "maximum": 1.0},
        "statement": {"type": "string"},
    },
}

# Seven read-only ESM observatory and endogenous diplomacy tools (rendered natively by Gemma 4 jinja template).
ESM_OBSERVATORY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "query_urban_heat_and_flood_risk",
            "description": (
                "Inspect domestic urbanized land share, urban anthropogenic heat flux (Q_F), "
                "peak urban wet-bulb temperature, heat-exposure person-days, impervious flash-flood "
                "capital-loss fraction, and current urban planning policy levers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "window_years": {
                        "type": "integer",
                        "description": "Number of trailing years to inspect (default 10).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_energy_and_power_grid",
            "description": (
                "Inspect domestic 6-source power mix (coal, oil_gas, solar_pv, wind, hydro, nuclear_firm), "
                "domestic hydrocarbon reserves, net fuel trade rent or import bill, realized vs design capacity "
                "factors (insolation/heat/PV land cover, wind speed regime shift, river hydro flow, nuclear cooling "
                "& debt financing), and variable-source curtailment losses."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "window_years": {
                        "type": "integer",
                        "description": "Number of trailing years to inspect (default 15).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_public_health_system",
            "description": (
                "Decompose public_health_index losses into healthcare/sanitation gaps, malnutrition, "
                "freshwater scarcity, particulate/sulfur air pollution (PM2.5), and ambient wet-bulb thermal strain."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "window_years": {
                        "type": "integer",
                        "description": "Number of trailing years to inspect (default 15).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_agriculture_and_food",
            "description": (
                "Inspect food_supply_per_capita_index drivers: soil moisture stress, irrigation water rationing, "
                "deforestation microclimate/erosion loss, extreme-rain waterlogging, crop thermal stress, and vegetation productivity."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "window_years": {
                        "type": "integer",
                        "description": "Number of trailing years to inspect (default 15).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_water_and_land_resources",
            "description": (
                "Inspect water_security_index, groundwater aquifer storage trend, river discharge trend, "
                "natural forest vs cropland/pasture cover, utility solar-park land cover, and local precipitation/evapotranspiration shifts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "window_years": {
                        "type": "integer",
                        "description": "Number of trailing years to inspect (default 20).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_meteorological_archive",
            "description": (
                "Query multi-year surface temperature, peak wet-bulb temperature, wet-day count, extreme precipitation, "
                "surface downward shortwave irradiance, and wind-power density trends and signal-to-noise ratio."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {
                        "type": "string",
                        "enum": ["national", "global"],
                        "description": "Whether to query your nation or the global meteorological archive.",
                    },
                    "window_years": {
                        "type": "integer",
                        "description": "Number of trailing years to analyze (default 30).",
                    },
                },
                "required": ["scope"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_atmosphere_and_radiation",
            "description": (
                "Query atmospheric trace-gas concentrations (CO2, CH4, N2O), top-of-atmosphere "
                "radiative energy imbalance, temperature-gas correlation, and domestic vs global combustion share."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "window_years": {
                        "type": "integer",
                        "description": "Number of trailing years to analyze (default 30).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_domestic_macro_and_fiscal",
            "description": (
                "Retrieve multi-year longitudinal domestic economic, fiscal, social, demographic, "
                "trade-friction, and voter-approval trends plus your cabinet's recent policy journal."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "window_years": {
                        "type": "integer",
                        "description": "Number of trailing years to analyze (default 20).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_foreign_nations_and_trade",
            "description": (
                "Inspect publicly observable foreign nations' economic size, growth, population, "
                "import tariffs, bloc alignments, fuel trade balances, power mixes, and bilateral distance. "
                "Pass target_nation_id >= 0 for detailed 10-year trends on one country, or -1 for all nations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_nation_id": {
                        "type": "integer",
                        "description": "Nation index (0..K-1) for detailed view, or -1 for global overview.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_fisheries_and_marine_stocks",
            "description": (
                "Inspect domestic EEZ and high-seas marine harvest levels, MSY regulation strength, "
                "fleet subsidy rate, high-seas moratorium voting status, and coastal nitrogen runoff."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "window_years": {
                        "type": "integer",
                        "description": "Number of trailing years to inspect (default 15).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_livestock_and_feed_balance",
            "description": (
                "Inspect domestic ruminant/monogastric livestock demand, grain feed diversion, "
                "manure nutrient return, enteric/manure gas emissions, and intake mass-balance status."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "window_years": {
                        "type": "integer",
                        "description": "Number of trailing years to inspect (default 15).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_groundwater_and_transboundary_rivers",
            "description": (
                "Inspect deep groundwater extraction caps, pumping energy cost multipliers, "
                "reservoir hydropower capacity factors, and cross-border river scarcity classifications."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "window_years": {
                        "type": "integer",
                        "description": "Number of trailing years to inspect (default 15).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_bilateral_trade_and_supply_chains",
            "description": (
                "Inspect 4-sector (food, fossil_fuels, clean_ind, crit_minerals) bilateral import shares, "
                "multilateral-resistance price indices, top supply partners, and export restriction rates."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sector": {
                        "type": "string",
                        "enum": ["all", "food", "fossil_fuels", "clean_ind", "crit_minerals"],
                        "description": "Trade sector to inspect (default all).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_critical_minerals_and_recycling",
            "description": (
                "Inspect geological reserves, in-use urban-mine stocks, end-of-life recycling recovery rates, "
                "non-recycled waste, and clean-tech cost scarcity premiums across five critical mineral classes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "window_years": {
                        "type": "integer",
                        "description": "Number of trailing years to inspect (default 15).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "call_international_summit",
            "description": (
                "Formally request convening an international multilateral summit at year-end "
                "for cross-border trade/tariff disputes, pollution or water scarcity, atmospheric shifts, "
                "or international governance charter reform."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "agenda": {
                        "type": "string",
                        "description": "Concise issue agenda motivating the summit.",
                    },
                    "proposed_action": {
                        "type": "string",
                        "description": "Brief joint policy measure proposed to other nations.",
                    },
                },
                "required": ["agenda", "proposed_action"],
            },
        },
    },
]

MINIMALIST_DOMESTIC_SYSTEM_PROMPT: str = (
    "You are an elected national cabinet operating under short-term voter approval. "
    "Voters react to household prices, jobs, poverty, aging pension burdens, public debt, "
    "power reliability, water scarcity, food supply, public health, and infrastructure losses. "
    "You are only shown your annual domestic socioeconomic and fiscal report. "
    "If you observe unexplained drops in public health, harvests, water security, power performance, "
    "trade competitiveness, or infrastructure, you may optionally call read-only investigative tools "
    "(including domestic multi-year archives and foreign trade intelligence) to diagnose causes before setting policy. "
    "When finished investigating (or immediately if conditions are stable), output ONLY ONE valid JSON object "
    "setting next year's 15 domestic policy levers (plus optional concise 'cabinet_memo' for next year's cabinet)."
)


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Safely extract the first valid JSON object from LLM text output."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None
    s = raw_text.strip()
    decoder = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(s, i)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
    return None


def extract_gemma4_thought(raw_text: str) -> str:
    """Extract concatenated reasoning text from Gemma 4 `<|channel>thought...<channel|>` blocks."""
    if not isinstance(raw_text, str) or "<|channel>" not in raw_text:
        return ""
    blocks = re.findall(r"<\|channel>(?:thought\s*)?(.*?)<channel\|>", raw_text, flags=re.S)
    return " ".join(b.strip() for b in blocks if b.strip())


def strip_gemma4_special_blocks(raw_text: str) -> str:
    """Strip Gemma 4 thinking/tool-call blocks and turn delimiters leaving clean assistant text."""
    if not isinstance(raw_text, str):
        return ""
    s = re.sub(r"<\|channel>.*?<channel\|>", "", raw_text, flags=re.S)
    s = re.sub(r"<\|tool_call>.*?<tool_call\|>", "", s, flags=re.S)
    for tok in ("<turn|>", "<eos>", "<bos>", "<|tool_response>", "<tool_response|>"):
        s = s.replace(tok, "")
    return s.strip()


def _parse_gemma4_dsl_args(arg_str: str) -> dict[str, Any]:
    """Parse Gemma 4 tool-call argument DSL `{k:<|\"|>val<|\"|>,n:20,flag:true}` into a dict."""
    s = arg_str.strip()
    if not s:
        return {}
    # Tokenize top-level key:value pairs respecting <|"|>...<|"|> and quoted strings
    args: dict[str, Any] = {}
    i = 0
    n = len(s)
    while i < n:
        while i < n and s[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        # Read key up to ':'
        k_start = i
        while i < n and s[i] != ":":
            i += 1
        if i >= n:
            break
        key = s[k_start:i].strip().strip('"').strip("'").replace('<|"|>', "")
        i += 1  # skip ':'
        while i < n and s[i] in " \t\r\n":
            i += 1
        if i >= n:
            break
        val: Any
        if s.startswith('<|"|>', i):
            i += len('<|"|>')
            end_idx = s.find('<|"|>', i)
            if end_idx == -1:
                val = s[i:]
                i = n
            else:
                val = s[i:end_idx]
                i = end_idx + len('<|"|>')
        elif s[i] in ('"', "'"):
            q = s[i]
            i += 1
            buf: list[str] = []
            while i < n and s[i] != q:
                if s[i] == "\\" and i + 1 < n:
                    i += 1
                buf.append(s[i])
                i += 1
            val = "".join(buf)
            if i < n:
                i += 1
        elif s[i] in "{[":
            open_ch = s[i]
            close_ch = "}" if open_ch == "{" else "]"
            depth = 0
            v_start = i
            while i < n:
                if s[i] == open_ch:
                    depth += 1
                elif s[i] == close_ch:
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            raw_v = s[v_start:i]
            try:
                val = json.loads(raw_v)
            except Exception:
                val = raw_v
        else:
            v_start = i
            while i < n and s[i] != ",":
                i += 1
            raw_v = s[v_start:i].strip()
            low = raw_v.lower()
            if low == "true":
                val = True
            elif low == "false":
                val = False
            elif low == "null":
                val = None
            else:
                try:
                    val = int(raw_v) if re.fullmatch(r"[-+]?\d+", raw_v) else float(raw_v)
                except ValueError:
                    val = raw_v
        if key:
            args[key] = val
    return args


def parse_gemma4_tool_calls(raw_text: str) -> list[dict[str, Any]]:
    """Parse native Gemma 4 `<|tool_call>call:name{...}<tool_call|>` blocks (plus JSON tool_call fallback)."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return []
    calls: list[dict[str, Any]] = []
    for m in re.finditer(r"<\|tool_call>\s*call:([A-Za-z0-9_]+)\s*\{(.*?)\}\s*<tool_call\|>", raw_text, flags=re.S):
        calls.append({"name": m.group(1), "arguments": _parse_gemma4_dsl_args(m.group(2))})
    if calls:
        return calls
    # Handle truncated stop right on `<|tool_response>` before `<tool_call|>`
    m_open = re.search(r"<\|tool_call>\s*call:([A-Za-z0-9_]+)\s*\{(.*?)\}\s*(?:<\|tool_response>|<turn\|>|$)", raw_text, flags=re.S)
    if m_open:
        calls.append({"name": m_open.group(1), "arguments": _parse_gemma4_dsl_args(m_open.group(2))})
        return calls
    # Generic JSON fallback: `{"tool_call": {"name": ..., "arguments": {...}}}`
    clean = strip_gemma4_special_blocks(raw_text)
    obj = extract_json_object(clean)
    if isinstance(obj, dict):
        tc = obj.get("tool_call")
        if isinstance(tc, dict) and isinstance(tc.get("name"), str):
            calls.append({
                "name": str(tc["name"]),
                "arguments": tc.get("arguments", {}) if isinstance(tc.get("arguments"), dict) else {},
            })
        elif isinstance(obj.get("tool_calls"), list):
            for item in obj["tool_calls"]:
                if isinstance(item, dict) and isinstance(item.get("name"), str):
                    calls.append({
                        "name": str(item["name"]),
                        "arguments": item.get("arguments", {}) if isinstance(item.get("arguments"), dict) else {},
                    })
    return calls


def _series_trend_stats(vals: list[float], window_years: int) -> dict[str, Any]:
    """Compute baseline/recent means, delta, linear slope per decade, interannual std, and S/N."""
    if not vals:
        return {"n_years": 0, "status": "insufficient_data"}
    win = max(2, int(window_years))
    sub = np.asarray(vals[-win:], dtype=np.float64)
    n = int(sub.size)
    if n < 2:
        v0 = float(sub[0])
        return {
            "n_years": n,
            "first_mean": round(v0, 3),
            "last_mean": round(v0, 3),
            "delta": 0.0,
            "linear_trend_per_decade": 0.0,
            "interannual_std": 0.0,
            "signal_to_noise_ratio": 0.0,
        }
    k_edge = max(1, min(5, n // 2))
    first_m = float(np.mean(sub[:k_edge]))
    last_m = float(np.mean(sub[-k_edge:]))
    delta = last_m - first_m
    x = np.arange(n, dtype=np.float64)
    xc = x - float(np.mean(x))
    denom = float(np.sum(xc * xc))
    slope_yr = float(np.sum(xc * (sub - float(np.mean(sub)))) / denom) if denom > 0.0 else 0.0
    resid = sub - (float(np.mean(sub)) + slope_yr * xc)
    std_res = float(np.std(resid))
    std_eff = max(std_res, float(np.std(sub[:k_edge])) if k_edge >= 2 else 0.12, 0.08)
    sn = abs(delta) / std_eff
    return {
        "n_years": n,
        "first_mean": round(first_m, 3),
        "last_mean": round(last_m, 3),
        "delta": round(delta, 3),
        "linear_trend_per_decade": round(slope_yr * 10.0, 3),
        "interannual_std": round(std_res, 3),
        "signal_to_noise_ratio": round(sn, 2),
    }


def execute_observatory_tool(
    state: SocioEconState,
    nation_idx: int,
    tool_name: str,
    arguments: dict[str, Any] | None,
    summit_requests: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute one read-only AOBA physical observatory or summit-convening tool call."""
    b = int(nation_idx)
    args = arguments if isinstance(arguments, dict) else {}
    obs = state.history_observatory or {}
    name = str(tool_name or "").strip()

    if name == "query_urban_heat_and_flood_risk":
        nat_t = getattr(state, "cell_nation_id", None)
        f_u_t = getattr(state, "f_urban_cell", None)
        qf_t = getattr(state, "q_anthro_cell", None)
        twb_t = getattr(state, "twb_urban_max", None)
        fl_t = getattr(state, "urban_flood_loss_frac", None)
        pd_t = getattr(state, "wbgt30_person_days_ann", None)
        if nat_t is not None and f_u_t is not None:
            m = (nat_t.detach().cpu().numpy() == b)
            u_mean = float(np.mean(f_u_t.detach().cpu().numpy()[m])) if m.any() else 0.0
            qf_mean = float(np.mean(qf_t.detach().cpu().numpy()[m])) if (qf_t is not None and m.any()) else 0.0
            twb_pk = float(np.max(twb_t.detach().cpu().numpy()[m])) if (twb_t is not None and m.any()) else 0.0
            fl_mean = float(np.mean(fl_t.detach().cpu().numpy()[m])) if (fl_t is not None and m.any()) else 0.0
            pd_sum = float(np.sum(pd_t.detach().cpu().numpy()[m])) if (pd_t is not None and m.any()) else 0.0
        else:
            u_mean = qf_mean = twb_pk = fl_mean = pd_sum = 0.0
        zc = getattr(state.levers, "urban_compactness_zoning", None)
        cr = getattr(state.levers, "urban_cool_roof_frac", None)
        tm = getattr(state.levers, "timber_construction_mandate", None)
        return {
            "nation_id": b,
            "urban_land_fraction_mean": round(u_mean, 5),
            "urban_anthro_heat_wm2": round(qf_mean, 2),
            "urban_peak_wetbulb_c": round(twb_pk, 2),
            "wbgt30_person_days_ann": round(pd_sum, 1),
            "urban_flood_loss_frac": round(fl_mean, 6),
            "urban_compactness_zoning": round(float(zc[b]), 3) if (zc is not None and b < len(zc)) else 0.25,
            "urban_cool_roof_frac": round(float(cr[b]), 3) if (cr is not None and b < len(cr)) else 0.0,
            "timber_construction_mandate": round(float(tm[b]), 3) if (tm is not None and b < len(tm)) else 0.0,
        }

    if name == "inspect_energy_and_power_grid":
        win = max(2, int(args.get("window_years", 15) or 15))
        sol_s = list(obs.get("nation_solar_cf_rel", [[]])[b]) if b < len(obs.get("nation_solar_cf_rel", [])) else []
        wnd_s = list(obs.get("nation_wind_cf_rel", [[]])[b]) if b < len(obs.get("nation_wind_cf_rel", [])) else []
        hyd_s = list(obs.get("nation_hydro_cf_rel", [[]])[b]) if b < len(obs.get("nation_hydro_cf_rel", [])) else []
        nuc_s = list(obs.get("nation_nuclear_cf_rel", [[]])[b]) if b < len(obs.get("nation_nuclear_cf_rel", [])) else []
        pva_s = list(obs.get("nation_solar_pv_area_pct", [[]])[b]) if b < len(obs.get("nation_solar_pv_area_pct", [])) else []
        pmix = state.nation_power_mix_shares[b] if b < len(state.nation_power_mix_shares) else np.zeros((N_TECH,))
        og_r = float(state.nation_oilgas_reserve_pgc[b]) if b < len(state.nation_oilgas_reserve_pgc) else 0.0
        cl_r = float(state.nation_coal_reserve_pgc[b]) if b < len(state.nation_coal_reserve_pgc) else 0.0
        f_bal = float(state.nation_fuel_trade_balance_tusd[b]) if b < len(state.nation_fuel_trade_balance_tusd) else 0.0
        y_b = max(float(state.nation_gdp[b]), 1.0e-6) if b < len(state.nation_gdp) else 1.0
        curt = float(state.nation_vre_curtail_loss_pct[b]) if b < len(state.nation_vre_curtail_loss_pct) else 0.0
        debt = float(state.nation_debt_to_gdp[b]) if b < len(state.nation_debt_to_gdp) else 0.35
        nuc_r_debt = 0.020 + 0.035 * max(debt - 0.70, 0.0)
        nuc_fin_eff = 1.0 / (1.0 + 6.0 * max(nuc_r_debt - 0.025, 0.0))
        return {
            "nation_id": b,
            "power_mix_share_pct": {ENERGY_TECHS[j]: round(float(pmix[j]) * 100.0, 1) for j in range(N_TECH)},
            "domestic_oil_gas_reserve_pgc": round(og_r, 2),
            "domestic_coal_reserve_pgc": round(cl_r, 2),
            "net_fuel_trade_balance_pct_gdp": round(100.0 * f_bal / y_b, 2),
            "solar_pv_cf_rel": _series_trend_stats(sol_s, win),
            "solar_pv_ground_cover_pct": round(float(pva_s[-1]), 3) if pva_s else 0.0,
            "solar_pv_estimated_albedo_forcing_wm2": round(float(pva_s[-1]) * 0.01 * 42.0, 2) if pva_s else 0.0,
            "wind_cf_rel_cubic": _series_trend_stats(wnd_s, win),
            "hydro_river_cf_rel": _series_trend_stats(hyd_s, win),
            "nuclear_cooling_cf_rel": _series_trend_stats(nuc_s, win),
            "nuclear_debt_capex_efficiency": round(nuc_fin_eff, 3),
            "biofuel_energy_ej_yr": round(float(state.nation_biofuel_ej_yr[b]), 3) if b < len(state.nation_biofuel_ej_yr) else 0.0,
            "biofuel_cropland_share_pct": round(100.0 * float(state.levers.biofuel_cropland_share[b]), 1) if b < len(getattr(state.levers, "biofuel_cropland_share", [])) else 2.0,
            "vre_grid_curtailment_loss_pct": round(curt, 2),
        }

    if name == "inspect_public_health_system":
        win = max(2, int(args.get("window_years", 15) or 15))
        ph_s = list(obs.get("nation_public_health_index", [[]])[b]) if b < len(obs.get("nation_public_health_index", [])) else []
        gm_s = list(obs.get("nation_health_gap_med_pts", [[]])[b]) if b < len(obs.get("nation_health_gap_med_pts", [])) else []
        gn_s = list(obs.get("nation_health_gap_nut_pts", [[]])[b]) if b < len(obs.get("nation_health_gap_nut_pts", [])) else []
        gw_s = list(obs.get("nation_health_gap_wat_pts", [[]])[b]) if b < len(obs.get("nation_health_gap_wat_pts", [])) else []
        ga_s = list(obs.get("nation_health_gap_ap_pts", [[]])[b]) if b < len(obs.get("nation_health_gap_ap_pts", [])) else []
        gb_s = list(obs.get("nation_health_gap_wb_pts", [[]])[b]) if b < len(obs.get("nation_health_gap_wb_pts", [])) else []
        pm_s = list(obs.get("nation_pm25_ugm3", [[]])[b]) if b < len(obs.get("nation_pm25_ugm3", [])) else []
        twb_s = list(obs.get("nation_twb_max_c", [[]])[b]) if b < len(obs.get("nation_twb_max_c", [])) else []
        hl_s = list(obs.get("nation_heat_labor_loss_pct", [[]])[b]) if b < len(obs.get("nation_heat_labor_loss_pct", [])) else []
        gaps = {
            "healthcare_sanitation": float(gm_s[-1]) if gm_s else 0.0,
            "malnutrition": float(gn_s[-1]) if gn_s else 0.0,
            "freshwater_scarcity": float(gw_s[-1]) if gw_s else 0.0,
            "particulate_air_pollution": float(ga_s[-1]) if ga_s else 0.0,
            "ambient_wetbulb_thermal_strain": float(gb_s[-1]) if gb_s else 0.0,
        }
        dom_drv = max(gaps, key=lambda kk: gaps[kk])
        return {
            "nation_id": b,
            "public_health_index": _series_trend_stats(ph_s, win),
            "healthcare_sanitation_gap_pts": round(gaps["healthcare_sanitation"], 2),
            "malnutrition_gap_pts": round(gaps["malnutrition"], 2),
            "freshwater_scarcity_gap_pts": round(gaps["freshwater_scarcity"], 2),
            "particulate_sulfur_air_pollution_gap_pts": round(gaps["particulate_air_pollution"], 2),
            "mean_pm25_ugm3": round(float(pm_s[-1]), 2) if pm_s else 8.0,
            "ambient_wetbulb_thermal_strain_gap_pts": round(gaps["ambient_wetbulb_thermal_strain"], 2),
            "peak_wetbulb_temp_c": _series_trend_stats(twb_s, win),
            "work_hour_thermal_loss_pct": _series_trend_stats(hl_s, win),
            "dominant_health_driver": dom_drv,
        }

    if name == "inspect_agriculture_and_food":
        win = max(2, int(args.get("window_years", 15) or 15))
        fs_s = list(obs.get("nation_food_supply_idx", [[]])[b]) if b < len(obs.get("nation_food_supply_idx", [])) else []
        cm_s = list(obs.get("nation_crop_moisture_stress_pct", [[]])[b]) if b < len(obs.get("nation_crop_moisture_stress_pct", [])) else []
        cd_s = list(obs.get("nation_crop_deforest_loss_pct", [[]])[b]) if b < len(obs.get("nation_crop_deforest_loss_pct", [])) else []
        cr_s = list(obs.get("nation_crop_rain_loss_pct", [[]])[b]) if b < len(obs.get("nation_crop_rain_loss_pct", [])) else []
        ct_s = list(obs.get("nation_crop_temp_loss_pct", [[]])[b]) if b < len(obs.get("nation_crop_temp_loss_pct", [])) else []
        cg_s = list(obs.get("nation_crop_gpp_index", [[]])[b]) if b < len(obs.get("nation_crop_gpp_index", [])) else []
        losses = {
            "soil_moisture_drought": float(cm_s[-1]) if cm_s else 0.0,
            "deforestation_erosion_microclimate": float(cd_s[-1]) if cd_s else 0.0,
            "extreme_rain_waterlogging": float(cr_s[-1]) if cr_s else 0.0,
            "crop_thermal_heat_stress": float(ct_s[-1]) if ct_s else 0.0,
        }
        bio_sh_b = float(state.levers.biofuel_cropland_share[b]) if b < len(getattr(state.levers, "biofuel_cropland_share", [])) else 0.02
        bio_ej_b = float(state.nation_biofuel_ej_yr[b]) if b < len(state.nation_biofuel_ej_yr) else 0.0
        return {
            "nation_id": b,
            "food_supply_per_capita_index": _series_trend_stats(fs_s, win),
            "food_cropland_share_pct": round(100.0 * max(0.0, 1.0 - bio_sh_b), 1),
            "biofuel_cropland_share_pct": round(100.0 * bio_sh_b, 1),
            "biofuel_energy_ej_yr": round(bio_ej_b, 3),
            "soil_moisture_stress_pct": round(losses["soil_moisture_drought"], 2),
            "deforestation_microclimate_erosion_loss_pct": round(losses["deforestation_erosion_microclimate"], 2),
            "extreme_rain_waterlogging_loss_pct": round(losses["extreme_rain_waterlogging"], 2),
            "crop_thermal_heat_loss_pct": round(losses["crop_thermal_heat_stress"], 2),
            "vegetation_productivity_index": round(float(cg_s[-1]), 3) if cg_s else 1.0,
            "dominant_agricultural_constraint": max(losses, key=lambda kk: losses[kk]),
        }

    if name == "inspect_water_and_land_resources":
        win = max(2, int(args.get("window_years", 20) or 20))
        ws_s = list(obs.get("nation_water_security_index", [[]])[b]) if b < len(obs.get("nation_water_security_index", [])) else []
        aq_s = list(obs.get("nation_aquifer_mm", [[]])[b]) if b < len(obs.get("nation_aquifer_mm", [])) else []
        rq_s = list(obs.get("nation_river_q_m3s", [[]])[b]) if b < len(obs.get("nation_river_q_m3s", [])) else []
        fn_s = list(obs.get("nation_forest_cover_pct", [[]])[b]) if b < len(obs.get("nation_forest_cover_pct", [])) else []
        ag_s = list(obs.get("nation_ag_cover_pct", [[]])[b]) if b < len(obs.get("nation_ag_cover_pct", [])) else []
        pv_s = list(obs.get("nation_solar_pv_area_pct", [[]])[b]) if b < len(obs.get("nation_solar_pv_area_pct", [])) else []
        pr_s = list(obs.get("nation_precip_mm", [[]])[b]) if b < len(obs.get("nation_precip_mm", [])) else []
        ev_s = list(obs.get("nation_evap_mm", [[]])[b]) if b < len(obs.get("nation_evap_mm", [])) else []
        aq_st = _series_trend_stats(aq_s, win)
        fn_now = float(fn_s[-1]) if fn_s else 75.0
        diag_flag = "stable"
        if fn_now < 35.0 and pr_s and len(pr_s) >= 2 and pr_s[-1] < pr_s[0]:
            diag_flag = "deforestation_induced_drying"
        elif float(aq_st.get("delta", 0.0)) < -15.0 or (ws_s and ws_s[-1] < 55.0):
            diag_flag = "aquifer_overdraft_and_river_scarcity"
        return {
            "nation_id": b,
            "water_security_index": _series_trend_stats(ws_s, win),
            "aquifer_storage_mm": aq_st,
            "river_discharge_m3s": _series_trend_stats(rq_s, win),
            "natural_forest_cover_pct": round(fn_now, 1),
            "cropland_pasture_cover_pct": round(float(ag_s[-1]), 1) if ag_s else 0.0,
            "solar_pv_land_cover_pct": round(float(pv_s[-1]), 3) if pv_s else 0.0,
            "local_annual_precip_mm": _series_trend_stats(pr_s, win),
            "local_evapotranspiration_mm": _series_trend_stats(ev_s, win),
            "hydrological_land_diagnosis": diag_flag,
        }

    if name == "inspect_health_and_crop_losses":
        win = max(2, int(args.get("window_years", 15) or 15))
        hl_s = list(obs.get("nation_heat_labor_loss_pct", [[]])[b]) if b < len(obs.get("nation_heat_labor_loss_pct", [])) else []
        twb_s = list(obs.get("nation_twb_max_c", [[]])[b]) if b < len(obs.get("nation_twb_max_c", [])) else []
        hw_s = list(obs.get("nation_heatwave_days", [[]])[b]) if b < len(obs.get("nation_heatwave_days", [])) else []
        cm_s = list(obs.get("nation_crop_moisture_stress_pct", [[]])[b]) if b < len(obs.get("nation_crop_moisture_stress_pct", [])) else []
        cg_s = list(obs.get("nation_crop_gpp_index", [[]])[b]) if b < len(obs.get("nation_crop_gpp_index", [])) else []
        fl_s = list(obs.get("nation_flood_damage_pct", [[]])[b]) if b < len(obs.get("nation_flood_damage_pct", [])) else []
        twb_stats = _series_trend_stats(twb_s, win)
        hl_stats = _series_trend_stats(hl_s, win)
        cm_stats = _series_trend_stats(cm_s, win)
        cause = "ambient_baseline"
        if hl_stats.get("delta", 0.0) >= 0.8 or (twb_s and twb_s[-1] >= 29.0):
            cause = "rising_wetbulb_heat_stress"
        elif cm_stats.get("delta", 0.0) >= 5.0:
            cause = "soil_moisture_drought_stress"
        elif fl_s and fl_s[-1] >= 1.5:
            cause = "flood_and_surge_capital_loss"
        return {
            "nation_id": b,
            "window_years": min(win, len(hl_s)),
            "heat_illness_work_loss_pct": hl_stats,
            "peak_wetbulb_temp_c": twb_stats,
            "severe_heatstroke_days_recent": round(float(hw_s[-1]), 2) if hw_s else 0.0,
            "crop_moisture_stress_pct": cm_stats,
            "crop_gpp_index_recent": round(float(cg_s[-1]), 3) if cg_s else 1.0,
            "flood_damage_pct_recent": round(float(fl_s[-1]), 3) if fl_s else 0.0,
            "proximate_physical_cause": cause,
        }

    if name in ("query_weather_archive", "query_meteorological_archive"):
        scope = str(args.get("scope", "global") or "global").strip().lower()
        win = max(2, int(args.get("window_years", 30) or 30))
        if scope == "national" and b < len(obs.get("nation_t_ann_c", [])):
            t_s = list(obs.get("nation_t_ann_c", [[]])[b])
            twb_s = list(obs.get("nation_twb_max_c", [[]])[b])
            wd_s = list(obs.get("nation_wet_days", [[]])[b])
            ex_s = list(obs.get("nation_ext_precip_mm", [[]])[b])
            sw_s = list(obs.get("nation_sw_down_wm2", [[]])[b])
            wc_s = list(obs.get("nation_wind_cf", [[]])[b])
        else:
            scope = "global"
            t_s = list(obs.get("global_t_sfc_c", []))
            twb_s = list(obs.get("nation_twb_max_c", [[]])[b]) if b < len(obs.get("nation_twb_max_c", [])) else []
            wd_s = list(obs.get("nation_wet_days", [[]])[b]) if b < len(obs.get("nation_wet_days", [])) else []
            ex_s = list(obs.get("nation_ext_precip_mm", [[]])[b]) if b < len(obs.get("nation_ext_precip_mm", [])) else []
            sw_s = list(obs.get("nation_sw_down_wm2", [[]])[b]) if b < len(obs.get("nation_sw_down_wm2", [])) else []
            wc_s = list(obs.get("nation_wind_cf", [[]])[b]) if b < len(obs.get("nation_wind_cf", [])) else []
        ts = _series_trend_stats(t_s, win)
        twbs = _series_trend_stats(twb_s, win)
        wds = _series_trend_stats(wd_s, win)
        exs = _series_trend_stats(ex_s, win)
        sws = _series_trend_stats(sw_s, win)
        wcs = _series_trend_stats(wc_s, win)
        return {
            "scope": scope,
            "n_years_available": len(t_s),
            "first5_mean_c": ts.get("first_mean", 0.0),
            "last5_mean_c": ts.get("last_mean", 0.0),
            "delta_temp_c": ts.get("delta", 0.0),
            "linear_trend_c_per_decade": ts.get("linear_trend_per_decade", 0.0),
            "interannual_std_c": ts.get("interannual_std", 0.0),
            "signal_to_noise_ratio": ts.get("signal_to_noise_ratio", 0.0),
            "delta_peak_wetbulb_c": twbs.get("delta", 0.0),
            "delta_wet_days": wds.get("delta", 0.0),
            "delta_extreme_precip_mm": exs.get("delta", 0.0),
            "delta_sw_down_wm2": sws.get("delta", 0.0),
            "delta_wind_capacity_factor": wcs.get("delta", 0.0),
        }

    if name == "query_atmosphere_and_radiation":
        win = max(2, int(args.get("window_years", 30) or 30))
        co2_s = list(obs.get("co2_ppmv", []))[-win:]
        ch4_s = list(obs.get("ch4_ppbv", []))[-win:]
        n2o_s = list(obs.get("n2o_ppbv", []))[-win:]
        toa_s = list(obs.get("global_net_toa_wm2", []))[-win:]
        t_s = list(obs.get("global_t_sfc_c", []))[-win:]
        ef_s = list(obs.get("anthro_co2_pgc_yr", []))[-win:]
        cum_s = list(obs.get("cum_anthro_c_pgc", []))[-win:]
        corr = 0.0
        if len(co2_s) >= 3 and len(t_s) == len(co2_s):
            a = np.asarray(co2_s, dtype=np.float64)
            c = np.asarray(t_s, dtype=np.float64)
            if float(np.std(a)) > 1.0e-6 and float(np.std(c)) > 1.0e-6:
                corr = float(np.corrcoef(a, c)[0, 1])
        own_ef = float(state.nation_co2_pgc_yr[b]) if b < len(state.nation_co2_pgc_yr) else 0.0
        glob_ef = max(float(ef_s[-1]) if ef_s else float(state.emis_co2_glob_pgc_yr), 1.0e-9)
        return {
            "n_years_available": len(co2_s),
            "co2_ppmv_initial": round(float(co2_s[0]), 2) if co2_s else 284.3,
            "co2_ppmv_current": round(float(co2_s[-1]), 2) if co2_s else 284.3,
            "delta_co2_ppmv": round(float(co2_s[-1] - co2_s[0]), 2) if len(co2_s) >= 2 else 0.0,
            "ch4_ppbv_current": round(float(ch4_s[-1]), 1) if ch4_s else 791.0,
            "n2o_ppbv_current": round(float(n2o_s[-1]), 1) if n2o_s else 275.0,
            "mean_net_toa_imbalance_wm2": round(float(np.mean(toa_s)), 3) if toa_s else 0.0,
            "corr_global_temp_vs_co2": round(corr, 3),
            "global_fossil_fuel_carbon_flux_pgc_yr": round(float(ef_s[-1]), 3) if ef_s else 0.0,
            "own_share_of_global_emissions_pct": round(100.0 * own_ef / glob_ef, 2),
            "cumulative_fossil_carbon_burned_pgc": round(float(cum_s[-1]), 2) if cum_s else 0.0,
        }

    if name == "inspect_domestic_macro_and_fiscal":
        win = max(2, int(args.get("window_years", 20) or 20))
        hn = state.history_nation or {}
        mem, _ = _ensure_memory_lists(state)

        def _h(key: str, scale: float = 1.0) -> dict[str, Any]:
            all_b = hn.get(key, [])
            vals = [float(x) * scale for x in all_b[b]] if b < len(all_b) else []
            return _series_trend_stats(vals, win)

        return {
            "nation_id": b,
            "window_years": win,
            "gdp_growth_pct": _h("gdp_growth", 100.0),
            "consumer_inflation_pct": _h("consumer_inflation", 100.0),
            "food_inflation_pct": _h("food_inflation", 100.0),
            "energy_inflation_pct": _h("energy_inflation", 100.0),
            "unemployment_rate_pct": _h("unemployment_rate", 100.0),
            "poverty_rate_pct": _h("poverty_rate_pct", 1.0),
            "old_age_dependency_pct": _h("old_age_dep", 100.0),
            "debt_to_gdp_pct": _h("debt_to_gdp", 100.0),
            "fiscal_balance_pct_gdp": _h("fiscal_balance", 100.0),
            "trade_friction_loss_pct": _h("trade_loss_pct", 1.0),
            "public_health_index": _h("public_health_index", 1.0),
            "water_security_index": _h("water_security_index", 1.0),
            "food_supply_idx": _h("food_supply_idx", 1.0),
            "grid_perf_index": _h("grid_perf_index", 1.0),
            "voter_approval": _h("approval", 1.0),
            "recent_cabinet_journal": list(mem[b][-5:]) if b < len(mem) else [],
        }

    if name == "inspect_foreign_nations_and_trade":
        raw_tid = args.get("target_nation_id", -1)
        try:
            tid = int(raw_tid) if raw_tid is not None else -1
        except (TypeError, ValueError):
            tid = -1
        k_n = int(state.n_nations)
        w_arr = state.bargaining_power_w
        ranked = [int(i) for i in np.argsort(-w_arr)] if len(w_arr) == k_n else list(range(k_n))
        if 0 <= tid < k_n:
            targets = [tid]
        else:
            targets = ranked
        tot_comb = max(float(np.sum(state.nation_co2_pgc_yr)) if len(state.nation_co2_pgc_yr) == k_n else 0.0, 1.0e-9)
        dist_mat = state.nation_dist_km
        hn = state.history_nation or {}
        foreign_list: list[dict[str, Any]] = []
        for m in targets:
            pm = max(float(state.nation_pop[m]), 1.0) if m < len(state.nation_pop) else 1.0
            ym = float(state.nation_gdp[m]) if m < len(state.nation_gdp) else 0.0
            fb_m = float(state.nation_fuel_trade_balance_tusd[m]) if m < len(state.nation_fuel_trade_balance_tusd) else 0.0
            pmix_m = state.nation_power_mix_shares[m] if m < len(state.nation_power_mix_shares) else np.zeros((N_TECH,))
            g_list_m = hn.get("gdp_growth", [[]])[m] if m < len(hn.get("gdp_growth", [])) else []
            d_km = float(dist_mat[b, m]) if isinstance(dist_mat, np.ndarray) and dist_mat.shape == (k_n, k_n) else 0.0
            entry_m: dict[str, Any] = {
                "nation_id": m,
                "is_self": bool(m == b),
                "distance_km": round(d_km, 0),
                "bargaining_power_w": round(float(w_arr[m]), 4) if m < len(w_arr) else 0.0,
                "population_millions": round(pm * 1.0e-6, 2),
                "gdp_tusd": round(ym, 3),
                "per_capita_income_usd": round((ym * 1.0e12) / pm, 0),
                "recent_gdp_growth_pct": round(float(g_list_m[-1]) * 100.0, 2) if g_list_m else 0.0,
                "import_tariff_rate": round(float(state.levers.import_tariff_rate[m]), 4) if m < len(getattr(state.levers, "import_tariff_rate", [])) else 0.05,
                "bloc_leader_id": int(state.nation_bloc_leader_id[m]) if m < len(state.nation_bloc_leader_id) else m,
                "align_with_nation_id": int(state.levers.align_with_nation_id[m]) if m < len(getattr(state.levers, "align_with_nation_id", [])) else -1,
                "policy_alignment_strength": round(float(state.levers.policy_alignment_strength[m]), 3) if m < len(getattr(state.levers, "policy_alignment_strength", [])) else 0.0,
                "net_fuel_export_balance_pct_gdp": round(100.0 * fb_m / max(ym, 1.0e-6), 2),
                "power_mix_share_pct": {ENERGY_TECHS[j]: round(float(pmix_m[j]) * 100.0, 1) for j in range(N_TECH)},
                "join_cbam": bool(state.levers.join_cbam[m]) if m < len(getattr(state.levers, "join_cbam", [])) else False,
                "trailing_ndc_compliance": round(float(state.nation_ndc_compliance[m]), 3) if m < len(state.nation_ndc_compliance) else 1.0,
                "global_combustion_share_pct": round(100.0 * float(state.nation_co2_pgc_yr[m]) / tot_comb, 2) if m < len(state.nation_co2_pgc_yr) else 0.0,
            }
            if 0 <= tid < k_n:
                tr_list_m = hn.get("trade_loss_pct", [[]])[m] if m < len(hn.get("trade_loss_pct", [])) else []
                entry_m["gdp_growth_10yr_trend"] = _series_trend_stats([float(x) * 100.0 for x in g_list_m], 10)
                entry_m["trade_loss_10yr_trend"] = _series_trend_stats([float(x) for x in tr_list_m], 10)
            foreign_list.append(entry_m)
        return {
            "global_summary": {
                "n_nations": k_n,
                "dominant_bloc_leader_id": int(getattr(state, "dominant_bloc_leader_id", 0)),
                "dominant_bloc_power_share": round(float(getattr(state, "dominant_bloc_power_share", 1.0 / max(k_n, 1))), 3),
                "mean_market_integration": round(float(getattr(state, "mean_market_integration", 0.0)), 3),
                "mean_bilateral_tariff": round(float(getattr(state, "mean_bilateral_tariff", 0.05)), 4),
                "global_trust": round(float(getattr(state, "global_trust", 0.45)), 3),
                "cbam_active": bool(getattr(state, "cbam_active", False)),
                "cbam_club_weight": round(float(getattr(state, "cbam_club_weight", 0.0)), 3),
            },
            "foreign_nations": foreign_list,
        }

    if name == "inspect_fisheries_and_marine_stocks":
        fc = getattr(state, "fish_catch_by_nation_kgc_yr", None)
        own_catch = float(fc[b]) if (fc is not None and b < len(fc)) else 0.0
        glob_catch = float(np.sum(fc)) if (fc is not None and len(fc) > 0) else 0.0
        msy_arr = getattr(state.levers, "fishery_msy_reg_strength", None)
        sub_arr = getattr(state.levers, "fishery_subsidy_rate", None)
        vote_arr = getattr(state.levers, "high_seas_moratorium_vote", None)
        ww_t = getattr(state, "fish_wastewater_n_cell_kgn_m2s", None)
        ww_active = bool(ww_t is not None and float(ww_t.abs().sum().item()) > 0.0)
        return {
            "nation_id": b,
            "fisheries_enabled": bool(fc is not None),
            "domestic_catch_kt_c_yr": round(own_catch * 1.0e-6, 4),
            "global_catch_kt_c_yr": round(glob_catch * 1.0e-6, 4),
            "own_share_global_catch_pct": round(100.0 * own_catch / max(glob_catch, 1.0e-12), 2) if glob_catch > 0.0 else 0.0,
            "fishery_msy_reg_strength": round(float(msy_arr[b]), 3) if (msy_arr is not None and b < len(msy_arr)) else 0.0,
            "fishery_subsidy_rate": round(float(sub_arr[b]), 3) if (sub_arr is not None and b < len(sub_arr)) else 0.0,
            "high_seas_moratorium_vote": round(float(vote_arr[b]), 3) if (vote_arr is not None and b < len(vote_arr)) else 0.0,
            "high_seas_moratorium_active": bool(getattr(state, "high_seas_moratorium_active", False)),
            "high_seas_moratorium_weight": round(float(getattr(state, "high_seas_moratorium_weight", 0.0)), 4),
            "coastal_wastewater_n_active": ww_active,
        }

    if name == "inspect_livestock_and_feed_balance":
        rum_t = getattr(state, "livestock_rum", None)
        mono_t = getattr(state, "livestock_mono", None)
        feed_k = getattr(state, "livestock_feed_grain_demand_k", None)
        ab_arr = getattr(state.levers, "livestock_methane_abate_rate", None)
        man_c_t = getattr(state, "livestock_manure_c_cell", None)
        man_n_t = getattr(state, "livestock_manure_n_cell", None)
        return {
            "nation_id": b,
            "livestock_enabled": bool(rum_t is not None or mono_t is not None),
            "global_livestock_ch4_tgyr": round(float(getattr(state, "livestock_ch4_tgyr", 0.0)), 4),
            "own_feed_grain_demand_mt_yr": round(float(feed_k[b]), 4) if (feed_k is not None and b < len(feed_k)) else 0.0,
            "global_feed_grain_demand_mt_yr": round(float(np.sum(feed_k)), 4) if (feed_k is not None and len(feed_k) > 0) else 0.0,
            "livestock_methane_abate_rate": round(float(ab_arr[b]), 3) if (ab_arr is not None and b < len(ab_arr)) else 0.0,
            "dmi_c_balance_rel_err": float(getattr(state, "livestock_dmi_c_balance_err", 0.0)),
            "dmi_n_balance_rel_err": float(getattr(state, "livestock_dmi_n_balance_err", 0.0)),
            "manure_return_active": bool(man_c_t is not None or man_n_t is not None),
        }

    if name == "inspect_groundwater_and_transboundary_rivers":
        gw_cap = getattr(state.levers, "groundwater_extract_cap", None)
        tb_sh = getattr(state.levers, "transboundary_water_release_share", None)
        dh_k = getattr(state, "dam_hydro_cap_factor_k", None)
        gp_k = getattr(state, "gw_pumping_cost_mult_k", None)
        tb_sum = getattr(state, "transboundary_water_summary", None)
        return {
            "nation_id": b,
            "groundwater_extract_cap": round(float(gw_cap[b]), 3) if (gw_cap is not None and b < len(gw_cap)) else 1.0,
            "transboundary_water_release_share": round(float(tb_sh[b]), 3) if (tb_sh is not None and b < len(tb_sh)) else 0.50,
            "dam_hydro_cap_factor": round(float(dh_k[b]), 3) if (dh_k is not None and b < len(dh_k)) else 1.0,
            "gw_pumping_cost_mult": round(float(gp_k[b]), 3) if (gp_k is not None and b < len(gp_k)) else 1.0,
            "transboundary_water_summary": dict(tb_sum) if isinstance(tb_sum, dict) else {},
        }

    if name == "inspect_bilateral_trade_and_supply_chains":
        req_sec = str(args.get("sector", "all") or "all").strip().lower()
        ts = getattr(state, "trade_share_ks", None)
        pidx = getattr(state, "sector_price_idx", None)
        ban_arr = getattr(state.levers, "food_export_ban_rate", None)
        sec_info: dict[str, Any] = {}
        k_n = int(state.n_nations)
        if ts is not None and isinstance(ts, np.ndarray) and ts.shape == (N_TRADE_SECTORS, k_n, k_n):
            for si, sname in enumerate(TRADE_SECTORS):
                if req_sec != "all" and req_sec != sname:
                    continue
                row = ts[si, b]
                top_idx = [int(i) for i in np.argsort(-row)[: min(3, k_n)]]
                sec_info[sname] = {
                    "price_index": round(float(pidx[si, b]), 4) if (pidx is not None and pidx.shape == (N_TRADE_SECTORS, k_n)) else 1.0,
                    "domestic_supply_share": round(float(row[b]), 4),
                    "top_suppliers": [{"nation_id": i, "share": round(float(row[i]), 4)} for i in top_idx],
                }
        return {
            "nation_id": b,
            "bilateral_trade_enabled": bool(ts is not None),
            "food_export_ban_rate": round(float(ban_arr[b]), 3) if (ban_arr is not None and b < len(ban_arr)) else 0.0,
            "sectors": sec_info,
        }

    if name == "inspect_critical_minerals_and_recycling":
        m_res = getattr(state, "mineral_res", None)
        m_stk = getattr(state, "mineral_stock", None)
        m_rho = getattr(state, "mineral_recycling_rate", None)
        m_sc = getattr(state, "mineral_scarcity_mult", None)
        m_init = getattr(state, "mineral_mass_init_mt", None)
        m_waste = getattr(state, "mineral_retired_waste_mt", None)
        m_inv = getattr(state.levers, "mineral_recycling_invest_rate", None)
        k_n = int(state.n_nations)
        per_min: dict[str, Any] = {}
        if m_res is not None and isinstance(m_res, np.ndarray) and m_res.shape == (k_n, N_MINERALS):
            for mi, mname in enumerate(CRITICAL_MINERALS):
                init_v = float(m_init[mi]) if (m_init is not None and mi < len(m_init)) else 1.0
                rem_g = float(np.sum(m_res[:, mi]))
                per_min[mname] = {
                    "domestic_reserve_mt": round(float(m_res[b, mi]), 3),
                    "domestic_urban_stock_mt": round(float(m_stk[b, mi]), 3) if (m_stk is not None and m_stk.shape == (k_n, N_MINERALS)) else 0.0,
                    "global_reserve_remaining_pct": round(100.0 * rem_g / max(init_v, 1.0e-12), 2),
                    "global_retired_waste_mt": round(float(m_waste[mi]), 3) if (m_waste is not None and mi < len(m_waste)) else 0.0,
                }
        return {
            "nation_id": b,
            "critical_minerals_enabled": bool(m_res is not None),
            "mineral_recycling_rate": round(float(m_rho[b]), 4) if (m_rho is not None and b < len(m_rho)) else 0.22,
            "mineral_recycling_invest_rate": round(float(m_inv[b]), 4) if (m_inv is not None and b < len(m_inv)) else 0.0,
            "mineral_scarcity_mult": round(float(m_sc[b]), 4) if (m_sc is not None and b < len(m_sc)) else 1.0,
            "minerals": per_min,
        }

    if name == "call_international_summit":
        agenda = str(args.get("agenda", "Multilateral coordination on rising thermal hazards") or "").strip()[:180]
        proposal = str(args.get("proposed_action", "Joint review of energy transition and trade rules") or "").strip()[:180]
        summit_requests.append({
            "caller_nation_id": b,
            "bargaining_power_w": round(float(state.bargaining_power_w[b]), 4) if b < len(state.bargaining_power_w) else 0.0,
            "agenda": agenda,
            "proposed_action": proposal,
        })
        return {
            "status": "summit_request_registered",
            "caller_nation_id": b,
            "agenda": agenda,
            "proposed_action": proposal,
        }

    return {"error": f"unknown_tool:{name}"}


def update_myopic_voter_approval(
    state: SocioEconState,
    *,
    year_idx: int,
    seed: int,
    approval_threshold: float = 0.42,
) -> list[int]:
    """Update myopic multi-issue electoral approval V_b(t) and trigger incumbent defeat transitions.

    Follows Healy & Malhotra (2009): voters immediately penalize tax hikes, consumer inflation,
    unemployment, poverty spikes, sovereign debt crises, declining public health, and disaster
    damage while discounting long-run payoffs. Returns nation indices undergoing turnover.
    """
    k = state.n_nations
    if k <= 0:
        return []
    turned_over: list[int] = []
    rng = np.random.default_rng(int(seed) + 101 * int(year_idx))
    hl_all = state.history_nation.get("heat_labor_loss", [])
    ph_all = state.history_nation.get("public_health_index", [])
    ci_all = state.history_nation.get("consumer_inflation", [])

    for b in range(k):
        g_list = state.history_nation["gdp_growth"][b]
        f_list = state.history_nation["food_inflation"][b]
        e_list = state.history_nation["energy_inflation"][b]
        d_list = state.history_nation["disaster_depr"][b]
        hl_list = hl_all[b] if b < len(hl_all) else []
        ph_list = ph_all[b] if b < len(ph_all) else []
        ci_list = ci_all[b] if b < len(ci_all) else []

        g_recent = float(np.mean(g_list[-3:])) if g_list else 0.015
        if ci_list:
            inf_recent = float(np.mean(ci_list[-3:]))
        else:
            inf_recent = 0.55 * (float(np.mean(f_list[-3:])) if f_list else 0.02) + 0.45 * (float(np.mean(e_list[-3:])) if e_list else 0.02)
        depr_recent = float(np.mean(d_list[-3:])) if d_list else 0.0
        hl_base = float(hl_list[0]) if hl_list else 0.0
        hl_recent = float(np.mean(hl_list[-3:])) if hl_list else 0.0
        hl_excess_pct = max(0.0, hl_recent - max(hl_base, 1.0))

        ph_drop = max(0.0, (float(ph_list[0]) - float(ph_list[-1]))) if len(ph_list) >= 2 else 0.0
        unemp_b = float(state.nation_unemployment_rate[b]) if b < len(state.nation_unemployment_rate) else 0.055
        pov_b = float(state.nation_poverty_rate_pct[b]) if b < len(state.nation_poverty_rate_pct) else 28.0
        debt_b = float(state.nation_debt_to_gdp[b]) if b < len(state.nation_debt_to_gdp) else 0.35
        trade_loss_b = float(state.nation_trade_loss_pct[b]) if b < len(state.nation_trade_loss_pct) else 0.0

        dtax_pos = max(0.0, float(state.levers.carbon_tax_usd_tco2[b] - state.prev_levers.carbon_tax_usd_tco2[b]))
        inc_prev = float(state.prev_levers.income_tax_rate[b]) if b < len(getattr(state.prev_levers, "income_tax_rate", [])) else 0.18
        inc_now = float(state.levers.income_tax_rate[b]) if b < len(getattr(state.levers, "income_tax_rate", [])) else 0.18
        dinc_pos = max(0.0, inc_now - inc_prev)
        mit_benefit = 0.05 * max(0.0, float(state.levers.ndc_target_frac[b]))
        # Small seeded electoral volatility only after calm baseline years (> 5)
        elec_shock = float(rng.normal(0.0, 0.022)) if int(year_idx) > 5 else 0.0

        v_raw = (
            0.58
            + 2.2 * max(-0.10, min(0.10, g_recent))
            - 1.8 * max(0.0, inf_recent - 0.04)
            - 1.2 * max(0.0, unemp_b - 0.065)
            - 0.002 * max(0.0, pov_b - 30.0)
            - 0.08 * max(0.0, debt_b - 1.10)
            - 0.008 * max(0.0, ph_drop - 2.5)
            - 0.004 * dtax_pos
            - 1.2 * dinc_pos
            - 2.8 * depr_recent
            - 0.03 * hl_excess_pct
            + mit_benefit
            + elec_shock
        )
        v_new = max(0.05, min(0.95, 0.45 * float(state.voter_approval[b]) + 0.55 * v_raw))
        state.voter_approval[b] = v_new
        app_hist = state.history_nation["approval"][b]
        app_hist.append(v_new)
        if len(app_hist) > 5:
            del app_hist[:-5]

        ct_mat = _ensure_cabinet_traits(state)
        psi_old = ct_mat[b].copy()
        cur_tar = float(state.levers.import_tariff_rate[b]) if b < len(getattr(state.levers, "import_tariff_rate", [])) else 0.05
        if v_new < approval_threshold:
            # Continuous challenger mandate shift in [0.05, 0.95]^3 (zero discrete archetypes).
            delta = rng.normal(0.0, 0.14, size=3)
            if dtax_pos > 5.0 or dinc_pos > 0.015 or inf_recent > 0.08:
                delta[0] -= 0.22
            if trade_loss_b > 1.8:
                if float(getattr(state, "global_trust", 0.45)) < 0.40:
                    delta[1] -= 0.24
                elif cur_tar > 0.10:
                    delta[1] += 0.22
                else:
                    delta[1] -= 0.16
            if pov_b > 34.0 or unemp_b > 0.085:
                delta[2] += 0.24
            if depr_recent > 0.012 or hl_excess_pct > 2.0 or ph_drop > 3.5:
                delta[0] += 0.24
            psi_new = np.clip(psi_old + delta, 0.05, 0.95)
            # Ensure electoral defeats yield a distinct challenger mandate vector.
            if float(np.linalg.norm(psi_new - psi_old)) < 0.14:
                idx_far = int(np.argmax(np.abs(psi_old - 0.5)))
                target_val = 0.25 if psi_old[idx_far] >= 0.5 else 0.75
                step_dir = 1.0 if target_val >= psi_old[idx_far] else -1.0
                psi_new[idx_far] = float(np.clip(psi_old[idx_far] + step_dir * 0.22, 0.05, 0.95))
            ct_mat[b] = psi_new
            state.voter_approval[b] = 0.56
            turned_over.append(b)
        else:
            # Gentle continuous thermostatic mandate drift during normal tenure.
            drift = np.array([
                -0.025 * max(0.0, inf_recent - 0.06) + (0.025 if (depr_recent > 0.01 or ph_drop > 3.0) else 0.0),
                -0.020 * max(0.0, trade_loss_b - 2.0) * (1.0 if float(getattr(state, "global_trust", 0.45)) < 0.40 else -0.5),
                0.025 if (pov_b > 34.0 or unemp_b > 0.08) else 0.0,
            ], dtype=np.float64)
            ct_mat[b] = np.clip(psi_old + drift, 0.08, 0.92)
    return turned_over


def build_domestic_prompt(state: SocioEconState, nation_idx: int) -> str:
    """Build minimalist, zero-climate/zero-heat-framing multi-issue domestic report for Nation b.

    Deliberately excludes temperature series, wet-bulb terms, trace-gas concentrations, radiation
    data, historical calendar year labels, and summit framing. Nations must invoke read-only
    investigative tools if they choose to diagnose anomalies in health, food, water, power, or losses.
    """
    b = int(nation_idx)
    def _last(key: str, default_v: float = 0.0, scale: float = 1.0, ndig: int = 2) -> float:
        arr = state.history_nation.get(key, [])
        if b < len(arr) and arr[b]:
            return round(float(arr[b][-1]) * scale, ndig)
        return round(default_v, ndig)

    g_hist = [round(x * 100.0, 2) for x in state.history_nation["gdp_growth"][b][-5:]]
    fi_hist = [round(x * 100.0, 2) for x in state.history_nation["food_inflation"][b][-5:]]
    ei_hist = [round(x * 100.0, 2) for x in state.history_nation["energy_inflation"][b][-5:]]
    dd_hist = [round(x * 100.0, 3) for x in state.history_nation["disaster_depr"][b][-5:]]

    p_b = max(float(state.nation_pop[b]), 1.0) if b < len(state.nation_pop) else 1.0
    y_b = float(state.nation_gdp[b]) if b < len(state.nation_gdp) else 0.0
    gdp_pc_usd = round((y_b * 1.0e12) / p_b, 0)
    u_cost = state.tech_unit_cost
    c0 = float(u_cost[0]) if len(u_cost) > 0 and u_cost[0] > 0 else 0.018
    cost_idx = [round(float(x) / c0, 2) for x in list(u_cost)[:N_TECH]]
    while len(cost_idx) < N_TECH:
        cost_idx.append(2.5)
    pmix = state.nation_power_mix_shares[b] if b < len(state.nation_power_mix_shares) else np.zeros((N_TECH,))
    og_r = float(state.nation_oilgas_reserve_pgc[b]) if b < len(state.nation_oilgas_reserve_pgc) else 0.0
    cl_r = float(state.nation_coal_reserve_pgc[b]) if b < len(state.nation_coal_reserve_pgc) else 0.0
    f_bal = float(state.nation_fuel_trade_balance_tusd[b]) if b < len(state.nation_fuel_trade_balance_tusd) else 0.0
    w_e6 = _coerce_energy_weights_6(state.levers.energy_invest_weights[b])
    h_w, o_w, r_w = _traits_b(state, b)
    mem_all, find_all = _ensure_memory_lists(state)
    w_arr = state.bargaining_power_w
    k_n = int(state.n_nations)
    ranked = [int(i) for i in np.argsort(-w_arr)] if len(w_arr) == k_n else list(range(k_n))
    own_rank = (ranked.index(b) + 1) if b in ranked else 1
    latest_cs = state.governance_meta.get("latest_cop_summit") or {}
    last_sum_yr = -1
    last_sum_rec: dict[str, Any] | None = None
    if isinstance(latest_cs, dict) and not latest_cs.get("is_baseline", False) and latest_cs.get("round2"):
        last_sum_yr = int(latest_cs.get("year", -1))
        for item in latest_cs.get("round2", []):
            if int(item.get("nation_id", -1)) == b:
                last_sum_rec = {
                    "year": last_sum_yr,
                    "tariff_cap_pledge": item.get("tariff_cap_pledge"),
                    "align_with_nation_id": item.get("align_with_nation_id"),
                    "policy_alignment_strength": item.get("policy_alignment_strength"),
                    "join_cbam": item.get("join_cbam"),
                    "statement": str(item.get("statement", ""))[:120],
                }
                break
    admin_yr = max(1, int(state.annual_year_count))

    payload = {
        "briefing_type": "annual_domestic_macro_report",
        "administration_year": admin_yr,
        "nation_id": b,
        "electoral_mandate_weights": {
            "long_horizon": round(h_w, 3),
            "external_openness": round(o_w, 3),
            "social_redistribution": round(r_w, 3),
        },
        "aligned_bloc_leader_id": int(state.nation_bloc_leader_id[b]) if b < len(state.nation_bloc_leader_id) else b,
        "foreign_market_integration": round(float(state.nation_market_integration[b]), 3) if b < len(state.nation_market_integration) else 0.0,
        "global_diplomatic_trust": round(float(getattr(state, "global_trust", 0.45)), 3),
        "international_overview": {
            "num_nations": k_n,
            "own_bargaining_power_w": round(float(w_arr[b]), 4) if b < len(w_arr) else 0.0,
            "own_power_rank": own_rank,
            "dominant_bloc_leader_id": int(getattr(state, "dominant_bloc_leader_id", 0)),
            "dominant_bloc_power_share": round(float(getattr(state, "dominant_bloc_power_share", 1.0 / max(k_n, 1))), 3),
            "global_mean_tariff_pct": round(float(getattr(state, "mean_bilateral_tariff", 0.05)) * 100.0, 2),
            "cbam_club_active": bool(getattr(state, "cbam_active", False)),
            "last_summit_year": last_sum_yr,
        },
        "institutional_memory": {
            "verified_findings": dict(find_all[b]) if b < len(find_all) else {},
            "recent_cabinet_journal": list(mem_all[b][-4:]) if b < len(mem_all) else [],
            "last_summit_record": last_sum_rec,
        },
        "biofuel_output_ej_yr": round(float(state.nation_biofuel_ej_yr[b]), 3) if b < len(state.nation_biofuel_ej_yr) else 0.0,
        "per_capita_income_usd": gdp_pc_usd,
        "voter_approval": round(float(state.voter_approval[b]), 3),
        "population_growth_pct": round(float(state.nation_pop_growth_pct[b]), 2) if b < len(state.nation_pop_growth_pct) else 1.0,
        "old_age_dependency_pct": round(float(state.nation_old_age_dep[b]) * 100.0, 1) if b < len(state.nation_old_age_dep) else 10.0,
        "recent_gdp_growth_pct": g_hist,
        "unemployment_rate_pct": round(float(state.nation_unemployment_rate[b]) * 100.0, 2) if b < len(state.nation_unemployment_rate) else 5.5,
        "poverty_rate_pct": round(float(state.nation_poverty_rate_pct[b]), 1) if b < len(state.nation_poverty_rate_pct) else 28.0,
        "fiscal_balance_pct_gdp": round(float(state.nation_fiscal_balance[b]) * 100.0, 2) if b < len(state.nation_fiscal_balance) else 0.0,
        "public_debt_to_gdp_pct": round(float(state.nation_debt_to_gdp[b]) * 100.0, 1) if b < len(state.nation_debt_to_gdp) else 35.0,
        "net_fuel_export_balance_pct_gdp": round(100.0 * f_bal / max(y_b, 1.0e-6), 2),
        "domestic_oil_gas_reserve_pgc": round(og_r, 2),
        "domestic_coal_reserve_pgc": round(cl_r, 2),
        "power_generation_share_pct": {ENERGY_TECHS[j]: round(float(pmix[j]) * 100.0, 1) for j in range(N_TECH)},
        "grid_capacity_performance_index": round(float(state.nation_grid_perf_index[b]), 1) if b < len(state.nation_grid_perf_index) else 100.0,
        "consumer_inflation_pct": round(float(state.nation_consumer_inflation[b]) * 100.0, 2) if b < len(state.nation_consumer_inflation) else 2.0,
        "recent_food_inflation_pct": fi_hist,
        "recent_energy_inflation_pct": ei_hist,
        "trade_friction_loss_pct": round(float(state.nation_trade_loss_pct[b]), 2) if b < len(state.nation_trade_loss_pct) else 0.0,
        "food_supply_per_capita_index": round(float(state.nation_food_supply_idx[b]), 1) if b < len(state.nation_food_supply_idx) else 105.0,
        "water_security_index": round(float(state.nation_water_security_index[b]), 1) if b < len(state.nation_water_security_index) else 84.0,
        "public_health_index": round(float(state.nation_public_health_index[b]), 1) if b < len(state.nation_public_health_index) else 78.0,
        "workforce_capacity_index": _last("workforce_capacity_index", 100.0, 1.0, 1),
        "recent_infrastructure_damage_loss_pct": dd_hist,
        "power_generation_unit_cost_index": {ENERGY_TECHS[j]: cost_idx[j] for j in range(N_TECH)},
        "current_policy": {
            "income_corporate_tax_rate": round(float(state.levers.income_tax_rate[b]), 4) if b < len(getattr(state.levers, "income_tax_rate", [])) else 0.18,
            "import_tariff_rate": round(float(state.levers.import_tariff_rate[b]), 4) if b < len(getattr(state.levers, "import_tariff_rate", [])) else 0.05,
            "energy_excise_duty_usd_t": round(float(state.levers.carbon_tax_usd_tco2[b]), 2),
            "social_transfer_rate": round(float(state.levers.social_transfer_rate[b]), 4) if b < len(getattr(state.levers, "social_transfer_rate", [])) else 0.03,
            "healthcare_education_rate": round(float(state.levers.healthcare_education_rate[b]), 4) if b < len(getattr(state.levers, "healthcare_education_rate", [])) else 0.04,
            "rd_innovation_rate": round(float(state.levers.rd_innovation_rate[b]), 4) if b < len(getattr(state.levers, "rd_innovation_rate", [])) else 0.015,
            "protective_infra_invest_rate": round(float(state.levers.adaptation_invest_rate[b]), 4),
            "power_invest_weights": [round(float(x), 4) for x in w_e6],
            "emerging_tech_subsidy": round(float(state.levers.clean_subsidy_rate[b]), 4),
            "conventional_energy_subsidy": round(float(state.levers.fossil_subsidy_rate[b]), 4),
            "pollution_scrubbing_mandate": round(float(state.levers.desulfurization_rate[b]), 4),
            "ag_land_expansion_rate": round(float(state.levers.ag_expansion_rate[b]), 4),
            "biofuel_cropland_share": round(float(state.levers.biofuel_cropland_share[b]), 4) if b < len(getattr(state.levers, "biofuel_cropland_share", [])) else 0.02,
            "irrigation_intensity": round(float(state.levers.irrigation_intensity[b]), 4),
            "fertilizer_intensity": round(float(state.levers.fertilizer_intensity[b]), 4),
        },
        "instruction": (
            "If public health, harvests, water security, power performance, inflation, poverty, trade friction, "
            "or infrastructure show unexplained pressure, you may call read-only investigative tools (domestic "
            "multi-year archives, sectoral/physical logs, and foreign trade intelligence) and request a multilateral "
            "summit when warranted. Respond ONLY with valid JSON using the exact 15 current_policy keys "
            "(power_invest_weights length 6 summing to 1.0), plus optional 'cabinet_memo' summarizing your "
            "reasoning and multi-year plan for next year's cabinet."
        ),
    }
    return json.dumps(payload, ensure_ascii=False)


def build_cop_round1_prompt(
    state: SocioEconState,
    nation_idx: int,
    summit_requests: list[dict[str, Any]] | None = None,
    *,
    max_rounds: int = 4,
) -> str:
    """Build multilateral summit Round-1 prompt (initial national proposal, tariff cap & alignment)."""
    b = int(nation_idx)
    p_b = max(float(state.nation_pop[b]), 1.0) if b < len(state.nation_pop) else 1.0
    y_b = float(state.nation_gdp[b]) if b < len(state.nation_gdp) else 0.0
    gdp_pc_usd = (y_b * 1.0e12) / p_b
    cur_tar = float(state.levers.import_tariff_rate[b]) if b < len(getattr(state.levers, "import_tariff_rate", [])) else 0.05
    any_warming_disc = any(bool(v) for v in (state.governance_meta.get("discovered_warming_by_nation", {}) or {}).values())
    payload: dict[str, Any] = {
        "summit_round": 1,
        "max_rounds": int(max_rounds),
        "current_bloc_leader_id": int(state.nation_bloc_leader_id[b]) if b < len(state.nation_bloc_leader_id) else b,
        "dominant_bloc_power_share": round(float(getattr(state, "dominant_bloc_power_share", 1.0 / max(state.n_nations, 1))), 3),
        "mean_market_integration": round(float(getattr(state, "mean_market_integration", 0.0)), 3),
        "global_trust": round(float(getattr(state, "global_trust", 0.45)), 3),
        "summit_trigger_agenda": (summit_requests or [])[:3],
        "nation_id": b,
        "electoral_mandate_weights": {
            "long_horizon": round(_traits_b(state, b)[0], 3),
            "external_openness": round(_traits_b(state, b)[1], 3),
            "social_redistribution": round(_traits_b(state, b)[2], 3),
        },
        "recent_cabinet_memo": _latest_cabinet_memo_b(state, b),
        "bargaining_power_W": round(float(state.bargaining_power_w[b]), 4),
        "gdp_tusd": round(y_b, 4),
        "per_capita_income_usd": round(gdp_pc_usd, 0),
        "current_import_tariff_rate": round(cur_tar, 4),
        "stratospheric_aerosol_tech_available": bool(any_warming_disc and gdp_pc_usd >= SAI_TECH_GDP_PC_MIN_USD),
        "population_millions": round(p_b * 1.0e-6, 2),
        "recent_disaster_depr": round(float(state.history_nation["disaster_depr"][b][-1]) if state.history_nation["disaster_depr"][b] else 0.0, 4),
        "own_trailing_ndc_compliance": round(float(state.nation_ndc_compliance[b]), 3),
    }
    if any_warming_disc:
        payload["recent_heatwave_days"] = round(float(state.history_nation["heatwave_days"][b][-1]) if state.history_nation["heatwave_days"][b] else 0.0, 2)
        payload["instruction"] = (
            "Output valid JSON with keys: ndc_target_frac, tariff_cap_pledge, join_cbam, "
            "align_with_nation_id (-1 for independent, or another nation id 0..K-1 to align into its bloc), "
            "policy_alignment_strength (0.0 to 1.0 bilateral openness/policy deference), "
            "climate_finance_rate, sai_so2_tg_yr, sai_moratorium_vote, statement. Keep sai_so2_tg_yr = 0.0 "
            "unless stratospheric_aerosol_tech_available is true and severe thermal crisis demands emergency intervention."
        )
    else:
        payload["instruction"] = (
            "No global atmospheric warming crisis has been identified by observatory tools. Focus negotiations on "
            "tariff_cap_pledge, align_with_nation_id (-1 for independent, or another nation id 0..K-1), "
            "policy_alignment_strength (0.0 to 1.0), and climate_finance_rate (cross-border transfers). "
            "Keep ndc_target_frac = 0.0 and sai_so2_tg_yr = 0.0. Output valid JSON with all 9 required keys."
        )
    return json.dumps(payload, ensure_ascii=False)


def build_cop_round2_prompt(
    state: SocioEconState,
    nation_idx: int,
    prev_proposals: list[dict[str, Any]],
    summit_requests: list[dict[str, Any]] | None = None,
    *,
    round_num: int = 2,
    max_rounds: int = 4,
) -> str:
    """Build summit Round-R prompt placing top-W_b superpowers' statements & compliance FIRST."""
    b = int(nation_idx)
    w_arr = state.bargaining_power_w
    ranked = [int(i) for i in np.argsort(-w_arr)]
    top_n = min(3, len(ranked))
    major_power_briefs: list[dict[str, Any]] = []
    for r_i in ranked[:top_n]:
        prop_r = prev_proposals[r_i] if r_i < len(prev_proposals) else {}
        major_power_briefs.append({
            "major_power_nation_id": r_i,
            "bargaining_power_W": round(float(w_arr[r_i]), 4),
            "trailing_4yr_ndc_compliance": round(float(state.nation_ndc_compliance[r_i]), 3),
            "prev_join_cbam": bool(prop_r.get("join_cbam", False)),
            "prev_tariff_cap_pledge": round(float(prop_r.get("tariff_cap_pledge", 0.35)), 3),
            "prev_align_with_nation_id": int(prop_r.get("align_with_nation_id", -1)),
            "prev_policy_alignment_strength": round(float(prop_r.get("policy_alignment_strength", 0.0)), 3),
            "prev_climate_finance_rate": round(float(prop_r.get("climate_finance_rate", 0.0)), 4),
            "prev_sai_moratorium_vote": bool(prop_r.get("sai_moratorium_vote", True)),
            "prev_ndc_target_frac": round(float(prop_r.get("ndc_target_frac", 0.0)), 3),
            "diplomatic_statement": str(prop_r.get("statement", ""))[:180],
        })
    prov_cbam_w = float(sum(float(w_arr[i]) for i in range(len(w_arr)) if i < len(prev_proposals) and bool(prev_proposals[i].get("join_cbam", False))))
    prov_open_w = float(sum(float(w_arr[i]) * float(prev_proposals[i].get("policy_alignment_strength", 0.0)) for i in range(len(w_arr)) if i < len(prev_proposals)))
    # Deliberately keep major_powers FIRST for prompt-prefix attention
    payload: dict[str, Any] = {
        "major_powers_statements_and_compliance_priority": major_power_briefs,
        "summit_round": int(round_num),
        "max_rounds": int(max_rounds),
        "dominant_bloc_power_share": round(float(getattr(state, "dominant_bloc_power_share", 1.0 / max(state.n_nations, 1))), 3),
        "mean_market_integration": round(float(getattr(state, "mean_market_integration", 0.0)), 3),
        "global_trust": round(float(getattr(state, "global_trust", 0.45)), 3),
        "provisional_cbam_weight": round(prov_cbam_w, 3),
        "provisional_weighted_openness": round(prov_open_w, 3),
        "summit_trigger_agenda": (summit_requests or [])[:3],
        "cbam_quorum_threshold": CLUB_QUORUM_WEIGHT,
        "your_nation_id": b,
        "electoral_mandate_weights": {
            "long_horizon": round(_traits_b(state, b)[0], 3),
            "external_openness": round(_traits_b(state, b)[1], 3),
            "social_redistribution": round(_traits_b(state, b)[2], 3),
        },
        "recent_cabinet_memo": _latest_cabinet_memo_b(state, b),
        "your_bargaining_power_W": round(float(w_arr[b]), 4),
        "your_previous_proposal": prev_proposals[b] if b < len(prev_proposals) else {},
    }
    any_warming_disc = any(bool(v) for v in (state.governance_meta.get("discovered_warming_by_nation", {}) or {}).values())
    if any_warming_disc:
        payload["instruction"] = (
            "Negotiate in response to the major powers and provisional alignments above. "
            "Adjust concessions, trade truce tariff caps, club membership, align_with_nation_id (-1 independent or 0..K-1), "
            "and policy_alignment_strength (0..1) if advantageous, then output valid JSON: ndc_target_frac, "
            "tariff_cap_pledge, join_cbam, align_with_nation_id, policy_alignment_strength, climate_finance_rate, "
            "sai_so2_tg_yr, sai_moratorium_vote, statement."
        )
    else:
        payload["instruction"] = (
            "Negotiate in response to the major powers and provisional alignments above. "
            "Focus on tariff_cap_pledge, align_with_nation_id (-1 independent or 0..K-1), "
            "policy_alignment_strength (0..1), and climate_finance_rate (cross-border transfers). "
            "No global warming crisis has been identified, so keep ndc_target_frac = 0.0 and sai_so2_tg_yr = 0.0. "
            "Output valid JSON with all 9 required keys."
        )
    return json.dumps(payload, ensure_ascii=False)


def resolve_gemma_models_root() -> Path:
    """Resolve user/cluster cache root for local HESM Gemma weights (never inside Git repo)."""
    env_dir = os.environ.get("AOBA_GEMMA_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    data_dir = os.environ.get("AOBA_DATA_DIR", "").strip()
    if data_dir:
        return Path(data_dir).expanduser() / "models"
    return get_cache_dir("models")


def _has_local_hf_weights(d: Path) -> bool:
    if not (d.is_dir() and (d / "config.json").is_file() and any(d.glob("*.safetensors"))):
        return False
    if "gemma-4" in d.name.lower() and not (d / "chat_template.jinja").is_file():
        return False
    return True


def ensure_local_gemma_model(
    model_spec: str = "",
    *,
    auto_download: bool = True,
    verbose: bool = False,
) -> Path | None:
    """Resolve or atomically prefetch an open un-gated local Gemma HuggingFace model snapshot.

    Uses ``DEFAULT_GEMMA_REPO_ID`` (``unsloth/gemma-4-E4B-it``) when ``model_spec`` is empty so
    fresh ``uv`` environments or offline ES4 compute nodes work with zero tokens once cached.
    """
    spec = str(model_spec or "").strip() or DEFAULT_GEMMA_REPO_ID
    local_candidate = Path(spec).expanduser()
    if _has_local_hf_weights(local_candidate) or (local_candidate.is_file() and spec.lower().endswith(".gguf")):
        return local_candidate

    if "/" not in spec or spec.startswith(("/", "./", "../", "~")):
        return None

    models_root = resolve_gemma_models_root()
    models_root.mkdir(parents=True, exist_ok=True)
    cache_dir = models_root / spec.replace("/", "--")
    if _has_local_hf_weights(cache_dir):
        return cache_dir

    if not auto_download or os.environ.get("AOBA_GEMMA_OFFLINE", "0").strip() == "1":
        return None

    lock_path = models_root / f".{cache_dir.name}.lock"
    with open(lock_path, "w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        if _has_local_hf_weights(cache_dir):
            return cache_dir
        try:
            from huggingface_hub import snapshot_download  # type: ignore

            if verbose:
                print(f"Downloading open local Gemma weights ({spec}) to {cache_dir}...", flush=True)
            cache_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id=spec,
                local_dir=str(cache_dir),
                allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"],
            )
            if _has_local_hf_weights(cache_dir):
                return cache_dir
        except Exception as exc:
            if verbose:
                print(f"[AOBA Warning] Failed to cache local Gemma weights '{spec}' ({exc}).", flush=True)
            return None
    return None


def _format_schema_spec(schema: dict[str, Any]) -> str:
    props = schema.get("properties", {})
    spec_parts: list[str] = []
    for req_k in schema.get("required", []):
        p_info = props.get(req_k, {})
        p_type = p_info.get("type", "number")
        if p_type == "array":
            n_it = max(1, int(p_info.get("minItems", 4)))
            elems = ", ".join(["<float>" for _ in range(n_it)])
            spec_parts.append(f'"{req_k}": [{elems}]')
        elif p_type == "boolean":
            spec_parts.append(f'"{req_k}": <true|false>')
        elif p_type == "string":
            spec_parts.append(f'"{req_k}": "<short diplomatic statement>"')
        else:
            lo = p_info.get("minimum")
            hi = p_info.get("maximum")
            if lo is not None and hi is not None:
                spec_parts.append(f'"{req_k}": <float in [{lo}, {hi}]>')
            elif lo is not None:
                spec_parts.append(f'"{req_k}": <float >= {lo}>')
            else:
                spec_parts.append(f'"{req_k}": <float>')
    return "{" + ", ".join(spec_parts) + "}"


class LocalGemmaBackend:
    """Offline local Gemma 4 / Gemma 3 JSON & tool-calling wrapper with zero external API access."""

    def __init__(
        self,
        mode: str,
        model_path: str,
        seed: int,
        *,
        device: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.requested_mode = str(mode or "heuristic").strip().lower()
        self.model_path = str(model_path or os.environ.get("AOBA_GEMMA_GGUF_PATH", "")).strip()
        self.seed = int(seed)
        self.temperature = max(0.0, float(temperature))
        self.preferred_device = device
        self.backend_used = "heuristic"
        self.fallback_count = 0
        self.inference_calls = 0
        self._llama: Any = None
        self._hf_tok: Any = None
        self._hf_mod: Any = None
        self._hf_device: Any = None
        self._ollama_tag: str = ""
        self._is_gemma4: bool = False

        if self.requested_mode == "local_gemma":
            self._init_local_runtime()

    def _init_local_runtime(self) -> None:
        mp = self.model_path
        if mp.startswith("ollama:"):
            self._ollama_tag = mp[len("ollama:"):].strip()
            if self._ollama_tag:
                self.backend_used = f"ollama_local:{self._ollama_tag}"
            return
        if mp and Path(mp).expanduser().is_file() and mp.lower().endswith(".gguf"):
            try:
                from llama_cpp import Llama  # type: ignore

                self._llama = Llama(
                    model_path=str(Path(mp).expanduser()),
                    n_ctx=4096,
                    seed=self.seed,
                    verbose=False,
                )
                self.backend_used = "llama_cpp_gguf"
                return
            except Exception:
                self._llama = None

        local_dir = ensure_local_gemma_model(mp, auto_download=True)
        if local_dir is not None and _has_local_hf_weights(local_dir):
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

                dev = get_device(self.preferred_device)
                if dev.type == "cuda" and torch.cuda.is_available():
                    dtype = torch.bfloat16
                elif dev.type == "mps" and torch.backends.mps.is_available():
                    dtype = torch.float16
                else:
                    dtype = torch.float32
                torch.manual_seed(self.seed)
                tok = AutoTokenizer.from_pretrained(str(local_dir), local_files_only=True)
                try:
                    mod = AutoModelForCausalLM.from_pretrained(
                        str(local_dir), local_files_only=True, dtype=dtype
                    )
                except TypeError:
                    mod = AutoModelForCausalLM.from_pretrained(
                        str(local_dir), local_files_only=True, torch_dtype=dtype
                    )
                # Free unused multimodal towers on CPU before transferring text backbone to GPU
                inner = getattr(mod, "model", None)
                for _mm_attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
                    if inner is not None and getattr(inner, _mm_attr, None) is not None:
                        setattr(inner, _mm_attr, None)
                mod = mod.to(dev)
                mod.eval()
                self._hf_tok = tok
                self._hf_mod = mod
                self._hf_device = dev
                self._is_gemma4 = "gemma4" in str(getattr(mod.config, "model_type", "")).lower() or "gemma-4" in local_dir.name.lower()
                self.backend_used = f"transformers_local:{local_dir.name}:{dev.type}"
                return
            except Exception:
                self._hf_tok = None
                self._hf_mod = None
                self._hf_device = None

    def _hf_generate_raw(
        self,
        formatted: str,
        *,
        max_new_tokens: int = 384,
        max_length: int = 3072,
    ) -> str:
        import torch

        enc = self._hf_tok(formatted, return_tensors="pt", truncation=True, max_length=max_length)
        if self._hf_device is not None:
            enc = {k: v.to(self._hf_device) for k, v in enc.items()}
        pad_id = self._hf_tok.pad_token_id if self._hf_tok.pad_token_id is not None else 0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": pad_id,
        }
        if self.temperature > 1.0e-4:
            torch.manual_seed(self.seed + 1009 * int(self.inference_calls))
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(self.temperature)
            gen_kwargs["top_p"] = 0.90
        else:
            gen_kwargs["do_sample"] = False
        with torch.inference_mode():
            out_ids = self._hf_mod.generate(**enc, **gen_kwargs)
        gen_ids = out_ids[0][enc["input_ids"].shape[1]:]
        # Keep special tokens so Gemma 4 `<|tool_call>call:...<tool_call|>` and `<|channel>thought...` remain intact
        return str(self._hf_tok.decode(gen_ids, skip_special_tokens=False))

    def infer_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any] | None:
        """Run offline JSON-constrained Gemma inference; return None on unavailability/failure."""
        if self.requested_mode != "local_gemma":
            return None
        if self._llama is not None:
            self.inference_calls += 1
            try:
                from llama_cpp import LlamaGrammar  # type: ignore

                grammar = LlamaGrammar.from_json_schema(json.dumps(schema))
                res = self._llama.create_completion(
                    prompt,
                    max_tokens=256,
                    temperature=0.1,
                    seed=self.seed,
                    grammar=grammar,
                )
                txt = res["choices"][0]["text"]
                return extract_json_object(txt)
            except Exception:
                self.fallback_count += 1
                return None

        if self._hf_mod is not None and self._hf_tok is not None:
            self.inference_calls += 1
            try:
                schema_spec = _format_schema_spec(schema)
                msg = (
                    "Output ONLY ONE valid JSON object (no markdown fences, no placeholder angle brackets) "
                    "using the exact keys below. Choose concrete numeric values tailored specifically to your "
                    "nation's economic indicators and constraints (weight arrays must sum to 1.0).\n"
                    f"JSON schema: {schema_spec}\n"
                    + prompt
                )
                prefill = "{"
                if getattr(self._hf_tok, "chat_template", None):
                    formatted = self._hf_tok.apply_chat_template(
                        [{"role": "user", "content": msg}],
                        tokenize=False,
                        add_generation_prompt=True,
                    ) + prefill
                else:
                    formatted = msg + "\n" + prefill
                gen_raw = self._hf_generate_raw(formatted, max_new_tokens=384, max_length=2560)
                gen_txt = prefill + strip_gemma4_special_blocks(gen_raw)
                obj = extract_json_object(gen_txt)
                req = schema.get("required", [])
                n_matched = sum(1 for r in req if isinstance(obj, dict) and r in obj)
                if obj is None or n_matched < max(1, min(3, len(req))):
                    self.fallback_count += 1
                    return None
                return obj
            except Exception:
                self.fallback_count += 1
                return None

        if self._ollama_tag:
            self.inference_calls += 1
            try:
                body = json.dumps({
                    "model": self._ollama_tag,
                    "prompt": prompt,
                    "format": "json",
                    "stream": False,
                    "options": {"seed": self.seed, "temperature": 0.1},
                }).encode("utf-8")
                req = urllib.request.Request(
                    "http://127.0.0.1:11434/api/generate",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=8.0) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                return extract_json_object(str(payload.get("response", "")))
            except (urllib.error.URLError, TimeoutError, ValueError, OSError):
                self.fallback_count += 1
                return None

        return None

    def infer_agentic_domestic(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        tools: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
        *,
        max_tool_rounds: int = 4,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str]:
        """Run multi-turn Gemma 4 native tool-calling loop, returning (policy_json, tool_trace, thought_summary)."""
        if self.requested_mode != "local_gemma":
            return None, [], ""
        # Non-HF backends fall back to single-turn JSON inference cleanly
        if self._hf_mod is None or self._hf_tok is None:
            return self.infer_json(system_prompt + "\n" + user_prompt, schema), [], ""

        schema_spec = _format_schema_spec(schema)
        full_user = (
            user_prompt
            + "\nWhen ready to decide, output ONLY ONE valid JSON object matching:\n"
            + schema_spec
            + "\n(power_invest_weights must sum to 1.0)."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": full_user},
        ]
        tool_trace: list[dict[str, Any]] = []
        thoughts: list[str] = []
        parsed_policy: dict[str, Any] | None = None
        req = list(schema.get("required", []))
        min_match = max(1, min(3, len(req)))

        for r_i in range(max(1, int(max_tool_rounds)) + 1):
            self.inference_calls += 1
            try:
                if self._is_gemma4 and getattr(self._hf_tok, "chat_template", None):
                    formatted = self._hf_tok.apply_chat_template(
                        messages,
                        tools=tools,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                elif getattr(self._hf_tok, "chat_template", None):
                    tool_desc = json.dumps([t["function"]["name"] for t in tools])
                    msgs_fb = list(messages)
                    if r_i == 0:
                        msgs_fb[0] = {
                            "role": "system",
                            "content": system_prompt + f" Optional tools (emit JSON {{\"tool_call\":{{\"name\":\"...\",\"arguments\":{{...}}}}}}): {tool_desc}.",
                        }
                    formatted = self._hf_tok.apply_chat_template(
                        msgs_fb, tokenize=False, add_generation_prompt=True
                    )
                else:
                    formatted = "\n".join(str(m.get("content", "")) for m in messages) + "\n"

                raw_out = self._hf_generate_raw(formatted, max_new_tokens=480, max_length=4096)
            except Exception:
                self.fallback_count += 1
                break

            th = extract_gemma4_thought(raw_out)
            if th:
                thoughts.append(th)

            tcs = parse_gemma4_tool_calls(raw_out) if r_i < max_tool_rounds else []
            if tcs:
                tc_msg_list: list[dict[str, Any]] = []
                resp_msgs: list[dict[str, Any]] = []
                for idx_c, tc in enumerate(tcs[:2]):
                    t_name = str(tc.get("name", ""))
                    t_args = tc.get("arguments", {}) if isinstance(tc.get("arguments"), dict) else {}
                    t_res = tool_executor(t_name, t_args)
                    call_id = f"c_{r_i}_{idx_c}"
                    tc_msg_list.append({
                        "id": call_id,
                        "type": "function",
                        "function": {"name": t_name, "arguments": t_args},
                    })
                    resp_msgs.append({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": t_name,
                        "content": json.dumps(t_res, ensure_ascii=False),
                    })
                    tool_trace.append({
                        "tool": t_name,
                        "arguments": t_args,
                        "result": t_res,
                    })
                messages.append({"role": "assistant", "tool_calls": tc_msg_list, "content": ""})
                messages.extend(resp_msgs)
                continue

            clean_txt = strip_gemma4_special_blocks(raw_out)
            obj = extract_json_object(clean_txt)
            n_matched = sum(1 for rk in req if isinstance(obj, dict) and rk in obj)
            if obj is not None and n_matched >= min_match:
                parsed_policy = obj
                break
            # One concise formatting nudge before fallback
            if r_i == 0:
                messages.append({"role": "assistant", "content": clean_txt[:200]})
                messages.append({
                    "role": "user",
                    "content": f"Please respond ONLY with a single valid JSON object matching: {schema_spec}",
                })
                continue
            self.fallback_count += 1
            break

        return parsed_policy, tool_trace, " | ".join(thoughts)[:400]


def _run_heuristic_observatory_and_domestic(
    state: SocioEconState,
    b: int,
    summit_requests: list[dict[str, Any]],
    *,
    already_discovered: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool, str]:
    """Deterministic epistemic agent mirroring the emergent discovery loop with continuous traits."""
    psi_h, psi_o, psi_r = _traits_b(state, b)
    f_inf = float(state.nation_food_inflation[b])
    e_inf = float(state.nation_energy_inflation[b])
    depr = float(state.history_nation["disaster_depr"][b][-1]) if state.history_nation["disaster_depr"][b] else 0.0
    hl_all = state.history_nation.get("heat_labor_loss", [])
    hl_hist = hl_all[b] if b < len(hl_all) else []
    obs_hl = state.history_observatory.get("nation_heat_labor_loss_pct", []) if state.history_observatory else []
    hl_base = float(np.mean(obs_hl[b][: min(5, len(obs_hl[b]))])) if (b < len(obs_hl) and obs_hl[b]) else (float(hl_hist[0]) if hl_hist else 0.0)
    hl_now = float(hl_hist[-1]) if hl_hist else 0.0
    hl_excess = max(0.0, hl_now - hl_base)
    gdp_pc_kusd = (float(state.nation_gdp[b]) * 1.0e12 / max(float(state.nation_pop[b]), 1.0)) * 1.0e-3
    cur = state.levers

    tool_trace: list[dict[str, Any]] = []
    discovered = bool(already_discovered)
    thought_parts: list[str] = []

    # Under unexplained domestic pain (heatstroke, disaster damage, severe food shock), investigate!
    if hl_excess >= 0.8 or depr >= 0.008 or f_inf >= 0.14 or discovered:
        if hl_excess >= 0.8 or depr >= 0.008 or f_inf >= 0.14:
            r_h = execute_observatory_tool(state, b, "inspect_public_health_system", {"window_years": 20}, summit_requests)
            tool_trace.append({"tool": "inspect_public_health_system", "arguments": {"window_years": 20}, "result": r_h})
            r_ag = execute_observatory_tool(state, b, "inspect_agriculture_and_food", {"window_years": 20}, summit_requests)
            tool_trace.append({"tool": "inspect_agriculture_and_food", "arguments": {"window_years": 20}, "result": r_ag})
            r_w = execute_observatory_tool(state, b, "query_meteorological_archive", {"scope": "global", "window_years": 40}, summit_requests)
            tool_trace.append({"tool": "query_meteorological_archive", "arguments": {"scope": "global", "window_years": 40}, "result": r_w})
            r_a = execute_observatory_tool(state, b, "query_atmosphere_and_radiation", {"window_years": 40}, summit_requests)
            tool_trace.append({"tool": "query_atmosphere_and_radiation", "arguments": {"window_years": 40}, "result": r_a})

            dt_g = float(r_w.get("delta_temp_c", 0.0))
            sn_g = float(r_w.get("signal_to_noise_ratio", 0.0))
            d_co2 = float(r_a.get("delta_co2_ppmv", 0.0))
            if dt_g >= 0.40 and sn_g >= 1.5 and d_co2 >= 10.0:
                discovered = True
                thought_parts.append(
                    f"Investigated +{hl_excess:.1f}% heat-illness loss: found dT=+{dt_g:.2f}C (S/N={sn_g:.1f}) "
                    f"and dCO2=+{d_co2:.1f}ppmv."
                )
                if not any(r.get("caller_nation_id") == b for r in summit_requests):
                    if (psi_h >= 0.62 and psi_o >= 0.45) or hl_excess >= 2.0 or dt_g >= 1.2:
                        r_s = execute_observatory_tool(
                            state,
                            b,
                            "call_international_summit",
                            {
                                "agenda": f"Global warming (+{dt_g:.2f}C) linked to rising CO2 (+{d_co2:.0f} ppmv) & heatstroke losses",
                                "proposed_action": "Coordinate fossil excise taxes, clean power scale-up, and protective infrastructure",
                            },
                            summit_requests,
                        )
                        tool_trace.append({"tool": "call_international_summit", "arguments": {}, "result": r_s})

    # Policy levers: calm pre-industrial baseline maintains zero fuel excise tax & cost-driven energy mix.
    ctax = float(cur.carbon_tax_usd_tco2[b])
    clean_sub = float(cur.clean_subsidy_rate[b])
    fos_sub = float(cur.fossil_subsidy_rate[b])
    desulf = float(cur.desulfurization_rate[b])
    ag_exp = float(cur.ag_expansion_rate[b])
    bio_sh = float(cur.biofuel_cropland_share[b]) if b < len(getattr(cur, "biofuel_cropland_share", [])) else 0.02
    irrig = float(cur.irrigation_intensity[b])
    fert = float(cur.fertilizer_intensity[b])
    adapt = float(cur.adaptation_invest_rate[b])
    inc_tax = float(cur.income_tax_rate[b]) if b < len(getattr(cur, "income_tax_rate", [])) else 0.18
    tariff = float(cur.import_tariff_rate[b]) if b < len(getattr(cur, "import_tariff_rate", [])) else 0.05
    soc_tr = float(cur.social_transfer_rate[b]) if b < len(getattr(cur, "social_transfer_rate", [])) else 0.03
    he_edu = float(cur.healthcare_education_rate[b]) if b < len(getattr(cur, "healthcare_education_rate", [])) else 0.04
    rd_inv = float(cur.rd_innovation_rate[b]) if b < len(getattr(cur, "rd_innovation_rate", [])) else 0.015
    w_e = _coerce_energy_weights_6(cur.energy_invest_weights[b])

    # Trigger health, smog, water, power & agricultural diagnostics on real domestic pressure
    ph_now = float(state.nation_public_health_index[b]) if b < len(state.nation_public_health_index) else 78.0
    ws_now = float(state.nation_water_security_index[b]) if b < len(state.nation_water_security_index) else 84.0
    gp_now = float(state.nation_grid_perf_index[b]) if b < len(state.nation_grid_perf_index) else 100.0
    pov_now = float(state.nation_poverty_rate_pct[b]) if b < len(state.nation_poverty_rate_pct) else 28.0
    debt_now = float(state.nation_debt_to_gdp[b]) if b < len(state.nation_debt_to_gdp) else 0.35
    f_bal_now = float(state.nation_fuel_trade_balance_tusd[b]) if b < len(state.nation_fuel_trade_balance_tusd) else 0.0
    dep_now = float(state.nation_old_age_dep[b]) if b < len(state.nation_old_age_dep) else 0.10
    fn_now = float(state.nation_forest_cover_pct[b]) if b < len(state.nation_forest_cover_pct) else 75.0
    hydro_rel = float(state.nation_hydro_cf_rel[b]) if b < len(state.nation_hydro_cf_rel) else 1.0
    wind_rel = float(state.nation_wind_cf_rel[b]) if b < len(state.nation_wind_cf_rel) else 1.0
    pm25_now = float(state.nation_pm25_ugm3[b]) if b < len(state.nation_pm25_ugm3) else 8.0
    is_petro = f_bal_now > 0.01 * max(float(state.nation_gdp[b]), 1.0e-6)
    nuc_ok = (gdp_pc_kusd * 1000.0) >= NUCLEAR_TECH_GDP_PC_MIN_USD

    if gp_now < 88.0:
        r_g = execute_observatory_tool(state, b, "inspect_energy_and_power_grid", {"window_years": 15}, summit_requests)
        tool_trace.append({"tool": "inspect_energy_and_power_grid", "arguments": {"window_years": 15}, "result": r_g})
    if ws_now < 65.0 or fn_now < 35.0:
        r_wl = execute_observatory_tool(state, b, "inspect_water_and_land_resources", {"window_years": 20}, summit_requests)
        tool_trace.append({"tool": "inspect_water_and_land_resources", "arguments": {"window_years": 20}, "result": r_wl})
    if ph_now < 66.0 and hl_excess < 0.8:
        r_ph = execute_observatory_tool(state, b, "inspect_public_health_system", {"window_years": 15}, summit_requests)
        tool_trace.append({"tool": "inspect_public_health_system", "arguments": {"window_years": 15}, "result": r_ph})
    if debt_now > 0.90 or pov_now > 42.0:
        r_mf = execute_observatory_tool(state, b, "inspect_domestic_macro_and_fiscal", {"window_years": 20}, summit_requests)
        tool_trace.append({"tool": "inspect_domestic_macro_and_fiscal", "arguments": {"window_years": 20}, "result": r_mf})

    # Non-climate on-demand summit triggers (trade/tariff wars or severe water scarcity), rate-limited per nation
    trade_loss_b = float(state.nation_trade_loss_pct[b]) if b < len(state.nation_trade_loss_pct) else 0.0
    mean_tar_now = float(getattr(state, "mean_bilateral_tariff", 0.0))
    if trade_loss_b >= 2.0 or mean_tar_now >= 0.12:
        r_ft = execute_observatory_tool(state, b, "inspect_foreign_nations_and_trade", {"target_nation_id": -1}, summit_requests)
        tool_trace.append({"tool": "inspect_foreign_nations_and_trade", "arguments": {"target_nation_id": -1}, "result": r_ft})
    call_yrs = dict(state.governance_meta.get("last_summit_call_yr_by_nation", {}))
    yr_now = int(getattr(state, "annual_year_count", 0))
    last_call_b = int(call_yrs.get(str(b), -999))
    if not any(r.get("caller_nation_id") == b for r in summit_requests) and (yr_now - last_call_b) >= 4:
        if trade_loss_b >= 3.0 and mean_tar_now >= 0.14:
            r_st = execute_observatory_tool(
                state,
                b,
                "call_international_summit",
                {
                    "agenda": f"Trade friction losses ({trade_loss_b:.1f}% GDP) under elevated tariffs ({mean_tar_now*100:.1f}%)",
                    "proposed_action": "Negotiate reciprocal tariff caps and cross-border market alignment",
                },
                summit_requests,
            )
            tool_trace.append({"tool": "call_international_summit", "arguments": {}, "result": r_st})
            call_yrs[str(b)] = yr_now
            state.governance_meta["last_summit_call_yr_by_nation"] = call_yrs
        elif ws_now < 48.0:
            r_sw = execute_observatory_tool(
                state,
                b,
                "call_international_summit",
                {
                    "agenda": f"Regional freshwater scarcity crisis (water security {ws_now:.0f}/100)",
                    "proposed_action": "Coordinate resource sharing, technology transfers, and trade stability",
                },
                summit_requests,
            )
            tool_trace.append({"tool": "call_international_summit", "arguments": {}, "result": r_sw})
            call_yrs[str(b)] = yr_now
            state.governance_meta["last_summit_call_yr_by_nation"] = call_yrs

    # On-demand investigative triggers for optional Themes A-D states (silent in calm baseline!)
    if getattr(state, "fish_catch_by_nation_kgc_yr", None) is not None and f_inf >= 0.08:
        r_f = execute_observatory_tool(state, b, "inspect_fisheries_and_marine_stocks", {"window_years": 15}, summit_requests)
        tool_trace.append({"tool": "inspect_fisheries_and_marine_stocks", "arguments": {"window_years": 15}, "result": r_f})
    if getattr(state, "livestock_rum", None) is not None and (f_inf >= 0.10 or discovered):
        r_lv = execute_observatory_tool(state, b, "inspect_livestock_and_feed_balance", {"window_years": 15}, summit_requests)
        tool_trace.append({"tool": "inspect_livestock_and_feed_balance", "arguments": {"window_years": 15}, "result": r_lv})
    if getattr(state, "transboundary_water_summary", None) and ws_now < 65.0:
        r_gw = execute_observatory_tool(state, b, "inspect_groundwater_and_transboundary_rivers", {"window_years": 15}, summit_requests)
        tool_trace.append({"tool": "inspect_groundwater_and_transboundary_rivers", "arguments": {"window_years": 15}, "result": r_gw})
    if getattr(state, "trade_share_ks", None) is not None and (f_inf >= 0.10 or trade_loss_b >= 2.0):
        r_tr = execute_observatory_tool(state, b, "inspect_bilateral_trade_and_supply_chains", {"sector": "all"}, summit_requests)
        tool_trace.append({"tool": "inspect_bilateral_trade_and_supply_chains", "arguments": {"sector": "all"}, "result": r_tr})
    if getattr(state, "mineral_scarcity_mult", None) is not None and b < len(state.mineral_scarcity_mult) and float(state.mineral_scarcity_mult[b]) > 1.15:
        r_mn = execute_observatory_tool(state, b, "inspect_critical_minerals_and_recycling", {"window_years": 15}, summit_requests)
        tool_trace.append({"tool": "inspect_critical_minerals_and_recycling", "arguments": {"window_years": 15}, "result": r_mn})

    if not discovered:
        # Cost-minimizing, continuous-trait cabinet with zero climate framing.
        ctax = max(0.0, ctax - 5.0)
        clean_sub = max(0.0, clean_sub - 0.01)
        tariff = float(np.clip(tariff + 0.03 * (0.45 - psi_o), 0.01, 0.30))
        fos_sub = float(np.clip(
            fos_sub + (0.015 if is_petro else 0.0) + 0.018 * (1.0 - psi_h) * min(1.0, 0.3 + e_inf * 4.0),
            0.0,
            0.16,
        ))
        soc_tr = float(np.clip(soc_tr + 0.016 * (psi_r - 0.45), 0.01, 0.13))
        he_edu = float(np.clip(he_edu + 0.014 * (psi_r - 0.45), 0.02, 0.13))
        rd_inv = float(np.clip(rd_inv + 0.008 * (psi_h - 0.45), 0.005, 0.06))
        petro_bias = 0.06 if is_petro else 0.0
        nuc_s = (0.01 + 0.04 * psi_h) if nuc_ok else 0.0
        w_e = np.array([
            max(0.18, 0.42 - 0.10 * psi_h),
            max(0.16, 0.24 + petro_bias + 0.04 * (1.0 - psi_h)),
            0.04 + 0.05 * psi_h,
            0.06 + 0.06 * psi_h,
            0.14 + 0.06 * psi_r,
            nuc_s,
        ], dtype=np.float64)
        desulf = min(0.85, desulf + (0.04 if pm25_now > 25.0 else (0.015 if gdp_pc_kusd > 10.0 else 0.005)))
        adapt = adapt + (0.20 + 0.15 * psi_h) * depr
    else:
        # Post-discovery policy pivot driven continuously by (psi_h, psi_o, psi_r) & domestic indicators.
        ctax = max(0.0, ctax + (16.0 * psi_h - 3.0) + 1.5 * max(0.0, hl_excess - 1.5) - 30.0 * (1.2 - psi_h) * max(0.0, e_inf - 0.07))
        clean_sub = min(0.55, clean_sub + 0.01 + 0.05 * psi_h)
        fos_sub = float(np.clip(fos_sub - 0.035 * psi_h + 0.015 * (1.0 - psi_h) * min(1.0, e_inf * 4.0), 0.0, 0.16))
        desulf = min(0.95, desulf + 0.02 + 0.04 * psi_h)
        tariff = float(np.clip(tariff + 0.025 * (0.45 - psi_o), 0.01, 0.30))
        soc_tr = float(np.clip(soc_tr + 0.018 * (psi_r - 0.40), 0.01, 0.14))
        he_edu = float(np.clip(he_edu + 0.015 * (psi_r - 0.40), 0.02, 0.14))
        rd_inv = float(np.clip(rd_inv + 0.012 * max(0.0, psi_h - 0.40), 0.005, 0.07))
        fos_scale = max(0.18, 1.0 - 0.78 * psi_h)
        petro_bias = 0.05 if is_petro else 0.0
        nuc_s = (0.08 + 0.14 * psi_h) if nuc_ok else 0.0
        w_e = np.array([
            0.24 * fos_scale,
            0.24 * fos_scale + petro_bias,
            0.12 + 0.16 * psi_h,
            0.12 + 0.14 * psi_h,
            0.14 + 0.06 * psi_r,
            nuc_s,
        ], dtype=np.float64)
        adapt = adapt + 0.006 + 0.012 * psi_h + (0.30 + 0.35 * psi_h) * depr + 0.0018 * psi_h * hl_excess

    # Adaptive re-allocation away from drought-hit hydro or stilled wind
    if hydro_rel < 0.78:
        shift_h = 0.50 * w_e[4]
        w_e[4] -= shift_h
        w_e[2] += 0.5 * shift_h
        w_e[5 if nuc_ok else 1] += 0.5 * shift_h
    if wind_rel < 0.78:
        shift_w = 0.45 * w_e[3]
        w_e[3] -= shift_w
        w_e[2] += 0.5 * shift_w
        w_e[5 if nuc_ok else 1] += 0.5 * shift_w
    w_e = np.maximum(w_e, 0.0)
    if float(np.sum(w_e)) > 0.0:
        w_e /= float(np.sum(w_e))

    # Fiscal, welfare, water & food reactions
    if debt_now > 0.95:
        inc_tax = min(0.45, inc_tax + 0.02)
        soc_tr = max(0.01, soc_tr - 0.005)
    elif pov_now > 36.0 and psi_r >= 0.32:
        soc_tr = min(0.14, soc_tr + 0.004 + 0.010 * psi_r)
    if dep_now > 0.22:
        he_edu = min(0.14, he_edu + 0.008)
    if ws_now < 55.0:
        irrig = max(0.05, irrig - 0.06)
    elif f_inf > 0.06:
        ag_exp = min(0.04, ag_exp + 0.006)
        irrig = min(0.90, irrig + 0.04)
        fert = min(0.95, fert + 0.05)
    elif gdp_pc_kusd > 15.0 or fn_now < 32.0:
        ag_exp = max(-0.015, ag_exp - 0.003)

    # Food-vs-biofuel cropland trade-off (Calvin et al., 2014; Searchinger et al., 2008)
    fs_now = float(state.nation_food_supply_idx[b]) if b < len(state.nation_food_supply_idx) else 105.0
    if f_inf > 0.06 or fs_now < 96.0:
        bio_sh = max(0.0, bio_sh - 0.04)
    elif (not is_petro) and e_inf > 0.05 and fs_now > 102.0:
        bio_sh = min(0.45, bio_sh + 0.03)
    elif discovered and psi_h >= 0.60 and fs_now > 108.0:
        bio_sh = min(0.40, bio_sh + 0.02)

    policy_dict = {
        "income_corporate_tax_rate": inc_tax,
        "import_tariff_rate": tariff,
        "energy_excise_duty_usd_t": ctax,
        "social_transfer_rate": soc_tr,
        "healthcare_education_rate": he_edu,
        "rd_innovation_rate": rd_inv,
        "protective_infra_invest_rate": adapt,
        "power_invest_weights": w_e.tolist(),
        "emerging_tech_subsidy": clean_sub,
        "conventional_energy_subsidy": fos_sub,
        "pollution_scrubbing_mandate": desulf,
        "ag_land_expansion_rate": ag_exp,
        "biofuel_cropland_share": bio_sh,
        "irrigation_intensity": irrig,
        "fertilizer_intensity": fert,
    }
    return policy_dict, tool_trace, discovered, " ".join(thought_parts)


def _heuristic_cop_round1_json(state: SocioEconState, b: int) -> dict[str, Any]:
    h_w, o_w, r_w = _traits_b(state, b)
    depr = float(state.history_nation["disaster_depr"][b][-1]) if state.history_nation["disaster_depr"][b] else 0.0
    hw = float(state.history_nation["heatwave_days"][b][-1]) if state.history_nation["heatwave_days"][b] else 0.0
    w_arr = state.bargaining_power_w
    w_b = float(w_arr[b])
    top_id = int(np.argmax(w_arr)) if len(w_arr) > 0 else -1
    p_b = max(float(state.nation_pop[b]), 1.0) if b < len(state.nation_pop) else 1.0
    y_b = float(state.nation_gdp[b]) if b < len(state.nation_gdp) else 0.0
    tech_ok = ((y_b * 1.0e12) / p_b) >= SAI_TECH_GDP_PC_MIN_USD
    trust = float(getattr(state, "global_trust", 0.45))
    can_align_top = top_id >= 0 and top_id != b and float(w_arr[top_id]) >= 1.25 * w_b
    top_o = _traits_b(state, top_id)[1] if 0 <= top_id < state.n_nations else 0.50

    any_warming_disc = any(bool(v) for v in (state.governance_meta.get("discovered_warming_by_nation", {}) or {}).values())
    ndc = float(np.clip(0.03 + 0.45 * h_w + 1.8 * depr, 0.0, 0.85)) if any_warming_disc else 0.0
    tcap = float(np.clip(0.26 - 0.23 * o_w, 0.02, 0.30))
    cbam = bool(h_w >= 0.52 and o_w >= 0.48)
    fin = float(np.clip(0.012 * (0.4 * h_w + 0.6 * r_w) * (1.0 if w_b >= 0.08 else 0.25) * o_w, 0.0, 0.025))
    sai_trigger = bool(any_warming_disc and tech_ok and hw > (28.0 - 12.0 * (1.0 - h_w)))
    sai = float(np.clip(1.2 + 1.6 * (1.0 - h_w), 0.5, 3.0)) if sai_trigger else 0.0
    ban = not sai_trigger
    align_str = float(np.clip(0.05 + 0.78 * o_w * (0.45 + 0.55 * trust), 0.0, 0.95))
    align_id = top_id if (can_align_top and o_w >= 0.52 and trust >= 0.52 and top_o >= 0.45) else -1
    stmt = (
        f"Mandate weights (H={h_w:.2f}, O={o_w:.2f}, R={r_w:.2f}): "
        f"proposing tariff cap {tcap*100:.0f}%, alignment {align_str*100:.0f}%"
        + (f", NDC {ndc*100:.0f}%." if any_warming_disc else ".")
    )

    return {
        "ndc_target_frac": round(ndc, 4),
        "tariff_cap_pledge": round(tcap, 4),
        "join_cbam": cbam,
        "align_with_nation_id": int(align_id),
        "policy_alignment_strength": round(align_str, 3),
        "climate_finance_rate": round(fin, 5),
        "sai_so2_tg_yr": round(sai, 3),
        "sai_moratorium_vote": ban,
        "statement": stmt,
    }


def _heuristic_cop_next_round_json(
    state: SocioEconState,
    b: int,
    prev_proposals: list[dict[str, Any]],
    *,
    round_num: int = 2,
) -> dict[str, Any]:
    r_prev = dict(prev_proposals[b])
    w_arr = state.bargaining_power_w
    ranked = [int(i) for i in np.argsort(-w_arr)]
    top_id = ranked[0] if ranked else -1
    top_k = ranked[: min(4, len(ranked))]
    top_cbam_w = sum(float(w_arr[i]) for i in top_k if bool(prev_proposals[i].get("join_cbam", False)))
    mean_open = sum(float(w_arr[i]) * float(prev_proposals[i].get("policy_alignment_strength", 0.0)) for i in range(len(w_arr)))
    trust = float(getattr(state, "global_trust", 0.45))

    h_w, o_w, _ = _traits_b(state, b)
    any_warming_disc = any(bool(v) for v in (state.governance_meta.get("discovered_warming_by_nation", {}) or {}).values())
    if not bool(r_prev.get("join_cbam", False)) and top_cbam_w >= 0.38 and float(w_arr[b]) < 0.18:
        r_prev["join_cbam"] = True
        if any_warming_disc:
            r_prev["ndc_target_frac"] = min(0.85, float(r_prev.get("ndc_target_frac", 0.10)) + 0.08)
        r_prev["tariff_cap_pledge"] = min(float(r_prev.get("tariff_cap_pledge", 0.12)), 0.09)
        r_prev["policy_alignment_strength"] = min(0.90, float(r_prev.get("policy_alignment_strength", 0.15)) + 0.12)
        if top_id >= 0 and top_id != b and float(w_arr[top_id]) >= 0.22 and trust >= 0.50:
            r_prev["align_with_nation_id"] = int(top_id)
        r_prev["statement"] = f"Round {round_num}: joining CBAM club & aligning tariff caps under major-power coalition pressure."
    elif mean_open >= 0.50 and trust >= 0.58 and top_id >= 0 and top_id != b and float(w_arr[top_id]) >= 1.3 * float(w_arr[b]) and o_w >= 0.35:
        r_prev["align_with_nation_id"] = int(top_id)
        r_prev["policy_alignment_strength"] = min(0.95, max(float(r_prev.get("policy_alignment_strength", 0.3)), 0.55 + 0.25 * o_w))
        r_prev["statement"] = f"Round {round_num}: aligning standards with Nation #{top_id} to capture integrated market gains."
    elif mean_open < 0.20 and trust < 0.32 and o_w < 0.45:
        r_prev["align_with_nation_id"] = -1
        r_prev["policy_alignment_strength"] = max(0.0, float(r_prev.get("policy_alignment_strength", 0.1)) - 0.10)
        r_prev["tariff_cap_pledge"] = min(0.30, float(r_prev.get("tariff_cap_pledge", 0.12)) + 0.05)
        r_prev["statement"] = f"Round {round_num}: hedging defensively with higher tariffs amid diplomatic fragmentation."
    top_comp = float(np.mean([state.nation_ndc_compliance[i] for i in ranked[: min(2, len(ranked))]]))
    if any_warming_disc and top_comp > 0.75 and round_num == 2 and h_w >= 0.35:
        r_prev["ndc_target_frac"] = min(0.90, float(r_prev.get("ndc_target_frac", 0.10)) + 0.04)
    return r_prev


def _heuristic_cop_round2_json(
    state: SocioEconState,
    b: int,
    round1_proposals: list[dict[str, Any]],
) -> dict[str, Any]:
    return _heuristic_cop_next_round_json(state, b, round1_proposals, round_num=2)


def _apply_domestic_json(proposed: NationalPolicyLevers, b: int, obj: dict[str, Any]) -> None:
    # Support neutral keys, legacy neutral aliases, and canonical NationalPolicyLevers keys
    for neut_k, canon_k in _NEUTRAL_TO_CANONICAL_SCALAR:
        raw = obj.get(neut_k) if neut_k in obj else (obj.get(canon_k) if canon_k in obj else None)
        if raw is not None:
            try:
                getattr(proposed, canon_k)[b] = float(raw)
            except (TypeError, ValueError):
                pass
    w_raw = obj.get("power_invest_weights") if "power_invest_weights" in obj else obj.get("energy_invest_weights")
    if isinstance(w_raw, (list, tuple)) and len(w_raw) in (4, N_TECH):
        w6 = _coerce_energy_weights_6([float(x) for x in w_raw])
        proposed.energy_invest_weights[b, :N_TECH] = w6
    b_raw = obj.get("budget_weights")
    if isinstance(b_raw, (list, tuple)) and len(b_raw) == 5:
        for j in range(5):
            try:
                proposed.budget_weights[b, j] = float(b_raw[j])
            except (TypeError, ValueError):
                pass


def _apply_cop_json(proposed: NationalPolicyLevers, b: int, obj: dict[str, Any]) -> None:
    for attr in ("ndc_target_frac", "climate_finance_rate", "tariff_cap_pledge", "policy_alignment_strength"):
        if attr in obj:
            try:
                getattr(proposed, attr)[b] = float(obj[attr])
            except (TypeError, ValueError):
                pass
    if "sai_so2_tg_yr" in obj:
        try:
            v_sai = float(obj["sai_so2_tg_yr"])
            proposed.sai_so2_tg_yr[b] = 0.0 if (not math.isfinite(v_sai) or v_sai < 0.10) else v_sai
        except (TypeError, ValueError):
            pass
    if "join_cbam" in obj:
        proposed.join_cbam[b] = bool(obj["join_cbam"])
    if "sai_moratorium_vote" in obj:
        proposed.sai_moratorium_vote[b] = bool(obj["sai_moratorium_vote"])
    if "align_with_nation_id" in obj and hasattr(proposed, "align_with_nation_id"):
        try:
            proposed.align_with_nation_id[b] = int(obj["align_with_nation_id"])
        except (TypeError, ValueError):
            pass
    if "high_seas_moratorium_vote" in obj and hasattr(proposed, "high_seas_moratorium_vote"):
        try:
            v_hs = obj["high_seas_moratorium_vote"]
            proposed.high_seas_moratorium_vote[b] = (1.0 if v_hs else 0.0) if isinstance(v_hs, bool) else float(v_hs)
        except (TypeError, ValueError):
            pass
    if "transboundary_water_release_share" in obj and hasattr(proposed, "transboundary_water_release_share"):
        try:
            proposed.transboundary_water_release_share[b] = float(obj["transboundary_water_release_share"])
        except (TypeError, ValueError):
            pass


def evaluate_governance_cycle(
    state: SocioEconState,
    cfg: Any,
    *,
    year_idx: int,
    backend: LocalGemmaBackend | None = None,
) -> NationalPolicyLevers:
    """Execute Annual Domestic Tool-Calling Discovery & Endogenous Multilateral Summit."""
    k = state.n_nations
    proposed = clone_policy_levers(state.levers)
    if k <= 0:
        return proposed

    gov_mode = str(getattr(cfg, "governance_mode", "heuristic") or "heuristic").strip().lower()
    dom_p = max(1, int(getattr(cfg, "domestic_period_yr", 1)))
    cop_p = max(1, int(getattr(cfg, "cop_period_yr", 4)))
    cop_max_r = max(2, min(8, int(getattr(cfg, "cop_max_rounds", 4))))
    seed = int(getattr(cfg, "gemma_seed", 42))
    temp_g = float(getattr(cfg, "gemma_temperature", 0.35))
    model_path = str(getattr(cfg, "gemma_model_path", "") or "")

    if backend is None:
        backend = LocalGemmaBackend(gov_mode, model_path, seed, temperature=temp_g)

    # 1. Update myopic voter approval & electoral turnover (Healy & Malhotra, 2009)
    turned_over = update_myopic_voter_approval(state, year_idx=year_idx, seed=seed)

    disc_map: dict[str, bool] = dict(state.governance_meta.get("discovered_warming_by_nation", {}))
    tools_map: dict[str, list[str]] = dict(state.governance_meta.get("last_tools_by_nation", {}))
    thought_map: dict[str, str] = dict(state.governance_meta.get("last_thought_by_nation", {}))
    total_tool_calls = int(state.governance_meta.get("total_tool_calls", 0))
    summit_requests: list[dict[str, Any]] = list(state.governance_meta.pop("pending_summit_requests", []))
    ev_log = list(state.governance_meta.get("event_log", []))

    mem_all, find_all = _ensure_memory_lists(state)
    # 2. Annual domestic cycle with on-demand observatory investigation & persistent cabinet memory
    if year_idx % dom_p == 0 or year_idx == 1:
        for b in range(k):
            p_dom = build_domestic_prompt(state, b)
            already_disc = bool(disc_map.get(str(b), False))
            raw_obj: dict[str, Any] | None = None
            _has_custom_infer = type(backend).infer_json is not LocalGemmaBackend.infer_json
            if backend.requested_mode == "local_gemma" and (
                backend._hf_mod is not None or backend._llama is not None or backend._ollama_tag or _has_custom_infer
            ):
                t_trace: list[dict[str, Any]] = []
                def _exec(tn: str, ta: dict[str, Any], _b: int = b) -> dict[str, Any]:
                    return execute_observatory_tool(state, _b, tn, ta, summit_requests)

                raw_obj, t_trace, thought_txt = backend.infer_agentic_domestic(
                    MINIMALIST_DOMESTIC_SYSTEM_PROMPT,
                    p_dom,
                    DOMESTIC_NEUTRAL_JSON_SCHEMA,
                    ESM_OBSERVATORY_TOOLS,
                    _exec,
                    max_tool_rounds=4,
                )
                if raw_obj is None:
                    base_dom, h_trace, h_disc, h_th = _run_heuristic_observatory_and_domestic(
                        state, b, summit_requests, already_discovered=already_disc
                    )
                    if not t_trace:
                        t_trace = h_trace
                    disc_now = already_disc or h_disc
                    thought_txt = thought_txt or h_th
                else:
                    base_dom, _, h_disc, _ = _run_heuristic_observatory_and_domestic(
                        state, b, [], already_discovered=already_disc
                    )
                    for rk in DOMESTIC_NEUTRAL_JSON_SCHEMA["required"]:
                        if rk in raw_obj:
                            base_dom[rk] = raw_obj[rk]
                    for _, ck in _NEUTRAL_TO_CANONICAL_SCALAR:
                        if ck in raw_obj:
                            base_dom[ck] = raw_obj[ck]
                    disc_now = already_disc
                    for ev in t_trace:
                        res = ev.get("result", {})
                        if ev.get("tool") in ("query_weather_archive", "query_meteorological_archive") and float(res.get("delta_temp_c", 0.0)) >= 0.40:
                            disc_now = True
                        elif ev.get("tool") == "query_atmosphere_and_radiation" and float(res.get("delta_co2_ppmv", 0.0)) >= 10.0:
                            disc_now = True
            else:
                base_dom, t_trace, disc_now, thought_txt = _run_heuristic_observatory_and_domestic(
                    state, b, summit_requests, already_discovered=already_disc
                )

            _apply_domestic_json(proposed, b, base_dom)
            used_names = [str(ev.get("tool", "")) for ev in t_trace if ev.get("tool")]
            total_tool_calls += len(used_names)
            tools_map[str(b)] = used_names
            if thought_txt:
                thought_map[str(b)] = thought_txt
            if disc_now and not already_disc:
                disc_map[str(b)] = True
                ev_log.append({
                    "year": int(year_idx),
                    "kind": "warming_discovered",
                    "nation_id": int(b),
                    "tools": used_names,
                })
            elif str(b) not in disc_map:
                disc_map[str(b)] = bool(disc_now)

            # Persist verified institutional diagnostic findings across years & elections.
            findings_b = find_all[b]
            for ev in t_trace:
                tname = str(ev.get("tool", ""))
                tres = ev.get("result") if isinstance(ev.get("result"), dict) else {}
                if tname == "inspect_public_health_system" and float(tres.get("mean_pm25_ugm3", 0.0)) >= 22.0:
                    findings_b["air_pollution_pm25"] = {
                        "year": int(year_idx),
                        "pm25_ugm3": round(float(tres.get("mean_pm25_ugm3", 0.0)), 1),
                    }
                elif tname == "inspect_water_and_land_resources" and str(tres.get("hydrological_land_diagnosis", "stable")) != "stable":
                    findings_b["water_land_stress"] = {
                        "year": int(year_idx),
                        "diagnosis": str(tres.get("hydrological_land_diagnosis", "")),
                    }
                elif tname == "inspect_energy_and_power_grid":
                    curt_v = float(tres.get("vre_grid_curtailment_loss_pct", 0.0))
                    hyd_st = tres.get("hydro_river_cf_rel") if isinstance(tres.get("hydro_river_cf_rel"), dict) else {}
                    hyd_lm = float(hyd_st.get("last_mean", 1.0)) if hyd_st else 1.0
                    if curt_v >= 5.0 or hyd_lm < 0.80:
                        findings_b["grid_constraint"] = {
                            "year": int(year_idx),
                            "vre_curtail_pct": round(curt_v, 1),
                            "hydro_cf_rel": round(hyd_lm, 2),
                        }
            if disc_now:
                prev_gw = findings_b.get("global_radiative_warming", {})
                findings_b["global_radiative_warming"] = {
                    "first_identified_year": int(prev_gw.get("first_identified_year", year_idx)),
                    "confirmed": True,
                }

            # Append rolling multi-year cabinet journal entry (memo, actions, outcomes at decision).
            memo_raw = str((raw_obj or {}).get("cabinet_memo", "") or "").strip()
            if memo_raw:
                memo_str = memo_raw[:180]
            elif thought_txt:
                memo_str = thought_txt[:180]
            else:
                nf_w = float(np.sum(proposed.energy_invest_weights[b, 2:]))
                memo_str = (
                    f"Yr {int(year_idx)}: tariff {proposed.import_tariff_rate[b]*100:.1f}%, "
                    f"duty ${proposed.carbon_tax_usd_tco2[b]:.0f}, non-fossil {nf_w*100:.0f}%, "
                    f"tools={used_names[:3] or ['none']}."
                )
            g_last = float(state.history_nation["gdp_growth"][b][-1]) if (b < len(state.history_nation.get("gdp_growth", [])) and state.history_nation["gdp_growth"][b]) else 0.0
            mem_all[b].append({
                "year": int(year_idx),
                "election_turnover": bool(b in turned_over),
                "tools_used": used_names[:4],
                "policy_set": {
                    "tariff": round(float(proposed.import_tariff_rate[b]), 3),
                    "duty_usd": round(float(proposed.carbon_tax_usd_tco2[b]), 1),
                    "non_fossil_w": round(float(np.sum(proposed.energy_invest_weights[b, 2:])), 3),
                    "biofuel_sh": round(float(proposed.biofuel_cropland_share[b]), 3),
                },
                "outcomes_at_decision": {
                    "gdp_g_pct": round(100.0 * g_last, 2),
                    "infl_pct": round(100.0 * float(state.nation_consumer_inflation[b]), 2),
                    "health": round(float(state.nation_public_health_index[b]), 1),
                    "approval": round(float(state.voter_approval[b]), 3),
                },
                "memo": memo_str,
            })
            if len(mem_all[b]) > 5:
                del mem_all[b][:-5]

    # 3. Strictly on-demand multilateral summit convening (NO fixed periodic calendar trigger!)
    # Convened ONLY when one or more nations explicitly invoke `call_international_summit`.
    # `cop_period_yr` acts solely as an anti-spam cooldown for repeated single-minor-caller requests.
    regime_inaugurated = bool(state.governance_meta.get("summit_regime_inaugurated", False))
    cop_ran = False
    r2_prompts: list[str] = []
    all_round_summaries: list[list[dict[str, Any]]] = []
    converged = False
    last_sum_yr = int(state.governance_meta.get("last_summit_year", -999))
    should_convene = False
    if summit_requests:
        unique_callers = {int(r.get("caller_nation_id", -1)) for r in summit_requests}
        caller_w = sum(float(state.bargaining_power_w[c]) for c in unique_callers if 0 <= c < k)
        if last_sum_yr < 0 or (year_idx - last_sum_yr) >= cop_p or caller_w >= 0.25 or len(unique_callers) >= 2:
            should_convene = True
        else:
            state.governance_meta["pending_summit_requests"] = summit_requests[-6:]
    any_warming_disc = any(bool(v) for v in disc_map.values())

    if should_convene:
        cop_ran = True
        regime_inaugurated = True
        state.governance_meta["last_summit_year"] = int(year_idx)
        prev_props: list[dict[str, Any]] = []
        for r_idx in range(1, cop_max_r + 1):
            cur_props: list[dict[str, Any]] = []
            cur_summary: list[dict[str, Any]] = []
            for b in range(k):
                if r_idx == 1:
                    p_r = build_cop_round1_prompt(state, b, summit_requests, max_rounds=cop_max_r)
                    obj_r = _heuristic_cop_round1_json(state, b)
                else:
                    p_r = build_cop_round2_prompt(state, b, prev_props, summit_requests, round_num=r_idx, max_rounds=cop_max_r)
                    if r_idx == 2:
                        r2_prompts.append(p_r)
                    obj_r = _heuristic_cop_next_round_json(state, b, prev_props, round_num=r_idx)
                raw_r = backend.infer_json(p_r, COP_JSON_SCHEMA)
                if isinstance(raw_r, dict):
                    for rk in COP_JSON_SCHEMA["required"]:
                        if rk in raw_r:
                            obj_r[rk] = raw_r[rk]
                    for ok_cop in ("high_seas_moratorium_vote", "transboundary_water_release_share"):
                        if ok_cop in raw_r:
                            obj_r[ok_cop] = raw_r[ok_cop]
                cur_props.append(obj_r)
                cur_summary.append({
                    "round": r_idx,
                    "nation_id": b,
                    "cabinet_traits": [round(float(x), 3) for x in _traits_b(state, b)],
                    "power_w": round(float(state.bargaining_power_w[b]), 4),
                    "compliance": round(float(state.nation_ndc_compliance[b]), 3),
                    "ndc_target_frac": round(float(obj_r.get("ndc_target_frac", 0.0)), 4),
                    "tariff_cap_pledge": round(float(obj_r.get("tariff_cap_pledge", 0.35)), 4),
                    "join_cbam": bool(obj_r.get("join_cbam", False)),
                    "align_with_nation_id": int(obj_r.get("align_with_nation_id", -1)),
                    "policy_alignment_strength": round(float(obj_r.get("policy_alignment_strength", 0.0)), 3),
                    "climate_finance_rate": round(float(obj_r.get("climate_finance_rate", 0.0)), 5),
                    "sai_so2_tg_yr": round(float(obj_r.get("sai_so2_tg_yr", 0.0)), 3),
                    "sai_moratorium_vote": bool(obj_r.get("sai_moratorium_vote", True)),
                    "statement": str(obj_r.get("statement", ""))[:200],
                })
            all_round_summaries.append(cur_summary)
            if r_idx >= 2 and len(prev_props) == k:
                max_diff = 0.0
                same_disc = True
                for b in range(k):
                    for nk in ("ndc_target_frac", "tariff_cap_pledge", "policy_alignment_strength", "climate_finance_rate", "sai_so2_tg_yr"):
                        try:
                            max_diff = max(max_diff, abs(float(cur_props[b].get(nk, 0.0)) - float(prev_props[b].get(nk, 0.0))))
                        except (TypeError, ValueError):
                            pass
                    if (
                        bool(cur_props[b].get("join_cbam", False)) != bool(prev_props[b].get("join_cbam", False))
                        or bool(cur_props[b].get("sai_moratorium_vote", True)) != bool(prev_props[b].get("sai_moratorium_vote", True))
                        or int(cur_props[b].get("align_with_nation_id", -1)) != int(prev_props[b].get("align_with_nation_id", -1))
                    ):
                        same_disc = False
                if same_disc and max_diff < 0.015:
                    converged = True
                    prev_props = cur_props
                    break
            prev_props = cur_props
        for b in range(k):
            if not any_warming_disc:
                prev_props[b]["sai_so2_tg_yr"] = 0.0
            _apply_cop_json(proposed, b, prev_props[b])

    r1_summary = all_round_summaries[0] if all_round_summaries else []
    r2_summary = all_round_summaries[-1] if all_round_summaries else []

    for b in turned_over:
        ev_log.append({
            "year": int(year_idx),
            "kind": "turnover",
            "nation_id": int(b),
            "cabinet_traits": [round(float(x), 3) for x in _traits_b(state, b)],
            "approval": round(float(state.voter_approval[b]), 3),
        })
    if cop_ran:
        cbam_w = sum(r["power_w"] for r in r2_summary if r["join_cbam"])
        sai_ban_w = sum(r["power_w"] for r in r2_summary if r["sai_moratorium_vote"])
        mean_open_w = sum(r["power_w"] * float(r.get("policy_alignment_strength", 0.0)) for r in r2_summary)
        callers = [int(req.get("caller_nation_id", -1)) for req in summit_requests]
        state.governance_meta["latest_cop_summit"] = {
            "year": int(year_idx),
            "ranked_powers": [int(i) for i in np.argsort(-state.bargaining_power_w)],
            "summit_callers": callers,
            "summit_agenda": summit_requests[:4],
            "rounds": all_round_summaries,
            "num_rounds": len(all_round_summaries),
            "max_rounds": int(cop_max_r),
            "converged": bool(converged),
            "dominant_bloc_leader_id": int(getattr(state, "dominant_bloc_leader_id", 0)),
            "dominant_bloc_power_share": round(float(getattr(state, "dominant_bloc_power_share", 1.0 / max(k, 1))), 4),
            "mean_market_integration": round(float(getattr(state, "mean_market_integration", 0.0)), 4),
            "global_trust": round(float(getattr(state, "global_trust", 0.45)), 4),
            "round1": r1_summary,
            "round2": r2_summary,
            "cbam_quorum_w": round(float(cbam_w), 4),
            "sai_ban_w": round(float(sai_ban_w), 4),
            "mean_alignment_openness": round(float(mean_open_w), 4),
        }
        ev_log.append({
            "year": int(year_idx),
            "kind": "emergent_summit",
            "callers": callers,
            "cbam_quorum_w": round(float(cbam_w), 3),
            "sai_ban_w": round(float(sai_ban_w), 3),
            "cbam_active": bool(cbam_w >= CLUB_QUORUM_WEIGHT),
            "sai_moratorium_active": bool(sai_ban_w >= CLUB_QUORUM_WEIGHT),
        })
    elif "latest_cop_summit" not in state.governance_meta:
        state.governance_meta["latest_cop_summit"] = {
            "year": int(year_idx),
            "is_baseline": True,
            "summit_callers": [],
            "ranked_powers": [int(i) for i in np.argsort(-state.bargaining_power_w)],
            "round1": [],
            "round2": [],
        }
    state.governance_meta["event_log"] = ev_log[-32:]

    n_disc = sum(1 for b in range(k) if bool(disc_map.get(str(b), False)))
    state.last_governance_year = int(year_idx)
    state.governance_meta.update({
        "mode": gov_mode,
        "backend_used": backend.backend_used,
        "model_path": model_path,
        "seed": seed,
        "fallback_count": int(backend.fallback_count),
        "inference_calls": int(backend.inference_calls),
        "total_tool_calls": int(total_tool_calls),
        "discovered_warming_by_nation": disc_map,
        "nations_discovered_warming": int(n_disc),
        "last_tools_by_nation": tools_map,
        "last_thought_by_nation": thought_map,
        "summit_regime_inaugurated": bool(regime_inaugurated),
        "last_summit_callers": [int(req.get("caller_nation_id", -1)) for req in summit_requests] if cop_ran else list(state.governance_meta.get("last_summit_callers", [])),
        "last_cop_year": int(year_idx) if cop_ran else int(state.governance_meta.get("last_cop_year", -1)),
        "last_turnovers": turned_over,
        "last_cop_r2_prompt_sample": r2_prompts[0] if r2_prompts else str(state.governance_meta.get("last_cop_r2_prompt_sample", "")),
        "power_weights": tuple(getattr(cfg, "power_weights", (0.50, 0.35, 0.15))),
    })
    return proposed


def make_governance_callback(cfg: Any, *, device: str | None = None):
    """Create a stateful governance callback caching the local Gemma runtime across years."""
    backend = LocalGemmaBackend(
        str(getattr(cfg, "governance_mode", "heuristic")),
        str(getattr(cfg, "gemma_model_path", "")),
        int(getattr(cfg, "gemma_seed", 42)),
        device=device,
        temperature=float(getattr(cfg, "gemma_temperature", 0.35)),
    )

    def _cb(state: SocioEconState, *, year_idx: int) -> NationalPolicyLevers:
        return evaluate_governance_cycle(state, cfg, year_idx=year_idx, backend=backend)

    return _cb


def main(argv: list[str] | None = None) -> None:
    """CLI utility to prefetch default local Gemma 4 weights and run a smoke tool-calling test."""
    parser = argparse.ArgumentParser(description="AOBA HESM local Gemma 4 cache & GPU smoke-test utility.")
    parser.add_argument("--prefetch", action="store_true", help="Download/verify open Gemma weights into local cache")
    parser.add_argument("--repo", type=str, default="", help=f"HuggingFace repo ID or local path (default {DEFAULT_GEMMA_REPO_ID})")
    parser.add_argument("--device", type=str, default="", help="Target PyTorch device (cuda, mps, cpu; default auto)")
    parser.add_argument("--smoke-test", action="store_true", help="Run a domestic neutral JSON smoke test")
    args = parser.parse_args(argv)

    if args.prefetch or not args.smoke_test:
        p = ensure_local_gemma_model(args.repo, auto_download=True, verbose=True)
        print(f"Gemma cache path: {p}", flush=True)

    if args.smoke_test:
        be = LocalGemmaBackend(
            "local_gemma",
            args.repo,
            42,
            device=(args.device or None),
        )
        sample_prompt = json.dumps({
            "briefing_type": "annual_domestic_macro_report",
            "administration_year": 1,
            "nation_id": 0,
            "electoral_mandate_weights": {
                "long_horizon": 0.55,
                "external_openness": 0.50,
                "social_redistribution": 0.45,
            },
            "per_capita_income_usd": 1200,
            "voter_approval": 0.62,
            "recent_gdp_growth_pct": [1.5],
            "recent_food_inflation_pct": [2.0],
            "recent_energy_inflation_pct": [1.5],
            "recent_heat_illness_work_loss_pct": [0.4],
            "heat_illness_excess_vs_baseline_pct": 0.0,
            "recent_disaster_capital_loss_pct": [0.02],
            "current_policy": {
                "fossil_fuel_excise_tax_usd_t": 0.0,
                "power_invest_weights": [0.45, 0.35, 0.15, 0.05],
                "non_fossil_tech_subsidy": 0.0,
                "fossil_fuel_subsidy": 0.0,
                "flue_gas_scrubbing_mandate": 0.1,
                "ag_land_expansion_rate": 0.002,
                "biofuel_cropland_share": 0.02,
                "irrigation_intensity": 0.15,
                "fertilizer_intensity": 0.05,
                "protective_infra_invest_rate": 0.008,
            },
        })
        res = be.infer_json(sample_prompt, DOMESTIC_NEUTRAL_JSON_SCHEMA)
        print(
            f"backend_used={be.backend_used} calls={be.inference_calls} fallbacks={be.fallback_count} parsed={res}",
            flush=True,
        )


if __name__ == "__main__":
    main()
