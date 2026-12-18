"""Myopic Local Gemma National Representative Governance Module (AOBA HESM Phase 2).

Implements boundedly rational, election-constrained national decision-makers that select
ONLY bounded policy levers (never physical fluxes, populations, GDPs, or emissions) across
a dual-period cadence:

1. Annual Domestic Policy Cycle (`domestic_period_yr = 1`):
   Each nation sees only its own trailing 3-5 year GDP growth, food/energy inflation,
   disaster capital depreciation, wet-bulb heatwave days, and myopic voter approval
   (Healy & Malhotra, 2009), triggering persona transitions upon electoral defeat.
2. Quadrennial Two-Round COP Summit (`cop_period_yr = 4`):
   - Round 1: Nations propose draft NDC targets, CBAM club membership (Nordhaus, 2015),
     SAI geoengineering deployment/moratorium votes (Weitzman, 2015), and short statements.
   - Round 2: Round-1 statements and trailing NDC compliance rates of top bargaining-power
     W_b(t) superpowers are prepended to the head of the prompt before final 4-year pledges
     are emitted (Abdelnabi et al., 2024; Keohane & Victor, 2011; Barrett, 1994).

Supports strictly offline local Gemma inference (`llama-cpp-python` GGUF grammar, local-only
HuggingFace `transformers`, or optional loopback `ollama:<tag>` when configured), with zero
external API calls and automatic schema-identical deterministic fallback (Horton et al., 2026;
Park et al., 2023; Zheng et al., 2022). Every output passes through `project_policy_levers` Pi_U.

AOBA HESM Formulation Reference: docs/formulation_hesm_ja.md / docs/formulation_hesm.md, Eqs. (H.14)-(H.18).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
from typing import Any
import urllib.error
import urllib.request

import numpy as np

from aoba.socioecon import (
    CLUB_QUORUM_WEIGHT,
    PERSONAS,
    NationalPolicyLevers,
    SocioEconState,
    clone_policy_levers,
    project_policy_levers,
)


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
            "maxItems": 4,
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

COP_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "ndc_target_frac",
        "join_cbam",
        "climate_finance_rate",
        "sai_so2_tg_yr",
        "sai_moratorium_vote",
        "statement",
    ],
    "properties": {
        "ndc_target_frac": {"type": "number"},
        "join_cbam": {"type": "boolean"},
        "climate_finance_rate": {"type": "number"},
        "sai_so2_tg_yr": {"type": "number"},
        "sai_moratorium_vote": {"type": "boolean"},
        "statement": {"type": "string"},
    },
}


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Safely extract the first valid JSON object from LLM text output."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None
    s = raw_text.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def update_myopic_voter_approval(
    state: SocioEconState,
    *,
    year_idx: int,
    seed: int,
    approval_threshold: float = 0.42,
) -> list[int]:
    """Update myopic electoral approval V_b(t) and trigger incumbent defeat transitions.

    Follows Healy & Malhotra (2009): voters immediately penalize tax hikes, food/energy
    inflation, and uncompensated disaster damage while strongly discounting long-run climate
    mitigation benefits. Returns list of nation indices that underwent government turnover.
    """
    k = state.n_nations
    if k <= 0:
        return []
    turned_over: list[int] = []
    rng = np.random.default_rng(int(seed) + 101 * int(year_idx))

    for b in range(k):
        g_list = state.history_nation["gdp_growth"][b]
        f_list = state.history_nation["food_inflation"][b]
        e_list = state.history_nation["energy_inflation"][b]
        d_list = state.history_nation["disaster_depr"][b]

        g_recent = float(np.mean(g_list[-3:])) if g_list else 0.015
        inf_recent = (float(np.mean(f_list[-3:])) if f_list else 0.02) + (float(np.mean(e_list[-3:])) if e_list else 0.02)
        depr_recent = float(np.mean(d_list[-3:])) if d_list else 0.0
        dtax_pos = max(0.0, float(state.levers.carbon_tax_usd_tco2[b] - state.prev_levers.carbon_tax_usd_tco2[b]))
        # Immediate reward for GDP growth & adaptation relief; heavy myopia penalty for taxes & inflation
        mit_benefit = 0.05 * max(0.0, float(state.levers.ndc_target_frac[b]))
        v_raw = (
            0.58
            + 2.2 * max(-0.10, min(0.10, g_recent))
            - 1.6 * max(0.0, inf_recent - 0.04)
            - 0.004 * dtax_pos
            - 2.8 * depr_recent
            + mit_benefit
        )
        v_new = max(0.05, min(0.95, 0.45 * float(state.voter_approval[b]) + 0.55 * v_raw))
        state.voter_approval[b] = v_new
        app_hist = state.history_nation["approval"][b]
        app_hist.append(v_new)
        if len(app_hist) > 5:
            del app_hist[:-5]

        # Election loss triggers regime / persona transition
        if v_new < approval_threshold:
            cur_p = state.nation_personas[b]
            if dtax_pos > 5.0 or inf_recent > 0.12:
                choices = [p for p in ("growth_populist", "industrial_lobby", "technocratic_adapt") if p != cur_p]
            elif depr_recent > 0.015:
                choices = [p for p in ("technocratic_adapt", "climate_cooperative", "growth_populist") if p != cur_p]
            else:
                choices = [p for p in PERSONAS if p != cur_p]
            state.nation_personas[b] = choices[int(rng.integers(0, len(choices)))]
            state.voter_approval[b] = 0.56  # Post-election honeymoon reset
            turned_over.append(b)
    return turned_over


def build_domestic_prompt(state: SocioEconState, nation_idx: int) -> str:
    """Build strictly myopic 3-5 yr domestic briefing prompt for Nation b."""
    b = int(nation_idx)
    g_hist = [round(x, 4) for x in state.history_nation["gdp_growth"][b][-5:]]
    fi_hist = [round(x, 4) for x in state.history_nation["food_inflation"][b][-5:]]
    ei_hist = [round(x, 4) for x in state.history_nation["energy_inflation"][b][-5:]]
    dd_hist = [round(x, 4) for x in state.history_nation["disaster_depr"][b][-5:]]
    hw_hist = [round(x, 2) for x in state.history_nation["heatwave_days"][b][-5:]]
    payload = {
        "role": "National Policy Representative",
        "nation_id": b,
        "persona": state.nation_personas[b],
        "trailing_window_years": len(g_hist),
        "gdp_growth_rate_hist": g_hist,
        "food_inflation_hist": fi_hist,
        "energy_inflation_hist": ei_hist,
        "disaster_capital_depreciation_hist": dd_hist,
        "wetbulb_heatwave_days_hist": hw_hist,
        "voter_approval": round(float(state.voter_approval[b]), 3),
        "current_levers": {
            "carbon_tax_usd_tco2": round(float(state.levers.carbon_tax_usd_tco2[b]), 2),
            "energy_invest_weights": [round(float(x), 4) for x in state.levers.energy_invest_weights[b]],
            "clean_subsidy_rate": round(float(state.levers.clean_subsidy_rate[b]), 4),
            "fossil_subsidy_rate": round(float(state.levers.fossil_subsidy_rate[b]), 4),
            "desulfurization_rate": round(float(state.levers.desulfurization_rate[b]), 4),
            "ag_expansion_rate": round(float(state.levers.ag_expansion_rate[b]), 4),
            "irrigation_intensity": round(float(state.levers.irrigation_intensity[b]), 4),
            "fertilizer_intensity": round(float(state.levers.fertilizer_intensity[b]), 4),
            "adaptation_invest_rate": round(float(state.levers.adaptation_invest_rate[b]), 4),
        },
        "instruction": (
            "Respond ONLY with valid JSON matching the domestic schema keys. Focus on near-term "
            "voter approval, inflation, disaster damage, and your national persona."
        ),
    }
    return json.dumps(payload, ensure_ascii=False)


def build_cop_round1_prompt(state: SocioEconState, nation_idx: int) -> str:
    """Build COP Round-1 prompt (national initial proposal & diplomatic statement)."""
    b = int(nation_idx)
    payload = {
        "summit_round": 1,
        "nation_id": b,
        "persona": state.nation_personas[b],
        "bargaining_power_W": round(float(state.bargaining_power_w[b]), 4),
        "gdp_tusd": round(float(state.nation_gdp[b]), 4),
        "population_millions": round(float(state.nation_pop[b]) * 1.0e-6, 2),
        "recent_disaster_depr": round(float(state.history_nation["disaster_depr"][b][-1]) if state.history_nation["disaster_depr"][b] else 0.0, 4),
        "recent_heatwave_days": round(float(state.history_nation["heatwave_days"][b][-1]) if state.history_nation["heatwave_days"][b] else 0.0, 2),
        "own_trailing_ndc_compliance": round(float(state.nation_ndc_compliance[b]), 3),
        "instruction": (
            "Output valid JSON with keys: ndc_target_frac, join_cbam, climate_finance_rate, "
            "sai_so2_tg_yr, sai_moratorium_vote, statement."
        ),
    }
    return json.dumps(payload, ensure_ascii=False)


def build_cop_round2_prompt(
    state: SocioEconState,
    nation_idx: int,
    round1_proposals: list[dict[str, Any]],
) -> str:
    """Build COP Round-2 prompt placing top-W_b superpowers' statements & NDC compliance FIRST."""
    b = int(nation_idx)
    w_arr = state.bargaining_power_w
    ranked = [int(i) for i in np.argsort(-w_arr)]
    top_n = min(3, len(ranked))
    major_power_briefs: list[dict[str, Any]] = []
    for r_i in ranked[:top_n]:
        prop_r = round1_proposals[r_i] if r_i < len(round1_proposals) else {}
        major_power_briefs.append({
            "major_power_nation_id": r_i,
            "bargaining_power_W": round(float(w_arr[r_i]), 4),
            "trailing_4yr_ndc_compliance": round(float(state.nation_ndc_compliance[r_i]), 3),
            "round1_join_cbam": bool(prop_r.get("join_cbam", False)),
            "round1_sai_moratorium_vote": bool(prop_r.get("sai_moratorium_vote", True)),
            "round1_ndc_target_frac": round(float(prop_r.get("ndc_target_frac", 0.0)), 3),
            "diplomatic_statement": str(prop_r.get("statement", ""))[:180],
        })
    # Deliberately construct ordered dict with major_powers FIRST for prompt-prefix attention
    payload = {
        "major_powers_statements_and_compliance_priority": major_power_briefs,
        "summit_round": 2,
        "cbam_quorum_threshold": CLUB_QUORUM_WEIGHT,
        "your_nation_id": b,
        "your_persona": state.nation_personas[b],
        "your_bargaining_power_W": round(float(w_arr[b]), 4),
        "your_round1_proposal": round1_proposals[b] if b < len(round1_proposals) else {},
        "instruction": (
            "Given the major powers' statements and NDC compliance records above, output final "
            "4-year COP JSON: ndc_target_frac, join_cbam, climate_finance_rate, sai_so2_tg_yr, "
            "sai_moratorium_vote, statement."
        ),
    }
    return json.dumps(payload, ensure_ascii=False)


class LocalGemmaBackend:
    """Offline quantized Gemma JSON-inference wrapper with zero external API access."""

    def __init__(self, mode: str, model_path: str, seed: int) -> None:
        self.requested_mode = str(mode or "heuristic").strip().lower()
        self.model_path = str(model_path or os.environ.get("AOBA_GEMMA_GGUF_PATH", "")).strip()
        self.seed = int(seed)
        self.backend_used = "heuristic"
        self.fallback_count = 0
        self.inference_calls = 0
        self._llama: Any = None
        self._hf_tok: Any = None
        self._hf_mod: Any = None
        self._ollama_tag: str = ""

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
                    n_ctx=2048,
                    seed=self.seed,
                    verbose=False,
                )
                self.backend_used = "llama_cpp_gguf"
                return
            except Exception:
                self._llama = None
        if mp:
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

                torch.manual_seed(self.seed)
                tok = AutoTokenizer.from_pretrained(mp, local_files_only=True)
                mod = AutoModelForCausalLM.from_pretrained(mp, local_files_only=True)
                self._hf_tok = tok
                self._hf_mod = mod
                self.backend_used = "transformers_local"
                return
            except Exception:
                self._hf_tok = None
                self._hf_mod = None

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
                import torch

                torch.manual_seed(self.seed)
                enc = self._hf_tok(prompt, return_tensors="pt", truncation=True, max_length=1536)
                with torch.no_grad():
                    out_ids = self._hf_mod.generate(
                        **enc,
                        max_new_tokens=200,
                        do_sample=False,
                    )
                gen_txt = self._hf_tok.decode(out_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
                return extract_json_object(gen_txt)
            except Exception:
                self.fallback_count += 1
                return None

        if self._ollama_tag:
            # Strict loopback only (127.0.0.1); zero external hosts permitted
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


def _heuristic_domestic_json(state: SocioEconState, b: int) -> dict[str, Any]:
    """Deterministic myopic rule-based domestic policy generator (identical JSON schema)."""
    persona = state.nation_personas[b]
    f_inf = float(state.nation_food_inflation[b])
    e_inf = float(state.nation_energy_inflation[b])
    depr = float(state.history_nation["disaster_depr"][b][-1]) if state.history_nation["disaster_depr"][b] else 0.0
    hw = float(state.history_nation["heatwave_days"][b][-1]) if state.history_nation["heatwave_days"][b] else 0.0
    gdp_pc_kusd = (float(state.nation_gdp[b]) * 1.0e12 / max(float(state.nation_pop[b]), 1.0)) * 1.0e-3
    cur = state.levers

    # Base targets driven by persona & short-term voter pressures
    ctax = float(cur.carbon_tax_usd_tco2[b])
    clean_sub = float(cur.clean_subsidy_rate[b])
    fos_sub = float(cur.fossil_subsidy_rate[b])
    desulf = float(cur.desulfurization_rate[b])
    ag_exp = float(cur.ag_expansion_rate[b])
    irrig = float(cur.irrigation_intensity[b])
    fert = float(cur.fertilizer_intensity[b])
    adapt = float(cur.adaptation_invest_rate[b])
    w_e = np.asarray(cur.energy_invest_weights[b], dtype=np.float64).copy()

    if persona == "climate_cooperative":
        ctax = ctax + 8.0 - 40.0 * max(0.0, e_inf - 0.08)
        clean_sub = clean_sub + 0.04
        fos_sub = max(0.0, fos_sub - 0.02)
        desulf = min(0.95, desulf + 0.05)
        w_e = np.array([0.08, 0.14, 0.56, 0.22], dtype=np.float64)
        adapt = adapt + 0.008 + 0.40 * depr
    elif persona == "technocratic_adapt":
        ctax = ctax + 4.0
        clean_sub = clean_sub + 0.025
        desulf = min(0.95, desulf + 0.04)
        w_e = np.array([0.14, 0.20, 0.44, 0.22], dtype=np.float64)
        adapt = adapt + 0.015 + 0.65 * depr + 0.0004 * hw
    elif persona == "industrial_lobby":
        ctax = max(0.0, ctax - 4.0)
        fos_sub = fos_sub + 0.02
        clean_sub = max(0.0, clean_sub - 0.01)
        desulf = min(0.75, desulf + 0.015 if gdp_pc_kusd > 10.0 else desulf + 0.005)
        w_e = np.array([0.42, 0.34, 0.18, 0.06], dtype=np.float64)
        adapt = adapt + 0.15 * depr
    else:  # growth_populist
        ctax = max(0.0, ctax - 6.0 if e_inf > 0.05 else ctax + 1.0)
        fos_sub = fos_sub + 0.03 * min(1.0, e_inf * 5.0)
        desulf = min(0.80, desulf + 0.02)
        w_e = np.array([0.30, 0.32, 0.30, 0.08], dtype=np.float64)
        adapt = adapt + 0.25 * depr

    # Food inflation pushes agricultural expansion, irrigation, & fertilizer upward
    if f_inf > 0.06:
        ag_exp = min(0.03, ag_exp + 0.006)
        irrig = min(0.90, irrig + 0.04)
        fert = min(0.95, fert + 0.05)
    elif gdp_pc_kusd > 15.0:
        ag_exp = max(-0.01, ag_exp - 0.002)

    return {
        "carbon_tax_usd_tco2": ctax,
        "energy_invest_weights": w_e.tolist(),
        "clean_subsidy_rate": clean_sub,
        "fossil_subsidy_rate": fos_sub,
        "desulfurization_rate": desulf,
        "ag_expansion_rate": ag_exp,
        "irrigation_intensity": irrig,
        "fertilizer_intensity": fert,
        "adaptation_invest_rate": adapt,
    }


def _heuristic_cop_round1_json(state: SocioEconState, b: int) -> dict[str, Any]:
    persona = state.nation_personas[b]
    depr = float(state.history_nation["disaster_depr"][b][-1]) if state.history_nation["disaster_depr"][b] else 0.0
    hw = float(state.history_nation["heatwave_days"][b][-1]) if state.history_nation["heatwave_days"][b] else 0.0
    w_b = float(state.bargaining_power_w[b])

    if persona == "climate_cooperative":
        ndc = 0.42
        cbam = True
        fin = 0.012 if w_b >= 0.08 else 0.002
        sai = 0.0
        ban = True
        stmt = "Committed to deep mitigation and CBAM tariff alignment."
    elif persona == "technocratic_adapt":
        ndc = 0.28 + 2.0 * depr
        cbam = w_b >= 0.08 or depr > 0.01
        fin = 0.008 if w_b >= 0.10 else 0.002
        sai = 1.5 if hw > 25.0 else 0.0
        ban = hw <= 25.0
        stmt = "Prioritizing resilient adaptation alongside structured decarbonization."
    elif persona == "industrial_lobby":
        ndc = 0.05
        cbam = False
        fin = 0.001
        sai = 0.0
        ban = True
        stmt = "Protecting domestic industrial competitiveness and affordable energy."
    else:  # growth_populist
        ndc = 0.12 + 1.5 * depr
        cbam = False
        fin = 0.0
        sai = 2.5 if hw > 20.0 else 0.0
        ban = hw <= 20.0
        stmt = "Short-term growth and household price stability remain top priority."

    return {
        "ndc_target_frac": ndc,
        "join_cbam": cbam,
        "climate_finance_rate": fin,
        "sai_so2_tg_yr": sai,
        "sai_moratorium_vote": ban,
        "statement": stmt,
    }


def _heuristic_cop_round2_json(
    state: SocioEconState,
    b: int,
    round1_proposals: list[dict[str, Any]],
) -> dict[str, Any]:
    r1 = dict(round1_proposals[b])
    w_arr = state.bargaining_power_w
    ranked = [int(i) for i in np.argsort(-w_arr)]
    top_cbam_w = sum(float(w_arr[i]) for i in ranked[: min(4, len(ranked))] if bool(round1_proposals[i].get("join_cbam", False)))
    # Bandwagoning under CBAM club pressure when major powers form strong coalition
    if not bool(r1.get("join_cbam", False)) and top_cbam_w >= 0.38 and float(w_arr[b]) < 0.18:
        r1["join_cbam"] = True
        r1["ndc_target_frac"] = min(0.85, float(r1.get("ndc_target_frac", 0.10)) + 0.12)
        r1["statement"] = "Joining CBAM club due to major-power trade coalition pressure."
    # Peer pressure from high-compliance major powers
    top_comp = float(np.mean([state.nation_ndc_compliance[i] for i in ranked[: min(2, len(ranked))]]))
    if top_comp > 0.75:
        r1["ndc_target_frac"] = float(r1.get("ndc_target_frac", 0.10)) + 0.05
    return r1


def _apply_domestic_json(proposed: NationalPolicyLevers, b: int, obj: dict[str, Any]) -> None:
    for attr in (
        "carbon_tax_usd_tco2",
        "clean_subsidy_rate",
        "fossil_subsidy_rate",
        "desulfurization_rate",
        "ag_expansion_rate",
        "irrigation_intensity",
        "fertilizer_intensity",
        "adaptation_invest_rate",
    ):
        if attr in obj:
            try:
                getattr(proposed, attr)[b] = float(obj[attr])
            except (TypeError, ValueError):
                pass
    w_raw = obj.get("energy_invest_weights")
    if isinstance(w_raw, (list, tuple)) and len(w_raw) == 4:
        for j in range(4):
            try:
                proposed.energy_invest_weights[b, j] = float(w_raw[j])
            except (TypeError, ValueError):
                pass
    b_raw = obj.get("budget_weights")
    if isinstance(b_raw, (list, tuple)) and len(b_raw) == 5:
        for j in range(5):
            try:
                proposed.budget_weights[b, j] = float(b_raw[j])
            except (TypeError, ValueError):
                pass


def _apply_cop_json(proposed: NationalPolicyLevers, b: int, obj: dict[str, Any]) -> None:
    for attr in ("ndc_target_frac", "climate_finance_rate", "sai_so2_tg_yr"):
        if attr in obj:
            try:
                getattr(proposed, attr)[b] = float(obj[attr])
            except (TypeError, ValueError):
                pass
    if "join_cbam" in obj:
        proposed.join_cbam[b] = bool(obj["join_cbam"])
    if "sai_moratorium_vote" in obj:
        proposed.sai_moratorium_vote[b] = bool(obj["sai_moratorium_vote"])


def evaluate_governance_cycle(
    state: SocioEconState,
    cfg: Any,
    *,
    year_idx: int,
    backend: LocalGemmaBackend | None = None,
) -> NationalPolicyLevers:
    """Execute Annual Domestic (and when due, 2-Round Quadrennial COP) Policy Inference.

    Returns an unprojected ``NationalPolicyLevers`` instance which ``step_socioecon_annual``
    immediately feeds through hardcoded ``project_policy_levers`` Pi_U.
    """
    k = state.n_nations
    proposed = clone_policy_levers(state.levers)
    if k <= 0:
        return proposed

    gov_mode = str(getattr(cfg, "governance_mode", "heuristic") or "heuristic").strip().lower()
    dom_p = max(1, int(getattr(cfg, "domestic_period_yr", 1)))
    cop_p = max(1, int(getattr(cfg, "cop_period_yr", 4)))
    seed = int(getattr(cfg, "gemma_seed", 42))
    model_path = str(getattr(cfg, "gemma_model_path", "") or "")

    if backend is None:
        backend = LocalGemmaBackend(gov_mode, model_path, seed)

    # 1. Update myopic voter approval & electoral persona turnover (Healy & Malhotra, 2009)
    turned_over = update_myopic_voter_approval(state, year_idx=year_idx, seed=seed)

    # 2. Annual domestic cycle
    last_dom_prompts: list[str] = []
    if year_idx % dom_p == 0 or year_idx == 1:
        for b in range(k):
            p_dom = build_domestic_prompt(state, b)
            last_dom_prompts.append(p_dom)
            obj = backend.infer_json(p_dom, DOMESTIC_JSON_SCHEMA)
            if obj is None or not all(req in obj for req in DOMESTIC_JSON_SCHEMA["required"]):
                obj = _heuristic_domestic_json(state, b)
            _apply_domestic_json(proposed, b, obj)

    # 3. Quadrennial 2-round COP Summit cycle
    cop_ran = False
    r2_prompts: list[str] = []
    if year_idx % cop_p == 0:
        cop_ran = True
        r1_list: list[dict[str, Any]] = []
        for b in range(k):
            p_r1 = build_cop_round1_prompt(state, b)
            obj_r1 = backend.infer_json(p_r1, COP_JSON_SCHEMA)
            if obj_r1 is None or not all(req in obj_r1 for req in COP_JSON_SCHEMA["required"]):
                obj_r1 = _heuristic_cop_round1_json(state, b)
            r1_list.append(obj_r1)

        for b in range(k):
            p_r2 = build_cop_round2_prompt(state, b, r1_list)
            r2_prompts.append(p_r2)
            obj_r2 = backend.infer_json(p_r2, COP_JSON_SCHEMA)
            if obj_r2 is None or not all(req in obj_r2 for req in COP_JSON_SCHEMA["required"]):
                obj_r2 = _heuristic_cop_round2_json(state, b, r1_list)
            _apply_cop_json(proposed, b, obj_r2)

    state.last_governance_year = int(year_idx)
    state.governance_meta.update({
        "mode": gov_mode,
        "backend_used": backend.backend_used,
        "model_path": model_path,
        "seed": seed,
        "fallback_count": int(backend.fallback_count),
        "inference_calls": int(backend.inference_calls),
        "last_cop_year": int(year_idx) if cop_ran else int(state.governance_meta.get("last_cop_year", -1)),
        "last_turnovers": turned_over,
        "last_cop_r2_prompt_sample": r2_prompts[0] if r2_prompts else str(state.governance_meta.get("last_cop_r2_prompt_sample", "")),
        "power_weights": tuple(getattr(cfg, "power_weights", (0.50, 0.35, 0.15))),
    })
    return proposed


def make_governance_callback(cfg: Any):
    """Create a stateful governance callback caching the local Gemma runtime across years."""
    backend = LocalGemmaBackend(
        str(getattr(cfg, "governance_mode", "heuristic")),
        str(getattr(cfg, "gemma_model_path", "")),
        int(getattr(cfg, "gemma_seed", 42)),
    )

    def _cb(state: SocioEconState, *, year_idx: int) -> NationalPolicyLevers:
        return evaluate_governance_cycle(state, cfg, year_idx=year_idx, backend=backend)

    return _cb
