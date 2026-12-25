#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the Official AOBA Model Homepage (`/`) and KaTeX-Rendered Model
Documentation Reader (`/docs/`) for `aoba-esm.dev`, alongside `/textbook/`.

Security & Cloudflare Pages invariants:
  - Zero third-party Python dependencies beyond `markdown-it-py` + Python stdlib.
  - 100% build-time KaTeX math compilation (`trust: false`, `throwOnError: true`).
  - Zero inline `<script>` tags and zero inline `on*=` event attributes across all
    generated HTML files (`site/index.html`, `site/docs/index.html`, `site/docs/pages/*.html`).
  - Every generated file stays well below Cloudflare Pages' 25 MiB limit.
  - Source specification files (`docs/formulation*.md`) are treated strictly as read-only.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import urllib.parse
from pathlib import Path
from typing import Callable

from markdown_it import MarkdownIt

HTTPS = "https" + "://"
DOI_ID = "10.21203/rs.3.rs-12146859/v1"
PREPRINT_URL = f"{HTTPS}doi.org/{DOI_ID}"
SITE_CANONICAL = f"{HTTPS}aoba-esm.dev"

def _read_aoba_version(repo_root: Path) -> str:
    """Read AOBA semantic version from src/aoba/_version.py using stdlib regex only."""
    ver_file = repo_root / "src" / "aoba" / "_version.py"
    if ver_file.is_file():
        m = re.search(r'__version__\s*=\s*"([^"]+)"', ver_file.read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    return "3.3.1"


# Ordered to match AOBA Studio Tab 7 ("Model Documentation") primary items first,
# followed by extended benchmarks, tutorial, roadmap, and development history.
DOC_SPECS: tuple[dict, ...] = (
    {
        "id": "formulation",
        "category": "core",
        "badge": "12 Chapters · Full PDE/Physics Spec",
        "ja": {
            "rel_path": "docs/formulation_ja.md",
            "title": "数理定式化モデル記述書 (全12章)",
            "short": "数理定式化 (全12章)",
            "desc": "SCVT 非静力学大気・埋め込み CRM・OSSP・放射・2モーメント微物理・発雷・自律 EEO 陸面・3D z* 海洋・EVP-ITD 海氷・FlexPFT BGC・大気化学・564 パラメータの完全支配方程式仕様書。",
        },
        "en": {
            "rel_path": "docs/formulation.md",
            "title": "Mathematical Formulation (12 Chapters)",
            "short": "Formulation (12 Ch.)",
            "desc": "Complete governing equations for SCVT nonhydrostatic dynamics, embedded 3D CRM, OSSP, radiation, 6-class 2M microphysics, lightning, EEO land, 3D z* OGCM, EVP-ITD sea ice, FlexPFT BGC, and chemistry.",
        },
    },
    {
        "id": "formulation_hesm",
        "category": "core",
        "badge": "2-Layer HESM · Socioeconomics & Gemma 4",
        "ja": {
            "rel_path": "docs/formulation_hesm_ja.md",
            "title": "HESM 社会経済・AI国家定式化",
            "short": "HESM 社会経済定式化",
            "desc": "球面ボロノイ国家分割・3コーホート人口重力移住・4経路物理損害・Wright学習曲線6電源・Π_U単体保存射影と、事前知識注入なしローカル Gemma 4 国家内閣・多ラウンド国際サミットの完全数理定式化。",
        },
        "en": {
            "rel_path": "docs/formulation_hesm.md",
            "title": "HESM Socioeconomics & AI Governance",
            "short": "HESM Formulation",
            "desc": "Exact conservation GPU macroeconomic core (geodesic nations, demographics, physical damages, 6-source power grid, KKT simplex projection) coupled to unprimed local Gemma 4 cabinets and COP summits.",
        },
    },
    {
        "id": "configurations",
        "category": "core",
        "badge": "Presets · OSSP & Multi-GPU Guide",
        "ja": {
            "rel_path": "docs/configurations_ja.md",
            "title": "実験構成例 (Configurations)",
            "short": "実験構成例",
            "desc": "13 本の標準 TOML プリセット（CMIP7 DECK・段階スピンアップ・オフライン深海加速・古気候・系外惑星・HESM）および OSSP・GPU メモリ運用指針。",
        },
        "en": {
            "rel_path": "docs/configurations.md",
            "title": "Experiment Configurations",
            "short": "Configurations",
            "desc": "Guide to the 13 ready-to-run TOML presets (CMIP7 DECK, multi-stage spin-up, offline OGCM acceleration, paleoclimate, exoplanets, HESM), OSSP tuning, and GPU memory scaling.",
        },
    },
    {
        "id": "architecture",
        "category": "core",
        "badge": "79 Modules · 259 GPU Kernels · Citations",
        "ja": {
            "rel_path": "docs/architecture_ja.md",
            "title": "アーキテクチャ ＆ 根拠文献",
            "short": "アーキテクチャ＆文献",
            "desc": "全モジュール構成、259 個の単一ソース融合 Metal/CUDA カーネル設計、計算パイプライン、および各物理・生態・経済スキームの原著根拠文献トレーサビリティ一覧。",
        },
        "en": {
            "rel_path": "docs/architecture.md",
            "title": "Architecture & Literature Traceability",
            "short": "Architecture & Refs",
            "desc": "System module map, 259 single-source fused Metal/CUDA GPU kernels, coupling pipeline, and primary peer-reviewed literature traceability across every physical and socioeconomic scheme.",
        },
    },
    {
        "id": "readme",
        "category": "core",
        "badge": "Overview · Design Philosophy",
        "ja": {
            "rel_path": "README_ja.md",
            "title": "概要・クイックスタート (README)",
            "short": "モデル概要 (README)",
            "desc": "AOBA の科学的動機・最小境界条件からの創発思想・主要機能ハイライト・ディレクトリ構成・uv 2コマンド起動ガイド。",
        },
        "en": {
            "rel_path": "README.md",
            "title": "Overview & Quick Start (README)",
            "short": "Overview (README)",
            "desc": "Scientific motivation, ab initio minimal-boundary design philosophy, subsystem overview, repository structure, and zero-Python uv quick start.",
        },
    },
    {
        "id": "performance",
        "category": "guides",
        "badge": "A100 21.0 SYPD · M4 Pro 4.30 SYPD · RCE",
        "ja": {
            "rel_path": "docs/performance_ja.md",
            "title": "計算性能・RCE 検証・結合気候評価",
            "short": "計算性能・結合気候評価",
            "desc": "3D CRM 放射対流平衡（Yanase et al. 2020 レジーム検証）、産業革命前結合気候（大気・海洋・海氷・PFTフリー EEO 生物圏・OSSP 保存性スコアカード）の観測比較評価、および NVIDIA A100 / Apple M4 Pro 実測スループット解析。",
        },
        "en": {
            "rel_path": "docs/performance.md",
            "title": "Performance, RCE & Coupled Climate Evaluation",
            "short": "Performance & Climate",
            "desc": "3D CRM radiative-convective equilibrium validation (Yanase et al. 2020 regime), coupled pre-industrial evaluation (atmosphere, ocean, sea ice, PFT-free EEO biosphere, and OSSP conservation scorecard), and measured NVIDIA A100 / Apple M4 Pro throughput.",
        },
    },
    {
        "id": "tutorial",
        "category": "guides",
        "badge": "5-Minute Walkthrough · AOBA Studio",
        "ja": {
            "rel_path": "TUTORIAL_ja.md",
            "title": "ハンズオン・チュートリアル",
            "short": "チュートリアル",
            "desc": "初回セットアップから AOBA Studio の 7 地球儀リアルタイム監視、ノート PC 教育モード、プリセット実験までの 5 分間ステップバイステップ入門。",
        },
        "en": {
            "rel_path": "TUTORIAL.md",
            "title": "Hands-On Tutorial",
            "short": "Tutorial",
            "desc": "5-minute interactive walkthrough covering bootstrap, AOBA Studio's live 7-globe monitor, laptop Education Mode, and preset climate experiments.",
        },
    },
    {
        "id": "rce_gallery",
        "category": "guides",
        "badge": "6 Videos · ARM · RCRM · ORM",
        "ja": {
            "rel_path": "docs/rce_gallery_ja.md",
            "title": "RCE・理想化海洋シミュレーション動画",
            "short": "RCE・海洋動画",
            "desc": "公式 YouTube (@aoba-esm) 公開の大気 RCE（AG6 / AG8 / 直接雲解像 5 km）と海洋二重循環（OG7 / OG9）動画集。SP の親格子–CRM 役割分担、Glevel 別表現差、SP なし直接雲解像計算を解説。",
        },
        "en": {
            "rel_path": "docs/rce_gallery.md",
            "title": "RCE & Ocean Simulation Videos",
            "short": "RCE & Ocean Videos",
            "desc": "Official YouTube (@aoba-esm) gallery of atmospheric RCE (AG6, AG8, and direct 5 km cloud-resolving) and ocean double-gyre (OG7 vs. OG9) animations with SP host–CRM role explanations.",
        },
    },
    {
        "id": "roadmap",
        "category": "guides",
        "badge": "Milestones & Future Extensions",
        "ja": {
            "rel_path": "docs/roadmap_ja.md",
            "title": "開発ロードマップ",
            "short": "開発ロードマップ",
            "desc": "AOBA の中長期開発計画、検証ベンチマーク拡充、高解像度渦・雲解像実験および将来拡張マイルストーン。",
        },
        "en": {
            "rel_path": "docs/roadmap.md",
            "title": "Development Roadmap",
            "short": "Roadmap",
            "desc": "Medium- and long-term scientific milestones, validation suites, eddy/cloud-resolving scaling targets, and planned model extensions.",
        },
    },
    {
        "id": "development_history",
        "category": "guides",
        "badge": "Engineering Log (English)",
        "single_lang": "en",
        "ja": {
            "rel_path": "docs/development_history.md",
            "title": "開発履歴・変更記録 (EN)",
            "short": "開発履歴 (EN)",
            "desc": "初期プロトタイプから v3.3.1（259 GPU カーネル・OSSP・3D 海洋 B–C・EEO 陸面・2層 HESM）に至る技術的進化と設計判断の詳細記録（英語）。",
        },
        "en": {
            "rel_path": "docs/development_history.md",
            "title": "Development History & Changelog",
            "short": "Development History",
            "desc": "Chronological engineering log documenting architectural milestones, numerical stability refinements, GPU kernel optimizations, and human–AI collaborative development up to v3.3.1.",
        },
    },
)

# Lookup table mapping relative markdown paths found in repo docs -> (doc_id, lang | None)
MD_LINK_ROUTES: dict[str, tuple[str, str]] = {
    "formulation_ja.md": ("formulation", "ja"),
    "docs/formulation_ja.md": ("formulation", "ja"),
    "formulation.md": ("formulation", "en"),
    "docs/formulation.md": ("formulation", "en"),
    "formulation_hesm_ja.md": ("formulation_hesm", "ja"),
    "docs/formulation_hesm_ja.md": ("formulation_hesm", "ja"),
    "formulation_hesm.md": ("formulation_hesm", "en"),
    "docs/formulation_hesm.md": ("formulation_hesm", "en"),
    "configurations_ja.md": ("configurations", "ja"),
    "docs/configurations_ja.md": ("configurations_ja_alias", "ja"),
    "configurations.md": ("configurations", "en"),
    "docs/configurations.md": ("configurations", "en"),
    "architecture_ja.md": ("architecture", "ja"),
    "docs/architecture_ja.md": ("architecture", "ja"),
    "architecture.md": ("architecture", "en"),
    "docs/architecture.md": ("architecture", "en"),
    "performance_ja.md": ("performance", "ja"),
    "docs/performance_ja.md": ("performance", "ja"),
    "performance.md": ("performance", "en"),
    "docs/performance.md": ("performance", "en"),
    "roadmap_ja.md": ("roadmap", "ja"),
    "docs/roadmap_ja.md": ("roadmap", "ja"),
    "roadmap.md": ("roadmap", "en"),
    "docs/roadmap.md": ("roadmap", "en"),
    "development_history.md": ("development_history", "en"),
    "docs/development_history.md": ("development_history", "en"),
    "TUTORIAL_ja.md": ("tutorial", "ja"),
    "TUTORIAL.md": ("tutorial", "en"),
    "rce_gallery_ja.md": ("rce_gallery", "ja"),
    "docs/rce_gallery_ja.md": ("rce_gallery", "ja"),
    "rce_gallery.md": ("rce_gallery", "en"),
    "docs/rce_gallery.md": ("rce_gallery", "en"),
    "README_ja.md": ("readme", "ja"),
    "README.md": ("readme", "en"),
}
MD_LINK_ROUTES["docs/configurations_ja.md"] = ("configurations", "ja")

ARCH_FIGURES: tuple[dict, ...] = (
    {
        "id": "overview",
        "src": "assets/fig_01_aoba_overview.svg",
        "doc_hash_ja": "1-モデル構成基礎物理定数暦法軌道日射幾何",
        "doc_hash_en": "1-system-architecture-physical-constants-calendar--orbital-solar-geometry",
        "tab_ja": "1. 全体結合系",
        "tab_en": "1. Coupled System",
        "title_ja": "AOBA v3.2.0 人間–地球システム全体結合アーキテクチャ",
        "title_en": "AOBA v3.2.0 Coupled Human–Earth System Architecture",
        "caption_ja": "最小限の外部地理境界条件（Earth2014 地形・海底地形、任意の鉱物土性、太陽軌道）から、大気・3D CRM・OSSP・自律 EEO 陸面・3D 海洋・海氷・物質循環・内生社会経済（HESM）が厳密保存フラックスで結合する全体像。",
        "caption_en": "End-to-end flux-conservative coupling uniting the SCVT host atmosphere, embedded 3D CRM, OSSP surrogates, EEO land biosphere, 3D z* ocean, EVP-ITD sea ice, biogeochemistry, and HESM socioeconomics from minimal boundary conditions.",
    },
    {
        "id": "grid",
        "src": "assets/fig_02_grid_staggering.svg",
        "doc_hash_ja": "2-空間離散化scvt-ボロノイ親格子埋め込み-crm鉛直-stf-座標",
        "doc_hash_en": "2-spatial-discretization-scvt-voronoi-host-embedded-crm--vertical-stf-coordinate",
        "tab_ja": "2. SCVT 格子・鉛直配置",
        "tab_en": "2. SCVT & Vertical Grid",
        "title_ja": "球面重心ボロノイ格子（SCVT）・埋め込み 3D CRM・Charney–Phillips 鉛直配置",
        "title_en": "Icosahedral SCVT Host Mesh, Embedded 3D CRM & Charney–Phillips Staggering",
        "caption_ja": "極特異点を持たない準一様球面重心ボロノイ親格子（Glevel 4〜8+）、各コラム内の周期 3D 雲解像モデル（CRM）、および平滑化地形追従座標（STF）・Charney–Phillips 鉛直配置（上端最大 90 km）。",
        "caption_en": "Pole-free quasi-uniform icosahedral Voronoi host mesh (Glevel 4–8+), periodic 3D CRM domain per host column, and height-smoothed terrain-following Charney–Phillips vertical staggering up to 90 km.",
    },
    {
        "id": "ossp",
        "src": "assets/fig_8b_atmos_ac_ossp.svg",
        "doc_hash_ja": "8-全球非静力学-scvt-力学埋め込み-crm重力波抵抗sp-結合ossp",
        "doc_hash_en": "8-global-nonhydrostatic-scvt-dynamics-embedded-crm-gravity-wave-drag--sp-coupling",
        "tab_ja": "3. A–C 力学 ＆ OSSP",
        "tab_en": "3. A–C Dynamics & OSSP",
        "title_ja": "Helmholtz 結合 A–C 非静力学コアと事前学習不要オンライン自己蒸留（OSSP）",
        "title_en": "Helmholtz-Coupled A–C Nonhydrostatic Core & Zero-Pretraining OSSP",
        "caption_ja": "五角形セル渦度ノイズを抑えつつ C-grid 重力波分散を保つ Helmholtz A–C 力学と、認識的不確実性誘導の教師 CRM/放射から GPU 上でリアルタイム蒸留・厳密保存射影を行う OSSP パイプライン。",
        "caption_en": "Helmholtz-blended A–C momentum eliminating pentagon vorticity modes alongside Online Surrogate Superparameterization (OSSP) with dual-zone GPU replay buffers and machine-precision conservation closure.",
    },
    {
        "id": "radiation",
        "src": "assets/fig_03_radiation_schemes.svg",
        "doc_hash_ja": "4-大気放射伝達選択制スキーム-rad_scheme3d-ticaサブコラム雲重複",
        "doc_hash_en": "4-atmospheric-radiative-transfer-selectable-schemes-rad_scheme-3d-tica--subcolumn-cloud-overlap",
        "tab_ja": "4. 放射伝達・3D-TICA",
        "tab_en": "4. Radiation & 3D-TICA",
        "title_ja": "選択式放射伝達階層（RRTMGP 240 g点）と 3D 傾斜独立コラム近似（3D-TICA）",
        "title_en": "Selectable Radiative Transfer Hierarchy (RRTMGP) & 3D-TICA Cloud Overlap",
        "caption_ja": "解析 4 バンド・CKD から HITRAN/MT_CKD 準拠 240 g点 RRTMGP までの統一放射ソルバ、3D 傾斜太陽経路（3D-TICA）、および雲・エアロゾル・オゾン・中間圏非 LTE 放射結合。",
        "caption_en": "Unified radiative transfer spanning fast 4-band and CKD up to 240 g-point RRTMGP (128 LW + 112 SW) with 3D Tilted Independent Column Approximation (3D-TICA) and aerosol/cloud/ozone coupling.",
    },
    {
        "id": "microphysics",
        "src": "assets/fig_04_microphysics_convection.svg",
        "doc_hash_ja": "5-雲微物理選択制スキーム-microphysics_scheme非誘導帯電落雷lno_x超高層発光現象-tle",
        "doc_hash_en": "5-cloud-microphysics-selectable-schemes-microphysics_scheme-non-inductive-lightning--lno_x--upper-atmospheric-tles",
        "tab_ja": "5. 2M 微物理・発雷",
        "tab_en": "5. 2M Microphysics & Lightning",
        "title_ja": "6クラス2モーメント雲微物理・非誘導着氷帯電・雷放電 LNOx・超高層発光現象（TLE）",
        "title_en": "6-Class 2-Moment Cloud Microphysics, Non-Inductive Lightning, LNOx & TLEs",
        "caption_ja": "水蒸気・雲水・雲氷・雨・雪・霰の2モーメント微物理、自然エアロゾル CCN/INP 活性化、霰–氷晶衝突による非誘導電荷分離・3D ポアソン電場放電・LNOx 生成・中間圏スプライト/エルブス診断。",
        "caption_en": "Two-moment six-class mixed-phase microphysics with natural CCN/INP activation, riming-driven non-inductive charge separation, 3D Poisson lightning discharge, LNOx production, and mesospheric TLE diagnostics.",
    },
    {
        "id": "land",
        "src": "assets/fig_05_land_maml_eeo.svg",
        "doc_hash_ja": "7-陸面過程自律-2-葉-c_3c_4-eeo-生態系土壌水文陸域-cn山火事湖沼河川流路lulcc",
        "doc_hash_en": "7-land-surface-autonomous-two-leaf-c_3c_4-eeo-biosphere-soil-hydrology-terrestrial-cn-wildfire-lakes-rivers--lulcc",
        "tab_ja": "6. 自律 EEO 陸面・MAML",
        "tab_en": "6. EEO Biosphere & MAML",
        "title_ja": "PFT フリー Two-Leaf C3/C4 生態進化最適性（EEO）植生・MAML 地形タイル・陸域 C/N/火災",
        "title_en": "PFT-Free Two-Leaf C3/C4 EEO Biosphere, MAML Orographic Tiles & C/N/Fire",
        "caption_ja": "経験的植生マップ（PFT表）を一切使わず、最小費用気孔最適性 χ・光合成協調 Vcmax/Jmax・熱順化・Lambert-W0 LAI・管束水力樹冠高から地球の植生帯と Köppen 気候帯を自律創発。",
        "caption_en": "Autonomous emergence of global biomes without PFT lookup tables via Prentice least-cost stomatal optimality, photosynthetic coordination, thermal acclimation, MAML subgrid tiles, 5-layer permafrost C/N, and SPITFIRE.",
    },
    {
        "id": "ocean_bgc",
        "src": "assets/fig_06_ocean_ice_bgc.svg",
        "doc_hash_ja": "9-海洋循環-ocean_mode独立高解像海洋波浪evpitd-海氷flexpft-海洋-bgc",
        "doc_hash_en": "9-ocean-circulation-ocean_mode-independent-fine-ocean-surface-waves-evpitd-sea-ice--flexpft-marine-bgc",
        "tab_ja": "7. 海氷・FlexPFT 海洋 BGC",
        "tab_en": "7. Sea Ice & FlexPFT BGC",
        "title_ja": "5カテゴリー EVP-ITD 海氷・総エンタルピー結合器・10トレーサ FlexPFT 海洋物質循環",
        "title_en": "5-Category EVP-ITD Sea Ice, Enthalpy Coupler & 10-Tracer FlexPFT Marine BGC",
        "caption_ja": "ボロノイ弾粘塑性レオロジーと Bitz–Lipscomb 多層熱力学・SNICAR 積雪・融解池を備えた海氷モデル、および連続粒径 FlexPFT 植物プランクトン・溶存鉄リガンド・mocsy 2.0 炭酸系・O2/OMZ 海洋 BGC。",
        "caption_en": "Voronoi 24-subcycle EVP sea-ice rheology with 5-category ITD and mushy enthalpy thermodynamics coupled to 10-tracer continuous-size FlexPFT marine biogeochemistry, prognostic dissolved Fe, mocsy 2.0 carbonate, and O2/OMZ.",
    },
    {
        "id": "ocean_dyn",
        "src": "assets/fig_9b_ocean_3d_dynamics.svg",
        "doc_hash_ja": "9-海洋循環-ocean_mode独立高解像海洋波浪evpitd-海氷flexpft-海洋-bgc",
        "doc_hash_en": "9-ocean-circulation-ocean_mode-independent-fine-ocean-surface-waves-evpitd-sea-ice--flexpft-marine-bgc",
        "tab_ja": "8. 3D z* B–C 海洋力学",
        "tab_en": "8. 3D z* B–C Ocean Core",
        "title_ja": "独立細格子 3D z* ボロノイ OGCM（沿岸厳密 Helmholtz 結合 B–C 格子・512 順圧サブステップ）",
        "title_en": "Independent Fine-Grid 3D z* Voronoi OGCM (Coastal-Exact Helmholtz B–C Grid)",
        "caption_ja": "大気とは独立した高解像度ボロノイ海洋格子（OG7 約56 km, 64層, 部分海底ステップ）、We随伴二重頂点コリオリ B–C 結合、Roquet EOS、スケール適応 GM90+Redi、KPP+内部潮汐混合、オフライン深海スピンアップ加速。",
        "caption_en": "Independent fine Voronoi ocean mesh (OG7 ~56 km, 64 z* levels, partial bottom steps) with coastal-exact Helmholtz B–C Coriolis, 512-substep GFB free surface, Roquet EOS, scale-aware GM90+Redi, and offline spin-up acceleration.",
    },
    {
        "id": "planetary",
        "src": "assets/fig_07_biogeochem_planetary.svg",
        "doc_hash_ja": "10-大気化学-o3_mode自然火山人為エアロゾル炭素微量気体循環-co2_mode水安定同位体",
        "doc_hash_en": "10-atmospheric-chemistry-o3_mode-naturalvolcanicanthropogenic-aerosols-carbon--trace-gas-cycles-co2_mode--water-isotopes",
        "tab_ja": "9. 大気化学・氷床・惑星",
        "tab_en": "9. Chemistry, Ice & Planets",
        "title_ja": "成層圏・中間圏光化学、炭素・メタン・水同位体循環、SIA 動的氷床、古気候・系外惑星プリセット",
        "title_en": "Stratosphere–Mesosphere Chemistry, C/CH4/Isotope Cycles, Dynamic Ice Sheets & Exoplanets",
        "caption_ja": "3D Chapman+HOx/NOx/ClOx オゾン光化学、90 km 中間圏非 LTE・夜光雲、安定水同位体（H218O, HDO）、SIA 動的氷床、ミランコビッチ軌道・珪酸塩風化、および全球凍結・潮汐固定系外惑星プリセット。",
        "caption_en": "Prognostic 3D ozone & 90 km mesosphere non-LTE physics, closed C/N/CH4/N2O and H218O/HDO water-isotope cycles, Glen-law SIA dynamic ice sheets, Milankovitch orbital forcing, and Snowball/tidally locked exoplanet presets.",
    },
)


def github_slugify(raw_heading_html: str, math_slug_map: dict[str, str]) -> str:
    """Produce a GitHub-compatible anchor slug matching `#...` links in `docs/formulation*.md`."""
    s = raw_heading_html
    for token, plain_tex in math_slug_map.items():
        if token in s:
            s = s.replace(token, plain_tex)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s).strip().lower()
    s = re.sub(r"[^\w\s-]", "", s, flags=re.UNICODE)
    s = s.replace(" ", "-")
    return s or "section"


def humanize_heading_text(raw_heading_html: str, math_display_map: dict[str, str]) -> str:
    """Clean plain-text heading label for the sidebar TOC."""
    s = raw_heading_html
    for token, ptxt in math_display_map.items():
        if token in s:
            s = s.replace(token, ptxt)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s).strip()
    return re.sub(r"\s+", " ", s)


def _rewrite_doc_html(
    raw_html: str,
    rendered_math: dict[str, str],
    math_raw_tex: dict[str, str],
    github_repo: str,
) -> tuple[str, list[dict], str]:
    """Enhance rendered Markdown HTML with GitHub-compatible heading IDs, TOC tree,
    responsive tables, rewritten asset/cross-doc links, and pre-rendered KaTeX blocks."""
    math_slug_map: dict[str, str] = {}
    math_display_map: dict[str, str] = {}
    for k, tex in math_raw_tex.items():
        unwrapped = re.sub(r"\\(?:mathrm|mathbf|mathcal|operatorname|text)\{([^}]*)\}", r"\1", tex)
        math_slug_map[k] = unwrapped
        clean_disp = unwrapped.replace("\\_", "_").replace("\\", "")
        clean_disp = re.sub(r"[{}]", "", clean_disp)
        math_display_map[k] = clean_disp

    used_ids: dict[str, int] = {}
    used_eq_ids: set[str] = set()
    toc_tree: list[dict] = []
    doc_h1_title = ""

    def _alloc_id(base_slug: str) -> str:
        if base_slug not in used_ids:
            used_ids[base_slug] = 0
            return base_slug
        used_ids[base_slug] += 1
        return f"{base_slug}-{used_ids[base_slug]}"

    def _replace_heading(m: re.Match[str]) -> str:
        nonlocal doc_h1_title
        lvl = int(m.group(1))
        inner = m.group(2).strip()
        slug = _alloc_id(github_slugify(inner, math_slug_map))
        label = humanize_heading_text(inner, math_display_map)
        if lvl == 1 and not doc_h1_title:
            doc_h1_title = label
        if lvl == 2:
            toc_tree.append({"id": slug, "title": label, "subs": []})
        elif lvl == 3:
            if toc_tree:
                toc_tree[-1]["subs"].append({"id": slug, "title": label})
            else:
                toc_tree.append({"id": slug, "title": label, "subs": []})
        anchor_btn = (
            f'<a class="heading-permalink no-print" href="#{html.escape(slug)}" '
            f'aria-label="セクションリンク">#</a>'
            if lvl in (2, 3, 4)
            else ""
        )
        return f'<h{lvl} id="{html.escape(slug)}">{inner}{anchor_btn}</h{lvl}>'

    body = re.sub(r"<h([1-6])>([\s\S]*?)</h\1>", _replace_heading, raw_html)

    # Wrap tables in horizontal scroll containers
    body = re.sub(r"<table>([\s\S]*?)</table>", r'<div class="table-wrap"><table>\1</table></div>', body)

    # Normalize image paths (`assets/...`, `../assets/...`, `docs/assets/...` -> `../assets/...`)
    def _fix_img_tag(m: re.Match[str]) -> str:
        tag = m.group(0)
        src_m = re.search(r'\bsrc="([^"]+)"', tag)
        if not src_m:
            return tag
        src = src_m.group(1).strip()
        new_src = src
        for prefix in ("docs/assets/", "../assets/", "./assets/", "assets/"):
            if src.startswith(prefix):
                new_src = "../assets/" + src[len(prefix):]
                break
        tag = tag.replace(f'src="{src}"', f'src="{new_src}"')
        if "loading=" not in tag:
            tag = tag[:-1] + ' loading="lazy">'
        if 'align="right"' in tag or "aoba_icon" in new_src:
            tag = tag.replace('align="right"', "")
            if "class=" not in tag:
                tag = tag[:-1] + ' class="doc-inline-icon">'
        else:
            if "class=" not in tag:
                tag = tag[:-1] + ' class="doc-zoomable-img">'
        return tag

    body = re.sub(r"<img\b[^>]*>", _fix_img_tag, body)

    # Rewrite cross-document Markdown links & repo code links
    def _fix_anchor_tag(m: re.Match[str]) -> str:
        full_open = m.group(0)
        href = m.group(1).strip()
        if href.startswith(("http://", "https://", "mailto:", "#")):
            if href.startswith(("http://", "https://")):
                if "target=" not in full_open:
                    return full_open[:-1] + ' target="_blank" rel="noopener">'
            return full_open

        path_part, hash_sep, frag_part = href.partition("#")
        clean_path = path_part.lstrip("./")
        frag_suffix = f"#{frag_part}" if hash_sep and frag_part else ""

        if clean_path.endswith("ESM_Textbook_AOBA.md"):
            new_href = f"../textbook/{frag_suffix}"
            return full_open.replace(f'href="{href}"', f'href="{html.escape(new_href)}"')

        if clean_path in MD_LINK_ROUTES:
            target_doc, target_lang = MD_LINK_ROUTES[clean_path]
            new_href = f"?doc={target_doc}&lang={target_lang}{frag_suffix}"
            extra = f' data-doc-link="{html.escape(target_doc)}" data-doc-lang="{html.escape(target_lang)}"'
            if frag_part:
                extra += f' data-doc-hash="{html.escape(frag_part)}"'
            replaced = full_open.replace(f'href="{href}"', f'href="{html.escape(new_href)}"')
            return replaced[:-1] + extra + ">"

        # Any other relative repository file link (e.g. `config/aoba_default.toml`, `src/aoba/...`)
        gh_url = f"{HTTPS}github.com/{github_repo}/blob/main/{clean_path}{frag_suffix}"
        replaced = full_open.replace(f'href="{href}"', f'href="{html.escape(gh_url)}"')
        if "target=" not in replaced:
            replaced = replaced[:-1] + ' target="_blank" rel="noopener">'
        return replaced

    body = re.sub(r'<a\b[^>]*\bhref="([^"]+)"[^>]*>', _fix_anchor_tag, body)

    # Expand pre-rendered KaTeX tokens
    math_token_pat = re.compile(r"<p>(MATHBLOCK\d{6,10}END)</p>|(MATH(?:BLOCK|SPAN)\d{6,10}END)")

    def _expand_math(m: re.Match[str]) -> str:
        key = m.group(1) or m.group(2)
        khtml = rendered_math.get(key)
        if khtml is None:
            return m.group(0)
        if key.startswith("MATHBLOCK"):
            raw_tex = math_raw_tex.get(key, "")
            tags = re.findall(r"\\tag\{([^}]+)\}", raw_tex)
            eq_tags = ",".join(tags)
            tex_preview = html.escape(raw_tex[:800])
            id_attr = ""
            if tags:
                cand_id = "eq-" + re.sub(r"[^a-zA-Z0-9_.-]+", "-", tags[0].strip()).strip("-")
                if cand_id and cand_id not in used_ids and cand_id not in used_eq_ids:
                    used_eq_ids.add(cand_id)
                    id_attr = f' id="{html.escape(cand_id)}"'
            tag_attr = f' data-eq-tags="{html.escape(eq_tags)}"' if eq_tags else ""
            return f'<div class="math-display"{id_attr}{tag_attr} data-tex="{tex_preview}">{khtml}</div>'
        return khtml

    body = math_token_pat.sub(_expand_math, body)
    return body, toc_tree, doc_h1_title


def audit_doc_fragment(variant_key: str, fragment_html: str, docs_dir: Path) -> None:
    """Strict build-time verification for each compiled documentation HTML fragment."""
    if "katex-error" in fragment_html:
        raise RuntimeError(f"[docs] Found katex-error in {variant_key}")
    for tok in ("MATHBLOCK", "MATHSPAN", "CODESTASH"):
        if tok in fragment_html:
            raise RuntimeError(f"[docs] Unexpanded {tok} token in {variant_key}")

    stripped_code = re.sub(r"<script\b[^>]*>[\s\S]*?</script>", "", fragment_html, flags=re.I)
    stripped_code = re.sub(r"<style\b[^>]*>[\s\S]*?</style>", "", stripped_code, flags=re.I)
    stripped_no_pre = re.sub(r"<pre[\s\S]*?</pre>", "", stripped_code, flags=re.I)
    stripped_no_pre = re.sub(r"<code[\s\S]*?</code>", "", stripped_no_pre, flags=re.I)
    inline_ev = re.findall(r"\son[a-z]+\s*=", stripped_no_pre, flags=re.I)
    if inline_ev:
        raise RuntimeError(f"[docs] Inline event handler found in {variant_key}: {inline_ev[:5]}")
    if re.search(r"<script\b", fragment_html, flags=re.I):
        raise RuntimeError(f"[docs] Unexpected <script> tag inside fragment {variant_key}")

    ids = set(re.findall(r'\bid="([^"]+)"', fragment_html))
    missing_anchors = [
        a for a in re.findall(r'href="#([^"]+)"', fragment_html)
        if urllib.parse.unquote(html.unescape(a)) not in ids and html.unescape(a) not in ids and a not in ids
    ]
    if missing_anchors:
        raise RuntimeError(f"[docs] Broken #anchor links in {variant_key}: {missing_anchors[:8]}")

    for img_src in re.findall(r'<img[^>]+src="([^"]+)"', fragment_html):
        if img_src.startswith(("data:", "http://", "https://")):
            continue
        resolved = (docs_dir / img_src).resolve()
        if not resolved.is_file() or resolved.stat().st_size == 0:
            raise RuntimeError(f"[docs] Missing image {img_src} (resolved: {resolved}) in {variant_key}")


DOCS_CSS = r"""
@font-face {
  font-family: "IBM Plex Math";
  src: url("https://cdn.jsdelivr.net/npm/@ibm/plex-math@1.1.0/fonts/complete/woff2/IBMPlexMath-Regular.woff2") format("woff2");
  font-weight: 400;
  font-style: normal;
  font-display: swap;
}
:root {
  --bg-page: #f1f5f9;
  --bg-paper: #ffffff;
  --bg-sidebar: #0f172a;
  --bg-sidebar-card: #1e293b;
  --fg-sidebar: #e2e8f0;
  --fg-sidebar-muted: #94a3b8;
  --ink: #0f172a;
  --ink-body: #1e293b;
  --ink-muted: #475569;
  --accent: #0f766e;
  --accent-light: #14b8a6;
  --accent-soft: #f0fdfa;
  --blue: #0284c7;
  --border: #e2e8f0;
  --sidebar-w: 348px;
  --topbar-h: 56px;
  --sans: "IBM Plex Sans", "IBM Plex Sans JP", "Hiragino Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --math: "IBM Plex Math", "STIX Two Math", "Cambria Math", Georgia, serif;
  --serif: "IBM Plex Serif", "Hiragino Mincho ProN", "Noto Serif JP", "Yu Mincho", Georgia, serif;
}

* { box-sizing: border-box; }
html { scroll-behavior: smooth; font-size: 16px; overflow-x: clip; }
body {
  margin: 0;
  overflow-x: clip;
  background: var(--bg-page);
  color: var(--ink-body);
  font-family: var(--sans);
  line-height: 1.82;
  -webkit-font-smoothing: antialiased;
}
button, input, select, textarea { font-family: var(--sans); }
body.serif-mode .paper {
  font-family: var(--serif);
}
body.serif-mode .paper h1,
body.serif-mode .paper h2,
body.serif-mode .paper h3,
body.serif-mode .paper h4 {
  font-family: var(--sans);
}
body.serif-mode .paper code,
body.serif-mode .paper pre {
  font-family: var(--mono);
}

/* Global Portal Topbar */
.topbar {
  position: sticky;
  top: 0;
  z-index: 80;
  min-height: 56px;
  background: rgba(15, 23, 42, 0.97);
  backdrop-filter: blur(10px);
  color: #f8fafc;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 6px 18px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.22);
}
.topbar-left {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
  flex-wrap: wrap;
}
.brand-link {
  display: inline-flex;
  align-items: center;
  gap: 9px;
  color: #f8fafc;
  text-decoration: none;
  font-weight: 800;
  font-size: 0.98rem;
  letter-spacing: 0.02em;
}
.brand-icon {
  width: 28px;
  height: 28px;
  border-radius: 6px;
  flex-shrink: 0;
}
.version-pill {
  font-family: var(--mono);
  font-size: 0.72rem;
  font-weight: 700;
  padding: 2px 7px;
  border-radius: 999px;
  background: rgba(20, 184, 166, 0.18);
  color: #5eead4;
  border: 1px solid rgba(94, 234, 212, 0.35);
}
.site-nav {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  background: rgba(30, 41, 59, 0.85);
  padding: 3px;
  border-radius: 9px;
  border: 1px solid rgba(148, 163, 184, 0.2);
}
.site-nav-link {
  color: #cbd5e1;
  text-decoration: none;
  font-size: 0.80rem;
  font-weight: 600;
  padding: 5px 11px;
  border-radius: 6px;
  transition: background 0.15s, color 0.15s;
  white-space: nowrap;
}
.site-nav-link:hover {
  color: #ffffff;
  background: rgba(148, 163, 184, 0.14);
}
.site-nav-link.active {
  background: linear-gradient(135deg, #0f766e 0%, #0284c7 100%);
  color: #ffffff;
  box-shadow: 0 1px 5px rgba(2, 132, 199, 0.35);
}

.topbar-right {
  display: flex;
  align-items: center;
  gap: 7px;
  flex-wrap: wrap;
}
.search-box {
  display: inline-flex;
  align-items: center;
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 7px;
  padding: 2px 6px;
  gap: 4px;
}
.search-box input {
  background: transparent;
  border: none;
  color: #f8fafc;
  font-size: 0.80rem;
  width: 175px;
  padding: 4px 4px;
  outline: none;
}
.search-box input::placeholder { color: #94a3b8; }
.search-count {
  font-family: var(--mono);
  font-size: 0.72rem;
  color: #94a3b8;
  min-width: 34px;
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.icon-btn {
  background: transparent;
  border: none;
  color: #cbd5e1;
  cursor: pointer;
  padding: 2px 5px;
  border-radius: 4px;
  font-size: 0.76rem;
}
.icon-btn:hover { background: rgba(148, 163, 184, 0.2); color: #ffffff; }

.btn-tool {
  background: #1e293b;
  color: #e2e8f0;
  border: 1px solid #334155;
  border-radius: 7px;
  padding: 5px 10px;
  font-size: 0.78rem;
  font-weight: 600;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  white-space: nowrap;
  text-decoration: none;
}
.btn-tool:hover { background: #334155; color: #ffffff; }

.lang-switch {
  display: inline-flex;
  border: 1px solid #38bdf8;
  border-radius: 7px;
  overflow: hidden;
  background: #0f172a;
}
.lang-btn {
  background: transparent;
  border: none;
  color: #94a3b8;
  font-size: 0.76rem;
  font-weight: 800;
  padding: 5px 9px;
  cursor: pointer;
  letter-spacing: 0.04em;
}
.lang-btn.active {
  background: #0284c7;
  color: #ffffff;
}

.mobile-menu-btn { display: none; }
.mobile-only-btn { display: none; }
.topbar-quick-actions {
  display: inline-flex;
  align-items: center;
  gap: 7px;
}
.doc-tools-group {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  flex-wrap: wrap;
}
.sidebar-backdrop {
  display: none;
}
.sidebar-mobile-head {
  display: none;
}
.lightbox-close {
  position: fixed;
  top: max(14px, env(safe-area-inset-top));
  right: max(14px, env(safe-area-inset-right));
  width: 40px;
  height: 40px;
  border-radius: 999px;
  border: 1px solid rgba(148, 163, 184, 0.5);
  background: rgba(15, 23, 42, 0.85);
  color: #f8fafc;
  font-size: 1.05rem;
  font-weight: 700;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  z-index: 205;
}
.lightbox-close:hover { background: rgba(30, 41, 59, 0.96); }

/* Main Two-Column Reader Layout */
.layout {
  display: grid;
  grid-template-columns: var(--sidebar-w) minmax(0, 1fr);
  min-height: calc(100vh - var(--topbar-h));
  min-height: calc(100dvh - var(--topbar-h));
}
.sidebar {
  position: sticky;
  top: var(--topbar-h);
  height: calc(100vh - var(--topbar-h));
  height: calc(100dvh - var(--topbar-h));
  overflow-y: auto;
  overscroll-behavior: contain;
  background: var(--bg-sidebar);
  color: var(--fg-sidebar);
  padding: 14px 14px calc(36px + env(safe-area-inset-bottom));
  border-right: 1px solid rgba(148, 163, 184, 0.18);
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.sidebar::-webkit-scrollbar { width: 7px; }
.sidebar::-webkit-scrollbar-thumb { background: #334155; border-radius: 4px; }

.sidebar-group-label {
  font-size: 0.71rem;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #5eead4;
  margin: 4px 2px 2px;
}
.doc-selector-list {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.doc-select-btn {
  width: 100%;
  text-align: left;
  background: rgba(30, 41, 59, 0.78);
  border: 1px solid rgba(148, 163, 184, 0.18);
  color: #e2e8f0;
  border-radius: 8px;
  padding: 8px 10px;
  cursor: pointer;
  transition: background 0.14s, border-color 0.14s, transform 0.1s;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.doc-select-btn:hover {
  background: rgba(51, 65, 85, 0.88);
  border-color: rgba(94, 234, 212, 0.4);
}
.doc-select-btn.active {
  background: linear-gradient(135deg, rgba(15, 118, 110, 0.45) 0%, rgba(2, 132, 199, 0.38) 100%);
  border-color: #38bdf8;
  box-shadow: 0 2px 10px rgba(2, 132, 199, 0.22);
}
.doc-btn-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}
.doc-btn-title {
  font-size: 0.83rem;
  font-weight: 700;
  color: #f8fafc;
  line-height: 1.35;
}
.doc-btn-eq {
  font-size: 0.68rem;
  font-weight: 700;
  color: #7dd3fc;
  background: rgba(2, 132, 199, 0.2);
  border: 1px solid rgba(56, 189, 248, 0.28);
  padding: 1px 6px;
  border-radius: 999px;
  flex-shrink: 0;
}
.doc-btn-path {
  font-size: 0.71rem;
  color: #94a3b8;
  font-family: var(--mono);
}

.doc-meta-box {
  background: rgba(15, 23, 42, 0.7);
  border: 1px solid rgba(148, 163, 184, 0.22);
  border-radius: 8px;
  padding: 8px 10px;
  font-size: 0.75rem;
  color: #cbd5e1;
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.doc-meta-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.doc-meta-file {
  font-family: var(--mono);
  color: #5eead4;
  font-weight: 600;
  font-size: 0.74rem;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.doc-gh-link {
  color: #7dd3fc;
  text-decoration: none;
  font-weight: 600;
  font-size: 0.74rem;
  flex-shrink: 0;
}
.doc-gh-link:hover { text-decoration: underline; }

.toc-header-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-top: 4px;
}
.toc-filter {
  width: 100%;
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 7px;
  color: #f8fafc;
  padding: 6px 9px;
  font-size: 0.79rem;
  outline: none;
}
.toc-filter:focus { border-color: #38bdf8; }
.toc-mini-btns {
  display: inline-flex;
  gap: 6px;
}
.toc-mini-btns button {
  background: none;
  border: none;
  color: #94a3b8;
  font-size: 0.72rem;
  cursor: pointer;
  padding: 0;
}
.toc-mini-btns button:hover { color: #ffffff; }

.toc-nav {
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.toc-sec-group {
  border-radius: 6px;
}
.toc-h2-row {
  display: flex;
  align-items: flex-start;
  gap: 4px;
}
.toc-toggle {
  background: none;
  border: none;
  color: #64748b;
  cursor: pointer;
  font-size: 0.72rem;
  padding: 5px 3px;
  line-height: 1.2;
  flex-shrink: 0;
}
.toc-toggle:hover { color: #e2e8f0; }
.toc-link {
  display: block;
  color: #cbd5e1;
  text-decoration: none;
  font-size: 0.80rem;
  line-height: 1.42;
  padding: 4px 7px;
  border-radius: 5px;
  flex: 1;
  word-break: break-word;
}
.toc-link:hover {
  background: rgba(148, 163, 184, 0.14);
  color: #ffffff;
}
.toc-link.active {
  background: rgba(20, 184, 166, 0.22);
  color: #5eead4;
  font-weight: 700;
}
.toc-subs {
  margin-left: 18px;
  padding-left: 8px;
  border-left: 1px solid rgba(148, 163, 184, 0.2);
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.toc-subs.collapsed { display: none; }
.toc-link.h3 {
  font-size: 0.75rem;
  color: #94a3b8;
  padding: 3px 6px;
}
.toc-link.h3:hover { color: #f1f5f9; }
.toc-link.h3.active { color: #5eead4; font-weight: 700; }

/* Main Content Area */
.main-wrap {
  padding: 24px 28px 64px;
  min-width: 0;
}
.paper {
  max-width: 980px;
  margin: 0 auto;
  background: var(--bg-paper);
  border: 1px solid var(--border);
  border-radius: 14px;
  box-shadow: 0 4px 20px rgba(15, 23, 42, 0.05);
  padding: 36px 46px 52px;
  min-height: 65vh;
}
.doc-banner {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 14px;
  margin-bottom: 22px;
  background: linear-gradient(135deg, #f0fdfa 0%, #eff6ff 100%);
  border: 1px solid #bae6fd;
  border-radius: 10px;
  font-size: 0.81rem;
  color: #0f172a;
}
.doc-banner-left {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.doc-badge-pill {
  background: #0f766e;
  color: #ffffff;
  font-weight: 700;
  font-size: 0.72rem;
  padding: 2px 8px;
  border-radius: 999px;
}
.doc-lang-note {
  background: #fef3c7;
  color: #92400e;
  border: 1px solid #fcd34d;
  font-size: 0.74rem;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 6px;
}
.doc-banner {
  margin-bottom: 10px;
}
.doc-ai-notice {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px 14px;
  padding: 10px 14px;
  margin-bottom: 22px;
  background: linear-gradient(135deg, #eef2ff 0%, #f0fdfa 100%);
  border: 1px solid #c7d2fe;
  border-left: 4px solid #4f46e5;
  border-radius: 10px;
  font-size: 0.8rem;
  line-height: 1.55;
  color: #1e293b;
}
.doc-ai-main {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  flex: 1 1 420px;
}
.doc-ai-badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  background: #4f46e5;
  color: #ffffff;
  font-weight: 700;
  font-size: 0.72rem;
  padding: 2px 9px;
  border-radius: 999px;
  white-space: nowrap;
}
.doc-ai-links {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 7px;
}
.doc-ai-pill {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 4px 10px;
  border-radius: 7px;
  font-size: 0.75rem;
  font-weight: 700;
  text-decoration: none;
  color: #1e1b4b;
  background: #ffffff;
  border: 1px solid #a5b4fc;
  transition: background 0.15s, border-color 0.15s;
  white-space: nowrap;
}
.doc-ai-pill:hover {
  background: #e0e7ff;
  border-color: #6366f1;
}

.doc-loading {
  padding: 48px 16px;
  text-align: center;
  color: var(--ink-muted);
  font-size: 0.95rem;
}

/* Typography inside Rendered Markdown */
.paper h1 {
  font-size: 1.72rem;
  line-height: 1.32;
  color: var(--ink);
  margin: 0 0 16px;
  padding-bottom: 12px;
  border-bottom: 2px solid #0f766e;
}
.paper h2 {
  font-size: 1.34rem;
  line-height: 1.4;
  color: #0f172a;
  margin: 40px 0 14px;
  padding: 9px 14px;
  background: linear-gradient(90deg, #f0fdfa 0%, rgba(240, 253, 250, 0) 100%);
  border-left: 4px solid #0f766e;
  border-radius: 0 8px 8px 0;
  scroll-margin-top: calc(var(--topbar-h) + 16px);
}
.paper h3 {
  font-size: 1.11rem;
  line-height: 1.45;
  color: #0f172a;
  margin: 28px 0 10px;
  padding-bottom: 4px;
  border-bottom: 1px solid #e2e8f0;
  scroll-margin-top: calc(var(--topbar-h) + 16px);
}
.paper h4 {
  font-size: 0.98rem;
  color: #1e293b;
  margin: 20px 0 8px;
  scroll-margin-top: calc(var(--topbar-h) + 16px);
}
.math-display[id] {
  scroll-margin-top: calc(var(--topbar-h) + 16px);
}
.heading-permalink {
  opacity: 0;
  margin-left: 8px;
  color: #0284c7;
  text-decoration: none;
  font-weight: 600;
  font-size: 0.88em;
  transition: opacity 0.15s;
}
.paper h2:hover .heading-permalink,
.paper h3:hover .heading-permalink,
.paper h4:hover .heading-permalink {
  opacity: 1;
}

.paper p { margin: 0 0 14px; }
.paper ul, .paper ol { margin: 0 0 16px; padding-left: 24px; }
.paper li { margin-bottom: 5px; }
.paper a { color: #0284c7; text-decoration: none; }
.paper a:hover { text-decoration: underline; }

.paper blockquote {
  margin: 16px 0;
  padding: 12px 16px;
  background: #f8fafc;
  border-left: 4px solid #0284c7;
  border-radius: 0 8px 8px 0;
  color: #334155;
}
.paper blockquote p:last-child { margin-bottom: 0; }

.paper code {
  font-family: var(--mono);
  font-size: 0.87em;
  background: #f1f5f9;
  color: #0f172a;
  padding: 2px 5px;
  border-radius: 4px;
  border: 1px solid #e2e8f0;
}
.pre-wrap {
  position: relative;
  margin: 16px 0 20px;
}
.paper pre {
  background: #0f172a;
  color: #e2e8f0;
  padding: 15px 18px;
  border-radius: 10px;
  overflow-x: auto;
  font-family: var(--mono);
  font-size: 0.84rem;
  line-height: 1.62;
  margin: 0;
}
.paper pre code {
  background: transparent;
  color: inherit;
  border: none;
  padding: 0;
  font-size: inherit;
}
.code-copy-btn {
  position: absolute;
  top: 8px;
  right: 8px;
  background: rgba(30, 41, 59, 0.9);
  color: #cbd5e1;
  border: 1px solid #475569;
  border-radius: 6px;
  padding: 3px 8px;
  font-size: 0.72rem;
  cursor: pointer;
}
.code-copy-btn:hover { background: #334155; color: #ffffff; }

.math-display {
  margin: 16px 0;
  padding: 12px 16px;
  background: #fafcff;
  border: 1px solid #e2e8f0;
  border-left: 3px solid #0f766e;
  border-radius: 8px;
  overflow-x: auto;
  overflow-y: hidden;
  font-family: var(--math);
}
.math-display .katex-display { margin: 0.25em 0; }
.katex .text { font-family: var(--sans); }
.math-display .katex-display > .katex > .katex-html > .tag { font-family: var(--mono); }

.table-wrap {
  overflow-x: auto;
  margin: 16px 0 22px;
  border: 1px solid var(--border);
  border-radius: 9px;
}
.paper table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.86rem;
  line-height: 1.55;
}
.paper th {
  background: #f1f5f9;
  color: #0f172a;
  font-weight: 700;
  text-align: left;
  padding: 9px 12px;
  border-bottom: 2px solid #cbd5e1;
}
.paper td {
  padding: 8px 12px;
  border-bottom: 1px solid #e2e8f0;
  vertical-align: top;
}
.paper tr:last-child td { border-bottom: none; }
.paper tr:nth-child(even) td { background: #fafcff; }

.doc-inline-icon {
  float: right;
  width: 84px;
  height: auto;
  margin: 0 0 12px 18px;
  border-radius: 12px;
}
.doc-zoomable-img {
  display: block;
  max-width: 100%;
  height: auto;
  margin: 18px auto;
  border: 1px solid #e2e8f0;
  border-radius: 10px;
  background: #ffffff;
  padding: 8px;
  cursor: zoom-in;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}

.search-hit {
  outline: 2px solid #f59e0b;
  background-color: #fef9c3 !important;
  border-radius: 4px;
}
.search-hit.current {
  outline: 3px solid #ea580c;
  background-color: #fde68a !important;
}

.btn-tool.mode-active {
  background: linear-gradient(135deg, #0f766e 0%, #0284c7 100%);
  border-color: #38bdf8;
  color: #ffffff;
}
.chapter-pager-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin: 18px 0 22px;
  padding: 10px 14px;
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 10px;
  flex-wrap: wrap;
}
.chapter-pager-info {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  gap: 2px;
  min-width: 0;
  flex: 1;
}
.chapter-pager-badge {
  font-size: 0.72rem;
  font-weight: 800;
  color: #0f766e;
  letter-spacing: 0.04em;
}
.chapter-pager-title {
  font-size: 0.85rem;
  font-weight: 700;
  color: #0f172a;
  max-width: 520px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.chapter-nav-btn {
  background: #ffffff;
  border: 1px solid #cbd5e1;
  border-radius: 8px;
  padding: 7px 13px;
  font-size: 0.80rem;
  font-weight: 700;
  color: #0f172a;
  cursor: pointer;
  transition: background 0.14s, border-color 0.14s;
}
.chapter-nav-btn:hover:not(:disabled) {
  background: #eff6ff;
  border-color: #0284c7;
}
.chapter-nav-btn:disabled {
  opacity: 0.42;
  cursor: default;
}
.doc-preamble-fold {
  margin-bottom: 16px;
  border: 1px solid #e2e8f0;
  border-radius: 9px;
  background: #f8fafc;
  padding: 8px 14px;
}
.doc-preamble-fold > summary {
  cursor: pointer;
  font-size: 0.82rem;
  font-weight: 700;
  color: #0369a1;
}
.doc-footer-nav {
  display: flex;
  justify-content: space-between;
  gap: 14px;
  margin-top: 40px;
  padding-top: 20px;
  border-top: 1px solid var(--border);
  flex-wrap: wrap;
}
.doc-pager-btn {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 10px;
  padding: 10px 16px;
  color: #0f172a;
  cursor: pointer;
  font-size: 0.84rem;
  font-weight: 700;
  text-align: left;
  transition: border-color 0.15s, background 0.15s;
}
.doc-pager-btn:hover {
  border-color: #0284c7;
  background: #eff6ff;
}

/* Lightbox & Toast */
.lightbox {
  display: none;
  position: fixed;
  inset: 0;
  z-index: 200;
  background: rgba(15, 23, 42, 0.88);
  align-items: center;
  justify-content: center;
  padding: 24px;
  cursor: zoom-out;
}
.lightbox.open { display: flex; }
.lightbox img {
  max-width: 95vw;
  max-height: 92vh;
  background: #ffffff;
  border-radius: 10px;
  padding: 10px;
  box-shadow: 0 12px 40px rgba(0, 0, 0, 0.5);
}
.toast {
  position: fixed;
  bottom: 22px;
  right: 22px;
  z-index: 210;
  background: #0f172a;
  color: #f8fafc;
  border: 1px solid #38bdf8;
  padding: 9px 15px;
  border-radius: 8px;
  font-size: 0.82rem;
  font-weight: 600;
  box-shadow: 0 6px 20px rgba(15, 23, 42, 0.3);
  opacity: 0;
  pointer-events: none;
  transform: translateY(8px);
  transition: opacity 0.2s, transform 0.2s;
}
.toast.show { opacity: 1; transform: translateY(0); }

@media (hover: none) {
  .heading-permalink { opacity: 0.55; }
}

@media (max-width: 980px) {
  .topbar {
    flex-wrap: wrap;
    padding: 7px 12px;
    padding-left: max(12px, env(safe-area-inset-left));
    padding-right: max(12px, env(safe-area-inset-right));
    gap: 6px 8px;
  }
  .topbar-left {
    flex: 1 1 0;
    min-width: 0;
    flex-wrap: nowrap;
    gap: 8px;
  }
  .topbar-right {
    display: contents;
  }
  .topbar-quick-actions {
    margin-left: auto;
    gap: 5px;
    flex-shrink: 0;
  }
  .mobile-menu-btn {
    display: inline-flex;
    min-height: 36px;
    padding: 6px 9px;
    flex-shrink: 0;
    white-space: nowrap;
  }
  .mobile-only-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 36px;
    min-height: 36px;
    padding: 5px 8px;
  }
  .mobile-only-btn[aria-expanded="true"] {
    background: #0f766e;
    border-color: #2dd4bf;
    color: #ffffff;
  }
  .search-box {
    display: none;
    order: 10;
    width: 100%;
    padding: 4px 8px;
  }
  .search-box.mobile-open {
    display: flex;
  }
  .search-box input {
    flex: 1 1 auto;
    width: auto;
    min-width: 0;
    min-height: 36px;
  }
  .doc-tools-group {
    display: none;
    order: 11;
    width: 100%;
    padding-top: 6px;
    border-top: 1px solid rgba(148, 163, 184, 0.2);
    gap: 6px;
  }
  .doc-tools-group.mobile-open {
    display: flex;
  }
  .doc-tools-group .btn-tool {
    min-height: 36px;
  }
  .layout { grid-template-columns: 1fr; }
  .sidebar-backdrop {
    display: block;
    position: fixed;
    inset: 0;
    top: var(--topbar-h);
    z-index: 90;
    background: rgba(15, 23, 42, 0.52);
    backdrop-filter: blur(2px);
    opacity: 0;
    pointer-events: none;
    touch-action: none;
    transition: opacity 0.2s ease;
  }
  .sidebar-backdrop.open {
    opacity: 1;
    pointer-events: auto;
  }
  .sidebar {
    position: fixed;
    top: var(--topbar-h);
    left: 0;
    bottom: 0;
    width: min(340px, 88%);
    height: calc(100vh - var(--topbar-h));
    height: calc(100dvh - var(--topbar-h));
    z-index: 95;
    transform: translateX(-105%);
    transition: transform 0.22s ease;
    box-shadow: 8px 0 28px rgba(15, 23, 42, 0.45);
  }
  .sidebar.open { transform: translateX(0); }
  .sidebar-mobile-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding-bottom: 10px;
    margin-bottom: 2px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.22);
  }
  .sidebar-mobile-portal {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    min-width: 0;
  }
  .sidebar-mobile-link {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 5px 9px;
    font-size: 0.76rem;
    font-weight: 600;
    text-decoration: none;
    min-height: 34px;
  }
  .sidebar-mobile-link:hover { border-color: #38bdf8; color: #ffffff; }
  .sidebar-close-btn {
    width: 36px;
    height: 36px;
    flex-shrink: 0;
    border-radius: 8px;
    border: 1px solid #334155;
    background: #1e293b;
    color: #e2e8f0;
    font-size: 1rem;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }
  .main-wrap { padding: 14px 12px calc(48px + env(safe-area-inset-bottom)); }
  .paper { padding: 22px 18px 36px; }
}

@media (max-width: 768px) {
  .topbar-left .site-nav { display: none; }
  .search-box input, .toc-filter { font-size: 16px; }
  .math-display {
    padding: 10px 10px;
    -webkit-overflow-scrolling: touch;
    font-size: 0.92rem;
  }
  .math-display .katex-display > .katex > .katex-html > .tag {
    position: static;
    display: block;
    text-align: right;
    margin-top: 6px;
    font-size: 0.86em;
    color: #475569;
  }
  .table-wrap { -webkit-overflow-scrolling: touch; }
  .pre-wrap pre { -webkit-overflow-scrolling: touch; }
}

@media (max-width: 640px) {
  .main-wrap { padding: 10px 8px calc(44px + env(safe-area-inset-bottom)); }
  .paper {
    padding: 18px 14px 28px;
    border-radius: 11px;
    overflow-wrap: break-word;
  }
  .paper h1 { font-size: 1.36rem; padding-bottom: 10px; }
  .paper h2 { font-size: 1.14rem; margin: 28px 0 12px; padding: 8px 11px; }
  .paper h3 { font-size: 1.01rem; margin: 22px 0 9px; }
  .paper ul, .paper ol { padding-left: 20px; }
  .paper table { font-size: 0.80rem; }
  .paper th, .paper td { padding: 7px 9px; }
  .paper pre { padding: 34px 12px 12px; font-size: 0.78rem; }
  .doc-inline-icon { width: 54px; margin: 0 0 8px 10px; }
  .doc-banner, .doc-ai-notice { padding: 9px 11px; font-size: 0.78rem; }
  .doc-ai-main { flex-basis: 100%; }
  .doc-ai-links { width: 100%; }
  .doc-ai-pill { flex: 1 1 auto; justify-content: center; min-height: 36px; }
  .chapter-pager-bar { padding: 9px 10px; gap: 8px; }
  .chapter-pager-info { order: -1; flex-basis: 100%; }
  .chapter-pager-title { white-space: normal; max-width: 100%; }
  .chapter-nav-btn { flex: 1; min-height: 40px; text-align: center; }
  .doc-footer-nav { flex-direction: column; gap: 10px; margin-top: 28px; }
  .doc-pager-btn { width: 100%; min-height: 44px; text-align: center; }
  .toast {
    left: 12px;
    right: 12px;
    bottom: calc(16px + env(safe-area-inset-bottom));
    text-align: center;
  }
}

@media (max-width: 520px) {
  .version-pill { display: none; }
  .brand-link { gap: 6px; font-size: 0.90rem; }
  .brand-icon { width: 24px; height: 24px; }
  .mobile-menu-btn { padding: 5px 7px; font-size: 0.74rem; }
  .mobile-only-btn { min-width: 32px; min-height: 32px; padding: 4px 6px; font-size: 0.78rem; }
  .lang-btn { padding: 5px 7px; min-height: 32px; font-size: 0.72rem; }
  .topbar-quick-actions { gap: 4px; }
  .topbar { padding: 6px 10px; gap: 5px 6px; }
}

.video-embed {
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  border-radius: 12px;
  overflow: hidden;
  background: #0b1220;
  border: 1px solid #cbd5e1;
  box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
  margin: 16px 0 22px;
}
.video-embed iframe {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  border: 0;
}

@media print {
  .no-print, .topbar, .sidebar, .doc-footer-nav, .code-copy-btn, .video-embed { display: none !important; }
  .layout { display: block; }
  .main-wrap { padding: 0; }
  .paper { box-shadow: none; border: none; max-width: 100%; padding: 0; }
}
"""


DOCS_JS_TEMPLATE = r"""
(function () {
  "use strict";

  const MANIFEST_URL = __DOCS_MANIFEST_URL_JSON__;
  const GITHUB_REPO = __GITHUB_REPO_JSON__;
  const STORAGE_LANG_KEY = "aoba_site_lang";
  const STORAGE_SERIF_KEY = "aoba_docs_serif";

  const UI_STRINGS = {
    ja: {
      nav_home: "🏠 ホーム",
      nav_docs: "📐 ドキュメント",
      nav_videos: "🎬 RCE・海洋動画",
      nav_textbook: "📘 ESM 教科書",
      btn_menu: "☰ 目次",
      search_ph: "本文・数式・パラメタ検索...",
      btn_full_off: "📄 全章一括",
      btn_full_on: "📑 章別表示に戻す",
      btn_serif: "明朝 / ゴシック",
      btn_link: "🔗 リンク",
      btn_print: "🖨 印刷",
      cat_core: "主要仕様書 (AOBA Studio 準拠)",
      cat_guides: "性能検証・ガイド・開発履歴",
      toc_title: "目次 (クリックで移動)",
      toc_filter_ph: "見出しで絞り込み...",
      btn_expand: "展開",
      btn_collapse: "折りたたみ",
      gh_view: "GitHub 原稿 ↗",
      eq_unit: "数式",
      sec_unit: "節",
      loading: "KaTeX レンダリング済みドキュメントを読み込み中...",
      en_only_note: "この技術記録は英語版（docs/development_history.md）のみ提供されています",
      copied_link: "現在のセクションへのリンクをコピーしました",
      copied_code: "コードをコピーしました",
      prev_doc: "← 前のドキュメント: ",
      next_doc: "次のドキュメント: ",
      prev_ch: "← 前の章",
      next_ch: "次の章 →",
      fold_summary: "文書冒頭・全体目次（クリックで展開）",
      page_title_suffix: " — AOBA モデルドキュメント",
      ai_badge: "🤖 全AI生成 (モデル・HP・教科書)",
      ai_notice: "AOBA モデル本体（コード・259 GPU カーネル・数理定式化仕様書）、本公式 HP、およびオンライン教科書はすべて AI 生成です。数式や記述の誤りの指摘・改善要望は GitHub から歓迎します。",
      ai_issues: "📝 GitHub Issues (改善要望) ↗",
      ai_prs: "🔧 Pull Requests ↗",
    },
    en: {
      nav_home: "🏠 Model Home",
      nav_docs: "📐 Docs & Spec",
      nav_videos: "🎬 RCE & Ocean Videos",
      nav_textbook: "📘 ESM Textbook",
      btn_menu: "☰ TOC",
      search_ph: "Search text, TeX, params...",
      btn_full_off: "📄 All Chapters",
      btn_full_on: "📑 Chapter View",
      btn_serif: "Serif / Sans",
      btn_link: "🔗 Link",
      btn_print: "🖨 Print",
      cat_core: "Core Specifications (AOBA Studio)",
      cat_guides: "Benchmarks, Guides & History",
      toc_title: "Table of Contents",
      toc_filter_ph: "Filter headings...",
      btn_expand: "Expand",
      btn_collapse: "Collapse",
      gh_view: "View on GitHub ↗",
      eq_unit: "eqs",
      sec_unit: "sections",
      loading: "Loading KaTeX-rendered documentation...",
      en_only_note: "Engineering changelog is maintained in English (docs/development_history.md)",
      copied_link: "Copied deep link to clipboard",
      copied_code: "Copied code snippet",
      prev_doc: "← Previous: ",
      next_doc: "Next: ",
      prev_ch: "← Prev Chapter",
      next_ch: "Next Chapter →",
      fold_summary: "Document Header & Full TOC (click to expand)",
      page_title_suffix: " — AOBA Model Documentation",
      ai_badge: "🤖 100% AI-Generated (Model · Site · Textbook)",
      ai_notice: "The AOBA model (codebase, 259 GPU kernels & formulation specs), this official website, and the online ESM textbook are entirely AI-generated. Bug reports, corrections, and improvement requests are warmly welcomed via GitHub.",
      ai_issues: "📝 GitHub Issues ↗",
      ai_prs: "🔧 Pull Requests ↗",
    },
  };

  let manifest = null;
  let currentDocId = "formulation";
  let currentLang = "ja";
  let currentChapterIdx = 0;
  let fullDocMode = false;
  const pageCache = new Map();
  let searchHits = [];
  let searchIdx = -1;
  let activeObserver = null;

  function detectInitialState() {
    const params = new URLSearchParams(window.location.search);
    const qLang = (params.get("lang") || "").toLowerCase();
    const savedLang = (localStorage.getItem(STORAGE_LANG_KEY) || "").toLowerCase();
    if (qLang === "ja" || qLang === "en") {
      currentLang = qLang;
    } else if (savedLang === "ja" || savedLang === "en") {
      currentLang = savedLang;
    } else {
      currentLang = "ja";
    }
    const qDoc = (params.get("doc") || "").trim();
    if (qDoc) {
      currentDocId = qDoc;
    }
    if (localStorage.getItem(STORAGE_SERIF_KEY) === "1") {
      document.body.classList.add("serif-mode");
    }
  }

  function showToast(msg) {
    const el = document.getElementById("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => el.classList.remove("show"), 2200);
  }

  function updateChromeLanguage() {
    const t = UI_STRINGS[currentLang] || UI_STRINGS.ja;
    document.documentElement.lang = currentLang;
    const setTxt = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = val;
    };
    setTxt("navHomeLink", t.nav_home);
    setTxt("navDocsLink", t.nav_docs);
    setTxt("navVideosLink", t.nav_videos);
    const nv = document.getElementById("navVideosLink");
    if (nv) {
      nv.setAttribute("href", "?doc=rce_gallery&lang=" + currentLang);
      nv.setAttribute("data-doc-lang", currentLang);
    }
    setTxt("navTextbookLink", t.nav_textbook);
    setTxt("btnMobileMenu", t.btn_menu);
    setTxt("btnToggleSerif", t.btn_serif);
    setTxt("btnCopyLink", t.btn_link);
    setTxt("btnPrintDoc", t.btn_print);
    setTxt("catCoreLabel", t.cat_core);
    setTxt("catGuidesLabel", t.cat_guides);
    setTxt("tocHeaderTitle", t.toc_title);
    setTxt("btnTocExpand", t.btn_expand);
    setTxt("btnTocCollapse", t.btn_collapse);
    setTxt("docAiBadge", t.ai_badge);
    setTxt("docAiNoticeText", t.ai_notice);
    setTxt("docAiIssuesLink", t.ai_issues);
    setTxt("docAiPrsLink", t.ai_prs);

    const navHome = document.getElementById("navHomeLink");
    if (navHome) navHome.setAttribute("href", "../?lang=" + currentLang);
    const mobNavHome = document.getElementById("mobNavHome");
    if (mobNavHome) {
      mobNavHome.setAttribute("href", "../?lang=" + currentLang);
      mobNavHome.textContent = t.nav_home;
    }
    const mobNavTb = document.getElementById("mobNavTextbook");
    if (mobNavTb) mobNavTb.textContent = t.nav_textbook;

    const sInput = document.getElementById("docSearchInput");
    if (sInput) sInput.setAttribute("placeholder", t.search_ph);
    const fInput = document.getElementById("tocFilterInput");
    if (fInput) fInput.setAttribute("placeholder", t.toc_filter_ph);

    document.querySelectorAll(".lang-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-lang") === currentLang);
    });
  }

  function findDocSpec(docId) {
    if (!manifest || !Array.isArray(manifest.docs)) return null;
    return manifest.docs.find((d) => d.id === docId) || manifest.docs[0] || null;
  }

  function renderDocSelectorList() {
    if (!manifest) return;
    const t = UI_STRINGS[currentLang] || UI_STRINGS.ja;
    const coreMount = document.getElementById("docListCore");
    const guideMount = document.getElementById("docListGuides");
    if (!coreMount || !guideMount) return;
    coreMount.textContent = "";
    guideMount.textContent = "";

    manifest.docs.forEach((doc) => {
      const variant = doc.variants[currentLang] || doc.variants.en || doc.variants.ja;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "doc-select-btn" + (doc.id === currentDocId ? " active" : "");
      btn.setAttribute("data-doc-id", doc.id);

      const topRow = document.createElement("div");
      topRow.className = "doc-btn-top";

      const titleSpan = document.createElement("span");
      titleSpan.className = "doc-btn-title";
      titleSpan.textContent = variant.title;
      topRow.appendChild(titleSpan);

      if (variant.math_count > 0) {
        const eqPill = document.createElement("span");
        eqPill.className = "doc-btn-eq";
        eqPill.textContent = variant.math_count.toLocaleString() + " " + t.eq_unit;
        topRow.appendChild(eqPill);
      }

      const pathSpan = document.createElement("span");
      pathSpan.className = "doc-btn-path";
      pathSpan.textContent = variant.rel_path;

      btn.appendChild(topRow);
      btn.appendChild(pathSpan);

      btn.addEventListener("click", () => {
        selectDocument(doc.id, currentLang, "", true);
        closeMobileSidebar();
      });

      if (doc.category === "core") {
        coreMount.appendChild(btn);
      } else {
        guideMount.appendChild(btn);
      }
    });
  }

  function renderToc(tocTree) {
    const nav = document.getElementById("docTocNav");
    if (!nav) return;
    nav.textContent = "";

    (tocTree || []).forEach((sec) => {
      const group = document.createElement("div");
      group.className = "toc-sec-group";

      const h2Row = document.createElement("div");
      h2Row.className = "toc-h2-row";

      const hasSubs = Array.isArray(sec.subs) && sec.subs.length > 0;
      let subsDiv = null;

      if (hasSubs) {
        const tog = document.createElement("button");
        tog.type = "button";
        tog.className = "toc-toggle";
        tog.textContent = "▾";
        tog.setAttribute("aria-label", "Toggle subsections");
        tog.addEventListener("click", () => {
          if (!subsDiv) return;
          const collapsed = subsDiv.classList.toggle("collapsed");
          tog.textContent = collapsed ? "▸" : "▾";
        });
        h2Row.appendChild(tog);
      }

      const a2 = document.createElement("a");
      a2.className = "toc-link h2";
      a2.href = "#" + sec.id;
      a2.setAttribute("data-target-id", sec.id);
      a2.textContent = sec.title;
      a2.addEventListener("click", (e) => {
        e.preventDefault();
        scrollToAnchor(sec.id, true);
        closeMobileSidebar();
      });
      h2Row.appendChild(a2);
      group.appendChild(h2Row);

      if (hasSubs) {
        subsDiv = document.createElement("div");
        subsDiv.className = "toc-subs";
        sec.subs.forEach((sub) => {
          const a3 = document.createElement("a");
          a3.className = "toc-link h3";
          a3.href = "#" + sub.id;
          a3.setAttribute("data-target-id", sub.id);
          a3.textContent = sub.title;
          a3.addEventListener("click", (e) => {
            e.preventDefault();
            scrollToAnchor(sub.id, true);
            closeMobileSidebar();
          });
          subsDiv.appendChild(a3);
        });
        group.appendChild(subsDiv);
      }

      nav.appendChild(group);
    });

    applyTocFilter();
  }

  function applyTocFilter() {
    const input = document.getElementById("tocFilterInput");
    const q = (input ? input.value : "").trim().toLowerCase();
    document.querySelectorAll("#docTocNav .toc-sec-group").forEach((grp) => {
      if (!q) {
        grp.style.display = "";
        grp.querySelectorAll(".toc-link.h3").forEach((el) => { el.style.display = ""; });
        return;
      }
      const h2 = grp.querySelector(".toc-link.h2");
      const h2Match = h2 && h2.textContent.toLowerCase().includes(q);
      let anySub = false;
      grp.querySelectorAll(".toc-link.h3").forEach((subEl) => {
        const m = subEl.textContent.toLowerCase().includes(q);
        subEl.style.display = (h2Match || m) ? "" : "none";
        if (m) anySub = true;
      });
      const subsWrap = grp.querySelector(".toc-subs");
      if (subsWrap && anySub) subsWrap.classList.remove("collapsed");
      grp.style.display = (h2Match || anySub) ? "" : "none";
    });
  }

  async function fetchCachedHtml(url) {
    if (pageCache.has(url)) return pageCache.get(url);
    const resp = await fetch(url);
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const txt = await resp.text();
    pageCache.set(url, txt);
    return txt;
  }

  function updateFullModeBtn(hasChapters) {
    const btn = document.getElementById("btnToggleFullDoc");
    if (!btn) return;
    const t = UI_STRINGS[currentLang] || UI_STRINGS.ja;
    if (!hasChapters) {
      btn.style.display = "none";
      return;
    }
    btn.style.display = "";
    btn.textContent = fullDocMode ? t.btn_full_on : t.btn_full_off;
    btn.classList.toggle("mode-active", fullDocMode);
  }

  function buildChapterPagerNode(spec, variant, chIdx) {
    const t = UI_STRINGS[currentLang] || UI_STRINGS.ja;
    const total = variant.chapters.length;
    const ch = variant.chapters[chIdx];
    const bar = document.createElement("nav");
    bar.className = "chapter-pager-bar no-print";

    const prevBtn = document.createElement("button");
    prevBtn.type = "button";
    prevBtn.className = "chapter-nav-btn";
    prevBtn.textContent = t.prev_ch;
    prevBtn.disabled = chIdx <= 0;
    prevBtn.addEventListener("click", () => {
      if (chIdx > 0) {
        currentChapterIdx = chIdx - 1;
        const prevCh = variant.chapters[currentChapterIdx];
        selectDocument(spec.id, currentLang, prevCh.id, true);
      }
    });

    const info = document.createElement("div");
    info.className = "chapter-pager-info";
    const badge = document.createElement("span");
    badge.className = "chapter-pager-badge";
    badge.textContent =
      currentLang === "en"
        ? ("Chapter " + (chIdx + 1) + " of " + total)
        : ("第 " + (chIdx + 1) + " 章 / 全 " + total + " 章");
    const title = document.createElement("span");
    title.className = "chapter-pager-title";
    title.textContent = ch.title;
    info.appendChild(badge);
    info.appendChild(title);

    const nextBtn = document.createElement("button");
    nextBtn.type = "button";
    nextBtn.className = "chapter-nav-btn";
    nextBtn.textContent = t.next_ch;
    nextBtn.disabled = chIdx >= total - 1;
    nextBtn.addEventListener("click", () => {
      if (chIdx < total - 1) {
        currentChapterIdx = chIdx + 1;
        const nextCh = variant.chapters[currentChapterIdx];
        selectDocument(spec.id, currentLang, nextCh.id, true);
      }
    });

    bar.appendChild(prevBtn);
    bar.appendChild(info);
    bar.appendChild(nextBtn);
    return bar;
  }

  function scrollToAnchor(anchorId, pushHistory) {
    if (!anchorId) return;
    const decoded = decodeURIComponent(anchorId.replace(/^#/, ""));
    const target = document.getElementById(decoded);
    if (target) {
      target.scrollIntoView({ behavior: "smooth", block: "start" });
      if (pushHistory) {
        const url = new URL(window.location.href);
        url.searchParams.set("doc", currentDocId);
        url.searchParams.set("lang", currentLang);
        url.hash = "#" + encodeURIComponent(decoded);
        window.history.replaceState(null, "", url.toString());
      }
      return;
    }
    // If target anchor belongs to another chapter shard, load that chapter immediately
    const spec = findDocSpec(currentDocId);
    const variant = spec ? (spec.variants[currentLang] || spec.variants.en) : null;
    if (variant && !fullDocMode && variant.anchor_to_chapter && decoded in variant.anchor_to_chapter) {
      currentChapterIdx = variant.anchor_to_chapter[decoded];
      selectDocument(currentDocId, currentLang, decoded, pushHistory);
    }
  }

  function setupScrollSpy() {
    if (activeObserver) {
      activeObserver.disconnect();
      activeObserver = null;
    }
    const viewer = document.getElementById("docBodyMount");
    if (!viewer || !("IntersectionObserver" in window)) return;
    const headings = Array.from(viewer.querySelectorAll("h2[id], h3[id]"));
    if (!headings.length) return;

    const setActiveToc = (id) => {
      document.querySelectorAll("#docTocNav .toc-link").forEach((a) => {
        a.classList.toggle("active", a.getAttribute("data-target-id") === id);
      });
    };

    activeObserver = new IntersectionObserver(
      (entries) => {
        const visible = entries.filter((e) => e.isIntersecting);
        if (visible.length > 0) {
          setActiveToc(visible[0].target.id);
        }
      },
      { rootMargin: "-72px 0px -72% 0px", threshold: 0.01 }
    );
    headings.forEach((h) => activeObserver.observe(h));
  }

  function enhanceMountedArticle(docSpec, variant) {
    const mount = document.getElementById("docBodyMount");
    if (!mount) return;
    const t = UI_STRINGS[currentLang] || UI_STRINGS.ja;

    // 1. Code block copy buttons
    mount.querySelectorAll("pre").forEach((pre) => {
      if (pre.parentElement && pre.parentElement.classList.contains("pre-wrap")) return;
      const wrap = document.createElement("div");
      wrap.className = "pre-wrap";
      pre.parentNode.insertBefore(wrap, pre);
      wrap.appendChild(pre);

      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "code-copy-btn no-print";
      copyBtn.textContent = "Copy";
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(pre.innerText || pre.textContent || "");
          copyBtn.textContent = "✓";
          showToast(t.copied_code);
          setTimeout(() => { copyBtn.textContent = "Copy"; }, 1400);
        } catch (_e) {}
      });
      wrap.appendChild(copyBtn);
    });

    // 2. Image lightbox zoom
    mount.querySelectorAll("img.doc-zoomable-img").forEach((img) => {
      img.addEventListener("click", () => {
        const lb = document.getElementById("lightbox");
        const lbImg = document.getElementById("lightboxImg");
        if (lb && lbImg) {
          lbImg.src = img.src;
          lbImg.alt = img.alt || "";
          lb.classList.add("open");
        }
      });
    });

    // 3. Cross-doc links & same-page anchor links
    mount.querySelectorAll("a[data-doc-link]").forEach((a) => {
      a.addEventListener("click", (e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
        e.preventDefault();
        const targetDoc = a.getAttribute("data-doc-link");
        const targetLang = a.getAttribute("data-doc-lang") || currentLang;
        const targetHash = a.getAttribute("data-doc-hash") || "";
        selectDocument(targetDoc, targetLang, targetHash, true);
      });
    });

    mount.querySelectorAll('a[href^="#"]').forEach((a) => {
      a.addEventListener("click", (e) => {
        const href = a.getAttribute("href") || "";
        if (href.length > 1) {
          e.preventDefault();
          scrollToAnchor(href.slice(1), true);
        }
      });
    });

    // 4. Prev / Next document footer navigation
    const idx = manifest.docs.findIndex((d) => d.id === docSpec.id);
    const footer = document.getElementById("docFooterNav");
    if (footer) {
      footer.textContent = "";
      if (idx > 0) {
        const prevSpec = manifest.docs[idx - 1];
        const pv = prevSpec.variants[currentLang] || prevSpec.variants.en;
        const pBtn = document.createElement("button");
        pBtn.type = "button";
        pBtn.className = "doc-pager-btn";
        pBtn.textContent = t.prev_doc + pv.short;
        pBtn.addEventListener("click", () => selectDocument(prevSpec.id, currentLang, "", true));
        footer.appendChild(pBtn);
      } else {
        footer.appendChild(document.createElement("span"));
      }
      if (idx >= 0 && idx < manifest.docs.length - 1) {
        const nextSpec = manifest.docs[idx + 1];
        const nv = nextSpec.variants[currentLang] || nextSpec.variants.en;
        const nBtn = document.createElement("button");
        nBtn.type = "button";
        nBtn.className = "doc-pager-btn";
        nBtn.textContent = t.next_doc + nv.short + " →";
        nBtn.addEventListener("click", () => selectDocument(nextSpec.id, currentLang, "", true));
        footer.appendChild(nBtn);
      }
    }
  }

  async function selectDocument(docId, lang, targetHash, updateHistory) {
    const spec = findDocSpec(docId);
    if (!spec) return;
    currentDocId = spec.id;
    if (lang === "ja" || lang === "en") {
      currentLang = lang;
      localStorage.setItem(STORAGE_LANG_KEY, currentLang);
    }

    updateChromeLanguage();
    renderDocSelectorList();

    const t = UI_STRINGS[currentLang] || UI_STRINGS.ja;
    const variant = spec.variants[currentLang] || spec.variants.en || spec.variants.ja;

    // Update document title & metadata sidebar
    document.title = variant.title + t.page_title_suffix;
    const fileEl = document.getElementById("metaFilePath");
    if (fileEl) fileEl.textContent = variant.rel_path;
    const statsEl = document.getElementById("metaStats");
    if (statsEl) {
      statsEl.textContent =
        variant.section_count + " " + t.sec_unit + " · " +
        variant.math_count.toLocaleString() + " " + t.eq_unit;
    }
    const ghLink = document.getElementById("metaGithubLink");
    const ghUrl = "https" + "://github.com/" + GITHUB_REPO + "/blob/main/" + variant.rel_path;
    if (ghLink) {
      ghLink.href = ghUrl;
      ghLink.textContent = t.gh_view;
    }

    // Banner above paper
    const bannerBadge = document.getElementById("bannerBadge");
    if (bannerBadge) bannerBadge.textContent = spec.badge;
    const bannerDesc = document.getElementById("bannerDesc");
    if (bannerDesc) bannerDesc.textContent = variant.desc;
    const bannerLangNote = document.getElementById("bannerLangNote");
    if (bannerLangNote) {
      if (spec.single_lang === "en" && currentLang === "ja") {
        bannerLangNote.textContent = t.en_only_note;
        bannerLangNote.style.display = "";
      } else {
        bannerLangNote.style.display = "none";
      }
    }
    const bannerGh = document.getElementById("bannerGithubLink");
    if (bannerGh) {
      bannerGh.href = ghUrl;
      bannerGh.textContent = variant.rel_path + " ↗";
    }

    const hasChapters = Array.isArray(variant.chapters) && variant.chapters.length > 0;
    updateFullModeBtn(hasChapters);
    renderToc(variant.toc || []);

    const cleanHash = decodeURIComponent((targetHash || "").replace(/^#/, ""));
    if (hasChapters) {
      if (cleanHash && variant.anchor_to_chapter && cleanHash in variant.anchor_to_chapter) {
        currentChapterIdx = variant.anchor_to_chapter[cleanHash];
      } else if (currentChapterIdx < 0 || currentChapterIdx >= variant.chapters.length) {
        currentChapterIdx = 0;
      }
    } else {
      currentChapterIdx = 0;
    }

    if (updateHistory) {
      const url = new URL(window.location.href);
      url.searchParams.set("doc", currentDocId);
      url.searchParams.set("lang", currentLang);
      url.hash = cleanHash ? ("#" + encodeURIComponent(cleanHash)) : "";
      window.history.pushState({ doc: currentDocId, lang: currentLang }, "", url.toString());
    }

    const mount = document.getElementById("docBodyMount");
    if (!mount) return;

    const appendHtmlToFrag = (dest, htmlStr) => {
      const parsed = new DOMParser().parseFromString(htmlStr, "text/html");
      Array.from(parsed.body.childNodes).forEach((n) => dest.appendChild(document.adoptNode(n)));
    };

    try {
      if (hasChapters && !fullDocMode) {
        const chMeta = variant.chapters[currentChapterIdx];
        if (!pageCache.has(variant.preamble_url) || !pageCache.has(chMeta.url)) {
          mount.textContent = "";
          const loadingDiv = document.createElement("div");
          loadingDiv.className = "doc-loading";
          loadingDiv.textContent = t.loading;
          mount.appendChild(loadingDiv);
        }
        const [preHtml, chHtml] = await Promise.all([
          fetchCachedHtml(variant.preamble_url),
          fetchCachedHtml(chMeta.url),
        ]);
        const frag = document.createDocumentFragment();
        if (currentChapterIdx === 0) {
          appendHtmlToFrag(frag, preHtml);
        } else {
          const det = document.createElement("details");
          det.className = "doc-preamble-fold no-print";
          const sum = document.createElement("summary");
          sum.textContent = t.fold_summary;
          det.appendChild(sum);
          appendHtmlToFrag(det, preHtml);
          frag.appendChild(det);
        }
        frag.appendChild(buildChapterPagerNode(spec, variant, currentChapterIdx));
        appendHtmlToFrag(frag, chHtml);
        frag.appendChild(buildChapterPagerNode(spec, variant, currentChapterIdx));
        mount.textContent = "";
        mount.appendChild(frag);
      } else if (hasChapters && fullDocMode) {
        mount.textContent = "";
        const loadingDiv = document.createElement("div");
        loadingDiv.className = "doc-loading";
        loadingDiv.textContent = t.loading;
        mount.appendChild(loadingDiv);
        const urls = [variant.preamble_url, ...variant.chapters.map((c) => c.url)];
        const parts = await Promise.all(urls.map((u) => fetchCachedHtml(u)));
        const frag = document.createDocumentFragment();
        appendHtmlToFrag(frag, parts.join("\n"));
        mount.textContent = "";
        mount.appendChild(frag);
      } else {
        if (!pageCache.has(variant.page_url)) {
          mount.textContent = "";
          const loadingDiv = document.createElement("div");
          loadingDiv.className = "doc-loading";
          loadingDiv.textContent = t.loading;
          mount.appendChild(loadingDiv);
        }
        const htmlFragment = await fetchCachedHtml(variant.page_url);
        const frag = document.createDocumentFragment();
        appendHtmlToFrag(frag, htmlFragment);
        mount.textContent = "";
        mount.appendChild(frag);
      }
    } catch (err) {
      mount.textContent = "";
      const errDiv = document.createElement("div");
      errDiv.className = "doc-loading";
      errDiv.textContent = "Failed to load document (" + err.message + ")";
      mount.appendChild(errDiv);
      return;
    }

    enhanceMountedArticle(spec, variant);
    setupScrollSpy();
    runInDocSearch(false);

    if (cleanHash) {
      requestAnimationFrame(() => {
        const target = document.getElementById(cleanHash);
        if (target) target.scrollIntoView({ behavior: "auto", block: "start" });
      });
    } else {
      window.scrollTo({ top: 0, behavior: "auto" });
    }
  }

  function clearSearchHighlights() {
    document.querySelectorAll("#docBodyMount .search-hit").forEach((el) => {
      el.classList.remove("search-hit", "current");
    });
    searchHits = [];
    searchIdx = -1;
    const cnt = document.getElementById("docSearchCount");
    if (cnt) cnt.textContent = "0/0";
  }

  function runInDocSearch(jumpToFirst) {
    clearSearchHighlights();
    const input = document.getElementById("docSearchInput");
    const q = (input ? input.value : "").trim().toLowerCase();
    if (q.length < 2) return;

    const mount = document.getElementById("docBodyMount");
    if (!mount) return;

    const candidates = mount.querySelectorAll("h2, h3, h4, p, li, tr, .math-display, pre");
    candidates.forEach((el) => {
      const text = (el.textContent || "").toLowerCase();
      const tex = (el.getAttribute("data-tex") || "").toLowerCase();
      if (text.includes(q) || tex.includes(q)) {
        el.classList.add("search-hit");
        searchHits.push(el);
      }
    });

    const cnt = document.getElementById("docSearchCount");
    if (searchHits.length === 0) {
      if (cnt) cnt.textContent = "0/0";
      return;
    }
    searchIdx = 0;
    searchHits[0].classList.add("current");
    if (cnt) cnt.textContent = "1/" + searchHits.length;
    if (jumpToFirst) {
      searchHits[0].scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  function stepSearchHit(delta) {
    if (!searchHits.length) return;
    if (searchIdx >= 0 && searchHits[searchIdx]) {
      searchHits[searchIdx].classList.remove("current");
    }
    searchIdx = (searchIdx + delta + searchHits.length) % searchHits.length;
    const target = searchHits[searchIdx];
    target.classList.add("current");
    target.scrollIntoView({ behavior: "smooth", block: "center" });
    const cnt = document.getElementById("docSearchCount");
    if (cnt) cnt.textContent = (searchIdx + 1) + "/" + searchHits.length;
  }

  function syncTopbarHeight() {
    const tb = document.querySelector(".topbar");
    if (tb) {
      document.documentElement.style.setProperty("--topbar-h", Math.ceil(tb.getBoundingClientRect().height) + "px");
    }
  }

  function setMobileSidebarOpen(open) {
    const sb = document.getElementById("docsSidebar");
    const bd = document.getElementById("docsSidebarBackdrop");
    const btn = document.getElementById("btnMobileMenu");
    const next = Boolean(open);
    if (sb) sb.classList.toggle("open", next);
    if (bd) bd.classList.toggle("open", next);
    if (btn) btn.setAttribute("aria-expanded", String(next));
    document.body.classList.toggle("mobile-nav-open", next && window.innerWidth <= 980);
  }

  function closeMobileSidebar() {
    setMobileSidebarOpen(false);
  }

  function setMobileSearchOpen(open) {
    const box = document.getElementById("docSearchBox");
    const btn = document.getElementById("btnMobileSearchToggle");
    const tools = document.getElementById("docToolsGroup");
    const tBtn = document.getElementById("btnMobileToolsToggle");
    const next = Boolean(open);
    if (box) box.classList.toggle("mobile-open", next);
    if (btn) btn.setAttribute("aria-expanded", String(next));
    if (next) {
      if (tools) tools.classList.remove("mobile-open");
      if (tBtn) tBtn.setAttribute("aria-expanded", "false");
      const inp = document.getElementById("docSearchInput");
      if (inp) setTimeout(() => inp.focus(), 40);
    }
    syncTopbarHeight();
  }

  function setMobileToolsOpen(open) {
    const tools = document.getElementById("docToolsGroup");
    const btn = document.getElementById("btnMobileToolsToggle");
    const box = document.getElementById("docSearchBox");
    const sBtn = document.getElementById("btnMobileSearchToggle");
    const next = Boolean(open);
    if (tools) tools.classList.toggle("mobile-open", next);
    if (btn) btn.setAttribute("aria-expanded", String(next));
    if (next) {
      if (box) box.classList.remove("mobile-open");
      if (sBtn) sBtn.setAttribute("aria-expanded", "false");
    }
    syncTopbarHeight();
  }

  function bindEvents() {
    document.querySelectorAll(".lang-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextLang = btn.getAttribute("data-lang");
        if (nextLang && nextLang !== currentLang) {
          let h2Idx = -1;
          const activeToc = document.querySelector("#docTocNav .toc-link.h2.active");
          if (activeToc) {
            const allH2 = Array.from(document.querySelectorAll("#docTocNav .toc-link.h2"));
            h2Idx = allH2.indexOf(activeToc);
          }
          selectDocument(currentDocId, nextLang, "", true).then(() => {
            const spec = findDocSpec(currentDocId);
            const v = spec ? (spec.variants[currentLang] || spec.variants.en) : null;
            const sharded = v && Array.isArray(v.chapters) && v.chapters.length > 0 && !fullDocMode;
            if (!sharded && h2Idx > 0) {
              const newH2s = document.querySelectorAll("#docBodyMount h2[id]");
              if (newH2s[h2Idx]) {
                newH2s[h2Idx].scrollIntoView({ behavior: "auto", block: "start" });
              }
            }
          });
        }
      });
    });

    const btnFullDoc = document.getElementById("btnToggleFullDoc");
    if (btnFullDoc) {
      btnFullDoc.addEventListener("click", () => {
        fullDocMode = !fullDocMode;
        const h = decodeURIComponent((window.location.hash || "").replace(/^#/, ""));
        selectDocument(currentDocId, currentLang, h, false);
      });
    }

    const btnSerif = document.getElementById("btnToggleSerif");
    if (btnSerif) {
      btnSerif.addEventListener("click", () => {
        const on = document.body.classList.toggle("serif-mode");
        localStorage.setItem(STORAGE_SERIF_KEY, on ? "1" : "0");
      });
    }

    const btnPrint = document.getElementById("btnPrintDoc");
    if (btnPrint) {
      btnPrint.addEventListener("click", () => window.print());
    }

    const btnLink = document.getElementById("btnCopyLink");
    if (btnLink) {
      btnLink.addEventListener("click", async () => {
        const t = UI_STRINGS[currentLang] || UI_STRINGS.ja;
        try {
          await navigator.clipboard.writeText(window.location.href);
          showToast(t.copied_link);
        } catch (_e) {}
      });
    }

    const btnMobile = document.getElementById("btnMobileMenu");
    if (btnMobile) {
      btnMobile.addEventListener("click", () => {
        const sb = document.getElementById("docsSidebar");
        const isOpen = sb ? sb.classList.contains("open") : false;
        setMobileSidebarOpen(!isOpen);
      });
    }
    const btnCloseSb = document.getElementById("btnCloseDocsSidebar");
    if (btnCloseSb) btnCloseSb.addEventListener("click", closeMobileSidebar);
    const bdSb = document.getElementById("docsSidebarBackdrop");
    if (bdSb) bdSb.addEventListener("click", closeMobileSidebar);

    const btnMobSearch = document.getElementById("btnMobileSearchToggle");
    if (btnMobSearch) {
      btnMobSearch.addEventListener("click", () => {
        const box = document.getElementById("docSearchBox");
        setMobileSearchOpen(!(box && box.classList.contains("mobile-open")));
      });
    }
    const btnMobTools = document.getElementById("btnMobileToolsToggle");
    if (btnMobTools) {
      btnMobTools.addEventListener("click", () => {
        const tools = document.getElementById("docToolsGroup");
        setMobileToolsOpen(!(tools && tools.classList.contains("mobile-open")));
      });
    }
    window.addEventListener("resize", () => {
      syncTopbarHeight();
      if (window.innerWidth > 980) {
        setMobileSidebarOpen(false);
        setMobileSearchOpen(false);
        setMobileToolsOpen(false);
      }
    });

    const tocFilter = document.getElementById("tocFilterInput");
    if (tocFilter) {
      tocFilter.addEventListener("input", applyTocFilter);
    }

    const btnExp = document.getElementById("btnTocExpand");
    if (btnExp) {
      btnExp.addEventListener("click", () => {
        document.querySelectorAll("#docTocNav .toc-subs").forEach((el) => el.classList.remove("collapsed"));
        document.querySelectorAll("#docTocNav .toc-toggle").forEach((el) => { el.textContent = "▾"; });
      });
    }
    const btnCol = document.getElementById("btnTocCollapse");
    if (btnCol) {
      btnCol.addEventListener("click", () => {
        document.querySelectorAll("#docTocNav .toc-subs").forEach((el) => el.classList.add("collapsed"));
        document.querySelectorAll("#docTocNav .toc-toggle").forEach((el) => { el.textContent = "▸"; });
      });
    }

    const sInput = document.getElementById("docSearchInput");
    if (sInput) {
      let timer = null;
      sInput.addEventListener("input", () => {
        clearTimeout(timer);
        timer = setTimeout(() => runInDocSearch(true), 180);
      });
      sInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          stepSearchHit(e.shiftKey ? -1 : 1);
        }
      });
    }
    const sPrev = document.getElementById("btnSearchPrev");
    if (sPrev) sPrev.addEventListener("click", () => stepSearchHit(-1));
    const sNext = document.getElementById("btnSearchNext");
    if (sNext) sNext.addEventListener("click", () => stepSearchHit(1));
    const sClear = document.getElementById("btnSearchClear");
    if (sClear) {
      sClear.addEventListener("click", () => {
        if (sInput) sInput.value = "";
        clearSearchHighlights();
      });
    }

    const lb = document.getElementById("lightbox");
    if (lb) {
      lb.addEventListener("click", () => lb.classList.remove("open"));
    }
    const lbClose = document.getElementById("btnDocsLightboxClose");
    if (lbClose && lb) {
      lbClose.addEventListener("click", (e) => {
        e.stopPropagation();
        lb.classList.remove("open");
      });
    }
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (lb && lb.classList.contains("open")) {
          lb.classList.remove("open");
          return;
        }
        closeMobileSidebar();
      }
    });

    window.addEventListener("popstate", () => {
      const params = new URLSearchParams(window.location.search);
      const d = params.get("doc") || "formulation";
      const l = params.get("lang") || currentLang;
      const h = decodeURIComponent((window.location.hash || "").replace(/^#/, ""));
      selectDocument(d, l, h, false);
    });
  }

  async function init() {
    detectInitialState();
    bindEvents();
    updateChromeLanguage();
    syncTopbarHeight();
    const tb = document.querySelector(".topbar");
    if (tb && "ResizeObserver" in window) {
      new ResizeObserver(syncTopbarHeight).observe(tb);
    }

    const resp = await fetch(MANIFEST_URL);
    if (!resp.ok) return;
    manifest = await resp.json();

    const initHash = decodeURIComponent((window.location.hash || "").replace(/^#/, ""));
    await selectDocument(currentDocId, currentLang, initHash, false);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
"""


def build_docs_index_html(
    css_ver: str,
    js_ver: str,
    github_repo: str = "k1bb/aoba",
    aoba_version: str = "3.3.1",
) -> str:
    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="description" content="AOBA (Ab initio Ocean-Biosphere-Atmosphere Model) 数理定式化仕様書・HESM社会経済定式化・アーキテクチャ・性能検証 Web ドキュメントリーダー (KaTeX 数式対応)">
<title>AOBA モデルドキュメント — 数理定式化・アーキテクチャ仕様書</title>
<link rel="icon" type="image/svg+xml" href="../assets/aoba_icon.svg">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&amp;family=IBM+Plex+Sans+JP:wght@400;500;600;700&amp;family=IBM+Plex+Sans:ital,wght@0,400;0,600;0,700;1,400&amp;family=IBM+Plex+Serif:ital,wght@0,400;0,600;0,700;1,400&amp;display=swap" rel="stylesheet">
<link rel="stylesheet" href="../katex/katex.min.css">
<link rel="stylesheet" href="docs.css?v={css_ver}">
</head>
<body>

<header class="topbar no-print">
  <div class="topbar-left">
    <button type="button" class="btn-tool mobile-menu-btn" id="btnMobileMenu" aria-expanded="false" aria-controls="docsSidebar">☰ 目次</button>
    <a href="../" class="brand-link" title="AOBA 公式ホームページへ">
      <img src="../assets/aoba_icon.svg" alt="AOBA" class="brand-icon">
      <span>AOBA</span>
      <span class="version-pill">v{html.escape(aoba_version)}</span>
    </a>
    <nav class="site-nav" aria-label="AOBA サイトナビゲーション">
      <a href="../" class="site-nav-link" id="navHomeLink">🏠 ホーム</a>
      <a href="./" class="site-nav-link active" id="navDocsLink">📐 ドキュメント</a>
      <a href="?doc=rce_gallery&amp;lang=ja" class="site-nav-link" id="navVideosLink" data-doc-link="rce_gallery" data-doc-lang="ja">🎬 RCE・海洋動画</a>
      <a href="../textbook/" class="site-nav-link" id="navTextbookLink">📘 ESM 教科書</a>
    </nav>
  </div>

  <div class="topbar-right">
    <div class="search-box" id="docSearchBox" role="search">
      <input type="search" id="docSearchInput" placeholder="本文・数式・パラメタ検索...">
      <span class="search-count" id="docSearchCount">0/0</span>
      <button type="button" class="icon-btn" id="btnSearchPrev" title="前の一致 (Shift+Enter)">▲</button>
      <button type="button" class="icon-btn" id="btnSearchNext" title="次の一致 (Enter)">▼</button>
      <button type="button" class="icon-btn" id="btnSearchClear" title="検索クリア">✕</button>
    </div>
    <div class="doc-tools-group" id="docToolsGroup">
      <button type="button" class="btn-tool" id="btnToggleFullDoc" style="display:none;">📄 全章一括</button>
      <button type="button" class="btn-tool" id="btnToggleSerif">明朝 / ゴシック</button>
      <button type="button" class="btn-tool" id="btnCopyLink">🔗 リンク</button>
      <button type="button" class="btn-tool" id="btnPrintDoc">🖨 印刷</button>
    </div>
    <div class="topbar-quick-actions">
      <button type="button" class="btn-tool mobile-only-btn" id="btnMobileSearchToggle" aria-expanded="false" aria-controls="docSearchBox" title="本文・数式検索">🔍</button>
      <button type="button" class="btn-tool mobile-only-btn" id="btnMobileToolsToggle" aria-expanded="false" aria-controls="docToolsGroup" title="表示設定">⚙️</button>
      <div class="lang-switch" role="group" aria-label="Language toggle">
        <button type="button" class="lang-btn active" data-lang="ja">JA</button>
        <button type="button" class="lang-btn" data-lang="en">EN</button>
      </div>
    </div>
  </div>
</header>

<div class="layout">
  <div class="sidebar-backdrop no-print" id="docsSidebarBackdrop"></div>
  <aside class="sidebar no-print" id="docsSidebar" aria-label="モデルドキュメント一覧と目次">
    <div class="sidebar-mobile-head">
      <div class="sidebar-mobile-portal">
        <a href="../" class="sidebar-mobile-link" id="mobNavHome">🏠 ホーム</a>
        <a href="../textbook/" class="sidebar-mobile-link" id="mobNavTextbook">📘 ESM 教科書</a>
      </div>
      <button type="button" class="sidebar-close-btn" id="btnCloseDocsSidebar" aria-label="メニューを閉じる">✕</button>
    </div>
    <div class="sidebar-group-label" id="catCoreLabel">主要仕様書 (AOBA Studio 準拠)</div>
    <div class="doc-selector-list" id="docListCore"></div>

    <div class="sidebar-group-label" id="catGuidesLabel">性能検証・ガイド・開発履歴</div>
    <div class="doc-selector-list" id="docListGuides"></div>

    <div class="doc-meta-box">
      <div class="doc-meta-row">
        <span class="doc-meta-file" id="metaFilePath">docs/formulation_ja.md</span>
        <a class="doc-gh-link" id="metaGithubLink" href="{HTTPS}github.com/k1bb/aoba" target="_blank" rel="noopener">GitHub 原稿 ↗</a>
      </div>
      <div id="metaStats">-</div>
    </div>

    <div class="toc-header-row">
      <span class="sidebar-group-label" id="tocHeaderTitle">目次 (クリックで移動)</span>
      <span class="toc-mini-btns">
        <button type="button" id="btnTocExpand">展開</button>
        <span>/</span>
        <button type="button" id="btnTocCollapse">折りたたみ</button>
      </span>
    </div>
    <input type="search" class="toc-filter" id="tocFilterInput" placeholder="見出しで絞り込み...">
    <nav class="toc-nav" id="docTocNav"></nav>
  </aside>

  <main class="main-wrap">
    <article class="paper" id="docPaper">
      <div class="doc-banner no-print">
        <div class="doc-banner-left">
          <span class="doc-badge-pill" id="bannerBadge">12 Chapters</span>
          <span id="bannerDesc">KaTeX 数式レンダリング対応 Web ドキュメントリーダー</span>
          <span class="doc-lang-note" id="bannerLangNote" style="display:none;"></span>
        </div>
        <a class="doc-gh-link" id="bannerGithubLink" href="{HTTPS}github.com/{html.escape(github_repo)}" target="_blank" rel="noopener">GitHub ↗</a>
      </div>
      <div class="doc-ai-notice no-print" role="note" aria-label="AI生成に関する明記と改善要望の案内">
        <div class="doc-ai-main">
          <span class="doc-ai-badge" id="docAiBadge">🤖 全AI生成 (モデル・HP・教科書)</span>
          <span id="docAiNoticeText">AOBA モデル本体（コード・259 GPU カーネル・数理定式化仕様書）、本公式 HP、およびオンライン教科書はすべて AI 生成です。数式や記述の誤りの指摘・改善要望は GitHub から歓迎します。</span>
        </div>
        <div class="doc-ai-links">
          <a class="doc-ai-pill" id="docAiIssuesLink" href="{HTTPS}github.com/{html.escape(github_repo)}/issues" target="_blank" rel="noopener">📝 GitHub Issues (改善要望) ↗</a>
          <a class="doc-ai-pill" id="docAiPrsLink" href="{HTTPS}github.com/{html.escape(github_repo)}/pulls" target="_blank" rel="noopener">🔧 Pull Requests ↗</a>
        </div>
      </div>
      <div id="docBodyMount">
        <div class="doc-loading">KaTeX レンダリング済みドキュメントを読み込み中...</div>
      </div>
      <nav class="doc-footer-nav no-print" id="docFooterNav" aria-label="前後のドキュメント移動"></nav>
    </article>
  </main>
</div>

<div class="lightbox" id="lightbox">
  <button type="button" class="lightbox-close" id="btnDocsLightboxClose" aria-label="閉じる">✕</button>
  <img id="lightboxImg" src="" alt="">
</div>
<div class="toast" id="toast" role="status" aria-live="polite"></div>

<script src="docs.js?v={js_ver}" defer></script>
</body>
</html>
"""


PORTAL_CSS = r"""
@font-face {
  font-family: "IBM Plex Math";
  src: url("https://cdn.jsdelivr.net/npm/@ibm/plex-math@1.1.0/fonts/complete/woff2/IBMPlexMath-Regular.woff2") format("woff2");
  font-weight: 400;
  font-style: normal;
  font-display: swap;
}
:root {
  --bg-dark: #070d19;
  --bg-navy: #0f172a;
  --bg-page: #f8fafc;
  --bg-card: #ffffff;
  --ink: #0f172a;
  --ink-body: #1e293b;
  --ink-muted: #475569;
  --teal: #0f766e;
  --teal-bright: #14b8a6;
  --sky: #0284c7;
  --sky-bright: #38bdf8;
  --indigo: #4f46e5;
  --amber: #d97706;
  --border: #e2e8f0;
  --sans: "IBM Plex Sans", "IBM Plex Sans JP", "Hiragino Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --math: "IBM Plex Math", "STIX Two Math", "Cambria Math", Georgia, serif;
  --serif: "IBM Plex Serif", "Hiragino Mincho ProN", "Noto Serif JP", "Yu Mincho", Georgia, serif;
}

* { box-sizing: border-box; }
html { scroll-behavior: smooth; font-size: 16px; overflow-x: clip; }
body {
  margin: 0;
  overflow-x: clip;
  background: var(--bg-page);
  color: var(--ink-body);
  font-family: var(--sans);
  line-height: 1.74;
  -webkit-font-smoothing: antialiased;
}
button, input, select, textarea { font-family: var(--sans); }
code { font-family: var(--mono); }

html[data-site-lang="ja"] .lang-en { display: none !important; }
html[data-site-lang="en"] .lang-ja { display: none !important; }

/* Global Sticky Header */
.topbar {
  position: sticky;
  top: 0;
  z-index: 90;
  min-height: 58px;
  background: rgba(7, 13, 25, 0.94);
  backdrop-filter: blur(12px);
  color: #f8fafc;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  padding: 8px 24px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.18);
}
.topbar-left {
  display: flex;
  align-items: center;
  gap: 16px;
  flex-wrap: wrap;
}
.brand-link {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  color: #ffffff;
  text-decoration: none;
  font-weight: 800;
  font-size: 1.05rem;
  letter-spacing: 0.03em;
}
.brand-icon {
  width: 30px;
  height: 30px;
  border-radius: 7px;
}
.version-pill {
  font-family: var(--mono);
  font-size: 0.73rem;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 999px;
  background: rgba(20, 184, 166, 0.18);
  color: #5eead4;
  border: 1px solid rgba(94, 234, 212, 0.36);
}
.site-nav {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  background: rgba(30, 41, 59, 0.8);
  padding: 3px;
  border-radius: 9px;
  border: 1px solid rgba(148, 163, 184, 0.2);
  flex-wrap: wrap;
}
.site-nav-link {
  color: #cbd5e1;
  text-decoration: none;
  font-size: 0.82rem;
  font-weight: 600;
  padding: 5px 12px;
  border-radius: 6px;
  transition: background 0.15s, color 0.15s;
}
.site-nav-link:hover {
  color: #ffffff;
  background: rgba(148, 163, 184, 0.15);
}
.site-nav-link.active {
  background: linear-gradient(135deg, #0f766e 0%, #0284c7 100%);
  color: #ffffff;
}
.topbar-right {
  display: flex;
  align-items: center;
  gap: 10px;
}
.ext-pill {
  color: #cbd5e1;
  text-decoration: none;
  font-size: 0.80rem;
  font-weight: 600;
  padding: 5px 11px;
  border-radius: 7px;
  border: 1px solid rgba(148, 163, 184, 0.28);
  background: rgba(30, 41, 59, 0.65);
}
.ext-pill:hover { color: #ffffff; border-color: #38bdf8; }

.lang-switch {
  display: inline-flex;
  border: 1px solid #38bdf8;
  border-radius: 7px;
  overflow: hidden;
  background: #0f172a;
}
.lang-btn {
  background: transparent;
  border: none;
  color: #94a3b8;
  font-size: 0.77rem;
  font-weight: 800;
  padding: 5px 10px;
  cursor: pointer;
}
.lang-btn.active {
  background: #0284c7;
  color: #ffffff;
}

/* Hero Section */
.hero {
  position: relative;
  background:
    radial-gradient(900px 420px at 15% 12%, rgba(20, 184, 166, 0.22), transparent 65%),
    radial-gradient(850px 420px at 85% 18%, rgba(2, 132, 199, 0.24), transparent 65%),
    linear-gradient(180deg, #070d19 0%, #0f172a 100%);
  color: #f8fafc;
  padding: 58px 24px 52px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.2);
}
.container {
  max-width: 1180px;
  margin: 0 auto;
}
.hero-top {
  display: grid;
  grid-template-columns: minmax(0, 1.35fr) minmax(280px, 0.85fr);
  gap: 32px;
  align-items: center;
}
.hero-kicker {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  font-size: 0.78rem;
  font-weight: 700;
  color: #5eead4;
  background: rgba(15, 118, 110, 0.24);
  border: 1px solid rgba(94, 234, 212, 0.34);
  padding: 5px 13px;
  border-radius: 999px;
  margin-bottom: 14px;
}
.ai-provenance-banner {
  margin-top: 22px;
  padding: 16px 20px;
  border-radius: 14px;
  background: linear-gradient(135deg, rgba(30, 27, 75, 0.78) 0%, rgba(15, 23, 42, 0.88) 55%, rgba(19, 78, 74, 0.65) 100%);
  border: 1px solid rgba(129, 140, 248, 0.45);
  box-shadow: 0 10px 26px rgba(2, 6, 23, 0.35);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 14px 20px;
}
.ai-provenance-body {
  flex: 1 1 540px;
  font-size: 0.88rem;
  line-height: 1.68;
  color: #e2e8f0;
}
.ai-provenance-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 9px;
  margin-bottom: 5px;
}
.ai-provenance-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 800;
  letter-spacing: 0.03em;
  color: #ffffff;
  background: linear-gradient(135deg, #4f46e5 0%, #0d9488 100%);
  border: 1px solid rgba(165, 180, 252, 0.55);
}
.ai-provenance-title {
  font-weight: 800;
  font-size: 0.94rem;
  color: #f8fafc;
}
.ai-provenance-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 9px;
  align-items: center;
}
.btn-ai-gh {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 8px 14px;
  border-radius: 9px;
  font-size: 0.82rem;
  font-weight: 700;
  text-decoration: none;
  color: #f8fafc;
  background: rgba(79, 70, 229, 0.35);
  border: 1px solid rgba(165, 180, 252, 0.55);
  transition: background 0.16s, transform 0.12s, border-color 0.16s;
  white-space: nowrap;
}
.btn-ai-gh:hover {
  background: rgba(99, 102, 241, 0.55);
  border-color: #c7d2fe;
  transform: translateY(-1px);
}
.btn-ai-gh.secondary {
  background: rgba(15, 118, 110, 0.32);
  border-color: rgba(94, 234, 212, 0.48);
}
.btn-ai-gh.secondary:hover {
  background: rgba(20, 184, 166, 0.48);
  border-color: #99f6e4;
}
.hero h1 {
  margin: 0 0 10px;
  font-size: clamp(2.05rem, 3.6vw, 2.95rem);
  line-height: 1.18;
  letter-spacing: -0.01em;
  font-weight: 900;
  color: #ffffff;
}
.hero-acronym {
  background: linear-gradient(135deg, #5eead4 0%, #38bdf8 55%, #a5b4fc 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
.hero-lead {
  font-size: 1.01rem;
  line-height: 1.78;
  color: #cbd5e1;
  margin: 0 0 24px;
}
.cta-row {
  display: flex;
  flex-wrap: wrap;
  gap: 11px;
}
.btn-cta {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 11px 18px;
  border-radius: 10px;
  font-size: 0.90rem;
  font-weight: 700;
  text-decoration: none;
  transition: transform 0.14s, filter 0.14s, border-color 0.14s;
}
.btn-cta:hover { transform: translateY(-1px); filter: brightness(1.06); }
.btn-cta.primary-docs {
  background: linear-gradient(135deg, #0f766e 0%, #0284c7 100%);
  color: #ffffff;
  border: 1px solid #38bdf8;
  box-shadow: 0 6px 20px rgba(2, 132, 199, 0.32);
}
.btn-cta.primary-book {
  background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
  color: #f8fafc;
  border: 1px solid #5eead4;
  box-shadow: 0 6px 18px rgba(20, 184, 166, 0.18);
}
.btn-cta.secondary {
  background: rgba(30, 41, 59, 0.72);
  color: #e2e8f0;
  border: 1px solid rgba(148, 163, 184, 0.35);
}

.hero-visual-card {
  background: rgba(15, 23, 42, 0.78);
  border: 1px solid rgba(148, 163, 184, 0.28);
  border-radius: 16px;
  padding: 16px;
  box-shadow: 0 14px 36px rgba(0, 0, 0, 0.35);
}
.hero-visual-card img {
  width: 100%;
  height: auto;
  border-radius: 10px;
  background: #ffffff;
  padding: 6px;
  cursor: zoom-in;
  display: block;
}
.hero-visual-cap {
  margin-top: 9px;
  font-size: 0.77rem;
  color: #94a3b8;
  text-align: center;
}

.metrics-grid {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 12px;
  margin-top: 34px;
}
.metric-card {
  background: rgba(30, 41, 59, 0.65);
  border: 1px solid rgba(148, 163, 184, 0.22);
  border-radius: 12px;
  padding: 13px 14px;
}
.metric-val {
  font-family: var(--mono);
  font-size: 1.24rem;
  font-weight: 900;
  color: #5eead4;
  line-height: 1.2;
  margin-bottom: 4px;
}
.metric-lbl {
  font-size: 0.75rem;
  color: #cbd5e1;
  line-height: 1.4;
}

/* Content Sections */
.section {
  padding: 54px 24px;
}
.section.alt {
  background: #f1f5f9;
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
}
.sec-head {
  margin-bottom: 26px;
}
.sec-eyebrow {
  font-size: 0.76rem;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--teal);
  margin-bottom: 4px;
}
.sec-head h2 {
  margin: 0 0 8px;
  font-size: 1.65rem;
  color: var(--ink);
  line-height: 1.3;
}
.sec-head p {
  margin: 0;
  color: var(--ink-muted);
  font-size: 0.96rem;
  max-width: 860px;
}

/* Documentation Hub Grid */
.docs-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 16px;
}
.doc-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 13px;
  padding: 18px 20px;
  text-decoration: none;
  color: inherit;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 12px;
  transition: transform 0.15s, box-shadow 0.15s, border-color 0.15s;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}
.doc-card:hover {
  transform: translateY(-2px);
  border-color: #0284c7;
  box-shadow: 0 10px 24px rgba(2, 132, 199, 0.11);
}
.doc-card.featured {
  border-color: rgba(15, 118, 110, 0.45);
  background: linear-gradient(180deg, #f0fdfa 0%, #ffffff 42%);
}
.doc-card-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.doc-file-tag {
  font-family: var(--mono);
  font-size: 0.73rem;
  color: #0f766e;
  background: rgba(15, 118, 110, 0.1);
  padding: 2px 8px;
  border-radius: 6px;
  font-weight: 700;
}
.doc-eq-tag {
  font-size: 0.72rem;
  font-weight: 700;
  color: #0369a1;
  background: #e0f2fe;
  padding: 2px 8px;
  border-radius: 999px;
}
.doc-card h3 {
  margin: 8px 0 6px;
  font-size: 1.04rem;
  color: var(--ink);
  line-height: 1.38;
}
.doc-card p {
  margin: 0;
  font-size: 0.85rem;
  color: var(--ink-muted);
  line-height: 1.62;
}
.doc-card-go {
  font-size: 0.81rem;
  font-weight: 700;
  color: #0284c7;
}

/* Interactive Architecture SVG Explorer */
.arch-explorer {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 20px;
  box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
}
.arch-tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
  margin-bottom: 18px;
}
.arch-tab-btn {
  background: #f1f5f9;
  border: 1px solid #cbd5e1;
  color: #334155;
  border-radius: 8px;
  padding: 7px 12px;
  font-size: 0.80rem;
  font-weight: 700;
  cursor: pointer;
  transition: background 0.14s, color 0.14s, border-color 0.14s;
}
.arch-tab-btn:hover { background: #e2e8f0; color: #0f172a; }
.arch-tab-btn.active {
  background: linear-gradient(135deg, #0f766e 0%, #0284c7 100%);
  color: #ffffff;
  border-color: transparent;
}
.arch-stage {
  display: grid;
  grid-template-columns: minmax(0, 1.45fr) minmax(260px, 0.75fr);
  gap: 22px;
  align-items: center;
}
.arch-fig-box {
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  padding: 12px;
  text-align: center;
}
.arch-fig-box img {
  max-width: 100%;
  max-height: 460px;
  width: auto;
  height: auto;
  cursor: zoom-in;
}
.arch-info h3 {
  margin: 0 0 10px;
  font-size: 1.15rem;
  color: var(--ink);
  line-height: 1.4;
}
.arch-info p {
  margin: 0 0 16px;
  font-size: 0.90rem;
  color: var(--ink-muted);
  line-height: 1.7;
}

/* 6 Pillars Grid */
.pillars-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 18px;
}
.pillar-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 20px 22px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 14px;
}
.pillar-icon {
  font-size: 1.45rem;
  margin-bottom: 4px;
}
.pillar-card h3 {
  margin: 0 0 8px;
  font-size: 1.05rem;
  color: var(--ink);
  line-height: 1.4;
}
.pillar-card p {
  margin: 0;
  font-size: 0.86rem;
  color: var(--ink-muted);
  line-height: 1.66;
}
.pillar-links {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  padding-top: 8px;
  border-top: 1px solid #f1f5f9;
}
.mini-link {
  font-size: 0.77rem;
  font-weight: 700;
  color: #0f766e;
  background: #f0fdfa;
  border: 1px solid #99f6e4;
  padding: 3px 9px;
  border-radius: 6px;
  text-decoration: none;
}
.mini-link.book {
  color: #0369a1;
  background: #eff6ff;
  border-color: #bae6fd;
}
.mini-link:hover { filter: brightness(0.96); }

/* Textbook Showcase Card */
.textbook-showcase {
  background: linear-gradient(135deg, #0f172a 0%, #132a3e 100%);
  color: #f8fafc;
  border-radius: 18px;
  padding: 32px 34px;
  border: 1px solid rgba(56, 189, 248, 0.3);
  box-shadow: 0 12px 34px rgba(15, 23, 42, 0.16);
}
.tb-top {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 20px;
  margin-bottom: 22px;
}
.tb-top h3 {
  margin: 6px 0 8px;
  font-size: 1.48rem;
  color: #ffffff;
}
.tb-top p {
  margin: 0;
  color: #cbd5e1;
  max-width: 760px;
  font-size: 0.93rem;
}
.tb-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 20px;
}
.tb-badge {
  font-size: 0.76rem;
  font-weight: 700;
  padding: 4px 10px;
  border-radius: 999px;
  background: rgba(20, 184, 166, 0.18);
  color: #5eead4;
  border: 1px solid rgba(94, 234, 212, 0.3);
}
.tb-chapters-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 9px;
}
.tb-ch-link {
  display: block;
  background: rgba(30, 41, 59, 0.78);
  border: 1px solid rgba(148, 163, 184, 0.22);
  color: #e2e8f0;
  text-decoration: none;
  padding: 8px 12px;
  border-radius: 8px;
  font-size: 0.81rem;
  font-weight: 600;
  transition: background 0.14s, border-color 0.14s;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.tb-ch-link:hover {
  background: rgba(15, 118, 110, 0.4);
  border-color: #5eead4;
  color: #ffffff;
}

/* Quick Start & Benchmarks */
.two-col {
  display: grid;
  grid-template-columns: minmax(0, 1.05fr) minmax(0, 0.95fr);
  gap: 24px;
  align-items: start;
}
.code-card, .bench-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 22px 24px;
}
.code-card h3, .bench-card h3 {
  margin: 0 0 10px;
  font-size: 1.12rem;
  color: var(--ink);
}
.cmd-block {
  position: relative;
  background: #0f172a;
  color: #e2e8f0;
  border-radius: 10px;
  padding: 14px 16px;
  font-family: var(--mono);
  font-size: 0.81rem;
  line-height: 1.62;
  overflow-x: auto;
  margin: 12px 0;
  white-space: pre;
}
.copy-cmd-btn {
  position: absolute;
  top: 8px;
  right: 8px;
  background: #1e293b;
  color: #cbd5e1;
  border: 1px solid #475569;
  border-radius: 6px;
  padding: 3px 9px;
  font-size: 0.72rem;
  cursor: pointer;
}
.copy-cmd-btn:hover { background: #334155; color: #ffffff; }

.bench-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.83rem;
  margin-top: 10px;
}
.bench-table th {
  background: #f1f5f9;
  color: #0f172a;
  text-align: left;
  padding: 8px 10px;
  border-bottom: 2px solid #cbd5e1;
}
.bench-table td {
  padding: 8px 10px;
  border-bottom: 1px solid #e2e8f0;
}
.sypd-hi {
  font-family: var(--mono);
  font-weight: 800;
  color: #0f766e;
}

.footer {
  background: #070d19;
  color: #94a3b8;
  padding: 32px 24px;
  font-size: 0.83rem;
  border-top: 1px solid rgba(148, 163, 184, 0.18);
}
.footer-inner {
  max-width: 1180px;
  margin: 0 auto;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 14px;
}
.footer a { color: #7dd3fc; text-decoration: none; }
.footer a:hover { text-decoration: underline; }

.lightbox {
  display: none;
  position: fixed;
  inset: 0;
  z-index: 200;
  background: rgba(7, 13, 25, 0.9);
  align-items: center;
  justify-content: center;
  padding: 24px;
  cursor: zoom-out;
}
.lightbox.open { display: flex; }
.lightbox img {
  max-width: 95vw;
  max-height: 92vh;
  background: #ffffff;
  border-radius: 10px;
  padding: 10px;
}
.lightbox-close {
  position: fixed;
  top: max(14px, env(safe-area-inset-top));
  right: max(14px, env(safe-area-inset-right));
  width: 40px;
  height: 40px;
  border-radius: 999px;
  border: 1px solid rgba(148, 163, 184, 0.5);
  background: rgba(15, 23, 42, 0.85);
  color: #f8fafc;
  font-size: 1.05rem;
  font-weight: 700;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  z-index: 205;
}
.bench-table-wrap {
  overflow-x: auto;
  -webkit-overflow-scrolling: touch;
  margin-top: 10px;
  border: 1px solid var(--border);
  border-radius: 9px;
}
.bench-table-wrap .bench-table {
  margin-top: 0;
}

.nav-label-short { display: none; }
.nav-label-full { display: inline; }

@media (max-width: 1024px) {
  .hero-top, .arch-stage, .two-col { grid-template-columns: 1fr; }
  .metrics-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .docs-grid, .pillars-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .tb-chapters-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 860px) {
  .topbar {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    align-items: center;
    gap: 7px 8px;
    padding: 8px 14px;
    padding-left: max(14px, env(safe-area-inset-left));
    padding-right: max(14px, env(safe-area-inset-right));
  }
  .topbar-left { display: contents; }
  .brand-link {
    grid-column: 1;
    grid-row: 1;
    min-width: 0;
  }
  .topbar-right {
    grid-column: 2;
    grid-row: 1;
    justify-self: end;
    gap: 6px;
  }
  .site-nav {
    grid-column: 1 / -1;
    grid-row: 2;
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    width: 100%;
    gap: 3px;
  }
  .site-nav-link {
    text-align: center;
    padding: 6px 4px;
    font-size: 0.77rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
}
@media (max-width: 640px) {
  .hero { padding: 28px 16px 32px; }
  .hero-top { gap: 22px; }
  .hero-kicker {
    border-radius: 12px;
    font-size: 0.74rem;
    padding: 6px 11px;
    line-height: 1.45;
  }
  .hero h1 { font-size: clamp(1.68rem, 6.4vw, 2.25rem); line-height: 1.24; }
  .hero-lead { font-size: 0.93rem; line-height: 1.72; overflow-wrap: break-word; }
  .cta-row { flex-direction: column; gap: 9px; }
  .btn-cta {
    width: 100%;
    justify-content: center;
    text-align: center;
    min-height: 44px;
    padding: 11px 14px;
  }
  .hero-visual-card { padding: 12px; }
  .metrics-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 9px; margin-top: 24px; }
  .metric-card { padding: 11px 11px; overflow-wrap: break-word; }
  .metric-val { font-size: 1.08rem; }
  .ai-provenance-banner { padding: 14px 15px; }
  .ai-provenance-body { flex: 1 1 100%; min-width: 0; font-size: 0.84rem; }
  .ai-provenance-actions { width: 100%; flex-direction: column; gap: 8px; }
  .btn-ai-gh {
    width: 100%;
    justify-content: center;
    white-space: normal;
    text-align: center;
    min-height: 42px;
  }
  .section { padding: 36px 16px; }
  .sec-head h2 { font-size: 1.35rem; }
  .docs-grid, .pillars-grid, .tb-chapters-grid { grid-template-columns: 1fr; }
  .doc-card { padding: 15px 16px; }
  .doc-card-top { flex-wrap: wrap; }
  .doc-file-tag { word-break: break-all; }
  .arch-explorer { padding: 14px; }
  .arch-tabs {
    flex-wrap: nowrap;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
    scrollbar-width: none;
    gap: 6px;
    padding-bottom: 4px;
    margin-bottom: 14px;
  }
  .arch-tabs::-webkit-scrollbar { display: none; }
  .arch-tab-btn { flex-shrink: 0; min-height: 38px; white-space: nowrap; }
  .textbook-showcase { padding: 22px 18px; }
  .tb-top h3 { font-size: 1.24rem; }
  .code-card, .bench-card { padding: 16px 15px; min-width: 0; }
  .cmd-block {
    padding: 34px 12px 12px;
    font-size: 0.76rem;
    -webkit-overflow-scrolling: touch;
  }
  .copy-cmd-btn { top: 6px; right: 6px; min-height: 26px; }
  .bench-table { font-size: 0.78rem; }
  .bench-table th, .bench-table td { padding: 7px 8px; }
  .footer { padding: 24px 16px calc(24px + env(safe-area-inset-bottom)); }
}
.video-embed {
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  border-radius: 12px;
  overflow: hidden;
  background: #0b1220;
  border: 1px solid #cbd5e1;
}
.video-embed iframe {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  border: 0;
}
.video-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 20px;
}
.video-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 20px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 12px;
  box-shadow: 0 6px 20px rgba(15, 23, 42, 0.04);
}
.video-card-tag {
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: #0369a1;
  background: #e0f2fe;
  padding: 3px 9px;
  border-radius: 999px;
  margin-bottom: 6px;
}
.video-card-tag.rcrm {
  color: #0f766e;
  background: #ccfbf1;
}
.video-card h3 {
  margin: 0 0 6px;
  font-size: 1.06rem;
  color: var(--ink);
}
.video-card p {
  margin: 0;
  font-size: 0.86rem;
  line-height: 1.62;
  color: var(--ink-muted);
}
.video-card-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
}
@media (max-width: 820px) {
  .video-grid { grid-template-columns: 1fr; }
}
@media (max-width: 480px) {
  .nav-ch-count { display: none; }
  .nav-label-full { display: none; }
  .nav-label-short { display: inline; }
  .ext-pill.preprint-pill { display: none; }
  .brand-link { gap: 7px; font-size: 0.96rem; }
  .brand-icon { width: 26px; height: 26px; }
  .version-pill { font-size: 0.68rem; padding: 2px 6px; }
  .ext-pill { padding: 4px 8px; font-size: 0.74rem; }
  .lang-btn { padding: 5px 8px; }
}
"""


PORTAL_JS_TEMPLATE = r"""
(function () {
  "use strict";

  // 1. Backward-compatible redirect for legacy textbook deep links on root domain
  //    e.g. `aoba-esm.dev/#sec-7-3`, `#ref-...`, `#eq-...`, `#fig-...`, `#sim-...`, `#ch-...`
  const rawHash = String(window.location.hash || "");
  const params = new URLSearchParams(window.location.search);
  if (
    /^#(sec-\d|ref-|eq-|fig-|sim-|ch-\d)/i.test(rawHash) ||
    params.get("textbook") === "1" ||
    params.has("chapter")
  ) {
    window.location.replace("textbook/" + window.location.search + rawHash);
    return;
  }

  const STORAGE_LANG_KEY = "aoba_site_lang";
  const ARCH_DATA = __ARCH_FIGURES_JSON__;
  let currentLang = "ja";
  let currentArchIdx = 0;

  function applyLanguage(lang, pushUrl) {
    currentLang = (lang === "en") ? "en" : "ja";
    document.documentElement.lang = currentLang;
    document.documentElement.setAttribute("data-site-lang", currentLang);
    localStorage.setItem(STORAGE_LANG_KEY, currentLang);

    document.querySelectorAll(".lang-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-lang") === currentLang);
    });

    // Sync `/docs/` links so the user enters the documentation reader in their active language
    document.querySelectorAll("a[data-doc-route]").forEach((a) => {
      const docId = a.getAttribute("data-doc-route");
      const hashJa = a.getAttribute("data-hash-ja") || "";
      const hashEn = a.getAttribute("data-hash-en") || "";
      const h = currentLang === "en" ? hashEn : hashJa;
      const hashPart = h ? ("#" + h) : "";
      if (docId === "_index") {
        a.setAttribute("href", "docs/?lang=" + currentLang);
      } else {
        a.setAttribute("href", "docs/?doc=" + encodeURIComponent(docId) + "&lang=" + currentLang + hashPart);
      }
    });

    renderArchStage(currentArchIdx);

    if (pushUrl) {
      const u = new URL(window.location.href);
      u.searchParams.set("lang", currentLang);
      window.history.replaceState(null, "", u.toString());
    }
  }

  function renderArchStage(idx) {
    if (!ARCH_DATA.length) return;
    currentArchIdx = Math.max(0, Math.min(ARCH_DATA.length - 1, idx));
    const item = ARCH_DATA[currentArchIdx];

    document.querySelectorAll(".arch-tab-btn").forEach((btn, i) => {
      btn.classList.toggle("active", i === currentArchIdx);
      btn.textContent = currentLang === "en" ? ARCH_DATA[i].tab_en : ARCH_DATA[i].tab_ja;
    });
    const tabsEl = document.querySelector(".arch-tabs");
    const activeTab = tabsEl ? tabsEl.querySelector(".arch-tab-btn.active") : null;
    if (tabsEl && activeTab && tabsEl.scrollWidth > tabsEl.clientWidth + 4) {
      tabsEl.scrollTo({
        left: Math.max(0, activeTab.offsetLeft - tabsEl.clientWidth / 2 + activeTab.offsetWidth / 2),
        behavior: "smooth",
      });
    }

    const img = document.getElementById("archStageImg");
    const title = document.getElementById("archStageTitle");
    const cap = document.getElementById("archStageCaption");
    const specLink = document.getElementById("archStageDocLink");

    if (img) {
      img.src = item.src;
      img.alt = currentLang === "en" ? item.title_en : item.title_ja;
    }
    if (title) title.textContent = currentLang === "en" ? item.title_en : item.title_ja;
    if (cap) cap.textContent = currentLang === "en" ? item.caption_en : item.caption_ja;
    if (specLink) {
      const h = currentLang === "en" ? item.doc_hash_en : item.doc_hash_ja;
      specLink.href = "docs/?doc=formulation&lang=" + currentLang + (h ? "#" + h : "");
    }
  }

  function init() {
    const qLang = (params.get("lang") || "").toLowerCase();
    const saved = (localStorage.getItem(STORAGE_LANG_KEY) || "").toLowerCase();
    if (qLang === "en" || qLang === "ja") {
      currentLang = qLang;
    } else if (saved === "en" || saved === "ja") {
      currentLang = saved;
    } else {
      currentLang = "ja";
    }

    document.querySelectorAll(".lang-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        applyLanguage(btn.getAttribute("data-lang"), true);
      });
    });

    document.querySelectorAll(".arch-tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.getAttribute("data-arch-idx") || "0");
        renderArchStage(idx);
      });
    });

    // Lightbox zoom on architecture figures
    const lb = document.getElementById("lightbox");
    const lbImg = document.getElementById("lightboxImg");
    document.querySelectorAll(".zoomable-svg").forEach((img) => {
      img.addEventListener("click", () => {
        if (lb && lbImg) {
          lbImg.src = img.src;
          lbImg.alt = img.alt || "";
          lb.classList.add("open");
        }
      });
    });
    if (lb) {
      lb.addEventListener("click", () => lb.classList.remove("open"));
    }
    const lbClose = document.getElementById("btnLightboxClose");
    if (lbClose && lb) {
      lbClose.addEventListener("click", (e) => {
        e.stopPropagation();
        lb.classList.remove("open");
      });
    }
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && lb) lb.classList.remove("open");
    });

    // Copy buttons for quickstart & BibTeX
    document.querySelectorAll(".copy-cmd-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const targetId = btn.getAttribute("data-copy-target");
        const pre = targetId ? document.getElementById(targetId) : null;
        if (!pre) return;
        try {
          await navigator.clipboard.writeText(pre.textContent.trim());
          const orig = btn.textContent;
          btn.textContent = "✓ Copied";
          setTimeout(() => { btn.textContent = orig; }, 1400);
        } catch (_e) {}
      });
    });

    applyLanguage(currentLang, false);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
"""


def build_portal_index_html(
    docs_manifest: dict,
    toc_chapters: list[dict],
    ref_count: int,
    github_repo: str,
    css_ver: str,
    js_ver: str,
    aoba_version: str = "3.3.1",
) -> str:
    gh_url = f"{HTTPS}github.com/{github_repo}"

    # Build Documentation Hub Cards from live manifest stats
    doc_cards_html: list[str] = []
    for idx, doc in enumerate(docs_manifest["docs"]):
        v_ja = doc["variants"]["ja"]
        v_en = doc["variants"]["en"]
        eq_ja = v_ja["math_count"]
        sec_ja = v_ja["section_count"]
        featured_cls = " featured" if idx < 2 else ""
        eq_badge = (
            f'<span class="doc-eq-tag"><span class="lang-ja">{eq_ja:,} 数式 · {sec_ja} 節</span>'
            f'<span class="lang-en">{v_en["math_count"]:,} eqs · {v_en["section_count"]} secs</span></span>'
            if eq_ja > 0
            else f'<span class="doc-eq-tag"><span class="lang-ja">{sec_ja} 節</span>'
                 f'<span class="lang-en">{v_en["section_count"]} secs</span></span>'
        )
        doc_cards_html.append(
            f'<a class="doc-card{featured_cls}" href="docs/?doc={html.escape(doc["id"])}&amp;lang=ja" '
            f'data-doc-route="{html.escape(doc["id"])}">'
            f'<div>'
            f'<div class="doc-card-top">'
            f'<span class="doc-file-tag"><span class="lang-ja">{html.escape(v_ja["rel_path"])}</span>'
            f'<span class="lang-en">{html.escape(v_en["rel_path"])}</span></span>'
            f'{eq_badge}'
            f'</div>'
            f'<h3><span class="lang-ja">{html.escape(v_ja["title"])}</span>'
            f'<span class="lang-en">{html.escape(v_en["title"])}</span></h3>'
            f'<p><span class="lang-ja">{html.escape(v_ja["desc"])}</span>'
            f'<span class="lang-en">{html.escape(v_en["desc"])}</span></p>'
            f'</div>'
            f'<div class="doc-card-go">'
            f'<span class="lang-ja">KaTeX リーダーで開く →</span>'
            f'<span class="lang-en">Open in KaTeX Reader →</span>'
            f'</div>'
            f'</a>'
        )
    docs_grid_str = "\n".join(doc_cards_html)

    # Build Architecture Tabs
    arch_tabs_html = "\n".join(
        f'<button type="button" class="arch-tab-btn{" active" if i == 0 else ""}" data-arch-idx="{i}">'
        f'{html.escape(fig["tab_ja"])}</button>'
        for i, fig in enumerate(ARCH_FIGURES)
    )

    # Build 15 Textbook Chapter Links
    tb_ch_links = "\n".join(
        f'<a class="tb-ch-link" href="textbook/#{html.escape(ch["id"])}" title="{html.escape(ch["title"])}">'
        f'{html.escape(ch["title"])}</a>'
        for ch in toc_chapters
    )

    bibtex_text = (
        "@article{Hashimoto2026AOBA,\n"
        "  title   = {AOBA: Ab initio Ocean--Biosphere--Atmosphere Earth System Model},\n"
        "  author  = {Hashimoto, Keiichi},\n"
        "  year    = {2026},\n"
        f"  doi     = {{{DOI_ID}}},\n"
        f"  url     = {{{PREPRINT_URL}}}\n"
        "}"
    )

    quickstart_cmd = (
        f"git clone {gh_url}.git && cd aoba\n"
        "# 1. Python 3.12 + PyTorch + Earth2014 + GPU Autotune + Smoke Test\n"
        "uv run --python 3.12 setup_aoba.py\n"
        "# 2. Launch Interactive AOBA Studio (7-Globe Live Monitor & Docs)\n"
        "uv run --python 3.12 scripts/aoba_config_gui.py"
    )

    total_form_eqs = docs_manifest["docs"][0]["variants"]["ja"]["math_count"]

    return f"""<!DOCTYPE html>
<html lang="ja" data-site-lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="description" content="AOBA (Ab initio Ocean-Biosphere-Atmosphere Model) Official Portal: Personal GPU-native Human-Earth System Model, KaTeX Mathematical Formulation Reader, and 15-Chapter ESM Textbook.">
<title>AOBA — Ab initio Ocean–Biosphere–Atmosphere Human–Earth System Model</title>
<link rel="icon" type="image/svg+xml" href="assets/aoba_icon.svg">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&amp;family=IBM+Plex+Sans+JP:wght@400;500;600;700&amp;family=IBM+Plex+Sans:ital,wght@0,400;0,600;0,700;1,400&amp;family=IBM+Plex+Serif:ital,wght@0,400;0,600;0,700;1,400&amp;display=swap" rel="stylesheet">
<link rel="stylesheet" href="portal.css?v={css_ver}">
</head>
<body>

<header class="topbar">
  <div class="topbar-left">
    <a href="./" class="brand-link">
      <img src="assets/aoba_icon.svg" alt="AOBA" class="brand-icon">
      <span>AOBA</span>
      <span class="version-pill">v{html.escape(aoba_version)}</span>
    </a>
    <nav class="site-nav" aria-label="AOBA Global Navigation">
      <a href="./" class="site-nav-link active">
        <span class="lang-ja">🏠 モデル概要</span><span class="lang-en">🏠 Overview</span>
      </a>
      <a href="docs/?lang=ja" data-doc-route="_index" class="site-nav-link">
        <span class="lang-ja">📐 <span class="nav-label-full">定式化・ドキュメント</span><span class="nav-label-short">定式化・Docs</span></span><span class="lang-en">📐 <span class="nav-label-full">Formulation &amp; Docs</span><span class="nav-label-short">Docs</span></span>
      </a>
      <a href="docs/?doc=rce_gallery&amp;lang=ja" data-doc-route="rce_gallery" class="site-nav-link">
        <span class="lang-ja">🎬 <span class="nav-label-full">RCE・海洋動画</span><span class="nav-label-short">動画</span></span><span class="lang-en">🎬 <span class="nav-label-full">RCE &amp; Ocean Videos</span><span class="nav-label-short">Videos</span></span>
      </a>
      <a href="textbook/" class="site-nav-link">
        <span class="lang-ja">📘 ESM 教科書<span class="nav-ch-count"> (全{len(toc_chapters)}章)</span></span><span class="lang-en">📘 ESM Textbook<span class="nav-ch-count"> ({len(toc_chapters)} Ch.)</span></span>
      </a>
    </nav>
  </div>

  <div class="topbar-right">
    <a href="{html.escape(gh_url)}" class="ext-pill" target="_blank" rel="noopener">GitHub ↗</a>
    <a href="{html.escape(PREPRINT_URL)}" class="ext-pill preprint-pill" target="_blank" rel="noopener">Preprint DOI ↗</a>
    <div class="lang-switch" role="group" aria-label="Language toggle">
      <button type="button" class="lang-btn active" data-lang="ja">JA</button>
      <button type="button" class="lang-btn" data-lang="en">EN</button>
    </div>
  </div>
</header>

<section class="hero">
  <div class="container">
    <div class="hero-top">
      <div>
        <div class="hero-kicker">
          <span class="lang-ja">GPU ネイティブ個人用 人間–地球システムモデル · 🤖 モデル・HP・教科書すべて AI 生成 · MIT License</span>
          <span class="lang-en">GPU-Native Personal Human–Earth System Model · 🤖 100% AI-Generated (Model · Site · Textbook) · MIT License</span>
        </div>
        <h1>
          <span class="hero-acronym">AOBA</span><br>
          <span class="lang-ja" style="font-size:0.62em; font-weight:800; color:#e2e8f0;">Ab initio Ocean–Biosphere–Atmosphere Model</span>
          <span class="lang-en" style="font-size:0.62em; font-weight:800; color:#e2e8f0;">Ab initio Ocean–Biosphere–Atmosphere Model</span>
        </h1>
        <p class="hero-lead">
          <span class="lang-ja">
            <strong>AOBA（青葉）</strong>は、最小限の外部境界条件（海陸・地形 <code>Earth2014</code>・太陽放射・初期大気組成）のみから、気候帯・雲対流・3次元海洋大循環・PFTフリー自律植生（EEO）・炭素窒素循環・人間社会経済とローカル LLM 国際交渉（HESM）がいかに普遍法則から創発するかを個人のワークステーション〜単一 GPU で探究できる統合地球システムモデルです。
          </span>
          <span class="lang-en">
            <strong>AOBA</strong> (<em>“fresh green leaves”</em>) is a lightweight, GPU-native Human–Earth System Model uniting zero-pretraining online self-distilled superparameterization (<strong>OSSP</strong>), a PFT-free eco-evolutionary optimality (<strong>EEO</strong>) biosphere, a global nonhydrostatic SCVT atmosphere, an independent 3D <em>z*</em> Voronoi OGCM, and endogenous socioeconomics &amp; local Gemma 4 governance (<strong>HESM</strong>).
          </span>
        </p>
        <div class="cta-row">
          <a href="docs/?doc=formulation&amp;lang=ja" data-doc-route="formulation" class="btn-cta primary-docs">
            <span class="lang-ja">📐 数理定式化・ドキュメントを読む (KaTeX)</span>
            <span class="lang-en">📐 Read Formulation &amp; Docs (KaTeX)</span>
          </a>
          <a href="textbook/" class="btn-cta primary-book">
            <span class="lang-ja">📘 地球システムモデル入門（全{len(toc_chapters)}章 教科書）</span>
            <span class="lang-en">📘 Open ESM Textbook ({len(toc_chapters)} Chapters · JA)</span>
          </a>
          <a href="docs/?doc=formulation_hesm&amp;lang=ja" data-doc-route="formulation_hesm" class="btn-cta secondary">
            <span class="lang-ja">🏛️ HESM 社会経済・AI国家仕様</span>
            <span class="lang-en">🏛️ HESM Socioeconomics Spec</span>
          </a>
          <a href="{html.escape(gh_url)}" class="btn-cta secondary" target="_blank" rel="noopener">
            💻 GitHub
          </a>
        </div>
      </div>

      <div class="hero-visual-card">
        <img src="assets/fig_01_aoba_overview.svg" alt="AOBA System Overview" class="zoomable-svg">
        <div class="hero-visual-cap">
          <span class="lang-ja">クリックで拡大 — 大気・3D CRM・OSSP・EEO 陸面・3D 海洋・海氷・BGC・HESM の結合構造</span>
          <span class="lang-en">Click to zoom — Flux-conservative coupling across atmosphere, 3D CRM, OSSP, EEO land, 3D ocean, sea ice, BGC &amp; HESM</span>
        </div>
      </div>
    </div>

    <div class="metrics-grid">
      <div class="metric-card">
        <div class="metric-val">16.1–21.0 SYPD</div>
        <div class="metric-lbl">
          <span class="lang-ja">単一 NVIDIA A100-40GB 実測（V3 全結合 <code>AG6z64+OG7z64</code>）</span>
          <span class="lang-en">Single NVIDIA A100-40GB (V3 Full Coupled <code>AG6z64+OG7z64</code>)</span>
        </div>
      </div>
      <div class="metric-card">
        <div class="metric-val">2.75–4.30 SYPD</div>
        <div class="metric-lbl">
          <span class="lang-ja">Apple M4 Pro (48 GB) 単一デスクトップ Metal 実測</span>
          <span class="lang-en">Apple M4 Pro Mac mini (48 GB Unified Memory Metal)</span>
        </div>
      </div>
      <div class="metric-card">
        <div class="metric-val">259 Kernels</div>
        <div class="metric-lbl">
          <span class="lang-ja">単一ソース融合 Metal / CUDA GPU カーネル ＋ CUDA Graphs</span>
          <span class="lang-en">Single-Source Fused Metal / CUDA Kernels + CUDA Graphs</span>
        </div>
      </div>
      <div class="metric-card">
        <div class="metric-val">564 Params</div>
        <div class="metric-lbl">
          <span class="lang-ja">一元管理 TOML レジストリ ＆ <code>AOBA Studio</code> 7地球儀 GUI</span>
          <span class="lang-en">Centralized TOML Registry &amp; <code>AOBA Studio</code> 7-Globe GUI</span>
        </div>
      </div>
      <div class="metric-card">
        <div class="metric-val">{total_form_eqs:,}+ Eqs</div>
        <div class="metric-lbl">
          <span class="lang-ja">ブラウザ上で完全 KaTeX 数式描画される日英モデル仕様書群</span>
          <span class="lang-en">Bilingual Model Formulation Equations Rendered via KaTeX</span>
        </div>
      </div>
      <div class="metric-card">
        <div class="metric-val">{len(toc_chapters)} 章 / {ref_count} 文献</div>
        <div class="metric-lbl">
          <span class="lang-ja">第一原理導出・対話型アニメ 17 基・ローカル Gemma 搭載教科書</span>
          <span class="lang-en">First-Principles Japanese ESM Textbook + 17 Live Simulators</span>
        </div>
      </div>
    </div>

    <div class="ai-provenance-banner" role="note" aria-label="AI-generated project disclosure and GitHub feedback welcome">
      <div class="ai-provenance-body">
        <div class="ai-provenance-head">
          <span class="ai-provenance-pill">🤖 100% AI-GENERATED</span>
          <span class="ai-provenance-title">
            <span class="lang-ja">AI 生成プロジェクトの明記と GitHub での改善要望・ご指摘の歓迎</span>
            <span class="lang-en">Entirely AI-Generated Model, Website &amp; Textbook — Feedback Welcome on GitHub</span>
          </span>
        </div>
        <span class="lang-ja">
          <strong>AOBA モデル本体</strong>（全 Python ソースコード・259 個の融合 Metal/CUDA GPU カーネル・数理定式化仕様書）、<strong>本公式ホームページ（<code>aoba-esm.dev</code>）</strong>、および<strong>全 {len(toc_chapters)} 章オンライン ESM 教科書</strong>は、<strong>すべて AI によって生成</strong>されています。バグ報告・数式や物理記述の誤りのご指摘・図版やドキュメントの改善要望・機能提案は GitHub（Issues / Pull Requests、および教科書内蔵の「📝 改善要望」トレイ）を通じて心より歓迎いたします。
        </span>
        <span class="lang-en">
          The <strong>AOBA model itself</strong> (entire Python codebase, all 259 fused Metal/CUDA GPU kernels, and mathematical formulation specs), <strong>this official website (<code>aoba-esm.dev</code>)</strong>, and the <strong>{len(toc_chapters)}-chapter online ESM textbook</strong> are <strong>100% AI-generated</strong>. Bug reports, equation or physics corrections, figure/documentation improvements, and feature requests are warmly welcomed via GitHub Issues &amp; Pull Requests (or the textbook’s built-in feedback tray).
        </span>
      </div>
      <div class="ai-provenance-actions">
        <a href="{html.escape(gh_url)}/issues" class="btn-ai-gh" target="_blank" rel="noopener">
          <span class="lang-ja">📝 GitHub Issues（改善要望・報告）↗</span>
          <span class="lang-en">📝 GitHub Issues (Feedback &amp; Bugs) ↗</span>
        </a>
        <a href="{html.escape(gh_url)}/pulls" class="btn-ai-gh secondary" target="_blank" rel="noopener">
          <span class="lang-ja">🔧 Pull Requests ↗</span>
          <span class="lang-en">🔧 Pull Requests ↗</span>
        </a>
      </div>
    </div>
  </div>
</section>

<section class="section" id="documentation">
  <div class="container">
    <div class="sec-head">
      <div class="sec-eyebrow">KaTeX Web Documentation Reader</div>
      <h2>
        <span class="lang-ja">モデルドキュメント・数理定式化リーダー（AOBA Studio 準拠）</span>
        <span class="lang-en">KaTeX-Rendered Model Documentation &amp; Formulation Specs</span>
      </h2>
      <p>
        <span class="lang-ja">
          GitHub の Markdown ビューアでは崩れてしまう数千本の偏微分方程式・熱力学関係式・社会経済最適化式を、<code>AOBA Studio</code> と同じ構成＋ビルド時 KaTeX コンパイルによってブラウザ上で高速・鮮明に閲覧できます（日英ワンクリック切替・目次フィルタ・数式検索対応）。
        </span>
        <span class="lang-en">
          Every mathematical equation, chemical reaction, and parameter table across AOBA’s repository documents is pre-compiled with KaTeX for crisp, instant web reading—mirroring <code>AOBA Studio</code>’s Documentation tab with instant EN/JA switching, collapsible TOCs, and full-text/TeX search.
        </span>
      </p>
    </div>

    <div class="docs-grid">
      {docs_grid_str}
    </div>
  </div>
</section>

<section class="section alt" id="architecture">
  <div class="container">
    <div class="sec-head">
      <div class="sec-eyebrow">System Architecture</div>
      <h2>
        <span class="lang-ja">マルチスケール地球システム結合アーキテクチャ図解</span>
        <span class="lang-en">Interactive System Architecture Diagrams</span>
      </h2>
      <p>
        <span class="lang-ja">タブを切り替えて各サブシステムの離散化格子・物理結合・オンライン蒸留パイプラインを確認できます（図クリックで拡大表示）。</span>
        <span class="lang-en">Explore AOBA’s spatial discretization, physical parameterizations, and online distillation pipelines (click any diagram to zoom).</span>
      </p>
    </div>

    <div class="arch-explorer">
      <div class="arch-tabs" role="tablist">
        {arch_tabs_html}
      </div>
      <div class="arch-stage">
        <div class="arch-fig-box">
          <img id="archStageImg" src="{html.escape(ARCH_FIGURES[0]['src'])}" alt="AOBA Architecture" class="zoomable-svg">
        </div>
        <div class="arch-info">
          <h3 id="archStageTitle">{html.escape(ARCH_FIGURES[0]['title_ja'])}</h3>
          <p id="archStageCaption">{html.escape(ARCH_FIGURES[0]['caption_ja'])}</p>
          <a id="archStageDocLink" href="docs/?doc=formulation&amp;lang=ja" class="btn-cta primary-docs" style="font-size:0.84rem; padding:9px 15px;">
            <span class="lang-ja">📐 対応する数理定式化セクションを開く →</span>
            <span class="lang-en">📐 Jump to Formulation Chapter →</span>
          </a>
        </div>
      </div>
    </div>
  </div>
</section>

<section class="section" id="pillars">
  <div class="container">
    <div class="sec-head">
      <div class="sec-eyebrow">Scientific &amp; Computational Core</div>
      <h2>
        <span class="lang-ja">AOBA を構成する 6 つの科学的・計算機科学的基軸</span>
        <span class="lang-en">Six Core Scientific &amp; Computational Pillars</span>
      </h2>
    </div>

    <div class="pillars-grid">
      <div class="pillar-card">
        <div>
          <div class="pillar-icon">🌪️</div>
          <h3>
            <span class="lang-ja">全球非静力学 SCVT 大気・埋め込み 3D CRM・OSSP</span>
            <span class="lang-en">SCVT Nonhydrostatic Atmosphere, 3D CRM &amp; OSSP</span>
          </h3>
          <p>
            <span class="lang-ja">上端 90 km 対応の Helmholtz 結合 A–C 球面重心ボロノイホスト力学と同一方程式系の周期 3D CRM（1.25 km）を結合。事前学習不要のオンライン自己蒸留（OSSP）が水・湿潤エンタルピー・運動量・放射収支を機械精度で保存しつつ 10〜21 倍高速化します。</span>
            <span class="lang-en">Unites a 90 km-top Helmholtz-coupled A–C icosahedral Voronoi host with embedded 1.25 km 3D CRMs. Zero-pretraining Online Surrogate Superparameterization (OSSP) enforces exact algebraic water, enthalpy, momentum, and radiative conservation.</span>
          </p>
        </div>
        <div class="pillar-links">
          <a class="mini-link" href="docs/?doc=formulation&amp;lang=ja" data-doc-route="formulation" data-hash-ja="8-全球非静力学-scvt-力学埋め込み-crm重力波抵抗sp-結合ossp" data-hash-en="8-global-nonhydrostatic-scvt-dynamics-embedded-crm-gravity-wave-drag--sp-coupling">Formulation §8</a>
          <a class="mini-link book" href="textbook/#sec-2">教科書 第2章・第12章</a>
        </div>
      </div>

      <div class="pillar-card">
        <div>
          <div class="pillar-icon">⚡</div>
          <h3>
            <span class="lang-ja">RRTMGP + 3D-TICA 放射・6クラス2M微物理・雷放電 LNOx</span>
            <span class="lang-en">RRTMGP + 3D-TICA Radiation, 6-Class 2M &amp; Lightning</span>
          </h3>
          <p>
            <span class="lang-ja">240 g点 RRTMGP 相関 k 分布放射＋3D傾斜独立コラム近似（3D-TICA）、水蒸気・雲水・雲氷・雨・雪・霰の2モーメント微物理、自然海塩/硫酸塩/ダスト CCN・INP 活性化、非誘導帯電 3D ポアソン放電・LNOx 生成・超高層 TLE を統合。</span>
            <span class="lang-en">Couples 240 g-point RRTMGP correlated-k radiation and 3D-TICA cloud overlap with 6-class 2-moment mixed-phase microphysics, map-free natural CCN/INP activation, non-inductive electrification, LNOx production, and mesospheric TLEs.</span>
          </p>
        </div>
        <div class="pillar-links">
          <a class="mini-link" href="docs/?doc=formulation&amp;lang=ja" data-doc-route="formulation" data-hash-ja="4-大気放射伝達選択制スキーム-rad_scheme3d-ticaサブコラム雲重複" data-hash-en="4-atmospheric-radiative-transfer-selectable-schemes-rad_scheme-3d-tica--subcolumn-cloud-overlap">Formulation §4–§5</a>
          <a class="mini-link book" href="textbook/#sec-4">教科書 第4章・第5章</a>
        </div>
      </div>

      <div class="pillar-card">
        <div>
          <div class="pillar-icon">🌿</div>
          <h3>
            <span class="lang-ja">PFT フリー自律 2 葉 EEO 陸面生態系・MAML・C/N/火災</span>
            <span class="lang-en">PFT-Free Two-Leaf EEO Biosphere, MAML &amp; C/N/Fire</span>
          </h3>
          <p>
            <span class="lang-ja">植生機能型（PFT）ルックアップ表を排し、Prentice 最小費用気孔最適性 χ、光合成協調 Vcmax25/Jmax25、熱順化、陽葉/陰葉2葉モデル、Lambert-W0 LAI、管束水力樹冠高、5層凍土 Richards 水文、陸域 C/N、SPITFIRE 火災、ボロノイ河川を結合。</span>
            <span class="lang-en">Replaces static PFT maps with Prentice least-cost stomatal optimality, photosynthetic coordination, thermal acclimation, sunlit/shaded canopies, MAML subgrid orographic tiles, 5-layer permafrost C/N, SPITFIRE wildfire, and Voronoi river routing.</span>
          </p>
        </div>
        <div class="pillar-links">
          <a class="mini-link" href="docs/?doc=formulation&amp;lang=ja" data-doc-route="formulation" data-hash-ja="7-陸面過程自律-2-葉-c_3c_4-eeo-生態系土壌水文陸域-cn山火事湖沼河川流路lulcc" data-hash-en="7-land-surface-autonomous-two-leaf-c_3c_4-eeo-biosphere-soil-hydrology-terrestrial-cn-wildfire-lakes-rivers--lulcc">Formulation §7</a>
          <a class="mini-link book" href="textbook/#sec-7">教科書 第7章・第10章</a>
        </div>
      </div>

      <div class="pillar-card">
        <div>
          <div class="pillar-icon">🌊</div>
          <h3>
            <span class="lang-ja">独立細格子 3D z* B–C 海洋・EVP-ITD 海氷・FlexPFT BGC</span>
            <span class="lang-en">3D z* B–C Voronoi OGCM, EVP-ITD Sea Ice &amp; FlexPFT</span>
          </h3>
          <p>
            <span class="lang-ja">沿岸厳密 Helmholtz 結合 B–C 運動量・512 順圧サブステップ・Roquet 状態方程式・Hallberg スケール適応 GM90+Redi・KPP+内部潮汐混合を備えた独立 3D OGCM に、5カテゴリー EVP-ITD 海氷と 10 トレーサ連続粒径 FlexPFT 海洋 BGC（溶存鉄・mocsy 2.0 炭酸系・OMZ）を結合。</span>
            <span class="lang-en">Independent fine-grid Voronoi 3D z* OGCM with coastal-exact Helmholtz B–C Coriolis, Roquet EOS, scale-aware GM90+Redi, 5-category EVP-ITD sea ice, and 10-tracer FlexPFT marine biogeochemistry with prognostic Fe, carbonate, and O2/OMZ.</span>
          </p>
        </div>
        <div class="pillar-links">
          <a class="mini-link" href="docs/?doc=formulation&amp;lang=ja" data-doc-route="formulation" data-hash-ja="9-海洋循環-ocean_mode独立高解像海洋波浪evpitd-海氷flexpft-海洋-bgc" data-hash-en="9-ocean-circulation-ocean_mode-independent-fine-ocean-surface-waves-evpitd-sea-ice--flexpft-marine-bgc">Formulation §9</a>
          <a class="mini-link book" href="textbook/#sec-8">教科書 第8章・第9章</a>
        </div>
      </div>

      <div class="pillar-card">
        <div>
          <div class="pillar-icon">🏛️</div>
          <h3>
            <span class="lang-ja">2層内生社会経済・ローカル Gemma 4 国際交渉（HESM）</span>
            <span class="lang-en">2-Layer Endogenous Socioeconomics &amp; AI Governance</span>
          </h3>
          <p>
            <span class="lang-ja">球面ボロノイ国家分割・3コーホート人口移住・撤回論文に依拠しない4経路物理/TFPレベル損害・Wright学習曲線6電源・Π_U単体保存射影（Layer 1）と、事前知識注入なしローカル Gemma 4 内閣・有権者支持率政権交代・多ラウンド国際サミット（Layer 2）を双方向結合。</span>
            <span class="lang-en">Couples an exact-conservation GPU macroeconomic core (geodesic nations, 3-cohort migration, 4 non-retracted physical damage channels, 6-source Wright-learning power grid) with unprimed local Gemma 4 national cabinets, voter turnover, and multi-round COP summits.</span>
          </p>
        </div>
        <div class="pillar-links">
          <a class="mini-link" href="docs/?doc=formulation_hesm&amp;lang=ja" data-doc-route="formulation_hesm">HESM Spec</a>
          <a class="mini-link book" href="textbook/#sec-14">教科書 第14章</a>
        </div>
      </div>

      <div class="pillar-card">
        <div>
          <div class="pillar-icon">⚙️</div>
          <h3>
            <span class="lang-ja">259 融合 Metal/CUDA カーネル・FP32 補償保存・AOBA Studio</span>
            <span class="lang-en">259 Fused Metal/CUDA Kernels &amp; AOBA Studio GUI</span>
          </h3>
          <p>
            <span class="lang-ja">単一ソースから Apple Silicon Metal と NVIDIA CUDA C++17 / CUDA Graphs の双方へ自動コンパイルされる 259 カーネル、Neumaier–Kahan 補償加算とテレスコーピング陰解法による単精度長期保存性、Zarr v3 出力、対話型 Web ワークベンチ AOBA Studio を提供。</span>
            <span class="lang-en">259 single-source GPU kernels running natively on Apple Silicon Metal and NVIDIA CUDA Graphs, paired with Neumaier–Kahan compensated FP32 conservation, CF/UGRID Zarr v3 I/O, and the interactive 7-globe AOBA Studio workbench.</span>
          </p>
        </div>
        <div class="pillar-links">
          <a class="mini-link" href="docs/?doc=architecture&amp;lang=ja" data-doc-route="architecture">Architecture</a>
          <a class="mini-link book" href="textbook/#sec-11">教科書 第11章・第13章</a>
        </div>
      </div>
    </div>
  </div>
</section>

<section class="section alt" id="textbook">
  <div class="container">
    <div class="textbook-showcase">
      <div class="tb-top">
        <div>
          <div style="font-size:0.76rem; font-weight:800; letter-spacing:0.08em; color:#5eead4; text-transform:uppercase;">
            Online Interactive Textbook · Hosted on aoba-esm.dev/textbook/
          </div>
          <h3>地球システムモデル入門 — AOBA で学ぶ気候・生態系・物質循環の数理と実装</h3>
          <p>
            <span class="lang-ja">
              熱力学・流体力学・放射伝達・カルビン回路/FvCB光合成・海洋炭酸化学・社会経済最適制御の<strong>基礎方程式と物理的描像から一段ずつ第一原理で導出</strong>し、AOBA の離散化アルゴリズムと GPU 実装コードまでを一気通貫で学ぶ全 {len(toc_chapters)} 章のオンライン教科書です。
            </span>
            <span class="lang-en">
              A comprehensive {len(toc_chapters)}-chapter Japanese textbook hosted right inside <code>aoba-esm.dev/textbook/</code>, deriving every physical, biochemical, oceanic, numerical, and socioeconomic component of an Earth System Model step-by-step from first principles down to AOBA’s GPU code.
            </span>
          </p>
        </div>
        <a href="textbook/" class="btn-cta primary-docs" style="flex-shrink:0;">
          <span class="lang-ja">📘 オンライン教科書を開く →</span>
          <span class="lang-en">📘 Launch ESM Textbook →</span>
        </a>
      </div>

      <div class="tb-badges">
        <span class="tb-badge">全 {len(toc_chapters)} 章（第0章〜第14章）第一原理導出</span>
        <span class="tb-badge">66 点のベクター SVG 概念図</span>
        <span class="tb-badge">17 基の対話型物理・生態・経済シミュレータ</span>
        <span class="tb-badge">3 区分定数色分け（普遍物理定数・地球定数・調整パラメタ）</span>
        <span class="tb-badge">引用文献 {ref_count} 編ゼロワープ右ドロワー</span>
        <span class="tb-badge">4層 RAG 搭載ローカル Gemma WebGPU / Ollama AI チューター</span>
      </div>

      <div class="tb-chapters-grid">
        {tb_ch_links}
      </div>
    </div>
  </div>
</section>

<section class="section" id="videos">
  <div class="container">
    <div class="sec-head">
      <div class="sec-eyebrow">Official YouTube Channel · @aoba-esm</div>
      <h2>
        <span class="lang-ja">チュートリアル ＆ RCE・理想化海洋シミュレーション動画</span>
        <span class="lang-en">Quick-Start Tutorial &amp; RCE / Ocean Simulation Videos</span>
      </h2>
      <p>
        <span class="lang-ja">
          <code>AOBA Studio</code> の 2 分間クイックスタート動画に加え、大気放射対流平衡（SP+OSSP ありの AG6 / AG8 と SP なしの 5.0 km 直接雲解像）および海洋二重循環（OG7 / OG9）の解像度階層動画を公開しています。
        </span>
        <span class="lang-en">
          Watch the two-minute AOBA Studio quick-start walkthrough alongside idealized atmospheric RCE (SP+OSSP at AG6/AG8 and direct 5.0 km cloud-resolving without SP) and ocean double-gyre (OG7 vs. OG9) animations.
        </span>
      </p>
    </div>

    <div class="video-grid">
      <article class="video-card">
        <div>
          <span class="video-card-tag">Quick-Start Tutorial · 2 min</span>
          <h3>
            <span class="lang-ja">個人用 GPU で動かす AOBA クイックスタート</span>
            <span class="lang-en">Running a Coupled ESM on a Personal GPU</span>
          </h3>
          <div class="video-embed">
            <iframe src="https://www.youtube-nocookie.com/embed/xin2xVSsBVE?rel=0" title="AOBA Quick-Start Tutorial | Running a Coupled Earth System Model on a Personal GPU" loading="lazy" referrerpolicy="strict-origin-when-cross-origin" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
          </div>
          <p>
            <span class="lang-ja"><code>uv</code> による自動構築から <code>AOBA Studio</code> の球面ボロノイ格子プレビュー、7 地球儀リアルタイム監視、再起動スナップショット保存までを順に紹介します。</span>
            <span class="lang-en">Walks through zero-setup installation with <code>uv</code>, spherical Voronoi mesh preview in <code>AOBA Studio</code>, live 7-globe monitoring, and restart snapshot saving.</span>
          </p>
        </div>
        <div class="video-card-actions">
          <a class="mini-link" href="docs/?doc=tutorial&amp;lang=ja" data-doc-route="tutorial">
            <span class="lang-ja">📖 チュートリアル記事を開く →</span>
            <span class="lang-en">📖 Open Written Tutorial →</span>
          </a>
          <a class="mini-link" href="https://www.youtube.com/watch?v=xin2xVSsBVE" target="_blank" rel="noopener">YouTube ↗</a>
        </div>
      </article>

      <article class="video-card">
        <div>
          <span class="video-card-tag rcrm">RCE &amp; Ocean Gallery · 6 Videos</span>
          <h3>
            <span class="lang-ja">SP 役割分担・Glevel 比較・SP なし直接雲解像・海洋二重循環</span>
            <span class="lang-en">SP Role Division, Glevel Hierarchy, Direct 5 km RCRM &amp; Ocean Gyres</span>
          </h3>
          <div class="video-embed">
            <iframe src="https://www.youtube-nocookie.com/embed/e8CsNhQ3_Gs?rel=0" title="AOBA-RCRM (dx = 5.0 km) | 11-Day Rotating RCE (20N, SST = 300 K)" loading="lazy" referrerpolicy="strict-origin-when-cross-origin" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
          </div>
          <p>
            <span class="lang-ja">親格子ホストと埋め込み 3D CRM（1.25 km）の役割分担、AG6（120 km）→ AG8（30 km）での渦構造変化、上掲の SP なし 5.0 km 直接雲解像台風（951.8 hPa）、および海洋 OG7（60 km）vs. OG9（15 km）二重循環を 1 ページで比較できます。</span>
            <span class="lang-en">Compare the host–CRM role division, AG6 (120 km) vs. AG8 (30 km) rotating/non-rotating RCE, direct 5.0 km cloud-resolving RCE without SP (951.8 hPa above), and OG7 (60 km) vs. OG9 (15 km) ocean double-gyre spin-ups.</span>
          </p>
        </div>
        <div class="video-card-actions">
          <a class="btn-cta primary-docs" style="font-size:0.84rem; padding:8px 14px;" href="docs/?doc=rce_gallery&amp;lang=ja" data-doc-route="rce_gallery">
            <span class="lang-ja">🎬 全 6 本の解説ページを開く →</span>
            <span class="lang-en">🎬 Open All 6 Simulation Videos →</span>
          </a>
          <a class="mini-link" href="https://www.youtube.com/@aoba-esm" target="_blank" rel="noopener">@aoba-esm ↗</a>
        </div>
      </article>
    </div>
  </div>
</section>

<section class="section alt" id="quickstart">
  <div class="container">
    <div class="two-col">
      <div class="code-card">
        <div class="sec-eyebrow">Quick Start &amp; Citation</div>
        <h3>
          <span class="lang-ja"><code>uv</code> 2コマンドによる自動環境構築 ＆ AOBA Studio 起動</span>
          <span class="lang-en">Zero-Python 2-Command Launch with <code>uv</code></span>
        </h3>
        <p style="font-size:0.86rem; color:var(--ink-muted); margin:0 0 8px;">
          <span class="lang-ja">Python 未導入の macOS (Apple Silicon) / Linux (NVIDIA GPU) でも、<code>uv</code> ひとつで依存導入・Earth2014 地形取得・GPU 自動最適化・検証テストから Web GUI 起動まで完結します。</span>
          <span class="lang-en">Provisions Python 3.12, PyTorch, Earth2014 topography/bathymetry, GPU autotuning, and verification tests automatically before opening <code>AOBA Studio</code>.</span>
        </p>
        <div class="cmd-block"><button type="button" class="copy-cmd-btn" data-copy-target="cmdQuickstart">Copy</button><span id="cmdQuickstart">{html.escape(quickstart_cmd)}</span></div>

        <h3 style="margin-top:22px;">
          <span class="lang-ja">記述論文プレプリント・引用 (BibTeX)</span>
          <span class="lang-en">Model Description Preprint &amp; Citation (BibTeX)</span>
        </h3>
        <div class="cmd-block"><button type="button" class="copy-cmd-btn" data-copy-target="cmdBibtex">Copy</button><span id="cmdBibtex">{html.escape(bibtex_text)}</span></div>
      </div>

      <div class="bench-card">
        <div class="sec-eyebrow">Measured Throughput</div>
        <h3>
          <span class="lang-ja">実測結合スループット（V3 標準全結合構成）</span>
          <span class="lang-en">Measured V3 Full-ESM Coupled Throughput</span>
        </h3>
        <p style="font-size:0.85rem; color:var(--ink-muted); margin:0 0 10px;">
          <span class="lang-ja"><code>AG6z64 + OG7z64</code>（上端 90 km Helmholtz A–C 大気 ＋ <code>24×24</code> 1.25 km 3D CRM ＋ 4タイル MAML EEO 陸面 ＋ Helmholtz B–C 海洋 ＋ RRTMGP/3D-TICA ＋ 6クラス2M微物理 ＋ 予報 O3/NOx ＋ FlexPFT BGC ＋ EVP-ITD 海氷 ＋ C/N/火災 ＋ 水同位体）</span>
          <span class="lang-en"><code>AG6z64 + OG7z64</code> (90 km Helmholtz A–C atmosphere + <code>24×24</code> 1.25 km 3D CRM + 4-tile MAML EEO land + Helmholtz B–C 3D ocean + RRTMGP/3D-TICA + 6-class 2M + O3/NOx + FlexPFT BGC + EVP-ITD sea ice + C/N/fire + water isotopes)</span>
        </p>
        <div class="bench-table-wrap"><table class="bench-table">
          <thead>
            <tr>
              <th>Hardware</th>
              <th>Configuration / Mode</th>
              <th>Throughput</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>NVIDIA A100-40GB</strong> (1 GPU)</td>
              <td>V3 Full ESM (<code>stride = 10241</code> fast)</td>
              <td class="sypd-hi">21.0 SYPD <span style="color:#64748b;font-weight:400;">(94.0 ms/step)</span></td>
            </tr>
            <tr>
              <td><strong>NVIDIA A100-40GB</strong> (1 GPU)</td>
              <td>V3 Full ESM (<code>stride = 5121</code> default)</td>
              <td class="sypd-hi">16.1 SYPD <span style="color:#64748b;font-weight:400;">(122.4 ms/step)</span></td>
            </tr>
            <tr>
              <td><strong>NVIDIA A100-40GB</strong> (1 GPU)</td>
              <td>V3 Large <code>40×40</code> 3D CRM</td>
              <td class="sypd-hi">12.8 SYPD <span style="color:#64748b;font-weight:400;">(154.2 ms/step)</span></td>
            </tr>
            <tr>
              <td><strong>Apple M4 Pro</strong> (48 GB Mac mini)</td>
              <td>V3 Full ESM (<code>stride = 10241</code> fast)</td>
              <td class="sypd-hi">4.30 SYPD <span style="color:#64748b;font-weight:400;">(459.0 ms/step)</span></td>
            </tr>
            <tr>
              <td><strong>Apple M4 Pro</strong> (48 GB Mac mini)</td>
              <td>V3 Full ESM (<code>stride = 5121</code> default)</td>
              <td class="sypd-hi">2.75 SYPD <span style="color:#64748b;font-weight:400;">(718.7 ms/step)</span></td>
            </tr>
            <tr>
              <td><strong>2× GPU Async Split</strong></td>
              <td>Eddy-Resolving <code>AG8 + OG9</code></td>
              <td class="sypd-hi">~0.5 SYPD</td>
            </tr>
          </tbody>
        </table></div>
        <div style="margin-top:14px; display:flex; flex-wrap:wrap; gap:10px;">
          <a class="mini-link" href="docs/?doc=performance&amp;lang=ja" data-doc-route="performance">
            <span class="lang-ja">📊 性能検証・Yanase (2020) RCE 比較を見る →</span>
            <span class="lang-en">📊 View Full Benchmarks &amp; RCE Validation →</span>
          </a>
          <a class="mini-link" href="docs/?doc=tutorial&amp;lang=ja" data-doc-route="tutorial">
            <span class="lang-ja">🚀 5分間チュートリアルを開く →</span>
            <span class="lang-en">🚀 5-Minute Hands-On Tutorial →</span>
          </a>
        </div>
      </div>
    </div>
  </div>
</section>

<footer class="footer">
  <div class="footer-inner">
    <div>
      <strong>AOBA v{html.escape(aoba_version)}</strong> — Ab initio Ocean–Biosphere–Atmosphere Human–Earth System Model.<br>
      <span class="lang-ja">🤖 モデル本体・公式 HP・オンライン教科書はすべて AI 生成です。改善要望・ご指摘は GitHub Issues / PRs にて歓迎いたします。</span>
      <span class="lang-en">🤖 Model, official website, and online textbook are 100% AI-generated. Improvement requests &amp; feedback are welcome via GitHub Issues / PRs.</span><br>
      MIT License · Copyright © 2026 Keiichi Hashimoto.
    </div>
    <div style="display:flex; gap:16px; flex-wrap:wrap;">
      <a href="./">Home</a>
      <a href="docs/?doc=formulation" data-doc-route="formulation">Formulation</a>
      <a href="docs/?doc=formulation_hesm" data-doc-route="formulation_hesm">HESM Spec</a>
      <a href="docs/?doc=rce_gallery" data-doc-route="rce_gallery">RCE &amp; Ocean Videos</a>
      <a href="textbook/">ESM Textbook</a>
      <a href="https://www.youtube.com/@aoba-esm" target="_blank" rel="noopener">YouTube</a>
      <a href="{html.escape(PREPRINT_URL)}" target="_blank" rel="noopener">Preprint DOI</a>
      <a href="{html.escape(gh_url)}/issues" target="_blank" rel="noopener">GitHub Issues</a>
      <a href="{html.escape(gh_url)}" target="_blank" rel="noopener">GitHub ({html.escape(github_repo)})</a>
    </div>
  </div>
</footer>

<div class="lightbox" id="lightbox">
  <button type="button" class="lightbox-close" id="btnLightboxClose" aria-label="Close">✕</button>
  <img id="lightboxImg" src="" alt="">
</div>

<script src="portal.js?v={js_ver}" defer></script>
</body>
</html>
"""


def build_portal_and_docs(
    repo_root: Path,
    out_dir: Path,
    node_bin: str,
    katex_dir: Path,
    protect_fn: Callable[[str], tuple[str, list[tuple[str, str, bool]]]],
    render_katex_fn: Callable[..., tuple[dict[str, str], list[dict]]],
    toc_chapters: list[dict],
    ref_count: int,
    github_repo: str,
) -> dict:
    """Compile all repository Markdown documents into `site/docs/` with build-time
    Node KaTeX rendering, and generate the official AOBA portal homepage at `site/index.html`."""
    docs_dir = out_dir / "docs"
    pages_dir = docs_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    # 1. Discover unique source Markdown files across DOC_SPECS
    unique_sources: dict[str, dict] = {}
    for spec in DOC_SPECS:
        for lang in ("ja", "en"):
            rel_path = spec[lang]["rel_path"]
            if rel_path not in unique_sources:
                src_fp = repo_root / rel_path
                if not src_fp.is_file():
                    raise FileNotFoundError(f"[docs] Missing source document: {src_fp}")
                raw_md = src_fp.read_text(encoding="utf-8")
                prot_md, items = protect_fn(raw_md)
                slug_name = rel_path.replace("/", "__").removesuffix(".md")
                # Namespace math tokens per file so we can batch all 17 docs into 1 Node KaTeX call
                ns_prefix = f"DOC{len(unique_sources):02d}"
                remapped_md = prot_md
                remapped_items: list[tuple[str, str, bool]] = []
                for orig_key, tex, is_disp in items:
                    # Keep MATHBLOCK / MATHSPAN prefix shape for regex expansion
                    if orig_key.startswith("MATHBLOCK"):
                        new_key = f"MATHBLOCK{len(unique_sources):02d}{orig_key[9:]}"
                    else:
                        new_key = f"MATHSPAN{len(unique_sources):02d}{orig_key[8:]}"
                    remapped_md = remapped_md.replace(orig_key, new_key)
                    remapped_items.append((new_key, tex, is_disp))
                unique_sources[rel_path] = {
                    "slug_name": slug_name,
                    "ns_prefix": ns_prefix,
                    "protected_md": remapped_md,
                    "math_items": remapped_items,
                }

    # 2. Batch-compile every equation across all unique Markdown documents via Node KaTeX
    all_math_items: list[tuple[str, str, bool]] = []
    for entry in unique_sources.values():
        all_math_items.extend(entry["math_items"])

    rendered_math, math_errors = render_katex_fn(all_math_items, node_bin, katex_dir, katex_output="html")
    if math_errors:
        for err in math_errors[:10]:
            print("  [docs] KaTeX error:", err)
        raise RuntimeError(f"[docs] KaTeX failed on {len(math_errors)} expressions across repository docs.")

    md_parser = MarkdownIt("commonmark", {"html": True, "typographer": False}).enable("table")

    compiled_files: dict[str, dict] = {}
    max_written_bytes = 0
    for rel_path, entry in unique_sources.items():
        raw_html = md_parser.render(entry["protected_md"])
        local_raw_tex = {k: tex for k, tex, _ in entry["math_items"]}
        fragment_html, toc_tree, h1_title = _rewrite_doc_html(
            raw_html,
            rendered_math,
            local_raw_tex,
            github_repo=github_repo,
        )
        audit_doc_fragment(rel_path, fragment_html, docs_dir)

        page_bytes = fragment_html.encode("utf-8")
        sec_count = len(toc_tree) + sum(len(s.get("subs", [])) for s in toc_tree)
        ch_matches = list(re.finditer(r'<h2 id="([^"]+)">(\d+)\.\s*', fragment_html))

        if len(page_bytes) > 1_500_000 and len(ch_matches) >= 2:
            pre_html = fragment_html[: ch_matches[0].start()]
            pre_fn = f"{entry['slug_name']}__pre.html"
            pre_b = pre_html.encode("utf-8")
            (pages_dir / pre_fn).write_bytes(pre_b)
            max_written_bytes = max(max_written_bytes, len(pre_b))
            pre_ver = hashlib.sha256(pre_b).hexdigest()[:10]

            toc_title_by_id = {t["id"]: t["title"] for t in toc_tree}
            chapters_meta: list[dict] = []
            anchor_to_ch: dict[str, int] = {}
            for idx_c, cm in enumerate(ch_matches):
                c_start = cm.start()
                c_end = ch_matches[idx_c + 1].start() if idx_c + 1 < len(ch_matches) else len(fragment_html)
                c_html = fragment_html[c_start:c_end]
                c_id = html.unescape(cm.group(1))
                c_fn = f"{entry['slug_name']}__ch{idx_c + 1:02d}.html"
                c_b = c_html.encode("utf-8")
                (pages_dir / c_fn).write_bytes(c_b)
                max_written_bytes = max(max_written_bytes, len(c_b))
                c_ver = hashlib.sha256(c_b).hexdigest()[:10]
                for aid in re.findall(r'\bid="([^"]+)"', c_html):
                    anchor_to_ch[html.unescape(aid)] = idx_c
                chapters_meta.append({
                    "idx": idx_c,
                    "id": c_id,
                    "title": toc_title_by_id.get(c_id, f"Chapter {idx_c + 1}"),
                    "url": f"pages/{c_fn}?v={c_ver}",
                    "bytes": len(c_b),
                })

            compiled_files[rel_path] = {
                "page_url": "",
                "preamble_url": f"pages/{pre_fn}?v={pre_ver}",
                "chapters": chapters_meta,
                "anchor_to_chapter": anchor_to_ch,
                "bytes": len(page_bytes),
                "math_count": len(entry["math_items"]),
                "section_count": max(1, sec_count),
                "toc": toc_tree,
                "h1": h1_title,
            }
        else:
            page_filename = f"{entry['slug_name']}.html"
            page_out = pages_dir / page_filename
            page_out.write_bytes(page_bytes)
            max_written_bytes = max(max_written_bytes, len(page_bytes))
            ver = hashlib.sha256(page_bytes).hexdigest()[:10]
            compiled_files[rel_path] = {
                "page_url": f"pages/{page_filename}?v={ver}",
                "preamble_url": "",
                "chapters": [],
                "anchor_to_chapter": {},
                "bytes": len(page_bytes),
                "math_count": len(entry["math_items"]),
                "section_count": max(1, sec_count),
                "toc": toc_tree,
                "h1": h1_title,
            }

    # 3. Assemble docs_manifest.json
    manifest_docs: list[dict] = []
    for spec in DOC_SPECS:
        variants_out: dict[str, dict] = {}
        for lang in ("ja", "en"):
            v_cfg = spec[lang]
            comp = compiled_files[v_cfg["rel_path"]]
            variants_out[lang] = {
                "rel_path": v_cfg["rel_path"],
                "title": v_cfg["title"],
                "short": v_cfg["short"],
                "desc": v_cfg["desc"],
                "page_url": comp["page_url"],
                "preamble_url": comp["preamble_url"],
                "chapters": comp["chapters"],
                "anchor_to_chapter": comp["anchor_to_chapter"],
                "bytes": comp["bytes"],
                "math_count": comp["math_count"],
                "section_count": comp["section_count"],
                "toc": comp["toc"],
            }
        manifest_docs.append({
            "id": spec["id"],
            "category": spec["category"],
            "badge": spec["badge"],
            "single_lang": spec.get("single_lang", ""),
            "variants": variants_out,
        })

    aoba_version = _read_aoba_version(repo_root)
    docs_manifest = {
        "version": aoba_version,
        "doc_count": len(manifest_docs),
        "unique_source_files": len(unique_sources),
        "total_math_expressions": len(all_math_items),
        "docs": manifest_docs,
    }
    manifest_str = json.dumps(docs_manifest, ensure_ascii=False)
    (docs_dir / "docs_manifest.json").write_text(manifest_str, encoding="utf-8")
    manifest_ver = hashlib.sha256(manifest_str.encode("utf-8")).hexdigest()[:10]

    # 4. Write `/docs/docs.css`, `/docs/docs.js`, and `/docs/index.html`
    docs_css_str = DOCS_CSS.strip() + "\n"
    (docs_dir / "docs.css").write_text(docs_css_str, encoding="utf-8")
    docs_css_ver = hashlib.sha256(docs_css_str.encode("utf-8")).hexdigest()[:10]

    docs_js_str = (
        DOCS_JS_TEMPLATE.strip()
        .replace("__DOCS_MANIFEST_URL_JSON__", json.dumps(f"docs_manifest.json?v={manifest_ver}"))
        .replace("__GITHUB_REPO_JSON__", json.dumps(github_repo))
        + "\n"
    )
    (docs_dir / "docs.js").write_text(docs_js_str, encoding="utf-8")
    docs_js_ver = hashlib.sha256(docs_js_str.encode("utf-8")).hexdigest()[:10]

    docs_index_html = build_docs_index_html(
        css_ver=docs_css_ver,
        js_ver=docs_js_ver,
        github_repo=github_repo,
        aoba_version=aoba_version,
    )
    (docs_dir / "index.html").write_text(docs_index_html, encoding="utf-8")

    # 5. Write `/` (`site/portal.css`, `site/portal.js`, `site/index.html`)
    portal_css_str = PORTAL_CSS.strip() + "\n"
    (out_dir / "portal.css").write_text(portal_css_str, encoding="utf-8")
    portal_css_ver = hashlib.sha256(portal_css_str.encode("utf-8")).hexdigest()[:10]

    arch_figures_live = [
        {
            **fig,
            "title_ja": fig["title_ja"].replace("v3.2.0", f"v{aoba_version}"),
            "title_en": fig["title_en"].replace("v3.2.0", f"v{aoba_version}"),
        }
        for fig in ARCH_FIGURES
    ]
    portal_js_str = (
        PORTAL_JS_TEMPLATE.strip()
        .replace("__ARCH_FIGURES_JSON__", json.dumps(arch_figures_live, ensure_ascii=False))
        + "\n"
    )
    (out_dir / "portal.js").write_text(portal_js_str, encoding="utf-8")
    portal_js_ver = hashlib.sha256(portal_js_str.encode("utf-8")).hexdigest()[:10]

    portal_index_html = build_portal_index_html(
        docs_manifest=docs_manifest,
        toc_chapters=toc_chapters,
        ref_count=ref_count,
        github_repo=github_repo,
        css_ver=portal_css_ver,
        js_ver=portal_js_ver,
        aoba_version=aoba_version,
    )
    (out_dir / "index.html").write_text(portal_index_html, encoding="utf-8")

    return {
        "unique_docs": len(unique_sources),
        "doc_topics": len(manifest_docs),
        "total_math": len(all_math_items),
        "max_doc_bytes": max(c["bytes"] for c in compiled_files.values()),
    }
