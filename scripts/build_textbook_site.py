#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the static web site (Cloudflare Pages / GitHub Pages ready) for the AOBA ESM Textbook,
with embedded browser-local Gemma WebGPU AI Tutor (Transformers.js v4.3.2 + Hybrid Textbook RAG)
and hardened Improvement Request Cart (Cloudflare Pages Function /api/feedback + GitHub Issues).

Security-hardened architecture:
  - Build-time & client-side KaTeX run with `trust: false` and explicit `maxExpand`/`maxSize` caps.
  - Zero inline `on*` event handler attributes anywhere in HTML or dynamically rendered chat/cart DOM.
  - `--out-dir` emits external `site/app.js` and `site/gemma-worker.js` (zero inline executable scripts),
    enabling a strict `Content-Security-Policy` without `'unsafe-inline'` or `'unsafe-eval'` in `script-src`,
    alongside `X-Frame-Options: DENY` and `Permissions-Policy`.
  - Pinned `@huggingface/transformers@4.3.2` (with automatic same-origin `site/vendor/` bundling + SHA-384
    Web Crypto integrity check when local npm package or `AOBA_TFJS_SHA384` is provided).
  - Loopback-only (`localhost` / `127.0.0.1` / `[::1]`) host allowlist for optional Ollama bridge, with
    origin-scoped `OLLAMA_ORIGINS` guidance (never `"*"`).
  - Full Cloudflare Turnstile frontend widget integration, safe `createElement`/`textContent` DOM rendering,
    strict GitHub Issue URL validation, `@mention` defanging, dynamic code fences, unicode-escaped
    HTML comment JSON blocks, and opt-in-only shared-PC `localStorage` name persistence.
"""
from __future__ import annotations

import argparse
import ast
import base64
import glob
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path

from markdown_it import MarkdownIt
from portal_docs_builder import build_portal_and_docs

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MD = REPO_ROOT / "docs" / "textbook" / "ESM_Textbook_AOBA.md"
DEFAULT_OUT_DIR = REPO_ROOT / "site"
DEFAULT_GITHUB_REPO = os.environ.get("GITHUB_FEEDBACK_REPO", "k1bb/aoba")
PINNED_TFJS_CDN_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2"
TURNSTILE_API_URL = "https://challenges.cloudflare.com/turnstile/v0/api.js"
CLOUDFLARE_MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MiB per-file limit on Cloudflare Pages
FORMULATION_JA_MD = REPO_ROOT / "docs" / "formulation_ja.md"
FORMULATION_HESM_JA_MD = REPO_ROOT / "docs" / "formulation_hesm_ja.md"
AOBA_EXTRA_SCRIPT_FILES = (
    "scripts/run_aoba.py",
    "scripts/aoba_config_gui.py",
    "scripts/run_global_aoba.py",
    "scripts/run_rce.py",
    "scripts/run_held_suarez.py",
    "scripts/run_offline_ogcm_spinup.py",
)


def find_node_binary() -> str:
    env_node = os.environ.get("NODE_BIN")
    if env_node and os.path.isfile(env_node):
        return env_node
    which_node = shutil.which("node")
    if which_node:
        return which_node
    import sys
    for cand in (
        Path(sys.executable).resolve().parent / "node",
        Path.home() / "miniforge" / "envs" / "myenv" / "bin" / "node",
        Path.home() / "miniforge3" / "envs" / "myenv" / "bin" / "node",
    ):
        if cand.is_file():
            return str(cand)
    raise RuntimeError("Node.js ('node') not found in PATH or NODE_BIN.")


def find_katex_dir(node_bin: str) -> Path:
    candidates = []
    if os.environ.get("KATEX_DIR"):
        candidates.append(Path(os.environ["KATEX_DIR"]))
    candidates.extend([
        REPO_ROOT / ".build_deps" / "node_modules" / "katex",
        REPO_ROOT / "node_modules" / "katex",
    ])
    npm_bin = shutil.which("npm")
    if npm_bin:
        res = subprocess.run([npm_bin, "root", "-g"], text=True, capture_output=True)
        if res.returncode == 0 and res.stdout.strip():
            candidates.append(Path(res.stdout.strip()) / "katex")
    for home_cand in (Path(os.path.expanduser("~")), REPO_ROOT.parent):
        for p in sorted(glob.glob(str(home_cand / ".antigravity/extensions/*/node_modules/katex"))):
            candidates.append(Path(p))

    for c in candidates:
        if (c / "dist" / "katex.min.css").is_file() and (c / "dist" / "katex.js").is_file():
            return c
    raise RuntimeError(
        "KaTeX package not found. Run 'npm install --prefix .build_deps katex' or set KATEX_DIR."
    )


def resolve_optional_local_tfjs() -> Path | None:
    env_p = os.environ.get("AOBA_TFJS_LOCAL_PATH")
    candidates = []
    if env_p:
        candidates.append(Path(env_p))
    candidates.extend([
        REPO_ROOT / ".build_deps" / "node_modules" / "@huggingface" / "transformers" / "dist" / "transformers.min.js",
        REPO_ROOT / "node_modules" / "@huggingface" / "transformers" / "dist" / "transformers.min.js",
    ])
    for c in candidates:
        if c.is_file() and c.stat().st_size > 0:
            return c
    return None


def compute_sha384_sri(data: bytes) -> str:
    digest = base64.b64encode(hashlib.sha384(data).digest()).decode("ascii")
    return f"sha384-{digest}"


def slugify_heading(text: str) -> str:
    clean = re.sub(r"<[^>]+>", "", text)
    clean = html.unescape(clean)
    clean = re.sub(r"`([^`]*)`", r"\1", clean)
    clean = re.sub(r"\$([^$]*)\$", r"\1", clean)
    clean = re.sub(r"[\\{}]", "", clean)
    if clean.strip().startswith("参考文献"):
        return "references"
    m = re.match(r"^(\d+(?:\.\d+)*)", clean.strip())
    if m:
        num = m.group(1).replace(".", "-")
        return f"sec-{num}"
    slug = re.sub(r"[^\w\u3040-\u30ff\u4e00-\u9fff\-]+", "-", clean.strip().lower()).strip("-")
    return slug or "section"


def prepare_katex_web_assets(katex_dir: Path, out_dir: Path) -> None:
    """Copy KaTeX CSS (woff2-only), katex.min.js (for live AI chat math), and WOFF2 fonts."""
    katex_out = out_dir / "katex"
    fonts_out = katex_out / "fonts"
    fonts_out.mkdir(parents=True, exist_ok=True)

    css_text = (katex_dir / "dist" / "katex.min.css").read_text(encoding="utf-8")
    css_woff2 = re.sub(
        r'src:url\(fonts/(KaTeX_[^)]+\.woff2)\)\s*format\("woff2"\)(?:,url\(fonts/[^)]+\)\s*format\("[^"]+"\))*',
        r'src:url(fonts/\1) format("woff2")',
        css_text,
    )
    (katex_out / "katex.min.css").write_text(css_woff2, encoding="utf-8")

    katex_min_js = katex_dir / "dist" / "katex.min.js"
    if not katex_min_js.is_file():
        katex_min_js = katex_dir / "dist" / "katex.js"
    shutil.copy2(katex_min_js, katex_out / "katex.min.js")

    for woff2 in sorted((katex_dir / "dist" / "fonts").glob("*.woff2")):
        shutil.copy2(woff2, fonts_out / woff2.name)


def build_inline_katex_css(katex_dir: Path) -> str:
    """Embed WOFF2 math fonts as Base64 data URIs for --standalone single-file mode."""
    css = (katex_dir / "dist" / "katex.min.css").read_text(encoding="utf-8")
    fonts_dir = katex_dir / "dist" / "fonts"

    def repl_src(match: re.Match[str]) -> str:
        woff2_name = match.group(1)
        b64 = base64.b64encode((fonts_dir / woff2_name).read_bytes()).decode("ascii")
        return f'src:url(data:font/woff2;base64,{b64}) format("woff2")'

    return re.sub(
        r'src:url\(fonts/(KaTeX_[^)]+\.woff2)\)\s*format\("woff2"\)(?:,url\(fonts/[^)]+\)\s*format\("[^"]+"\))*',
        repl_src,
        css,
    )


def protect_code_math_and_expand_cjk_emphasis(md_text: str):
    """Protect code & LaTeX math, then deterministically expand **...** adjacent to CJK punctuation."""
    code_map: dict[str, str] = {}
    code_counter = [0]

    def stash_code(m: re.Match[str]) -> str:
        key = f"CODESTASH{code_counter[0]:06d}END"
        code_counter[0] += 1
        code_map[key] = m.group(0)
        return key

    md_step1 = re.sub(r"```[\s\S]*?```", stash_code, md_text)
    md_step1 = re.sub(r"`[^`\n]+`", stash_code, md_step1)

    math_items: list[tuple[str, str, bool]] = []

    def stash_display_math(m: re.Match[str]) -> str:
        idx = len(math_items)
        key = f"MATHBLOCK{idx:06d}END"
        math_items.append((key, m.group(1).strip(), True))
        return f"\n\n{key}\n\n"

    def stash_inline_math(m: re.Match[str]) -> str:
        idx = len(math_items)
        key = f"MATHSPAN{idx:06d}END"
        math_items.append((key, m.group(1).strip(), False))
        return key

    md_step2 = re.sub(r"\$\$([\s\S]*?)\$\$", stash_display_math, md_step1)
    md_step2 = re.sub(r"(?<!\\)\$(?!\$)([^\$\n]+?)(?<!\\)\$(?!\$)", stash_inline_math, md_step2)

    md_step2 = re.sub(r"\*\*([^\n*]+?)\*\*", r"<strong>\1</strong>", md_step2)
    md_step2 = re.sub(r"(?<![*\w])\*([^\s*][^\n*]*?[^\s*])\*(?![*\w])", r"<em>\1</em>", md_step2)

    for key, val in code_map.items():
        md_step2 = md_step2.replace(key, val)

    return md_step2, math_items


def render_math_via_node_katex(
    math_items: list[tuple[str, str, bool]],
    node_bin: str,
    katex_dir: Path,
    katex_output: str = "html",
) -> tuple[dict[str, str], list[dict]]:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        in_json = tmp / "math_in.json"
        out_json = tmp / "math_out.json"
        js_path = tmp / "render_katex.js"
        in_json.write_text(json.dumps(math_items, ensure_ascii=False), encoding="utf-8")

        js_code = r"""
const fs = require('fs');
const katex = require(process.argv[2]);
const input = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const outputMode = process.argv[5] || 'html';
const results = [];
const errors = [];
const macros = { "\\textperthousand": "\\text{‰}" };
for (let i = 0; i < input.length; i++) {
  const [key, tex, displayMode] = input[i];
  try {
    const html = katex.renderToString(tex, {
      displayMode: displayMode,
      output: outputMode,
      throwOnError: true,
      strict: false,
      trust: false,
      maxExpand: 1000,
      maxSize: 25,
      macros: Object.assign({}, macros)
    });
    results.push([key, html]);
  } catch (err) {
    errors.push({index: i, key, displayMode, message: err.message, tex: tex.slice(0, 260)});
  }
}
fs.writeFileSync(process.argv[4], JSON.stringify({results, errors}), 'utf8');
"""
        js_path.write_text(js_code, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, str(js_path), str(katex_dir), str(in_json), str(out_json), katex_output],
            text=True,
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Node KaTeX failed (rc={proc.returncode}):\n{proc.stderr}")
        payload = json.loads(out_json.read_text(encoding="utf-8"))
    return dict(payload["results"]), payload["errors"]


def enhance_html_structure(body_html: str):
    toc_chapters = []
    heading_records = []
    used_ids: dict[str, int] = {}

    def unique_id(base_id: str) -> str:
        if base_id not in used_ids:
            used_ids[base_id] = 1
            return base_id
        used_ids[base_id] += 1
        return f"{base_id}-{used_ids[base_id]}"

    def heading_repl(m: re.Match[str]) -> str:
        level = int(m.group(1))
        inner = m.group(2).strip()
        plain = html.unescape(re.sub(r"<[^>]+>", "", inner)).strip()
        hid = unique_id(slugify_heading(plain))
        heading_records.append({"level": level, "id": hid, "title": plain})
        if level == 1 and inner.startswith("【ベータ版】"):
            clean_inner = inner[len("【ベータ版】"):].strip()
            return (
                f'<h1 id="{hid}">'
                f'<span class="h1-beta-row">'
                f'<span class="h1-beta-stamp">ベータ版</span>'
                f'<span class="h1-beta-note">BETA EDITION ／ 改善要望受付中</span>'
                f'</span>'
                f'<span class="h1-title-main">{clean_inner}'
                f'<a class="anchor-link" href="#{hid}" title="この節へのリンク">#</a></span>'
                f'</h1>'
            )
        if level == 2 and re.match(r"^\d+\.", plain):
            toc_chapters.append({"id": hid, "title": plain, "subs": []})
        elif level == 3 and re.match(r"^\d+\.\d+", plain) and toc_chapters:
            toc_chapters[-1]["subs"].append({"id": hid, "title": plain})
        return f'<h{level} id="{hid}">{inner}<a class="anchor-link" href="#{hid}" title="この節へのリンク">#</a></h{level}>'

    body_html = re.sub(r"<h([1-4])>([\s\S]*?)</h\1>", heading_repl, body_html)

    def fig_repl(m: re.Match[str]) -> str:
        img_tag = m.group(1)
        img_tag = img_tag.replace('src="../assets/', 'src="assets/')
        if "loading=" not in img_tag:
            img_tag = img_tag.replace("<img ", '<img loading="lazy" decoding="async" ', 1)
        alt_m = re.search(r'alt="([^"]*)"', img_tag)
        src_m = re.search(r'src="([^"]*)"', img_tag)
        caption = alt_m.group(1) if alt_m else ""
        src = src_m.group(1) if src_m else ""
        fig_lbl_m = re.match(r"^(図\s*\d+(?:\.\d+)*[a-z]?)", html.unescape(caption).strip())
        fig_lbl = fig_lbl_m.group(1) if fig_lbl_m else ""
        data_attrs = f' data-fig-src="{html.escape(src)}"'
        if fig_lbl:
            data_attrs += f' data-fig-label="{html.escape(fig_lbl)}"'
        is_pb = "pb_diag" in src or "pb_plot" in src or "pb_v2_" in src
        badge = '<span class="fig-badge pb">図解</span>' if is_pb else '<span class="fig-badge aoba">構造図</span>'
        cap_html = f"<figcaption>{badge} {caption}</figcaption>" if caption else ""
        return f'<figure class="book-figure"{data_attrs}>{img_tag}{cap_html}</figure>'

    body_html = re.sub(r"<p>\s*(<img\s+[^>]+>)\s*</p>", fig_repl, body_html)
    body_html = body_html.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")

    def bq_repl(m: re.Match[str]) -> str:
        inner = m.group(1)
        cls = "callout"
        if "本書のねらい" in inner or "本書の構成" in inner:
            cls = "callout callout-preface"
        elif "AI 生成に関する明記" in inner:
            cls = "callout callout-ai-notice"
        elif "式の読み解き" in inner or "式の構造と記号" in inner or "記号と各項の意味" in inner:
            cls = "callout callout-eqnote"
        elif "要点" in inner or "物理的要点" in inner or "基礎解説" in inner:
            cls = "callout callout-secguide"
        return f'<blockquote class="{cls}">{inner}</blockquote>'

    body_html = re.sub(r"<blockquote>([\s\S]*?)</blockquote>", bq_repl, body_html)

    def ext_link_repl(m: re.Match[str]) -> str:
        attrs = m.group(1)
        href = m.group(2)
        extra = ""
        if "target=" not in attrs:
            extra += ' target="_blank" rel="noopener noreferrer"'
        if "doi.org/" in href and "class=" not in attrs:
            extra += ' class="doi-link"'
        return f'<a{attrs}{extra}>'

    body_html = re.sub(r'<a(\s+[^>]*?href="(https?://[^"]+)"[^>]*)>', ext_link_repl, body_html)

    refs_sidebar_html = ""
    ref_count = 0
    ref_split_marker = '<h2 id="references">'
    if ref_split_marker in body_html:
        prose_part, refs_tail = body_html.split(ref_split_marker, 1)
        refs_part = ref_split_marker + refs_tail
        refs_part = re.sub(
            r'<li>\s*(<span\s+id="(ref-[^"]+)")',
            r'<li class="ref-item">\1',
            refs_part,
        )
        cite_key_to_id: dict[str, str] = {}
        for rm in re.finditer(r'<span[^>]*\bid="(ref-[^"]+)"[^>]*\bdata-cite-key="([^"]+)"[^>]*>', refs_part):
            rid, ckeys = rm.group(1), rm.group(2)
            for ck in ckeys.split(","):
                ck_s = ck.strip()
                if ck_s:
                    cite_key_to_id[ck_s] = rid

        if cite_key_to_id:
            def _norm_ascii(s: str) -> str:
                s = html.unescape(s)
                s = s.replace("ø", "o").replace("Ø", "O").replace("æ", "ae").replace("Æ", "AE").replace("ß", "ss")
                n = unicodedata.normalize("NFKD", s)
                return "".join(ch for ch in n if not unicodedata.combining(ch))

            def _resolve_cite_id(auth_raw: str, yr: str) -> str | None:
                a_asc = _norm_ascii(auth_raw).strip().lower()
                if "standard atmosphere" in a_asc:
                    return cite_key_to_id.get(f"us_standard_atmosphere|{yr}")
                if a_asc.startswith("betts") and "miller" in a_asc and yr == "1986":
                    return cite_key_to_id.get("betts_miller|1986") or cite_key_to_id.get("betts|1986")
                fk = ""
                for pref in (
                    "de boyer ", "de pury", "de ridder", "von caemmerer", "van wagner",
                    "van genuchten", "st. laurent", "st laurent", "val martin", "le meur",
                ):
                    if a_asc.startswith(pref):
                        head = a_asc.split("&")[0].split(" and ")[0].split(" et al")[0].split(",")[0].strip()
                        fk = re.sub(r"[^a-z0-9]+", "_", head).strip("_")
                        break
                if not fk:
                    fk = re.split(r"[\s,&]+", a_asc)[0].strip(".,")
                return cite_key_to_id.get(f"{fk}|{yr}") or cite_key_to_id.get(f"{fk}|{yr.rstrip('ab')}")

            stash_map: dict[str, str] = {}
            stash_idx = [0]

            def _stash_str(raw_s: str) -> str:
                k = f"@@CITESTASH_{stash_idx[0]:06d}@@"
                stash_idx[0] += 1
                stash_map[k] = raw_s
                return k

            def _stash_m(m: re.Match[str]) -> str:
                return _stash_str(m.group(0))

            work = re.sub(r"<(pre|code|a|h[1-4])\b[\s\S]*?</\1>", _stash_m, prose_part, flags=re.I)
            work = re.sub(r"<[^>]+>", _stash_m, work)

            work = re.sub(
                r"U\.S\.\s+Standard\s+Atmosphere\s*\(1976\)",
                lambda m: _stash_str(f'<a href="#{cite_key_to_id["us_standard_atmosphere|1976"]}" class="cite-link">{m.group(0)}</a>')
                if "us_standard_atmosphere|1976" in cite_key_to_id else m.group(0),
                work,
            )

            auth_word = r"(?:(?:de\s+Boyer|de|von|van|De|Von|Van|St\.?|Le|Val)\s+)?[A-Z\u00C0-\u00D6\u00D8-\u00DE][A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u00FF'\-]+"
            full_auth = rf"{auth_word}(?:(?:,\s*{auth_word})*(?:,?\s*(?:&amp;|&|and)\s*{auth_word})|\s+et\s+al\.)?"
            yr_tok = r"(?:1[89]\d{2}|20[0-2]\d)[a-z]?"
            pat_narr = re.compile(rf"(?<![A-Za-z\u00C0-\u00FF])({full_auth})\s*\(({yr_tok}(?:\s*[,/]\s*{yr_tok})*)((?:\s*;\s*[A-Za-z0-9\-]+)?)\)")
            pat_par = re.compile(rf"(?<![A-Za-z\u00C0-\u00FF])({full_auth}),\s*({yr_tok}(?:\s*[,/]\s*{yr_tok})*)\b")

            def _repl_narr(m: re.Match[str]) -> str:
                a_str, yrs_s, suffix_s = m.group(1), m.group(2), m.group(3)
                yrs = re.findall(yr_tok, yrs_s)
                resolved = [(y, _resolve_cite_id(a_str, y)) for y in yrs]
                valid = [rid for _, rid in resolved if rid]
                if not valid:
                    return m.group(0)
                if len(yrs) == 1 and resolved[0][1] and not suffix_s:
                    return _stash_str(f'<a href="#{resolved[0][1]}" class="cite-link">{m.group(0)}</a>')
                a_linked = _stash_str(f'<a href="#{valid[0]}" class="cite-link">{a_str}</a>')
                yrs_linked = yrs_s
                for y, rid in resolved:
                    if rid:
                        yrs_linked = re.sub(rf"\b{re.escape(y)}\b", lambda _, y=y, rid=rid: _stash_str(f'<a href="#{rid}" class="cite-link">{y}</a>'), yrs_linked, count=1)
                return f"{a_linked} ({yrs_linked}{suffix_s})"

            def _repl_par(m: re.Match[str]) -> str:
                a_str, yrs_s = m.group(1), m.group(2)
                yrs = re.findall(yr_tok, yrs_s)
                resolved = [(y, _resolve_cite_id(a_str, y)) for y in yrs]
                valid = [rid for _, rid in resolved if rid]
                if not valid:
                    return m.group(0)
                if len(yrs) == 1 and resolved[0][1]:
                    return _stash_str(f'<a href="#{resolved[0][1]}" class="cite-link">{m.group(0)}</a>')
                a_linked = _stash_str(f'<a href="#{valid[0]}" class="cite-link">{a_str}</a>')
                yrs_linked = yrs_s
                for y, rid in resolved:
                    if rid:
                        yrs_linked = re.sub(rf"\b{re.escape(y)}\b", lambda _, y=y, rid=rid: _stash_str(f'<a href="#{rid}" class="cite-link">{y}</a>'), yrs_linked, count=1)
                return f"{a_linked}, {yrs_linked}"

            work = pat_narr.sub(_repl_narr, work)
            work = pat_par.sub(_repl_par, work)

            for k in reversed(list(stash_map.keys())):
                work = work.replace(k, stash_map[k])
            assert "CITESTASH" not in work, "Unrestored CITESTASH placeholder"
            work_s = work.rstrip()
            for hr_suf in ("<hr>", "<hr/>", "<hr />"):
                if work_s.endswith(hr_suf):
                    work_s = work_s[: -len(hr_suf)].rstrip()
            prose_part = work_s + "\n"

        ref_count = len(re.findall(r'<li class="ref-item">', refs_part))
        refs_clean = re.sub(r'^<h2 id="references">[\s\S]*?</h2>\s*', "", refs_part, count=1).strip()
        for hr_suf in ("<hr>", "<hr/>", "<hr />"):
            if refs_clean.endswith(hr_suf):
                refs_clean = refs_clean[: -len(hr_suf)].rstrip()
        refs_sidebar_html = f'<div id="references" class="refs-master-list">{refs_clean}</div>'
        body_html = prose_part

    badge_specs = [
        (
            "普遍物理定数",
            "univ",
            "普遍物理定数：自然界の基本法則や純物質物性により定まり変更できない物理量",
        ),
        (
            "地球定数",
            "earth",
            "地球定数：現代地球に関して固定される惑星・天体・大気海水組成定数",
        ),
        (
            "調整パラメタ",
            "param",
            "調整パラメタ：サブグリッド過程・数値安定化の調整可能なグローバルパラメタ",
        ),
    ]
    for b_label, b_cls, b_tip in badge_specs:
        pill = f'<span class="const-badge {b_cls}" title="{b_tip}">{b_label}</span>'
        body_html = body_html.replace(f"<strong>[{b_label}]</strong>", pill)
        body_html = body_html.replace(f"[{b_label}]", pill)

    return body_html, refs_sidebar_html, ref_count, toc_chapters, heading_records


# Chapter-aware (base, subscript) -> (category_cls, tooltip, allowed_chapters_or_None)
_SUBSCRIPT_CONST_RULES: dict[tuple[str, str], tuple[str, str, set[int] | None]] = {
    # 1. Universal Physical Constants (k-const-univ)
    ("σ", "SB"): ("k-const-univ", "普遍物理定数: シュテファン・ボルツマン定数 σ_SB", None),
    ("k", "B"): ("k-const-univ", "普遍物理定数: ボルツマン定数 k_B", None),
    ("N", "A"): ("k-const-univ", "普遍物理定数: アボガドロ定数 N_A", None),
    ("c", "2"): ("k-const-univ", "普遍物理定数: 第2放射定数 hc/k_B", {4}),
    ("R", "v"): ("k-const-univ", "普遍物理定数: 純水蒸気の気体定数 R_v", None),
    ("c", "pv"): ("k-const-univ", "普遍物理定数: 水蒸気の定圧比熱 c_pv", None),
    ("T", "freeze"): ("k-const-univ", "普遍物理定数: 純水の常圧氷点 273.15 K", None),
    ("T", "0"): ("k-const-univ", "普遍物理定数: 水の三重点温度 273.16 K", {1, 3, 5}),
    ("e", "0"): ("k-const-univ", "普遍物理定数: 三重点飽和水蒸気圧 611.2 Pa", {1, 3}),
    ("L", "v0"): ("k-const-univ", "普遍物理定数: 水の基準蒸発潜熱 L_v0", None),
    ("L", "f0"): ("k-const-univ", "普遍物理定数: 水の基準融解潜熱 L_f0", None),
    ("L", "s0"): ("k-const-univ", "普遍物理定数: 水の基準昇華潜熱 L_s0", None),
    ("ρ", "ice"): ("k-const-univ", "普遍物理定数: 純氷の基準密度 ρ_ice", None),
    ("ρ", "i"): ("k-const-univ", "普遍物理定数: 氷密度 ρ_i", {11}),
    ("ε", "0"): ("k-const-univ", "普遍物理定数: 真空誘電率 ε_0", {5}),
    # 2. Earth / Planetary Constants (k-const-earth)
    ("R", "E"): ("k-const-earth", "地球定数: 地球平均半径 R_E", None),
    ("R", "p"): ("k-const-earth", "地球・惑星定数: 惑星半径 R_p", {8, 11, 12}),
    ("Ω", "E"): ("k-const-earth", "地球定数: 地球自転角速度 Ω_E", None),
    ("T", "day"): ("k-const-earth", "地球定数: 1太陽日の長さ T_day", None),
    ("N", "yr"): ("k-const-earth", "地球定数: 1回帰年の日数 N_yr", None),
    ("d", "VE"): ("k-const-earth", "地球定数: 春分通日オフセット d_VE", {1}),
    ("S", "0"): ("k-const-earth", "地球定数: 全太陽放射照度（太陽定数）S_0", None),
    ("R", "d"): ("k-const-earth", "地球定数: 乾燥空気の気体定数 R_d", None),
    ("c", "pd"): ("k-const-earth", "地球定数: 乾燥空気の定圧比熱 c_pd", None),
    ("c", "vd"): ("k-const-earth", "地球定数: 乾燥空気の定積比熱 c_vd", None),
    ("κ", "d"): ("k-const-earth", "地球定数: 乾燥空気ポアソン指数 R_d/c_pd", None),
    ("γ", "d"): ("k-const-earth", "地球定数: 乾燥空気比熱比 c_pd/c_vd", None),
    ("ε", "w"): ("k-const-earth", "地球定数: 水蒸気・乾燥空気分子量比 R_d/R_v", None),
    ("δ", "v"): ("k-const-earth", "地球定数: 仮温度浮力係数 R_v/R_d - 1", None),
    ("p", "0"): ("k-const-earth", "地球定数: 温位基準地上気圧 10^5 Pa", {1, 3, 4, 6, 8}),
    ("X", "O2"): ("k-const-earth", "地球定数: 乾燥大気酸素体積混合比 X_O2", None),
    ("ρ", "sw"): ("k-const-earth", "地球定数: 標準海水基準密度 ρ_sw", None),
    ("c", "p,sw"): ("k-const-earth", "地球定数: 標準海水定圧比熱 c_p,sw", None),
    ("T", "f,ocn"): ("k-const-earth", "地球定数: 標準海水凝固点 T_f,ocn", None),
    ("ρ", "0"): ("k-const-earth", "地球定数: 基準流体密度 ρ_0", {5, 9}),
    ("ρ", "m"): ("k-const-earth", "地球定数: 上部マントル基準密度 ρ_m", {11}),
    ("ψ", "0"): ("k-const-earth", "地球定数: 一般歳差角速度 ψ_0", {11}),
    ("f", "SW1"): ("k-const-earth", "地球定数: 太陽スペクトル紫外・可視帯配分率", {4}),
    ("f", "SW2"): ("k-const-earth", "地球定数: 太陽スペクトル近赤外帯配分率", {4}),
    # 3. Tunable Global / Subgrid Model Parameters (k-const-param)
    ("k", "ice"): ("k-const-param", "調整パラメタ: 海氷の有効熱伝導率 k_ice", None),
    ("k", "snow"): ("k-const-param", "調整パラメタ: 積雪層の有効熱伝導率 k_snow", None),
    ("T", "00n"): ("k-const-param", "調整パラメタ: 混合相雲の完全氷化下限温度 T_00n", {3, 5}),
    ("T", "0n"): ("k-const-param", "調整パラメタ: 混合相雲の完全液水化上限温度 T_0n", {3, 5}),
    ("T", "00p"): ("k-const-param", "調整パラメタ: 降水液体割合の遷移下限温度 T_00p", {5}),
    ("T", "0p"): ("k-const-param", "調整パラメタ: 降水液体割合の遷移上限温度 T_0p", {5}),
    ("T", "00g"): ("k-const-param", "調整パラメタ: 霰割合の遷移下限温度 T_00g", {5}),
    ("T", "0g"): ("k-const-param", "調整パラメタ: 霰割合の遷移上限温度 T_0g", {5}),
    ("N", "0m"): ("k-const-param", "調整パラメタ: Marshall–Palmer 粒径分布切片定数", {5}),
    ("N", "d"): ("k-const-param", "調整パラメタ: 1モーメント規定雲粒数濃度 N_d", {5}),
    ("q", "io"): ("k-const-param", "調整パラメタ: 氷晶凝集開始臨界混合比 q_io", {5}),
    ("q", "c0"): ("k-const-param", "調整パラメタ: 暖雲自動変換臨界混合比 q_c0", {5}),
    ("T", "rev"): ("k-const-param", "調整パラメタ: 非誘導衝突帯電の極性逆転温度 T_rev", {5}),
    ("TKE", "min"): ("k-const-param", "調整パラメタ: 背景最小乱流運動エネルギー TKE_min", {6}),
    ("B", "1"): ("k-const-param", "調整パラメタ: MYNN 乱流散逸クロージャ定数 B_1", {6}),
    ("B", "2"): ("k-const-param", "調整パラメタ: MYNN 温度分散散逸定数 B_2", {6}),
    ("C", "2"): ("k-const-param", "調整パラメタ: MYNN 圧力再配分クロージャ定数 C_2", {6}),
    ("C", "3"): ("k-const-param", "調整パラメタ: MYNN 浮力圧力再配分定数 C_3", {6}),
    ("C", "5"): ("k-const-param", "調整パラメタ: MYNN 圧力再配分定数 C_5", {6}),
    ("β", "C3"): ("k-const-param", "調整パラメタ: C3光合成の水維持対酵素コスト比 β_C3", {7}),
    ("β", "C4"): ("k-const-param", "調整パラメタ: C4光合成の水維持対酵素コスト比 β_C4", {7}),
    ("b", "resp"): ("k-const-param", "調整パラメタ: 暗呼吸対Vcmax基準比例係数 b_resp", {7}),
    ("ϕ", "L"): ("k-const-param", "調整パラメタ: C4維管束鞘CO2逆漏出率 ϕ_L", {7}),
    ("φ", "L"): ("k-const-param", "調整パラメタ: C4維管束鞘CO2逆漏出率 φ_L", {7}),
    ("g", "bs"): ("k-const-param", "調整パラメタ: C4維管束鞘コンダクタンス g_bs", {7}),
    ("Q", "10"): ("k-const-param", "調整パラメタ: 微生物呼吸・分解の温度係数 Q_10", {7, 9, 10}),
    ("K", "sat"): ("k-const-param", "調整パラメタ: 土壌飽和透水係数 K_sat", {7}),
    ("τ", "conv"): ("k-const-param", "調整パラメタ: 対流重力波調節時定数 τ_conv", {8}),
    ("ν", "4"): ("k-const-param", "調整パラメタ: 4階超粘性係数 ν_4", {8, 9}),
    ("ν", "4,div"): ("k-const-param", "調整パラメタ: 4階発散超粘性係数 ν_4,div", {8}),
    ("ν", "4,s"): ("k-const-param", "調整パラメタ: 4階スカラー超拡散係数 ν_4,s", {8}),
    ("c", "s,sc"): ("k-const-param", "調整パラメタ: スカラーSmagorinsky混合係数", {8}),
    ("α", "RC"): ("k-const-param", "調整パラメタ: Rhie–Chow圧力安定化係数 α_RC", {8}),
    ("α", "null"): ("k-const-param", "調整パラメタ: A格子零空間モード減衰係数", {8}),
    ("H", "nc"): ("k-const-param", "調整パラメタ: 山岳ブロッキング臨界逆フルード数 H_nc", {8}),
    ("M", "max"): ("k-const-param", "調整パラメタ: OSSP上限プルーム質量フラックス M_max", {8}),
    ("κ", "GM"): ("k-const-param", "調整パラメタ: Gent–McWilliams 中規模渦ボーラス拡散係数", {9}),
    ("κ", "Redi"): ("k-const-param", "調整パラメタ: Redi 等密度面渦拡散係数", {9}),
    ("A", "h"): ("k-const-param", "調整パラメタ: 水平2階渦粘性係数 A_h", {9}),
    ("g", "1"): ("k-const-param", "調整パラメタ: 解析オゾン分布振幅パラメータ g_1", {10}),
    ("g", "2"): ("k-const-param", "調整パラメタ: 解析オゾン分布べき指数パラメータ g_2", {10}),
    ("g", "3"): ("k-const-param", "調整パラメタ: 解析オゾン分布スケール気圧 g_3", {10}),
    ("A", "Glen"): ("k-const-param", "調整パラメタ: グレン氷床非線形流動係数 A_Glen", {11, 12}),
    ("τ", "iso"): ("k-const-param", "調整パラメタ: 地殻アイソスタシー粘性緩和時定数 τ_iso", {11}),
    ("τ", "EMA"): ("k-const-param", "調整パラメタ: 氷床表面質量収支の平滑時定数 τ_EMA", {11}),
    ("M", "C"): ("k-const-univ", "普遍物理定数: 炭素モル質量 M_C (12.011 g mol⁻¹)", {10, 14}),
    ("S", "yr"): ("k-const-earth", "地球定数: 1太陽年の秒数 S_yr", {14}),
    ("R", "coal,0"): ("k-const-earth", "地球定数: 初期回収可能石炭埋蔵量 R_coal,0 (1000 PgC)", {14}),
    ("R", "og,0"): ("k-const-earth", "地球定数: 初期回収可能石油・天然ガス埋蔵量 R_og,0 (600 PgC)", {14}),
    ("α", "ocn"): ("k-const-param", "調整パラメタ: 国家分割の渡海障壁ペナルティ係数 α_ocn", {14}),
    ("α", "topo"): ("k-const-param", "調整パラメタ: 国家分割の山岳地形障壁係数 α_topo", {14}),
    ("T", "opt"): ("k-const-param", "調整パラメタ: マクロ経済TFP最適年平均気温 T_opt (13.0 ℃)", {14}),
    ("L", "mig"): ("k-const-param", "調整パラメタ: 重力人口移動の距離減衰スケール L_mig (4500 km)", {14}),
    ("δ", "0"): ("k-const-param", "調整パラメタ: 物的資本の基準減耗率 δ_0 (0.05 yr⁻¹)", {14}),
    ("Y", "bio,0"): ("k-const-param", "調整パラメタ: バイオ燃料作物の基準エネルギー収量係数 Y_bio,0", {14}),
    ("Θ", "club"): ("k-const-param", "調整パラメタ: 炭素クラブ・SAIモラトリアム発動定足数 Θ_club (0.55)", {14}),
    ("β", "heg"): ("k-const-param", "調整パラメタ: 同盟覇権国による制裁遮蔽強度 β_heg (0.65)", {14}),
}

_STANDALONE_CONST_RULES: dict[str, tuple[str, str, set[int]]] = {
    "σ": ("k-const-univ", "普遍物理定数: シュテファン・ボルツマン定数 σ", {0}),
    "g": ("k-const-earth", "地球定数: 表面重力加速度 g (9.80665 m s⁻²)", {1, 3, 6, 7, 8, 9, 10, 11}),
    "κ": ("k-const-param", "調整パラメタ: カルマン乱流定数 κ (0.40)", {1, 6}),
}

_SPAN_TOKEN_RE = re.compile(r"<span\b[^>]*>|</span>")
_TAG_STRIP_RE = re.compile(r"<[^>]+>")


def _plain_katex_text(fragment: str) -> str:
    return html.unescape(_TAG_STRIP_RE.sub("", fragment)).replace("\u200b", "").strip()


def tag_constants_in_katex_html(khtml: str, ch_idx: int) -> str:
    """Attach semantic CSS classes & hover tooltips to unambiguous constants in KaTeX HTML."""
    nodes: list[list] = []
    stack: list[int] = []
    for m in _SPAN_TOKEN_RE.finditer(khtml):
        tok = m.group(0)
        if tok != "</span>":
            idx = len(nodes)
            parent = stack[-1] if stack else -1
            nodes.append([m.start(), m.end(), 0, 0, tok, parent, []])
            if parent >= 0:
                nodes[parent][6].append(idx)
            stack.append(idx)
        elif stack:
            idx = stack.pop()
            nodes[idx][2] = m.start()
            nodes[idx][3] = m.end()

    if not nodes:
        return khtml

    # Map open_start -> (cls_to_add, title_tip)
    injections: dict[int, tuple[str, str]] = {}
    claimed_subtrees: set[int] = set()

    def _mark_claimed(n_idx: int) -> None:
        claimed_subtrees.add(n_idx)
        for c_idx in nodes[n_idx][6]:
            _mark_claimed(c_idx)

    # Pass 1: Compound <span class="mord"> with base + <span class="msupsub">
    for idx, nd in enumerate(nodes):
        if idx in claimed_subtrees or nd[4] != '<span class="mord">':
            continue
        kids = nd[6]
        if len(kids) != 2:
            continue
        base_idx, sup_idx = kids[0], kids[1]
        if 'class="msupsub"' not in nodes[sup_idx][4]:
            continue
        base_txt = _plain_katex_text(khtml[nodes[base_idx][0] : nodes[base_idx][3]])
        if not base_txt:
            continue
        sup_html = khtml[nodes[sup_idx][0] : nodes[sup_idx][3]]
        has_sub = "vlist-t2" in sup_html

        if not has_sub:
            sup_txt = _plain_katex_text(sup_html)
            if base_txt == "R" and sup_txt in {"∗", "*"}:
                injections[nd[0]] = ("k-const-univ", "普遍物理定数: 普遍気体定数 R* (8.31446 J mol⁻¹ K⁻¹)")
                _mark_claimed(idx)
            elif base_txt == "P" and sup_txt in {"∗", "*"} and ch_idx == 9:
                injections[nd[0]] = ("k-const-param", "調整パラメタ: EVP海氷圧縮強度定数 P*")
                _mark_claimed(idx)
            continue

        # Locate the vlist inside vlist-t2; its first child span is always the subscript
        sub_span_idx = -1
        for desc in range(sup_idx + 1, len(nodes)):
            if nodes[desc][0] >= nodes[sup_idx][2]:
                break
            if 'class="vlist"' in nodes[desc][4] and nodes[desc][6]:
                sub_span_idx = nodes[desc][6][0]
                break
        if sub_span_idx < 0:
            continue
        sub_txt = _plain_katex_text(khtml[nodes[sub_span_idx][0] : nodes[sub_span_idx][3]])
        rule = _SUBSCRIPT_CONST_RULES.get((base_txt, sub_txt))
        if rule is None:
            continue
        c_cls, c_tip, allowed_chs = rule
        if allowed_chs is not None and ch_idx not in allowed_chs:
            continue

        # Check if vlist also has a second child (superscript exponent like R_E^2)
        vlist_parent = nodes[sub_span_idx][5]
        has_extra_exponent = len(nodes[vlist_parent][6]) >= 2
        if has_extra_exponent:
            injections[nodes[base_idx][0]] = (c_cls, c_tip)
            injections[nodes[sub_span_idx][0]] = (c_cls, c_tip)
        else:
            injections[nd[0]] = (c_cls, c_tip)
        _mark_claimed(idx)

    # Pass 2: Standalone single-letter constants (never inside msupsub / mtight / mathrm words)
    for idx, nd in enumerate(nodes):
        if idx in claimed_subtrees or nd[6]:
            continue
        open_tag = nd[4]
        if "mord" not in open_tag or "mtight" in open_tag or "mathrm" in open_tag:
            continue
        # Ensure no ancestor is msupsub or mathrm
        anc = nd[5]
        in_sub_or_rm = False
        while anc >= 0:
            anc_tag = nodes[anc][4]
            if "msupsub" in anc_tag or "mathrm" in anc_tag or "mop" in anc_tag:
                in_sub_or_rm = True
                break
            anc = nodes[anc][5]
        if in_sub_or_rm:
            continue
        ch_txt = khtml[nd[1] : nd[2]].strip()
        s_rule = _STANDALONE_CONST_RULES.get(ch_txt)
        if s_rule is None:
            continue
        c_cls, c_tip, allowed_chs = s_rule
        if ch_idx in allowed_chs:
            injections[nd[0]] = (c_cls, c_tip)

    if not injections:
        return khtml

    # Apply attribute injections from right to left so offsets stay valid
    out = khtml
    for open_pos in sorted(injections.keys(), reverse=True):
        c_cls, c_tip = injections[open_pos]
        end_pos = out.find(">", open_pos)
        tag_str = out[open_pos : end_pos + 1]
        safe_tip = html.escape(c_tip, quote=True)
        if 'class="' in tag_str:
            new_tag = tag_str.replace('class="', f'title="{safe_tip}" class="{c_cls} ', 1)
        else:
            new_tag = tag_str[:-1] + f' class="{c_cls}" title="{safe_tip}">'
        out = out[:open_pos] + new_tag + out[end_pos + 1 :]
    return out


def extract_sim_specs_source(sims_js_text: str) -> dict[str, str]:
    """Extract compact, high-signal JS source + canvas marker summary for each SIM_SPECS[key]."""
    out: dict[str, str] = {}
    pat = re.compile(r'^\s{2}SIM_SPECS\["([a-z0-9-]+)"\]\s*=\s*(\{[\s\S]*?\n\s{2}\});', flags=re.M)
    for m in pat.finditer(sims_js_text):
        key = m.group(1)
        body = m.group(2)

        ctrl_pairs = re.findall(r'\{\s*key:\s*"([^"]+)",\s*label:\s*"([^"]+)"', body)
        header_lines = [f'// SIM_SPECS["{key}"] (`scripts/aoba_textbook_sims.js`)']
        if ctrl_pairs:
            header_lines.append(
                "// Sliders (p.<key>): " + ", ".join(f"p.{ck} ({cl})" for ck, cl in ctrl_pairs)
            )

        panels = re.findall(r'drawPanelBox\([^,]+,[^,]+,[^,]+,[^,]+,[^,]+,\s*"([^"]+)"', body)
        if panels:
            header_lines.append("// Panels: " + " | ".join(panels))

        axes_lbls = re.findall(r'drawAxes\([\s\S]*?"([^"]*)",\s*"([^"]*)"\s*\)', body)
        if axes_lbls:
            header_lines.append(
                "// Axes (x, y): " + " ; ".join(f"({xl} -> {yl})" for xl, yl in axes_lbls if xl or yl)
            )

        texts = []
        for tm in re.finditer(r'fillText\(([^\n;]+)\)', body):
            arg_s = re.sub(r"\s+", " ", tm.group(1)).strip()
            if arg_s not in texts:
                texts.append(arg_s)
        if texts:
            header_lines.append("// Canvas labels & markers: " + " / ".join(texts[:18]))

        body_wo_presets = re.sub(r"\n\s{4}presets:\s*\[[\s\S]*?\n\s{4}\],", "", body, count=1)
        body_wo_ctrls = re.sub(r"\n\s{4}controls:\s*\[[\s\S]*?\n\s{4}\],", "", body_wo_presets, count=1)

        compact_lines = []
        for raw_ln in body_wo_ctrls.splitlines():
            s = raw_ln.rstrip()
            if not s.strip():
                continue
            lead = len(s) - len(s.lstrip(" "))
            indent = " " * max(0, (lead - 2) // 2)
            compact_lines.append(indent + s.lstrip(" "))

        out[key] = "\n".join(header_lines) + "\n" + "\n".join(compact_lines)
    return out


def build_rag_corpus(
    md_text: str,
    heading_records: list[dict],
    sim_specs_src: dict[str, str] | None = None,
) -> dict:
    """Build anchor-aligned RAG corpus (chunks, per-line equations, figures, simulation JS specs)."""
    sim_src_map = sim_specs_src or {}
    lines = md_text.splitlines()
    in_code = False
    md_headings = []
    for line_idx, ln in enumerate(lines):
        if ln.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        mh = re.match(r"^(#{1,4})\s+(.+)$", ln)
        if mh:
            md_headings.append((line_idx, len(mh.group(1)), mh.group(2).strip()))

    used_ids: dict[str, int] = {}

    def next_uid(raw_title: str) -> str:
        plain = re.sub(r"\*\*([^*]+)\*\*", r"\1", raw_title)
        plain = re.sub(r"`([^`]*)`", r"\1", plain)
        base = slugify_heading(plain)
        if base not in used_ids:
            used_ids[base] = 1
            return base
        used_ids[base] += 1
        return f"{base}-{used_ids[base]}"

    aligned_headings = []
    for idx_h, (line_idx, lvl, raw_title) in enumerate(md_headings):
        if idx_h < len(heading_records):
            hid = heading_records[idx_h]["id"]
            plain_title = heading_records[idx_h]["title"]
        else:
            hid = next_uid(raw_title)
            plain_title = raw_title
        aligned_headings.append((line_idx, lvl, hid, plain_title))

    sec_starts = []
    started_ch0 = False
    cur_chapter_title = "序文"
    for line_idx, lvl, hid, plain_title in aligned_headings:
        if lvl == 2 and (re.match(r"^\d+\.", plain_title) or plain_title.startswith("参考文献")):
            started_ch0 = True
            cur_chapter_title = plain_title
            sec_starts.append((line_idx, hid, cur_chapter_title, plain_title))
        elif started_ch0 and lvl == 3 and re.match(r"^\d+\.\d+", plain_title):
            sec_starts.append((line_idx, hid, cur_chapter_title, plain_title))

    chunks = []
    equations_map: dict[str, dict] = {}
    figures_map: dict[str, dict] = {}
    simulations_map: dict[str, dict] = {}
    section_simulations: dict[str, list[str]] = {}
    sim_number_map: dict[str, str] = {}

    for s_i, (start_ln, sec_id, ch_title, sec_title) in enumerate(sec_starts):
        end_ln = sec_starts[s_i + 1][0] if s_i + 1 < len(sec_starts) else len(lines)
        raw_sec = "\n".join(lines[start_ln:end_ln]).strip()

        sec_figs = []
        for fm in re.finditer(r"!\[([^\]]*)\]\(([^)]+)\)", raw_sec):
            cap = fm.group(1).strip()
            src = fm.group(2).strip().replace("../assets/", "assets/")
            lm = re.match(r"^(図\s*(\d+(?:\.\d+)*[a-z]?))", cap)
            lbl = lm.group(1) if lm else cap[:16]
            num_key = lm.group(2) if lm else ""
            f_entry = {
                "label": lbl,
                "caption": cap,
                "src": src,
                "sec_id": sec_id,
                "sec_title": sec_title,
            }
            sec_figs.append({"label": lbl, "caption": cap, "src": src})
            if num_key:
                figures_map[num_key] = f_entry
                figures_map[f"図{num_key}"] = f_entry
                figures_map[f"図 {num_key}"] = f_entry

        for sm in re.finditer(r'<div\s+class="aoba-sim"([^>]*)>[\s\S]*?</div>', raw_sec):
            attrs_s = sm.group(1)
            lbl_m = re.search(r'data-sim-label="([^"]+)"', attrs_s)
            tit_m = re.search(r'data-sim-title="([^"]+)"', attrs_s)
            key_m = re.search(r'data-sim="([^"]+)"', attrs_s)
            s_lbl = html.unescape(lbl_m.group(1)).strip() if lbl_m else "対話型アニメーション"
            s_tit = html.unescape(tit_m.group(1)).strip() if tit_m else ""
            s_key = key_m.group(1).strip() if key_m else ""
            s_entry = {
                "label": s_lbl,
                "caption": f"{s_lbl}: {s_tit}",
                "src": f"sim:{s_key}",
                "sec_id": sec_id,
                "sec_title": sec_title,
            }
            sec_figs.append({"label": s_lbl, "caption": f"{s_lbl}: {s_tit}", "src": f"sim:{s_key}"})
            if s_key:
                simulations_map[s_key] = {
                    "key": s_key,
                    "label": s_lbl,
                    "title": s_tit,
                    "sec_id": sec_id,
                    "sec_title": sec_title,
                    "code": sim_src_map.get(s_key, ""),
                }
                section_simulations.setdefault(sec_id, []).append(s_key)
            num_sm = re.search(r"(\d+\.\d+[a-z]?)", s_lbl)
            if num_sm:
                nk = num_sm.group(1)
                figures_map[f"アニメ{nk}"] = s_entry
                figures_map[f"アニメ {nk}"] = s_entry
                figures_map[s_lbl] = s_entry
                if s_key:
                    sim_number_map[nk] = s_key

        sec_eq_tags = []
        no_code_sec = re.sub(r"```[\s\S]*?```", "", raw_sec)
        math_matches = list(re.finditer(r"\$\$([\s\S]*?)\$\$", no_code_sec))
        for m_idx, mm in enumerate(math_matches):
            mb = mm.group(1).strip()
            tags_in_blk = re.findall(r"\\tag\{([^}]+)\}", mb)
            if not tags_in_blk:
                continue
            sec_eq_tags.extend(tags_in_blk)

            next_pos = math_matches[m_idx + 1].start() if m_idx + 1 < len(math_matches) else len(no_code_sec)
            after_txt = no_code_sec[mm.end(): min(mm.end() + 1200, next_pos)].strip()
            note_m = re.match(r"^>\s*([^\n]+(?:\n>\s*[^\n]+)*)", after_txt)
            note_clean = re.sub(r"^>\s*", "", note_m.group(0), flags=re.M).strip() if note_m else after_txt[:420]

            m_al = re.match(r"^\\begin\{align\}([\s\S]*?)\\end\{align\}$", mb)
            if m_al:
                eq_rows = [r.strip() for r in re.split(r"\\\\\s*\n", m_al.group(1).strip()) if r.strip()]
                acc_lines = []
                for r in eq_rows:
                    acc_lines.append(r)
                    tm = re.search(r"\\tag\{([^}]+)\}", r)
                    if tm:
                        t_val = tm.group(1).strip()
                        clean_ltx = re.sub(r"\\tag\{[^}]+\}", "", "\n".join(acc_lines)).replace("&", "").strip()
                        equations_map[t_val] = {
                            "sec_id": sec_id,
                            "sec_title": sec_title,
                            "latex": clean_ltx[:900],
                            "note": note_clean[:520],
                        }
                        acc_lines = []
            else:
                for t_val in tags_in_blk:
                    clean_ltx = re.sub(r"\\tag\{[^}]+\}", "", mb).strip()
                    equations_map[t_val.strip()] = {
                        "sec_id": sec_id,
                        "sec_title": sec_title,
                        "latex": clean_ltx[:900],
                        "note": note_clean[:520],
                    }

        clean_sec = re.sub(r"<details[\s\S]*?</details>", "", raw_sec)
        clean_sec = re.sub(r"<span[^>]*></span>", "", clean_sec)
        clean_sec = re.sub(r"```python[\s\S]*?```", "（Python ハンズオン演習コード収録）", clean_sec)
        clean_sec = re.sub(
            r'<div\s+class="aoba-sim"[^>]*data-sim-label="([^"]+)"[^>]*data-sim-title="([^"]+)"[^>]*>[\s\S]*?</div>',
            r"【\1: \2】",
            clean_sec,
        )
        clean_sec = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"【図版: \1】", clean_sec)
        clean_sec = re.sub(r"\n{3,}", "\n\n", clean_sec).strip()

        max_chunk_chars = 2800
        if len(clean_sec) <= max_chunk_chars:
            chunks.append(
                {
                    "id": f"{sec_id}-p1",
                    "sec_id": sec_id,
                    "chapter": ch_title,
                    "title": sec_title,
                    "eq_tags": sec_eq_tags,
                    "figures": sec_figs,
                    "text": clean_sec,
                }
            )
        else:
            paras = clean_sec.split("\n\n")
            buf: list[str] = []
            buf_len = 0
            part_no = 1
            for p in paras:
                if buf and buf_len + len(p) > max_chunk_chars:
                    part_txt = "\n\n".join(buf)
                    chunks.append(
                        {
                            "id": f"{sec_id}-p{part_no}",
                            "sec_id": sec_id,
                            "chapter": ch_title,
                            "title": f"{sec_title} (part {part_no})",
                            "eq_tags": re.findall(r"\\tag\{([^}]+)\}", part_txt),
                            "figures": sec_figs if part_no == 1 else [],
                            "text": part_txt,
                        }
                    )
                    part_no += 1
                    buf = [buf[-1][:320], p] if len(buf[-1]) <= 600 else [p]
                    buf_len = sum(len(x) for x in buf)
                else:
                    buf.append(p)
                    buf_len += len(p)
            if buf:
                part_txt = "\n\n".join(buf)
                chunks.append(
                    {
                        "id": f"{sec_id}-p{part_no}",
                        "sec_id": sec_id,
                        "chapter": ch_title,
                        "title": f"{sec_title} (part {part_no})" if part_no > 1 else sec_title,
                        "eq_tags": re.findall(r"\\tag\{([^}]+)\}", part_txt),
                        "figures": sec_figs if part_no == 1 else [],
                        "text": part_txt,
                    }
                )

    return {
        "schema": "aoba_textbook_rag_v2",
        "chunk_count": len(chunks),
        "equation_count": len(equations_map),
        "chunks": chunks,
        "equations": equations_map,
        "figures": figures_map,
        "simulations": simulations_map,
        "section_simulations": section_simulations,
        "sim_number_map": sim_number_map,
    }


def build_formulation_rag_corpus(formulation_path: Path, extra_paths: tuple[Path, ...] = ()) -> dict:
    """Build read-only RAG index from official AOBA formulation specifications."""
    src_paths = [p for p in (formulation_path, *extra_paths) if p.is_file()]
    if not src_paths:
        return {"schema": "aoba_formulation_rag_v1", "chunk_count": 0, "chunks": [], "equations": {}}

    raw_text = "\n\n".join(p.read_text(encoding="utf-8") for p in src_paths)
    lines = raw_text.splitlines()
    sec_starts: list[tuple[int, str, str]] = []
    cur_h2 = "AOBA 正式定式化仕様"
    in_code = False
    for idx, ln in enumerate(lines):
        if ln.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        mh = re.match(r"^(#{2,3})\s+(.+)$", ln)
        if mh:
            lvl = len(mh.group(1))
            tit = re.sub(r"`([^`]*)`", r"\1", mh.group(2).strip())
            if lvl == 2:
                cur_h2 = tit
            sec_starts.append((idx, cur_h2, tit))

    if not sec_starts:
        sec_starts.append((0, cur_h2, cur_h2))

    chunks = []
    equations_map: dict[str, dict] = {}
    max_chars = 2600

    for i, (st_ln, h2_tit, sec_tit) in enumerate(sec_starts):
        ed_ln = sec_starts[i + 1][0] if i + 1 < len(sec_starts) else len(lines)
        blk = "\n".join(lines[st_ln:ed_ln]).strip()
        if not blk:
            continue

        for mm in re.finditer(r"\$\$([\s\S]*?)\$\$", blk):
            mb = mm.group(1).strip()
            for tv in re.findall(r"\\tag\{([^}]+)\}", mb):
                clean_ltx = re.sub(r"\\tag\{[^}]+\}", "", mb).strip()
                equations_map[tv.strip()] = {
                    "title": sec_tit,
                    "latex": clean_ltx[:900],
                }

        clean_blk = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"【図: \1】", blk)
        clean_blk = re.sub(r"\n{3,}", "\n\n", clean_blk).strip()
        if len(clean_blk) <= max_chars:
            chunks.append({"id": f"form-{i}-1", "section": h2_tit, "title": sec_tit, "text": clean_blk})
        else:
            paras = clean_blk.split("\n\n")
            buf: list[str] = []
            blen = 0
            pno = 1
            for p in paras:
                if buf and blen + len(p) > max_chars:
                    chunks.append({
                        "id": f"form-{i}-{pno}",
                        "section": h2_tit,
                        "title": f"{sec_tit} ({pno})",
                        "text": "\n\n".join(buf),
                    })
                    pno += 1
                    buf = [p]
                    blen = len(p)
                else:
                    buf.append(p)
                    blen += len(p)
            if buf:
                chunks.append({
                    "id": f"form-{i}-{pno}",
                    "section": h2_tit,
                    "title": f"{sec_tit} ({pno})" if pno > 1 else sec_tit,
                    "text": "\n\n".join(buf),
                })

    return {
        "schema": "aoba_formulation_rag_v1",
        "chunk_count": len(chunks),
        "chunks": chunks,
        "equations": equations_map,
    }


def build_aoba_code_rag_corpus(repo_root: Path) -> tuple[dict, dict[str, dict]]:
    """Build lightweight symbol index + lazy per-module AST code shards for src/aoba/*.py and runner scripts."""
    src_files = sorted((repo_root / "src" / "aoba").glob("*.py"))
    for rel_extra in AOBA_EXTRA_SCRIPT_FILES:
        cand = repo_root / rel_extra
        if cand.is_file():
            src_files.append(cand)

    modules_list = []
    symbols_list = []
    shards: dict[str, dict] = {}

    def _format_fn_sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        args_parts = []
        pos_args = list(node.args.posonlyargs) + list(node.args.args)
        defaults = list(node.args.defaults)
        n_no_def = len(pos_args) - len(defaults)
        for idx_a, a in enumerate(pos_args):
            ann = ""
            if a.annotation is not None:
                try:
                    ann = ": " + ast.unparse(a.annotation)
                except Exception:
                    ann = ""
            if idx_a >= n_no_def:
                ann += "=..."
            args_parts.append(a.arg + ann)
        if node.args.vararg:
            args_parts.append("*" + node.args.vararg.arg)
        for kw_a in node.args.kwonlyargs:
            args_parts.append(kw_a.arg + "=...")
        if node.args.kwarg:
            args_parts.append("**" + node.args.kwarg.arg)
        ret = ""
        if node.returns is not None:
            try:
                ret = " -> " + ast.unparse(node.returns)
            except Exception:
                ret = ""
        prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
        return f"{prefix}{node.name}({', '.join(args_parts[:10])}{', ...' if len(args_parts) > 10 else ''}){ret}"

    for fpath in src_files:
        rel_posix = fpath.relative_to(repo_root).as_posix()
        shard_key = rel_posix.replace("/", "__").replace(".py", "")
        raw_code = fpath.read_text(encoding="utf-8")
        src_lines = raw_code.splitlines()
        try:
            tree = ast.parse(raw_code)
        except SyntaxError:
            continue

        mod_doc = (ast.get_docstring(tree) or "").strip()
        modules_list.append({
            "path": rel_posix,
            "shard": shard_key,
            "lines": len(src_lines),
            "doc": mod_doc[:360],
        })

        shard_items: dict[str, dict] = {}

        mod_sym_id = f"{shard_key}::module"
        head_preview = "\n".join(src_lines[: min(75, len(src_lines))])
        symbols_list.append({
            "id": mod_sym_id,
            "shard": shard_key,
            "path": rel_posix,
            "name": fpath.stem,
            "kind": "module",
            "lineno": 1,
            "signature": f"module {rel_posix}",
            "doc": mod_doc[:420],
        })
        shard_items[mod_sym_id] = {
            "signature": f"module {rel_posix}",
            "lineno": 1,
            "end_lineno": min(75, len(src_lines)),
            "code": head_preview[:3000],
        }

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sig = _format_fn_sig(node)
                doc = (ast.get_docstring(node) or "").strip()
                st_l = max(1, getattr(node, "lineno", 1))
                ed_l = max(st_l, getattr(node, "end_lineno", st_l + 40))
                code_seg = "\n".join(src_lines[st_l - 1: min(ed_l, st_l + 95)])
                sym_id = f"{shard_key}::{node.name}"
                symbols_list.append({
                    "id": sym_id,
                    "shard": shard_key,
                    "path": rel_posix,
                    "name": node.name,
                    "kind": "function",
                    "lineno": st_l,
                    "signature": sig,
                    "doc": doc[:380],
                })
                shard_items[sym_id] = {
                    "signature": sig,
                    "lineno": st_l,
                    "end_lineno": ed_l,
                    "code": code_seg[:3400],
                }
            elif isinstance(node, ast.ClassDef):
                doc = (ast.get_docstring(node) or "").strip()
                st_l = max(1, getattr(node, "lineno", 1))
                ed_l = max(st_l, getattr(node, "end_lineno", st_l + 60))
                methods = []
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        methods.append(sub.name)
                sig = f"class {node.name}" + (f" [methods: {', '.join(methods[:12])}]" if methods else "")
                code_seg = "\n".join(src_lines[st_l - 1: min(ed_l, st_l + 110)])
                sym_id = f"{shard_key}::{node.name}"
                symbols_list.append({
                    "id": sym_id,
                    "shard": shard_key,
                    "path": rel_posix,
                    "name": node.name,
                    "kind": "class",
                    "lineno": st_l,
                    "signature": sig,
                    "doc": doc[:400],
                })
                shard_items[sym_id] = {
                    "signature": sig,
                    "lineno": st_l,
                    "end_lineno": ed_l,
                    "code": code_seg[:3600],
                }
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        msig = f"{node.name}." + _format_fn_sig(sub)
                        mdoc = (ast.get_docstring(sub) or "").strip()
                        mst = max(1, getattr(sub, "lineno", st_l))
                        med = max(mst, getattr(sub, "end_lineno", mst + 35))
                        if med - mst < 4 and not mdoc:
                            continue
                        mseg = "\n".join(src_lines[mst - 1: min(med, mst + 85)])
                        msym_id = f"{shard_key}::{node.name}.{sub.name}"
                        symbols_list.append({
                            "id": msym_id,
                            "shard": shard_key,
                            "path": rel_posix,
                            "name": f"{node.name}.{sub.name}",
                            "kind": "method",
                            "lineno": mst,
                            "signature": msig,
                            "doc": mdoc[:320],
                        })
                        shard_items[msym_id] = {
                            "signature": msig,
                            "lineno": mst,
                            "end_lineno": med,
                            "code": mseg[:3200],
                        }

        shards[shard_key] = {
            "shard": shard_key,
            "path": rel_posix,
            "items": shard_items,
        }

    code_index = {
        "schema": "aoba_code_index_v1",
        "module_count": len(modules_list),
        "symbol_count": len(symbols_list),
        "modules": modules_list,
        "symbols": symbols_list,
    }
    return code_index, shards


def split_structured_html_into_chapters(
    structured_html: str,
    toc_chapters: list[dict],
) -> tuple[str, list[dict], dict]:
    """Split full textbook HTML into preamble + per-chapter HTML fragments and build O(1) anchor manifest."""
    positions: list[tuple[int, dict]] = []
    for ch in toc_chapters:
        marker = f'<h2 id="{ch["id"]}">'
        pos = structured_html.find(marker)
        if pos >= 0:
            positions.append((pos, ch))

    if not positions:
        return "", [{"id": "sec-0", "title": "全文", "html": structured_html}], {
            "chapters": [{"id": "sec-0", "title": "全文", "sub_count": 0, "url": "", "bytes": len(structured_html.encode("utf-8"))}],
            "sec_to_chapter": {},
            "ref_to_chapter": {},
            "eq_to_chapter": {},
        }

    preamble_html = structured_html[: positions[0][0]].strip()
    preamble_html = re.sub(r"(?:<hr\s*/?>\s*)+$", "", preamble_html).strip()

    chapter_list: list[dict] = []
    manifest_chapters: list[dict] = []
    sec_to_chapter: dict[str, str] = {}
    ref_to_chapter: dict[str, str] = {}
    eq_to_chapter: dict[str, str] = {}

    for idx, (st_pos, ch) in enumerate(positions):
        ed_pos = positions[idx + 1][0] if idx + 1 < len(positions) else len(structured_html)
        frag = structured_html[st_pos:ed_pos].strip()
        frag = re.sub(r"(?:<hr\s*/?>\s*)+$", "", frag).strip()
        ch_id = ch["id"]
        chapter_list.append({
            "id": ch_id,
            "title": ch["title"],
            "html": frag,
        })
        manifest_chapters.append({
            "id": ch_id,
            "title": ch["title"],
            "sub_count": len(ch.get("subs", [])),
            "url": "",
            "bytes": len(frag.encode("utf-8")),
        })

        for id_m in re.finditer(r'\bid="([^"]+)"', frag):
            aid = id_m.group(1)
            if aid.startswith("ref-"):
                ref_to_chapter[aid] = ch_id
            else:
                sec_to_chapter[aid] = ch_id

        for eq_m in re.finditer(r'\bdata-eq-tags="([^"]+)"', frag):
            for tag in eq_m.group(1).split(","):
                t_clean = tag.strip()
                if t_clean:
                    eq_to_chapter[t_clean] = ch_id

    manifest = {
        "chapters": manifest_chapters,
        "sec_to_chapter": sec_to_chapter,
        "ref_to_chapter": ref_to_chapter,
        "eq_to_chapter": eq_to_chapter,
    }
    return preamble_html, chapter_list, manifest


def build_sidebar_html(toc_chapters) -> str:
    items = []
    for ch in toc_chapters:
        ch_id_esc = html.escape(ch["id"])
        is_open = " open" if ch["id"] == "sec-0" else ""
        active_cls = " active-ch" if ch["id"] == "sec-0" else ""
        subs_html = ""
        if ch["subs"]:
            sub_lis = "\n".join(
                f'<li><a href="#{html.escape(s["id"])}" class="toc-sub-link" data-sec-target="{html.escape(s["id"])}">{html.escape(s["title"])}</a></li>'
                for s in ch["subs"]
            )
            subs_html = f'<ul class="toc-sub-list">\n{sub_lis}\n</ul>'
        items.append(
            f'<details class="toc-ch{active_cls}" data-ch-id="{ch_id_esc}"{is_open}>'
            f'<summary><a href="#{ch_id_esc}" class="toc-ch-link">{html.escape(ch["title"])}</a></summary>'
            f"{subs_html}"
            f"</details>"
        )
    return "\n".join(items)


def audit_html(full_html: str, article_html: str, base_dir: Path, check_no_inline_handlers: bool = True) -> int:
    assert "katex-error" not in article_html, "Found katex-error in rendered article HTML"
    assert "MATHBLOCK" not in article_html and "MATHSPAN" not in article_html and "CODESTASH" not in article_html
    assert "MATHBLOCK" not in full_html and "MATHSPAN" not in full_html, "Found unexpanded math token in full HTML"

    if check_no_inline_handlers:
        html_without_scripts_styles = re.sub(r"<script\b[^>]*>[\s\S]*?</script>", "", full_html, flags=re.I)
        html_without_scripts_styles = re.sub(
            r"<style\b[^>]*>[\s\S]*?</style>", "", html_without_scripts_styles, flags=re.I
        )
        inline_ev = re.findall(r"\son[a-z]+\s*=", html_without_scripts_styles, flags=re.I)
        if inline_ev:
            raise RuntimeError(f"Security audit failed: found inline event handler attributes: {inline_ev[:5]}")

    stripped = re.sub(r"<pre[\s\S]*?</pre>", "", article_html)
    stripped = re.sub(r"<code[\s\S]*?</code>", "", stripped)
    stripped = re.sub(r"<annotation[\s\S]*?</annotation>", "", stripped)
    visible_text = html.unescape(re.sub(r"<[^>]+>", "", stripped))
    raw_bold = re.findall(r".{0,20}\*\*.{0,20}", visible_text)
    if raw_bold:
        raise RuntimeError(f"Found {len(raw_bold)} unexpanded '**' in visible HTML: {raw_bold[:5]}")
    if "```" in visible_text:
        raise RuntimeError("Found unexpanded '```' code fence in visible HTML")

    html_ids = set(re.findall(r'\bid="([^"]+)"', full_html))
    missing_anchors = [a for a in re.findall(r'href="#([^"]+)"', article_html) if a not in html_ids]
    if missing_anchors:
        raise RuntimeError(f"Broken #anchor links in HTML: {missing_anchors[:10]}")

    img_srcs = [s for s in re.findall(r'<img[^>]+src="([^"]+)"', article_html) if not s.startswith("data:")]
    for src in img_srcs:
        candidates = [base_dir / src, REPO_ROOT / "docs" / src]
        if not any(p.is_file() and p.stat().st_size > 0 for p in candidates):
            raise RuntimeError(f"Missing or empty image referenced in HTML: {base_dir / src}")
    fig_srcs = re.findall(r'data-fig-src="([^"]+)"', article_html)
    return len(set(img_srcs) | set(fig_srcs))


AI_AND_FEEDBACK_CSS = r"""
/* === Intelligent Textbook: Gemma AI Tutor + Improvement Request Cart === */
:root {
  --drawer-w: 440px;
}

.btn-tool.ai-btn {
  background: linear-gradient(135deg, #0f766e 0%, #0369a1 100%);
  border-color: #38bdf8;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.btn-tool.ai-btn:hover { filter: brightness(1.08); }

.btn-tool.fb-btn {
  background: #1e293b;
  border-color: #475569;
  color: #f8fafc;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.btn-tool.fb-btn:hover { background: #334155; }

.fb-count-badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 19px;
  height: 19px;
  padding: 0 5px;
  border-radius: 999px;
  background: #f59e0b;
  color: #0f172a;
  font-size: 0.73rem;
  font-weight: 800;
}
.fb-count-badge.empty {
  background: #475569;
  color: #e2e8f0;
}

.math-display, figure.book-figure {
  position: relative;
}
.inline-widget-bar {
  position: absolute;
  top: 6px;
  right: 8px;
  display: flex;
  gap: 5px;
  opacity: 0;
  pointer-events: none;
  transition: opacity 0.16s ease;
  z-index: 8;
}
.math-display:hover .inline-widget-bar,
figure.book-figure:hover .inline-widget-bar,
.inline-widget-bar:focus-within {
  opacity: 1;
  pointer-events: auto;
}
.iw-pill {
  background: rgba(15, 23, 42, 0.86);
  color: #f8fafc;
  border: 1px solid rgba(148, 163, 184, 0.35);
  border-radius: 6px;
  padding: 3px 8px;
  font-size: 0.72rem;
  font-weight: 600;
  cursor: pointer;
  backdrop-filter: blur(4px);
  white-space: nowrap;
}
.iw-pill:hover {
  background: #0f766e;
  border-color: #2dd4bf;
}

.sel-popover {
  position: fixed;
  z-index: 95;
  display: none;
  gap: 6px;
  padding: 5px 7px;
  background: #0f172a;
  border: 1px solid #334155;
  border-radius: 9px;
  box-shadow: 0 10px 28px rgba(15, 23, 42, 0.35);
}
.sel-popover.visible { display: inline-flex; }
.sel-popover button {
  background: #1e293b;
  color: #f8fafc;
  border: 1px solid #475569;
  border-radius: 6px;
  padding: 4px 9px;
  font-size: 0.75rem;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
}
.sel-popover button.primary {
  background: #0f766e;
  border-color: #14b8a6;
}
.sel-popover button:hover { filter: brightness(1.1); }

@media (min-width: 1360px) {
  body.drawer-open .main-wrap {
    padding-right: calc(var(--drawer-w) + 24px);
  }
}

.assist-drawer {
  position: fixed;
  top: var(--topbar-h);
  right: 0;
  width: min(var(--drawer-w), 100%);
  height: calc(100vh - var(--topbar-h));
  height: calc(100dvh - var(--topbar-h));
  background: #ffffff;
  border-left: 1px solid #cbd5e1;
  box-shadow: -8px 0 30px rgba(15, 23, 42, 0.12);
  z-index: 90;
  display: flex;
  flex-direction: column;
  overscroll-behavior: contain;
  transform: translateX(102%);
  transition: transform 0.22s ease;
}
.assist-drawer.open { transform: translateX(0); }

.drawer-tabs {
  display: flex;
  align-items: center;
  background: #0f172a;
  color: #e2e8f0;
  padding: 6px 8px 0;
  gap: 4px;
  border-bottom: 1px solid #1e293b;
}
.drawer-tab {
  flex: 1;
  background: transparent;
  color: #94a3b8;
  border: none;
  border-bottom: 2.5px solid transparent;
  padding: 8px 5px 9px;
  font-size: 0.76rem;
  font-weight: 700;
  cursor: pointer;
  border-radius: 6px 6px 0 0;
  white-space: nowrap;
}
.drawer-tab.active {
  color: #ffffff;
  background: rgba(255, 255, 255, 0.06);
  border-bottom-color: #14b8a6;
}
.drawer-close {
  background: transparent;
  color: #94a3b8;
  border: none;
  font-size: 1rem;
  padding: 6px 10px;
  cursor: pointer;
}
.drawer-close:hover { color: #ffffff; }

.drawer-pane {
  display: none;
  flex: 1;
  min-height: 0;
  flex-direction: column;
}
.drawer-pane.active { display: flex; }

.engine-bar {
  padding: 10px 12px;
  background: #f8fafc;
  border-bottom: 1px solid #e2e8f0;
  font-size: 0.77rem;
}
.engine-row {
  display: flex;
  gap: 6px;
  align-items: center;
}
.engine-select {
  flex: 1;
  min-width: 0;
  padding: 5px 7px;
  border-radius: 6px;
  border: 1px solid #cbd5e1;
  background: #ffffff;
  font-size: 0.76rem;
  color: #0f172a;
}
.ollama-cfg {
  display: none;
  gap: 6px;
  margin-top: 6px;
}
.ollama-cfg.visible { display: flex; }
.ollama-cfg input {
  flex: 1;
  min-width: 0;
  padding: 4px 7px;
  border: 1px solid #cbd5e1;
  border-radius: 5px;
  font-size: 0.74rem;
}
.model-status-wrap { margin-top: 7px; }
.status-line {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  color: #475569;
  font-size: 0.73rem;
}
.status-dot {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #94a3b8;
  margin-right: 5px;
  vertical-align: middle;
}
.status-dot.loading { background: #f59e0b; }
.status-dot.ready { background: #10b981; }
.status-dot.error { background: #ef4444; }

.dl-progress {
  display: none;
  height: 5px;
  background: #e2e8f0;
  border-radius: 999px;
  overflow: hidden;
  margin-top: 5px;
}
.dl-progress.visible { display: block; }
.dl-progress-bar {
  height: 100%;
  width: 0%;
  background: linear-gradient(90deg, #0f766e, #0ea5e9);
  transition: width 0.15s ease;
}

.chat-messages {
  flex: 1;
  overflow-y: auto;
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 10px;
  background: #f8fafc;
}
.chat-msg {
  padding: 10px 12px;
  border-radius: 10px;
  font-size: 0.83rem;
  line-height: 1.62;
  max-width: 96%;
  word-break: break-word;
}
.chat-msg p { margin: 0 0 8px; text-align: left; }
.chat-msg p:last-child { margin-bottom: 0; }
.chat-msg.user {
  align-self: flex-end;
  background: #ecfdf5;
  border: 1px solid #a7f3d0;
  color: #064e3b;
}
.chat-msg.assistant {
  align-self: flex-start;
  background: #ffffff;
  border: 1px solid #e2e8f0;
  color: #1e293b;
  box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
}
.ai-thought {
  margin-bottom: 8px;
  padding: 6px 9px;
  background: #f1f5f9;
  border-radius: 6px;
  font-size: 0.76rem;
  color: #475569;
}
.ai-thought summary {
  cursor: pointer;
  font-weight: 600;
  color: #0f766e;
}
.chat-rag-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  margin-top: 8px;
  padding-top: 7px;
  border-top: 1px dashed #e2e8f0;
}
.rag-chip {
  display: inline-block;
  padding: 2px 7px;
  border-radius: 999px;
  background: #f0fdfa;
  border: 1px solid #99f6e4;
  color: #0f766e;
  font-size: 0.71rem;
  font-weight: 600;
  text-decoration: none;
  cursor: pointer;
}
.rag-chip:hover { background: #ccfbf1; }

.chat-msg-actions {
  margin-top: 7px;
  display: flex;
  justify-content: flex-end;
}
.chat-mini-btn {
  background: #f1f5f9;
  color: #334155;
  border: 1px solid #cbd5e1;
  border-radius: 5px;
  padding: 2px 7px;
  font-size: 0.71rem;
  font-weight: 600;
  cursor: pointer;
}
.chat-mini-btn:hover { background: #e2e8f0; }

.pin-banner {
  display: none;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 6px 10px;
  background: #f0fdfa;
  border-top: 1px solid #99f6e4;
  font-size: 0.74rem;
  color: #115e59;
}
.pin-banner.visible { display: flex; }
.pin-info {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-weight: 600;
}

.chat-composer {
  padding: 9px 11px calc(11px + env(safe-area-inset-bottom));
  background: #ffffff;
  border-top: 1px solid #e2e8f0;
}
.composer-opts {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  font-size: 0.72rem;
  color: #64748b;
  margin-bottom: 6px;
}
#activeSecIndicator {
  min-width: 0;
  flex: 1 1 auto;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.composer-opts label {
  white-space: nowrap;
  flex-shrink: 0;
}
.chat-input-row {
  display: flex;
  gap: 6px;
  align-items: flex-end;
}
.chat-textarea {
  flex: 1;
  min-height: 54px;
  max-height: 140px;
  padding: 7px 9px;
  border-radius: 7px;
  border: 1px solid #cbd5e1;
  font-family: inherit;
  font-size: 0.82rem;
  resize: vertical;
}
.chat-textarea:focus {
  outline: none;
  border-color: #0f766e;
}

.btn-sm {
  background: #0f766e;
  color: #ffffff;
  border: 1px solid #0d9488;
  border-radius: 6px;
  padding: 6px 11px;
  font-size: 0.76rem;
  font-weight: 700;
  cursor: pointer;
  white-space: nowrap;
}
.btn-sm:hover { background: #115e59; }
.btn-sm:disabled { opacity: 0.55; cursor: not-allowed; }
.btn-sm.outline {
  background: #ffffff;
  color: #334155;
  border-color: #cbd5e1;
}
.btn-sm.outline:hover { background: #f1f5f9; }
.btn-sm.danger {
  background: #dc2626;
  border-color: #b91c1c;
}
.btn-sm.primary-wide {
  width: 100%;
  padding: 8px 12px;
  font-size: 0.81rem;
}

.fb-header-box {
  padding: 10px 12px;
  background: #f8fafc;
  border-bottom: 1px solid #e2e8f0;
  font-size: 0.76rem;
  color: #475569;
}
.fb-list {
  flex: 1;
  overflow-y: auto;
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 9px;
  background: #f8fafc;
}
.fb-card {
  background: #ffffff;
  border: 1px solid #cbd5e1;
  border-radius: 8px;
  padding: 9px 10px;
  font-size: 0.78rem;
}
.fb-card-head {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 6px;
}
.fb-type-tag {
  background: #e0f2fe;
  color: #0369a1;
  border-radius: 4px;
  padding: 1px 6px;
  font-size: 0.69rem;
  font-weight: 700;
  white-space: nowrap;
}
.fb-sec-link {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: #0f766e;
  font-weight: 700;
  text-decoration: none;
  font-size: 0.76rem;
}
.fb-quote {
  background: #f1f5f9;
  color: #475569;
  padding: 5px 8px;
  border-radius: 5px;
  font-size: 0.73rem;
  margin-bottom: 6px;
  max-height: 62px;
  overflow-y: auto;
  white-space: pre-wrap;
}
.fb-comment-edit {
  width: 100%;
  min-height: 52px;
  padding: 6px 8px;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  font-family: inherit;
  font-size: 0.78rem;
  resize: vertical;
}

.fb-footer {
  padding: 10px 12px calc(12px + env(safe-area-inset-bottom));
  background: #ffffff;
  border-top: 1px solid #e2e8f0;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.fb-meta-inputs {
  display: flex;
  gap: 6px;
}
.fb-meta-inputs input {
  flex: 1;
  min-width: 0;
  padding: 5px 8px;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  font-size: 0.75rem;
}
.fb-remember-row {
  display: flex;
  align-items: center;
  gap: 5px;
  font-size: 0.72rem;
  color: #64748b;
}
.fb-turnstile-box {
  display: none;
  justify-content: center;
  margin: 2px 0;
}
.fb-turnstile-box.visible { display: flex; }
.fb-submit-row {
  display: flex;
  gap: 6px;
}
.fb-result-msg {
  font-size: 0.74rem;
  color: #0f766e;
  line-height: 1.45;
}
.fb-result-msg.err { color: #dc2626; }

.fb-modal-backdrop {
  position: fixed;
  inset: 0;
  z-index: 110;
  background: rgba(15, 23, 42, 0.62);
  display: none;
  align-items: center;
  justify-content: center;
  padding: 16px;
}
.fb-modal-backdrop.active { display: flex; }
.fb-modal {
  width: min(520px, 96vw);
  max-height: calc(100vh - 32px);
  max-height: calc(100dvh - 32px);
  overflow-y: auto;
  background: #ffffff;
  border-radius: 12px;
  padding: 18px 20px;
  box-shadow: 0 18px 48px rgba(15, 23, 42, 0.35);
  border: 1px solid #cbd5e1;
}
.fb-modal h4 {
  margin: 0 0 10px;
  color: #0f172a;
  font-size: 0.98rem;
}
.fb-modal-target {
  font-size: 0.77rem;
  color: #334155;
  background: #f1f5f9;
  padding: 7px 10px;
  border-radius: 7px;
  margin-bottom: 10px;
  max-height: 95px;
  overflow-y: auto;
}
.fb-modal textarea {
  width: 100%;
  min-height: 92px;
  padding: 8px 10px;
  border-radius: 8px;
  border: 1px solid #cbd5e1;
  font-family: inherit;
  font-size: 0.85rem;
  margin-bottom: 10px;
  resize: vertical;
}
.fb-modal-actions {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
}

.flash-highlight {
  animation: aobaFlash 1.8s ease;
}
@keyframes aobaFlash {
  0% { box-shadow: 0 0 0 4px rgba(20, 184, 166, 0.65); }
  100% { box-shadow: 0 0 0 0 rgba(20, 184, 166, 0); }
}

/* === Interactive Physics Animations (.aoba-sim) === */
.aoba-sim {
  margin: 26px 0;
  background: linear-gradient(180deg, #f8fafc 0%, #ffffff 100%);
  border: 1.5px solid #99f6e4;
  border-radius: 12px;
  box-shadow: 0 4px 18px rgba(15, 118, 110, 0.08);
  overflow: hidden;
}
.aoba-sim-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 10px 14px;
  background: linear-gradient(90deg, #0f172a 0%, #134e4a 100%);
  color: #f8fafc;
}
.aoba-sim-title-wrap {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  min-width: 0;
}
.aoba-sim-badge {
  display: inline-flex;
  align-items: center;
  padding: 2px 9px;
  border-radius: 999px;
  background: rgba(20, 184, 166, 0.25);
  border: 1px solid #2dd4bf;
  color: #5eead4;
  font-size: 0.73rem;
  font-weight: 800;
  white-space: nowrap;
}
.aoba-sim-title {
  font-size: 0.88rem;
  font-weight: 700;
  color: #ffffff;
  line-height: 1.38;
}
.aoba-sim-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  align-items: center;
}
.sim-btn {
  background: rgba(255, 255, 255, 0.10);
  color: #f8fafc;
  border: 1px solid rgba(148, 163, 184, 0.42);
  border-radius: 6px;
  padding: 4px 9px;
  font-size: 0.73rem;
  font-weight: 700;
  cursor: pointer;
  white-space: nowrap;
  transition: background 0.15s, border-color 0.15s;
}
.sim-btn:hover { background: rgba(255, 255, 255, 0.22); }
.sim-btn.primary { background: #0f766e; border-color: #2dd4bf; }
.sim-btn.primary:hover { background: #0d9488; }
.sim-btn.accent { background: #7c3aed; border-color: #c4b5fd; }
.sim-btn.accent:hover { background: #6d28d9; }
.sim-btn.tutor { background: #0369a1; border-color: #7dd3fc; }
.sim-btn.tutor:hover { background: #0284c7; }
.aoba-sim-presets {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  padding: 8px 14px;
  background: #f0fdfa;
  border-bottom: 1px solid #ccfbf1;
  font-size: 0.75rem;
}
.preset-prefix {
  font-weight: 700;
  color: #115e59;
  margin-right: 2px;
}
.sim-preset-chip {
  background: #ffffff;
  color: #0f766e;
  border: 1px solid #5eead4;
  border-radius: 999px;
  padding: 3px 10px;
  font-size: 0.73rem;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.15s;
}
.sim-preset-chip:hover {
  background: #0f766e;
  color: #ffffff;
  border-color: #0f766e;
}
.aoba-sim-canvas-wrap {
  padding: 10px 12px 6px;
  background: #f8fafc;
  text-align: center;
}
.aoba-sim-canvas {
  width: 100%;
  max-width: 880px;
  height: auto;
  aspect-ratio: 880 / 404;
  display: block;
  margin: 0 auto;
  border-radius: 8px;
  background: #f8fafc;
  touch-action: pan-y pinch-zoom;
}
.aoba-sim-canvas.interactive-pointer {
  touch-action: none;
  cursor: crosshair;
}
.aoba-sim-controls {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
  gap: 8px 14px;
  padding: 9px 14px 10px;
  background: #ffffff;
  border-top: 1px solid #e2e8f0;
}
.sim-ctrl-item {
  display: flex;
  flex-direction: column;
  gap: 3px;
  font-size: 0.76rem;
  color: #334155;
  cursor: pointer;
}
.sim-ctrl-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  font-weight: 600;
}
.sim-ctrl-val {
  font-family: var(--mono);
  color: #0f766e;
  font-weight: 700;
  font-size: 0.75rem;
}
.sim-ctrl-item input[type="range"] {
  width: 100%;
  accent-color: #0f766e;
  cursor: pointer;
  margin: 0;
}
.aoba-sim-readout {
  padding: 7px 14px 9px;
  background: #f1f5f9;
  border-top: 1px solid #e2e8f0;
  font-family: "IBM Plex Mono", "IBM Plex Sans JP", ui-monospace, SFMono-Regular, Menlo, Consolas, sans-serif;
  font-size: 0.76rem;
  font-weight: 600;
  color: #0f172a;
  line-height: 1.45;
}
.sim-fallback {
  margin: 0;
  padding: 14px 16px;
  font-size: 0.85rem;
  color: #475569;
}

@media print {
  .assist-drawer, .sel-popover, .inline-widget-bar, .fb-modal-backdrop, .chapter-pager, .no-print {
    display: none !important;
  }
  .aoba-sim {
    break-inside: avoid;
    border-color: #cbd5e1;
    box-shadow: none;
  }
}

/* === Per-Chapter Pagination & Active Sidebar Highlight === */
.btn-tool.mode-btn.active {
  background: #0f766e;
  border-color: #2dd4bf;
  color: #ffffff;
}
.toc-ch.active-ch > summary {
  background: rgba(20, 184, 166, 0.16);
  color: #5eead4;
}
.toc-sub-link.active-sub {
  color: #5eead4;
  background: rgba(20, 184, 166, 0.14);
  font-weight: 700;
}
.chapter-pager {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin: 18px 0 26px;
  padding: 11px 14px;
  background: linear-gradient(90deg, #f0fdfa 0%, #f8fafc 50%, #f0fdfa 100%);
  border: 1px solid #99f6e4;
  border-radius: 10px;
}
#chapterPager-bottom {
  margin: 42px 0 8px;
}
.chapter-pager-status {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  min-width: 0;
  gap: 2px;
}
.chapter-pager-badge {
  font-size: 0.72rem;
  font-weight: 700;
  color: #0f766e;
  letter-spacing: 0.02em;
}
.chapter-pager-title {
  font-size: 0.86rem;
  color: #0f172a;
  max-width: 440px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.chapter-pager-btn {
  background: #ffffff;
  color: #0f766e;
  border: 1px solid #5eead4;
  border-radius: 8px;
  padding: 7px 13px;
  font-size: 0.78rem;
  font-weight: 700;
  cursor: pointer;
  white-space: nowrap;
  max-width: 220px;
  overflow: hidden;
  text-overflow: ellipsis;
  transition: background 0.15s, color 0.15s, border-color 0.15s;
}
.chapter-pager-btn:hover:not(:disabled) {
  background: #0f766e;
  color: #ffffff;
  border-color: #0f766e;
}
.chapter-pager-btn:disabled {
  opacity: 0.42;
  cursor: not-allowed;
}
@media (max-width: 680px) {
  .chapter-pager {
    flex-wrap: wrap;
    justify-content: center;
  }
  .chapter-pager-status {
    order: -1;
    width: 100%;
    margin-bottom: 4px;
  }
  .chapter-pager-title {
    white-space: normal;
    max-width: 100%;
  }
  .chapter-pager-btn {
    flex: 1;
    max-width: none;
    min-height: 40px;
  }
}

/* === Right-Hand Sidebar: Cited References Tab & Zero-Warp Highlights === */
.btn-tool.ref-btn {
  background: #1e293b;
  border-color: #38bdf8;
  color: #f8fafc;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.btn-tool.ref-btn:hover {
  background: #0f766e;
  border-color: #5eead4;
}
.fb-count-badge.ref-badge {
  background: #0ea5e9;
  color: #ffffff;
}
.paper a.cite-link.active-cite {
  background: #fef08a;
  color: #0f172a;
  border-radius: 4px;
  padding: 1px 4px;
  box-shadow: 0 0 0 2px #eab308;
  font-weight: 700;
}
.refs-header-box {
  padding: 10px 12px;
  background: #f8fafc;
  border-bottom: 1px solid #e2e8f0;
  display: flex;
  flex-direction: column;
  gap: 7px;
}
.refs-tip-row {
  font-size: 0.74rem;
  color: #475569;
  line-height: 1.4;
}
.refs-search-row {
  display: flex;
  align-items: center;
  gap: 8px;
}
.refs-search-input {
  flex: 1;
  padding: 6px 10px;
  font-size: 0.80rem;
  border: 1px solid #cbd5e1;
  border-radius: 7px;
  background: #ffffff;
  color: #0f172a;
}
.refs-search-input:focus {
  outline: none;
  border-color: #0f766e;
  box-shadow: 0 0 0 2px rgba(15, 118, 110, 0.14);
}
.refs-count-label {
  font-size: 0.74rem;
  font-weight: 700;
  color: #0f766e;
  white-space: nowrap;
}
.ref-spotlight {
  margin: 10px 12px 4px;
  padding: 10px 12px;
  background: linear-gradient(135deg, #f0fdfa 0%, #eff6ff 100%);
  border: 1.5px solid #14b8a6;
  border-radius: 10px;
  box-shadow: 0 4px 12px rgba(15, 118, 110, 0.10);
}
.ref-spotlight-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  margin-bottom: 6px;
}
.ref-spotlight-badge {
  font-size: 0.74rem;
  font-weight: 800;
  color: #0f766e;
}
.ref-spotlight-actions {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.ref-spotlight-body {
  font-size: 0.80rem;
  line-height: 1.55;
  color: #0f172a;
  max-height: 155px;
  overflow-y: auto;
  word-break: break-word;
}
.ref-spotlight-body a.doi-link,
.refs-scroll-list a.doi-link {
  display: inline-block;
  margin-left: 4px;
  padding: 1px 6px;
  border-radius: 5px;
  background: #e0f2fe;
  color: #0369a1;
  font-size: 0.73rem;
  font-weight: 600;
  text-decoration: none;
}
.ref-spotlight-body a.doi-link:hover,
.refs-scroll-list a.doi-link:hover {
  background: #bae6fd;
  text-decoration: underline;
}
.refs-scroll-list {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 8px 12px 24px;
  font-size: 0.79rem;
  line-height: 1.55;
  color: #1e293b;
}
.refs-scroll-list ul,
.refs-scroll-list ol {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.refs-scroll-list li.ref-item {
  padding: 8px 10px;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  background: #ffffff;
  cursor: pointer;
  transition: border-color 0.15s, background 0.15s;
  word-break: break-word;
}
.refs-scroll-list li.ref-item:hover {
  border-color: #94a3b8;
  background: #f8fafc;
}
.refs-scroll-list li.ref-item.active-ref {
  border-color: #0f766e;
  background: #f0fdfa;
  box-shadow: 0 0 0 1.5px rgba(20, 184, 166, 0.35);
}

/* === 3-Tier Constant & Parameter Classification Badges + Toggleable Equation Ink === */
.const-badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 1px 8px;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 700;
  line-height: 1.45;
  white-space: nowrap;
  vertical-align: 1px;
}
.const-badge::before {
  content: "";
  display: inline-block;
  width: 6.5px;
  height: 6.5px;
  border-radius: 50%;
}
.const-badge.univ {
  background: #eff6ff;
  color: #1e40af;
  border: 1px solid #bfdbfe;
}
.const-badge.univ::before { background: #1d4ed8; }
.const-badge.earth {
  background: #ecfdf5;
  color: #065f46;
  border: 1px solid #a7f3d0;
}
.const-badge.earth::before { background: #047857; }
.const-badge.param {
  background: #fffbeb;
  color: #9a3412;
  border: 1px solid #fde68a;
}
.const-badge.param::before { background: #b45309; }

.btn-tool.const-toggle-btn.active {
  background: #1e293b;
  border-color: #93c5fd;
  color: #f8fafc;
}
.const-legend-bar {
  display: none;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin: 0 0 22px;
  padding: 8px 14px;
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 9px;
  font-size: 0.78rem;
  color: #334155;
}
body.const-color-mode .const-legend-bar {
  display: flex;
}
.const-legend-label {
  font-weight: 700;
  color: #0f172a;
}
.const-legend-hint {
  color: #64748b;
  font-size: 0.74rem;
}
.const-legend-off {
  margin-left: auto;
  background: transparent;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  padding: 2px 8px;
  font-size: 0.73rem;
  color: #475569;
  cursor: pointer;
}
.const-legend-off:hover {
  background: #e2e8f0;
  color: #0f172a;
}

body.const-color-mode .katex .k-const-univ,
body.const-color-mode .katex .k-const-univ * {
  color: #1e40af;
}
body.const-color-mode .katex .k-const-earth,
body.const-color-mode .katex .k-const-earth * {
  color: #047857;
}
body.const-color-mode .katex .k-const-param,
body.const-color-mode .katex .k-const-param * {
  color: #b45309;
}
body.const-color-mode .katex .k-const-univ,
body.const-color-mode .katex .k-const-earth,
body.const-color-mode .katex .k-const-param {
  cursor: help;
  border-radius: 2px;
  transition: background-color 0.12s ease;
}
body.const-color-mode .katex .k-const-univ:hover {
  background-color: rgba(30, 64, 175, 0.09);
}
body.const-color-mode .katex .k-const-earth:hover {
  background-color: rgba(4, 120, 87, 0.09);
}
body.const-color-mode .katex .k-const-param:hover {
  background-color: rgba(180, 83, 9, 0.10);
}
"""


GEMMA_WORKER_TEMPLATE_JS = r"""
const TFJS_URL = __TFJS_URL_JSON__;
const TFJS_EXPECTED_SHA384 = __TFJS_SHA384_JSON__;

let tf = null;
let retainedTfjsBlobUrl = null;
let engineKind = null;
let processor = null;
let tokenizer = null;
let model = null;
let stopCriteria = null;
let opfsDirPromise = null;

function getOpfsCacheDir() {
  if (opfsDirPromise) return opfsDirPromise;
  opfsDirPromise = (async () => {
    if (!self.navigator || !self.navigator.storage || typeof self.navigator.storage.getDirectory !== "function") {
      return null;
    }
    const root = await self.navigator.storage.getDirectory();
    return await root.getDirectoryHandle("aoba-gemma-opfs-v1", { create: true });
  })().catch(() => null);
  return opfsDirPromise;
}

function safeCacheKey(rawKey) {
  const s = String(rawKey || "");
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  const tail = s.split("/").slice(-3).join("__").replace(/[^A-Za-z0-9_.-]/g, "_").slice(-96);
  return "f_" + (h >>> 0).toString(16) + "_" + tail;
}

function createOpfsCustomCache() {
  return {
    async match(request) {
      try {
        const dir = await getOpfsCacheDir();
        if (!dir) return undefined;
        const key = typeof request === "string" ? request : (request && request.url ? request.url : String(request));
        const fh = await dir.getFileHandle(safeCacheKey(key), { create: false });
        const file = await fh.getFile();
        if (!file || file.size === 0) return undefined;
        return new Response(file, { status: 200 });
      } catch {
        return undefined;
      }
    },
    async put(request, response) {
      try {
        const dir = await getOpfsCacheDir();
        if (!dir || !response || !response.ok) return;
        const cl = Number(response.headers && response.headers.get("content-length")) || 0;
        if (cl > 64 * 1024 * 1024) return;
        const key = typeof request === "string" ? request : (request && request.url ? request.url : String(request));
        const buf = await response.clone().arrayBuffer();
        if (buf.byteLength > 64 * 1024 * 1024) return;
        const fh = await dir.getFileHandle(safeCacheKey(key), { create: true });
        if (typeof fh.createSyncAccessHandle === "function") {
          const sh = await fh.createSyncAccessHandle();
          try {
            sh.truncate(0);
            sh.write(new Uint8Array(buf), { at: 0 });
            sh.flush();
          } finally {
            sh.close();
          }
        } else if (typeof fh.createWritable === "function") {
          const w = await fh.createWritable();
          await w.write(buf);
          await w.close();
        }
      } catch {}
    },
  };
}

function resolveWasmDistPrefix(onnxEnv) {
  const wp = onnxEnv && onnxEnv.wasm && onnxEnv.wasm.wasmPaths;
  if (typeof wp === "string" && wp.length > 0 && !wp.startsWith("blob:")) {
    return wp.endsWith("/") ? wp : (wp + "/");
  }
  if (wp && typeof wp === "object" && typeof wp.mjs === "string" && !wp.mjs.startsWith("blob:")) {
    const idx = wp.mjs.lastIndexOf("/");
    if (idx > 0) return wp.mjs.slice(0, idx + 1);
  }
  if (typeof TFJS_URL === "string" && !TFJS_URL.startsWith(".") && !TFJS_URL.startsWith("/")) {
    const clean = TFJS_URL.replace(/\/+$/, "");
    return clean.endsWith("/dist") ? (clean + "/") : (clean + "/dist/");
  }
  return "";
}

function configureWebGpuEnv(tfMod) {
  if (!tfMod || !tfMod.env) return;
  tfMod.env.useWasmCache = false;
  tfMod.env.allowLocalModels = false;
  if (self.navigator && self.navigator.storage && typeof self.navigator.storage.getDirectory === "function") {
    tfMod.env.useBrowserCache = false;
    tfMod.env.useCustomCache = true;
    tfMod.env.customCache = createOpfsCustomCache();
  }
  const onnxEnv = tfMod.env.backends && tfMod.env.backends.onnx;
  if (onnxEnv && onnxEnv.wasm) {
    onnxEnv.wasm.proxy = false;
    onnxEnv.wasm.numThreads = 1;
    const distPrefix = resolveWasmDistPrefix(onnxEnv);
    const wp = onnxEnv.wasm.wasmPaths;
    if (distPrefix && typeof WebAssembly === "object" && "Suspending" in WebAssembly) {
      onnxEnv.wasm.wasmPaths = {
        mjs: distPrefix + "ort-wasm-simd-threaded.jspi.mjs",
        wasm: distPrefix + "ort-wasm-simd-threaded.jspi.wasm",
      };
    } else if (
      distPrefix &&
      ((typeof wp === "string" && wp.startsWith("blob:")) ||
        (wp && typeof wp === "object" && typeof wp.mjs === "string" && wp.mjs.startsWith("blob:")))
    ) {
      onnxEnv.wasm.wasmPaths = distPrefix;
    }
  }
}

function buildRemoteModelFileUrl(tfMod, mid, relFile) {
  const host = String((tfMod && tfMod.env && tfMod.env.remoteHost) || "").replace(/\/+$/, "");
  if (!host) throw new Error("remoteHost unavailable");
  const tmpl = String((tfMod && tfMod.env && tfMod.env.remotePathTemplate) || "{model}/resolve/{revision}/");
  const pathPart = tmpl
    .replace(/\{model\}/g, mid)
    .replace(/\{revision\}/g, "main")
    .replace(/^\/+|\/+$/g, "");
  return host + "/" + pathPart + "/" + relFile.replace(/^\/+/, "");
}

async function prepareOpfsLazyExternalData(tfMod, mid, dataFileName) {
  const dir = await getOpfsCacheDir();
  if (!dir) return null;
  const relPath = "onnx/" + dataFileName;
  const url = buildRemoteModelFileUrl(tfMod, mid, relPath);
  const opfsName = safeCacheKey(mid + "__" + relPath);
  const metaName = opfsName + ".meta";

  let expectedBytes = 0;
  try {
    const mfh = await dir.getFileHandle(metaName, { create: false });
    const mf = await mfh.getFile();
    const mObj = JSON.parse(await mf.text());
    if (mObj && Number(mObj.size) > 1024 * 1024) expectedBytes = Number(mObj.size);
  } catch {}

  const fh = await dir.getFileHandle(opfsName, { create: true });
  if (typeof fh.createSyncAccessHandle !== "function") return null;
  const syncHandle = await fh.createSyncAccessHandle();

  try {
    let curSize = syncHandle.getSize();
    if (!expectedBytes || curSize !== expectedBytes) {
      self.postMessage({ type: "status", text: dataFileName + " をダウンロード中..." });
      const resp = await fetch(url);
      if (!resp.ok || !resp.body) {
        throw new Error(dataFileName + " download failed: HTTP " + resp.status);
      }
      const total = Number(resp.headers.get("content-length")) || 0;
      syncHandle.truncate(0);
      const reader = resp.body.getReader();
      let written = 0;
      let lastPct = -1;
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        if (value && value.byteLength > 0) {
          syncHandle.write(value, { at: written });
          written += value.byteLength;
          if (total > 0) {
            const pct = Math.min(99, Math.floor((written * 100) / total));
            if (pct !== lastPct) {
              lastPct = pct;
              self.postMessage({ type: "progress", file: dataFileName, progress: pct });
            }
          }
        }
      }
      if (total > 0 && written !== total) {
        throw new Error(dataFileName + " incomplete stream (" + written + "/" + total + ")");
      }
      syncHandle.flush();
      curSize = written;

      const mfh = await dir.getFileHandle(metaName, { create: true });
      const msh = await mfh.createSyncAccessHandle();
      try {
        const mBytes = new TextEncoder().encode(JSON.stringify({ size: written }));
        msh.truncate(0);
        msh.write(mBytes, { at: 0 });
        msh.flush();
      } finally {
        msh.close();
      }
      self.postMessage({ type: "progress", file: dataFileName, progress: 100 });
    } else {
      self.postMessage({ type: "status", text: dataFileName + " を読み込み中..." });
    }

    const totalSize = curSize;
    let scratchBuf = new ArrayBuffer(0);
    let closed = false;
    const standIn = new Uint8Array(0);
    Object.defineProperty(standIn, "byteLength", { get: () => totalSize });
    Object.defineProperty(standIn, "length", { get: () => totalSize });
    standIn.subarray = function(begin, end) {
      if (closed) throw new Error("OPFS handle already closed");
      const s = begin === undefined ? 0 : (begin < 0 ? Math.max(totalSize + begin, 0) : Math.min(begin, totalSize));
      const e = end === undefined ? totalSize : (end < 0 ? Math.max(totalSize + end, 0) : Math.min(end, totalSize));
      const len = Math.max(0, e - s);
      if (len === 0) return new Uint8Array(0);
      if (scratchBuf.byteLength < len) {
        scratchBuf = new ArrayBuffer(Math.max(len, 8 * 1024 * 1024));
      }
      const view = new Uint8Array(scratchBuf, 0, len);
      const nRead = syncHandle.read(view, { at: s });
      if (nRead !== len) {
        throw new Error("OPFS short read (" + nRead + "/" + len + ") at offset " + s);
      }
      return view;
    };

    return {
      standIn,
      cleanup() {
        if (!closed) {
          closed = true;
          scratchBuf = new ArrayBuffer(0);
          try { syncHandle.close(); } catch {}
        }
      },
    };
  } catch (err) {
    try { syncHandle.close(); } catch {}
    throw err;
  }
}

async function verifyAndLoadTfjs() {
  if (TFJS_EXPECTED_SHA384) {
    const resp = await fetch(TFJS_URL);
    if (!resp.ok) throw new Error("Transformers.js 取得失敗: HTTP " + resp.status);
    const buf = await resp.arrayBuffer();
    const hashBuf = await crypto.subtle.digest("SHA-384", buf);
    const bytes = new Uint8Array(hashBuf);
    let bin = "";
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    const actualSri = "sha384-" + btoa(bin);
    if (actualSri !== TFJS_EXPECTED_SHA384) {
      throw new Error("Transformers.js の SHA-384 整合性検証に失敗しました。");
    }
    if (!retainedTfjsBlobUrl) {
      retainedTfjsBlobUrl = URL.createObjectURL(new Blob([buf], { type: "application/javascript" }));
    }
    return await import(retainedTfjsBlobUrl);
  }
  return await import(TFJS_URL);
}

function reportProgress(info) {
  if (!info) return;
  if (info.status === "progress") {
    const fname = (info.file || "").split("/").pop();
    self.postMessage({ type: "progress", file: fname, progress: info.progress || 0 });
  } else if (info.status === "initiate" || info.status === "download") {
    const fname = (info.file || "").split("/").pop();
    self.postMessage({ type: "status", text: fname ? (fname + " を取得中...") : "モデルを準備中..." });
  }
}

async function loadGemma3CausalModel(mid, humanLabel) {
  self.postMessage({ type: "status", text: humanLabel + " トークナイザを初期化中..." });
  tokenizer = await tf.AutoTokenizer.from_pretrained(mid, { progress_callback: reportProgress });

  let opfsExt = null;
  try {
    opfsExt = await prepareOpfsLazyExternalData(tf, mid, "model_q4f16.onnx_data");
  } catch (e) {
    opfsExt = null;
  }

  if (opfsExt) {
    try {
      self.postMessage({ type: "status", text: humanLabel + " を初期化中..." });
      return await tf.AutoModelForCausalLM.from_pretrained(mid, {
        dtype: "q4f16",
        device: "webgpu",
        use_external_data_format: 0,
        session_options: {
          externalData: [{ path: "model_q4f16.onnx_data", data: opfsExt.standIn }],
        },
        progress_callback: reportProgress,
      });
    } finally {
      opfsExt.cleanup();
    }
  }

  self.postMessage({ type: "status", text: humanLabel + " をロード中..." });
  return await tf.AutoModelForCausalLM.from_pretrained(mid, {
    dtype: "q4f16",
    device: "webgpu",
    progress_callback: reportProgress,
  });
}

async function loadEngine(engineKey) {
  if (model && engineKind === engineKey) {
    self.postMessage({ type: "ready", engineKey });
    return;
  }
  if (!tf) {
    self.postMessage({ type: "status", text: "推論ランタイムを読み込み中..." });
    tf = await verifyAndLoadTfjs();
    configureWebGpuEnv(tf);
  }
  if (tf.InterruptableStoppingCriteria) {
    stopCriteria = new tf.InterruptableStoppingCriteria();
  }
  if (model && typeof model.dispose === "function") {
    try { await model.dispose(); } catch {}
  }
  model = null;
  processor = null;
  tokenizer = null;

  if (engineKey === "gemma4-e2b") {
    const mid = "onnx-community/gemma-4-E2B-it-ONNX";
    self.postMessage({ type: "status", text: "Gemma 4 E2B プロセッサを初期化中..." });
    processor = await tf.AutoProcessor.from_pretrained(mid, { progress_callback: reportProgress });
    self.postMessage({ type: "status", text: "Gemma 4 E2B (q4f16 WebGPU) をロード中..." });
    model = await tf.Gemma4ForConditionalGeneration.from_pretrained(mid, {
      dtype: "q4f16",
      device: "webgpu",
      progress_callback: reportProgress,
    });
  } else if (engineKey === "gemma3-270m") {
    model = await loadGemma3CausalModel("onnx-community/gemma-3-270m-it-ONNX", "Gemma 3 270M");
  } else {
    model = await loadGemma3CausalModel("onnx-community/gemma-3-1b-it-ONNX-GQA", "Gemma 3 1B");
  }
  engineKind = engineKey;
  self.postMessage({ type: "ready", engineKey });
}

async function runGenerate(payload) {
  const { engineKey, messages, imageDataUrl, enableThinking, maxNewTokens } = payload;
  await loadEngine(engineKey);
  if (stopCriteria) stopCriteria.reset();

  let fullText = "";
  const tok = processor ? processor.tokenizer : tokenizer;
  const streamer = new tf.TextStreamer(tok, {
    skip_prompt: true,
    skip_special_tokens: false,
    callback_function: (chunk) => {
      fullText += chunk;
      self.postMessage({ type: "token", chunk, fullText });
    },
  });

  let inputs;
  if (engineKind === "gemma4-e2b") {
    let imgObj = null;
    const formattedMsgs = messages.map((m, idx) => {
      if (idx === messages.length - 1 && m.role === "user" && imageDataUrl) {
        return { role: "user", content: [{ type: "image" }, { type: "text", text: m.content }] };
      }
      return { role: m.role, content: m.content };
    });
    if (imageDataUrl && tf.load_image) {
      imgObj = await tf.load_image(imageDataUrl);
    }
    const prompt = processor.apply_chat_template(formattedMsgs, {
      enable_thinking: Boolean(enableThinking),
      add_generation_prompt: true,
    });
    inputs = imgObj
      ? await processor(prompt, imgObj, null, { add_special_tokens: false })
      : await processor(prompt, null, null, { add_special_tokens: false });
  } else {
    inputs = tokenizer.apply_chat_template(messages, {
      add_generation_prompt: true,
      return_dict: true,
    });
  }

  const genOpts = {
    ...inputs,
    max_new_tokens: maxNewTokens || 640,
    do_sample: false,
    streamer,
  };
  if (stopCriteria) genOpts.stopping_criteria = [stopCriteria];

  await model.generate(genOpts);
  self.postMessage({ type: "done", fullText });
}

self.onmessage = async (ev) => {
  const msg = ev.data || {};
  try {
    if (msg.type === "init") {
      await loadEngine(msg.engineKey);
    } else if (msg.type === "generate") {
      await runGenerate(msg);
    } else if (msg.type === "stop") {
      if (stopCriteria) stopCriteria.interrupt();
    }
  } catch (err) {
    self.postMessage({ type: "error", message: err && err.message ? err.message : String(err) });
  }
};
"""


ASSISTANT_WIDGET_HTML = r"""
<!-- Floating Text Selection Action Bar -->
<div class="sel-popover no-print" id="selPopover">
  <button type="button" class="primary" id="btnSelAsk">🤖 Gemmaに質問</button>
  <button type="button" id="btnSelFeedback">📝 改善要望メモ</button>
</div>

<!-- Quick Improvement Request Modal -->
<div class="fb-modal-backdrop no-print" id="fbModalBackdrop">
  <div class="fb-modal" role="dialog" aria-modal="true" aria-labelledby="fbModalTitle">
    <h4 id="fbModalTitle">📝 記述・数式・図版の改善要望メモを追加</h4>
    <div class="fb-modal-target" id="fbModalTargetInfo"></div>
    <textarea id="fbModalComment" maxlength="2500" placeholder="気になった点・誤植・分かりにくい表現・追加してほしい図解や説明などを自由にお書きください（後でトレイからまとめて送信できます）"></textarea>
    <div class="fb-modal-actions">
      <button type="button" class="btn-sm outline" id="btnCancelFbModal">キャンセル</button>
      <button type="button" class="btn-sm" id="btnConfirmFbModal">要望トレイに追加</button>
    </div>
  </div>
</div>

<!-- Right-hand Intelligent Tutor, Cited References & Feedback Drawer -->
<aside class="assist-drawer no-print" id="assistDrawer" aria-label="質問チャット・引用文献・改善要望トレイ">
  <div class="drawer-tabs">
    <button type="button" class="drawer-tab active" id="tabBtnChat">🤖 AI 質問</button>
    <button type="button" class="drawer-tab" id="tabBtnRefs">📚 引用文献 (__REF_COUNT__)</button>
    <button type="button" class="drawer-tab" id="tabBtnFb">📝 改善要望 (<span id="tabFbCount">0</span>)</button>
    <button type="button" class="drawer-close" id="btnCloseDrawer" title="閉じる">✕</button>
  </div>

  <!-- PANE 1: Local Gemma WebGPU Tutor -->
  <div class="drawer-pane active" id="paneChat">
    <div class="engine-bar">
      <div class="engine-row">
        <select id="gemmaEngineSelect" class="engine-select">
          <option value="gemma4-e2b">Gemma 4 E2B（標準・図の視覚入力対応）</option>
          <option value="gemma3-1b">Gemma 3 1B（軽量）</option>
          <option value="gemma3-270m">Gemma 3 270M（超軽量）</option>
          <option value="ollama">Ollama（ローカル接続）</option>
        </select>
        <button type="button" class="btn-sm" id="btnLoadModel">AI起動</button>
      </div>
      <div class="ollama-cfg" id="ollamaCfgRow">
        <input type="text" id="ollamaUrlInput" value="localhost:11434" placeholder="localhost:11434">
        <input type="text" id="ollamaModelInput" value="gemma4:e4b" placeholder="モデル名 (例: gemma4:e4b)">
      </div>
      <div class="model-status-wrap">
        <div class="status-line">
          <span><span class="status-dot" id="modelStatusDot"></span><span id="modelStatusText">未起動</span></span>
          <button type="button" class="chat-mini-btn" id="btnClearChat" title="会話をリセット">履歴クリア</button>
        </div>
        <div class="dl-progress" id="dlProgressWrap"><div class="dl-progress-bar" id="dlProgressBar"></div></div>
      </div>
    </div>

    <div class="chat-messages" id="chatMessages">
      <div class="chat-msg assistant">
        <p>本文・数式・図・アニメーションの疑問点や、AOBA の支配方程式・実装コードについて質問できます。本文の範囲選択や、各式・図・アニメーション・引用文献の「質問」ボタンからも対象を指定できます。</p>
      </div>
    </div>

    <div class="pin-banner" id="chatPinBanner">
      <div class="pin-info" id="chatPinText"></div>
      <label id="chatVisionToggleWrap" style="display:none;align-items:center;gap:3px;white-space:nowrap;cursor:pointer;">
        <input type="checkbox" id="chatVisionCheck" checked> 図を視覚入力
      </label>
      <button type="button" class="chat-mini-btn" id="btnClearPin">解除</button>
    </div>

    <div class="chat-composer">
      <div class="composer-opts">
        <span id="activeSecIndicator">📖 閲覧中: 序章</span>
        <label style="display:inline-flex;align-items:center;gap:4px;cursor:pointer;" title="ステップバイステップ思考モード">
          <input type="checkbox" id="gemmaThinkToggle"> 思考モード
        </label>
      </div>
      <div class="chat-input-row">
        <textarea id="chatInput" class="chat-textarea" maxlength="2000" placeholder="質問を入力（例: 式 (8.3) の各項の意味は？ / C格子で圧力振動が起きない理由は？）"></textarea>
        <div style="display:flex;flex-direction:column;gap:5px;">
          <button type="button" class="btn-sm" id="btnSendChat">送信</button>
          <button type="button" class="btn-sm danger" id="btnStopChat" style="display:none;">停止</button>
        </div>
      </div>
    </div>
  </div>

  <!-- PANE 2: Cited References Sidebar (Zero-Warp) -->
  <div class="drawer-pane" id="paneRefs">
    <div class="refs-header-box">
      <div class="refs-tip-row">
        本文中の引用リンクをクリックすると、読んでいた位置を保ったまま該当文献をここに表示します。
      </div>
      <div class="refs-search-row">
        <input type="search" id="refSearchInput" class="refs-search-input" placeholder="著者名・年号・キーワード・DOI で絞り込み...">
        <span class="refs-count-label" id="refFilterCount">全 __REF_COUNT__ 件</span>
      </div>
    </div>

    <div class="ref-spotlight" id="refSpotlight" hidden>
      <div class="ref-spotlight-head">
        <span class="ref-spotlight-badge">📌 選択中の引用文献</span>
        <div class="ref-spotlight-actions">
          <button type="button" class="chat-mini-btn" id="btnAskSelectedRef">🤖 Gemmaに質問</button>
          <button type="button" class="chat-mini-btn" id="btnCloseSpotlight">閉じる</button>
        </div>
      </div>
      <div class="ref-spotlight-body" id="refSpotlightBody"></div>
    </div>

    <div class="refs-scroll-list" id="refsListScroll">
      __REFS_SIDEBAR_HTML__
    </div>
  </div>

  <!-- PANE 3: Improvement Request Cart -> GitHub Issues -->
  <div class="drawer-pane" id="paneFeedback">
    <div class="fb-header-box">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
        <span>読み進めながら気になった箇所を溜めておき、最後にまとめて GitHub Issue として送信できます。</span>
        <button type="button" class="btn-sm outline" id="btnNewManualFb">＋ 新規追加</button>
      </div>
    </div>

    <div class="fb-list" id="fbCartList"></div>

    <div class="fb-footer">
      <input type="text" id="fbHoneypot" style="display:none" tabindex="-1" autocomplete="off">
      <div class="fb-meta-inputs">
        <input type="text" id="fbReporterInput" maxlength="100" placeholder="お名前 / GitHub ID（任意）">
        <input type="text" id="fbSummaryInput" maxlength="300" placeholder="全体の補足・まとめタイトル（任意）">
      </div>
      <label class="fb-remember-row">
        <input type="checkbox" id="fbRememberReporter"> 名前をこのブラウザに記憶する（共用PCではオフ推奨）
      </label>
      <div class="fb-turnstile-box" id="fbTurnstileBox"></div>
      <div class="fb-submit-row">
        <button type="button" class="btn-sm primary-wide" id="btnSubmitGithub">🐙 GitHub Issue として一括送信</button>
      </div>
      <div class="fb-submit-row">
        <button type="button" class="btn-sm outline" style="flex:1" id="btnCopyFbMd">📋 Markdownをコピー</button>
        <button type="button" class="btn-sm outline" style="flex:1" id="btnDownloadFbJson">💾 JSON保存</button>
        <button type="button" class="btn-sm outline" id="btnClearAllFb">全削除</button>
      </div>
      <div class="fb-result-msg" id="fbResultMsg"></div>
    </div>
  </div>
</aside>
"""


APP_JS_TEMPLATE = r"""
(function() {
  "use strict";

  const GITHUB_REPO = __GITHUB_REPO_JSON__;
  const KATEX_JS_URL = __KATEX_JS_URL_JSON__;
  const RAG_JSON_URL = __RAG_JSON_URL_JSON__;
  const FORMULATION_RAG_URL = __FORMULATION_RAG_URL_JSON__;
  const CODE_INDEX_URL = __CODE_INDEX_URL_JSON__;
  const CODE_SHARD_DIR = __CODE_SHARD_DIR_JSON__;
  const CHAPTER_MANIFEST = __CHAPTER_MANIFEST_JSON__;
  const IS_STANDALONE = __IS_STANDALONE_JSON__;
  const WORKER_SCRIPT_URL = __WORKER_SCRIPT_URL_JSON__;
  const TFJS_URL = __TFJS_URL_JSON__;
  const TFJS_EXPECTED_SHA384 = __TFJS_SHA384_JSON__;
  const TURNSTILE_SCRIPT_BASE = __TURNSTILE_URL_JSON__;
  const GEMMA_WORKER_SOURCE = __GEMMA_WORKER_SOURCE_JSON__;

  const CART_STORAGE_KEY = "aoba_textbook_feedback_cart_v1";
  const REPORTER_STORAGE_KEY = "aoba_textbook_reporter_v1";
  const SEC_ID_RE = /^[A-Za-z0-9_-]{1,80}$/;

  let ragCorpus = null;
  let ragLoadPromise = null;
  let bm25Index = null;
  let formulationCorpus = null;
  let formulationLoadPromise = null;
  let formulationBm25 = null;
  let codeIndexCorpus = null;
  let codeIndexLoadPromise = null;
  let codeSymbolBm25 = null;
  const codeShardCache = new Map();
  let katexLoadPromise = null;

  let currentChapterId = "sec-0";
  const chapterHtmlCache = new Map();
  let chapterLoadInFlight = null;
  let fullBookMode = false;

  let currentSecId = "sec-0";
  let currentSecTitle = "0. 序章";
  let currentPin = null;
  let pendingModalItem = null;

  let llmWorker = null;
  let loadedEngineKey = null;
  let isGenerating = false;
  let chatHistory = [];
  let abortOllamaCtrl = null;

  let feedbackApiInfo = { checked: false, configured: false, repo: GITHUB_REPO, turnstile_site_key: null };
  let turnstileScriptPromise = null;
  let turnstileWidgetId = null;
  let latestTurnstileToken = "";

  function escHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function sanitizeSecId(val) {
    const s = String(val || "").trim();
    return SEC_ID_RE.test(s) ? s : "";
  }

  function defangForGitHubMarkdown(val, maxLen = 2500) {
    return String(val || "")
      .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, "")
      .trim()
      .slice(0, maxLen)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/@(?=[A-Za-z0-9_-])/g, "@\u200b")
      .replace(/!\[/g, "!\u200b[")
      .replace(/\]\(/g, "]\u200b(");
  }

  function wrapDynamicCodeFence(content, lang = "text") {
    const clean = String(content || "")
      .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, "")
      .trim()
      .slice(0, 2500)
      .replace(/@(?=[A-Za-z0-9_-])/g, "@\u200b");
    const runs = clean.match(/`+/g);
    let maxTicks = 3;
    if (runs) {
      for (const r of runs) {
        if (r.length >= maxTicks) maxTicks = r.length + 1;
      }
    }
    const fence = "`".repeat(Math.max(4, maxTicks));
    return fence + lang + "\n" + clean + "\n" + fence;
  }

  function serializeSafeCommentJson(payload) {
    return JSON.stringify(payload, null, 2)
      .replace(/</g, "\\u003c")
      .replace(/>/g, "\\u003e")
      .replace(/@/g, "\\u0040")
      .replace(/--/g, "-\\u002d");
  }

  function isSafeGitHubIssueUrl(urlStr) {
    if (typeof urlStr !== "string") return false;
    try {
      const u = new URL(urlStr.trim());
      return u.protocol === "https:" && u.hostname === "github.com" && /^\/[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+\/issues\/\d+$/.test(u.pathname);
    } catch {
      return false;
    }
  }

  function validateLoopbackOllamaUrl(raw) {
    let candidate = String(raw || "").trim();
    if (!candidate) candidate = "localhost:11434";
    if (!/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(candidate)) {
      candidate = "http" + "://" + candidate;
    }
    let parsed;
    try {
      parsed = new URL(candidate);
    } catch {
      throw new Error("Ollama 接続先の形式が不正です（例: localhost:11434）。");
    }
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      throw new Error("Ollama URL は http / https スキームのみ指定できます。");
    }
    if (parsed.username || parsed.password) {
      throw new Error("Ollama URL に認証情報を含めることはできません。");
    }
    const host = parsed.hostname.toLowerCase();
    if (host !== "localhost" && host !== "127.0.0.1" && host !== "[::1]" && host !== "::1") {
      throw new Error("セキュリティ保護のため、Ollama 接続先はローカルループバック（localhost / 127.0.0.1）に限定されています。");
    }
    return parsed.origin;
  }

  function getSafeOllamaOriginHint() {
    if (window.location.protocol === "http:" || window.location.protocol === "https:") {
      return 'OLLAMA_ORIGINS="' + window.location.origin + '" ollama serve';
    }
    return 'OLLAMA_ORIGINS="<公開サイトのオリジン>" ollama serve（※ワイルドカード "*" は他サイトから悪用されるため設定しないでください）';
  }

  function detectAppleMobileWebKit() {
    const ua = String(navigator.userAgent || "");
    if (/iPad|iPhone|iPod/.test(ua)) return true;
    return /Macintosh/.test(ua) && Number(navigator.maxTouchPoints || 0) > 1;
  }
  const IS_APPLE_MOBILE = detectAppleMobileWebKit();

  function initPlatformDefaultEngine() {
    const sel = document.getElementById("gemmaEngineSelect");
    if (!sel) return;
    if (IS_APPLE_MOBILE) {
      const mem = Number(navigator.deviceMemory || 0);
      sel.value = (mem > 0 && mem <= 4) ? "gemma3-270m" : "gemma3-1b";
    }
  }

  function toggleAllToc(openState) {
    document.querySelectorAll("#tocNav details.toc-ch").forEach((d) => { d.open = openState; });
  }

  function syncSidebarToActiveChapter(chId, activeSubId) {
    const tocSearch = document.getElementById("tocSearch");
    const hasFilter = Boolean(tocSearch && tocSearch.value.trim());
    document.querySelectorAll("#tocNav details.toc-ch").forEach((d) => {
      const idAttr = d.getAttribute("data-ch-id") || "";
      const isMatch = idAttr === chId;
      d.classList.toggle("active-ch", isMatch);
      if (!hasFilter) {
        d.open = isMatch;
      }
    });
    document.querySelectorAll("#tocNav .toc-sub-link").forEach((a) => {
      const t = a.getAttribute("data-sec-target") || "";
      a.classList.toggle("active-sub", Boolean(activeSubId && t === activeSubId));
    });
  }

  function filterToc(q) {
    const term = String(q || "").trim().toLowerCase();
    if (!term) {
      document.querySelectorAll("#tocNav details.toc-ch").forEach((d) => {
        d.style.display = "";
        d.querySelectorAll("li").forEach((li) => { li.style.display = ""; });
      });
      syncSidebarToActiveChapter(currentChapterId, currentSecId);
      return;
    }
    document.querySelectorAll("#tocNav details.toc-ch").forEach((d) => {
      const chLink = d.querySelector(".toc-ch-link");
      const chMatch = chLink && chLink.textContent.toLowerCase().includes(term);
      let anySub = false;
      d.querySelectorAll("li").forEach((li) => {
        const m = li.textContent.toLowerCase().includes(term);
        li.style.display = (chMatch || m) ? "" : "none";
        if (m) anySub = true;
      });
      d.style.display = (chMatch || anySub) ? "" : "none";
      if (chMatch || anySub) d.open = true;
    });
  }

  function getChaptersList() {
    return (CHAPTER_MANIFEST && Array.isArray(CHAPTER_MANIFEST.chapters)) ? CHAPTER_MANIFEST.chapters : [];
  }

  function resolveChapterForTarget(targetId) {
    const clean = String(targetId || "").replace(/^#/, "").trim();
    if (!clean || !CHAPTER_MANIFEST) return "";
    const chs = getChaptersList();
    if (chs.some((c) => c.id === clean)) return clean;
    if (CHAPTER_MANIFEST.sec_to_chapter && CHAPTER_MANIFEST.sec_to_chapter[clean]) {
      return CHAPTER_MANIFEST.sec_to_chapter[clean];
    }
    if (CHAPTER_MANIFEST.ref_to_chapter && CHAPTER_MANIFEST.ref_to_chapter[clean]) {
      return CHAPTER_MANIFEST.ref_to_chapter[clean];
    }
    if (clean.startsWith("ref-")) return "references";
    const mSec = clean.match(/^sec-(\d+)(?:-|$)/);
    if (mSec) {
      const cand = "sec-" + mSec[1];
      if (chs.some((c) => c.id === cand)) return cand;
    }
    if (/^\d+\.\d+[a-z]?$/.test(clean)) {
      if (CHAPTER_MANIFEST.eq_to_chapter && CHAPTER_MANIFEST.eq_to_chapter[clean]) {
        return CHAPTER_MANIFEST.eq_to_chapter[clean];
      }
      const chNum = clean.split(".")[0];
      const cand = "sec-" + chNum;
      if (chs.some((c) => c.id === cand)) return cand;
    }
    return "";
  }

  function rememberChapterCache(chId, htmlStr) {
    if (chapterHtmlCache.has(chId)) chapterHtmlCache.delete(chId);
    chapterHtmlCache.set(chId, htmlStr);
    while (chapterHtmlCache.size > 3) {
      const oldest = chapterHtmlCache.keys().next().value;
      if (!oldest) break;
      chapterHtmlCache.delete(oldest);
    }
  }

  async function fetchChapterHtml(chId) {
    if (chapterHtmlCache.has(chId)) return chapterHtmlCache.get(chId);
    const tpl = document.getElementById("aoba-tpl-" + chId);
    if (tpl) {
      const h = tpl.innerHTML;
      rememberChapterCache(chId, h);
      return h;
    }
    const chs = getChaptersList();
    const meta = chs.find((c) => c.id === chId);
    if (!meta || !meta.url) throw new Error("章データが見つかりません: " + chId);
    const r = await fetch(meta.url);
    if (!r.ok) throw new Error("章の読み込みに失敗しました (HTTP " + r.status + ")");
    const htmlText = await r.text();
    rememberChapterCache(chId, htmlText);
    return htmlText;
  }

  function updateChapterPagersUI() {
    const chs = getChaptersList();
    const idx = chs.findIndex((c) => c.id === currentChapterId);
    const curMeta = idx >= 0 ? chs[idx] : { id: currentChapterId, title: currentSecTitle };
    const preamble = document.getElementById("bookPreamble");
    if (preamble) {
      preamble.style.display = (fullBookMode || currentChapterId === "sec-0") ? "" : "none";
    }
    ["top", "bottom"].forEach((pos) => {
      const nav = document.getElementById("chapterPager-" + pos);
      if (!nav) return;
      nav.style.display = fullBookMode ? "none" : "";
      const badge = nav.querySelector("[data-pager-badge]");
      const titleEl = nav.querySelector("[data-pager-title]");
      const btnPrev = nav.querySelector('[data-pager-dir="prev"]');
      const btnNext = nav.querySelector('[data-pager-dir="next"]');
      if (badge) {
        badge.textContent = idx >= 0
          ? ((idx + 1) + " / " + chs.length + " 章")
          : "";
      }
      if (titleEl) titleEl.textContent = curMeta.title || "";
      if (btnPrev) {
        btnPrev.disabled = idx <= 0;
        btnPrev.textContent = idx > 0 ? ("← " + chs[idx - 1].title.slice(0, 18)) : "← 前の章";
      }
      if (btnNext) {
        btnNext.disabled = idx < 0 || idx >= chs.length - 1;
        btnNext.textContent = (idx >= 0 && idx < chs.length - 1)
          ? (chs[idx + 1].title.slice(0, 18) + " →")
          : "次の章 →";
      }
    });
    const btnFull = document.getElementById("btnTopFullMode");
    if (btnFull) {
      btnFull.classList.toggle("active", fullBookMode);
      btnFull.textContent = fullBookMode ? "📖 章別表示に戻す" : "📄 全章一括表示";
    }
  }

  function bindImagesLightbox(rootEl) {
    const scope = rootEl || document;
    const lb = document.getElementById("lightbox");
    const lbImg = document.getElementById("lightboxImg");
    scope.querySelectorAll("figure.book-figure img:not([data-lb-bound])").forEach((img) => {
      img.setAttribute("data-lb-bound", "1");
      img.addEventListener("click", () => {
        if (lb && lbImg) {
          lbImg.src = img.getAttribute("src") || "";
          lb.classList.add("active");
        }
      });
    });
  }

  function hydrateChapterSubtree(rootEl) {
    const scope = rootEl || document.getElementById("chapterMount") || document.querySelector(".paper");
    if (!scope) return;
    attachInlineWidgets(scope);
    bindImagesLightbox(scope);
    if (window.AOBA_SIMS && typeof window.AOBA_SIMS.mount === "function") {
      window.AOBA_SIMS.mount(scope);
    }
  }

  async function mountChapterById(chId, opts) {
    const options = opts || {};
    const chs = getChaptersList();
    if (!chs.length) return;
    const validId = chs.some((c) => c.id === chId) ? chId : chs[0].id;
    const mount = document.getElementById("chapterMount");
    if (!mount) return;

    if (!fullBookMode && currentChapterId === validId && mount.children.length > 0 && !options.forceReload) {
      updateChapterPagersUI();
      syncSidebarToActiveChapter(validId, options.targetAnchor || validId);
      return;
    }

    if (chapterLoadInFlight) {
      try { await chapterLoadInFlight; } catch {}
    }

    chapterLoadInFlight = (async () => {
      if (window.AOBA_SIMS && typeof window.AOBA_SIMS.unmount === "function") {
        window.AOBA_SIMS.unmount(mount);
      }
      fullBookMode = false;
      const htmlFrag = await fetchChapterHtml(validId);
      mount.innerHTML = htmlFrag;
      currentChapterId = validId;
      const meta = chs.find((c) => c.id === validId);
      currentSecId = validId;
      currentSecTitle = meta ? meta.title : validId;
      const ind = document.getElementById("activeSecIndicator");
      if (ind) ind.textContent = "📖 閲覧中: " + currentSecTitle.slice(0, 26);
      updateChapterPagersUI();
      hydrateChapterSubtree(mount);
      syncSidebarToActiveChapter(validId, options.targetAnchor || validId);
    })();

    try {
      await chapterLoadInFlight;
    } finally {
      chapterLoadInFlight = null;
    }
  }

  async function toggleFullBookMode(forceState) {
    const mount = document.getElementById("chapterMount");
    const chs = getChaptersList();
    if (!mount || !chs.length) return;
    const nextFull = typeof forceState === "boolean" ? forceState : !fullBookMode;
    if (!nextFull) {
      await mountChapterById(currentChapterId || chs[0].id, { forceReload: true });
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }
    if (IS_APPLE_MOBILE) {
      const ok = confirm("全 15 章を 1 ページに一括展開します（通常閲覧時は章ごとの表示を推奨します）。続行しますか？");
      if (!ok) return;
    }
    const btnFull = document.getElementById("btnTopFullMode");
    if (btnFull) {
      btnFull.disabled = true;
      btnFull.textContent = "全章読込中...";
    }
    try {
      if (window.AOBA_SIMS && typeof window.AOBA_SIMS.unmount === "function") {
        window.AOBA_SIMS.unmount(mount);
      }
      const parts = [];
      for (const c of chs) {
        parts.push(await fetchChapterHtml(c.id));
      }
      fullBookMode = true;
      mount.innerHTML = parts.join("\n");
      updateChapterPagersUI();
      hydrateChapterSubtree(mount);
      updateActiveSectionOnScroll();
    } finally {
      if (btnFull) btnFull.disabled = false;
      updateChapterPagersUI();
    }
  }

  async function navigateToAnchorOrEquation(rawTarget, updateHash) {
    const target = String(rawTarget || "").replace(/^#/, "").trim();
    if (!target) return;

    if (target === "references" || target.startsWith("ref-")) {
      openReferenceInSidebar(target, null);
      return;
    }

    const targetCh = resolveChapterForTarget(target);
    if (!fullBookMode && targetCh && targetCh !== currentChapterId) {
      await mountChapterById(targetCh, { targetAnchor: target });
    }

    if (updateHash && /^[-A-Za-z0-9_.:]+$/.test(target) && !/^\d+\.\d+[a-z]?$/.test(target)) {
      try { history.replaceState(null, "", "#" + target); } catch {}
    }

    if (/^\d+\.\d+[a-z]?$/.test(target)) {
      const blocks = document.querySelectorAll(".paper .math-display[data-eq-tags]");
      for (const b of blocks) {
        const tags = (b.getAttribute("data-eq-tags") || "").split(",");
        if (tags.includes(target)) {
          b.scrollIntoView({ behavior: "smooth", block: "center" });
          b.classList.remove("flash-highlight");
          void b.offsetWidth;
          b.classList.add("flash-highlight");
          return;
        }
      }
      return;
    }

    const el = document.getElementById(target);
    if (el) {
      if (target === currentChapterId && !fullBookMode) {
        window.scrollTo({ top: 0, behavior: "smooth" });
      } else {
        el.scrollIntoView({ behavior: "smooth", block: "start" });
      }
      const flashEl = el.closest("li.ref-item") || el;
      flashEl.classList.remove("flash-highlight");
      void flashEl.offsetWidth;
      flashEl.classList.add("flash-highlight");
      syncSidebarToActiveChapter(currentChapterId, target);
      updateActiveSectionOnScroll();
    }
  }

  function initChapterRouterFromHash() {
    const mount = document.getElementById("chapterMount");
    const chs = getChaptersList();
    if (mount && chs.length > 0 && mount.innerHTML.trim().length > 0) {
      rememberChapterCache(chs[0].id, mount.innerHTML);
    }
    updateChapterPagersUI();
    syncSidebarToActiveChapter(currentChapterId, currentSecId);
    const initHash = decodeURIComponent(String(window.location.hash || "").replace(/^#/, "").trim());
    if (initHash) {
      navigateToAnchorOrEquation(initHash, false);
    } else {
      updateActiveSectionOnScroll();
    }
    window.addEventListener("hashchange", () => {
      const h = decodeURIComponent(String(window.location.hash || "").replace(/^#/, "").trim());
      if (h) navigateToAnchorOrEquation(h, false);
    });
  }

  function syncTopbarHeight() {
    const tb = document.querySelector(".topbar");
    if (tb) {
      document.documentElement.style.setProperty("--topbar-h", Math.ceil(tb.getBoundingClientRect().height) + "px");
    }
  }

  function syncOverlayBackdrop() {
    const sb = document.getElementById("textbookSidebar");
    const dr = document.getElementById("assistDrawer");
    const bd = document.getElementById("mobileDrawerBackdrop");
    const sbOpen = Boolean(sb && sb.classList.contains("open"));
    const drOpen = Boolean(dr && dr.classList.contains("open"));
    const showBd = sbOpen || (drOpen && window.innerWidth <= 768);
    if (bd) bd.classList.toggle("active", showBd);
    document.body.classList.toggle("mobile-overlay-open", showBd && window.innerWidth <= 1024);
  }

  function toggleMobileToc(forceOpen) {
    const sb = document.getElementById("textbookSidebar");
    const btn = document.getElementById("btnTopToggleToc");
    if (!sb) return;
    const next = typeof forceOpen === "boolean" ? forceOpen : !sb.classList.contains("open");
    if (next) {
      const dr = document.getElementById("assistDrawer");
      if (dr && dr.classList.contains("open")) toggleAssistDrawer(false);
      setMobileDisplayToolsOpen(false);
    }
    sb.classList.toggle("open", next);
    if (btn) btn.setAttribute("aria-expanded", String(next));
    syncOverlayBackdrop();
  }

  function setMobileDisplayToolsOpen(forceOpen) {
    const panel = document.getElementById("topbarDisplayTools");
    const btn = document.getElementById("btnTopMobileTools");
    if (!panel) return;
    const next = typeof forceOpen === "boolean" ? forceOpen : !panel.classList.contains("open");
    panel.classList.toggle("open", next);
    if (btn) btn.setAttribute("aria-expanded", String(next));
    syncTopbarHeight();
  }

  function bindStaticPageControls() {
    syncTopbarHeight();
    const topbarEl = document.querySelector(".topbar");
    if (topbarEl && "ResizeObserver" in window) {
      new ResizeObserver(syncTopbarHeight).observe(topbarEl);
    }
    const btnToggleToc = document.getElementById("btnTopToggleToc");
    if (btnToggleToc) btnToggleToc.addEventListener("click", () => toggleMobileToc());
    const btnCloseToc = document.getElementById("btnCloseTocSidebar");
    if (btnCloseToc) btnCloseToc.addEventListener("click", () => toggleMobileToc(false));
    const btnMobileTools = document.getElementById("btnTopMobileTools");
    if (btnMobileTools) btnMobileTools.addEventListener("click", () => setMobileDisplayToolsOpen());
    const backdropEl = document.getElementById("mobileDrawerBackdrop");
    if (backdropEl) {
      backdropEl.addEventListener("click", () => {
        toggleMobileToc(false);
        toggleAssistDrawer(false);
      });
    }
    window.addEventListener("resize", () => {
      syncTopbarHeight();
      if (window.innerWidth > 1024) {
        toggleMobileToc(false);
        setMobileDisplayToolsOpen(false);
      }
      syncOverlayBackdrop();
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key !== "Escape") return;
      const lbEl = document.getElementById("lightbox");
      if (lbEl && lbEl.classList.contains("active")) { lbEl.classList.remove("active"); return; }
      const fbModal = document.getElementById("fbModalBackdrop");
      if (fbModal && fbModal.classList.contains("active")) { closeFeedbackModal(); return; }
      const sb = document.getElementById("textbookSidebar");
      if (sb && sb.classList.contains("open")) { toggleMobileToc(false); return; }
      const dr = document.getElementById("assistDrawer");
      if (dr && dr.classList.contains("open")) { toggleAssistDrawer(false); }
    });
    const btnTbLbClose = document.getElementById("btnTbLightboxClose");
    if (btnTbLbClose) {
      btnTbLbClose.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const lbEl = document.getElementById("lightbox");
        if (lbEl) lbEl.classList.remove("active");
      });
    }

    const btnOpenAi = document.getElementById("btnTopOpenAi");
    if (btnOpenAi) btnOpenAi.addEventListener("click", () => toggleAssistDrawer(true, "chat"));
    const btnOpenRefs = document.getElementById("btnTopOpenRefs");
    if (btnOpenRefs) btnOpenRefs.addEventListener("click", () => toggleAssistDrawer(true, "refs"));
    const btnOpenFb = document.getElementById("btnTopOpenFb");
    if (btnOpenFb) btnOpenFb.addEventListener("click", () => toggleAssistDrawer(true, "feedback"));
    const btnBannerFb = document.getElementById("btnBannerOpenFb");
    if (btnBannerFb) btnBannerFb.addEventListener("click", () => toggleAssistDrawer(true, "feedback"));
    const btnFooterFb = document.getElementById("btnFooterOpenFb");
    if (btnFooterFb) btnFooterFb.addEventListener("click", () => toggleAssistDrawer(true, "feedback"));
    const btnFull = document.getElementById("btnTopFullMode");
    if (btnFull) btnFull.addEventListener("click", () => toggleFullBookMode());
    const btnConstColor = document.getElementById("btnTopToggleConstColor");
    const btnOffConst = document.getElementById("btnTurnOffConstColor");
    const applyConstColorState = (enabled) => {
      document.body.classList.toggle("const-color-mode", enabled);
      if (btnConstColor) {
        btnConstColor.classList.toggle("active", enabled);
        btnConstColor.textContent = enabled ? "🎨 定数色分け" : "🎨 定数色分け (OFF)";
      }
      try { localStorage.setItem("aoba_const_color_mode", enabled ? "1" : "0"); } catch {}
    };
    try {
      const savedConstMode = localStorage.getItem("aoba_const_color_mode");
      if (savedConstMode === "0") applyConstColorState(false);
    } catch {}
    if (btnConstColor) {
      btnConstColor.addEventListener("click", () => {
        applyConstColorState(!document.body.classList.contains("const-color-mode"));
      });
    }
    if (btnOffConst) {
      btnOffConst.addEventListener("click", () => applyConstColorState(false));
    }
    const btnSerif = document.getElementById("btnTopToggleSerif");
    if (btnSerif) btnSerif.addEventListener("click", () => document.body.classList.toggle("serif-mode"));
    const btnPrint = document.getElementById("btnTopPrint");
    if (btnPrint) {
      btnPrint.addEventListener("click", async () => {
        if (!fullBookMode && confirm("全章を一括印刷しますか？（「キャンセル」を押すと現在表示中の章のみを印刷します）")) {
          await toggleFullBookMode(true);
        }
        window.print();
      });
    }

    const tocSearch = document.getElementById("tocSearch");
    if (tocSearch) tocSearch.addEventListener("input", () => filterToc(tocSearch.value));
    const btnExpandToc = document.getElementById("btnTocExpandAll");
    if (btnExpandToc) btnExpandToc.addEventListener("click", () => toggleAllToc(true));
    const btnCollapseToc = document.getElementById("btnTocCollapseAll");
    if (btnCollapseToc) btnCollapseToc.addEventListener("click", () => toggleAllToc(false));

    const tocNav = document.getElementById("tocNav");
    if (tocNav) {
      tocNav.addEventListener("click", (ev) => {
        const a = ev.target.closest("a[href^='#']");
        if (!a) return;
        const target = (a.getAttribute("href") || "").slice(1);
        if (!target) return;
        ev.preventDefault();
        toggleMobileToc(false);
        navigateToAnchorOrEquation(target, true);
      });
    }

    ["top", "bottom"].forEach((pos) => {
      const nav = document.getElementById("chapterPager-" + pos);
      if (!nav) return;
      nav.addEventListener("click", async (ev) => {
        const btn = ev.target.closest("[data-pager-dir]");
        if (!btn || btn.disabled) return;
        const dir = btn.getAttribute("data-pager-dir");
        const chs = getChaptersList();
        const idx = chs.findIndex((c) => c.id === currentChapterId);
        const nextIdx = dir === "prev" ? idx - 1 : idx + 1;
        if (nextIdx >= 0 && nextIdx < chs.length) {
          const nextCh = chs[nextIdx];
          await mountChapterById(nextCh.id, { targetAnchor: nextCh.id });
          try { history.replaceState(null, "", "#" + nextCh.id); } catch {}
          window.scrollTo({ top: 0, behavior: "smooth" });
        }
      });
    });

    const paperEl = document.getElementById("paperArticle") || document.querySelector(".paper");
    if (paperEl) {
      paperEl.addEventListener("click", (ev) => {
        const a = ev.target.closest("a[href^='#']");
        if (!a) return;
        const href = a.getAttribute("href") || "";
        if (href.length <= 1) return;
        const target = href.slice(1);
        ev.preventDefault();
        if (a.classList.contains("cite-link") || target.startsWith("ref-") || target === "references") {
          openReferenceInSidebar(target, a);
          return;
        }
        navigateToAnchorOrEquation(target, true);
      });
    }

    const lb = document.getElementById("lightbox");
    if (lb) {
      lb.addEventListener("click", () => lb.classList.remove("active"));
    }

    document.getElementById("tabBtnChat").addEventListener("click", () => switchDrawerTab("chat"));
    const tabBtnRefs = document.getElementById("tabBtnRefs");
    if (tabBtnRefs) tabBtnRefs.addEventListener("click", () => switchDrawerTab("refs"));
    document.getElementById("tabBtnFb").addEventListener("click", () => switchDrawerTab("feedback"));
    document.getElementById("btnCloseDrawer").addEventListener("click", () => toggleAssistDrawer(false));

    const refSearchInp = document.getElementById("refSearchInput");
    if (refSearchInp) {
      refSearchInp.addEventListener("input", () => filterReferencesSidebar(refSearchInp.value));
    }
    const refsListEl = document.getElementById("refsListScroll");
    if (refsListEl) {
      refsListEl.addEventListener("click", (ev) => {
        if (ev.target.closest("a")) return;
        const li = ev.target.closest("li.ref-item");
        if (!li) return;
        refsListEl.querySelectorAll("li.ref-item.active-ref").forEach((el) => el.classList.remove("active-ref"));
        li.classList.add("active-ref");
        populateRefSpotlightFromLi(li, { id: currentSecId, title: currentSecTitle });
      });
    }
    const btnCloseSpot = document.getElementById("btnCloseSpotlight");
    if (btnCloseSpot) {
      btnCloseSpot.addEventListener("click", () => {
        const sp = document.getElementById("refSpotlight");
        if (sp) sp.hidden = true;
      });
    }
    const btnAskRef = document.getElementById("btnAskSelectedRef");
    if (btnAskRef) {
      btnAskRef.addEventListener("click", () => {
        if (!selectedRefContext || !selectedRefContext.plainText) return;
        pinContextForChat({
          target_type: "prose",
          sec_id: selectedRefContext.secId || currentSecId,
          sec_title: selectedRefContext.secTitle || currentSecTitle,
          target_label: "引用文献",
          quote: selectedRefContext.plainText,
          fig_src: "",
          img_el: null
        });
        const inp = document.getElementById("chatInput");
        if (inp && !inp.value.trim()) {
          inp.value = "この引用文献の主な貢献と、本節の議論・定式化との関係を解説してください。";
          inp.focus();
        }
      });
    }

    document.getElementById("gemmaEngineSelect").addEventListener("change", onEngineChange);
    document.getElementById("btnLoadModel").addEventListener("click", initSelectedEngine);
    document.getElementById("btnClearChat").addEventListener("click", clearChatHistory);
    document.getElementById("btnClearPin").addEventListener("click", clearChatPin);
    document.getElementById("btnSendChat").addEventListener("click", handleSendChat);
    document.getElementById("btnStopChat").addEventListener("click", stopGeneration);

    document.getElementById("btnCancelFbModal").addEventListener("click", closeFeedbackModal);
    document.getElementById("btnConfirmFbModal").addEventListener("click", confirmAddFeedbackModal);
    document.getElementById("btnNewManualFb").addEventListener("click", openManualFeedbackModal);
    document.getElementById("btnSubmitGithub").addEventListener("click", submitFeedbackToGitHub);
    document.getElementById("btnCopyFbMd").addEventListener("click", copyFeedbackMarkdown);
    document.getElementById("btnDownloadFbJson").addEventListener("click", downloadFeedbackJson);
    document.getElementById("btnClearAllFb").addEventListener("click", clearAllFeedback);

    const rememberCb = document.getElementById("fbRememberReporter");
    rememberCb.addEventListener("change", () => {
      if (!rememberCb.checked) {
        try { localStorage.removeItem(REPORTER_STORAGE_KEY); } catch {}
      } else {
        const v = document.getElementById("fbReporterInput").value.trim();
        if (v) {
          try { localStorage.setItem(REPORTER_STORAGE_KEY, v); } catch {}
        }
      }
    });

    document.getElementById("chatMessages").addEventListener("click", (ev) => {
      const chip = ev.target.closest("[data-jump-target]");
      if (chip) {
        ev.preventDefault();
        scrollToEquationOrSection(chip.getAttribute("data-jump-target") || "");
      }
    });
  }

  function findNearestSection(node) {
    let el = node && (node.nodeType === 1 ? node : node.parentElement);
    while (el && el !== document.body) {
      if (/^H[234]$/.test(el.tagName) && el.id) {
        return { id: el.id, title: el.textContent.replace(/#$/, "").trim() };
      }
      let prev = el.previousElementSibling;
      while (prev) {
        if (/^H[234]$/.test(prev.tagName) && prev.id) {
          return { id: prev.id, title: prev.textContent.replace(/#$/, "").trim() };
        }
        const innerH = prev.querySelector && prev.querySelector("h2[id], h3[id]");
        if (innerH) {
          return { id: innerH.id, title: innerH.textContent.replace(/#$/, "").trim() };
        }
        prev = prev.previousElementSibling;
      }
      el = el.parentElement;
    }
    return { id: currentSecId, title: currentSecTitle };
  }

  function updateActiveSectionOnScroll() {
    const headings = document.querySelectorAll("#chapterMount h2[id], #chapterMount h3[id], .paper h2[id], .paper h3[id]");
    let best = null;
    for (const h of headings) {
      const rect = h.getBoundingClientRect();
      if (rect.top <= 140) best = h;
      else if (!best) best = h;
      else break;
    }
    if (best) {
      currentSecId = best.id;
      currentSecTitle = best.textContent.replace(/#$/, "").trim();
      const ind = document.getElementById("activeSecIndicator");
      if (ind) ind.textContent = "📖 閲覧中: " + currentSecTitle.slice(0, 26);
      const ownerCh = resolveChapterForTarget(best.id) || currentChapterId;
      if (fullBookMode && ownerCh) currentChapterId = ownerCh;
      syncSidebarToActiveChapter(ownerCh || currentChapterId, best.id);
    }
  }
  window.addEventListener("scroll", updateActiveSectionOnScroll, { passive: true });

  function attachInlineWidgets(rootEl) {
    const scope = rootEl || document.querySelector(".paper") || document;
    scope.querySelectorAll(".math-display:not([data-iw-bound])").forEach((mb) => {
      mb.setAttribute("data-iw-bound", "1");
      const tagsAttr = mb.getAttribute("data-eq-tags") || "";
      const texAttr = mb.getAttribute("data-tex") || "";
      const tags = tagsAttr ? tagsAttr.split(",").filter(Boolean) : [];
      const label = tags.length === 0 ? "数式" : (tags.length === 1 ? ("式 (" + tags[0] + ")") : ("式 (" + tags[0] + ")〜(" + tags[tags.length - 1] + ")"));

      const bar = document.createElement("div");
      bar.className = "inline-widget-bar no-print";
      const bAsk = document.createElement("button");
      bAsk.type = "button";
      bAsk.className = "iw-pill";
      bAsk.textContent = "🤖 式を質問";
      bAsk.addEventListener("click", (e) => {
        e.stopPropagation();
        const sec = findNearestSection(mb);
        pinContextForChat({
          target_type: "equation",
          sec_id: sec.id,
          sec_title: sec.title,
          target_label: label,
          quote: texAttr || mb.textContent.trim().slice(0, 600),
          fig_src: "",
          img_el: null
        });
      });

      const bFb = document.createElement("button");
      bFb.type = "button";
      bFb.className = "iw-pill";
      bFb.textContent = "📝 改善要望";
      bFb.addEventListener("click", (e) => {
        e.stopPropagation();
        const sec = findNearestSection(mb);
        openFeedbackModal({
          target_type: "equation",
          sec_id: sec.id,
          sec_title: sec.title,
          target_label: label,
          quote: texAttr || mb.textContent.trim().slice(0, 600),
          fig_src: ""
        });
      });

      bar.appendChild(bAsk);
      bar.appendChild(bFb);
      mb.appendChild(bar);
    });

    scope.querySelectorAll("figure.book-figure:not([data-iw-bound])").forEach((fig) => {
      fig.setAttribute("data-iw-bound", "1");
      const img = fig.querySelector("img");
      const capEl = fig.querySelector("figcaption");
      const src = fig.getAttribute("data-fig-src") || (img ? img.getAttribute("src") : "");
      const lbl = fig.getAttribute("data-fig-label") || "図版";
      const capText = capEl ? capEl.textContent.replace(/^(図解|構造図)\s*/, "").trim() : lbl;

      const bar = document.createElement("div");
      bar.className = "inline-widget-bar no-print";
      const bAsk = document.createElement("button");
      bAsk.type = "button";
      bAsk.className = "iw-pill";
      bAsk.textContent = "🤖 図を質問";
      bAsk.addEventListener("click", (e) => {
        e.stopPropagation();
        const sec = findNearestSection(fig);
        pinContextForChat({
          target_type: "figure",
          sec_id: sec.id,
          sec_title: sec.title,
          target_label: lbl,
          quote: capText,
          fig_src: src,
          img_el: img
        });
      });

      const bFb = document.createElement("button");
      bFb.type = "button";
      bFb.className = "iw-pill";
      bFb.textContent = "📝 図の改善要望";
      bFb.addEventListener("click", (e) => {
        e.stopPropagation();
        const sec = findNearestSection(fig);
        openFeedbackModal({
          target_type: "figure",
          sec_id: sec.id,
          sec_title: sec.title,
          target_label: lbl,
          quote: capText,
          fig_src: src
        });
      });

      bar.appendChild(bAsk);
      bar.appendChild(bFb);
      fig.appendChild(bar);
    });
  }

  const selPopover = document.getElementById("selPopover");
  let pendingSelection = null;

  function scheduleSelectionPopoverCheck(isTouch) {
    setTimeout(() => {
      const sel = window.getSelection();
      if (!sel || sel.isCollapsed) {
        selPopover.classList.remove("visible");
        pendingSelection = null;
        return;
      }
      const txt = sel.toString().trim();
      if (txt.length < 4 || txt.length > 1600) {
        selPopover.classList.remove("visible");
        return;
      }
      const paper = document.querySelector(".paper");
      if (!paper || !paper.contains(sel.anchorNode)) {
        selPopover.classList.remove("visible");
        return;
      }
      const range = sel.getRangeAt(0);
      const rect = range.getBoundingClientRect();
      const sec = findNearestSection(sel.anchorNode);
      pendingSelection = {
        target_type: "prose",
        sec_id: sec.id,
        sec_title: sec.title,
        target_label: "本文抜粋",
        quote: txt,
        fig_src: ""
      };
      const coarse = isTouch || (window.matchMedia && window.matchMedia("(pointer: coarse)").matches);
      const popW = Math.min(250, Math.max(180, selPopover.offsetWidth || 236));
      const popH = selPopover.offsetHeight || 38;
      let top = coarse ? (rect.bottom + 10) : (rect.top - popH - 8);
      if (coarse && top + popH > window.innerHeight - 12) {
        top = Math.max(62, rect.top - popH - 10);
      } else if (!coarse) {
        top = Math.max(62, top);
      }
      const left = Math.min(
        Math.max(8, window.innerWidth - popW - 8),
        Math.max(8, rect.left + rect.width / 2 - popW / 2)
      );
      selPopover.style.top = top + "px";
      selPopover.style.left = left + "px";
      selPopover.classList.add("visible");
    }, isTouch ? 120 : 15);
  }

  document.addEventListener("mouseup", (ev) => {
    if (selPopover.contains(ev.target)) return;
    scheduleSelectionPopoverCheck(false);
  });
  document.addEventListener("touchend", (ev) => {
    if (selPopover.contains(ev.target)) return;
    scheduleSelectionPopoverCheck(true);
  }, { passive: true });
  document.addEventListener("selectionchange", () => {
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed) {
      selPopover.classList.remove("visible");
      pendingSelection = null;
    }
  });

  document.getElementById("btnSelAsk").addEventListener("click", () => {
    if (!pendingSelection) return;
    pinContextForChat(Object.assign({ img_el: null }, pendingSelection));
    selPopover.classList.remove("visible");
    if (window.getSelection) window.getSelection().removeAllRanges();
  });

  document.getElementById("btnSelFeedback").addEventListener("click", () => {
    if (!pendingSelection) return;
    openFeedbackModal(pendingSelection);
    selPopover.classList.remove("visible");
    if (window.getSelection) window.getSelection().removeAllRanges();
  });

  let selectedRefContext = null;

  function toggleAssistDrawer(forceOpen, tabName) {
    const dr = document.getElementById("assistDrawer");
    if (!dr) return;
    const next = typeof forceOpen === "boolean" ? forceOpen : !dr.classList.contains("open");
    if (next && window.innerWidth <= 1024) {
      const sb = document.getElementById("textbookSidebar");
      if (sb && sb.classList.contains("open")) {
        sb.classList.remove("open");
        const tocBtn = document.getElementById("btnTopToggleToc");
        if (tocBtn) tocBtn.setAttribute("aria-expanded", "false");
      }
      setMobileDisplayToolsOpen(false);
    }
    dr.classList.toggle("open", next);
    document.body.classList.toggle("drawer-open", next);
    syncOverlayBackdrop();
    if (next && tabName) switchDrawerTab(tabName);
    if (next && tabName !== "refs") {
      ensureRagLoaded();
      ensureFormulationRagLoaded();
      ensureCodeIndexLoaded();
      ensureKatexJsLoaded();
      if (tabName === "feedback") probeFeedbackEndpoint();
    }
  }

  function switchDrawerTab(tabName) {
    const mode = (tabName === "refs" || tabName === "feedback") ? tabName : "chat";
    const tabChat = document.getElementById("tabBtnChat");
    const tabRefs = document.getElementById("tabBtnRefs");
    const tabFb = document.getElementById("tabBtnFb");
    const paneChat = document.getElementById("paneChat");
    const paneRefs = document.getElementById("paneRefs");
    const paneFb = document.getElementById("paneFeedback");
    if (tabChat) tabChat.classList.toggle("active", mode === "chat");
    if (tabRefs) tabRefs.classList.toggle("active", mode === "refs");
    if (tabFb) tabFb.classList.toggle("active", mode === "feedback");
    if (paneChat) paneChat.classList.toggle("active", mode === "chat");
    if (paneRefs) paneRefs.classList.toggle("active", mode === "refs");
    if (paneFb) paneFb.classList.toggle("active", mode === "feedback");
    if (mode === "chat") {
      ensureRagLoaded();
      ensureFormulationRagLoaded();
      ensureCodeIndexLoaded();
      ensureKatexJsLoaded();
    } else if (mode === "feedback") {
      probeFeedbackEndpoint();
    }
  }

  function filterReferencesSidebar(rawQuery) {
    const listWrap = document.getElementById("refsListScroll");
    const countLbl = document.getElementById("refFilterCount");
    if (!listWrap) return;
    const items = listWrap.querySelectorAll("li.ref-item");
    const q = String(rawQuery || "").trim().toLowerCase();
    const tokens = q ? q.split(/\s+/).filter(Boolean) : [];
    let shown = 0;
    items.forEach((li) => {
      if (!tokens.length) {
        li.style.display = "";
        shown += 1;
        return;
      }
      const txt = (li.textContent || "").toLowerCase();
      const ok = tokens.every((tk) => txt.includes(tk));
      li.style.display = ok ? "" : "none";
      if (ok) shown += 1;
    });
    if (countLbl) {
      countLbl.textContent = tokens.length
        ? (shown + " / " + items.length + " 件")
        : ("全 " + items.length + " 件");
    }
  }

  function populateRefSpotlightFromLi(li, secInfo) {
    const spotlight = document.getElementById("refSpotlight");
    const body = document.getElementById("refSpotlightBody");
    if (!spotlight || !body || !li) return;
    body.textContent = "";
    const cloneWrap = document.createElement("div");
    Array.from(li.childNodes).forEach((node) => {
      const cloned = node.cloneNode(true);
      if (cloned.nodeType === 1) {
        if (cloned.hasAttribute("id")) cloned.removeAttribute("id");
        cloned.querySelectorAll("[id]").forEach((sub) => sub.removeAttribute("id"));
      }
      cloneWrap.appendChild(cloned);
    });
    body.appendChild(cloneWrap);
    spotlight.hidden = false;
    const spanIdEl = li.querySelector("span[id^='ref-']");
    selectedRefContext = {
      refId: spanIdEl ? spanIdEl.id : "",
      plainText: (li.textContent || "").replace(/\s+/g, " ").trim(),
      secId: (secInfo && secInfo.id) ? secInfo.id : currentSecId,
      secTitle: (secInfo && secInfo.title) ? secInfo.title : currentSecTitle
    };
  }

  function openReferenceInSidebar(rawRefId, clickedLinkEl) {
    const refId = String(rawRefId || "").replace(/^#/, "").trim();
    const beforeTop = (clickedLinkEl && typeof clickedLinkEl.getBoundingClientRect === "function")
      ? clickedLinkEl.getBoundingClientRect().top
      : null;

    document.querySelectorAll(".paper a.cite-link.active-cite").forEach((el) => {
      el.classList.remove("active-cite");
    });
    if (clickedLinkEl && clickedLinkEl.classList) {
      clickedLinkEl.classList.add("active-cite");
    }

    const secInfo = clickedLinkEl ? findNearestSection(clickedLinkEl) : { id: currentSecId, title: currentSecTitle };
    toggleAssistDrawer(true, "refs");

    if (clickedLinkEl && beforeTop !== null) {
      const afterTop = clickedLinkEl.getBoundingClientRect().top;
      const dy = afterTop - beforeTop;
      if (Math.abs(dy) > 1) {
        window.scrollBy(0, dy);
      }
    }

    const listWrap = document.getElementById("refsListScroll");
    if (!refId || refId === "references") {
      if (listWrap) listWrap.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }

    const targetEl = document.getElementById(refId);
    const li = targetEl ? (targetEl.closest("li.ref-item") || targetEl.parentElement) : null;
    if (!li) return;

    const searchInp = document.getElementById("refSearchInput");
    if (li.style.display === "none" && searchInp) {
      searchInp.value = "";
      filterReferencesSidebar("");
    }

    if (listWrap) {
      listWrap.querySelectorAll("li.ref-item.active-ref").forEach((el) => {
        el.classList.remove("active-ref", "flash-highlight");
      });
    }
    li.classList.add("active-ref");
    li.classList.remove("flash-highlight");
    void li.offsetWidth;
    li.classList.add("flash-highlight");

    populateRefSpotlightFromLi(li, secInfo);

    if (listWrap) {
      const listRect = listWrap.getBoundingClientRect();
      const liRect = li.getBoundingClientRect();
      const targetScrollTop = listWrap.scrollTop + (liRect.top - listRect.top) - 16;
      listWrap.scrollTo({ top: Math.max(0, targetScrollTop), behavior: "smooth" });
    }
  }

  function pinContextForChat(pinObj) {
    currentPin = pinObj;
    const banner = document.getElementById("chatPinBanner");
    const txt = document.getElementById("chatPinText");
    const visWrap = document.getElementById("chatVisionToggleWrap");
    const labelStr = "[" + pinObj.sec_title.slice(0, 18) + "] " + pinObj.target_label + ": " + pinObj.quote.replace(/\s+/g, " ").slice(0, 46);
    txt.textContent = "📌 " + labelStr;
    const isGemma4 = document.getElementById("gemmaEngineSelect").value === "gemma4-e2b";
    const canVision = (pinObj.target_type === "figure" || pinObj.target_type === "simulation") && pinObj.img_el && isGemma4;
    visWrap.style.display = canVision ? "inline-flex" : "none";
    banner.classList.add("visible");
    toggleAssistDrawer(true, "chat");
    document.getElementById("chatInput").focus();
  }

  function clearChatPin() {
    currentPin = null;
    document.getElementById("chatPinBanner").classList.remove("visible");
  }

  function ensureKatexJsLoaded() {
    if (window.katex) return Promise.resolve(window.katex);
    if (!KATEX_JS_URL) return Promise.resolve(null);
    if (katexLoadPromise) return katexLoadPromise;
    katexLoadPromise = new Promise((resolve) => {
      const s = document.createElement("script");
      s.src = KATEX_JS_URL;
      s.onload = () => resolve(window.katex || null);
      s.onerror = () => resolve(null);
      document.head.appendChild(s);
    });
    return katexLoadPromise;
  }

  function tokenizeForBm25(text) {
    const norm = String(text || "").toLowerCase();
    const tokens = [];
    const asciiMatches = norm.match(/[a-z][a-z0-9_]{1,32}|\d+\.\d+[a-z]?/g);
    if (asciiMatches) {
      for (const tk of asciiMatches) {
        tokens.push(tk);
        if (tk.includes("_")) {
          for (const sub of tk.split("_")) {
            if (sub.length >= 2) tokens.push(sub);
          }
        }
      }
    }
    const cjkSeqs = norm.match(/[\u3040-\u30ff\u4e00-\u9fff]{2,}/g);
    if (cjkSeqs) {
      for (const seq of cjkSeqs) {
        for (let i = 0; i < seq.length - 1; i++) {
          tokens.push(seq.slice(i, i + 2));
        }
      }
    }
    return tokens;
  }

  function buildBm25FromDocs(docs, textFn) {
    const N = docs.length;
    const df = new Map();
    const docTfs = [];
    let totalLen = 0;

    for (const d of docs) {
      const toks = tokenizeForBm25(textFn(d));
      totalLen += toks.length;
      const tf = new Map();
      for (const t of toks) tf.set(t, (tf.get(t) || 0) + 1);
      for (const t of tf.keys()) df.set(t, (df.get(t) || 0) + 1);
      docTfs.push({ len: toks.length, tf });
    }
    return { N, avgdl: totalLen / Math.max(1, N), df, docTfs };
  }

  function scoreBm25(index, qToks, boostFn) {
    if (!index || !index.N) return [];
    const k1 = 1.5, b = 0.75;
    const out = [];
    for (let idx = 0; idx < index.N; idx++) {
      const { len, tf } = index.docTfs[idx];
      let s = 0;
      for (const qt of qToks) {
        const f = tf.get(qt) || 0;
        if (!f) continue;
        const n_q = index.df.get(qt) || 0;
        const idf = Math.log(1 + (index.N - n_q + 0.5) / (n_q + 0.5));
        s += idf * ((f * (k1 + 1)) / (f + k1 * (1 - b + b * (len / index.avgdl))));
      }
      if (boostFn) s += boostFn(idx, s);
      if (s > 0.05) out.push({ idx, s });
    }
    out.sort((a, b2) => b2.s - a.s);
    return out;
  }

  function ensureRagLoaded() {
    if (ragCorpus) return Promise.resolve(ragCorpus);
    if (ragLoadPromise) return ragLoadPromise;
    ragLoadPromise = (async () => {
      const inlineEl = document.getElementById("aoba-rag-inline");
      if (inlineEl) {
        ragCorpus = JSON.parse(inlineEl.textContent);
      } else if (RAG_JSON_URL) {
        const r = await fetch(RAG_JSON_URL);
        ragCorpus = await r.json();
      }
      if (ragCorpus && Array.isArray(ragCorpus.chunks)) {
        bm25Index = buildBm25FromDocs(ragCorpus.chunks, (ch) => ch.title + " " + ch.title + " " + ch.text);
      }
      return ragCorpus;
    })().catch((err) => {
      console.warn("RAG load failed:", err);
      return null;
    });
    return ragLoadPromise;
  }

  function ensureFormulationRagLoaded() {
    if (formulationCorpus) return Promise.resolve(formulationCorpus);
    if (formulationLoadPromise) return formulationLoadPromise;
    formulationLoadPromise = (async () => {
      const inlineEl = document.getElementById("aoba-formulation-inline");
      if (inlineEl) {
        formulationCorpus = JSON.parse(inlineEl.textContent);
      } else if (FORMULATION_RAG_URL) {
        const r = await fetch(FORMULATION_RAG_URL);
        if (r.ok) formulationCorpus = await r.json();
      }
      if (formulationCorpus && Array.isArray(formulationCorpus.chunks)) {
        formulationBm25 = buildBm25FromDocs(
          formulationCorpus.chunks,
          (c) => c.section + " " + c.title + " " + c.title + " " + c.text
        );
      }
      return formulationCorpus;
    })().catch((err) => {
      console.warn("Formulation RAG load failed:", err);
      return null;
    });
    return formulationLoadPromise;
  }

  function ensureCodeIndexLoaded() {
    if (codeIndexCorpus) return Promise.resolve(codeIndexCorpus);
    if (codeIndexLoadPromise) return codeIndexLoadPromise;
    codeIndexLoadPromise = (async () => {
      const inlineEl = document.getElementById("aoba-code-index-inline");
      if (inlineEl) {
        codeIndexCorpus = JSON.parse(inlineEl.textContent);
      } else if (CODE_INDEX_URL) {
        const r = await fetch(CODE_INDEX_URL);
        if (r.ok) codeIndexCorpus = await r.json();
      }
      if (codeIndexCorpus && Array.isArray(codeIndexCorpus.symbols)) {
        codeSymbolBm25 = buildBm25FromDocs(
          codeIndexCorpus.symbols,
          (sym) => sym.path + " " + sym.name + " " + sym.name + " " + sym.signature + " " + sym.doc
        );
      }
      return codeIndexCorpus;
    })().catch((err) => {
      console.warn("AOBA code index load failed:", err);
      return null;
    });
    return codeIndexLoadPromise;
  }

  async function fetchCodeShard(shardKey) {
    if (!shardKey) return null;
    if (codeShardCache.has(shardKey)) return codeShardCache.get(shardKey);
    if (!CODE_SHARD_DIR) return null;
    try {
      const verMap = (codeIndexCorpus && codeIndexCorpus.shard_versions) || {};
      const ver = verMap[shardKey] ? ("?v=" + verMap[shardKey]) : "";
      const r = await fetch(CODE_SHARD_DIR + "/" + shardKey + ".json" + ver);
      if (!r.ok) return null;
      const data = await r.json();
      if (codeShardCache.size >= 8) {
        const firstK = codeShardCache.keys().next().value;
        if (firstK) codeShardCache.delete(firstK);
      }
      codeShardCache.set(shardKey, data);
      return data;
    } catch {
      return null;
    }
  }

  function isCodeOrFormulationQuery(query) {
    const q = String(query || "");
    const wantsCode = /(?:\.py\b|src\/aoba|scripts\/|ソース|コード|実装|関数|クラス|メソッド|引数|変数|カーネル|kernel|cuda|metal|mps|torch|zarr|config|gui|def\s|class\s|[a-z]+_[a-z0-9_]+)/i.test(q);
    const wantsForm = /(?:formulation|定式化|仕様書|正式版|支配方程式|離散化|保存則|境界条件|スキーム|ossp|scvt|mynn|farquhar|eeo|cice|ogcm|enkf|hesm|socioecon|cbam|gemma|wright|社会経済|炭素クラブ)/i.test(q);
    return { wantsCode, wantsForm };
  }

  async function retrieveContext(query, engineKey) {
    await Promise.all([
      ensureRagLoaded(),
      ensureFormulationRagLoaded(),
      ensureCodeIndexLoaded(),
    ]);
    if (!ragCorpus || !bm25Index) return { contextText: "", refs: [] };

    const totalBudget = engineKey === "gemma3-270m"
      ? 2900
      : (engineKey === "gemma3-1b" ? 5000 : 7800);
    let remaining = totalBudget;

    const refs = [];
    const blocks = [];
    const seenSecs = new Set();
    const pushBlock = (txt) => {
      if (!txt || remaining <= 160) return;
      const clipped = txt.length > remaining ? (txt.slice(0, remaining - 20) + "\n...(省略)") : txt;
      blocks.push(clipped);
      remaining -= clipped.length;
    };

    // 1. Pinned context + exact Animation JS implementation source!
    let pinnedSimKey = "";
    if (currentPin) {
      let pinHeader = "【読者が選択中の対象 (" + currentPin.sec_title + " / " + currentPin.target_label + ")】\n" + currentPin.quote;
      if (currentPin.sim_meta) {
        pinnedSimKey = currentPin.sim_meta.simKey || "";
        if (currentPin.sim_meta.paramSummary) {
          pinHeader += "\n現在のスライダー設定値: " + currentPin.sim_meta.paramSummary;
        }
        if (currentPin.sim_meta.readout) {
          pinHeader += "\n現在の診断出力値: " + currentPin.sim_meta.readout;
        }
      }
      pushBlock(pinHeader);
      refs.push({ label: currentPin.target_label, sec_id: currentPin.sec_id });

      const simsMap = ragCorpus.simulations || {};
      const simSpecEntry = (pinnedSimKey && simsMap[pinnedSimKey]) ? simsMap[pinnedSimKey] : null;
      const simCodeStr = simSpecEntry
        ? simSpecEntry.code
        : (currentPin.sim_meta && currentPin.sim_meta.runtimeSource ? currentPin.sim_meta.runtimeSource : "");
      if (simCodeStr) {
        const simCap = Math.min(Math.floor(totalBudget * 0.42), 2600);
        pushBlock(
          "【対話型アニメーションの実装 JavaScript コード (`scripts/aoba_textbook_sims.js` SIM_SPECS[\"" +
          (pinnedSimKey || "active") + "\"]) — 描画色・赤丸マーカー・曲線・数式の厳密な定義】\n```javascript\n" +
          simCodeStr.slice(0, simCap) + "\n```"
        );
      }
    }

    // Also detect unpinned mentions of interactive animations (e.g. "アニメーション 1.1", "対話型アニメーション 6.2", or viewing a section with an animation when asking about "アニメ/赤丸/スライダー")
    if (!pinnedSimKey && ragCorpus.simulations) {
      let matchedSimKey = "";
      const simNumMap = ragCorpus.sim_number_map || {};
      const animMentions = [...query.matchAll(/(?:アニメーション|アニメ)\s*(\d+\.\d+[a-z]?)/g)].map((m) => m[1]);
      for (const ank of animMentions) {
        if (simNumMap[ank]) { matchedSimKey = simNumMap[ank]; break; }
      }
      if (!matchedSimKey && /(?:アニメ|スライダー|赤丸|赤い丸|赤い点|マーカー|プロット|キャンバス)/.test(query)) {
        const secSims = (ragCorpus.section_simulations || {})[currentSecId];
        if (secSims && secSims.length > 0) matchedSimKey = secSims[0];
      }
      if (matchedSimKey && ragCorpus.simulations[matchedSimKey]) {
        const sObj = ragCorpus.simulations[matchedSimKey];
        const simCap = Math.min(Math.floor(totalBudget * 0.36), 2200);
        pushBlock(
          "【" + sObj.label + " (" + sObj.title + ") の JavaScript 実装コード (`scripts/aoba_textbook_sims.js`)】\n```javascript\n" +
          sObj.code.slice(0, simCap) + "\n```"
        );
        if (sObj.sec_id && !seenSecs.has(sObj.sec_id)) {
          seenSecs.add(sObj.sec_id);
          refs.push({ label: sObj.label, sec_id: sObj.sec_id });
        }
      }
    }

    // 2. Explicit equation & figure lookups in Textbook
    const eqMentions = [...query.matchAll(/(?:式\s*)?[（(]?(\d+\.\d+[a-z]?)[）)]?/g)].map((m) => m[1]);
    for (const tag of eqMentions.slice(0, 3)) {
      const eq = ragCorpus.equations[tag];
      if (eq) {
        pushBlock("【教科書 式 (" + tag + ") (" + eq.sec_title + ")】\n$$" + eq.latex + " \\tag{" + tag + "}$$\n解説: " + eq.note);
        refs.push({ label: "式 (" + tag + ")", sec_id: eq.sec_id });
      }
      if (formulationCorpus && formulationCorpus.equations && formulationCorpus.equations[tag]) {
        const feq = formulationCorpus.equations[tag];
        pushBlock("【AOBA正式定式化仕様書 `docs/formulation_ja.md` 式 (" + tag + ") (" + feq.title + ")】\n$$" + feq.latex + "$$");
      }
    }

    const figMentions = [...query.matchAll(/図\s*(\d+(?:\.\d+)*[a-z]?)/gi)].map((m) => m[1]);
    for (const fk of figMentions.slice(0, 2)) {
      const fg = ragCorpus.figures[fk];
      if (fg) {
        pushBlock("【" + fg.label + " (" + fg.sec_title + ")】\nキャプション: " + fg.caption);
        refs.push({ label: fg.label, sec_id: fg.sec_id });
      }
    }

    const qToks = tokenizeForBm25(query + (currentPin ? " " + currentPin.quote.slice(0, 120) : ""));
    const { wantsCode, wantsForm } = isCodeOrFormulationQuery(query);

    // 3. AOBA Python / CUDA / Metal Source Code RAG (`aoba_code_index.json` + lazy `aoba_src/<shard>.json`)
    if (codeIndexCorpus && codeSymbolBm25) {
      const symHits = scoreBm25(codeSymbolBm25, qToks, (idx) => {
        const sym = codeIndexCorpus.symbols[idx];
        let bonus = 0;
        if (query.toLowerCase().includes(sym.name.toLowerCase())) bonus += 12.0;
        const modBase = sym.path.split("/").pop().replace(/\.py$/, "");
        if (query.toLowerCase().includes(modBase.toLowerCase())) bonus += 9.0;
        return bonus;
      });
      const topCodeCount = wantsCode ? 3 : (symHits.length > 0 && symHits[0].s >= 10.5 ? 1 : 0);
      for (const hit of symHits.slice(0, topCodeCount)) {
        const sym = codeIndexCorpus.symbols[hit.idx];
        let codeSnippet = "";
        const shardData = await fetchCodeShard(sym.shard);
        if (shardData && shardData.items && shardData.items[sym.id]) {
          codeSnippet = shardData.items[sym.id].code || "";
        }
        const maxCodeChars = Math.min(wantsCode ? 1600 : 900, Math.floor(remaining * 0.45));
        if (codeSnippet) {
          pushBlock(
            "【AOBA 実装ソースコード `" + sym.path + "` (L" + sym.lineno + " `" + sym.signature + "`)】\n```python\n" +
            codeSnippet.slice(0, Math.max(360, maxCodeChars)) + "\n```"
          );
        } else {
          pushBlock(
            "【AOBA 実装モジュール索引 `" + sym.path + "` (L" + sym.lineno + ")】\n`" + sym.signature + "`\n" + (sym.doc || "")
          );
        }
      }
    }

    // 4. AOBA Official Formulation Specification RAG (`docs/formulation_ja.md`)
    if (formulationCorpus && formulationBm25) {
      const formHits = scoreBm25(formulationBm25, qToks, () => (wantsForm ? 2.5 : 0));
      const topFormCount = (wantsForm || wantsCode) ? 2 : (formHits.length > 0 && formHits[0].s >= 8.5 ? 1 : 0);
      for (const fh of formHits.slice(0, topFormCount)) {
        const fch = formulationCorpus.chunks[fh.idx];
        const maxFormChars = Math.min(wantsForm ? 1500 : 950, Math.floor(remaining * 0.42));
        if (maxFormChars < 240) break;
        pushBlock(
          "【AOBA 正式定式化仕様書 (`docs/formulation_ja.md` — " + fch.title + ")】\n" +
          fch.text.slice(0, maxFormChars)
        );
      }
    }

    // 5. Textbook chapter/section BM25 chunks
    const tbScores = scoreBm25(bm25Index, qToks, (idx) => {
      const ch = ragCorpus.chunks[idx];
      if (currentPin && ch.sec_id === currentPin.sec_id) return 8.0;
      if (ch.sec_id === currentSecId) return 3.2;
      return 0;
    });

    for (const item of tbScores.slice(0, 3)) {
      if (remaining <= 320) break;
      const ch = ragCorpus.chunks[item.idx];
      const snippet = ch.text.slice(0, Math.min(1800, remaining - 80));
      if (!snippet) continue;
      pushBlock("【教科書本文抜粋: " + ch.title + "】\n" + snippet);
      if (!seenSecs.has(ch.sec_id)) {
        seenSecs.add(ch.sec_id);
        refs.push({ label: ch.title.slice(0, 24), sec_id: ch.sec_id });
      }
    }

    return { contextText: blocks.join("\n\n"), refs: refs.slice(0, 5) };
  }

  function rasterizeImgToPngDataUrl(imgEl, maxDim = 1120) {
    return new Promise((resolve) => {
      try {
        const isCanvas = Boolean(imgEl && imgEl.tagName === "CANVAS" && imgEl.width > 0 && imgEl.height > 0);
        const isImg = Boolean(imgEl && imgEl.tagName === "IMG" && imgEl.complete && imgEl.naturalWidth > 0);
        if (!isCanvas && !isImg) return resolve(null);
        const w0 = isCanvas ? imgEl.width : (imgEl.naturalWidth || 1200);
        const h0 = isCanvas ? imgEl.height : (imgEl.naturalHeight || 675);
        const scale = Math.min(1, maxDim / Math.max(w0, h0));
        const w = Math.max(64, Math.round(w0 * scale));
        const h = Math.max(64, Math.round(h0 * scale));
        const canvas = document.createElement("canvas");
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext("2d");
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, w, h);
        ctx.drawImage(imgEl, 0, 0, w, h);
        resolve(canvas.toDataURL("image/png"));
      } catch (e) {
        console.warn("SVG rasterize fallback:", e);
        resolve(null);
      }
    });
  }

  function setModelStatus(state, text, pct) {
    const dot = document.getElementById("modelStatusDot");
    const lbl = document.getElementById("modelStatusText");
    const wrap = document.getElementById("dlProgressWrap");
    const bar = document.getElementById("dlProgressBar");
    dot.className = "status-dot" + (state ? " " + state : "");
    lbl.textContent = text;
    if (typeof pct === "number" && pct >= 0 && pct < 100) {
      wrap.classList.add("visible");
      bar.style.width = Math.round(pct) + "%";
    } else {
      wrap.classList.remove("visible");
    }
  }

  function getEngineHumanName(engineKey) {
    if (engineKey === "gemma4-e2b") return "Gemma 4 E2B";
    if (engineKey === "gemma3-270m") return "Gemma 3 270M";
    if (engineKey === "gemma3-1b") return "Gemma 3 1B";
    return engineKey;
  }

  function onEngineChange() {
    const val = document.getElementById("gemmaEngineSelect").value;
    document.getElementById("ollamaCfgRow").classList.toggle("visible", val === "ollama");
    const visWrap = document.getElementById("chatVisionToggleWrap");
    if (visWrap) {
      const canVis = currentPin && (currentPin.target_type === "figure" || currentPin.target_type === "simulation") && currentPin.img_el && val === "gemma4-e2b";
      visWrap.style.display = canVis ? "inline-flex" : "none";
    }
    if (IS_APPLE_MOBILE && val === "gemma4-e2b") {
      setModelStatus("loading", "モバイル端末では軽量な Gemma 3 1B / 270M の利用を推奨します");
      return;
    }
    if (loadedEngineKey && loadedEngineKey !== val) {
      const btn = document.getElementById("btnLoadModel");
      if (btn) btn.textContent = "AI切替";
      setModelStatus("", "モデル切替済み（「AI切替」または質問送信で読み込みます）");
    }
  }

  function createMainThreadBridge() {
    const listeners = new Set();
    const emit = (data) => {
      const ev = { data };
      for (const fn of Array.from(listeners)) {
        try { fn(ev); } catch (e) { console.error(e); }
      }
    };
    let tf = null, retainedMainTfjsBlobUrl = null, engineKind = null, processor = null, tokenizer = null, model = null, stopCriteria = null;
    function resolveMainWasmDistPrefix(onnxEnv) {
      const wp = onnxEnv && onnxEnv.wasm && onnxEnv.wasm.wasmPaths;
      if (typeof wp === "string" && wp.length > 0 && !wp.startsWith("blob:")) {
        return wp.endsWith("/") ? wp : (wp + "/");
      }
      if (wp && typeof wp === "object" && typeof wp.mjs === "string" && !wp.mjs.startsWith("blob:")) {
        const idx = wp.mjs.lastIndexOf("/");
        if (idx > 0) return wp.mjs.slice(0, idx + 1);
      }
      if (typeof TFJS_URL === "string" && !TFJS_URL.startsWith(".") && !TFJS_URL.startsWith("/")) {
        const clean = TFJS_URL.replace(/\/+$/, "");
        return clean.endsWith("/dist") ? (clean + "/") : (clean + "/dist/");
      }
      return "";
    }
    function configureMainWebGpuEnv(tfMod) {
      if (!tfMod || !tfMod.env) return;
      tfMod.env.useWasmCache = false;
      tfMod.env.allowLocalModels = false;
      const onnxEnv = tfMod.env.backends && tfMod.env.backends.onnx;
      if (onnxEnv && onnxEnv.wasm) {
        onnxEnv.wasm.proxy = false;
        onnxEnv.wasm.numThreads = 1;
        const distPrefix = resolveMainWasmDistPrefix(onnxEnv);
        const wp = onnxEnv.wasm.wasmPaths;
        if (distPrefix && typeof WebAssembly === "object" && "Suspending" in WebAssembly) {
          onnxEnv.wasm.wasmPaths = {
            mjs: distPrefix + "ort-wasm-simd-threaded.jspi.mjs",
            wasm: distPrefix + "ort-wasm-simd-threaded.jspi.wasm",
          };
        } else if (distPrefix && ((typeof wp === "string" && wp.startsWith("blob:")) || (wp && typeof wp === "object" && typeof wp.mjs === "string" && wp.mjs.startsWith("blob:")))) {
          onnxEnv.wasm.wasmPaths = distPrefix;
        }
      }
    }
    async function verifyAndLoadMainTfjs() {
      if (TFJS_EXPECTED_SHA384) {
        const resp = await fetch(TFJS_URL);
        if (!resp.ok) throw new Error("Transformers.js 取得失敗 (" + resp.status + ")");
        const buf = await resp.arrayBuffer();
        const hashBuf = await crypto.subtle.digest("SHA-384", buf);
        const bytes = new Uint8Array(hashBuf);
        let bin = "";
        for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
        if ("sha384-" + btoa(bin) !== TFJS_EXPECTED_SHA384) {
          throw new Error("Transformers.js の SHA-384 整合性検証に失敗しました。");
        }
        if (!retainedMainTfjsBlobUrl) {
          retainedMainTfjsBlobUrl = URL.createObjectURL(new Blob([buf], { type: "application/javascript" }));
        }
        return await import(retainedMainTfjsBlobUrl);
      }
      return await import(TFJS_URL);
    }
    const reportProgress = (info) => {
      if (!info) return;
      if (info.status === "progress") {
        const fname = (info.file || "").split("/").pop();
        emit({ type: "progress", file: fname, progress: info.progress || 0 });
      } else if (info.status === "initiate" || info.status === "download") {
        const fname = (info.file || "").split("/").pop();
        emit({ type: "status", text: fname ? (fname + " を取得中...") : "モデルを準備中..." });
      }
    };
    async function loadEngine(engineKey) {
      if (model && engineKind === engineKey) {
        emit({ type: "ready", engineKey });
        return;
      }
      if (!tf) {
        emit({ type: "status", text: "Transformers.js v4.3.2 を読み込み中 (オフライン直接モード)..." });
        tf = await verifyAndLoadMainTfjs();
        configureMainWebGpuEnv(tf);
      }
      if (tf.InterruptableStoppingCriteria) stopCriteria = new tf.InterruptableStoppingCriteria();
      if (model && typeof model.dispose === "function") {
        try { await model.dispose(); } catch {}
      }
      model = null; processor = null; tokenizer = null;
      if (engineKey === "gemma4-e2b") {
        const mid = "onnx-community/gemma-4-E2B-it-ONNX";
        emit({ type: "status", text: "Gemma 4 E2B プロセッサを初期化中..." });
        processor = await tf.AutoProcessor.from_pretrained(mid, { progress_callback: reportProgress });
        emit({ type: "status", text: "Gemma 4 E2B (q4f16 WebGPU) をロード中..." });
        model = await tf.Gemma4ForConditionalGeneration.from_pretrained(mid, {
          dtype: "q4f16", device: "webgpu", progress_callback: reportProgress,
        });
      } else {
        const is270m = engineKey === "gemma3-270m";
        const mid = is270m ? "onnx-community/gemma-3-270m-it-ONNX" : "onnx-community/gemma-3-1b-it-ONNX-GQA";
        const label = is270m ? "Gemma 3 270M" : "Gemma 3 1B";
        emit({ type: "status", text: label + " トークナイザを初期化中..." });
        tokenizer = await tf.AutoTokenizer.from_pretrained(mid, { progress_callback: reportProgress });
        emit({ type: "status", text: label + " (q4f16 WebGPU) をロード中..." });
        model = await tf.AutoModelForCausalLM.from_pretrained(mid, {
          dtype: "q4f16", device: "webgpu", progress_callback: reportProgress,
        });
      }
      engineKind = engineKey;
      emit({ type: "ready", engineKey });
    }
    async function runGenerate(payload) {
      const { engineKey, messages, imageDataUrl, enableThinking, maxNewTokens } = payload;
      await loadEngine(engineKey);
      if (stopCriteria) stopCriteria.reset();
      let fullText = "";
      const tok = processor ? processor.tokenizer : tokenizer;
      const streamer = new tf.TextStreamer(tok, {
        skip_prompt: true,
        skip_special_tokens: false,
        callback_function: (chunk) => {
          fullText += chunk;
          emit({ type: "token", chunk, fullText });
        },
      });
      let inputs;
      if (engineKind === "gemma4-e2b") {
        let imgObj = null;
        const formattedMsgs = messages.map((m, idx) => {
          if (idx === messages.length - 1 && m.role === "user" && imageDataUrl) {
            return { role: "user", content: [{ type: "image" }, { type: "text", text: m.content }] };
          }
          return { role: m.role, content: m.content };
        });
        if (imageDataUrl && tf.load_image) imgObj = await tf.load_image(imageDataUrl);
        const prompt = processor.apply_chat_template(formattedMsgs, {
          enable_thinking: Boolean(enableThinking),
          add_generation_prompt: true,
        });
        inputs = imgObj
          ? await processor(prompt, imgObj, null, { add_special_tokens: false })
          : await processor(prompt, null, null, { add_special_tokens: false });
      } else {
        inputs = tokenizer.apply_chat_template(messages, { add_generation_prompt: true, return_dict: true });
      }
      const genOpts = { ...inputs, max_new_tokens: maxNewTokens || 640, do_sample: false, streamer };
      if (stopCriteria) genOpts.stopping_criteria = [stopCriteria];
      await model.generate(genOpts);
      emit({ type: "done", fullText });
    }
    return {
      addEventListener(type, fn) { if (type === "message") listeners.add(fn); },
      removeEventListener(type, fn) { if (type === "message") listeners.delete(fn); },
      postMessage(msg) {
        (async () => {
          try {
            if (msg.type === "init") await loadEngine(msg.engineKey);
            else if (msg.type === "generate") await runGenerate(msg);
            else if (msg.type === "stop" && stopCriteria) stopCriteria.interrupt();
          } catch (err) {
            emit({ type: "error", message: err && err.message ? err.message : String(err) });
          }
        })();
      },
    };
  }

  function ensureWorker() {
    if (llmWorker) return llmWorker;
    if (window.location.protocol !== "file:") {
      try {
        if (WORKER_SCRIPT_URL) {
          llmWorker = new Worker(WORKER_SCRIPT_URL, { type: "module" });
          return llmWorker;
        }
        const blob = new Blob([GEMMA_WORKER_SOURCE], { type: "application/javascript" });
        llmWorker = new Worker(URL.createObjectURL(blob), { type: "module" });
        return llmWorker;
      } catch (e) {
        console.warn("Module Worker blocked; falling back to main-thread WebGPU bridge:", e);
      }
    }
    llmWorker = createMainThreadBridge();
    return llmWorker;
  }

  async function initSelectedEngine() {
    let engineKey = document.getElementById("gemmaEngineSelect").value;
    const btn = document.getElementById("btnLoadModel");

    if (IS_APPLE_MOBILE && engineKey === "gemma4-e2b") {
      const proceed = confirm(
        "モバイル端末ではメモリ上限により Gemma 4 E2B の読み込み時にページが再読み込みされる場合があります。\n" +
        "「キャンセル」を押すと軽量な Gemma 3 1B に切り替えて起動します。このまま続行しますか？"
      );
      if (!proceed) {
        engineKey = "gemma3-1b";
        document.getElementById("gemmaEngineSelect").value = engineKey;
      }
    }

    if (engineKey === "ollama") {
      let base;
      try {
        base = validateLoopbackOllamaUrl(document.getElementById("ollamaUrlInput").value);
      } catch (urlErr) {
        setModelStatus("error", urlErr.message);
        return;
      }
      setModelStatus("loading", "ローカル Ollama を確認中...");
      try {
        const r = await fetch(base + "/api/tags");
        if (!r.ok) throw new Error("Status " + r.status);
        const data = await r.json();
        const names = (data.models || []).map((m) => m.name);
        if (names.length > 0) {
          const gemmaHit = names.find((n) => /gemma/i.test(n));
          if (gemmaHit) document.getElementById("ollamaModelInput").value = gemmaHit;
        }
        loadedEngineKey = "ollama";
        setModelStatus("ready", "Ollama 接続完了 (" + document.getElementById("ollamaModelInput").value + ")");
      } catch {
        setModelStatus("error", "Ollama 未接続（" + getSafeOllamaOriginHint() + " を確認）");
      }
      return;
    }

    if (!navigator.gpu) {
      setModelStatus("error", "このブラウザは WebGPU 非対応です（Chrome / Edge / Safari 最新版をご利用ください）");
      return;
    }

    const worker = ensureWorker();
    btn.disabled = true;
    setModelStatus("loading", "WebGPU モデルを初期化しています...", 2);

    return new Promise((resolve, reject) => {
      const handler = (ev) => {
        const d = ev.data || {};
        if (d.type === "progress") {
          setModelStatus("loading", (d.file || "weights") + " を取得中 (" + Math.round(d.progress) + "%)", d.progress);
        } else if (d.type === "status") {
          setModelStatus("loading", d.text, 8);
        } else if (d.type === "ready") {
          worker.removeEventListener("message", handler);
          loadedEngineKey = d.engineKey;
          btn.disabled = false;
          btn.textContent = "準備完了";
          setModelStatus("ready", getEngineHumanName(d.engineKey) + " 準備完了");
          resolve();
        } else if (d.type === "error") {
          worker.removeEventListener("message", handler);
          btn.disabled = false;
          const hint = (IS_APPLE_MOBILE && engineKey !== "gemma3-270m")
            ? "（メモリ不足の場合は「Gemma 3 270M 超軽量」をお試しください）"
            : "";
          setModelStatus("error", "エラー: " + d.message + hint);
          reject(new Error(d.message + hint));
        }
      };
      worker.addEventListener("message", handler);
      worker.postMessage({ type: "init", engineKey });
    });
  }

  function stripSpecialAndSplitThought(rawText) {
    let txt = String(rawText || "");
    let thought = "";
    const thMatch = txt.match(/<\|channel>thought\n([\s\S]*?)(?:<channel\|>|$)/);
    if (thMatch) {
      thought = thMatch[1].trim();
      if (txt.includes("<channel|>")) {
        txt = txt.replace(/<\|channel>thought\n[\s\S]*?<channel\|>/, "");
      } else {
        txt = "";
      }
    }
    txt = txt.replace(/<\|?(?:turn|bos|eos|end_of_turn|start_of_turn|eot_id)[^>]*\|?>/g, "").trim();
    return { thought, answer: txt };
  }

  function scrollToEquationOrSection(target) {
    if (!target) return;
    navigateToAnchorOrEquation(target, true);
  }

  function renderRichReplyHtml(rawText) {
    const { thought, answer } = stripSpecialAndSplitThought(rawText);
    const mathSlots = [];

    let work = escHtml(answer);
    work = work.replace(/\$\$([\s\S]+?)\$\$/g, (_, tex) => {
      const idx = mathSlots.length;
      mathSlots.push({ tex, display: true });
      return "@@MATH_" + idx + "@@";
    });
    work = work.replace(/\$([^\$\n]+?)\$/g, (_, tex) => {
      const idx = mathSlots.length;
      mathSlots.push({ tex, display: false });
      return "@@MATH_" + idx + "@@";
    });

    work = work.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, "<pre><code>$2</code></pre>");
    work = work.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    work = work.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");

    work = work.replace(/式\s*\((\d+\.\d+[a-z]?)\)/g, (_, tag) => {
      return '<a href="#eq-' + tag + '" class="rag-chip" data-jump-target="' + tag + '">式 (' + tag + ')</a>';
    });

    const paras = work.split(/\n{2,}/).map((p) => "<p>" + p.replace(/\n/g, "<br>") + "</p>").join("");

    let finalHtml = paras.replace(/@@MATH_(\d+)@@/g, (_, iStr) => {
      const slot = mathSlots[Number(iStr)];
      const rawTex = slot.tex
        .replace(/&amp;/g, "&")
        .replace(/&lt;/g, "<")
        .replace(/&gt;/g, ">")
        .replace(/&quot;/g, '"');
      if (window.katex) {
        try {
          return window.katex.renderToString(rawTex, {
            displayMode: slot.display,
            throwOnError: false,
            strict: false,
            trust: false,
            maxExpand: 500,
            maxSize: 20,
          });
        } catch {
          return "<code>" + slot.tex + "</code>";
        }
      }
      return slot.display ? "<pre><code>" + slot.tex + "</code></pre>" : "<code>" + slot.tex + "</code>";
    });

    if (thought) {
      finalHtml = '<details class="ai-thought"><summary>思考プロセスを表示</summary><p>' + escHtml(thought).replace(/\n/g, "<br>") + "</p></details>" + finalHtml;
    }
    return { html: finalHtml || "<p>...</p>", cleanAnswer: answer };
  }

  function stopGeneration() {
    if (llmWorker) llmWorker.postMessage({ type: "stop" });
    if (abortOllamaCtrl) abortOllamaCtrl.abort();
  }

  function clearChatHistory() {
    chatHistory = [];
    const box = document.getElementById("chatMessages");
    box.textContent = "";
    const msg = document.createElement("div");
    msg.className = "chat-msg assistant";
    const p = document.createElement("p");
    p.textContent = "会話履歴をクリアしました。教科書本文・数式・対話型アニメーション・AOBAソースコード・定式化仕様書について質問できます。";
    msg.appendChild(p);
    box.appendChild(msg);
  }

  async function handleSendChat() {
    if (isGenerating) return;
    const inp = document.getElementById("chatInput");
    const userQ = inp.value.trim().slice(0, 2000);
    if (!userQ) return;

    await ensureKatexJsLoaded();

    let engineKey = document.getElementById("gemmaEngineSelect").value;
    const enableThinking = document.getElementById("gemmaThinkToggle").checked;
    const pinSnap = currentPin ? Object.assign({}, currentPin) : null;
    const useVision = Boolean(
      pinSnap &&
      (pinSnap.target_type === "figure" || pinSnap.target_type === "simulation") &&
      pinSnap.img_el &&
      engineKey === "gemma4-e2b" &&
      document.getElementById("chatVisionCheck").checked
    );

    inp.value = "";
    const msgBox = document.getElementById("chatMessages");

    const userDiv = document.createElement("div");
    userDiv.className = "chat-msg user";
    if (pinSnap) {
      const pinNoteEl = document.createElement("div");
      pinNoteEl.style.cssText = "font-size:0.72rem;color:#0f766e;margin-bottom:4px;";
      pinNoteEl.textContent = "📌 " + pinSnap.target_label;
      userDiv.appendChild(pinNoteEl);
    }
    const userPara = document.createElement("p");
    userPara.style.whiteSpace = "pre-wrap";
    userPara.textContent = userQ;
    userDiv.appendChild(userPara);
    msgBox.appendChild(userDiv);

    const botDiv = document.createElement("div");
    botDiv.className = "chat-msg assistant";
    const botBody = document.createElement("div");
    const initP = document.createElement("p");
    initP.textContent = "教科書・アニメーションコード・AOBA定式化/実装インデックスを検索中...";
    botBody.appendChild(initP);
    botDiv.appendChild(botBody);
    msgBox.appendChild(botDiv);
    msgBox.scrollTop = msgBox.scrollHeight;

    const { contextText, refs } = await retrieveContext(userQ, engineKey);
    let imageDataUrl = null;
    if (useVision) {
      imageDataUrl = await rasterizeImgToPngDataUrl(pinSnap.img_el);
    }

    const sysPrompt =
      "あなたは地球システムモデル教科書『地球システムモデル入門 — AOBA で学ぶ気候・生態系・物質循環の数理と実装』および地球システムモデル AOBA の専門AIチューター（Gemma）です。\n" +
      "以下の【参照コンテキスト】（教科書本文・数式、対話型アニメーションの JavaScript 実装コード `scripts/aoba_textbook_sims.js`、AOBA 正式定式化仕様書 `docs/formulation_ja.md`、AOBA Python/GPU ソースコード `src/aoba/*.py`）に厳密に基づいて、日本語で分かりやすく正確に回答してください。\n" +
      "・アニメーションの描画要素（赤い丸マーカー、曲線、スライダー変数など）に関する質問では、渡された JavaScript 実装コード（`draw` / `step` 内の変数と座標対応）を根拠に正確に説明してください。\n" +
      "・AOBA のソースコードや定式化の質問では、該当ファイル名（例: `src/aoba/...`）や関数・クラス名、式番号（例: 式 (8.111)）を明記し、数式は $...$ または $$...$$ の LaTeX 記法で記述してください。コンテキストにない事項を推測で断定しないでください。\n\n" +
      "【参照コンテキスト】\n" + (contextText || "（該当抜粋なし）");

    const messages = [
      { role: "system", content: sysPrompt },
      ...chatHistory.slice(-4),
      { role: "user", content: userQ },
    ];

    isGenerating = true;
    document.getElementById("btnSendChat").style.display = "none";
    document.getElementById("btnStopChat").style.display = "inline-block";

    let finalCleanAnswer = "";

    try {
      if (engineKey === "ollama") {
        const base = validateLoopbackOllamaUrl(document.getElementById("ollamaUrlInput").value);
        const modelName = document.getElementById("ollamaModelInput").value.trim().slice(0, 80) || "gemma4:e4b";
        abortOllamaCtrl = new AbortController();
        setModelStatus("loading", "Ollama (" + modelName + ") で推論中...");
        const resp = await fetch(base + "/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: modelName, messages, stream: true }),
          signal: abortOllamaCtrl.signal,
        });
        if (!resp.ok) throw new Error("Ollama Status " + resp.status);
        const reader = resp.body.getReader();
        const dec = new TextDecoder();
        let acc = "";
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          const lines = dec.decode(value, { stream: true }).split("\n").filter(Boolean);
          for (const ln of lines) {
            try {
              const obj = JSON.parse(ln);
              if (obj.message && obj.message.content) {
                acc += obj.message.content;
                const rendered = renderRichReplyHtml(acc);
                botBody.innerHTML = rendered.html;
                finalCleanAnswer = rendered.cleanAnswer;
                msgBox.scrollTop = msgBox.scrollHeight;
              }
            } catch {}
          }
        }
        setModelStatus("ready", "Ollama (" + modelName + ") 準備完了");
      } else {
        if (loadedEngineKey !== engineKey) {
          botBody.textContent = "";
          const lp = document.createElement("p");
          lp.textContent = "初回モデルロードを実行中です（上部プログレスバーをご覧ください）...";
          botBody.appendChild(lp);
          await initSelectedEngine();
          engineKey = document.getElementById("gemmaEngineSelect").value;
        }
        const worker = ensureWorker();
        if (!worker) throw new Error("WebGPU 推論エンジンを起動できませんでした。");
        botBody.textContent = "";
        const tp = document.createElement("p");
        tp.textContent = "Gemma が思考中...";
        botBody.appendChild(tp);

        await new Promise((resolve, reject) => {
          const onMsg = (ev) => {
            const d = ev.data || {};
            if (d.type === "token") {
              const rendered = renderRichReplyHtml(d.fullText);
              botBody.innerHTML = rendered.html;
              finalCleanAnswer = rendered.cleanAnswer;
              msgBox.scrollTop = msgBox.scrollHeight;
            } else if (d.type === "done") {
              worker.removeEventListener("message", onMsg);
              const rendered = renderRichReplyHtml(d.fullText);
              botBody.innerHTML = rendered.html;
              finalCleanAnswer = rendered.cleanAnswer;
              resolve();
            } else if (d.type === "error") {
              worker.removeEventListener("message", onMsg);
              reject(new Error(d.message));
            }
          };
          worker.addEventListener("message", onMsg);
          worker.postMessage({
            type: "generate",
            engineKey,
            messages,
            imageDataUrl,
            enableThinking,
            maxNewTokens: engineKey === "gemma3-270m" ? 448 : (enableThinking ? 1024 : 640),
          });
        });
      }

      if (finalCleanAnswer) {
        chatHistory.push({ role: "user", content: userQ });
        chatHistory.push({ role: "assistant", content: finalCleanAnswer });
      }

      if (refs.length > 0) {
        const chipRow = document.createElement("div");
        chipRow.className = "chat-rag-chips";
        for (const rf of refs) {
          const safeId = sanitizeSecId(rf.sec_id);
          if (!safeId) continue;
          const a = document.createElement("a");
          a.href = "#" + safeId;
          a.className = "rag-chip";
          a.setAttribute("data-jump-target", safeId);
          a.textContent = "📖 " + rf.label;
          chipRow.appendChild(a);
        }
        botDiv.appendChild(chipRow);
      }

      const actRow = document.createElement("div");
      actRow.className = "chat-msg-actions";
      const btnToFb = document.createElement("button");
      btnToFb.type = "button";
      btnToFb.className = "chat-mini-btn";
      btnToFb.textContent = "📝 この疑問・改善点を要望トレイに記録";
      btnToFb.addEventListener("click", () => {
        const secId = pinSnap ? pinSnap.sec_id : currentSecId;
        const secTitle = pinSnap ? pinSnap.sec_title : currentSecTitle;
        openFeedbackModal({
          target_type: pinSnap ? pinSnap.target_type : "chat",
          sec_id: secId,
          sec_title: secTitle,
          target_label: pinSnap ? pinSnap.target_label : "AI質問からの改善提案",
          quote: pinSnap ? pinSnap.quote : "",
          fig_src: pinSnap ? pinSnap.fig_src : "",
          prefill_comment: "【読者の疑問】" + userQ + "\n【改善要望メモ】この点について本文または図解で補足があると分かりやすい。",
          chat_context: "Q: " + userQ + "\nA: " + finalCleanAnswer.slice(0, 700)
        });
      });
      actRow.appendChild(btnToFb);
      botDiv.appendChild(actRow);
    } catch (err) {
      if (err && err.name === "AbortError") {
        const abP = document.createElement("p");
        const em = document.createElement("em");
        em.textContent = "（生成を停止しました）";
        abP.appendChild(em);
        botBody.appendChild(abP);
      } else {
        botBody.textContent = "";
        const errP = document.createElement("p");
        errP.style.color = "#dc2626";
        errP.textContent = "推論エラー: " + (err && err.message ? err.message : String(err));
        botBody.appendChild(errP);
      }
    } finally {
      isGenerating = false;
      document.getElementById("btnSendChat").style.display = "inline-block";
      document.getElementById("btnStopChat").style.display = "none";
      msgBox.scrollTop = msgBox.scrollHeight;
    }
  }

  document.getElementById("chatInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      handleSendChat();
    }
  });

  function loadCart() {
    try {
      const raw = localStorage.getItem(CART_STORAGE_KEY);
      const arr = raw ? JSON.parse(raw) : [];
      return Array.isArray(arr) ? arr.slice(0, 25) : [];
    } catch {
      return [];
    }
  }

  function saveCart(items) {
    try {
      localStorage.setItem(CART_STORAGE_KEY, JSON.stringify(items.slice(0, 25)));
    } catch {}
    renderCart();
  }

  const TYPE_BADGES = {
    prose: "本文記述",
    equation: "数式・記号",
    figure: "図版・プロット",
    simulation: "対話型アニメーション",
    chat: "AI質問からの気づき",
    general: "全体・その他",
  };

  function renderCart() {
    const items = loadCart();
    const n = items.length;
    document.getElementById("tabFbCount").textContent = String(n);
    const topBadge = document.getElementById("topFbCountBadge");
    if (topBadge) {
      topBadge.textContent = String(n);
      topBadge.classList.toggle("empty", n === 0);
    }

    const listEl = document.getElementById("fbCartList");
    listEl.textContent = "";

    if (n === 0) {
      const emptyBox = document.createElement("div");
      emptyBox.style.cssText = "padding:22px 12px;text-align:center;color:#64748b;font-size:0.81rem;line-height:1.7;white-space:pre-line;";
      emptyBox.textContent =
        "まだ改善要望メモはありません。\n" +
        "・本文をドラッグ選択して「📝 改善要望メモ」\n" +
        "・各式や各図の右上の「📝 改善要望」\n" +
        "・Gemma チャット回答下の「📝 要望トレイに記録」\n" +
        "から気になった箇所を溜めておき、最後にまとめて GitHub へ送信できます。";
      listEl.appendChild(emptyBox);
      return;
    }

    items.forEach((it, idx) => {
      const card = document.createElement("div");
      card.className = "fb-card";

      const head = document.createElement("div");
      head.className = "fb-card-head";

      const tagSpan = document.createElement("span");
      tagSpan.className = "fb-type-tag";
      tagSpan.textContent = TYPE_BADGES[it.target_type] || TYPE_BADGES.general;
      head.appendChild(tagSpan);

      const safeSec = sanitizeSecId(it.sec_id);
      const locTxt = (String(it.sec_title || "該当節")) + (it.target_label ? (" / " + String(it.target_label)) : "");
      const secLink = document.createElement("a");
      secLink.className = "fb-sec-link";
      secLink.href = safeSec ? ("#" + safeSec) : "#";
      secLink.title = locTxt;
      secLink.textContent = locTxt;
      head.appendChild(secLink);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "chat-mini-btn";
      delBtn.textContent = "削除";
      delBtn.addEventListener("click", () => {
        const cur = loadCart();
        cur.splice(idx, 1);
        saveCart(cur);
      });
      head.appendChild(delBtn);
      card.appendChild(head);

      if (it.quote) {
        const qDiv = document.createElement("div");
        qDiv.className = "fb-quote";
        qDiv.textContent = String(it.quote);
        card.appendChild(qDiv);
      }

      const ta = document.createElement("textarea");
      ta.className = "fb-comment-edit";
      ta.maxLength = 2500;
      ta.placeholder = "改善要望の内容";
      ta.value = String(it.comment || "");
      ta.addEventListener("change", () => {
        const cur = loadCart();
        if (cur[idx]) {
          cur[idx].comment = ta.value.slice(0, 2500);
          try { localStorage.setItem(CART_STORAGE_KEY, JSON.stringify(cur)); } catch {}
        }
      });
      card.appendChild(ta);

      listEl.appendChild(card);
    });
  }

  function openFeedbackModal(item) {
    pendingModalItem = item;
    const info = document.getElementById("fbModalTargetInfo");
    const ta = document.getElementById("fbModalComment");
    info.textContent = "";

    const headStrong = document.createElement("strong");
    headStrong.textContent =
      "[" + (TYPE_BADGES[item.target_type] || "メモ") + "] " +
      (item.sec_title || "") +
      (item.target_label ? (" — " + item.target_label) : "");
    info.appendChild(headStrong);

    if (item.quote) {
      info.appendChild(document.createElement("br"));
      const qSpan = document.createElement("span");
      qSpan.style.color = "#475569";
      qSpan.textContent = "“" + String(item.quote).slice(0, 220) + "”";
      info.appendChild(qSpan);
    }

    ta.value = item.prefill_comment || "";
    document.getElementById("fbModalBackdrop").classList.add("active");
    setTimeout(() => ta.focus(), 20);
  }

  function openManualFeedbackModal() {
    openFeedbackModal({
      target_type: "general",
      sec_id: currentSecId,
      sec_title: currentSecTitle,
      target_label: "閲覧中の節への要望",
      quote: "",
      fig_src: ""
    });
  }

  function closeFeedbackModal() {
    pendingModalItem = null;
    document.getElementById("fbModalBackdrop").classList.remove("active");
  }

  function confirmAddFeedbackModal() {
    if (!pendingModalItem) return;
    const comment = document.getElementById("fbModalComment").value.trim().slice(0, 2500);
    if (!comment) {
      document.getElementById("fbModalComment").focus();
      return;
    }
    const cur = loadCart();
    if (cur.length >= 25) {
      alert("一度に保持できる要望メモは最大 25 件です。先に送信または不要な項目を削除してください。");
      return;
    }
    cur.push({
      target_type: pendingModalItem.target_type || "prose",
      sec_id: sanitizeSecId(pendingModalItem.sec_id || currentSecId),
      sec_title: String(pendingModalItem.sec_title || currentSecTitle).slice(0, 180),
      target_label: String(pendingModalItem.target_label || "").slice(0, 140),
      quote: String(pendingModalItem.quote || "").slice(0, 1500),
      fig_src: String(pendingModalItem.fig_src || "").slice(0, 240),
      chat_context: String(pendingModalItem.chat_context || "").slice(0, 1800),
      comment,
      added_at: new Date().toISOString()
    });
    saveCart(cur);
    closeFeedbackModal();
    toggleAssistDrawer(true, "feedback");
  }

  function clearAllFeedback() {
    const hasCart = loadCart().length > 0;
    let hasSavedName = false;
    try { hasSavedName = Boolean(localStorage.getItem(REPORTER_STORAGE_KEY)); } catch {}
    if (!hasCart && !hasSavedName) return;
    if (confirm("要望トレイ内の下書き（および記憶した投稿者名）をすべて削除しますか？")) {
      saveCart([]);
      try { localStorage.removeItem(REPORTER_STORAGE_KEY); } catch {}
      document.getElementById("fbRememberReporter").checked = false;
      document.getElementById("fbResultMsg").textContent = "";
    }
  }

  function formatCartAsMarkdown(items, reporter, summaryNote) {
    const isHttp = window.location.protocol === "http:" || window.location.protocol === "https:";
    const pageBase = isHttp ? (window.location.origin + window.location.pathname) : "";
    const nowIso = new Date().toISOString();
    const safeReporter = defangForGitHubMarkdown(reporter, 100).replace(/[\r\n]+/g, " ") || "匿名読者";
    const safeSummary = defangForGitHubMarkdown(summaryNote, 1500);

    const lines = [
      "## 教科書 改善要望レポート（AOBA ESM Textbook Feedback）",
      "",
      "- **投稿者**: " + safeReporter,
      "- **作成日時 (UTC)**: `" + nowIso + "`",
      "- **件数**: " + items.length + " 件",
    ];
    if (pageBase) lines.push("- **閲覧URL**: " + pageBase);
    if (safeSummary) lines.push("", "### 全体メモ", "", safeSummary);
    lines.push("", "### 指摘・改善要望一覧", "");

    items.forEach((it, idx) => {
      const tJa = TYPE_BADGES[it.target_type] || "その他";
      const safeSec = sanitizeSecId(it.sec_id);
      const safeTitle = defangForGitHubMarkdown(it.sec_title, 180).replace(/[\r\n`[\]()]/g, " ") || "該当節";
      const safeLabel = defangForGitHubMarkdown(it.target_label, 140).replace(/[\r\n`[\]()]/g, " ");
      const link = (pageBase && safeSec)
        ? ("[" + safeTitle + "](" + pageBase + "#" + safeSec + ")")
        : (safeTitle + (safeSec ? (" (`#" + safeSec + "`)") : ""));
      lines.push("#### " + (idx + 1) + ". [" + tJa + "] " + link + (safeLabel ? (" — **" + safeLabel + "**") : ""));
      lines.push("", "**要望内容**:", defangForGitHubMarkdown(it.comment, 2500), "");
      if (it.quote) {
        lines.push("**対象箇所の引用 / 数式**:", wrapDynamicCodeFence(it.quote, "text"), "");
      }
      if (it.fig_src && /^[A-Za-z0-9_./-]+$/.test(it.fig_src)) {
        lines.push("- **対象図ファイル**: `" + it.fig_src + "`", "");
      }
      if (it.chat_context) {
        lines.push("**関連チャット履歴**:", wrapDynamicCodeFence(it.chat_context, "text"), "");
      }
    });

    const meta = {
      schema: "aoba_textbook_feedback_v1",
      created_utc: nowIso,
      reporter: String(reporter || "匿名読者").slice(0, 100),
      summary_note: String(summaryNote || "").slice(0, 1500),
      items
    };
    lines.push(
      "<!-- AOBA_TEXTBOOK_FEEDBACK_JSON_START",
      serializeSafeCommentJson(meta),
      "AOBA_TEXTBOOK_FEEDBACK_JSON_END -->"
    );
    return lines.join("\n");
  }

  function buildFeedbackIssueTitle(items, summaryNote) {
    const clean = (s, n) => String(s || "").replace(/@(?=[A-Za-z0-9_-])/g, "@\u200b").replace(/\s+/g, " ").trim().slice(0, n);
    if (items.length === 1) {
      const it = items[0];
      const loc = clean(it.target_label || it.sec_title || "全体", 40);
      return "[Textbook Feedback] " + loc + ": " + clean(it.comment, 44);
    }
    return "[Textbook Feedback] 教科書改善要望まとめ (" + items.length + "件)" + (summaryNote ? (": " + clean(summaryNote, 36)) : "");
  }

  function ensureTurnstileWidget(siteKey) {
    if (!siteKey) return Promise.resolve();
    const box = document.getElementById("fbTurnstileBox");
    box.classList.add("visible");
    if (turnstileWidgetId !== null && window.turnstile) return Promise.resolve();

    if (!turnstileScriptPromise) {
      turnstileScriptPromise = new Promise((resolve, reject) => {
        if (window.turnstile) return resolve();
        const s = document.createElement("script");
        const tsUrl = new URL(TURNSTILE_SCRIPT_BASE);
        tsUrl.searchParams.set("render", "explicit");
        s.src = tsUrl.toString();
        s.async = true;
        s.defer = true;
        s.onload = () => resolve();
        s.onerror = () => reject(new Error("Turnstile script load failed"));
        document.head.appendChild(s);
      });
    }

    return turnstileScriptPromise.then(() => {
      if (turnstileWidgetId === null && window.turnstile) {
        turnstileWidgetId = window.turnstile.render(box, {
          sitekey: siteKey,
          theme: "light",
          callback: (token) => { latestTurnstileToken = token || ""; },
          "expired-callback": () => { latestTurnstileToken = ""; },
          "error-callback": () => { latestTurnstileToken = ""; },
        });
      }
    }).catch((err) => {
      console.warn("Turnstile unavailable:", err);
    });
  }

  async function probeFeedbackEndpoint() {
    if (feedbackApiInfo.checked || window.location.protocol === "file:") return;
    feedbackApiInfo.checked = true;
    try {
      const r = await fetch("/api/feedback", { method: "GET" });
      if (r.ok) {
        const d = await r.json();
        feedbackApiInfo.configured = Boolean(d.configured);
        if (d.repo && /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(d.repo)) {
          feedbackApiInfo.repo = d.repo;
        }
        feedbackApiInfo.turnstile_site_key = d.turnstile_site_key || null;
        const btn = document.getElementById("btnSubmitGithub");
        if (btn && feedbackApiInfo.configured) {
          btn.textContent = "🚀 GitHub Issue へ1クリック送信（ログイン不要）";
        }
        if (feedbackApiInfo.configured && feedbackApiInfo.turnstile_site_key) {
          await ensureTurnstileWidget(feedbackApiInfo.turnstile_site_key);
        }
      }
    } catch {}
  }

  function finalizeCartClearAfterIssueOpen(msgEl, backupItems, backupSummary, statusText) {
    saveCart([]);
    const sumEl = document.getElementById("fbSummaryInput");
    if (sumEl) sumEl.value = "";
    msgEl.className = "fb-result-msg";
    msgEl.textContent = "";
    msgEl.appendChild(document.createTextNode(statusText + " "));
    const undoBtn = document.createElement("button");
    undoBtn.type = "button";
    undoBtn.className = "chat-mini-btn";
    undoBtn.textContent = "送信キャンセル時はトレイに戻す";
    undoBtn.addEventListener("click", () => {
      saveCart(backupItems);
      if (sumEl) sumEl.value = backupSummary || "";
      msgEl.textContent = "送信前の要望メモをトレイに復元しました。";
    });
    msgEl.appendChild(undoBtn);
  }

  function openPrefilledGitHubIssueFallback(items, reporter, summaryNote) {
    const backupItems = items.map((it) => Object.assign({}, it));
    const repo = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(feedbackApiInfo.repo) ? feedbackApiInfo.repo : GITHUB_REPO;
    const title = buildFeedbackIssueTitle(items, summaryNote);
    const fullMd = formatCartAsMarkdown(items, reporter, summaryNote);
    const msgEl = document.getElementById("fbResultMsg");

    const ghParams = new URLSearchParams();
    ghParams.set("labels", "textbook-feedback");
    ghParams.set("title", title);

    if (encodeURIComponent(fullMd).length <= 6200) {
      ghParams.set("body", fullMd);
      window.open(`https://github.com/${repo}/issues/new?${ghParams.toString()}`, "_blank", "noopener,noreferrer");
      finalizeCartClearAfterIssueOpen(msgEl, backupItems, summaryNote, "GitHub Issue 作成画面を開き、送信済みとしてトレイを空にしました（GitHub側で Submit new issue を押して完了してください）。");
    } else {
      if (navigator.clipboard) navigator.clipboard.writeText(fullMd);
      ghParams.set("body", "（件数が多いため全文 Markdown をクリップボードにコピーしました。このまま本文欄にペーストして送信してください）");
      window.open(`https://github.com/${repo}/issues/new?${ghParams.toString()}`, "_blank", "noopener,noreferrer");
      finalizeCartClearAfterIssueOpen(msgEl, backupItems, summaryNote, "全文 Markdown をコピーして GitHub Issue 作成画面を開き、トレイを空にしました（本文欄に貼り付けて送信してください）。");
    }
  }

  async function submitFeedbackToGitHub() {
    const items = loadCart();
    const msgEl = document.getElementById("fbResultMsg");
    if (items.length === 0) {
      msgEl.className = "fb-result-msg err";
      msgEl.textContent = "送信する要望メモがありません。";
      return;
    }
    const reporter = document.getElementById("fbReporterInput").value.trim().slice(0, 100);
    const summaryNote = document.getElementById("fbSummaryInput").value.trim().slice(0, 300);
    const remember = document.getElementById("fbRememberReporter").checked;
    try {
      if (remember && reporter) localStorage.setItem(REPORTER_STORAGE_KEY, reporter);
      else localStorage.removeItem(REPORTER_STORAGE_KEY);
    } catch {}

    await probeFeedbackEndpoint();
    if (feedbackApiInfo.configured) {
      if (feedbackApiInfo.turnstile_site_key && !latestTurnstileToken) {
        await ensureTurnstileWidget(feedbackApiInfo.turnstile_site_key);
        msgEl.className = "fb-result-msg err";
        msgEl.textContent = "送信ボタン上の Turnstile ボット確認チェックを完了してから再度押してください。";
        return;
      }

      const btn = document.getElementById("btnSubmitGithub");
      btn.disabled = true;
      msgEl.className = "fb-result-msg";
      msgEl.textContent = "GitHub Issue を自動作成しています...";
      try {
        const r = await fetch("/api/feedback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            reporter,
            summary_note: summaryNote,
            page_url: window.location.origin + window.location.pathname,
            website_hp: document.getElementById("fbHoneypot").value,
            turnstile_token: latestTurnstileToken,
            items
          })
        });
        const data = await r.json();
        if (turnstileWidgetId !== null && window.turnstile) {
          latestTurnstileToken = "";
          window.turnstile.reset(turnstileWidgetId);
        }
        if (r.ok && data && data.ok) {
          saveCart([]);
          document.getElementById("fbSummaryInput").value = "";
          msgEl.className = "fb-result-msg";
          msgEl.textContent = "";
          msgEl.appendChild(document.createTextNode("送信完了: GitHub Issue "));
          if (isSafeGitHubIssueUrl(data.issue_url)) {
            const a = document.createElement("a");
            a.href = data.issue_url.trim();
            a.target = "_blank";
            a.rel = "noopener noreferrer";
            a.textContent = "#" + String(Number(data.issue_number) || "");
            msgEl.appendChild(a);
          } else {
            msgEl.appendChild(document.createTextNode("#" + String(Number(data.issue_number) || "")));
          }
          msgEl.appendChild(document.createTextNode(" に記録されました。ありがとうございます。"));
          btn.disabled = false;
          return;
        }
        if (r.status === 403 || r.status === 429) {
          msgEl.className = "fb-result-msg err";
          msgEl.textContent = (data && data.error) ? String(data.error) : "送信が制限されました。";
          btn.disabled = false;
          return;
        }
        btn.disabled = false;
        openPrefilledGitHubIssueFallback(items, reporter, summaryNote);
      } catch {
        btn.disabled = false;
        openPrefilledGitHubIssueFallback(items, reporter, summaryNote);
      }
    } else {
      openPrefilledGitHubIssueFallback(items, reporter, summaryNote);
    }
  }

  async function copyFeedbackMarkdown() {
    const items = loadCart();
    const msgEl = document.getElementById("fbResultMsg");
    if (items.length === 0) return;
    const md = formatCartAsMarkdown(
      items,
      document.getElementById("fbReporterInput").value.trim(),
      document.getElementById("fbSummaryInput").value.trim()
    );
    await navigator.clipboard.writeText(md);
    msgEl.className = "fb-result-msg";
    msgEl.textContent = "全 " + items.length + " 件の構造化 Markdown をクリップボードにコピーしました。";
  }

  function downloadFeedbackJson() {
    const items = loadCart();
    if (items.length === 0) return;
    const payload = {
      schema: "aoba_textbook_feedback_v1",
      exported_utc: new Date().toISOString(),
      reporter: document.getElementById("fbReporterInput").value.trim().slice(0, 100) || "匿名読者",
      summary_note: document.getElementById("fbSummaryInput").value.trim().slice(0, 300),
      items
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "aoba_textbook_feedback_" + new Date().toISOString().slice(0, 10) + ".json";
    a.click();
  }

  try {
    const savedRep = localStorage.getItem(REPORTER_STORAGE_KEY);
    if (savedRep) {
      document.getElementById("fbReporterInput").value = savedRep.slice(0, 100);
      document.getElementById("fbRememberReporter").checked = true;
    }
  } catch {}

  window.AOBA_TEXTBOOK_HOOKS = {
    askAboutSim(node, label, quote, canvasEl, simMeta) {
      const sec = findNearestSection(node);
      pinContextForChat({
        target_type: "simulation",
        sec_id: sec.id,
        sec_title: sec.title,
        target_label: label || "対話型アニメーション",
        quote: quote || "",
        fig_src: "",
        img_el: canvasEl || null,
        sim_meta: simMeta || null
      });
    },
    feedbackOnSim(node, label, quote) {
      const sec = findNearestSection(node);
      openFeedbackModal({
        target_type: "simulation",
        sec_id: sec.id,
        sec_title: sec.title,
        target_label: label || "対話型アニメーション",
        quote: quote || "",
        fig_src: ""
      });
    }
  };

  initPlatformDefaultEngine();
  bindStaticPageControls();
  hydrateChapterSubtree(document.getElementById("chapterMount") || document.querySelector(".paper"));
  renderCart();
  initChapterRouterFromHash();
})();
"""


def build_worker_js(tfjs_url: str, tfjs_sha384: str) -> str:
    return (
        GEMMA_WORKER_TEMPLATE_JS
        .replace("__TFJS_URL_JSON__", json.dumps(tfjs_url))
        .replace("__TFJS_SHA384_JSON__", json.dumps(tfjs_sha384))
        .strip()
        + "\n"
    )


def build_app_js(
    github_repo: str,
    is_standalone: bool,
    tfjs_url: str,
    tfjs_sha384: str,
    worker_js_code: str,
    worker_ver: str = "",
    rag_ver: str = "",
    formulation_ver: str = "",
    code_index_ver: str = "",
    chapter_manifest: dict | None = None,
    katex_js_rel: str = "katex/katex.min.js",
) -> str:
    katex_js_url = "" if is_standalone else katex_js_rel
    rag_json_url = "" if is_standalone else (f"textbook_rag.json?v={rag_ver}" if rag_ver else "textbook_rag.json")
    form_json_url = "" if is_standalone else (
        f"aoba_formulation_rag.json?v={formulation_ver}" if formulation_ver else "aoba_formulation_rag.json"
    )
    code_idx_url = "" if is_standalone else (
        f"aoba_code_index.json?v={code_index_ver}" if code_index_ver else "aoba_code_index.json"
    )
    code_shard_dir = "" if is_standalone else "aoba_src"
    worker_script_url = "" if is_standalone else (f"gemma-worker.js?v={worker_ver}" if worker_ver else "gemma-worker.js")
    embedded_worker_src = worker_js_code if is_standalone else ""
    manifest_obj = chapter_manifest or {"chapters": [], "sec_to_chapter": {}, "ref_to_chapter": {}, "eq_to_chapter": {}}
    out = APP_JS_TEMPLATE
    out = out.replace("__GITHUB_REPO_JSON__", json.dumps(github_repo))
    out = out.replace("__KATEX_JS_URL_JSON__", json.dumps(katex_js_url))
    out = out.replace("__RAG_JSON_URL_JSON__", json.dumps(rag_json_url))
    out = out.replace("__FORMULATION_RAG_URL_JSON__", json.dumps(form_json_url))
    out = out.replace("__CODE_INDEX_URL_JSON__", json.dumps(code_idx_url))
    out = out.replace("__CODE_SHARD_DIR_JSON__", json.dumps(code_shard_dir))
    out = out.replace("__CHAPTER_MANIFEST_JSON__", json.dumps(manifest_obj, ensure_ascii=False))
    out = out.replace("__IS_STANDALONE_JSON__", json.dumps(bool(is_standalone)))
    out = out.replace("__WORKER_SCRIPT_URL_JSON__", json.dumps(worker_script_url))
    out = out.replace("__TFJS_URL_JSON__", json.dumps(tfjs_url))
    out = out.replace("__TFJS_SHA384_JSON__", json.dumps(tfjs_sha384))
    out = out.replace("__TURNSTILE_URL_JSON__", json.dumps(TURNSTILE_API_URL))
    out = out.replace("__GEMMA_WORKER_SOURCE_JSON__", json.dumps(embedded_worker_src))
    return out.strip() + "\n"


def build_html_document(
    preamble_html: str,
    initial_chapter_html: str,
    chapter_pager_top_html: str,
    chapter_pager_bottom_html: str,
    sidebar_html: str,
    katex_head_tag: str,
    brand_icon_html: str,
    app_script_tag: str,
    inline_rag_script: str = "",
    chapter_templates_html: str = "",
    refs_sidebar_html: str = "",
    ref_count: int = 0,
    favicon_href: str = "assets/aoba_icon.svg",
    portal_nav_html: str = "",
    github_repo: str = "k1bb/aoba",
) -> str:
    gh_base = f"{"https"}://github.com/{html.escape(github_repo)}"
    widget_html = (
        ASSISTANT_WIDGET_HTML
        .replace("__REFS_SIDEBAR_HTML__", refs_sidebar_html)
        .replace("__REF_COUNT__", str(ref_count))
    )
    mobile_portal_strip_html = (
        f'<div class="mobile-portal-strip">{portal_nav_html}</div>'
        if portal_nav_html
        else ""
    )
    sidebar_portal_html = (
        f'<div class="sidebar-mobile-portal">{portal_nav_html}</div>'
        if portal_nav_html
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="description" content="地球システムモデル（ESM）の物理・化学・生態学的基礎から数値離散化、社会経済結合、計算機実装までを AOBA を題材に学ぶ全15章の教科書">
<title>地球システムモデル入門 — AOBA で学ぶ気候・生態系・物質循環の数理と実装</title>
<link rel="icon" type="image/svg+xml" href="{favicon_href}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&amp;family=IBM+Plex+Sans+JP:wght@400;500;600;700&amp;family=IBM+Plex+Sans:ital,wght@0,400;0,600;0,700;1,400&amp;family=IBM+Plex+Serif:ital,wght@0,400;0,600;0,700;1,400&amp;display=swap" rel="stylesheet">
{katex_head_tag}
<style>
@font-face {{
  font-family: "IBM Plex Math";
  src: url("https://cdn.jsdelivr.net/npm/@ibm/plex-math@1.1.0/fonts/complete/woff2/IBMPlexMath-Regular.woff2") format("woff2");
  font-weight: 400;
  font-style: normal;
  font-display: swap;
}}
:root {{
  --bg-page: #f8fafc;
  --bg-paper: #ffffff;
  --bg-sidebar: #0f172a;
  --fg-sidebar: #e2e8f0;
  --fg-sidebar-muted: #94a3b8;
  --ink: #0f172a;
  --ink-body: #1e293b;
  --ink-muted: #475569;
  --accent: #0f766e;
  --blue-bg: #eff6ff;
  --blue-bd: #3b82f6;
  --border: #e2e8f0;
  --sidebar-w: 336px;
  --topbar-h: 56px;
  --sans: "IBM Plex Sans", "IBM Plex Sans JP", "Hiragino Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --math: "IBM Plex Math", "STIX Two Math", "Cambria Math", Georgia, serif;
  --serif: "IBM Plex Serif", "Hiragino Mincho ProN", "Noto Serif JP", "Yu Mincho", Georgia, serif;
}}

* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; font-size: 16px; overflow-x: clip; }}
body {{
  margin: 0;
  overflow-x: clip;
  background: var(--bg-page);
  color: var(--ink-body);
  font-family: var(--sans);
  line-height: 1.84;
  -webkit-font-smoothing: antialiased;
}}
button, input, select, textarea {{ font-family: var(--sans); }}

.topbar {{
  position: sticky;
  top: 0;
  z-index: 70;
  min-height: 52px;
  height: auto;
  flex-wrap: wrap;
  gap: 6px 10px;
  background: rgba(15, 23, 42, 0.96);
  backdrop-filter: blur(8px);
  color: #f8fafc;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 6px 20px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.2);
}}
.mobile-toc-btn,
.mobile-tools-toggle,
.tb-btn-lbl-short,
.mobile-portal-strip,
.sidebar-mobile-head,
.mobile-backdrop {{
  display: none;
}}
.topbar-secondary-tools {{
  display: inline-flex;
  align-items: center;
  gap: 8px;
}}
.brand {{
  display: flex;
  align-items: center;
  gap: 10px;
  font-weight: 700;
  font-size: 0.96rem;
  letter-spacing: 0.01em;
  min-width: 0;
}}
.brand-icon {{
  width: 28px;
  height: 28px;
  border-radius: 6px;
  flex-shrink: 0;
}}
.topbar-beta-pill {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: linear-gradient(135deg, #f59e0b 0%, #ea580c 100%);
  color: #ffffff;
  font-size: 0.80rem;
  font-weight: 900;
  letter-spacing: 0.06em;
  padding: 3px 10px;
  border-radius: 6px;
  border: 1px solid #fdba74;
  box-shadow: 0 1px 6px rgba(234, 88, 12, 0.35);
  flex-shrink: 0;
  line-height: 1.25;
}}
.brand-sub {{
  color: #94a3b8;
  font-weight: 400;
  font-size: 0.81rem;
  margin-left: 6px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
.portal-nav-pills {{
  display: inline-flex;
  align-items: center;
  gap: 5px;
  margin-right: 4px;
  flex-shrink: 0;
}}
.portal-nav-pill {{
  display: inline-flex;
  align-items: center;
  gap: 4px;
  background: rgba(30, 41, 59, 0.9);
  color: #cbd5e1;
  border: 1px solid rgba(148, 163, 184, 0.3);
  border-radius: 7px;
  padding: 4px 9px;
  font-size: 0.76rem;
  font-weight: 600;
  text-decoration: none;
  white-space: nowrap;
  transition: background 0.15s, color 0.15s, border-color 0.15s;
}}
.portal-nav-pill:hover {{
  background: #1e293b;
  color: #ffffff;
  border-color: #38bdf8;
}}
.topbar-actions {{
  display: flex;
  align-items: center;
  gap: 8px;
  flex-shrink: 0;
}}
.btn-tool {{
  background: #0f766e;
  color: #ffffff;
  border: 1px solid #14b8a6;
  border-radius: 7px;
  padding: 6px 12px;
  font-size: 0.80rem;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.15s;
  text-decoration: none;
}}
.btn-tool:hover {{ background: #115e59; }}
.btn-tool.secondary {{
  background: transparent;
  border-color: #475569;
  color: #e2e8f0;
}}
.btn-tool.secondary:hover {{ background: rgba(255,255,255,0.08); }}

.layout {{
  display: flex;
  min-height: calc(100vh - var(--topbar-h));
  min-height: calc(100dvh - var(--topbar-h));
}}

.sidebar {{
  width: var(--sidebar-w);
  flex-shrink: 0;
  background: var(--bg-sidebar);
  color: var(--fg-sidebar);
  position: sticky;
  top: var(--topbar-h);
  height: calc(100vh - var(--topbar-h));
  height: calc(100dvh - var(--topbar-h));
  overflow-y: auto;
  overscroll-behavior: contain;
  padding: 16px 14px calc(36px + env(safe-area-inset-bottom));
  border-right: 1px solid #1e293b;
}}
.toc-search {{
  width: 100%;
  padding: 8px 11px;
  border-radius: 7px;
  border: 1px solid #334155;
  background: #1e293b;
  color: #f8fafc;
  font-size: 0.83rem;
  margin-bottom: 12px;
  outline: none;
}}
.toc-search:focus {{ border-color: #14b8a6; }}
.toc-controls {{
  display: flex;
  justify-content: space-between;
  font-size: 0.75rem;
  color: var(--fg-sidebar-muted);
  margin-bottom: 10px;
  padding: 0 2px;
}}
.toc-controls button {{
  background: none;
  border: none;
  color: #5eead4;
  cursor: pointer;
  font-size: 0.75rem;
  padding: 0;
}}
.toc-ch {{
  margin-bottom: 6px;
  border-radius: 6px;
}}
.toc-ch > summary {{
  list-style: none;
  cursor: pointer;
  padding: 6px 8px;
  border-radius: 6px;
  font-size: 0.83rem;
  font-weight: 700;
  line-height: 1.4;
  color: #f1f5f9;
  display: flex;
  align-items: flex-start;
  gap: 6px;
}}
.toc-ch > summary::-webkit-details-marker {{ display: none; }}
.toc-ch > summary::before {{
  content: "▸";
  color: #2dd4bf;
  font-size: 0.78rem;
  margin-top: 1px;
  transition: transform 0.15s;
}}
.toc-ch[open] > summary::before {{ transform: rotate(90deg); }}
.toc-ch > summary:hover {{ background: rgba(255,255,255,0.06); }}
.toc-ch-link {{
  color: inherit;
  text-decoration: none;
}}
.toc-ch-link:hover {{ color: #5eead4; }}
.toc-sub-list {{
  list-style: none;
  margin: 2px 0 8px 14px;
  padding: 0 0 0 8px;
  border-left: 1px solid #334155;
}}
.toc-sub-list li {{ margin: 3px 0; }}
.toc-sub-link {{
  display: block;
  padding: 3px 6px;
  border-radius: 4px;
  color: var(--fg-sidebar-muted);
  text-decoration: none;
  font-size: 0.78rem;
  line-height: 1.38;
}}
.toc-sub-link:hover {{
  color: #f8fafc;
  background: rgba(255,255,255,0.06);
}}

.main-wrap {{
  flex: 1;
  min-width: 0;
  padding: 36px 28px 80px;
  transition: padding-right 0.22s ease;
}}
.paper {{
  max-width: 980px;
  margin: 0 auto;
  background: var(--bg-paper);
  padding: 52px 60px 72px;
  border-radius: 14px;
  box-shadow: 0 4px 24px rgba(15, 23, 42, 0.06);
  border: 1px solid var(--border);
}}

body.serif-mode .paper {{
  font-family: var(--serif);
}}
h1, h2, h3, h4 {{
  font-family: var(--sans);
  color: var(--ink);
  line-height: 1.38;
  scroll-margin-top: calc(var(--topbar-h) + 18px);
}}
h1 {{
  font-size: 1.92rem;
  font-weight: 800;
  margin: 0 0 24px;
  padding-bottom: 18px;
  border-bottom: 3px solid var(--accent);
  letter-spacing: -0.01em;
}}
.h1-beta-row {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 12px;
  margin-bottom: 14px;
}}
.h1-beta-stamp {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: linear-gradient(135deg, #f59e0b 0%, #ea580c 100%);
  color: #ffffff;
  font-size: 1.42rem;
  font-weight: 900;
  letter-spacing: 0.10em;
  padding: 6px 20px;
  border-radius: 10px;
  border: 2px solid #fdba74;
  box-shadow: 0 4px 14px rgba(234, 88, 12, 0.28);
  line-height: 1.2;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}}
.h1-beta-note {{
  display: inline-flex;
  align-items: center;
  background: #fffbeb;
  color: #b45309;
  border: 1.5px solid #fcd34d;
  font-size: 0.90rem;
  font-weight: 800;
  letter-spacing: 0.03em;
  padding: 5px 14px;
  border-radius: 999px;
  line-height: 1.25;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}}
.h1-title-main {{
  display: block;
}}
h2 {{
  font-size: 1.46rem;
  font-weight: 800;
  margin: 56px 0 20px;
  padding: 12px 16px;
  background: linear-gradient(90deg, #f0fdfa 0%, #f8fafc 100%);
  border-left: 5px solid var(--accent);
  border-radius: 0 8px 8px 0;
}}
h3 {{
  font-size: 1.17rem;
  font-weight: 700;
  margin: 36px 0 14px;
  padding-bottom: 7px;
  border-bottom: 1.5px solid #cbd5e1;
  color: #0f3f3c;
}}
h4 {{
  font-size: 1.03rem;
  font-weight: 700;
  margin: 24px 0 10px;
  color: #1e3a8a;
}}
.anchor-link {{
  opacity: 0;
  margin-left: 8px;
  font-size: 0.85em;
  color: #94a3b8;
  text-decoration: none;
  transition: opacity 0.15s;
}}
h1:hover .anchor-link, h2:hover .anchor-link, h3:hover .anchor-link, h4:hover .anchor-link {{
  opacity: 1;
}}

p {{ margin: 0 0 15px; text-align: justify; }}
ul, ol {{ margin: 0 0 16px; padding-left: 24px; }}
li {{ margin-bottom: 6px; }}
hr {{
  border: none;
  border-top: 1px solid #e2e8f0;
  margin: 34px 0;
}}

code {{
  font-family: var(--mono);
  font-size: 0.87em;
  background: #f1f5f9;
  color: #0f172a;
  padding: 2px 6px;
  border-radius: 4px;
  border: 1px solid #e2e8f0;
}}
pre {{
  background: #0f172a;
  color: #f8fafc;
  padding: 16px 18px;
  border-radius: 8px;
  overflow-x: auto;
  font-family: var(--mono);
  font-size: 0.85rem;
  line-height: 1.55;
}}
pre code {{
  background: none;
  color: inherit;
  border: none;
  padding: 0;
}}

.math-display {{
  margin: 18px 0;
  padding: 12px 16px;
  background: #fafcff;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  overflow-x: auto;
  overflow-y: hidden;
  font-family: var(--math);
}}
.katex .text {{ font-family: var(--sans); }}
.math-display .katex-display > .katex > .katex-html > .tag {{ font-family: var(--mono); }}
.math-display .katex-display {{
  margin: 0.2em 0;
}}
.math-display .katex-display > .katex {{
  display: inline-block;
  min-width: 100%;
  box-sizing: border-box;
  padding: 0 4.6em;
}}
a.cite-link {{
  color: #0f5f59;
  text-decoration: none;
  border-bottom: 1px dotted #0d9488;
  transition: background-color 0.15s, color 0.15s;
}}
a.cite-link:hover {{
  color: #0f766e;
  background: #f0fdfa;
  border-bottom-style: solid;
}}
a.doi-link {{
  display: inline-block;
  padding: 1px 7px;
  margin-left: 4px;
  border-radius: 5px;
  background: #eff6ff;
  border: 1px solid #bfdbfe;
  color: #1d4ed8;
  font-size: 0.82em;
  font-family: var(--mono);
  text-decoration: none;
  word-break: break-all;
}}
a.doi-link:hover {{
  background: #dbeafe;
  border-color: #60a5fa;
}}
.ref-anchor {{
  display: inline-block;
  scroll-margin-top: 84px;
}}
li.ref-item {{
  scroll-margin-top: 84px;
  padding: 3px 6px;
  border-radius: 6px;
  transition: background-color 0.25s;
}}
li.ref-item:has(> .ref-anchor:target) {{
  background: #fef9c3;
  box-shadow: 0 0 0 2px #fde047;
}}

blockquote.callout {{
  margin: 18px 0 22px;
  padding: 15px 20px;
  border-radius: 10px;
  background: #f8fafc;
  border-left: 4.5px solid #64748b;
}}
blockquote.callout p:last-child, blockquote.callout ul:last-child {{ margin-bottom: 0; }}
blockquote.callout-preface {{
  background: linear-gradient(135deg, #f0fdfa 0%, #eff6ff 100%);
  border: 1px solid #99f6e4;
  border-left: 5px solid #0f766e;
}}
blockquote.callout-ai-notice {{
  background: linear-gradient(135deg, #eef2ff 0%, #f0fdfa 100%);
  border: 1px solid #c7d2fe;
  border-left: 5px solid #4f46e5;
}}
.tb-ai-provenance-bar {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 14px;
  margin: 0 0 14px;
  padding: 9px 14px;
  background: linear-gradient(135deg, #eef2ff 0%, #f0fdfa 100%);
  border: 1px solid #c7d2fe;
  border-left: 4px solid #4f46e5;
  border-radius: 9px;
  font-size: 0.79rem;
  line-height: 1.55;
  color: #1e293b;
}}
.tb-ai-main {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  flex: 1 1 420px;
}}
.tb-ai-badge {{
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
}}
.tb-ai-actions {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}}
.tb-ai-link, .tb-ai-btn {{
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 3px 10px;
  border-radius: 7px;
  font-size: 0.74rem;
  font-weight: 700;
  text-decoration: none;
  color: #1e1b4b;
  background: #ffffff;
  border: 1px solid #a5b4fc;
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s;
  white-space: nowrap;
}}
.tb-ai-link:hover, .tb-ai-btn:hover {{
  background: #e0e7ff;
  border-color: #6366f1;
}}
.tb-ai-footer-note {{
  margin-top: 24px;
  padding: 12px 16px;
  border-radius: 9px;
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  font-size: 0.78rem;
  line-height: 1.6;
  color: #475569;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}}
blockquote.callout-secguide {{
  background: #f0fdfa;
  border: 1px solid #99f6e4;
  border-left: 5px solid #0d9488;
}}
blockquote.callout-eqnote {{
  background: var(--blue-bg);
  border: 1px solid #bfdbfe;
  border-left: 5px solid var(--blue-bd);
  font-size: 0.94rem;
}}

.paper details {{
  margin: 14px 0 24px;
  padding: 12px 18px;
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 9px;
}}
.paper details > summary {{
  cursor: pointer;
  font-weight: 700;
  color: #0f766e;
  font-size: 0.93rem;
  user-select: none;
}}
.paper details[open] > summary {{
  margin-bottom: 12px;
  padding-bottom: 8px;
  border-bottom: 1px dashed #cbd5e1;
}}

figure.book-figure {{
  margin: 26px 0;
  padding: 14px 16px 12px;
  background: #ffffff;
  border: 1px solid #cbd5e1;
  border-radius: 10px;
  text-align: center;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}}
figure.book-figure img {{
  width: 100%;
  max-width: 100%;
  height: auto;
  border-radius: 6px;
  cursor: zoom-in;
}}
figure.book-figure figcaption {{
  margin-top: 10px;
  font-size: 0.86rem;
  color: var(--ink-muted);
  line-height: 1.5;
  text-align: left;
  padding: 0 6px;
}}
.fig-badge {{
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 700;
  padding: 1px 7px;
  border-radius: 999px;
  margin-right: 4px;
  vertical-align: 1px;
}}
.fig-badge.pb {{ background: #ccfbf1; color: #115e59; border: 1px solid #5eead4; }}
.fig-badge.aoba {{ background: #e0e7ff; color: #3730a3; border: 1px solid #a5b4fc; }}

.table-wrap {{
  margin: 20px 0;
  overflow-x: auto;
  border: 1px solid #cbd5e1;
  border-radius: 9px;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 0.87rem;
  line-height: 1.55;
}}
thead {{
  background: #f1f5f9;
  border-bottom: 2px solid #cbd5e1;
}}
th, td {{
  padding: 9px 12px;
  border-bottom: 1px solid #e2e8f0;
  vertical-align: top;
  text-align: left;
}}
th {{
  font-weight: 700;
  color: var(--ink);
  white-space: nowrap;
}}
tbody tr:nth-child(even) {{ background: #f8fafc; }}
tbody tr:hover {{ background: #f0fdfa; }}

.lightbox {{
  display: none;
  position: fixed;
  inset: 0;
  z-index: 100;
  background: rgba(15, 23, 42, 0.88);
  align-items: center;
  justify-content: center;
  padding: 24px;
  cursor: zoom-out;
}}
.lightbox.active {{ display: flex; }}
.lightbox img {{
  width: min(94vw, 1520px);
  max-height: 92vh;
  object-fit: contain;
  background: #ffffff;
  border-radius: 8px;
  padding: 10px;
  box-shadow: 0 12px 48px rgba(0,0,0,0.45);
}}
.lightbox-close {{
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
  z-index: 105;
}}
.lightbox-close:hover {{ background: rgba(30, 41, 59, 0.96); }}

{AI_AND_FEEDBACK_CSS}

@media (max-width: 1024px) {{
  .topbar {{
    padding: 6px 12px;
    padding-left: max(12px, env(safe-area-inset-left));
    padding-right: max(12px, env(safe-area-inset-right));
    gap: 6px 8px;
  }}
  .brand {{ flex: 1 1 0; min-width: 0; gap: 7px; }}
  .brand .portal-nav-pills, .brand-sub {{ display: none; }}
  .mobile-toc-btn {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
    flex-shrink: 0;
    background: #1e293b;
    border-color: #475569;
    padding: 5px 9px;
    min-height: 36px;
  }}
  .mobile-tools-toggle {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 36px;
    min-height: 36px;
    padding: 5px 8px;
  }}
  .mobile-tools-toggle[aria-expanded="true"] {{
    background: #0f766e;
    border-color: #2dd4bf;
    color: #ffffff;
  }}
  .topbar-actions {{
    display: contents;
  }}
  .topbar-primary-actions {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    flex-shrink: 0;
    margin-left: auto;
  }}
  .topbar-secondary-tools {{
    display: none;
    width: 100%;
    order: 10;
    flex-wrap: wrap;
    gap: 6px;
    padding: 7px 0 3px;
    border-top: 1px solid rgba(148, 163, 184, 0.22);
  }}
  .topbar-secondary-tools.open {{
    display: flex;
  }}
  .mobile-portal-strip {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    flex-wrap: wrap;
    width: 100%;
    padding-bottom: 4px;
    border-bottom: 1px dashed rgba(148, 163, 184, 0.22);
  }}
  .mobile-backdrop {{
    display: block;
    position: fixed;
    inset: 0;
    top: var(--topbar-h);
    z-index: 82;
    background: rgba(15, 23, 42, 0.52);
    backdrop-filter: blur(2px);
    opacity: 0;
    pointer-events: none;
    touch-action: none;
    transition: opacity 0.2s ease;
  }}
  .mobile-backdrop.active {{
    opacity: 1;
    pointer-events: auto;
  }}
  .sidebar {{
    position: fixed;
    top: var(--topbar-h);
    left: 0;
    width: min(340px, 88%);
    height: calc(100vh - var(--topbar-h));
    height: calc(100dvh - var(--topbar-h));
    z-index: 88;
    transform: translateX(-104%);
    transition: transform 0.22s ease;
    box-shadow: 8px 0 30px rgba(15, 23, 42, 0.45);
    padding-top: 12px;
  }}
  .sidebar.open {{ transform: translateX(0); }}
  .sidebar-mobile-head {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 10px;
    padding-bottom: 9px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.2);
  }}
  .sidebar-mobile-portal {{
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    width: 100%;
  }}
  .sidebar-mobile-title {{
    font-size: 0.84rem;
    color: #5eead4;
  }}
  .sidebar-close-btn {{
    width: 34px;
    height: 34px;
    border-radius: 7px;
    border: 1px solid #334155;
    background: #1e293b;
    color: #e2e8f0;
    font-size: 0.96rem;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }}
  .main-wrap {{ padding: 20px 14px calc(64px + env(safe-area-inset-bottom)); }}
  .paper {{ padding: 28px 20px; }}
}}

@media (hover: none), (max-width: 768px) {{
  .anchor-link {{ opacity: 0.5; }}
  .inline-widget-bar {{
    position: static;
    display: flex;
    justify-content: flex-end;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 8px;
    padding-top: 6px;
    border-top: 1px dashed #e2e8f0;
    opacity: 1;
    pointer-events: auto;
  }}
  .iw-pill {{
    background: #f1f5f9;
    color: #334155;
    border: 1px solid #cbd5e1;
    padding: 4px 9px;
    font-size: 0.72rem;
    backdrop-filter: none;
  }}
  .iw-pill:hover {{
    background: #e2e8f0;
    color: #0f172a;
    border-color: #94a3b8;
  }}
  .const-legend-hint {{ display: none; }}
}}

@media (max-width: 768px) {{
  .toc-search,
  .engine-select,
  .ollama-cfg input,
  .chat-textarea,
  .refs-search-input,
  .fb-comment-edit,
  .fb-meta-inputs input,
  .fb-modal textarea {{
    font-size: 16px;
  }}
  .math-display {{
    padding: 10px 10px;
    -webkit-overflow-scrolling: touch;
    font-size: 0.92rem;
  }}
  .math-display .katex-display > .katex {{
    padding: 0 0.25em;
    min-width: 100%;
  }}
  .math-display .katex-display > .katex > .katex-html > .tag {{
    position: static;
    display: block;
    text-align: right;
    margin-top: 6px;
    font-size: 0.86em;
    color: #475569;
  }}
  .table-wrap {{ -webkit-overflow-scrolling: touch; }}
  .paper pre {{ -webkit-overflow-scrolling: touch; }}
}}

@media (max-width: 640px) {{
  .topbar {{ padding: 6px 10px; gap: 5px 6px; }}
  .brand {{ gap: 6px; font-size: 0.86rem; }}
  .brand-icon {{ width: 24px; height: 24px; }}
  .brand-main-title {{
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .tb-btn-lbl-full {{ display: none; }}
  .tb-btn-lbl-short {{ display: inline; }}
  .topbar-primary-actions {{ gap: 4px; }}
  .topbar .btn-tool {{
    padding: 5px 7px;
    font-size: 0.75rem;
    min-height: 34px;
    gap: 3px;
  }}
  .fb-count-badge {{
    min-width: 17px;
    height: 17px;
    padding: 0 4px;
    font-size: 0.68rem;
  }}
  .main-wrap {{ padding: 12px 8px calc(56px + env(safe-area-inset-bottom)); }}
  .paper {{
    padding: 20px 14px 32px;
    border-radius: 11px;
    overflow-wrap: break-word;
  }}
  p {{ text-align: left; }}
  ul, ol {{ padding-left: 20px; }}
  h1 {{ font-size: 1.42rem; padding-bottom: 14px; margin-bottom: 18px; }}
  .h1-beta-stamp {{ font-size: 1.05rem; padding: 4px 12px; }}
  .h1-beta-note {{ font-size: 0.78rem; padding: 4px 10px; }}
  h2 {{ font-size: 1.18rem; margin: 34px 0 14px; padding: 9px 12px; }}
  h3 {{ font-size: 1.03rem; margin: 26px 0 10px; }}
  blockquote.callout {{ padding: 12px 13px; margin: 14px 0 18px; }}
  .paper details {{ padding: 10px 12px; }}
  figure.book-figure {{ padding: 10px 8px; margin: 18px 0; }}
  .const-legend-bar {{ padding: 8px 10px; gap: 6px; }}
  .tb-ai-provenance-bar, .tb-ai-footer-note {{ padding: 9px 11px; font-size: 0.76rem; }}
  .tb-ai-main {{ flex-basis: 100%; }}
  table {{ font-size: 0.80rem; }}
  th, td {{ padding: 7px 9px; }}
  .aoba-sim {{ margin: 18px 0; border-radius: 10px; }}
  .aoba-sim-head {{ padding: 9px 11px; gap: 7px; }}
  .aoba-sim-actions {{ width: 100%; justify-content: flex-start; gap: 6px; }}
  .sim-btn {{ min-height: 34px; padding: 5px 10px; font-size: 0.74rem; }}
  .aoba-sim-presets {{ padding: 7px 10px; gap: 6px; }}
  .sim-preset-chip {{ min-height: 32px; padding: 4px 10px; }}
  .aoba-sim-canvas-wrap {{ padding: 6px 4px 4px; }}
  .aoba-sim-controls {{ grid-template-columns: 1fr; gap: 10px; padding: 10px 12px; }}
  .sim-ctrl-item input[type="range"] {{ min-height: 28px; }}
  .aoba-sim-readout {{ padding: 8px 11px; font-size: 0.74rem; overflow-wrap: anywhere; }}
}}

@media (max-width: 480px) {{
  .fb-meta-inputs, .ollama-cfg {{ flex-direction: column; }}
}}

@media print {{
  @page {{ size: A4; margin: 15mm 13mm 16mm 13mm; }}
  body {{ background: #ffffff; font-size: 10.2pt; line-height: 1.65; }}
  .topbar, .sidebar, .mobile-backdrop, .anchor-link, .lightbox {{ display: none !important; }}
  .layout {{ display: block; }}
  .main-wrap {{ padding: 0 !important; }}
  .paper {{
    max-width: none;
    padding: 0;
    border: none;
    box-shadow: none;
  }}
  h2 {{ break-before: page; margin-top: 0; background: #f0fdfa !important; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  h2#sec-0 {{ break-before: auto; }}
  h3, h4 {{ break-after: avoid; }}
  figure.book-figure, blockquote.callout, .math-display {{ break-inside: avoid; }}
  .table-wrap {{ overflow: visible; border: none; }}
  table {{ font-size: 8.5pt; }}
}}
</style>
</head>
<body class="const-color-mode">

<header class="topbar">
  <div class="brand">
    <button type="button" class="btn-tool mobile-toc-btn no-print" id="btnTopToggleToc" aria-expanded="false" aria-controls="textbookSidebar">☰ 目次</button>
    {portal_nav_html}
    {brand_icon_html}
    <span class="brand-main-title">地球システムモデル入門</span>
    <span class="brand-sub">AOBA で学ぶ気候・生態系・物質循環の数理と実装</span>
  </div>
  <div class="topbar-actions">
    <div class="topbar-primary-actions">
      <button type="button" class="btn-tool ai-btn" id="btnTopOpenAi">🤖 <span class="tb-btn-lbl-full">AI 質問</span><span class="tb-btn-lbl-short">AI</span></button>
      <button type="button" class="btn-tool ref-btn" id="btnTopOpenRefs" title="引用文献一覧を右サイドバーで開く">📚 <span class="tb-btn-lbl-full">引用文献</span> <span class="fb-count-badge ref-badge">{ref_count}</span></button>
      <button type="button" class="btn-tool fb-btn" id="btnTopOpenFb">📝 <span class="tb-btn-lbl-full">改善要望</span> <span class="fb-count-badge empty" id="topFbCountBadge">0</span></button>
      <button type="button" class="btn-tool secondary mobile-tools-toggle" id="btnTopMobileTools" aria-expanded="false" aria-controls="topbarDisplayTools" title="表示設定・ポータルリンク">⚙️</button>
    </div>
    <div class="topbar-secondary-tools" id="topbarDisplayTools">
      {mobile_portal_strip_html}
      <button type="button" class="btn-tool secondary const-toggle-btn active" id="btnTopToggleConstColor" title="数式中の普遍物理定数・地球定数・調整パラメタの色分けを切り替え">🎨 定数色分け</button>
      <button type="button" class="btn-tool secondary mode-btn" id="btnTopFullMode" title="全章一括表示と章別表示を切り替え">📄 全章一括表示</button>
      <button type="button" class="btn-tool secondary" id="btnTopToggleSerif">明朝 / ゴシック</button>
      <button type="button" class="btn-tool secondary" id="btnTopPrint">印刷 / PDF</button>
    </div>
  </div>
</header>

<div class="layout">
  <aside class="sidebar" id="textbookSidebar" aria-label="教科書目次">
    <div class="sidebar-mobile-head no-print">
      {sidebar_portal_html}
      <strong class="sidebar-mobile-title">目次（全 15 章）</strong>
      <button type="button" class="sidebar-close-btn" id="btnCloseTocSidebar" aria-label="目次を閉じる">✕</button>
    </div>
    <input type="search" id="tocSearch" class="toc-search" placeholder="章・節タイトルで絞り込み...">
    <div class="toc-controls">
      <span>全 15 章</span>
      <span>
        <button type="button" id="btnTocExpandAll">すべて展開</button> /
        <button type="button" id="btnTocCollapseAll">折りたたむ</button>
      </span>
    </div>
    <nav id="tocNav">
      {sidebar_html}
    </nav>
  </aside>

  <main class="main-wrap">
    <article class="paper" id="paperArticle">
      <div class="tb-ai-provenance-bar no-print" role="note" aria-label="AI生成に関する明記と改善要望の案内">
        <div class="tb-ai-main">
          <span class="tb-ai-badge">🤖 全AI生成 (モデル・HP・教科書)</span>
          <span><strong>AOBA モデル本体・公式 HP・本教科書（全 15 章・図版・シミュレータ）はすべて AI 生成</strong>です。誤りの指摘や改善要望は GitHub で歓迎しています。</span>
        </div>
        <div class="tb-ai-actions">
          <button type="button" class="tb-ai-btn" id="btnBannerOpenFb" title="該当箇所を選んで GitHub Issue として改善要望を送信">📝 改善要望トレイ</button>
          <a class="tb-ai-link" href="{gh_base}/issues" target="_blank" rel="noopener noreferrer">GitHub Issues ↗</a>
          <a class="tb-ai-link" href="{gh_base}/pulls" target="_blank" rel="noopener noreferrer">PRs ↗</a>
        </div>
      </div>
      <div class="const-legend-bar no-print" id="constLegendBar">
        <span class="const-legend-label">数式・表の定数区分：</span>
        <span class="const-badge univ" title="自然界の基本法則や純物質物性により定まり変更できない物理量">普遍物理定数（変更不可）</span>
        <span class="const-badge earth" title="現代地球に関して定数である惑星・天体・大気海水組成量">地球定数（惑星固有）</span>
        <span class="const-badge param" title="サブグリッド過程・数値安定化のための調整可能なグローバルパラメタ">調整パラメタ</span>
        <span class="const-legend-hint">（数式内の色付き記号にカーソルを合わせると説明を表示）</span>
        <button type="button" class="const-legend-off" id="btnTurnOffConstColor">単色に戻す</button>
      </div>
      <div id="bookPreamble">{preamble_html}</div>
      {chapter_pager_top_html}
      <div id="chapterMount">{initial_chapter_html}</div>
      {chapter_pager_bottom_html}
      <div class="tb-ai-footer-note no-print">
        <span>🤖 <strong>AI-Generated Project</strong>: AOBA モデル本体・公式ホームページ・本教科書はすべて AI によって生成されています。数式・記述・図版の改善要望は GitHub を通じて歓迎いたします。</span>
        <div class="tb-ai-actions">
          <button type="button" class="tb-ai-btn" id="btnFooterOpenFb">📝 改善要望を送る</button>
          <a class="tb-ai-link" href="{gh_base}/issues" target="_blank" rel="noopener noreferrer">GitHub Issues ↗</a>
        </div>
      </div>
    </article>
  </main>
</div>

<div class="mobile-backdrop no-print" id="mobileDrawerBackdrop"></div>
<div class="lightbox" id="lightbox">
  <button type="button" class="lightbox-close" id="btnTbLightboxClose" aria-label="閉じる">✕</button>
  <img id="lightboxImg" src="" alt="">
</div>

{chapter_templates_html}
{inline_rag_script}
{widget_html}
{app_script_tag}
</body>
</html>
"""


def write_cloudflare_headers(out_dir: Path) -> None:
    loopback_http = f"{'http'}://localhost:11434 {'http'}://127.0.0.1:11434"
    csp = "; ".join([
        "default-src 'self'",
        "script-src 'self' blob: 'wasm-unsafe-eval' cdn.jsdelivr.net challenges.cloudflare.com",
        "script-src-elem 'self' blob: cdn.jsdelivr.net challenges.cloudflare.com",
        "worker-src 'self' blob:",
        "child-src 'self' blob: challenges.cloudflare.com https://www.youtube-nocookie.com https://www.youtube.com",
        "style-src 'self' 'unsafe-inline' fonts.googleapis.com",
        "img-src 'self' data: blob: https://i.ytimg.com",
        "font-src 'self' data: fonts.gstatic.com cdn.jsdelivr.net",
        f"connect-src 'self' data: blob: cdn.jsdelivr.net huggingface.co *.huggingface.co *.hf.co *.xethub.hf.co *.cdn.hf.co *.aws.cdn.hf.co *.gcp.cdn.hf.co challenges.cloudflare.com {loopback_http}",
        "frame-src challenges.cloudflare.com https://www.youtube-nocookie.com https://www.youtube.com",
        "frame-ancestors 'none'",
        "object-src 'none'",
        "base-uri 'self'",
        "form-action 'self'",
    ])
    headers = f"""/*
  X-Content-Type-Options: nosniff
  X-Frame-Options: DENY
  Referrer-Policy: strict-origin-when-cross-origin
  Permissions-Policy: camera=(), microphone=(), geolocation=(), payment=(), usb=()
  Content-Security-Policy: {csp}

/
  Cache-Control: public, max-age=0, must-revalidate

/index.html
  Cache-Control: public, max-age=0, must-revalidate

/portal.css
  Cache-Control: public, max-age=3600

/portal.js
  Cache-Control: public, max-age=3600

/docs/
  Cache-Control: public, max-age=0, must-revalidate

/docs/index.html
  Cache-Control: public, max-age=0, must-revalidate

/docs/*.css
  Cache-Control: public, max-age=3600

/docs/*.js
  Cache-Control: public, max-age=3600

/docs/*.json
  Cache-Control: public, max-age=3600

/docs/pages/*.html
  Cache-Control: public, max-age=3600

/textbook/
  Cache-Control: public, max-age=0, must-revalidate

/textbook/index.html
  Cache-Control: public, max-age=0, must-revalidate

/textbook/*.js
  Cache-Control: public, max-age=3600

/textbook/*.json
  Cache-Control: public, max-age=3600

/textbook/aoba_src/*.json
  Cache-Control: public, max-age=3600

/textbook/chapters/*.html
  Cache-Control: public, max-age=3600

/textbook/figures/*.svg
  Cache-Control: public, max-age=86400

/textbook/assets/*.svg
  Cache-Control: public, max-age=86400

/katex/fonts/*
  Cache-Control: public, max-age=31536000, immutable

/katex/*.css
  Cache-Control: public, max-age=604800

/katex/*.js
  Cache-Control: public, max-age=604800

/assets/*
  Cache-Control: public, max-age=86400
"""
    (out_dir / "_headers").write_text(headers, encoding="utf-8")


def build_chapter_pager_html(position: str) -> str:
    pos = html.escape(position)
    return (
        f'<nav class="chapter-pager no-print" id="chapterPager-{pos}" aria-label="章ページ移動">'
        f'<button type="button" class="chapter-pager-btn prev" data-pager-dir="prev">← 前の章</button>'
        f'<div class="chapter-pager-status">'
        f'<span class="chapter-pager-badge" data-pager-badge>第 0 章 / 全 15 章</span>'
        f'<strong class="chapter-pager-title" data-pager-title>0. 序章</strong>'
        f'</div>'
        f'<button type="button" class="chapter-pager-btn next" data-pager-dir="next">次の章 →</button>'
        f'</nav>'
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the AOBA ESM Textbook static web site with local Gemma AI Tutor.")
    ap.add_argument("--md", type=Path, default=DEFAULT_MD, help="Input Markdown file path")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output static site directory")
    ap.add_argument("--standalone", type=Path, default=None, help="Optional single-file offline HTML output path")
    ap.add_argument("--github-repo", default=DEFAULT_GITHUB_REPO, help="Target GitHub owner/repo for feedback issues")
    args = ap.parse_args()

    if not re.match(r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$", args.github_repo):
        raise ValueError(f"Invalid --github-repo format: {args.github_repo!r}")

    md_path: Path = args.md.resolve()
    if not md_path.is_file():
        raise FileNotFoundError(f"Markdown source not found: {md_path}")

    node_bin = find_node_binary()
    katex_dir = find_katex_dir(node_bin)

    raw_md_text = md_path.read_text(encoding="utf-8")
    md_text = re.sub(r"(<details[^>]*>)\n(?!\n)", r"\1\n", raw_md_text)
    md_text = re.sub(r"(</summary>)\n(?!\n)", r"\1\n\n", md_text)
    md_text = re.sub(r"(?<!\n)\n(</details>)", r"\n\n\1", md_text)

    protected_md, math_items = protect_code_math_and_expand_cjk_emphasis(md_text)
    n_disp = sum(1 for _, _, d in math_items if d)
    n_inl = len(math_items) - n_disp
    print(f"[textbook] Extracted {len(math_items):,} math expressions ({n_disp} display, {n_inl} inline).")

    rendered_math, math_errors = render_math_via_node_katex(math_items, node_bin, katex_dir, katex_output="html")
    if math_errors:
        for e in math_errors[:10]:
            print("  KaTeX error:", e)
        raise RuntimeError(f"KaTeX failed on {len(math_errors)} expressions.")

    md_parser = MarkdownIt("commonmark", {"html": True, "typographer": False}).enable("table")
    raw_html = md_parser.render(protected_md)

    math_plain = {
        k: re.sub(r"\\(?:mathrm|mathbf|mathcal|operatorname)\{([^}]*)\}", r"\1", tex).replace("\\", "")
        for k, tex, _ in math_items
    }
    math_raw_tex = {k: tex for k, tex, _ in math_items}

    structured_html, refs_sidebar_html, ref_count, toc_chapters, heading_records = enhance_html_structure(raw_html)
    for rec in heading_records:
        for k, ptxt in math_plain.items():
            if k in rec["title"]:
                rec["title"] = rec["title"].replace(k, ptxt)
    for ch in toc_chapters:
        for k, ptxt in math_plain.items():
            if k in ch["title"]:
                ch["title"] = ch["title"].replace(k, ptxt)
        for s in ch["subs"]:
            for k, ptxt in math_plain.items():
                if k in s["title"]:
                    s["title"] = s["title"].replace(k, ptxt)

    ch_bounds: list[tuple[int, int]] = []
    for hm in re.finditer(r'<h2 id="sec-(\d+)(?:-\d+)?">', structured_html):
        ch_bounds.append((hm.start(), int(hm.group(1))))

    def _chapter_at_pos(pos: int) -> int:
        cur = -1
        for b_pos, c_num in ch_bounds:
            if b_pos <= pos:
                cur = c_num
            else:
                break
        return cur

    math_token_pat = re.compile(r"<p>(MATHBLOCK\d{6}END)</p>|(MATH(?:BLOCK|SPAN)\d{6}END)")

    def _expand_math_in_prose(m: re.Match[str]) -> str:
        key = m.group(1) or m.group(2)
        khtml = rendered_math.get(key)
        if khtml is None:
            return m.group(0)
        ch_num = _chapter_at_pos(m.start())
        tagged_khtml = tag_constants_in_katex_html(khtml, ch_num)
        if key.startswith("MATHBLOCK"):
            raw_tex = math_raw_tex.get(key, "")
            eq_tags = ",".join(re.findall(r"\\tag\{([^}]+)\}", raw_tex))
            tex_preview = html.escape(raw_tex[:750])
            attrs = (
                f' data-eq-tags="{html.escape(eq_tags)}" data-tex="{tex_preview}"'
                if eq_tags
                else f' data-tex="{tex_preview}"'
            )
            return f'<div class="math-display"{attrs}>{tagged_khtml}</div>'
        return tagged_khtml

    structured_html = math_token_pat.sub(_expand_math_in_prose, structured_html)
    if refs_sidebar_html:
        refs_sidebar_html = math_token_pat.sub(
            lambda m: rendered_math.get(m.group(1) or m.group(2), m.group(0)),
            refs_sidebar_html,
        )

    sims_src_path = REPO_ROOT / "scripts" / "aoba_textbook_sims.js"
    sims_js_code = sims_src_path.read_text(encoding="utf-8")
    sim_specs_src = extract_sim_specs_source(sims_js_code)

    rag_corpus = build_rag_corpus(raw_md_text, heading_records, sim_specs_src=sim_specs_src)
    print(
        f"[textbook] Built Textbook+Sim RAG corpus: {rag_corpus['chunk_count']} chunks, "
        f"{rag_corpus['equation_count']:,} indexed equations, {len(rag_corpus['figures']) // 3} figures, "
        f"{len(rag_corpus.get('simulations', {}))} simulation code specs."
    )

    formulation_rag = build_formulation_rag_corpus(FORMULATION_JA_MD, extra_paths=(FORMULATION_HESM_JA_MD,))
    code_index, code_shards = build_aoba_code_rag_corpus(REPO_ROOT)
    print(
        f"[textbook] Built AOBA Formulation & Code RAG: {formulation_rag['chunk_count']} formulation sections "
        f"({len(formulation_rag['equations'])} equations), {code_index['module_count']} code modules "
        f"({code_index['symbol_count']} indexed functions/classes across {len(code_shards)} shards)."
    )

    sidebar_html = build_sidebar_html(toc_chapters)
    local_tfjs = resolve_optional_local_tfjs()
    env_tfjs_sha384 = os.environ.get("AOBA_TFJS_SHA384", "").strip()

    pager_top = build_chapter_pager_html("top")
    pager_bottom = build_chapter_pager_html("bottom")

    if args.standalone is not None:
        out_file = args.standalone.resolve()
        out_file.parent.mkdir(parents=True, exist_ok=True)

        preamble_raw, ch_list_raw, ch_manifest_sa = split_structured_html_into_chapters(
            structured_html, toc_chapters
        )

        katex_js_path = katex_dir / "dist" / "katex.min.js"
        if not katex_js_path.is_file():
            katex_js_path = katex_dir / "dist" / "katex.js"
        katex_js_inline = katex_js_path.read_text(encoding="utf-8").replace("</script>", "<\\/script>")
        inline_head = f"<style>\n{build_inline_katex_css(katex_dir)}\n</style>\n<script>\n{katex_js_inline}\n</script>"
        icon_svg = REPO_ROOT / "docs" / "assets" / "aoba_icon.svg"
        if icon_svg.is_file():
            b64 = base64.b64encode(icon_svg.read_bytes()).decode("ascii")
            brand_icon = f'<img src="data:image/svg+xml;base64,{b64}" alt="AOBA" class="brand-icon">'
        else:
            brand_icon = ""

        def _safe_json_tag(tag_id: str, obj: dict) -> str:
            s = (
                json.dumps(obj, ensure_ascii=False)
                .replace("</script>", "<\\/script>")
                .replace("<!--", "<\\!--")
            )
            return f'<script id="{tag_id}" type="application/json">{s}</script>'

        inline_rag = "\n".join([
            _safe_json_tag("aoba-rag-inline", rag_corpus),
            _safe_json_tag("aoba-formulation-inline", formulation_rag),
            _safe_json_tag("aoba-code-index-inline", code_index),
        ])

        worker_js_code = build_worker_js(PINNED_TFJS_CDN_URL, env_tfjs_sha384)
        sims_js_inline = sims_js_code.replace("</script>", "<\\/script>")
        app_js_code = build_app_js(
            args.github_repo,
            is_standalone=True,
            tfjs_url=PINNED_TFJS_CDN_URL,
            tfjs_sha384=env_tfjs_sha384,
            worker_js_code=worker_js_code,
            chapter_manifest=ch_manifest_sa,
        ).replace("</script>", "<\\/script>")
        app_script_tag = f"<script>\n{app_js_code}\n{sims_js_inline}\n</script>"

        full_book_check = build_html_document(
            preamble_raw,
            structured_html,
            pager_top,
            pager_bottom,
            sidebar_html,
            "<style></style>",
            brand_icon,
            "<script></script>",
            refs_sidebar_html=refs_sidebar_html,
            ref_count=ref_count,
            github_repo=args.github_repo,
        )
        n_imgs = audit_html(full_book_check, structured_html, md_path.parent, check_no_inline_handlers=True)

        b64_cache: dict[str, str] = {}

        def _inline_img_src(m: re.Match[str]) -> str:
            rel_src = m.group(1)
            if rel_src.startswith("data:"):
                return m.group(0)
            if rel_src in b64_cache:
                return b64_cache[rel_src]
            candidates = [
                md_path.parent / rel_src,
                md_path.parent.parent / rel_src,
                REPO_ROOT / "docs" / rel_src,
                out_file.parent / rel_src,
            ]
            for cand in candidates:
                if cand.is_file():
                    mime = "image/svg+xml" if cand.suffix.lower() == ".svg" else "image/png"
                    b64_img = base64.b64encode(cand.read_bytes()).decode("ascii")
                    encoded = f'src="data:{mime};base64,{b64_img}"'
                    b64_cache[rel_src] = encoded
                    return encoded
            raise FileNotFoundError(f"Standalone image asset not found for {rel_src}")

        img_pat = re.compile(r'(?<=\s)src="([^"]+)"')
        preamble_sa = img_pat.sub(_inline_img_src, preamble_raw)
        ch_list_sa = [
            {"id": c["id"], "title": c["title"], "html": img_pat.sub(_inline_img_src, c["html"])}
            for c in ch_list_raw
        ]

        tpl_blocks = []
        for ch_item in ch_list_sa:
            tpl_blocks.append(f'<template id="aoba-tpl-{ch_item["id"]}">{ch_item["html"]}</template>')
        chapter_templates_html = "\n".join(tpl_blocks)

        init_ch_html = ch_list_sa[0]["html"] if ch_list_sa else img_pat.sub(_inline_img_src, structured_html)
        full_html = build_html_document(
            preamble_sa,
            init_ch_html,
            pager_top,
            pager_bottom,
            sidebar_html,
            inline_head,
            brand_icon,
            app_script_tag,
            inline_rag_script=inline_rag,
            chapter_templates_html=chapter_templates_html,
            refs_sidebar_html=refs_sidebar_html,
            ref_count=ref_count,
            github_repo=args.github_repo,
        )
        out_file.write_text(full_html, encoding="utf-8")
        print(
            f"[textbook] Built hardened standalone HTML (paginated templates): {out_file} "
            f"({out_file.stat().st_size / 1024 / 1024:.2f} MB, {n_imgs} vector figures, {ref_count} sidebar references)"
        )
        return

    out_dir: Path = args.out_dir.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "assets").mkdir(parents=True, exist_ok=True)

    tb_dir = out_dir / "textbook"
    (tb_dir / "figures").mkdir(parents=True, exist_ok=True)
    (tb_dir / "assets").mkdir(parents=True, exist_ok=True)
    (tb_dir / "chapters").mkdir(parents=True, exist_ok=True)
    (tb_dir / "aoba_src").mkdir(parents=True, exist_ok=True)

    src_fig_dir = md_path.parent / "figures"
    for svg_p in sorted(src_fig_dir.glob("*.svg")):
        shutil.copy2(svg_p, tb_dir / "figures" / svg_p.name)

    src_assets_dir = REPO_ROOT / "docs" / "assets"
    for asset_p in sorted(src_assets_dir.iterdir()):
        if asset_p.is_file() and asset_p.suffix.lower() in (".svg", ".png"):
            shutil.copy2(asset_p, out_dir / "assets" / asset_p.name)
            if asset_p.suffix.lower() == ".svg":
                shutil.copy2(asset_p, tb_dir / "assets" / asset_p.name)

    prepare_katex_web_assets(katex_dir, out_dir)
    write_cloudflare_headers(out_dir)

    if local_tfjs is not None:
        vendor_dir = out_dir / "vendor"
        vendor_dir.mkdir(parents=True, exist_ok=True)
        dest_tfjs = vendor_dir / "transformers.min.js"
        shutil.copy2(local_tfjs, dest_tfjs)
        tfjs_url_web = "../vendor/transformers.min.js"
        tfjs_sha384_web = compute_sha384_sri(dest_tfjs.read_bytes())
    else:
        tfjs_url_web = PINNED_TFJS_CDN_URL
        tfjs_sha384_web = env_tfjs_sha384

    preamble_html, chapter_list, chapter_manifest = split_structured_html_into_chapters(
        structured_html, toc_chapters
    )
    for ch_item in chapter_list:
        ch_file_rel = f"chapters/{ch_item['id']}.html"
        ch_bytes = ch_item["html"].encode("utf-8")
        ch_ver = hashlib.sha256(ch_bytes).hexdigest()[:10]
        (tb_dir / ch_file_rel).write_text(ch_item["html"], encoding="utf-8")
        for m_entry in chapter_manifest["chapters"]:
            if m_entry["id"] == ch_item["id"]:
                m_entry["url"] = f"{ch_file_rel}?v={ch_ver}"
                m_entry["bytes"] = len(ch_bytes)

    rag_json_str = json.dumps(rag_corpus, ensure_ascii=False)
    rag_path = tb_dir / "textbook_rag.json"
    rag_path.write_text(rag_json_str, encoding="utf-8")
    rag_ver = hashlib.sha256(rag_json_str.encode("utf-8")).hexdigest()[:10]

    form_json_str = json.dumps(formulation_rag, ensure_ascii=False)
    form_path = tb_dir / "aoba_formulation_rag.json"
    form_path.write_text(form_json_str, encoding="utf-8")
    form_ver = hashlib.sha256(form_json_str.encode("utf-8")).hexdigest()[:10]

    shard_ver_map: dict[str, str] = {}
    for shard_key, shard_obj in code_shards.items():
        sh_str = json.dumps(shard_obj, ensure_ascii=False)
        (tb_dir / "aoba_src" / f"{shard_key}.json").write_text(sh_str, encoding="utf-8")
        shard_ver_map[shard_key] = hashlib.sha256(sh_str.encode("utf-8")).hexdigest()[:10]
    code_index["shard_versions"] = shard_ver_map
    code_idx_str = json.dumps(code_index, ensure_ascii=False)
    code_idx_path = tb_dir / "aoba_code_index.json"
    code_idx_path.write_text(code_idx_str, encoding="utf-8")
    code_idx_ver = hashlib.sha256(code_idx_str.encode("utf-8")).hexdigest()[:10]

    worker_js_code = build_worker_js(tfjs_url_web, tfjs_sha384_web)
    (tb_dir / "gemma-worker.js").write_text(worker_js_code, encoding="utf-8")
    worker_ver = hashlib.sha256(worker_js_code.encode("utf-8")).hexdigest()[:10]

    app_js_code = build_app_js(
        args.github_repo,
        is_standalone=False,
        tfjs_url=tfjs_url_web,
        tfjs_sha384=tfjs_sha384_web,
        worker_js_code="",
        worker_ver=worker_ver,
        rag_ver=rag_ver,
        formulation_ver=form_ver,
        code_index_ver=code_idx_ver,
        chapter_manifest=chapter_manifest,
        katex_js_rel="../katex/katex.min.js",
    )
    (tb_dir / "app.js").write_text(app_js_code, encoding="utf-8")
    app_ver = hashlib.sha256(app_js_code.encode("utf-8")).hexdigest()[:10]

    (tb_dir / "sims.js").write_text(sims_js_code, encoding="utf-8")
    sims_ver = hashlib.sha256(sims_js_code.encode("utf-8")).hexdigest()[:10]

    katex_link = '<link rel="stylesheet" href="../katex/katex.min.css">'
    brand_icon = '<img src="../assets/aoba_icon.svg" alt="AOBA" class="brand-icon">'
    portal_nav = (
        '<nav class="portal-nav-pills no-print" aria-label="AOBA ポータル移動">'
        '<a href="../" class="portal-nav-pill" title="AOBA モデル公式ホームページへ">🏠 AOBA Home</a>'
        '<a href="../docs/" class="portal-nav-pill" title="数理定式化・モデルドキュメントリーダーへ">📐 定式化・Docs</a>'
        '</nav>'
    )
    app_script_tag = (
        f'<script src="app.js?v={app_ver}" defer></script>\n'
        f'<script src="sims.js?v={sims_ver}" defer></script>'
    )

    full_audit_doc = build_html_document(
        preamble_html,
        structured_html,
        pager_top,
        pager_bottom,
        sidebar_html,
        katex_link,
        brand_icon,
        app_script_tag,
        refs_sidebar_html=refs_sidebar_html,
        ref_count=ref_count,
        favicon_href="../assets/aoba_icon.svg",
        portal_nav_html=portal_nav,
        github_repo=args.github_repo,
    )
    n_imgs = audit_html(full_audit_doc, structured_html, tb_dir, check_no_inline_handlers=True)

    initial_ch_html = chapter_list[0]["html"] if chapter_list else structured_html
    full_html = build_html_document(
        preamble_html,
        initial_ch_html,
        pager_top,
        pager_bottom,
        sidebar_html,
        katex_link,
        brand_icon,
        app_script_tag,
        refs_sidebar_html=refs_sidebar_html,
        ref_count=ref_count,
        favicon_href="../assets/aoba_icon.svg",
        portal_nav_html=portal_nav,
        github_repo=args.github_repo,
    )

    tb_index_path = tb_dir / "index.html"
    tb_index_path.write_text(full_html, encoding="utf-8")

    portal_stats = build_portal_and_docs(
        repo_root=REPO_ROOT,
        out_dir=out_dir,
        node_bin=node_bin,
        katex_dir=katex_dir,
        protect_fn=protect_code_math_and_expand_cjk_emphasis,
        render_katex_fn=render_math_via_node_katex,
        toc_chapters=toc_chapters,
        ref_count=ref_count,
        github_repo=args.github_repo,
    )
    print(
        f"[portal+docs] Built Official AOBA Homepage (/) & KaTeX Docs Reader (/docs/): "
        f"{portal_stats['doc_topics']} doc topics ({portal_stats['unique_docs']} files, "
        f"{portal_stats['total_math']:,} KaTeX equations, max doc fragment {portal_stats['max_doc_bytes'] / 1024 / 1024:.2f} MiB)."
    )

    for html_check_p in sorted(out_dir.rglob("*.html")):
        txt_h = html_check_p.read_text(encoding="utf-8")
        inline_scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>", txt_h, flags=re.I)
        if inline_scripts:
            raise RuntimeError(f"CSP audit failed: unexpected inline <script> tag in {html_check_p}: {inline_scripts}")
        stripped_h = re.sub(r"<script\b[^>]*>[\s\S]*?</script>", "", txt_h, flags=re.I)
        stripped_h = re.sub(r"<style\b[^>]*>[\s\S]*?</style>", "", stripped_h, flags=re.I)
        stripped_h = re.sub(r"<pre[\s\S]*?</pre>", "", stripped_h, flags=re.I)
        stripped_h = re.sub(r"<code[\s\S]*?</code>", "", stripped_h, flags=re.I)
        inline_ev = re.findall(r"\son[a-z]+\s*=", stripped_h, flags=re.I)
        if inline_ev:
            raise RuntimeError(f"Security audit failed: inline event handler in {html_check_p}: {inline_ev[:5]}")

    total_bytes = 0
    max_ch_bytes = 0
    for fpath in out_dir.rglob("*"):
        if fpath.is_file():
            sz = fpath.stat().st_size
            total_bytes += sz
            if fpath.parent.name in ("chapters", "pages"):
                max_ch_bytes = max(max_ch_bytes, sz)
            if sz >= CLOUDFLARE_MAX_FILE_BYTES:
                raise RuntimeError(
                    f"File {fpath} ({sz / 1024 / 1024:.2f} MiB) exceeds Cloudflare Pages 25 MiB limit!"
                )

    print("=== AOBA OFFICIAL PORTAL (/), KATEX DOCS (/docs/) & ESM TEXTBOOK (/textbook/) BUILT & VERIFIED ===")
    print(f"Output directory : {out_dir}")
    print(f"Portal / Docs    : /index.html ({(out_dir / 'index.html').stat().st_size / 1024:.1f} KiB), /docs/index.html ({(out_dir / 'docs' / 'index.html').stat().st_size / 1024:.1f} KiB)")
    print(f"Textbook shell   : /textbook/index.html ({tb_index_path.stat().st_size / 1024 / 1024:.2f} MiB; max fragment: {max_ch_bytes / 1024 / 1024:.2f} MiB; limit: 25.00 MiB)")
    print(
        f"RAG corpora      : textbook={rag_path.stat().st_size / 1024:.1f} KiB, "
        f"formulation={form_path.stat().st_size / 1024:.1f} KiB, "
        f"code_index={code_idx_path.stat().st_size / 1024:.1f} KiB (+ {len(code_shards)} lazy shards)"
    )
    print(f"Total site size  : {total_bytes / 1024 / 1024:.2f} MiB across all routes, external JS, 4-layer RAG JSON, vector SVGs/PNGs, and KaTeX assets")
    n_sims = len(re.findall(r'<div\s+class="aoba-sim"', structured_html))
    print(f"Chapters / Secs  : {len(toc_chapters)} textbook chapters ({len(chapter_list)} HTML fragments), {sum(len(c['subs']) for c in toc_chapters)} subsections, {n_imgs} vector SVGs, {n_sims} interactive animations")


if __name__ == "__main__":
    main()
