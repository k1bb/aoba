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

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MD = REPO_ROOT / "docs" / "textbook" / "ESM_Textbook_AOBA.md"
DEFAULT_OUT_DIR = REPO_ROOT / "site"
DEFAULT_GITHUB_REPO = os.environ.get("GITHUB_FEEDBACK_REPO", "k1bb/aoba")
PINNED_TFJS_CDN_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2"
TURNSTILE_API_URL = "https://challenges.cloudflare.com/turnstile/v0/api.js"
CLOUDFLARE_MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MiB per-file limit on Cloudflare Pages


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
        Path(os.path.expanduser("~")) / "miniforge" / "envs" / "myenv" / "bin" / "node",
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
        if level == 2 and (re.match(r"^\d+\.", plain) or plain.startswith("参考文献")):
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
                k = f"CITESTASH{stash_idx[0]:06d}END"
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
            prose_part = work

        body_html = prose_part + refs_part

    return body_html, toc_chapters, heading_records


def build_rag_corpus(md_text: str, heading_records: list[dict]) -> dict:
    """Build anchor-aligned RAG corpus (chunks, per-line equations, figures) for local Gemma."""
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
            num_sm = re.search(r"(\d+\.\d+[a-z]?)", s_lbl)
            if num_sm:
                nk = num_sm.group(1)
                figures_map[f"アニメ{nk}"] = s_entry
                figures_map[f"アニメ {nk}"] = s_entry
                figures_map[s_lbl] = s_entry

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
        "schema": "aoba_textbook_rag_v1",
        "chunk_count": len(chunks),
        "equation_count": len(equations_map),
        "chunks": chunks,
        "equations": equations_map,
        "figures": figures_map,
    }


def build_sidebar_html(toc_chapters) -> str:
    items = []
    for ch in toc_chapters:
        is_open = " open" if ch["id"] in ("sec-0", "sec-1") else ""
        subs_html = ""
        if ch["subs"]:
            sub_lis = "\n".join(
                f'<li><a href="#{s["id"]}" class="toc-sub-link">{html.escape(s["title"])}</a></li>'
                for s in ch["subs"]
            )
            subs_html = f'<ul class="toc-sub-list">\n{sub_lis}\n</ul>'
        items.append(
            f'<details class="toc-ch"{is_open}>'
            f'<summary><a href="#{ch["id"]}" class="toc-ch-link">{html.escape(ch["title"])}</a></summary>'
            f"{subs_html}"
            f"</details>"
        )
    return "\n".join(items)


def audit_html(full_html: str, article_html: str, base_dir: Path, check_no_inline_handlers: bool = True) -> int:
    assert "katex-error" not in article_html, "Found katex-error in rendered article HTML"
    assert "MATHBLOCK" not in article_html and "MATHSPAN" not in article_html and "CODESTASH" not in article_html

    if check_no_inline_handlers:
        html_without_scripts_styles = re.sub(r"<(script|style)[\s\S]*?</\1>", "", full_html, flags=re.I)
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
        p = base_dir / src
        if not p.is_file() or p.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty image referenced in HTML: {p}")
    fig_srcs = re.findall(r'data-fig-src="([^"]+)"', article_html)
    return len(set(img_srcs) | set(fig_srcs))


AI_AND_FEEDBACK_CSS = r"""
/* === Intelligent Textbook: Gemma AI Tutor + Improvement Request Cart === */
:root {
  --drawer-w: 420px;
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
  top: 56px;
  right: 0;
  width: min(var(--drawer-w), 100vw);
  height: calc(100vh - 56px);
  background: #ffffff;
  border-left: 1px solid #cbd5e1;
  box-shadow: -8px 0 30px rgba(15, 23, 42, 0.12);
  z-index: 85;
  display: flex;
  flex-direction: column;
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
  padding: 8px 8px 9px;
  font-size: 0.80rem;
  font-weight: 700;
  cursor: pointer;
  border-radius: 6px 6px 0 0;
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
  padding: 9px 11px 11px;
  background: #ffffff;
  border-top: 1px solid #e2e8f0;
}
.composer-opts {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.72rem;
  color: #64748b;
  margin-bottom: 6px;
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
  padding: 10px 12px 12px;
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
  touch-action: none;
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
  font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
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
  font-family: "SFMono-Regular", "Hiragino Kaku Gothic ProN", monospace, sans-serif;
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
  .assist-drawer, .sel-popover, .inline-widget-bar, .fb-modal-backdrop, .no-print {
    display: none !important;
  }
  .aoba-sim {
    break-inside: avoid;
    border-color: #cbd5e1;
    box-shadow: none;
  }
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

function configureWebGpuEnv(tfMod) {
  if (!tfMod || !tfMod.env) return;
  tfMod.env.useWasmCache = false;
  tfMod.env.allowLocalModels = false;
  const onnxEnv = tfMod.env.backends && tfMod.env.backends.onnx;
  if (onnxEnv && onnxEnv.wasm) {
    onnxEnv.wasm.proxy = false;
    onnxEnv.wasm.numThreads = 1;
    const ortVer = onnxEnv.versions && onnxEnv.versions.web;
    const cdnPrefix = ortVer
      ? ("https://cdn.jsdelivr.net/npm/onnxruntime-web@" + ortVer + "/dist/")
      : "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/";
    const wp = onnxEnv.wasm.wasmPaths;
    if (typeof wp === "string" && wp.startsWith("blob:")) {
      onnxEnv.wasm.wasmPaths = cdnPrefix;
    } else if (wp && typeof wp === "object" && typeof wp.mjs === "string" && wp.mjs.startsWith("blob:")) {
      onnxEnv.wasm.wasmPaths = cdnPrefix;
    }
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

async function loadEngine(engineKey) {
  if (model && engineKind === engineKey) {
    self.postMessage({ type: "ready", engineKey });
    return;
  }
  if (!tf) {
    self.postMessage({ type: "status", text: "Transformers.js v4.3.2 ランタイムを読み込み中..." });
    tf = await verifyAndLoadTfjs();
    configureWebGpuEnv(tf);
  }
  if (tf.InterruptableStoppingCriteria) {
    stopCriteria = new tf.InterruptableStoppingCriteria();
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
  } else {
    const mid = "onnx-community/gemma-3-1b-it-ONNX-GQA";
    self.postMessage({ type: "status", text: "Gemma 3 1B トークナイザを初期化中..." });
    tokenizer = await tf.AutoTokenizer.from_pretrained(mid, { progress_callback: reportProgress });
    self.postMessage({ type: "status", text: "Gemma 3 1B (q4f16 WebGPU) をロード中..." });
    model = await tf.AutoModelForCausalLM.from_pretrained(mid, {
      dtype: "q4f16",
      device: "webgpu",
      progress_callback: reportProgress,
    });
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

<!-- Right-hand Intelligent Tutor & Feedback Drawer -->
<aside class="assist-drawer no-print" id="assistDrawer" aria-label="ローカルGemma AIチューター・改善要望トレイ">
  <div class="drawer-tabs">
    <button type="button" class="drawer-tab active" id="tabBtnChat">🤖 Gemma 質問チャット</button>
    <button type="button" class="drawer-tab" id="tabBtnFb">📝 改善要望トレイ (<span id="tabFbCount">0</span>)</button>
    <button type="button" class="drawer-close" id="btnCloseDrawer" title="閉じる">✕</button>
  </div>

  <!-- PANE 1: Local Gemma WebGPU Tutor -->
  <div class="drawer-pane active" id="paneChat">
    <div class="engine-bar">
      <div class="engine-row">
        <select id="gemmaEngineSelect" class="engine-select">
          <option value="gemma4-e2b">Gemma 4 E2B (WebGPU・標準・図の視覚読解対応)</option>
          <option value="gemma3-1b">Gemma 3 1B (WebGPU・軽量省メモリ ~0.7GB)</option>
          <option value="ollama">ローカル Ollama (localhost 限定接続)</option>
        </select>
        <button type="button" class="btn-sm" id="btnLoadModel">AI起動</button>
      </div>
      <div class="ollama-cfg" id="ollamaCfgRow">
        <input type="text" id="ollamaUrlInput" value="localhost:11434" placeholder="localhost:11434">
        <input type="text" id="ollamaModelInput" value="gemma4:e4b" placeholder="モデル名 (例: gemma4:e4b)">
      </div>
      <div class="model-status-wrap">
        <div class="status-line">
          <span><span class="status-dot" id="modelStatusDot"></span><span id="modelStatusText">未起動（初回のみブラウザにモデルをキャッシュします）</span></span>
          <button type="button" class="chat-mini-btn" id="btnClearChat" title="会話をリセット">履歴クリア</button>
        </div>
        <div class="dl-progress" id="dlProgressWrap"><div class="dl-progress-bar" id="dlProgressBar"></div></div>
      </div>
    </div>

    <div class="chat-messages" id="chatMessages">
      <div class="chat-msg assistant">
        <p><strong>ローカル Gemma 教科書チューター</strong>へようこそ。ブラウザ内の WebGPU（サーバー送信なし）と全 14 章の教科書インデックス（RAG）を組み合わせて質問に答えます。</p>
        <p>本文のドラッグ選択や、各式・各図の右上に現れる <strong>「🤖 式/図を質問」</strong> からもピンポイントで質問できます。記述が分かりにくい箇所があれば、回答下のボタンからそのまま <strong>改善要望トレイ</strong> に記録できます。</p>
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
        <label style="display:inline-flex;align-items:center;gap:4px;cursor:pointer;" title="Gemma 4 のステップバイステップ思考モード">
          <input type="checkbox" id="gemmaThinkToggle"> 思考モード
        </label>
      </div>
      <div class="chat-input-row">
        <textarea id="chatInput" class="chat-textarea" maxlength="2000" placeholder="例: 式 (8.111) の運動量フラックス抽出高度が 18–21 km なのはなぜ？"></textarea>
        <div style="display:flex;flex-direction:column;gap:5px;">
          <button type="button" class="btn-sm" id="btnSendChat">送信</button>
          <button type="button" class="btn-sm danger" id="btnStopChat" style="display:none;">停止</button>
        </div>
      </div>
    </div>
  </div>

  <!-- PANE 2: Improvement Request Cart -> GitHub Issues -->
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
  let katexLoadPromise = null;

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

  function toggleAllToc(openState) {
    document.querySelectorAll("#tocNav details.toc-ch").forEach((d) => { d.open = openState; });
  }

  function filterToc(q) {
    const term = String(q || "").trim().toLowerCase();
    document.querySelectorAll("#tocNav details.toc-ch").forEach((d) => {
      if (!term) {
        d.style.display = "";
        d.querySelectorAll("li").forEach((li) => { li.style.display = ""; });
        return;
      }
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

  function bindStaticPageControls() {
    const btnOpenAi = document.getElementById("btnTopOpenAi");
    if (btnOpenAi) btnOpenAi.addEventListener("click", () => toggleAssistDrawer(true, "chat"));
    const btnOpenFb = document.getElementById("btnTopOpenFb");
    if (btnOpenFb) btnOpenFb.addEventListener("click", () => toggleAssistDrawer(true, "feedback"));
    const btnSerif = document.getElementById("btnTopToggleSerif");
    if (btnSerif) btnSerif.addEventListener("click", () => document.body.classList.toggle("serif-mode"));
    const btnPrint = document.getElementById("btnTopPrint");
    if (btnPrint) btnPrint.addEventListener("click", () => window.print());

    const tocSearch = document.getElementById("tocSearch");
    if (tocSearch) tocSearch.addEventListener("input", () => filterToc(tocSearch.value));
    const btnExpandToc = document.getElementById("btnTocExpandAll");
    if (btnExpandToc) btnExpandToc.addEventListener("click", () => toggleAllToc(true));
    const btnCollapseToc = document.getElementById("btnTocCollapseAll");
    if (btnCollapseToc) btnCollapseToc.addEventListener("click", () => toggleAllToc(false));

    const lb = document.getElementById("lightbox");
    const lbImg = document.getElementById("lightboxImg");
    if (lb) {
      lb.addEventListener("click", () => lb.classList.remove("active"));
    }
    document.querySelectorAll("figure.book-figure img").forEach((img) => {
      img.addEventListener("click", () => {
        if (lb && lbImg) {
          lbImg.src = img.getAttribute("src") || "";
          lb.classList.add("active");
        }
      });
    });

    document.getElementById("tabBtnChat").addEventListener("click", () => switchDrawerTab("chat"));
    document.getElementById("tabBtnFb").addEventListener("click", () => switchDrawerTab("feedback"));
    document.getElementById("btnCloseDrawer").addEventListener("click", () => toggleAssistDrawer(false));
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
    const headings = document.querySelectorAll(".paper h2[id], .paper h3[id]");
    let best = null;
    for (const h of headings) {
      const rect = h.getBoundingClientRect();
      if (rect.top <= 130) best = h;
      else break;
    }
    if (best) {
      currentSecId = best.id;
      currentSecTitle = best.textContent.replace(/#$/, "").trim();
      const ind = document.getElementById("activeSecIndicator");
      if (ind) ind.textContent = "📖 閲覧中: " + currentSecTitle.slice(0, 26);
    }
  }
  window.addEventListener("scroll", updateActiveSectionOnScroll, { passive: true });

  function attachInlineWidgets() {
    document.querySelectorAll(".paper .math-display").forEach((mb) => {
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

    document.querySelectorAll(".paper figure.book-figure").forEach((fig) => {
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

  document.addEventListener("mouseup", (ev) => {
    if (selPopover.contains(ev.target)) return;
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
      const top = Math.max(62, rect.top - 42);
      const left = Math.min(window.innerWidth - 250, Math.max(12, rect.left + rect.width / 2 - 110));
      selPopover.style.top = top + "px";
      selPopover.style.left = left + "px";
      selPopover.classList.add("visible");
    }, 15);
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

  function toggleAssistDrawer(forceOpen, tabName) {
    const dr = document.getElementById("assistDrawer");
    const next = typeof forceOpen === "boolean" ? forceOpen : !dr.classList.contains("open");
    dr.classList.toggle("open", next);
    document.body.classList.toggle("drawer-open", next);
    if (next && tabName) switchDrawerTab(tabName);
    if (next) {
      ensureRagLoaded();
      ensureKatexJsLoaded();
      probeFeedbackEndpoint();
    }
  }

  function switchDrawerTab(tabName) {
    const isChat = tabName === "chat";
    document.getElementById("tabBtnChat").classList.toggle("active", isChat);
    document.getElementById("tabBtnFb").classList.toggle("active", !isChat);
    document.getElementById("paneChat").classList.toggle("active", isChat);
    document.getElementById("paneFeedback").classList.toggle("active", !isChat);
    if (!isChat) probeFeedbackEndpoint();
  }

  function pinContextForChat(pinObj) {
    currentPin = pinObj;
    const banner = document.getElementById("chatPinBanner");
    const txt = document.getElementById("chatPinText");
    const visWrap = document.getElementById("chatVisionToggleWrap");
    const labelStr = "[" + pinObj.sec_title.slice(0, 20) + "] " + pinObj.target_label + ": " + pinObj.quote.replace(/\s+/g, " ").slice(0, 50);
    txt.textContent = "📌 " + labelStr;
    const isGemma4 = document.getElementById("gemmaEngineSelect").value === "gemma4-e2b";
    visWrap.style.display = (pinObj.target_type === "figure" && pinObj.img_el && isGemma4) ? "inline-flex" : "none";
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
    const asciiMatches = norm.match(/[a-z][a-z0-9_]{1,24}|\d+\.\d+[a-z]?/g);
    if (asciiMatches) tokens.push(...asciiMatches);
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

  function buildBm25(corpus) {
    const docs = corpus.chunks;
    const N = docs.length;
    const df = new Map();
    const docTfs = [];
    let totalLen = 0;

    for (const ch of docs) {
      const toks = tokenizeForBm25(ch.title + " " + ch.title + " " + ch.text);
      totalLen += toks.length;
      const tf = new Map();
      for (const t of toks) tf.set(t, (tf.get(t) || 0) + 1);
      for (const t of tf.keys()) df.set(t, (df.get(t) || 0) + 1);
      docTfs.push({ len: toks.length, tf });
    }
    return { N, avgdl: totalLen / Math.max(1, N), df, docTfs };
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
      if (ragCorpus) bm25Index = buildBm25(ragCorpus);
      return ragCorpus;
    })().catch((err) => {
      console.warn("RAG load failed:", err);
      return null;
    });
    return ragLoadPromise;
  }

  function retrieveContext(query) {
    if (!ragCorpus || !bm25Index) return { contextText: "", refs: [] };
    const refs = [];
    const blocks = [];
    const seenSecs = new Set();

    if (currentPin) {
      blocks.push("【読者が選択中の対象 (" + currentPin.sec_title + " / " + currentPin.target_label + ")】\n" + currentPin.quote);
      refs.push({ label: currentPin.target_label, sec_id: currentPin.sec_id });
    }

    const eqMentions = [...query.matchAll(/(?:式\s*)?[（(]?(\d+\.\d+)[）)]?/g)].map((m) => m[1]);
    for (const tag of eqMentions.slice(0, 4)) {
      const eq = ragCorpus.equations[tag];
      if (eq) {
        blocks.push("【式 (" + tag + ") (" + eq.sec_title + ")】\n$$" + eq.latex + " \\tag{" + tag + "}$$\n解説: " + eq.note);
        refs.push({ label: "式 (" + tag + ")", sec_id: eq.sec_id });
      }
    }

    const figMentions = [...query.matchAll(/図\s*(\d+(?:\.\d+)*[a-z]?)/gi)].map((m) => m[1]);
    for (const fk of figMentions.slice(0, 3)) {
      const fg = ragCorpus.figures[fk];
      if (fg) {
        blocks.push("【" + fg.label + " (" + fg.sec_title + ")】\nキャプション: " + fg.caption);
        refs.push({ label: fg.label, sec_id: fg.sec_id });
      }
    }

    const qToks = tokenizeForBm25(query + (currentPin ? " " + currentPin.quote.slice(0, 120) : ""));
    const k1 = 1.5, b = 0.75;
    const scores = ragCorpus.chunks.map((ch, idx) => {
      const { len, tf } = bm25Index.docTfs[idx];
      let s = 0;
      for (const qt of qToks) {
        const f = tf.get(qt) || 0;
        if (!f) continue;
        const n_q = bm25Index.df.get(qt) || 0;
        const idf = Math.log(1 + (bm25Index.N - n_q + 0.5) / (n_q + 0.5));
        s += idf * ((f * (k1 + 1)) / (f + k1 * (1 - b + b * (len / bm25Index.avgdl))));
      }
      if (currentPin && ch.sec_id === currentPin.sec_id) s += 8.0;
      else if (ch.sec_id === currentSecId) s += 3.2;
      return { idx, s };
    });

    scores.sort((a, b2) => b2.s - a.s);
    let charBudget = 5200;
    for (const item of scores.slice(0, 4)) {
      if (item.s <= 0.1 && blocks.length > 0) break;
      const ch = ragCorpus.chunks[item.idx];
      const snippet = ch.text.slice(0, Math.min(2200, charBudget));
      if (!snippet) continue;
      blocks.push("【教科書抜粋: " + ch.title + "】\n" + snippet);
      charBudget -= snippet.length;
      if (!seenSecs.has(ch.sec_id)) {
        seenSecs.add(ch.sec_id);
        refs.push({ label: ch.title.slice(0, 24), sec_id: ch.sec_id });
      }
      if (charBudget <= 400) break;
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

  function onEngineChange() {
    const val = document.getElementById("gemmaEngineSelect").value;
    document.getElementById("ollamaCfgRow").classList.toggle("visible", val === "ollama");
    const visWrap = document.getElementById("chatVisionToggleWrap");
    if (visWrap) {
      visWrap.style.display = (currentPin && currentPin.target_type === "figure" && currentPin.img_el && val === "gemma4-e2b") ? "inline-flex" : "none";
    }
    if (loadedEngineKey && loadedEngineKey !== val) {
      setModelStatus("", "エンジン切替済み（「AI起動」または質問送信でロードします）");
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
    function configureMainWebGpuEnv(tfMod) {
      if (!tfMod || !tfMod.env) return;
      tfMod.env.useWasmCache = false;
      tfMod.env.allowLocalModels = false;
      const onnxEnv = tfMod.env.backends && tfMod.env.backends.onnx;
      if (onnxEnv && onnxEnv.wasm) {
        onnxEnv.wasm.proxy = false;
        onnxEnv.wasm.numThreads = 1;
        const ortVer = onnxEnv.versions && onnxEnv.versions.web;
        const cdnPrefix = ortVer
          ? ("https://cdn.jsdelivr.net/npm/onnxruntime-web@" + ortVer + "/dist/")
          : "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/";
        const wp = onnxEnv.wasm.wasmPaths;
        if (typeof wp === "string" && wp.startsWith("blob:")) {
          onnxEnv.wasm.wasmPaths = cdnPrefix;
        } else if (wp && typeof wp === "object" && typeof wp.mjs === "string" && wp.mjs.startsWith("blob:")) {
          onnxEnv.wasm.wasmPaths = cdnPrefix;
        }
      }
    }
    async function verifyAndLoadMainTfjs() {
      if (TFJS_EXPECTED_SHA384) {
        const resp = await fetch(TFJS_URL);
        if (!resp.ok) throw new Error("Transformers.js 取得失敗: HTTP " + resp.status);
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
        emit({ type: "status", text: "Transformers.js v4.3.2 を読み込み中 (file:// 直接モード)..." });
        tf = await verifyAndLoadMainTfjs();
        configureMainWebGpuEnv(tf);
      }
      if (tf.InterruptableStoppingCriteria) stopCriteria = new tf.InterruptableStoppingCriteria();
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
        const mid = "onnx-community/gemma-3-1b-it-ONNX-GQA";
        emit({ type: "status", text: "Gemma 3 1B トークナイザを初期化中..." });
        tokenizer = await tf.AutoTokenizer.from_pretrained(mid, { progress_callback: reportProgress });
        emit({ type: "status", text: "Gemma 3 1B (q4f16 WebGPU) をロード中..." });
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
    const engineKey = document.getElementById("gemmaEngineSelect").value;
    const btn = document.getElementById("btnLoadModel");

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
        if (!r.ok) throw new Error("HTTP " + r.status);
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
          setModelStatus("loading", (d.file || "weights") + " をダウンロード中 (" + Math.round(d.progress) + "%)", d.progress);
        } else if (d.type === "status") {
          setModelStatus("loading", d.text, 8);
        } else if (d.type === "ready") {
          worker.removeEventListener("message", handler);
          loadedEngineKey = d.engineKey;
          btn.disabled = false;
          btn.textContent = "準備完了";
          setModelStatus("ready", d.engineKey === "gemma4-e2b" ? "Gemma 4 E2B (WebGPU) 準備完了" : "Gemma 3 1B (WebGPU) 準備完了");
          resolve();
        } else if (d.type === "error") {
          worker.removeEventListener("message", handler);
          btn.disabled = false;
          setModelStatus("error", "エラー: " + d.message);
          reject(new Error(d.message));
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
    if (target.startsWith("sec-") && SEC_ID_RE.test(target)) {
      const el = document.getElementById(target);
      if (el) {
        el.scrollIntoView({ behavior: "smooth", block: "start" });
        el.classList.remove("flash-highlight");
        void el.offsetWidth;
        el.classList.add("flash-highlight");
      }
      return;
    }
    if (!/^\d+\.\d+$/.test(target)) return;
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

    work = work.replace(/式\s*\((\d+\.\d+)\)/g, (_, tag) => {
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
    p.textContent = "会話履歴をクリアしました。新しい質問をどうぞ。";
    msg.appendChild(p);
    box.appendChild(msg);
  }

  async function handleSendChat() {
    if (isGenerating) return;
    const inp = document.getElementById("chatInput");
    const userQ = inp.value.trim().slice(0, 2000);
    if (!userQ) return;

    await ensureRagLoaded();
    await ensureKatexJsLoaded();

    const engineKey = document.getElementById("gemmaEngineSelect").value;
    const enableThinking = document.getElementById("gemmaThinkToggle").checked;
    const pinSnap = currentPin ? Object.assign({}, currentPin) : null;
    const useVision = Boolean(
      pinSnap &&
      pinSnap.target_type === "figure" &&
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
      pinNoteEl.textContent = "📌 " + pinSnap.target_label + (useVision ? " (図の視覚入力ON)" : "");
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
    initP.textContent = "教科書コンテキストを検索中...";
    botBody.appendChild(initP);
    botDiv.appendChild(botBody);
    msgBox.appendChild(botDiv);
    msgBox.scrollTop = msgBox.scrollHeight;

    const { contextText, refs } = retrieveContext(userQ);
    let imageDataUrl = null;
    if (useVision) {
      imageDataUrl = await rasterizeImgToPngDataUrl(pinSnap.img_el);
    }

    const sysPrompt =
      "あなたは地球システムモデル教科書『地球システムモデル入門 — AOBA で学ぶ気候・生態系・物質循環の数理と実装』に埋め込まれた専門AIチューター（Gemma）です。\n" +
      "以下の【教科書コンテキスト】に記載された物理法則・数式・式番号・図版に厳密に基づいて、日本語で分かりやすく正確に回答してください。\n" +
      "数式を書く際は $...$ または $$...$$ の LaTeX 記法を用い、引用する式番号は「式 (8.111)」のように明記してください。教科書に記載がない事項を推測で断定しないでください。\n\n" +
      "【教科書コンテキスト】\n" + (contextText || "（該当抜粋なし）");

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
        if (!resp.ok) throw new Error("Ollama HTTP " + resp.status);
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
            maxNewTokens: enableThinking ? 1024 : 640,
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
    askAboutSim(node, label, quote, canvasEl) {
      const sec = findNearestSection(node);
      pinContextForChat({
        target_type: "figure",
        sec_id: sec.id,
        sec_title: sec.title,
        target_label: label || "対話型アニメーション",
        quote: quote || "",
        fig_src: "",
        img_el: canvasEl || null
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

  bindStaticPageControls();
  attachInlineWidgets();
  renderCart();
  updateActiveSectionOnScroll();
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
) -> str:
    katex_js_url = "" if is_standalone else "katex/katex.min.js"
    rag_json_url = "" if is_standalone else (f"textbook_rag.json?v={rag_ver}" if rag_ver else "textbook_rag.json")
    worker_script_url = "" if is_standalone else (f"gemma-worker.js?v={worker_ver}" if worker_ver else "gemma-worker.js")
    embedded_worker_src = worker_js_code if is_standalone else ""
    out = APP_JS_TEMPLATE
    out = out.replace("__GITHUB_REPO_JSON__", json.dumps(github_repo))
    out = out.replace("__KATEX_JS_URL_JSON__", json.dumps(katex_js_url))
    out = out.replace("__RAG_JSON_URL_JSON__", json.dumps(rag_json_url))
    out = out.replace("__WORKER_SCRIPT_URL_JSON__", json.dumps(worker_script_url))
    out = out.replace("__TFJS_URL_JSON__", json.dumps(tfjs_url))
    out = out.replace("__TFJS_SHA384_JSON__", json.dumps(tfjs_sha384))
    out = out.replace("__TURNSTILE_URL_JSON__", json.dumps(TURNSTILE_API_URL))
    out = out.replace("__GEMMA_WORKER_SOURCE_JSON__", json.dumps(embedded_worker_src))
    return out.strip() + "\n"


def build_html_document(
    structured_html: str,
    sidebar_html: str,
    katex_head_tag: str,
    brand_icon_html: str,
    app_script_tag: str,
    inline_rag_script: str = "",
) -> str:
    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="【ベータ版】地球システムモデル（ESM）の物理・化学・生態学的基礎から数値離散化、計算機実装までを AOBA を題材に学ぶ全14章の公開教科書（ローカル Gemma AI チューター搭載）">
<title>【ベータ版】地球システムモデル入門 — AOBA で学ぶ気候・生態系・物質循環の数理と実装</title>
<link rel="icon" type="image/svg+xml" href="assets/aoba_icon.svg">
{katex_head_tag}
<style>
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
}}

* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; font-size: 16px; }}
body {{
  margin: 0;
  background: var(--bg-page);
  color: var(--ink-body);
  font-family: "Hiragino Kaku Gothic ProN", "Hiragino Sans", "Noto Sans JP", "Noto Sans CJK JP", "BIZ UDPGothic", "Yu Gothic", "Meiryo", -apple-system, BlinkMacSystemFont, sans-serif;
  line-height: 1.84;
  -webkit-font-smoothing: antialiased;
}}

.topbar {{
  position: sticky;
  top: 0;
  z-index: 70;
  height: 56px;
  background: rgba(15, 23, 42, 0.96);
  backdrop-filter: blur(8px);
  color: #f8fafc;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 20px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.2);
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
  min-height: calc(100vh - 56px);
}}

.sidebar {{
  width: var(--sidebar-w);
  flex-shrink: 0;
  background: var(--bg-sidebar);
  color: var(--fg-sidebar);
  position: sticky;
  top: 56px;
  height: calc(100vh - 56px);
  overflow-y: auto;
  padding: 16px 14px 36px;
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
  font-family: "Hiragino Mincho ProN", "Noto Serif JP", "Noto Serif CJK JP", "Yu Mincho", "YuMincho", Georgia, serif;
}}
h1, h2, h3, h4 {{
  font-family: "Hiragino Kaku Gothic ProN", "Hiragino Sans", "Noto Sans JP", "Yu Gothic", sans-serif;
  color: var(--ink);
  line-height: 1.38;
  scroll-margin-top: 74px;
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
  font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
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
}}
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
  font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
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

{AI_AND_FEEDBACK_CSS}

@media (max-width: 1024px) {{
  .sidebar {{ display: none; }}
  .brand-sub {{ display: none; }}
  .paper {{ padding: 28px 20px; }}
}}

@media print {{
  @page {{ size: A4; margin: 15mm 13mm 16mm 13mm; }}
  body {{ background: #ffffff; font-size: 10.2pt; line-height: 1.65; }}
  .topbar, .sidebar, .anchor-link, .lightbox {{ display: none !important; }}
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
<body>

<header class="topbar">
  <div class="brand">
    {brand_icon_html}
    <span class="topbar-beta-pill">ベータ版</span>
    <span>地球システムモデル入門</span>
    <span class="brand-sub">AOBA で学ぶ気候・生態系・物質循環の数理と実装（全14章・ローカルGemma搭載）</span>
  </div>
  <div class="topbar-actions">
    <button type="button" class="btn-tool ai-btn" id="btnTopOpenAi">🤖 Gemma AI チューター</button>
    <button type="button" class="btn-tool fb-btn" id="btnTopOpenFb">📝 改善要望 <span class="fb-count-badge empty" id="topFbCountBadge">0</span></button>
    <button type="button" class="btn-tool secondary" id="btnTopToggleSerif">明朝 / ゴシック</button>
    <button type="button" class="btn-tool secondary" id="btnTopPrint">印刷 / PDF</button>
  </div>
</header>

<div class="layout">
  <aside class="sidebar" aria-label="教科書目次">
    <input type="search" id="tocSearch" class="toc-search" placeholder="章・節タイトルで絞り込み...">
    <div class="toc-controls">
      <span>全 14 章 ＋ 参考文献</span>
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
    <article class="paper">
      {structured_html}
    </article>
  </main>
</div>

<div class="lightbox" id="lightbox">
  <img id="lightboxImg" src="" alt="">
</div>

{inline_rag_script}
{ASSISTANT_WIDGET_HTML}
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
        "child-src 'self' blob: challenges.cloudflare.com",
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' data: blob:",
        "font-src 'self' data:",
        f"connect-src 'self' data: blob: cdn.jsdelivr.net huggingface.co *.huggingface.co *.hf.co *.xethub.hf.co *.cdn.hf.co *.aws.cdn.hf.co *.gcp.cdn.hf.co challenges.cloudflare.com {loopback_http}",
        "frame-src challenges.cloudflare.com",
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

/katex/fonts/*
  Cache-Control: public, max-age=31536000, immutable

/katex/*.css
  Cache-Control: public, max-age=604800

/katex/*.js
  Cache-Control: public, max-age=604800

/app.js
  Cache-Control: public, max-age=3600

/sims.js
  Cache-Control: public, max-age=3600

/gemma-worker.js
  Cache-Control: public, max-age=3600

/textbook_rag.json
  Cache-Control: public, max-age=3600

/figures/*.svg
  Cache-Control: public, max-age=86400

/assets/*.svg
  Cache-Control: public, max-age=86400
"""
    (out_dir / "_headers").write_text(headers, encoding="utf-8")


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

    structured_html, toc_chapters, heading_records = enhance_html_structure(raw_html)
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

    for key, khtml in rendered_math.items():
        if key.startswith("MATHBLOCK"):
            raw_tex = math_raw_tex.get(key, "")
            eq_tags = ",".join(re.findall(r"\\tag\{([^}]+)\}", raw_tex))
            tex_preview = html.escape(raw_tex[:750])
            attrs = f' data-eq-tags="{html.escape(eq_tags)}" data-tex="{tex_preview}"' if eq_tags else f' data-tex="{tex_preview}"'
            wrapper = f'<div class="math-display"{attrs}>{khtml}</div>'
            structured_html = structured_html.replace(f"<p>{key}</p>", wrapper)
            structured_html = structured_html.replace(key, wrapper)
        else:
            structured_html = structured_html.replace(key, khtml)

    rag_corpus = build_rag_corpus(raw_md_text, heading_records)
    print(
        f"[textbook] Built RAG corpus: {rag_corpus['chunk_count']} chunks, "
        f"{rag_corpus['equation_count']:,} indexed equations, {len(rag_corpus['figures']) // 3} indexed figures."
    )

    sidebar_html = build_sidebar_html(toc_chapters)
    local_tfjs = resolve_optional_local_tfjs()
    env_tfjs_sha384 = os.environ.get("AOBA_TFJS_SHA384", "").strip()

    if args.standalone is not None:
        out_file = args.standalone.resolve()
        out_file.parent.mkdir(parents=True, exist_ok=True)

        def _inline_img_src(m: re.Match[str]) -> str:
            rel_src = m.group(1)
            if rel_src.startswith("data:"):
                return m.group(0)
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
                    return f'src="data:{mime};base64,{b64_img}"'
            raise FileNotFoundError(f"Standalone image asset not found for {rel_src}")

        structured_standalone = re.sub(r'(?<=\s)src="([^"]+)"', _inline_img_src, structured_html)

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

        rag_json_safe = (
            json.dumps(rag_corpus, ensure_ascii=False)
            .replace("</script>", "<\\/script>")
            .replace("<!--", "<\\!--")
        )
        inline_rag = f'<script id="aoba-rag-inline" type="application/json">{rag_json_safe}</script>'

        worker_js_code = build_worker_js(PINNED_TFJS_CDN_URL, env_tfjs_sha384)
        sims_src_path = REPO_ROOT / "scripts" / "aoba_textbook_sims.js"
        sims_js_inline = sims_src_path.read_text(encoding="utf-8").replace("</script>", "<\\/script>")
        app_js_code = build_app_js(
            args.github_repo,
            is_standalone=True,
            tfjs_url=PINNED_TFJS_CDN_URL,
            tfjs_sha384=env_tfjs_sha384,
            worker_js_code=worker_js_code,
        ).replace("</script>", "<\\/script>")
        app_script_tag = f"<script>\n{app_js_code}\n{sims_js_inline}\n</script>"

        full_html = build_html_document(
            structured_standalone,
            sidebar_html,
            inline_head,
            brand_icon,
            app_script_tag,
            inline_rag_script=inline_rag,
        )
        n_imgs = audit_html(full_html, structured_standalone, out_file.parent, check_no_inline_handlers=True)
        out_file.write_text(full_html, encoding="utf-8")
        print(
            f"[textbook] Built hardened standalone HTML: {out_file} "
            f"({out_file.stat().st_size / 1024 / 1024:.2f} MB, {n_imgs} vector figures)"
        )
        return

    out_dir: Path = args.out_dir.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "assets").mkdir(parents=True, exist_ok=True)

    src_fig_dir = md_path.parent / "figures"
    for svg_p in sorted(src_fig_dir.glob("*.svg")):
        shutil.copy2(svg_p, out_dir / "figures" / svg_p.name)

    src_assets_dir = REPO_ROOT / "docs" / "assets"
    for svg_p in sorted(src_assets_dir.glob("*.svg")):
        shutil.copy2(svg_p, out_dir / "assets" / svg_p.name)

    prepare_katex_web_assets(katex_dir, out_dir)
    write_cloudflare_headers(out_dir)

    if local_tfjs is not None:
        vendor_dir = out_dir / "vendor"
        vendor_dir.mkdir(parents=True, exist_ok=True)
        dest_tfjs = vendor_dir / "transformers.min.js"
        shutil.copy2(local_tfjs, dest_tfjs)
        tfjs_url_web = "./vendor/transformers.min.js"
        tfjs_sha384_web = compute_sha384_sri(dest_tfjs.read_bytes())
    else:
        tfjs_url_web = PINNED_TFJS_CDN_URL
        tfjs_sha384_web = env_tfjs_sha384

    rag_json_str = json.dumps(rag_corpus, ensure_ascii=False)
    rag_path = out_dir / "textbook_rag.json"
    rag_path.write_text(rag_json_str, encoding="utf-8")
    rag_ver = hashlib.sha256(rag_json_str.encode("utf-8")).hexdigest()[:10]

    worker_js_code = build_worker_js(tfjs_url_web, tfjs_sha384_web)
    (out_dir / "gemma-worker.js").write_text(worker_js_code, encoding="utf-8")
    worker_ver = hashlib.sha256(worker_js_code.encode("utf-8")).hexdigest()[:10]

    app_js_code = build_app_js(
        args.github_repo,
        is_standalone=False,
        tfjs_url=tfjs_url_web,
        tfjs_sha384=tfjs_sha384_web,
        worker_js_code="",
        worker_ver=worker_ver,
        rag_ver=rag_ver,
    )
    (out_dir / "app.js").write_text(app_js_code, encoding="utf-8")
    app_ver = hashlib.sha256(app_js_code.encode("utf-8")).hexdigest()[:10]

    sims_js_code = (REPO_ROOT / "scripts" / "aoba_textbook_sims.js").read_text(encoding="utf-8")
    (out_dir / "sims.js").write_text(sims_js_code, encoding="utf-8")
    sims_ver = hashlib.sha256(sims_js_code.encode("utf-8")).hexdigest()[:10]

    katex_link = '<link rel="stylesheet" href="katex/katex.min.css">'
    brand_icon = '<img src="assets/aoba_icon.svg" alt="AOBA" class="brand-icon">'
    app_script_tag = (
        f'<script src="app.js?v={app_ver}" defer></script>\n'
        f'<script src="sims.js?v={sims_ver}" defer></script>'
    )
    full_html = build_html_document(structured_html, sidebar_html, katex_link, brand_icon, app_script_tag)

    index_path = out_dir / "index.html"
    index_path.write_text(full_html, encoding="utf-8")
    n_imgs = audit_html(full_html, structured_html, out_dir, check_no_inline_handlers=True)

    inline_scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>", full_html, flags=re.I)
    if inline_scripts:
        raise RuntimeError(f"CSP audit failed: unexpected inline <script> tag in site/index.html: {inline_scripts}")

    total_bytes = 0
    for fpath in out_dir.rglob("*"):
        if fpath.is_file():
            sz = fpath.stat().st_size
            total_bytes += sz
            if sz >= CLOUDFLARE_MAX_FILE_BYTES:
                raise RuntimeError(
                    f"File {fpath} ({sz / 1024 / 1024:.2f} MiB) exceeds Cloudflare Pages 25 MiB limit!"
                )

    print("=== AOBA HARDENED INTELLIGENT ESM TEXTBOOK SITE BUILT & VERIFIED ===")
    print(f"Output directory : {out_dir}")
    print(f"index.html size  : {index_path.stat().st_size / 1024 / 1024:.2f} MiB (limit: 25.00 MiB)")
    print(f"RAG corpus size  : {rag_path.stat().st_size / 1024:.1f} KiB ({rag_corpus['chunk_count']} chunks, {rag_corpus['equation_count']:,} equations)")
    print(f"Total site size  : {total_bytes / 1024 / 1024:.2f} MiB across all HTML, external JS, RAG JSON, vector SVGs, and KaTeX assets")
    n_sims = len(re.findall(r'<div\s+class="aoba-sim"', structured_html))
    print(f"Chapters / Secs  : {len(toc_chapters)} chapters, {sum(len(c['subs']) for c in toc_chapters)} subsections, {n_imgs} vector SVGs, {n_sims} interactive animations")


if __name__ == "__main__":
    main()
