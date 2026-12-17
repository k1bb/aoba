#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the static web site (Cloudflare Pages / GitHub Pages ready) for the AOBA ESM Textbook.

Reads:
  - docs/textbook/ESM_Textbook_AOBA.md
  - docs/textbook/figures/*.svg (22 pure-Unicode vector diagrams & quantitative plots)
  - docs/assets/*.svg (9 AOBA architectural vector diagrams + brand icon)

Outputs (default: --out-dir site):
  - site/index.html        (100% server-side pre-rendered KaTeX HTML, zero client-side math JS lag)
  - site/figures/*.svg     (22 vector SVG figures)
  - site/assets/*.svg      (9 architectural vector SVGs + aoba_icon.svg)
  - site/katex/katex.min.css + site/katex/fonts/*.woff2
  - site/_headers          (Cloudflare Pages caching & security headers)

Optional single-file offline export:
  python3 scripts/build_textbook_site.py --standalone ESM_Textbook_AOBA.html
"""
from __future__ import annotations

import argparse
import base64
import glob
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MD = REPO_ROOT / "docs" / "textbook" / "ESM_Textbook_AOBA.md"
DEFAULT_OUT_DIR = REPO_ROOT / "site"
CLOUDFLARE_MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MiB per-file limit on Cloudflare Pages


def find_node_binary() -> str:
    env_node = os.environ.get("NODE_BIN")
    if env_node and os.path.isfile(env_node):
        return env_node
    which_node = shutil.which("node")
    if which_node:
        return which_node
    for rel_node in ("miniforge/envs/myenv/bin/node", "miniforge3/envs/myenv/bin/node"):
        fallback = Path.home() / rel_node
        if fallback.is_file():
            return str(fallback)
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


def slugify_heading(text: str) -> str:
    clean = re.sub(r"<[^>]+>", "", text)
    clean = html.unescape(clean)
    clean = re.sub(r"`([^`]*)`", r"\1", clean)
    clean = re.sub(r"\$([^$]*)\$", r"\1", clean)
    clean = re.sub(r"[\\{}]", "", clean)
    m = re.match(r"^(\d+(?:\.\d+)*)", clean.strip())
    if m:
        num = m.group(1).replace(".", "-")
        return f"sec-{num}"
    slug = re.sub(r"[^\w\u3040-\u30ff\u4e00-\u9fff\-]+", "-", clean.strip().lower()).strip("-")
    return slug or "section"


def prepare_katex_web_assets(katex_dir: Path, out_dir: Path) -> None:
    """Copy KaTeX CSS (woff2-only for lean footprint) and WOFF2 fonts into out_dir/katex/."""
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
      trust: true,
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
        is_pb = "pb_diag" in src or "pb_plot" in src
        badge = '<span class="fig-badge pb">図解</span>' if is_pb else '<span class="fig-badge aoba">構造図</span>'
        cap_html = f"<figcaption>{badge} {caption}</figcaption>" if caption else ""
        return f'<figure class="book-figure">{img_tag}{cap_html}</figure>'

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
    return body_html, toc_chapters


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


def audit_html(full_html: str, article_html: str, base_dir: Path) -> int:
    assert "katex-error" not in full_html, "Found katex-error in rendered HTML"
    assert "MATHBLOCK" not in full_html and "MATHSPAN" not in full_html and "CODESTASH" not in full_html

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
    missing_anchors = [a for a in re.findall(r'href="#([^"]+)"', full_html) if a not in html_ids]
    if missing_anchors:
        raise RuntimeError(f"Broken #anchor links in HTML: {missing_anchors[:10]}")

    img_srcs = [s for s in re.findall(r'<img[^>]+src="([^"]+)"', full_html) if not s.startswith("data:")]
    for src in img_srcs:
        p = base_dir / src
        if not p.is_file() or p.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty image referenced in HTML: {p}")
    return len(set(img_srcs))


def build_html_document(
    structured_html: str,
    sidebar_html: str,
    katex_head_tag: str,
    brand_icon_html: str,
) -> str:
    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="地球システムモデル（ESM）の物理・化学・生態学的基礎から数値離散化、計算機実装までを AOBA を題材に学ぶ全14章の公開教科書">
<title>地球システムモデル入門 — AOBA で学ぶ気候・生態系・物質循環の数理と実装</title>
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
  z-index: 40;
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
  gap: 10px;
  flex-shrink: 0;
}}
.btn-tool {{
  background: #0f766e;
  color: #ffffff;
  border: 1px solid #14b8a6;
  border-radius: 7px;
  padding: 6px 13px;
  font-size: 0.82rem;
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
  .main-wrap {{ padding: 0; }}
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
    <span>地球システムモデル入門</span>
    <span class="brand-sub">AOBA で学ぶ気候・生態系・物質循環の数理と実装（全14章・ベクター図版）</span>
  </div>
  <div class="topbar-actions">
    <button class="btn-tool secondary" onclick="document.body.classList.toggle('serif-mode')">明朝 / ゴシック切替</button>
    <button class="btn-tool" onclick="window.print()">PDFとして印刷 / 保存</button>
  </div>
</header>

<div class="layout">
  <aside class="sidebar" aria-label="教科書目次">
    <input type="search" id="tocSearch" class="toc-search" placeholder="章・節タイトルで絞り込み..." oninput="filterToc(this.value)">
    <div class="toc-controls">
      <span>全 14 章 ナビゲーション</span>
      <span>
        <button onclick="toggleAllToc(true)">すべて展開</button> /
        <button onclick="toggleAllToc(false)">折りたたむ</button>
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

<div class="lightbox" id="lightbox" onclick="this.classList.remove('active')">
  <img id="lightboxImg" src="" alt="">
</div>

<script>
function toggleAllToc(openState) {{
  document.querySelectorAll('#tocNav details.toc-ch').forEach(d => {{ d.open = openState; }});
}}
function filterToc(q) {{
  const term = q.trim().toLowerCase();
  document.querySelectorAll('#tocNav details.toc-ch').forEach(d => {{
    if (!term) {{
      d.style.display = '';
      d.querySelectorAll('li').forEach(li => li.style.display = '');
      return;
    }}
    const chMatch = d.querySelector('.toc-ch-link').textContent.toLowerCase().includes(term);
    let anySub = false;
    d.querySelectorAll('li').forEach(li => {{
      const m = li.textContent.toLowerCase().includes(term);
      li.style.display = (chMatch || m) ? '' : 'none';
      if (m) anySub = true;
    }});
    d.style.display = (chMatch || anySub) ? '' : 'none';
    if (chMatch || anySub) d.open = true;
  }});
}}
document.querySelectorAll('figure.book-figure img').forEach(img => {{
  img.addEventListener('click', () => {{
    const lb = document.getElementById('lightbox');
    document.getElementById('lightboxImg').src = img.getAttribute('src');
    lb.classList.add('active');
  }});
}});
</script>
</body>
</html>
"""


def write_cloudflare_headers(out_dir: Path) -> None:
    headers = """/*
  X-Content-Type-Options: nosniff
  Referrer-Policy: strict-origin-when-cross-origin

/katex/fonts/*
  Cache-Control: public, max-age=31536000, immutable

/katex/*.css
  Cache-Control: public, max-age=604800

/figures/*.svg
  Cache-Control: public, max-age=86400

/assets/*.svg
  Cache-Control: public, max-age=86400
"""
    (out_dir / "_headers").write_text(headers, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the AOBA ESM Textbook static web site.")
    ap.add_argument("--md", type=Path, default=DEFAULT_MD, help="Input Markdown file path")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output static site directory")
    ap.add_argument("--standalone", type=Path, default=None, help="Optional single-file offline HTML output path")
    args = ap.parse_args()

    md_path: Path = args.md.resolve()
    if not md_path.is_file():
        raise FileNotFoundError(f"Markdown source not found: {md_path}")

    node_bin = find_node_binary()
    katex_dir = find_katex_dir(node_bin)

    md_text = md_path.read_text(encoding="utf-8")
    md_text = re.sub(r"(<details[^>]*>)\n(?!\n)", r"\1\n", md_text)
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
    structured_html, toc_chapters = enhance_html_structure(raw_html)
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
            wrapper = f'<div class="math-display">{khtml}</div>'
            structured_html = structured_html.replace(f"<p>{key}</p>", wrapper)
            structured_html = structured_html.replace(key, wrapper)
        else:
            structured_html = structured_html.replace(key, khtml)

    sidebar_html = build_sidebar_html(toc_chapters)

    if args.standalone is not None:
        out_file = args.standalone.resolve()
        out_file.parent.mkdir(parents=True, exist_ok=True)
        inline_css = f"<style>\n{build_inline_katex_css(katex_dir)}\n</style>"
        icon_svg = REPO_ROOT / "docs" / "assets" / "aoba_icon.svg"
        if icon_svg.is_file():
            b64 = base64.b64encode(icon_svg.read_bytes()).decode("ascii")
            brand_icon = f'<img src="data:image/svg+xml;base64,{b64}" alt="AOBA" class="brand-icon">'
        else:
            brand_icon = ""
        full_html = build_html_document(structured_html, sidebar_html, inline_css, brand_icon)
        n_imgs = audit_html(full_html, structured_html, out_file.parent)
        out_file.write_text(full_html, encoding="utf-8")
        print(f"[textbook] Built standalone HTML: {out_file} ({out_file.stat().st_size / 1024 / 1024:.2f} MB, {n_imgs} vector figures)")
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

    katex_link = '<link rel="stylesheet" href="katex/katex.min.css">'
    brand_icon = '<img src="assets/aoba_icon.svg" alt="AOBA" class="brand-icon">'
    full_html = build_html_document(structured_html, sidebar_html, katex_link, brand_icon)

    index_path = out_dir / "index.html"
    index_path.write_text(full_html, encoding="utf-8")
    n_imgs = audit_html(full_html, structured_html, out_dir)

    total_bytes = 0
    for fpath in out_dir.rglob("*"):
        if fpath.is_file():
            sz = fpath.stat().st_size
            total_bytes += sz
            if sz >= CLOUDFLARE_MAX_FILE_BYTES:
                raise RuntimeError(
                    f"File {fpath} ({sz / 1024 / 1024:.2f} MiB) exceeds Cloudflare Pages 25 MiB limit!"
                )

    print("=== AOBA ESM TEXTBOOK STATIC SITE BUILT & VERIFIED ===")
    print(f"Output directory : {out_dir}")
    print(f"index.html size  : {index_path.stat().st_size / 1024 / 1024:.2f} MiB (limit: 25.00 MiB)")
    print(f"Total site size  : {total_bytes / 1024 / 1024:.2f} MiB across all HTML, vector SVGs, and WOFF2 fonts")
    print(f"Chapters / Secs  : {len(toc_chapters)} chapters, {sum(len(c['subs']) for c in toc_chapters)} subsections, {n_imgs} vector SVGs")


if __name__ == "__main__":
    main()
