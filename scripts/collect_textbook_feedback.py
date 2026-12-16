#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate open AOBA ESM Textbook feedback issues from GitHub (or exported JSON)
into a sanitized, chapter-ordered revision digest.

Security hardening:
  - Validates GitHub repository format and restricts issue links strictly to https://github.com/...
  - Strips ASCII control characters, neutralizes @mentions, escapes raw HTML (<, >),
    and wraps inline code excerpts with dynamic-length backtick delimiters so embedded
    backticks or malicious payloads cannot corrupt the generated Markdown report.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

DEFAULT_REPO = "k1bb/aoba"
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
SEC_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
SAFE_GH_ISSUE_URL_RE = re.compile(r"^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/issues/\d+$")
JSON_BLOCK_RE = re.compile(
    r"<!--\s*AOBA_TEXTBOOK_FEEDBACK_JSON_START\s*([\s\S]*?)\s*AOBA_TEXTBOOK_FEEDBACK_JSON_END\s*-->"
)
CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_prose(val: object, max_len: int = 2000) -> str:
    if not isinstance(val, str):
        return ""
    s = CTRL_CHARS_RE.sub("", val).strip()[:max_len]
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"@(?=[A-Za-z0-9_-])", "@\u200b", s)
    s = s.replace("![", "!\u200b[").replace("](", "]\u200b(")
    return s


def wrap_inline_code(val: object, max_len: int = 220) -> str:
    if not isinstance(val, str):
        return "``"
    s = CTRL_CHARS_RE.sub("", val).replace("\r", " ").replace("\n", " ").strip()[:max_len]
    s = re.sub(r"@(?=[A-Za-z0-9_-])", "@\u200b", s)
    runs = re.findall(r"`+", s)
    ticks = "`" * (max((len(r) for r in runs), default=0) + 1)
    if s.startswith("`") or s.endswith("`"):
        return f"{ticks} {s} {ticks}"
    return f"{ticks}{s}{ticks}"


def sanitize_issue_url(url: object) -> str:
    if isinstance(url, str) and SAFE_GH_ISSUE_URL_RE.match(url.strip()):
        return url.strip()
    return ""


def fetch_issues_via_gh_cli(repo: str, state: str, limit: int) -> list[dict] | None:
    gh = shutil.which("gh")
    if not gh:
        return None
    proc = subprocess.run(
        [
            gh,
            "issue",
            "list",
            "--repo",
            repo,
            "--state",
            state,
            "--search",
            '"[Textbook Feedback]" OR label:textbook-feedback',
            "--limit",
            str(limit),
            "--json",
            "number,title,body,url,createdAt,labels,author",
        ],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        return None
    raw = json.loads(proc.stdout)
    normalized = []
    for it in raw:
        normalized.append(
            {
                "number": int(it.get("number") or 0),
                "title": str(it.get("title") or ""),
                "body": str(it.get("body") or ""),
                "html_url": sanitize_issue_url(it.get("url")),
                "created_at": str(it.get("createdAt") or ""),
                "user": str((it.get("author") or {}).get("login") or "unknown"),
                "labels": [str(lb.get("name", "")) for lb in (it.get("labels") or [])],
            }
        )
    return normalized


def fetch_issues_via_rest(repo: str, state: str, limit: int) -> list[dict]:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_FEEDBACK_TOKEN")
    params = urllib.parse.urlencode({"state": state, "per_page": min(limit, 100)})
    url = f"https://api.github.com/repos/{repo}/issues?{params}"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "AOBA-Textbook-Feedback-Collector/1.2",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    matched = []
    for it in data:
        if "pull_request" in it:
            continue
        lbls = [str(lb.get("name", "")) for lb in (it.get("labels") or [])]
        title = str(it.get("title") or "")
        if "textbook-feedback" in lbls or "[Textbook Feedback]" in title:
            matched.append(
                {
                    "number": int(it.get("number") or 0),
                    "title": title,
                    "body": str(it.get("body") or ""),
                    "html_url": sanitize_issue_url(it.get("html_url")),
                    "created_at": str(it.get("created_at") or ""),
                    "user": str((it.get("user") or {}).get("login") or "unknown"),
                    "labels": lbls,
                }
            )
    return matched[:limit]


def load_issues_from_json_file(json_path: Path) -> list[dict]:
    raw_loaded = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(raw_loaded, dict) and "items" in raw_loaded:
        safe_json = json.dumps(raw_loaded, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
        body_wrapped = f"<!-- AOBA_TEXTBOOK_FEEDBACK_JSON_START\n{safe_json}\nAOBA_TEXTBOOK_FEEDBACK_JSON_END -->"
        return [
            {
                "number": 0,
                "title": str(raw_loaded.get("summary_note") or raw_loaded.get("summary_title") or "Local Exported Cart"),
                "body": body_wrapped,
                "html_url": "",
                "created_at": str(raw_loaded.get("exported_utc") or raw_loaded.get("created_utc") or ""),
                "user": str(raw_loaded.get("reporter") or "local"),
                "labels": ["textbook-feedback"],
            }
        ]
    issues = []
    if isinstance(raw_loaded, list):
        for it in raw_loaded:
            if not isinstance(it, dict):
                continue
            usr = it.get("user")
            if isinstance(usr, dict):
                usr = usr.get("login") or "unknown"
            issues.append(
                {
                    "number": int(it.get("number") or 0),
                    "title": str(it.get("title") or ""),
                    "body": str(it.get("body") or ""),
                    "html_url": sanitize_issue_url(it.get("html_url") or it.get("url")),
                    "created_at": str(it.get("created_at") or it.get("createdAt") or ""),
                    "user": str(usr or "unknown"),
                    "labels": [
                        str(lb.get("name", "")) if isinstance(lb, dict) else str(lb)
                        for lb in (it.get("labels") or [])
                    ],
                }
            )
    return issues


def chapter_sort_key(sec_id: str) -> tuple[int, int, str]:
    m = re.match(r"^sec-(\d+)(?:-(\d+))?", sec_id or "")
    if not m:
        return (999, 999, sec_id or "")
    return (int(m.group(1)), int(m.group(2) or 0), sec_id)


def extract_feedback_items(issues: list[dict]) -> list[dict]:
    items = []
    for iss in issues:
        body = iss["body"]
        m = JSON_BLOCK_RE.search(body)
        if m:
            try:
                payload = json.loads(m.group(1))
                for sub in payload.get("items", []):
                    if not isinstance(sub, dict):
                        continue
                    raw_sec_id = str(sub.get("sec_id") or "").strip()
                    sec_id = raw_sec_id if SEC_ID_RE.match(raw_sec_id) else ""
                    items.append(
                        {
                            "issue_number": int(iss.get("number") or 0),
                            "issue_url": sanitize_issue_url(iss.get("html_url")),
                            "created_at": clean_prose(payload.get("created_utc") or iss.get("created_at"), 64),
                            "reporter": clean_prose(payload.get("reporter") or iss.get("user"), 100),
                            "sec_id": sec_id,
                            "sec_title": clean_prose(sub.get("sec_title") or "該当節未指定", 180).replace("\n", " "),
                            "target_type": clean_prose(sub.get("target_type") or "prose", 32).replace("\n", ""),
                            "target_label": clean_prose(sub.get("target_label") or "", 140).replace("\n", " "),
                            "fig_src": str(sub.get("fig_src") or "").strip(),
                            "quote": str(sub.get("quote") or "").strip(),
                            "comment": clean_prose(sub.get("comment") or "", 2500),
                            "chat_context": str(sub.get("chat_context") or "").strip(),
                        }
                    )
                continue
            except json.JSONDecodeError:
                pass

        items.append(
            {
                "issue_number": int(iss.get("number") or 0),
                "issue_url": sanitize_issue_url(iss.get("html_url")),
                "created_at": clean_prose(iss.get("created_at"), 64),
                "reporter": clean_prose(iss.get("user"), 100),
                "sec_id": "",
                "sec_title": clean_prose(iss.get("title"), 180).replace("\n", " "),
                "target_type": "general",
                "target_label": "",
                "fig_src": "",
                "quote": "",
                "comment": clean_prose(body, 2500),
                "chat_context": "",
            }
        )
    return items


def format_digest_markdown(repo: str, issues: list[dict], items: list[dict]) -> str:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        key = it["sec_id"] or "unscoped"
        grouped[key].append(it)

    lines = [
        f"# AOBA 教科書 改善要望集約レポート (`{repo}`)",
        "",
        f"- **未対応 Issue 数**: {len(issues)} 件",
        f"- **個別指摘アイテム総数**: {len(items)} 件",
        "",
    ]
    if not items:
        lines.append("現在、未対応の教科書改善要望 Issue はありません。")
        return "\n".join(lines) + "\n"

    for sec_id in sorted(grouped.keys(), key=chapter_sort_key):
        bucket = grouped[sec_id]
        sec_title = bucket[0]["sec_title"]
        heading = f"## {sec_title}" + (f" (`#{sec_id}`)" if sec_id != "unscoped" else "")
        lines.append(heading)
        lines.append("")
        for it in bucket:
            badge = f"[{it['target_type']}]"
            tgt = f" **{it['target_label']}**" if it["target_label"] else ""
            if it["issue_url"] and it["issue_number"] > 0:
                iss_ref = f"Issue [#{it['issue_number']}]({it['issue_url']})"
            elif it["issue_number"] > 0:
                iss_ref = f"Issue #{it['issue_number']}"
            else:
                iss_ref = "ローカルJSON取込"
            lines.append(f"- **{iss_ref}** {badge}{tgt} （投稿: {it['reporter'] or '匿名'}）")
            comment_single = re.sub(r"\s+", " ", it["comment"]).strip()
            lines.append(f"  - **要望**: {comment_single}")
            if it["fig_src"]:
                lines.append(f"  - **図ファイル**: {wrap_inline_code(it['fig_src'], 240)}")
            if it["quote"]:
                lines.append(f"  - **対象引用**: {wrap_inline_code(it['quote'], 180)}")
        lines.append("")

    return "\n".join(lines) + "\n"


def close_collected_issues(repo: str, issues: list[dict], comment: str) -> int:
    gh = shutil.which("gh")
    closed = 0
    for iss in issues:
        num = int(iss.get("number") or 0)
        if num <= 0:
            continue
        if gh:
            cmd = [gh, "issue", "close", str(num), "--repo", repo]
            if comment:
                cmd.extend(["--comment", comment])
            res = subprocess.run(cmd, text=True, capture_output=True)
            if res.returncode == 0:
                closed += 1
            else:
                print(f"[feedback] Warning: failed to close issue #{num}: {res.stderr.strip()}")
    return closed


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect and group AOBA ESM Textbook feedback issues from GitHub.")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/repo (default: k1bb/aoba)")
    ap.add_argument("--state", default="open", choices=("open", "closed", "all"), help="Issue state filter")
    ap.add_argument("--limit", type=int, default=100, help="Maximum number of issues to fetch")
    ap.add_argument("--from-json", type=Path, default=None, help="Load issues or exported feedback cart from JSON")
    ap.add_argument("--out", type=Path, default=None, help="Optional output Markdown file path")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional structured JSON output path")
    ap.add_argument(
        "--close-issues",
        action="store_true",
        help="Automatically close collected GitHub feedback issues via gh CLI after writing digest",
    )
    ap.add_argument(
        "--close-comment",
        default="教科書の改訂用ダイジェストへ取り込み完了したためクローズします。フィードバックをありがとうございました。",
        help="Comment posted when closing collected issues with --close-issues",
    )
    args = ap.parse_args()

    if not REPO_RE.match(args.repo):
        raise ValueError(f"Invalid GitHub owner/repo format: {args.repo!r}")

    if args.from_json is not None:
        issues = load_issues_from_json_file(args.from_json)
    else:
        issues = fetch_issues_via_gh_cli(args.repo, args.state, args.limit)
        if issues is None:
            issues = fetch_issues_via_rest(args.repo, args.state, args.limit)

    items = extract_feedback_items(issues)
    digest = format_digest_markdown(args.repo, issues, items)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({"repo": args.repo, "issues": issues, "items": items}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(digest, encoding="utf-8")
        print(f"[feedback] Wrote digest ({len(items)} items from {len(issues)} issues) -> {args.out}")
    else:
        print(digest)

    if args.close_issues and args.from_json is None and issues:
        n_closed = close_collected_issues(args.repo, issues, args.close_comment)
        print(f"[feedback] Closed {n_closed}/{len(issues)} collected GitHub issues on {args.repo}.")


if __name__ == "__main__":
    main()
