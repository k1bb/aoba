/**
 * Cloudflare Pages Function: /api/feedback
 *
 * Hardened endpoint that collects structured reader improvement requests
 * (prose, equations, figures, or AI tutor Q&A gaps) from the AOBA ESM Textbook
 * and files them as structured GitHub Issues for batch author review.
 *
 * Security controls implemented:
 *   1. Strict Same-Origin verification (Origin + Sec-Fetch-Site headers).
 *   2. Strict Content-Type (application/json) & raw payload size cap (64 KiB) before JSON.parse.
 *   3. Dual-layer per-IP rate limiting (isolate memory + Cloudflare Cache API, 5 req / 10 min).
 *   4. Honeypot anti-bot trap + full Cloudflare Turnstile server-side verification when configured.
 *   5. GitHub Markdown injection defenses: @mention zero-width defanging, HTML tag escaping,
 *      Markdown link/image defanging, dynamic multi-backtick code fences, and unicode-escaped
 *      HTML comment JSON blocks (\u003c / \u003e) preventing `-->` breakout.
 *   6. Server-derived canonical page origin & strict `/^[A-Za-z0-9_-]{1,80}$/` section anchor validation.
 *
 * Environment variables (Cloudflare Pages -> Settings -> Environment variables):
 *   - GITHUB_FEEDBACK_TOKEN : Fine-grained GitHub PAT scoped ONLY to GITHUB_FEEDBACK_REPO
 *                             with "Issues: Read and write" (dedicated bot account recommended).
 *   - GITHUB_FEEDBACK_REPO  : Target "owner/repo", defaults to "k1bb/aoba".
 *   - ALLOWED_ORIGIN        : Optional explicit allowed origin (defaults to request URL origin).
 *   - TURNSTILE_SITE_KEY    : Optional Cloudflare Turnstile public site key.
 *   - TURNSTILE_SECRET_KEY  : Optional Cloudflare Turnstile secret key.
 */

const DEFAULT_REPO = "k1bb/aoba";
const REPO_PATTERN = /^[A-Za-z0-9_.-]{1,100}\/[A-Za-z0-9_.-]{1,100}$/;
const SEC_ID_PATTERN = /^[A-Za-z0-9_-]{1,80}$/;

const MAX_RAW_BODY_BYTES = 64 * 1024; // 64 KiB hard cap
const MAX_ITEMS_PER_SUBMISSION = 25;
const MAX_TEXT_LEN = 3000;

const RATE_LIMIT_MAX = 5;
const RATE_LIMIT_WINDOW_MS = 10 * 60 * 1000; // 10 minutes
const isolateRateMap = new Map();

const TYPE_LABELS_JA = {
  prose: "本文記述",
  equation: "数式・記号",
  figure: "図版・プロット",
  chat: "AI質問からの気づき",
  general: "全体・その他",
};

function jsonResponse(payload, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
      ...extraHeaders,
    },
  });
}

function stripControlChars(str) {
  return str.replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, "");
}

function clampRawStr(val, maxLen = MAX_TEXT_LEN) {
  if (typeof val !== "string") return "";
  return stripControlChars(val).trim().slice(0, maxLen);
}

/**
 * Sanitize free-form user prose rendered inside a GitHub Issue Markdown body:
 *   - Escapes `<` and `>` to block raw HTML (`<img>`, `<details>`, `<a>`, comments).
 *   - Inserts U+200B after `@` before identifiers to prevent `@mention` notification spam.
 *   - Breaks Markdown image/link openers `![` and `](` to block tracking pixels & phishing links.
 */
function sanitizeGitHubProse(val, maxLen = MAX_TEXT_LEN) {
  const s = clampRawStr(val, maxLen);
  if (!s) return "";
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/@(?=[A-Za-z0-9_-])/g, "@\u200b")
    .replace(/!\[/g, "!\u200b[")
    .replace(/\]\(/g, "]\u200b(");
}

function sanitizeInlineLabel(val, maxLen = 160) {
  return sanitizeGitHubProse(val, maxLen)
    .replace(/[\r\n]+/g, " ")
    .replace(/[`[\]()]/g, "");
}

function sanitizeSecId(val) {
  const s = clampRawStr(val, 80);
  return SEC_ID_PATTERN.test(s) ? s : "";
}

function sanitizeFigSrc(val) {
  const s = clampRawStr(val, 240).replace(/[\r\n`<>]/g, "");
  return /^[A-Za-z0-9_./-]+$/.test(s) ? s : "";
}

/**
 * Wrap arbitrary untrusted text (such as equations, quotes, or AI chat logs) in a
 * fenced code block whose fence length strictly exceeds any backtick run in `content`.
 */
function wrapDynamicCodeFence(content, lang = "text") {
  const safeContent = clampRawStr(content, MAX_TEXT_LEN).replace(/@(?=[A-Za-z0-9_-])/g, "@\u200b");
  const runs = safeContent.match(/`+/g);
  let maxTicks = 3;
  if (runs) {
    for (const r of runs) {
      if (r.length >= maxTicks) maxTicks = r.length + 1;
    }
  }
  const fence = "`".repeat(Math.max(4, maxTicks));
  return `${fence}${lang}\n${safeContent}\n${fence}`;
}

/**
 * Serialize structured metadata JSON safely for embedding inside `<!-- ... -->`.
 * Escaping `<`, `>`, and `--` via `\u003c`, `\u003e`, and `-\u002d` yields 100% standard
 * JSON while making `-->` HTML comment breakout impossible.
 */
function serializeSafeCommentJson(payload) {
  return JSON.stringify(payload, null, 2)
    .replace(/</g, "\\u003c")
    .replace(/>/g, "\\u003e")
    .replace(/@/g, "\\u0040")
    .replace(/--/g, "-\\u002d");
}

function resolveValidatedRepo(env) {
  const candidate = (env.GITHUB_FEEDBACK_REPO || DEFAULT_REPO).trim();
  return REPO_PATTERN.test(candidate) ? candidate : DEFAULT_REPO;
}

function verifySameOrigin(request, env) {
  const reqOrigin = new URL(request.url).origin;
  const allowedOrigin = (env.ALLOWED_ORIGIN || reqOrigin).trim();

  const secFetchSite = request.headers.get("Sec-Fetch-Site");
  if (secFetchSite && secFetchSite !== "same-origin" && secFetchSite !== "none") {
    return { ok: false, reason: "Cross-site requests are forbidden (Sec-Fetch-Site)." };
  }

  const originHeader = request.headers.get("Origin");
  if (!originHeader || (originHeader !== reqOrigin && originHeader !== allowedOrigin)) {
    return { ok: false, reason: "Origin header mismatch or missing." };
  }
  return { ok: true, canonicalOrigin: reqOrigin };
}

async function checkRateLimit(request) {
  const ip = (request.headers.get("CF-Connecting-IP") || "local-anon").trim();
  const now = Date.now();

  // Layer 1: In-isolate sliding window cleanup & check
  for (const [k, timestamps] of isolateRateMap.entries()) {
    const recent = timestamps.filter((t) => now - t < RATE_LIMIT_WINDOW_MS);
    if (recent.length === 0) isolateRateMap.delete(k);
    else isolateRateMap.set(k, recent);
  }
  const history = isolateRateMap.get(ip) || [];
  if (history.length >= RATE_LIMIT_MAX) {
    const retrySec = Math.max(10, Math.ceil((RATE_LIMIT_WINDOW_MS - (now - history[0])) / 1000));
    return { limited: true, retrySec };
  }

  // Layer 2: Cloudflare Cache API per-IP counter (when available in Workers runtime)
  let cachedCount = history.length;
  const cacheKeyUrl = `https://rate-limit.internal/aoba-feedback/${encodeURIComponent(ip)}`;
  const cacheStorage = typeof caches !== "undefined" && caches.default ? caches.default : null;
  if (cacheStorage) {
    try {
      const hit = await cacheStorage.match(cacheKeyUrl);
      if (hit) {
        const parsed = await hit.json();
        if (parsed && typeof parsed.count === "number" && now - parsed.windowStart < RATE_LIMIT_WINDOW_MS) {
          cachedCount = Math.max(cachedCount, parsed.count);
          if (cachedCount >= RATE_LIMIT_MAX) {
            const retrySec = Math.max(10, Math.ceil((RATE_LIMIT_WINDOW_MS - (now - parsed.windowStart)) / 1000));
            return { limited: true, retrySec };
          }
        }
      }
      const nextCount = cachedCount + 1;
      const ttlSec = Math.ceil(RATE_LIMIT_WINDOW_MS / 1000);
      await cacheStorage.put(
        cacheKeyUrl,
        new Response(JSON.stringify({ count: nextCount, windowStart: history[0] || now }), {
          headers: {
            "Content-Type": "application/json",
            "Cache-Control": `public, max-age=${ttlSec}`,
          },
        })
      );
    } catch {
      // Fall back gracefully to Layer 1 isolate map if Cache API is unavailable in local dev
    }
  }

  history.push(now);
  isolateRateMap.set(ip, history);
  return { limited: false, retrySec: 0 };
}

function buildIssueMarkdown(body, canonicalOrigin) {
  const items = Array.isArray(body.items) ? body.items.slice(0, MAX_ITEMS_PER_SUBMISSION) : [];
  const reporterSafe = sanitizeInlineLabel(body.reporter, 100) || "匿名読者 (Anonymous Reader)";
  const summarySafe = sanitizeGitHubProse(body.summary_note, 1500);
  const createdAt = new Date().toISOString();

  // Derive path strictly from canonical server origin (never trust external host in body.page_url)
  let safeBasePage = canonicalOrigin;
  if (typeof body.page_url === "string") {
    try {
      const parsedPage = new URL(body.page_url);
      if (parsedPage.origin === canonicalOrigin && /^[A-Za-z0-9_./-]*$/.test(parsedPage.pathname)) {
        safeBasePage = `${canonicalOrigin}${parsedPage.pathname}`;
      }
    } catch {
      // keep canonicalOrigin
    }
  }

  const lines = [
    "## 教科書 改善要望レポート（AOBA ESM Textbook Feedback）",
    "",
    `- **投稿者**: ${reporterSafe}`,
    `- **送信日時 (UTC)**: \`${createdAt}\``,
    `- **件数**: ${items.length} 件`,
    `- **閲覧ページ**: ${safeBasePage}`,
  ];

  if (summarySafe) {
    lines.push("", "### 全体メモ", "", summarySafe);
  }

  lines.push("", "### 指摘・改善要望一覧", "");

  const structuredItems = [];

  items.forEach((raw, idx) => {
    const rawObj = raw && typeof raw === "object" ? raw : {};
    const rawType = clampRawStr(rawObj.target_type, 32);
    const targetType = Object.prototype.hasOwnProperty.call(TYPE_LABELS_JA, rawType) ? rawType : "prose";
    const typeJa = TYPE_LABELS_JA[targetType];

    const secId = sanitizeSecId(rawObj.sec_id);
    const secTitle = sanitizeInlineLabel(rawObj.sec_title, 180) || "該当節未指定";
    const targetLabel = sanitizeInlineLabel(rawObj.target_label, 140);
    const quoteRaw = clampRawStr(rawObj.quote, 1500);
    const figSrc = sanitizeFigSrc(rawObj.fig_src);
    const commentSafe = sanitizeGitHubProse(rawObj.comment, 2500) || "（コメントなし）";
    const chatContextRaw = clampRawStr(rawObj.chat_context, 1800);

    const secLink = secId ? `[${secTitle}](${safeBasePage}#${secId})` : secTitle;
    const headTarget = targetLabel ? ` — **${targetLabel}**` : "";

    lines.push(`#### ${idx + 1}. [${typeJa}] ${secLink}${headTarget}`);
    lines.push("");
    lines.push("**要望内容**:");
    lines.push(commentSafe);
    lines.push("");

    if (quoteRaw) {
      lines.push("**対象箇所の引用 / 数式**:");
      lines.push(wrapDynamicCodeFence(quoteRaw, "text"));
      lines.push("");
    }
    if (figSrc) {
      lines.push(`- **対象図ファイル**: \`${figSrc}\``);
      lines.push("");
    }
    if (chatContextRaw) {
      lines.push("**関連するローカル Gemma チャット履歴**:");
      lines.push(wrapDynamicCodeFence(chatContextRaw, "text"));
      lines.push("");
    }

    structuredItems.push({
      index: idx + 1,
      target_type: targetType,
      sec_id: secId,
      sec_title: clampRawStr(rawObj.sec_title, 180) || "該当節未指定",
      target_label: clampRawStr(rawObj.target_label, 140),
      fig_src: figSrc,
      quote: quoteRaw,
      comment: clampRawStr(rawObj.comment, 2500),
      chat_context: chatContextRaw,
    });
  });

  const metaPayload = {
    schema: "aoba_textbook_feedback_v1",
    created_utc: createdAt,
    reporter: clampRawStr(body.reporter, 100) || "匿名読者",
    summary_note: clampRawStr(body.summary_note, 1500),
    items: structuredItems,
  };
  lines.push(
    "<!-- AOBA_TEXTBOOK_FEEDBACK_JSON_START",
    serializeSafeCommentJson(metaPayload),
    "AOBA_TEXTBOOK_FEEDBACK_JSON_END -->"
  );

  return { markdown: lines.join("\n"), structuredItems };
}

function buildIssueTitle(items, summaryRaw) {
  const cleanTitlePart = (s, n) =>
    clampRawStr(s, 200)
      .replace(/@(?=[A-Za-z0-9_-])/g, "@\u200b")
      .replace(/\s+/g, " ")
      .slice(0, n);

  if (items.length === 1) {
    const it = items[0];
    const loc = cleanTitlePart(it.target_label || it.sec_title || "全体", 40);
    const snippet = cleanTitlePart(it.comment || summaryRaw || "改善要望", 46);
    return `[Textbook Feedback] ${loc}: ${snippet}`;
  }
  const chapters = new Set();
  for (const it of items) {
    const m = /^sec-(\d+)/.exec(it.sec_id || "");
    if (m) chapters.add(`第${m[1]}章`);
  }
  const chStr = chapters.size > 0 ? Array.from(chapters).slice(0, 4).join("・") : "複数箇所";
  const snippet = cleanTitlePart(summaryRaw || items[0]?.comment || "改善要望まとめ", 38);
  return `[Textbook Feedback] ${chStr} ほか計${items.length}件: ${snippet}`;
}

function inferLabels(items) {
  const labels = new Set(["textbook-feedback"]);
  for (const it of items) {
    if (it.target_type === "figure") labels.add("textbook-figure");
    if (it.target_type === "equation") labels.add("textbook-equation");
  }
  return Array.from(labels);
}

export async function onRequestGet(context) {
  const { env } = context;
  const repo = resolveValidatedRepo(env);
  const configured = Boolean(env.GITHUB_FEEDBACK_TOKEN && env.GITHUB_FEEDBACK_TOKEN.trim());
  const turnstileRequired = Boolean(env.TURNSTILE_SECRET_KEY && env.TURNSTILE_SITE_KEY);
  return jsonResponse({
    ok: true,
    configured,
    repo,
    turnstile_site_key: turnstileRequired ? String(env.TURNSTILE_SITE_KEY).trim() : null,
  });
}

export async function onRequestPost(context) {
  const { request, env } = context;
  const repo = resolveValidatedRepo(env);
  const token = (env.GITHUB_FEEDBACK_TOKEN || "").trim();

  // 1. Enforce Same-Origin protection against cross-site abuse
  const originCheck = verifySameOrigin(request, env);
  if (!originCheck.ok) {
    return jsonResponse({ ok: false, error: originCheck.reason }, 403);
  }

  // 2. Enforce strict JSON Content-Type
  const contentType = (request.headers.get("Content-Type") || "").toLowerCase();
  if (!contentType.startsWith("application/json")) {
    return jsonResponse({ ok: false, error: "Content-Type must be application/json." }, 415);
  }

  // 3. Enforce payload byte-size cap before reading/parsing JSON
  const declaredLen = Number(request.headers.get("Content-Length") || "0");
  if (declaredLen > MAX_RAW_BODY_BYTES) {
    return jsonResponse({ ok: false, error: "Payload exceeds 64 KiB limit." }, 413);
  }

  if (!token) {
    return jsonResponse(
      {
        ok: false,
        fallback_to_url: true,
        repo,
        error: "GITHUB_FEEDBACK_TOKEN is not configured; use pre-filled GitHub Issue URL fallback.",
      },
      503
    );
  }

  let rawText;
  try {
    rawText = await request.text();
  } catch {
    return jsonResponse({ ok: false, error: "Failed to read request payload." }, 400);
  }
  if (new TextEncoder().encode(rawText).byteLength > MAX_RAW_BODY_BYTES) {
    return jsonResponse({ ok: false, error: "Payload exceeds 64 KiB limit." }, 413);
  }

  let body;
  try {
    body = JSON.parse(rawText);
  } catch {
    return jsonResponse({ ok: false, error: "Invalid JSON request body." }, 400);
  }
  if (!body || typeof body !== "object") {
    return jsonResponse({ ok: false, error: "JSON body must be an object." }, 400);
  }

  // 4. Honeypot anti-bot field
  if (body.website_hp) {
    return jsonResponse({ ok: true, ignored: true });
  }

  const rawItems = Array.isArray(body.items) ? body.items : [];
  if (rawItems.length === 0) {
    return jsonResponse({ ok: false, error: "改善要望が1件も含まれていません。" }, 400);
  }
  if (rawItems.length > MAX_ITEMS_PER_SUBMISSION) {
    return jsonResponse(
      { ok: false, error: `一度に送信できる要望は最大 ${MAX_ITEMS_PER_SUBMISSION} 件までです。` },
      400
    );
  }

  // 5. Per-IP Rate Limiting
  const rl = await checkRateLimit(request);
  if (rl.limited) {
    return jsonResponse(
      {
        ok: false,
        fallback_to_url: true,
        repo,
        error: `短時間の連続送信が制限されています（${rl.retrySec} 秒後に再試行するか、GitHub Issue 画面から送信してください）。`,
      },
      429,
      { "Retry-After": String(rl.retrySec) }
    );
  }

  // 6. Cloudflare Turnstile server-side verification (when configured)
  if (env.TURNSTILE_SECRET_KEY) {
    const cfToken = clampRawStr(body.turnstile_token, 2048);
    if (!cfToken) {
      return jsonResponse({ ok: false, error: "Turnstile ボット検証を完了してください。" }, 403);
    }
    const verifyForm = new URLSearchParams();
    verifyForm.set("secret", String(env.TURNSTILE_SECRET_KEY).trim());
    verifyForm.set("response", cfToken);
    const ip = request.headers.get("CF-Connecting-IP");
    if (ip) verifyForm.set("remoteip", ip);

    const tsResp = await fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", {
      method: "POST",
      body: verifyForm,
    });
    const tsData = await tsResp.json();
    if (!tsData.success) {
      return jsonResponse({ ok: false, error: "Turnstile 検証に失敗しました。再試行してください。" }, 403);
    }
  }

  const { markdown, structuredItems } = buildIssueMarkdown(body, originCheck.canonicalOrigin);
  const title = buildIssueTitle(structuredItems, body.summary_note);
  const labels = inferLabels(structuredItems);

  const ghHeaders = {
    Authorization: `Bearer ${token}`,
    Accept: "application/vnd.github+json",
    "Content-Type": "application/json",
    "User-Agent": "AOBA-ESM-Textbook-Feedback-Worker/1.2",
    "X-GitHub-Api-Version": "2022-11-28",
  };

  let ghResp = await fetch(`https://api.github.com/repos/${repo}/issues`, {
    method: "POST",
    headers: ghHeaders,
    body: JSON.stringify({ title, body: markdown, labels }),
  });

  if (ghResp.status === 422) {
    ghResp = await fetch(`https://api.github.com/repos/${repo}/issues`, {
      method: "POST",
      headers: ghHeaders,
      body: JSON.stringify({ title, body: markdown }),
    });
  }

  if (!ghResp.ok) {
    return jsonResponse(
      {
        ok: false,
        fallback_to_url: true,
        repo,
        error: `GitHub API returned status ${ghResp.status}.`,
      },
      502
    );
  }

  const created = await ghResp.json();
  const safeIssueUrl =
    typeof created.html_url === "string" && created.html_url.startsWith(`https://github.com/${repo}/issues/`)
      ? created.html_url
      : `https://github.com/${repo}/issues`;

  return jsonResponse({
    ok: true,
    issue_number: Number(created.number) || 0,
    issue_url: safeIssueUrl,
    repo,
  });
}
