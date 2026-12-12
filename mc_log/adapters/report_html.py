from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from pathlib import Path

SECTION_TITLES = ("核心问题", "关键证据", "解决步骤", "补充确认")

PRIVACY_TAG_RE = re.compile(r"<(IP|LAN_IP|PATH|USER|UUID|HOST|EMAIL|TOKEN)>", re.I)

INLINE_MARKDOWN_RE = re.compile(
    r"(`[^`\n]+`)"
    r"|(\*\*[^*\n]+?\*\*)"
    r"|(<(?:IP|LAN_IP|PATH|USER|UUID|HOST|EMAIL|TOKEN)>)"
    r"|(https?://[^\s<>()\"'，。；、）\]】]+)",
    re.I,
)

# Conservative technical token matcher for plain prose segments (outside explicit markdown spans).
TECH_TOKEN_RE = re.compile(
    r"(?P<exc>\b(?:[a-z_][a-z0-9_]*\.){1,6}[A-Z][A-Za-z0-9_]*(?:Exception|Error)\b"
    r"|\b[A-Z][A-Za-z0-9_]*(?:Exception|Error)\b)"
    r"|(?P<frame>\b[A-Z][A-Za-z0-9_]*\.[a-z_][A-Za-z0-9_]*\([A-Za-z0-9_.-]+\.(?:java|kt):\d+\))"
    r"|(?P<res>\b[a-z][a-z0-9_.-]{1,32}:[a-z0-9_./-]{2,64}\b)"
    r"|(?P<kv>\b[a-z][A-Za-z0-9_.-]{2,40}\s*=\s*(?:true|false|-?\d+(?:\.\d+)?)\b)"
    r"|(?P<file>(?<![A-Za-z0-9_.-])[A-Za-z0-9_.-]+\.(?:java|kt|toml|json5?|ya?ml|cfg|conf|ini|properties|jar|log|txt|zip|gz)(?::\d+)?(?![A-Za-z0-9_.-]))"
    r"|(?P<call>\b[A-Z][A-Za-z0-9_]*\.[a-z_][A-Za-z0-9_]*(?:\(\))?|\b[a-z][a-zA-Z0-9_]*\(\))"
    r"|(?P<arrow>\s*(?:→|->)\s*)"
)

STEP_BRACKET_META_RE = re.compile(
    r"\s*[\[【]\s*(依据|参考依据|可逆|可逆性|风险|风险等级|端|适用端|生效端)\s*[:：]\s*([^\]】]+?)\s*[\]】]"
)

STEP_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[;；。\s]+|^)(依据|参考依据|可逆|可逆性|风险|风险等级|端|适用端|生效端)\s*[:：]\s*"
)

EVIDENCE_PREFIX_RE = re.compile(r"^(E\d+)\s*[:：]\s*(.+)$", re.I)

STEP_PREFIX_RE = re.compile(r"^(?:(\d+)\s*[.、)）]\s*|[-*•]\s*)(.+)$")

BULLET_PREFIX_RE = re.compile(r"^(?:[-*•]\s+|\d+[.、)）]\s+)(.+)$")

NO_EXTRA_INFO_RE = re.compile(r"^(?:无|暂无|无需补充|不需要补充|无补充|none|n/a)[。.\s]*$", re.I)

UNCERTAIN_WORD_RE = re.compile(r"\bUNCERTAIN\b", re.I)
UNCERTAIN_LEAD_RE = re.compile(r"^(?:[\[【(（]?\s*UNCERTAIN\s*[\]】)）]?\s*[:：\-—]?\s*)", re.I)


@dataclass
class EvidenceItem:
    tag: str
    body: str


@dataclass
class StepItem:
    number: str
    action: str
    evidence: str = ""
    reversible: str = ""
    risk: str = ""
    side: str = ""


@dataclass
class ParsedDiagnosticReport:
    is_structured: bool = False
    is_uncertain: bool = False
    core_issue: list[str] = field(default_factory=list)
    evidence: list[EvidenceItem] = field(default_factory=list)
    steps: list[StepItem] = field(default_factory=list)
    confirmations: list[str] = field(default_factory=list)
    no_confirmation_needed: bool = False
    network_notice: str = ""
    raw_text: str = ""


def _clean_source_name(source_name: str) -> str:
    raw = str(source_name or "").strip()
    if not raw:
        return ""
    cleaned = raw.replace("\\", "/").split("/")[-1].strip()
    if len(cleaned) > 44:
        stem = Path(cleaned).stem
        suffix = Path(cleaned).suffix
        keep = max(12, 41 - len(suffix))
        cleaned = f"{stem[:keep]}…{suffix}"
    return cleaned


def _format_elapsed(elapsed: float | None) -> str:
    if elapsed is None:
        return ""
    try:
        value = float(elapsed)
    except (TypeError, ValueError):
        return ""
    if value < 0:
        return ""
    if value < 60:
        return f"{value:.1f}s"
    mins = int(value // 60)
    secs = value - mins * 60
    return f"{mins}m {secs:.0f}s"


def _match_section_heading(line: str) -> tuple[str, str] | None:
    stripped = str(line or "").strip()
    if not stripped:
        return None
    stripped = re.sub(r"^\s{0,3}#{1,6}\s*", "", stripped)
    stripped = stripped.replace("**", "").strip("`_ \t")
    pattern = "|".join(re.escape(title) for title in SECTION_TITLES)
    match = re.match(rf"^({pattern})\s*(?:[:：]\s*(.*))?$", stripped)
    if not match:
        return None
    return match.group(1), (match.group(2) or "").strip()


def _normalize_meta_key(raw_key: str) -> str:
    key = raw_key.strip()
    if key in ("依据", "参考依据"):
        return "evidence"
    if key in ("可逆", "可逆性"):
        return "reversible"
    if key in ("风险", "风险等级"):
        return "risk"
    if key in ("端", "适用端", "生效端"):
        return "side"
    return ""


def _parse_step_line(raw_line: str, fallback_index: int) -> StepItem:
    stripped = raw_line.strip()
    number = str(fallback_index)
    body = stripped
    match = STEP_PREFIX_RE.match(stripped)
    if match:
        if match.group(1):
            number = match.group(1)
        body = match.group(2).strip()

    meta: dict[str, str] = {
        "evidence": "",
        "reversible": "",
        "risk": "",
        "side": "",
    }

    # 1. Extract bracketed metadata blocks such as [风险：低] [端：Both] 【依据：E1】
    def _consume_bracket(m: re.Match[str]) -> str:
        norm = _normalize_meta_key(m.group(1))
        val = m.group(2).strip().rstrip("；;。，,")
        if norm and val and not meta[norm]:
            meta[norm] = val
            return ""
        return m.group(0)

    body = STEP_BRACKET_META_RE.sub(_consume_bracket, body).strip()

    # 2. Extract trailing/semicolon-separated clauses: ；依据：E3；可逆：...；风险：低；端：Client
    clause_matches = list(STEP_CLAUSE_SPLIT_RE.finditer(body))
    if clause_matches:
        action_end = clause_matches[0].start()
        action_text = body[:action_end].strip().rstrip("；;，,")
        extracted_any = False
        unparsed_tail: list[str] = []
        for idx, cm in enumerate(clause_matches):
            norm = _normalize_meta_key(cm.group(1))
            val_start = cm.end()
            val_end = clause_matches[idx + 1].start() if idx + 1 < len(clause_matches) else len(body)
            val = body[val_start:val_end].strip().strip("；;，,。.")
            if norm and val and not meta[norm]:
                meta[norm] = val
                extracted_any = True
            else:
                unparsed_tail.append(body[cm.start() : val_end].strip())
        if extracted_any and action_text:
            body = action_text
            if unparsed_tail:
                body = f"{body} {' '.join(unparsed_tail)}".strip()

    body = body.strip().rstrip("；;")
    return StepItem(
        number=number,
        action=body or stripped,
        evidence=meta["evidence"],
        reversible=meta["reversible"],
        risk=meta["risk"],
        side=meta["side"],
    )


def _parse_evidence_line(raw_line: str) -> EvidenceItem:
    stripped = raw_line.strip()
    bullet_match = BULLET_PREFIX_RE.match(stripped)
    if bullet_match:
        stripped = bullet_match.group(1).strip()
    ev_match = EVIDENCE_PREFIX_RE.match(stripped)
    if ev_match:
        return EvidenceItem(tag=ev_match.group(1).upper(), body=ev_match.group(2).strip())
    return EvidenceItem(tag="", body=stripped)


def parse_diagnostic_report(text: str) -> ParsedDiagnosticReport:
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if "\\n" in raw and "\n" not in raw:
        raw = raw.replace("\\n", "\n")

    report = ParsedDiagnosticReport(raw_text=raw)
    if not raw:
        return report

    lines = raw.split("\n")
    sections: dict[str, list[str]] = {title: [] for title in SECTION_TITLES}
    current: str | None = None
    matched_titles: set[str] = set()
    network_notice = ""
    pre_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if "网络搜索" in stripped and "仅供参考" in stripped:
            network_notice = stripped
            continue
        heading = _match_section_heading(line)
        if heading:
            current, inline = heading
            matched_titles.add(current)
            if inline:
                sections[current].append(inline)
            continue
        if current is None:
            if stripped:
                pre_lines.append(stripped)
        else:
            if stripped:
                sections[current].append(stripped)

    # Structured mode activates if 核心问题 is matched or at least 2 known sections exist.
    is_structured = ("核心问题" in matched_titles) or (len(matched_titles) >= 2)
    report.network_notice = network_notice
    if not is_structured:
        report.is_structured = False
        report.is_uncertain = bool(UNCERTAIN_WORD_RE.search(raw))
        return report

    report.is_structured = True

    # Core issue
    core_lines = list(sections["核心问题"])
    if not core_lines and pre_lines:
        core_lines = pre_lines
    cleaned_core: list[str] = []
    for cl in core_lines:
        if UNCERTAIN_WORD_RE.search(cl):
            report.is_uncertain = True
        stripped_lead = UNCERTAIN_LEAD_RE.sub("", cl).strip()
        cleaned_core.append(stripped_lead or cl)
    report.core_issue = cleaned_core

    if UNCERTAIN_WORD_RE.search(raw):
        report.is_uncertain = True

    # Evidence items
    for line in sections["关键证据"]:
        item = _parse_evidence_line(line)
        if item.body:
            report.evidence.append(item)

    # Resolution steps
    for idx, line in enumerate(sections["解决步骤"], start=1):
        step = _parse_step_line(line, fallback_index=idx)
        if step.action:
            report.steps.append(step)

    # Confirmations
    conf_items: list[str] = []
    for line in sections["补充确认"]:
        stripped = line.strip()
        m = BULLET_PREFIX_RE.match(stripped)
        item_text = m.group(1).strip() if m else stripped
        if item_text:
            conf_items.append(item_text)
    if len(conf_items) == 1 and NO_EXTRA_INFO_RE.match(conf_items[0]):
        report.no_confirmation_needed = True
        report.confirmations = []
    else:
        report.confirmations = conf_items

    return report


def _token_html(token: str, variant: str) -> str:
    nowrap = " tok-nowrap" if len(token) <= 34 else ""
    return f'<code class="tok tok-{variant}{nowrap}">{html.escape(token)}</code>'


def _highlight_plain_segment(segment: str) -> str:
    """Escape plain prose and apply subtle technical-token styling."""
    if not segment:
        return ""
    out: list[str] = []
    last = 0
    for match in TECH_TOKEN_RE.finditer(segment):
        start, end = match.span()
        if start > last:
            out.append(html.escape(segment[last:start]))
        token = match.group(0)
        if match.group("exc"):
            out.append(_token_html(token, "exc"))
        elif match.group("frame"):
            out.append(_token_html(token, "code"))
        elif match.group("res"):
            out.append(_token_html(token, "res"))
        elif match.group("kv"):
            out.append(_token_html(token, "code"))
        elif match.group("file"):
            out.append(_token_html(token, "file"))
        elif match.group("call"):
            out.append(_token_html(token, "code"))
        elif match.group("arrow"):
            out.append('<span class="tok-arrow">→</span>')
        else:
            out.append(html.escape(token))
        last = end
    if last < len(segment):
        out.append(html.escape(segment[last:]))
    return "".join(out)


def _classify_inline_code_variant(inner: str) -> str:
    stripped = inner.strip()
    if re.fullmatch(r"(?:[a-z_][a-z0-9_]*\.){0,6}[A-Z][A-Za-z0-9_]*(?:Exception|Error)", stripped):
        return "exc"
    if re.fullmatch(r"[a-z][a-z0-9_.-]{1,32}:[a-z0-9_./-]{2,64}", stripped):
        return "res"
    return "code"


def render_inline_rich(text: str, highlight_tech: bool = True) -> str:
    """Render inline markdown (`code`, **bold**, privacy tags, URLs) safely to HTML."""
    if not text:
        return ""
    out: list[str] = []
    last = 0
    for match in INLINE_MARKDOWN_RE.finditer(text):
        start, end = match.span()
        if start > last:
            plain = text[last:start]
            out.append(_highlight_plain_segment(plain) if highlight_tech else html.escape(plain))

        code_span, bold_span, privacy_tag, url_span = match.groups()
        if code_span:
            inner = code_span[1:-1]
            variant = _classify_inline_code_variant(inner) if highlight_tech else "code"
            out.append(_token_html(inner, variant))
        elif bold_span:
            inner = bold_span[2:-2]
            inner_html = _highlight_plain_segment(inner) if highlight_tech else html.escape(inner)
            out.append(f"<strong>{inner_html}</strong>")
        elif privacy_tag:
            out.append(f'<span class="tok tok-privacy">{html.escape(privacy_tag.upper())}</span>')
        elif url_span:
            out.append(f'<span class="tok-url">{html.escape(url_span)}</span>')
        last = end

    if last < len(text):
        tail = text[last:]
        out.append(_highlight_plain_segment(tail) if highlight_tech else html.escape(tail))
    return "".join(out)


def _classify_risk(raw_risk: str) -> tuple[str, str]:
    val = raw_risk.strip()
    lower = val.lower()
    if any(k in val for k in ("高", "严重")) or lower in ("high", "critical"):
        return "risk-high", f"风险：{val}" if len(val) <= 2 else val
    if any(k in val for k in ("中", "中等")) or lower in ("medium", "mid", "moderate"):
        return "risk-mid", f"风险：{val}" if len(val) <= 2 else val
    if any(k in val for k in ("低", "无")) or lower in ("low", "safe"):
        return "risk-low", f"风险：{val}" if len(val) <= 2 else val
    return "risk-neutral", f"风险：{val}"


def _classify_side(raw_side: str) -> tuple[str, str]:
    val = raw_side.strip()
    lower = val.lower()
    if "both" in lower or "双端" in val or ("client" in lower and "server" in lower):
        return "side-both", "双端 · Both"
    if "client" in lower or "客户端" in val:
        return "side-client", "客户端 · Client"
    if "server" in lower or "服务端" in val:
        return "side-server", "服务端 · Server"
    return "side-both", f"端：{val}"


# Inline crisp Lucide-style SVGs (no external font or icon pack dependency)
ICON_CORE_ERROR = (
    '<svg class="sec-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/>'
    '<line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
)

ICON_CORE_WARN = (
    '<svg class="sec-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
    '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
)

ICON_EVIDENCE = (
    '<svg class="sec-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>'
)

ICON_STEPS = (
    '<svg class="sec-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg>'
)

ICON_CONFIRM = (
    '<svg class="sec-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M9 11l3 3L22 4"/><path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"/></svg>'
)

ICON_CHECK_MINI = (
    '<svg class="mini-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">'
    '<polyline points="20 6 9 17 4 12"/></svg>'
)

ICON_REVERT_MINI = (
    '<svg class="mini-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
    '<polyline points="9 14 4 9 9 4"/><path d="M20 20v-7a4 4 0 0 0-4-4H4"/></svg>'
)

ICON_GLOBE_MINI = (
    '<svg class="notice-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/>'
    '<path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>'
)

ICON_DOC = (
    '<svg class="sec-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
    '<polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/>'
    '<line x1="16" y1="17" x2="8" y2="17"/></svg>'
)


def _render_fallback_markdown_html(raw_text: str) -> str:
    """Zero-dependency safe Markdown renderer for unstructured/notice outputs."""
    if not raw_text:
        return '<div class="section-card md-body"><p class="empty-msg">未接收到可渲染的分析内容。</p></div>'

    lines = raw_text.split("\n")
    blocks: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            lang_badge = f'<div class="code-lang">{html.escape(lang)}</div>' if lang else ""
            code_body = html.escape("\n".join(code_lines))
            blocks.append(f'<div class="code-block">{lang_badge}<pre><code>{code_body}</code></pre></div>')
            continue

        # Horizontal rule
        if re.match(r"^(?:[-*_]\s*){3,}$", stripped):
            blocks.append('<hr class="md-hr"/>')
            i += 1
            continue

        # Headings
        h_match = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if h_match:
            level = min(len(h_match.group(1)), 4)
            heading_html = render_inline_rich(h_match.group(2).strip(), highlight_tech=True)
            blocks.append(f'<h{level + 1} class="md-h md-h{level}">{heading_html}</h{level + 1}>')
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip()[1:].strip())
                i += 1
            q_html = "<br/>".join(render_inline_rich(ql) for ql in q_lines if ql)
            blocks.append(f'<blockquote class="md-quote">{q_html}</blockquote>')
            continue

        # Unordered list
        if re.match(r"^[-*•]\s+", stripped):
            items: list[str] = []
            while i < n and re.match(r"^[-*•]\s+", lines[i].strip()):
                item_txt = re.sub(r"^[-*•]\s+", "", lines[i].strip())
                items.append(f"<li>{render_inline_rich(item_txt)}</li>")
                i += 1
            blocks.append(f'<ul class="md-list">{"".join(items)}</ul>')
            continue

        # Ordered list
        if re.match(r"^\d+[.、)）]\s+", stripped):
            items = []
            while i < n and re.match(r"^\d+[.、)）]\s+", lines[i].strip()):
                item_txt = re.sub(r"^\d+[.、)）]\s+", "", lines[i].strip())
                items.append(f"<li>{render_inline_rich(item_txt)}</li>")
                i += 1
            blocks.append(f'<ol class="md-olist">{"".join(items)}</ol>')
            continue

        # Paragraph (collect consecutive plain lines)
        p_lines: list[str] = []
        while i < n:
            cur = lines[i].strip()
            if (
                not cur
                or cur.startswith("```")
                or cur.startswith(">")
                or re.match(r"^#{1,4}\s+", cur)
                or re.match(r"^[-*•]\s+", cur)
                or re.match(r"^\d+[.、)）]\s+", cur)
                or re.match(r"^(?:[-*_]\s*){3,}$", cur)
            ):
                break
            p_lines.append(cur)
            i += 1
        p_html = "<br/>".join(render_inline_rich(pl) for pl in p_lines)
        blocks.append(f'<p class="md-p">{p_html}</p>')

    inner = "\n".join(blocks)
    return (
        '<section class="section-card fallback-card">'
        f'<div class="section-head"><span class="sec-title sec-title-slate">{ICON_DOC}<span>诊断说明</span></span></div>'
        f'<div class="md-body">{inner}</div>'
        "</section>"
    )


def _render_structured_html(report: ParsedDiagnosticReport) -> str:
    parts: list[str] = []

    # 1. Core issue hero banner
    if report.core_issue:
        hero_cls = "hero-card hero-uncertain" if report.is_uncertain else "hero-card hero-crash"
        hero_icon = ICON_CORE_WARN if report.is_uncertain else ICON_CORE_ERROR
        uncertain_pill = (
            '<span class="pill pill-uncertain">UNCERTAIN · 证据不足</span>'
            if report.is_uncertain
            else ""
        )
        core_paragraphs = "".join(
            f'<p class="hero-text">{render_inline_rich(line)}</p>' for line in report.core_issue
        )
        parts.append(
            f'<section class="{hero_cls}">'
            '<div class="section-head hero-head">'
            f'<span class="sec-title">{hero_icon}<span>核心问题</span></span>'
            f"{uncertain_pill}"
            "</div>"
            f'<div class="hero-body">{core_paragraphs}</div>'
            "</section>"
        )

    # 2. Key evidence card
    if report.evidence:
        ev_rows: list[str] = []
        for item in report.evidence:
            badge = (
                f'<span class="ev-badge">{html.escape(item.tag)}</span>'
                if item.tag
                else '<span class="ev-dot" aria-hidden="true"></span>'
            )
            ev_rows.append(
                '<div class="ev-item">'
                f"{badge}"
                f'<div class="ev-text">{render_inline_rich(item.body)}</div>'
                "</div>"
            )
        count_badge = f'<span class="sec-count">{len(report.evidence)} 条证据</span>'
        parts.append(
            '<section class="section-card evidence-card">'
            '<div class="section-head">'
            f'<span class="sec-title sec-title-indigo">{ICON_EVIDENCE}<span>关键证据</span></span>'
            f"{count_badge}"
            "</div>"
            f'<div class="ev-list">{"".join(ev_rows)}</div>'
            "</section>"
        )

    # 3. Resolution steps card
    if report.steps:
        step_rows: list[str] = []
        for step in report.steps:
            pills: list[str] = []
            if step.risk:
                risk_cls, risk_label = _classify_risk(step.risk)
                pills.append(f'<span class="meta-pill {risk_cls}">{html.escape(risk_label)}</span>')
            if step.side:
                side_cls, side_label = _classify_side(step.side)
                pills.append(f'<span class="meta-pill {side_cls}">{html.escape(side_label)}</span>')
            if step.evidence:
                pills.append(
                    f'<span class="meta-pill pill-ev-ref">依据 {html.escape(step.evidence)}</span>'
                )

            rev_html = ""
            if step.reversible:
                rev_html = (
                    '<div class="step-revert">'
                    f'{ICON_REVERT_MINI}<span>可逆：{render_inline_rich(step.reversible)}</span>'
                    "</div>"
                )

            meta_html = ""
            if pills or rev_html:
                pills_row = f'<div class="step-pills">{"".join(pills)}</div>' if pills else ""
                meta_html = f'<div class="step-meta">{pills_row}{rev_html}</div>'

            step_rows.append(
                '<div class="step-item">'
                f'<div class="step-num">{html.escape(step.number)}</div>'
                '<div class="step-main">'
                f'<div class="step-action">{render_inline_rich(step.action)}</div>'
                f"{meta_html}"
                "</div>"
                "</div>"
            )
        parts.append(
            '<section class="section-card steps-card">'
            '<div class="section-head">'
            f'<span class="sec-title sec-title-emerald">{ICON_STEPS}<span>解决步骤</span></span>'
            '<span class="sec-hint">按低 → 高风险排序</span>'
            "</div>"
            f'<div class="step-list">{"".join(step_rows)}</div>'
            "</section>"
        )

    # 4. Additional confirmation card
    if report.no_confirmation_needed:
        parts.append(
            '<section class="confirm-ok-bar">'
            f'<span class="confirm-ok-badge">{ICON_CHECK_MINI}<span>补充确认</span></span>'
            '<span class="confirm-ok-text">无需补充额外信息，当前日志已满足分析条件。</span>'
            "</section>"
        )
    elif report.confirmations:
        conf_rows = "".join(
            f'<li class="confirm-item">{render_inline_rich(item)}</li>'
            for item in report.confirmations
        )
        parts.append(
            '<section class="section-card confirm-card">'
            '<div class="section-head">'
            f'<span class="sec-title sec-title-sky">{ICON_CONFIRM}<span>补充确认</span></span>'
            f'<span class="sec-count">{len(report.confirmations)} 项待确认</span>'
            "</div>"
            f'<ul class="confirm-list">{conf_rows}</ul>'
            "</section>"
        )

    # 5. Network search notice
    if report.network_notice:
        parts.append(
            '<aside class="notice-bar">'
            f"{ICON_GLOBE_MINI}"
            f"<span>{html.escape(report.network_notice)}</span>"
            "</aside>"
        )

    return "\n".join(parts)


def build_report_render_context(
    markdown_text: str,
    *,
    time_str: str,
    image_width: int,
    source_name: str = "",
    strategy: str = "",
    elapsed: float | None = None,
) -> dict[str, object]:
    """Build template context for assets/html_to_image.html.j2."""
    parsed = parse_diagnostic_report(markdown_text)

    if parsed.is_structured:
        report_html = _render_structured_html(parsed)
        if parsed.is_uncertain:
            status_kind = "uncertain"
            status_label = "待补充确认"
        else:
            status_kind = "diagnosed"
            status_label = "已完成诊断"
    else:
        raw_without_notice = parsed.raw_text
        if parsed.network_notice:
            raw_without_notice = "\n".join(
                line
                for line in parsed.raw_text.split("\n")
                if not ("网络搜索" in line and "仅供参考" in line)
            ).strip()
        report_html = _render_fallback_markdown_html(raw_without_notice)
        if parsed.network_notice:
            report_html += (
                '\n<aside class="notice-bar">'
                f"{ICON_GLOBE_MINI}"
                f"<span>{html.escape(parsed.network_notice)}</span>"
                "</aside>"
            )
        status_kind = "uncertain" if parsed.is_uncertain else "notice"
        status_label = "待补充确认" if parsed.is_uncertain else "诊断提示"

    clean_source = _clean_source_name(source_name)
    elapsed_text = _format_elapsed(elapsed)
    clean_strategy = str(strategy or "").strip().upper()
    strategy_label = f"策略 {clean_strategy}" if clean_strategy else ""

    return {
        "message": markdown_text,
        "text": markdown_text,
        "time": time_str,
        "image_width": int(image_width),
        "source_name": clean_source,
        "strategy": clean_strategy,
        "strategy_label": strategy_label,
        "elapsed_text": elapsed_text,
        "status_kind": status_kind,
        "status_label": status_label,
        "report_html": report_html,
    }
