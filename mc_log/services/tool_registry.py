from __future__ import annotations

import asyncio
import json
import re
import time
from urllib.parse import quote, quote_plus

from astrbot.api import logger
from astrbot.core.agent.tool import FunctionTool, ToolSet

from ..config import MAX_ARCHIVE_TOOL_CHARS
from ..domain.detection import looks_like_multiple_paths, resolve_archive_file_request
from ..domain.extraction import ExtractionDomain
from .mod_fix_status import ModFixStatusService


SEARCH_SOURCE_SPECS = (
    ("github_issues", "GitHub Issues"),
    ("modrinth", "Modrinth"),
)
SEARCH_SOURCE_PRIORITY = {key: idx for idx, (key, _) in enumerate(SEARCH_SOURCE_SPECS)}
NON_RETRYABLE_HTTP_STATUSES = frozenset({400, 401, 403, 404, 422, 429})
SEARCH_GENERIC_TOKENS = frozenset(
    {
        "minecraft", "mc", "crash", "crashes", "crashing", "error", "errors",
        "failed", "failing", "fail", "issue", "issues", "bug", "bugs",
        "mod", "mods", "forge", "neoforge", "fabric", "quilt", "liteloader",
        "client", "server", "game", "launch", "startup", "start", "loading", "load",
        "log", "logs", "exit", "code", "java", "jdk", "jre", "jvm",
        "modrinth", "curseforge", "github", "the", "and", "for", "with", "from",
        "this", "that", "when", "after", "before", "into", "during", "about",
        "missing", "invalid", "cannot", "could", "not", "override", "list",
        "likely", "program", "value", "present", "current", "settings", "unknown",
        "in", "on", "of", "to", "at", "by", "is", "are", "was", "be", "or", "an", "as",
        "trying", "setup", "window", "graphics", "initialize", "android", "windows",
        "linux", "mixin", "exception", "thread",
    }
)
SEARCH_VERSION_TOKEN_RE = re.compile(
    r"^v?(?:\d+\.\d+(?:\.\d+)*(?:[-+][A-Za-z0-9._-]+)?|\d+u\d+|mc\d+\.\d+(?:\.\d+)*)$",
    re.I,
)
SEARCH_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
SEARCH_EXCEPTION_TOKEN_RE = re.compile(r"(?:Exception|Error|Throwable)$")
SOLUTION_COMMENT_RE = re.compile(
    r"\b(?:fix(?:ed|es|ing)?|solv(?:ed|es)|workaround|resolv(?:ed|es)|update[ds]?|"
    r"upgrad(?:e|ed)|downgrad(?:e|ed)|version|incompatible|compat(?:ibility)?|"
    r"disable[ds]?|enable[ds]?|config|install(?:ed|ing)?|requires?|commit|released?|"
    r"patch(?:ed)?|duplicate\s+of|closed\s+by|fixed\s+in|use\s+\d)\b|"
    r"(?:#\d{2,})|(?:修复|解决|升级|更新|降级|版本|兼容|冲突|关闭|禁用|配置|安装|前置)",
    re.I,
)
NOISE_ISSUE_TITLE_RE = re.compile(r"(?:\[Обращение\]|Краш\s+сборки|автоматический\s+отчет)", re.I)
LAUNCHER_SESSION_START_RE = re.compile(
    r"(?:^\s*\[Start\]\s*(?:程序版本|PCL)|PCL\s*(?:II\s*)?(?:正式版|Snapshot|CE|2)\s*[\d.]|程序启动时间|====+\s*启动|"
    r"^\s*\[[^\]]*\]\s*\[INFO\]\s*Start\s+(?:HMCL|PCL|FCL|BakaXL|Prism))",
    re.I,
)


class ToolRegistry:
    def __init__(
        self,
        context,
        config_manager,
        runtime,
        file_adapter,
        http_adapter,
        privacy_service,
        extraction_domain=None,
        result_cache=None,
        token_stats=None,
    ):
        self.context = context
        self.config_manager = config_manager
        self.runtime = runtime
        self.file_adapter = file_adapter
        self.http_adapter = http_adapter
        self.privacy_service = privacy_service
        self.extraction_domain = extraction_domain or ExtractionDomain(config_manager.get)
        self.result_cache = result_cache
        self.token_stats = token_stats
        self.mod_fix_status_service = ModFixStatusService(
            context,
            config_manager,
            runtime,
            http_adapter,
            privacy_service,
            token_stats=token_stats,
        )
        self._tool_registered = False

    def _cfg(self):
        return self.config_manager.get()

    def register_tools(self):
        if self._tool_registered:
            return
        search_sites_tool = FunctionTool(
            name="search_mc_sites",
            description="聚合搜索 GitHub Issues（相关性排序、自动放宽关键词并抓取高价值评论）和 Modrinth 模组信息的公开结果，用于补充模组兼容、已知问题和社区排障线索。请传入简短的 2-5 个核心英文关键词（如模组名 + 关键类名/异常名），不要粘贴整行日志或冗长版本号。",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "简短的模组名、模组ID、关键类名/报错词或错误码。"}
                },
                "required": ["query"],
            },
            handler=self.tool_search_mc_sites,
        )
        read_archive_file_tool = FunctionTool(
            name="read_archive_file",
            description="按正常日志提取策略（或按可选 keyword 定向检索匹配行及上下文）读取当前待分析压缩包里的指定文本文件。请优先使用完整路径，仅在当前日志不足以提供充足信息时使用，严禁在日志信息充足时使用。",
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "压缩包内文件路径，可从可用文件列表中选择。"},
                    "max_chars": {"type": "integer", "description": "返回内容字符上限，建议 5000-35000。"},
                    "keyword": {"type": "string", "description": "可选。用于在超大文件（如 debug.log/latest.log/PCL 启动器日志）中定向检索包含该关键词的行及上下 3 行上下文（支持用 `|` 分隔最多 3 个词，不区分大小写）。"},
                },
                "required": ["file_path"],
            },
            handler=self.tool_read_archive_file,
        )
        check_mod_fix_status_tool = FunctionTool(
            name="check_mod_fix_status",
            description=(
                "检查嫌疑模组当前版本之后的兼容更新日志，判断用户遇到的问题是否可能已被新版修复。"
                "仅在日志已识别出 1-5 个嫌疑模组后调用；不要因为有新版就建议更新。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "problem": {
                        "type": "string",
                        "description": "用户遇到的问题摘要，包含关键崩溃类型、线程、模块或兼容线索。",
                    },
                    "mc_version": {"type": "string", "description": "当前 Minecraft 版本。"},
                    "loader": {"type": "string", "description": "加载器，如 fabric、forge、neoforge、quilt。"},
                    "mods": {
                        "type": "array",
                        "description": "1-5 个嫌疑模组。",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "description": "模组显示名。"},
                                "version": {"type": "string", "description": "当前模组版本。"},
                                "mod_id": {"type": "string", "description": "可选，日志中的 mod id。"},
                                "filename": {"type": "string", "description": "可选，模组 jar 文件名。"},
                                "source_url": {"type": "string", "description": "可选，项目主页或 GitHub 地址。"},
                                "hashes": {
                                    "type": "object",
                                    "description": "可选，文件 hash。",
                                    "properties": {
                                        "sha1": {"type": "string"},
                                        "sha512": {"type": "string"},
                                    },
                                },
                            },
                            "required": ["name", "version"],
                        },
                    },
                },
                "required": ["problem", "mc_version", "loader", "mods"],
            },
            handler=self.tool_check_mod_fix_status,
        )
        tools_to_register = [search_sites_tool, read_archive_file_tool, check_mod_fix_status_tool]
        if self.result_cache is not None:
            get_cached_analysis_tool = FunctionTool(
                name="get_cached_analysis",
                description=(
                    "获取指定用户(uid)在最近 30 分钟内由本插件产出的所有 Minecraft 日志分析结果文本。"
                    "uid 为纯数字的 QQ 号。当用户询问自己之前的日志分析结果时调用。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "uid": {
                            "type": "string",
                            "description": "触发日志分析的用户 uid，纯数字的 QQ 号。",
                        }
                    },
                    "required": ["uid"],
                },
                handler=self.tool_get_cached_analysis,
            )
            tools_to_register.append(get_cached_analysis_tool)
        self.context.add_llm_tools(*tools_to_register)
        self._tool_registered = True
        logger.info(
            "[mc_log] 工具已注册: search_mc_sites, read_archive_file, check_mod_fix_status"
            + (", get_cached_analysis" if self.result_cache is not None else "")
        )

    def build_toolset(self, names: list[str]) -> ToolSet | None:
        manager = self.context.get_llm_tool_manager()
        toolset = ToolSet()
        for name in names:
            tool = manager.get_func(name)
            if tool:
                toolset.add_tool(tool)
        return toolset if len(toolset) > 0 else None

    async def tool_search_mc_sites(self, event, query: str) -> str:
        normalized = self.http_adapter.normalize_tool_query(query)
        if not normalized:
            return "query 无效，请提供简短关键词。"

        mod_query = self.build_modrinth_mod_query(normalized)
        modrinth_result = await self.search_modrinth(mod_query)
        repo_hints = await self._resolve_official_repo_hints(mod_query, modrinth_result)
        if hasattr(self.runtime, "is_github_rate_limited") and self.runtime.is_github_rate_limited(event):
            github_result = {
                "source_key": "github_issues",
                "label": self.source_label("github_issues"),
                "status": "failed",
                "items": [],
                "raw_count": 0,
                "kept_items": [],
                "kept_count": 0,
                "deduped_out": 0,
                "error": "GitHub API 本轮已触发限流，已跳过重复请求（请勿继续调用 search_mc_sites；管理员可在插件配置中填写可选 github_token 或环境变量 GITHUB_TOKEN 提升限额）。",
            }
        else:
            github_result = await self.search_github_issues(normalized, repo_hints=repo_hints)
            if github_result.get("rate_limited") and hasattr(self.runtime, "mark_github_rate_limited"):
                self.runtime.mark_github_rate_limited(event, True)

        results = {
            "github_issues": github_result,
            "modrinth": modrinth_result,
        }
        self.dedupe_search_results(results)
        formatted = self.format_search_results(normalized, results)
        sanitized = self.http_adapter.tool_response_sanitize(formatted, "mc_sites", reference_only=True)
        if hasattr(self.runtime, "record_external_tool_excerpt"):
            self.runtime.record_external_tool_excerpt(event, f"search_mc_sites({normalized[:80]})", sanitized, max_chars=5000)
        return sanitized

    async def tool_check_mod_fix_status(
        self,
        event,
        problem: str,
        mc_version: str,
        loader: str,
        mods: list[dict] | None = None,
    ) -> str:
        logger.info(
            f"[mc_log][tool] check_mod_fix_status 请求: mc_version={mc_version}, loader={loader}, "
            f"mods={len(mods or [])}"
        )
        try:
            payload = await self.mod_fix_status_service.check_mod_fix_status(
                event=event,
                problem=problem,
                mc_version=mc_version,
                loader=loader,
                mods=mods,
            )
        except Exception as exc:
            logger.warning(f"[mc_log][tool] check_mod_fix_status 失败: {exc}", exc_info=True)
            payload = {
                "status": "partial",
                "results": [],
                "warnings": [f"tool failed: {exc}"],
            }
        guarded_json = self.privacy_service.guard_for_llm(json.dumps(payload, ensure_ascii=False))
        if hasattr(self.runtime, "record_external_tool_excerpt"):
            digest = self._format_mod_fix_digest(payload, mc_version, loader)
            if digest:
                self.runtime.record_external_tool_excerpt(
                    event,
                    f"check_mod_fix_status({mc_version}/{loader})",
                    self.privacy_service.guard_for_llm(digest),
                    max_chars=6000,
                )
        return guarded_json

    @staticmethod
    def _format_mod_fix_digest(payload: dict, mc_version: str, loader: str) -> str:
        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list) or not results:
            return ""
        lines = [f"MC={mc_version}, loader={loader}, status={payload.get('status')}"]
        for item in results[:5]:
            if not isinstance(item, dict):
                continue
            mod = item.get("mod") or {}
            src = item.get("resolved_source") or {}
            name = mod.get("name") or mod.get("mod_id") or "?"
            ver = mod.get("version") or "?"
            latest = item.get("latest_version") or ""
            status = item.get("fix_status") or "uncertain"
            rec = item.get("update_recommendation") or "cannot_advise"
            reasoning = str(item.get("reasoning") or "")[:300]
            lines.append(
                f"- {name} {ver} (source={src.get('source') or 'none'}, latest={latest or 'unknown'}, "
                f"fix_status={status}, rec={rec}): {reasoning}"
            )
            wrong_build = item.get("wrong_build_detected")
            if isinstance(wrong_build, dict):
                lines.append(
                    f"  错装警告: {wrong_build.get('installed_version')} 仅标注支持 MC {wrong_build.get('supported_mc_versions')} / {wrong_build.get('supported_loaders')}"
                )
            for dep in (item.get("current_dependencies") or [])[:4]:
                if isinstance(dep, dict):
                    lines.append(f"  依赖[{dep.get('type')}]: {dep.get('project')}")
            for ev in (item.get("evidence") or [])[:2]:
                if isinstance(ev, dict):
                    lines.append(f"  证据[{ev.get('version')}]: {str(ev.get('quote') or '')[:180]}")
        return "\n".join(lines)

    async def tool_get_cached_analysis(self, event, uid: str) -> str:
        normalized = str(uid or "").strip()
        logger.info(f"[mc_log][tool] get_cached_analysis 请求: uid={normalized}")
        if not normalized:
            return "uid 无效，请提供纯数字的 QQ 号。"
        if self.result_cache is None:
            return "分析结果缓存未启用。"
        entries = await self.result_cache.get_all(normalized)
        if not entries:
            return f"uid={normalized} 在缓存有效期内暂无日志分析结果。"
        lines = [f"uid={normalized} 共有 {len(entries)} 条缓存的日志分析结果："]
        for idx, entry in enumerate(entries, start=1):
            lines.append(f"--- 结果 {idx} ---")
            lines.append(str(entry.get("text") or ""))
        return self.privacy_service.guard_for_llm("\n".join(lines))

    def _github_headers(self) -> dict[str, str]:
        if hasattr(self.http_adapter, "build_github_headers"):
            return self.http_adapter.build_github_headers()
        return {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def build_modrinth_mod_query(self, query: str) -> str:
        """Extract a short 1-2 token mod name for Modrinth catalog search instead of sending a crash trace."""
        tokens = [t.strip("+-:#.") for t in re.split(r"\s+", str(query or "").strip()) if t.strip("+-:#.")]
        picked: list[str] = []
        for tok in tokens:
            low = tok.lower()
            if SEARCH_CJK_RE.search(tok):
                continue
            if low in SEARCH_GENERIC_TOKENS:
                continue
            if SEARCH_VERSION_TOKEN_RE.match(tok):
                continue
            if re.match(r"^(?:0x[0-9a-f]+|-?\d{5,})$", low):
                continue
            if "::" in tok or "/" in tok:
                continue
            if "." in tok and not re.match(r"^[a-z0-9_-]{2,20}$", low):
                continue
            if SEARCH_EXCEPTION_TOKEN_RE.search(tok) or tok.endswith("Mixin"):
                continue
            if "_" in tok and tok.isupper() and len(tok) >= 8:
                continue
            # Stop before long Java camelCase class/method names once we have at least 1 mod token
            if picked and len(tok) >= 12 and re.search(r"[a-z][A-Z]", tok):
                break
            picked.append(tok)
            if len(picked) >= 2:
                break
        return " ".join(picked)

    def _extract_github_signal_tokens(self, query: str) -> tuple[str, list[str]]:
        raw = re.sub(r"\bis:issue\b", " ", str(query or ""), flags=re.I)
        expanded: list[str] = []
        for part in re.split(r"\s+", raw.strip()):
            part = part.strip(".,;:#")
            if not part:
                continue
            if "::" in part:
                expanded.extend(seg for seg in part.split("::") if seg)
            elif "." in part and not SEARCH_VERSION_TOKEN_RE.match(part) and not part.startswith("0x"):
                segs = [seg for seg in part.split(".") if seg]
                # Keep trailing simple class/method names instead of full Java package path
                if len(segs) >= 3 and all(s.islower() for s in segs[:-1]):
                    expanded.append(segs[-1])
                else:
                    expanded.extend(segs[-2:])
            else:
                expanded.append(part)

        lead_mod = ""
        scored: list[tuple[int, int, str]] = []
        seen: set[str] = set()
        for idx, tok in enumerate(expanded):
            low = tok.lower()
            if not tok or len(tok) < 2 or low in seen:
                continue
            if SEARCH_CJK_RE.search(tok):
                continue
            if low in SEARCH_GENERIC_TOKENS or SEARCH_VERSION_TOKEN_RE.match(tok):
                continue
            seen.add(low)
            is_exc = bool(SEARCH_EXCEPTION_TOKEN_RE.search(tok))
            is_code = bool(re.match(r"^(?:0x[0-9a-f]+|-?\d{5,})$", low))
            is_ident = bool(
                (re.search(r"[a-z][A-Z]", tok) and len(tok) >= 6)
                or ("_" in tok and len(tok) >= 6)
                or tok.endswith("Mixin")
            )
            if not lead_mod and not is_exc and not is_code:
                lead_mod = tok
            score = 4
            if is_ident and not is_exc:
                score = 12
            elif is_code:
                score = 10
            elif is_exc:
                score = 7
            elif len(tok) >= 7:
                score = 6
            scored.append((score, -idx, tok))
        scored.sort(reverse=True)
        return lead_mod, [tok for _, _, tok in scored]

    def build_github_query_variants(self, query: str) -> list[str]:
        base = re.sub(r"\s+", " ", re.sub(r"\bis:issue\b", " ", str(query or ""), flags=re.I)).strip()[:100]
        lead_mod, ranked = self._extract_github_signal_tokens(base)
        variants: list[str] = []
        seen: set[str] = set()

        def push(cand: str) -> None:
            cleaned = re.sub(r"\s+", " ", cand).strip()
            key = cleaned.lower()
            if cleaned and key not in seen:
                seen.add(key)
                variants.append(cleaned)

        base_tokens = base.split()
        # Only try raw query first when reasonably short (<= 5 tokens) and free of CJK noise
        if base and len(base_tokens) <= 5 and not SEARCH_CJK_RE.search(base):
            push(base)

        if ranked:
            top_sym = ranked[0]
            # 2-token tight query: lead_mod + top 1 highest-signal identifier (best precision/recall balance on GitHub AND search)
            if lead_mod and top_sym.lower() != lead_mod.lower():
                push(f"{lead_mod} {top_sym}")
            elif len(ranked) >= 2:
                anchor = "minecraft " if not lead_mod and "minecraft" in base.lower() else ""
                push(f"{anchor}{ranked[0]} {ranked[1]}")
            else:
                push(top_sym)

            # Single highly distinctive symbol fallback (e.g. VertexSerializerRegistry, PickleJarSauceBucketMixin, IFakeIResourceManager)
            if len(top_sym) >= 10:
                push(top_sym)

            # 3-token variant when there are multiple distinct terms
            compact: list[str] = []
            if lead_mod:
                compact.append(lead_mod)
            for tok in ranked:
                if tok.lower() not in {x.lower() for x in compact}:
                    compact.append(tok)
                if len(compact) >= 3:
                    break
            if len(compact) == 3:
                push(" ".join(compact))

        if not variants and base:
            push(base)
        return variants[:3]

    async def _resolve_official_repo_hints(self, mod_query: str, modrinth_result: dict) -> list[str]:
        if not mod_query or modrinth_result.get("status") != "ok":
            return []
        items = modrinth_result.get("items") or []
        if not items:
            return []
        first_tok = re.sub(r"[^a-z0-9]", "", mod_query.split()[0].lower())
        if len(first_tok) < 3:
            return []
        target_item = None
        for item in items[:2]:
            meta = item.get("meta") or {}
            raw_slug = str(meta.get("slug") or "")
            raw_title = str(item.get("title") or "")
            slug_al = re.sub(r"[^a-z0-9]", "", raw_slug.lower())
            title_al = re.sub(r"[^a-z0-9]", "", raw_title.lower())
            slug_acro = self.mod_fix_status_service.acronym_sig(raw_slug)
            title_acro = self.mod_fix_status_service.acronym_sig(raw_title)
            bracket_tags = {
                re.sub(r"[^a-z0-9]", "", tag.lower())
                for tag in re.findall(r"\[([^\]]{2,16})\]", raw_title)
            }
            if first_tok in {slug_al, title_al} or (
                3 <= len(first_tok) <= 6 and (first_tok in {slug_acro, title_acro} or first_tok in bracket_tags)
            ):
                target_item = item
                break
        if not target_item:
            return []
        proj_id = str((target_item.get("meta") or {}).get("project_id") or (target_item.get("meta") or {}).get("slug") or "").strip()
        if not proj_id:
            return []
        try:
            proj = await self.http_adapter.http_get_json(
                f"https://api.modrinth.com/v2/project/{quote(proj_id)}",
                timeout=min(10, int(self._cfg()["tool_timeout_sec"])),
            )
        except Exception:
            return []
        if not isinstance(proj, dict):
            return []
        for url_key in ("issues_url", "source_url"):
            raw_url = str(proj.get(url_key) or "").strip()
            repo = self.mod_fix_status_service.extract_github_repo(raw_url)
            if repo:
                target_item.setdefault("meta", {})["repo_url"] = f"https://github.com/{repo}"
                return [repo]
        return []

    async def search_github_issues(self, query: str, repo_hints: list[str] | None = None) -> dict:
        headers = self._github_headers()
        meta_out: dict[str, str] = {}
        result = await self._run_site_search(
            source_key="github_issues",
            query=query,
            fetcher=lambda: self._fetch_github_issues_smart(query, headers, repo_hints or [], meta_out),
        )
        if meta_out.get("used_query") and meta_out["used_query"].lower() != query.lower():
            result["used_query"] = meta_out["used_query"]
        return result

    async def _fetch_github_issues_smart(
        self,
        query: str,
        headers: dict[str, str],
        repo_hints: list[str],
        meta_out: dict[str, str],
    ) -> list[dict]:
        lead_mod, ranked = self._extract_github_signal_tokens(query)
        variants = self.build_github_query_variants(query)
        search_plan: list[tuple[str, str]] = []  # (api_q, display_label)
        if repo_hints and ranked:
            # Prefer searching inside the resolved official mod repository with the single strongest signal token
            sig_terms = [t for t in ranked if t.lower() != lead_mod.lower()][:1] or ranked[:1]
            repo_q = f"repo:{repo_hints[0]} {' '.join(sig_terms)} is:issue"
            search_plan.append((repo_q, f"repo:{repo_hints[0]} {' '.join(sig_terms)}"))
        for v in variants:
            if len(search_plan) >= 3:
                break
            search_plan.append((f"{v} is:issue", v))

        merged_by_url: dict[str, dict] = {}
        last_exc: Exception | None = None
        any_succeeded = False
        query_terms = [lead_mod] + ranked if lead_mod else ranked
        timeout = min(20, int(self._cfg()["tool_timeout_sec"]))

        for api_q, display_q in search_plan:
            # Omit sort=updated so GitHub returns relevance-ranked (best match) issues
            url = f"https://api.github.com/search/issues?q={quote_plus(api_q)}&per_page=8"
            try:
                payload = await self.http_adapter.http_get_json(url, timeout=timeout, headers=headers)
                any_succeeded = True
            except Exception as exc:
                last_exc = exc
                status = getattr(exc, "status", None)
                if status in {401, 403, 429}:
                    break
                continue
            parsed = self.http_adapter.parse_github_issue_search_payload(payload, query_terms=query_terms)
            for item in parsed:
                ukey = item.get("url_key") or item.get("url") or ""
                if ukey and ukey not in merged_by_url:
                    merged_by_url[ukey] = item
            if parsed and not meta_out.get("used_query"):
                meta_out["used_query"] = display_q
            quality_count = sum(
                1
                for it in merged_by_url.values()
                if not NOISE_ISSUE_TITLE_RE.search(str(it.get("title") or ""))
                and "deleted-by-author" not in {lbl.lower() for lbl in ((it.get("meta") or {}).get("labels") or [])}
            )
            if quality_count >= 2:
                break

        if not any_succeeded and last_exc is not None:
            raise last_exc

        items = list(merged_by_url.values())
        if not items:
            return []
        # Drop automated bot crash-dump spam (e.g. deleted-by-author modpack ticket dumps) when cleaner results exist
        non_spam = [
            it for it in items
            if not NOISE_ISSUE_TITLE_RE.search(str(it.get("title") or ""))
            and "deleted-by-author" not in {lbl.lower() for lbl in ((it.get("meta") or {}).get("labels") or [])}
        ]
        if non_spam:
            items = non_spam

        hint_set = {r.lower() for r in repo_hints if r}
        sig_low = [t.lower() for t in query_terms if len(t) >= 3][:8]

        def _rank_issue(item: dict) -> float:
            score = 0.0
            repo = str(item.get("repo") or "").lower()
            title = str(item.get("title") or "")
            title_low = title.lower()
            summary_low = str(item.get("summary") or "").lower()
            state = str(item.get("state") or "").lower()
            meta = item.get("meta") or {}
            comments = int(meta.get("comments") or 0)
            state_reason = str(meta.get("state_reason") or "").lower()
            if repo in hint_set:
                score += 40.0
            if state == "closed" and state_reason != "not_planned":
                score += 15.0
            score += min(comments, 10) * 2.0
            for term in sig_low:
                if term in title_low:
                    score += 8.0
                elif term in summary_low:
                    score += 3.0
            if NOISE_ISSUE_TITLE_RE.search(title):
                score -= 15.0
            if comments == 0 and state == "open" and repo not in hint_set:
                score -= 3.0
            return score

        items.sort(key=_rank_issue, reverse=True)
        # Keep at most 1 issue per non-official repo so one noisy tracker cannot crowd out other results
        top_items: list[dict] = []
        seen_third_party_repos: set[str] = set()
        for it in items:
            repo_low = str(it.get("repo") or "").lower()
            if repo_low and repo_low not in hint_set:
                if repo_low in seen_third_party_repos:
                    continue
                seen_third_party_repos.add(repo_low)
            top_items.append(it)
            if len(top_items) >= 4:
                break

        # Fetch high-value comments for the top 2 issues that actually have discussion
        comment_targets = [
            it for it in top_items[:2]
            if int((it.get("meta") or {}).get("comments") or 0) > 0 and it.get("repo") and it.get("number")
        ]
        if comment_targets:
            fetched_comments = await asyncio.gather(
                *(
                    self._fetch_github_issue_comments(
                        str(it["repo"]), int(it["number"]), headers, query_terms
                    )
                    for it in comment_targets
                )
            )
            for it, comments_list in zip(comment_targets, fetched_comments):
                if comments_list:
                    it.setdefault("meta", {})["top_comments"] = comments_list
        return top_items

    async def _fetch_github_issue_comments(
        self,
        repo: str,
        number: int,
        headers: dict[str, str],
        query_terms: list[str],
    ) -> list[str]:
        url = f"https://api.github.com/repos/{quote(repo, safe='/')}/issues/{number}/comments?per_page=15"
        try:
            payload = await self.http_adapter.http_get_json(
                url, timeout=min(12, int(self._cfg()["tool_timeout_sec"])), headers=headers
            )
        except Exception:
            return []
        if not isinstance(payload, list) or not payload:
            return []

        scored: list[tuple[int, int, str]] = []
        total = len(payload)
        for idx, cmt in enumerate(payload):
            if not isinstance(cmt, dict):
                continue
            user = cmt.get("user") or {}
            login = str(user.get("login") or "").lower()
            if str(user.get("type") or "").lower() == "bot" or login.endswith("[bot]"):
                continue
            body_raw = str(cmt.get("body") or "")
            cleaned = self.http_adapter.clean_markdown_body(body_raw)
            if len(cleaned) < 18 or re.fullmatch(r"(?:me\s+too|same|\+1|bump|thanks!?|thx!?)", cleaned, re.I):
                continue
            assoc = str(cmt.get("author_association") or "").upper()
            is_maintainer = assoc in {"OWNER", "MEMBER", "COLLABORATOR", "CONTRIBUTOR"}
            reactions = cmt.get("reactions") or {}
            thumbs = int(reactions.get("+1") or 0) + int(reactions.get("heart") or 0)
            score = 0
            if is_maintainer:
                score += 25
            if SOLUTION_COMMENT_RE.search(cleaned):
                score += 18
            score += min(thumbs * 4, 16)
            if idx >= total - 2:
                score += 10
            excerpt = self.http_adapter.extract_relevant_excerpt(body_raw, query_terms=query_terms, limit=260)
            tag = "[维护者]" if is_maintainer else "[评论]"
            scored.append((score, idx, f"{tag} {excerpt}"))
        if not scored:
            return []
        scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
        # Keep top 2 distinct comments, ordered chronologically so the resolution flows naturally
        top = sorted(scored[:2], key=lambda row: row[1])
        return [row[2] for row in top]

    async def search_modrinth(self, query: str) -> dict:
        if not query or not query.strip():
            return {
                "source_key": "modrinth",
                "label": self.source_label("modrinth"),
                "status": "empty",
                "items": [],
                "raw_count": 0,
                "kept_items": [],
                "kept_count": 0,
                "deduped_out": 0,
                "error": "",
            }
        facets = json.dumps([["project_type:mod"]], separators=(",", ":"))
        url = (
            "https://api.modrinth.com/v2/search"
            f"?query={quote_plus(query)}&limit=3&index=relevance&facets={quote_plus(facets)}"
        )
        return await self._run_site_search(
            source_key="modrinth",
            query=query,
            fetcher=lambda: self._fetch_modrinth(url),
        )

    async def _fetch_modrinth(self, url: str) -> list[dict]:
        payload = await self.http_adapter.http_get_json(url, timeout=min(15, int(self._cfg()["tool_timeout_sec"])))
        return self.http_adapter.parse_modrinth_search_payload(payload)[:3]

    async def _run_site_search(self, source_key: str, query: str, fetcher) -> dict:
        label = self.source_label(source_key)
        tries = self._cfg()["tool_retry_limit"] + 1
        last_error = ""
        rate_limited = False
        started = time.monotonic()
        logger.info(f"[mc_log][tool] 调用 {source_key}: query={query}, tries={tries}")
        for i in range(tries):
            try:
                items = await fetcher()
                status = "ok" if items else "empty"
                logger.info(
                    f"[mc_log][tool] {source_key} 完成: query={query}, status={status}, raw_results={len(items)}, "
                    f"elapsed={time.monotonic() - started:.2f}s"
                )
                return {
                    "source_key": source_key,
                    "label": label,
                    "status": status,
                    "items": items,
                    "raw_count": len(items),
                    "kept_items": [],
                    "kept_count": 0,
                    "deduped_out": 0,
                    "error": "",
                    "rate_limited": False,
                }
            except Exception as exc:
                last_error = str(exc)
                http_status = getattr(exc, "status", None)
                logger.warning(f"[mc_log][tool] {source_key} 第{i + 1}/{tries}次失败: query={query}, err={exc}")
                if source_key == "github_issues" and (
                    http_status in {403, 429} or "rate limit" in last_error.lower()
                ):
                    rate_limited = True
                    last_error = (
                        "GitHub API 触发限流（请本轮停止继续调用 search_mc_sites；"
                        "管理员可在插件配置中填写可选 github_token 或环境变量 GITHUB_TOKEN 提升限额）。"
                    )
                    break
                if http_status in NON_RETRYABLE_HTTP_STATUSES:
                    break
                if i < tries - 1:
                    await asyncio.sleep(0.2)
        logger.error(
            f"[mc_log][tool] {source_key} 最终失败: query={query}, err={last_error}, "
            f"elapsed={time.monotonic() - started:.2f}s"
        )
        return {
            "source_key": source_key,
            "label": label,
            "status": "failed",
            "items": [],
            "raw_count": 0,
            "kept_items": [],
            "kept_count": 0,
            "deduped_out": 0,
            "error": last_error,
            "rate_limited": rate_limited,
        }

    def source_label(self, source_key: str) -> str:
        for key, label in SEARCH_SOURCE_SPECS:
            if key == source_key:
                return label
        return source_key

    def dedupe_search_results(self, results: dict[str, dict]) -> None:
        seen_urls: dict[str, dict] = {}
        seen_titles: dict[str, dict] = {}
        for source_key, _ in SEARCH_SOURCE_SPECS:
            result = results.get(source_key) or {}
            kept_items: list[dict] = []
            deduped_out = 0
            for raw_item in result.get("items", []):
                item = dict(raw_item)
                item["source_key"] = source_key
                item["source_label"] = result.get("label", self.source_label(source_key))
                item["also_seen_in"] = []
                winner = None
                url_key = item.get("url_key") or ""
                title_key = item.get("title_key") or ""
                if url_key and url_key in seen_urls:
                    winner = seen_urls[url_key]
                elif title_key and title_key in seen_titles:
                    winner = seen_titles[title_key]
                if winner is not None:
                    deduped_out += 1
                    label = item["source_label"]
                    if label != winner.get("source_label") and label not in winner["also_seen_in"]:
                        winner["also_seen_in"].append(label)
                    continue
                kept_items.append(item)
                if url_key:
                    seen_urls[url_key] = item
                if title_key:
                    seen_titles[title_key] = item
            result["kept_items"] = kept_items
            result["kept_count"] = len(kept_items)
            result["deduped_out"] = deduped_out

    def format_search_results(self, query: str, results: dict[str, dict]) -> str:
        raw_total = sum(int(result.get("raw_count", 0)) for result in results.values())
        kept_total = sum(int(result.get("kept_count", 0)) for result in results.values())
        lines = [f"聚合搜索 `{query}`："]
        lines.append(f"【去重统计】原始结果 {raw_total} 条，去重后 {kept_total} 条，移除重复 {max(0, raw_total - kept_total)} 条。")
        for source_key, label in SEARCH_SOURCE_SPECS:
            result = results.get(source_key) or {
                "label": label,
                "status": "failed",
                "raw_count": 0,
                "kept_count": 0,
                "kept_items": [],
                "error": "tool execution missing",
            }
            status = result.get("status")
            if status == "failed":
                lines.append(f"【{label}】失败：{result.get('error') or '未知错误'}")
                continue
            if status == "empty":
                lines.append(f"【{label}】无结果")
                continue
            used_q = str(result.get("used_query") or "").strip()
            used_note = f"（已自动调整检索词为 `{used_q}`）" if used_q else ""
            lines.append(
                f"【{label}】成功{used_note}：原始 {result.get('raw_count', 0)} 条，去重后 {result.get('kept_count', 0)} 条"
            )
            kept_items = result.get("kept_items", [])
            if not kept_items:
                lines.append("该站点结果已被更高优先级来源去重。")
                continue
            for idx, item in enumerate(kept_items, start=1):
                lines.extend(self.format_search_item(idx, item))
        return "\n".join(lines)

    def format_search_item(self, idx: int, item: dict) -> list[str]:
        lines = []
        title = str(item.get("title") or "").strip()
        url = str(item.get("url") or "").strip()
        meta = item.get("meta") or {}
        if item.get("source_key") == "github_issues":
            repo = str(item.get("repo") or "").strip()
            number = int(item.get("number") or 0)
            state = str(item.get("state") or "").strip() or "unknown"
            state_reason = str(meta.get("state_reason") or "").strip()
            state_tag = f"{state}/{state_reason}" if state == "closed" and state_reason else state
            prefix = f"{repo}#{number} [{state_tag}] " if repo and number else ""
            comments_cnt = int(meta.get("comments") or 0)
            cmt_note = f" (comments={comments_cnt})" if comments_cnt > 0 else ""
            line = f"{idx}. {prefix}{title}{cmt_note} - {url}"
        else:
            line = f"{idx}. {title} - {url}"
        also_seen = item.get("also_seen_in", [])
        if also_seen:
            line += f" (also seen in: {', '.join(also_seen)})"
        lines.append(line)
        summary = str(item.get("summary") or "").strip()
        if summary:
            lines.append(f"摘要: {summary}")
        for cmt in (meta.get("top_comments") or [])[:2]:
            lines.append(f"关键评论: {cmt}")
        meta_parts = []
        labels = meta.get("labels") or []
        if labels:
            meta_parts.append("labels=" + ", ".join(labels[:4]))
        loaders = meta.get("loaders") or []
        versions = meta.get("versions") or []
        if loaders:
            meta_parts.append("loaders=" + ", ".join(loaders))
        if versions:
            meta_parts.append("versions=" + ", ".join(versions))
        repo_url = str(meta.get("repo_url") or "").strip()
        if repo_url:
            meta_parts.append(f"repo={repo_url}")
        if meta_parts:
            lines.append("附加: " + "; ".join(meta_parts))
        return lines

    async def tool_read_archive_file(
        self,
        event,
        file_path: str,
        max_chars: int = MAX_ARCHIVE_TOOL_CHARS,
        keyword: str = "",
    ) -> str:
        kw = str(keyword or "").strip()
        logger.info(
            f"[mc_log][tool] read_archive_file 请求: file_path={file_path}, max_chars={max_chars}"
            + (f", keyword={kw[:60]}" if kw else "")
        )
        file_map = self.runtime.get_active_archive_file_map(event)
        if not file_map:
            return "当前任务没有可读取的压缩包文件。"

        normalized = str(file_path or "").replace("\\", "/").strip().strip("/")
        normalized = re.sub(r"/+", "/", normalized)
        if not normalized:
            return "file_path 无效，请提供可用文件列表中的路径。"
        if looks_like_multiple_paths(normalized):
            return "单次调用只能索要一个文件，请仅提供一个 file_path。"

        resolved_key, resolved_path, err = resolve_archive_file_request(file_map, normalized)
        if not resolved_path:
            return err

        read_limit = max(0, int(self._cfg().get("read_archive_file_limit", 1)))
        if read_limit <= 0:
            return "read_archive_file 已被配置禁用。"
        # Check primary source, auto-linked files (when not using keyword), and empty files BEFORE consuming quota
        if self.runtime.is_primary_source_file(event, resolved_key):
            return f"`{resolved_key}` 已作为当前主分析日志输入，无需重复读取。仅在当前日志无法提供有用信息时再读取其他文件。"
        if not kw and hasattr(self.runtime, "is_auto_linked_file") and self.runtime.is_auto_linked_file(event, resolved_key):
            return (
                f"`{resolved_key}` 已在本次分析中自动联动附加至主日志末尾（无需整份重读，未消耗读取次数）。"
                "如需排查联动片段之外的特定报错或模组名，可传 `keyword` 参数定向检索，或改读其他文件。"
            )
        try:
            if resolved_path.exists() and resolved_path.stat().st_size == 0:
                return f"`{resolved_key}` 为空文件（0 B），无需读取（未消耗读取次数）。"
        except OSError:
            pass

        consumed, consume_msg = self.runtime.consume_archive_tool_call(event, self._cfg())
        if not consumed:
            return consume_msg

        try:
            raw = await self.file_adapter.read_bytes(resolved_path)
        except Exception as exc:
            logger.warning(f"[mc_log][tool] 读取归档文件失败: path={resolved_path}, err={exc}")
            return f"读取 `{resolved_key}` 失败：{exc}"

        if not raw.strip():
            refunded = hasattr(self.runtime, "refund_archive_tool_call") and self.runtime.refund_archive_tool_call(event)
            note = "（未消耗正式读取次数）" if refunded else ""
            return f"`{resolved_key}` 内容为空，无需读取{note}。"

        if b"\x00" in raw[:4096]:
            return f"`{resolved_key}` 看起来是二进制文件，无法直接作为文本分析。"

        limit = max(1000, min(int(max_chars or MAX_ARCHIVE_TOOL_CHARS), 80000))
        is_modlist_file = bool(
            re.search(r"(?:模组列表|mod[_ -]?list|mods\.txt)", resolved_key, re.I)
        )
        is_launcher_log = bool(
            re.search(r"(?:pcl|hmcl|fcl|launcher|启动器)", resolved_key, re.I)
        )
        try:
            if kw:
                raw_text = await self.file_adapter.read_text_with_fallback(resolved_path)
                text, hit_count = self._search_text_by_keyword(raw_text, resolved_key, kw, limit)
                if hit_count == 0:
                    refunded = hasattr(self.runtime, "refund_archive_tool_call") and self.runtime.refund_archive_tool_call(event)
                    if refunded:
                        return text + "（未消耗正式读取次数，可更换更短的关键词或改读其他文件。）"
                    return text
                strategy = f"KEYWORD({kw[:40]})"
            elif is_modlist_file:
                text = await self.file_adapter.read_text_with_fallback(resolved_path)
                strategy = "RAW_MODLIST"
            else:
                text, strategy = await self.extraction_domain.extract_path_by_strategy(
                    resolved_path,
                    self.file_adapter.read_text_with_fallback,
                    run_id="read_archive_file",
                )
        except Exception as exc:
            logger.warning(f"[mc_log][tool] 提取归档文件失败: path={resolved_path}, err={exc}")
            return f"读取 `{resolved_key}` 失败：{exc}"
        if is_launcher_log and not kw:
            text = self._isolate_latest_launcher_session(text)
        # For secondary logs (e.g. latest.log / pre-crash output), also rescue mod-version lines matching primary crash tokens
        if not is_modlist_file and not kw and hasattr(self.runtime, "get_active_primary_content"):
            primary_txt = self.runtime.get_active_primary_content(event)
            if primary_txt:
                try:
                    raw_secondary = await self.file_adapter.read_text_with_fallback(resolved_path)
                    mod_clues = self._extract_related_mod_versions(primary_txt, raw_secondary, existing_text=text)
                    if mod_clues:
                        text = text.rstrip() + "\n\n--- [与主日志关联的模组版本线索] ---\n" + "\n".join(mod_clues)
                except Exception:
                    pass
        text = self.privacy_service.guard_for_llm(text)
        if len(text) > limit:
            if is_launcher_log:
                head_len = min(1500, limit // 4)
                tail_len = max(500, limit - head_len - 60)
                text = (
                    text[:head_len].rstrip()
                    + "\n...[已省略更早的历史启动会话，保留最近一次启动会话尾部]...\n"
                    + text[-tail_len:].lstrip()
                )
            else:
                head_len = int(limit * 0.45)
                tail_len = max(500, limit - head_len - 80)
                text = (
                    text[:head_len].rstrip()
                    + "\n...[中间内容已省略，以下保留文件尾部核心片段]...\n"
                    + text[-tail_len:].lstrip()
                )
        if not text.strip():
            refunded = hasattr(self.runtime, "refund_archive_tool_call") and self.runtime.refund_archive_tool_call(event)
            note = "（未消耗正式读取次数）" if refunded else ""
            return f"`{resolved_key}` 未提取到有效日志内容{note}。"
        logger.info(
            f"[mc_log][tool] read_archive_file 命中: file={resolved_key}, strategy={strategy}, raw_bytes={len(raw)}, returned_chars={len(text)}"
        )
        if hasattr(self.runtime, "record_archive_tool_excerpt"):
            self.runtime.record_archive_tool_excerpt(event, resolved_key, text)
        return self.http_adapter.tool_response_sanitize(
            f"归档文件 `{resolved_key}` 内容（提取策略：{strategy}）:\n{text}",
            "read_archive_file",
            reference_only=False,
            max_chars=limit + 400,
            strip_html_tags=False,
        )

    @staticmethod
    def _search_text_by_keyword(raw_text: str, file_key: str, keyword: str, limit: int) -> tuple[str, int]:
        terms = [t.strip() for t in keyword.split("|") if t.strip()][:3]
        if not terms:
            return f"关键词 `{keyword}` 无效。", 0
        pattern = re.compile("|".join(re.escape(t) for t in terms), re.I)
        lines = raw_text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
        total = len(lines)
        hits = [idx for idx, ln in enumerate(lines) if pattern.search(ln)]
        if not hits:
            return f"在 `{file_key}` 中未找到包含 `{keyword}` 的行（共 {total} 行）。", 0
        selected_hits = hits if len(hits) <= 35 else (hits[:5] + hits[-30:])
        # Merge ±3 line context windows
        windows: list[tuple[int, int]] = []
        for h in selected_hits:
            lo = max(0, h - 3)
            hi = min(total, h + 4)
            if windows and lo <= windows[-1][1] + 1:
                windows[-1] = (windows[-1][0], max(windows[-1][1], hi))
            else:
                windows.append((lo, hi))
        out = [f"在 `{file_key}` 共 {total} 行中命中 {len(hits)} 处（展示 {len(selected_hits)} 处及上下 3 行上下文）："]
        cur_len = len(out[0])
        for w_idx, (lo, hi) in enumerate(windows):
            if w_idx > 0:
                sep = f"...[跳过 {lo - windows[w_idx - 1][1]} 行]..."
                out.append(sep)
                cur_len += len(sep) + 1
            for i in range(lo, hi):
                entry = f"L{i + 1}: {lines[i]}"
                if cur_len + len(entry) + 1 > limit:
                    out.append("...[命中内容已达字符上限]...")
                    return "\n".join(out), len(hits)
                out.append(entry)
                cur_len += len(entry) + 1
        return "\n".join(out), len(hits)

    @staticmethod
    def _isolate_latest_launcher_session(text: str) -> str:
        lines = text.replace("\r\n", "\n").splitlines()
        if len(lines) < 30:
            return text
        session_starts = [idx for idx, ln in enumerate(lines) if LAUNCHER_SESSION_START_RE.search(ln)]
        if len(session_starts) < 2:
            return text
        last_start = session_starts[-1]
        tail_lines = lines[last_start:]
        if sum(len(ln) for ln in tail_lines) < 160:
            return text
        header = lines[: min(3, session_starts[0] + 1)]
        if last_start <= len(header):
            return text
        return (
            "\n".join(header)
            + f"\n...[已自动跳过更早的历史启动会话（共 {len(session_starts) - 1} 次），以下为最近一次启动会话]...\n"
            + "\n".join(tail_lines)
        )

    def _extract_related_mod_versions(
        self,
        primary_text: str,
        raw_secondary: str,
        existing_text: str = "",
        max_items: int = 12,
    ) -> list[str]:
        """Rescue mod-version lines from a secondary archive log for mod IDs referenced in the primary crash."""
        stop = {
            "java", "lang", "util", "net", "com", "org", "minecraft", "client", "server", "mods",
            "forge", "neoforge", "fabric", "mixin", "mixins", "error", "exception", "thread",
            "render", "main", "init", "core", "api", "impl", "common", "world", "level", "entity",
            "block", "item", "system", "details", "stacktrace", "caused", "transformer", "bootstrap",
            "crash", "report", "version", "file", "line", "method", "class", "object", "string",
            "void", "null", "true", "false", "info", "warn", "debug", "fatal", "loading", "loader",
        }
        # Collect candidate mod tokens from the crash head / stacktrace (top 4000 chars of primary extracted text)
        head = primary_text[:4000].lower()
        tokens: set[str] = set()
        for tok in re.findall(r"[a-z][a-z0-9_-]{3,32}", head):
            if tok not in stop:
                tokens.add(tok)
                nodash = tok.replace("-", "").replace("_", "")
                if len(nodash) >= 4:
                    tokens.add(nodash)
        if not tokens:
            return []
        existing_low = existing_text.lower()
        clues: list[str] = []
        seen: set[str] = set()
        neo_mod_re = re.compile(r"^\s+(.+?)\s+([0-9][^\s()]*)\s+\(([a-z0-9_-]{2,40})\)\s*$", re.I)
        fab_mod_re = re.compile(r"^\s*-\s+([a-z0-9_-]{2,36})\s+([0-9][^\s]*)", re.I)
        found_jar_re = re.compile(r'Found\s+mod\s+file\s+"([^"]+\.jar)"|Found\s+mod\s+file\s+([^\s\]]+\.jar)', re.I)
        for line in raw_secondary.replace("\r\r\n", "\n").replace("\r\n", "\n").splitlines():
            if len(clues) >= max_items:
                break
            stripped = line.strip()
            if not stripped:
                continue
            matched_line = None
            m_neo = neo_mod_re.match(line)
            if m_neo:
                mid = m_neo.group(3).lower()
                if mid in tokens or mid.replace("-", "").replace("_", "") in tokens:
                    matched_line = stripped
            if matched_line is None:
                m_fab = fab_mod_re.match(line)
                if m_fab:
                    mid = m_fab.group(1).lower()
                    if mid in tokens or mid.replace("-", "").replace("_", "") in tokens:
                        matched_line = stripped
            if matched_line is None and "|" in stripped and ".jar" in stripped.lower():
                cols = [c.strip().lower() for c in stripped.split("|") if c.strip()]
                if len(cols) >= 4 and cols[2] in tokens:
                    matched_line = stripped
            if matched_line is None:
                m_jar = found_jar_re.search(stripped)
                if m_jar:
                    jar_raw = m_jar.group(1) or m_jar.group(2) or ""
                    jar_name = jar_raw.lower()
                    jar_tokens = re.findall(r"[a-z][a-z0-9_]{3,32}", jar_name)
                    if any(jt in tokens for jt in jar_tokens):
                        matched_line = f"Found mod file: {jar_raw}"
            if matched_line:
                key = matched_line.lower()
                if key not in seen and key not in existing_low:
                    seen.add(key)
                    clues.append(matched_line)
        return clues

    @staticmethod
    def _format_file_size(num_bytes: int) -> str:
        if num_bytes < 1024:
            return f"{num_bytes} B"
        if num_bytes < 1024 * 1024:
            return f"{num_bytes / 1024:.1f} KB"
        return f"{num_bytes / (1024 * 1024):.1f} MB"

    def build_available_files_prompt_block(
        self,
        files: list[str],
        file_map: dict | None = None,
        primary_source: str = "",
        auto_linked: set[str] | list[str] | None = None,
    ) -> str:
        limit = max(0, int(self._cfg().get("read_archive_file_limit", 1)))
        if not files:
            return "【可用归档文件列表】\n当前任务无可读取的压缩包文件；不要调用 `read_archive_file`。"
        primary_norm = str(primary_source or "").replace("\\", "/").strip().lower()
        linked_set = {str(x or "").replace("\\", "/").strip().lower() for x in (auto_linked or []) if str(x or "").strip()}
        clipped = files[:120]
        lines: list[str] = []
        for name in clipped:
            norm = str(name or "").replace("\\", "/").strip().lower()
            tags: list[str] = []
            size_str = ""
            if file_map and name in file_map:
                try:
                    p = file_map[name]
                    if p.exists():
                        sz = p.stat().st_size
                        size_str = f" ({self._format_file_size(sz)})"
                        if sz == 0:
                            tags.append("空文件-勿读")
                        elif sz >= 256 * 1024 and norm.endswith((".log", ".txt")):
                            tags.append("大文件-建议传keyword")
                except OSError:
                    pass
            is_primary = bool(
                primary_norm
                and (norm == primary_norm if "/" in primary_norm else norm.rsplit("/", 1)[-1] == primary_norm)
            )
            if is_primary:
                tags.insert(0, "主日志-无需重读")
            elif norm in linked_set:
                tags.insert(0, "已自动联动-可用keyword深搜")
            tag_suffix = f" [{'；'.join(tags)}]" if tags else ""
            lines.append(f"- {name}{size_str}{tag_suffix}")
        if len(files) > len(clipped):
            lines.append(f"- ...(其余 {len(files) - len(clipped)} 个文件已省略)")
        return (
            "【可用归档文件列表】\n"
            f"如需补充证据，可调用工具 `read_archive_file(file_path, max_chars, keyword)` 按正常日志提取策略（或指定 `keyword` 定向检索）读取文件；本次最多可调用 {limit} 次，且单次只能读取 1 个文件（keyword 0 命中、空文件及误读主文件不扣正式次数）。\n"
            "仅当当前已提供日志内容不足以支撑定位结论时才调用该工具。若当前日志已能定位问题，请不要调用工具。\n"
            "禁止读取当前主分析日志文件或已自动联动文件（避免重复读取）。\n"
            + "\n".join(lines)
        )
