from __future__ import annotations

import asyncio
import json
import re

import aiohttp
from astrbot.api import logger


ANALYZE_SECTION_ORDER = ("核心问题", "关键证据", "解决步骤", "补充确认")
NETWORK_SEARCH_NOTICE = "请注意，以下部分信息来源于网络搜索，仅供参考，请谨慎判断其准确性。"


class AnalysisService:
    def __init__(self, context, config_manager, runtime, prompt_manager, tool_registry, metrics_service, token_stats=None):
        self.context = context
        self.config_manager = config_manager
        self.runtime = runtime
        self.prompt_manager = prompt_manager
        self.tool_registry = tool_registry
        self.metrics_service = metrics_service
        self.token_stats = token_stats

    def _cfg(self):
        return self.config_manager.get()

    async def _record_token_usage(self, llm_resp, event, source: str = "analysis"):
        """从 LLMResponse.usage 提取 token 用量并记录。"""
        if self.token_stats is None:
            return
        usage = getattr(llm_resp, "usage", None)
        if usage is None:
            return
        try:
            input_tokens = int(getattr(usage, "input", 0) or 0)
            output_tokens = int(getattr(usage, "output", 0) or 0)
        except Exception:
            return
        if input_tokens == 0 and output_tokens == 0:
            return
        uid = str(event.get_sender_id() or "")
        session_id = str(getattr(event, "unified_msg_origin", "") or getattr(event, "session_id", "") or "")
        try:
            await self.token_stats.record(uid, session_id, input_tokens, output_tokens, source)
        except Exception as exc:
            logger.warning(f"[mc_log] 记录分析 token 用量失败: {exc}")

    def is_retryable_api_error(self, exc: Exception) -> bool:
        if isinstance(exc, aiohttp.ClientResponseError):
            status = int(getattr(exc, "status", 0) or 0)
            return status == 429 or 500 <= status <= 599

        text = str(exc or "").lower()
        if not text:
            return False
        patterns = (
            " 429",
            " 500",
            " 502",
            " 503",
            " 504",
            "status code: 429",
            "status code: 500",
            "status code: 502",
            "status code: 503",
            "status code: 504",
            "rate limit",
            "too many requests",
            "service unavailable",
            "server error",
            "internal server error",
            "bad gateway",
            "gateway timeout",
            "overloaded",
            "temporarily unavailable",
            "upstream",
            "candidate.content.parts 为空",
            "candidate.content.parts empty",
        )
        return any(pattern in text for pattern in patterns)

    async def call_with_api_retry(self, call_name: str, coro_factory, run_id: str = "", deadline: float | None = None, response_validator=None):
        tries = max(1, int(self._cfg().get("api_retry_limit", 1)) + 1)
        last_exc = None
        for idx in range(tries):
            self.runtime.ensure_not_timed_out(deadline, run_id=run_id, stage=f"{call_name}_try_{idx + 1}")
            try:
                resp = await coro_factory()
                if response_validator:
                    ok, reason = response_validator(resp)
                    if not ok:
                        if idx >= tries - 1:
                            raise RuntimeError(f"{call_name} invalid response: {reason}")
                        delay = min(0.4 * (2**idx), 2.0)
                        time_left = self.runtime.time_left(deadline)
                        if time_left <= 0:
                            raise TimeoutError("global timeout reached during api retry")
                        sleep_sec = min(delay, max(0.0, time_left - 0.05))
                        logger.warning(f"[mc_log][{run_id}] {call_name} 返回空内容，准备重试 {idx + 1}/{tries - 1}: {reason}")
                        if sleep_sec > 0:
                            await asyncio.sleep(sleep_sec)
                        continue
                return resp
            except Exception as exc:
                last_exc = exc
                is_retryable = self.is_retryable_api_error(exc)
                if not is_retryable or idx >= tries - 1:
                    raise
                delay = min(0.4 * (2**idx), 2.0)
                time_left = self.runtime.time_left(deadline)
                if time_left <= 0:
                    raise TimeoutError("global timeout reached during api retry") from exc
                sleep_sec = min(delay, max(0.0, time_left - 0.05))
                logger.warning(f"[mc_log][{run_id}] {call_name} 服务端异常，准备重试 {idx + 1}/{tries - 1}: {exc}")
                if sleep_sec > 0:
                    await asyncio.sleep(sleep_sec)
        if last_exc:
            raise last_exc
        raise RuntimeError(f"{call_name} failed without exception")

    def extract_llm_text_with_diag(self, llm_resp) -> tuple[str, dict]:
        text = str(getattr(llm_resp, "completion_text", "") or "").strip()
        diag = {"resp_type": type(llm_resp).__name__, "completion_len": len(text)}

        candidates = getattr(llm_resp, "candidates", None)
        if isinstance(candidates, list):
            diag["candidate_count"] = len(candidates)
            fallback_parts: list[str] = []
            for cand in candidates[:4]:
                content = cand.get("content") if isinstance(cand, dict) else getattr(cand, "content", None)
                parts = content.get("parts") if isinstance(content, dict) else getattr(content, "parts", None)
                if isinstance(parts, list):
                    for part in parts:
                        if isinstance(part, str):
                            part_text = part
                        elif isinstance(part, dict):
                            part_text = str(part.get("text") or part.get("content") or "")
                        else:
                            part_text = str(getattr(part, "text", "") or getattr(part, "content", "") or "")
                        if part_text.strip():
                            fallback_parts.append(part_text.strip())
                content_text = content.get("text") if isinstance(content, dict) else getattr(content, "text", "")
                if isinstance(content_text, str) and content_text.strip():
                    fallback_parts.append(content_text.strip())
                cand_text = cand.get("text") if isinstance(cand, dict) else getattr(cand, "text", "")
                if isinstance(cand_text, str) and cand_text.strip():
                    fallback_parts.append(cand_text.strip())
            merged = "\n".join(fallback_parts).strip()
            diag["candidates_fallback_len"] = len(merged)
            if not text and merged:
                text = merged
            first = candidates[0] if candidates else None
            if first is not None:
                diag["candidate_finish_reason"] = first.get("finish_reason") if isinstance(first, dict) else getattr(first, "finish_reason", None)
                diag["candidate_block_reason"] = first.get("block_reason") if isinstance(first, dict) else getattr(first, "block_reason", None)

        if not text:
            for attr in ("text", "output_text"):
                value = getattr(llm_resp, attr, None)
                if isinstance(value, str) and value.strip():
                    text = value.strip()
                    diag[f"{attr}_len"] = len(text)
                    break
        diag["final_text_len"] = len(text)
        return text, diag

    def validate_llm_response_not_empty(self, llm_resp, run_id: str, stage: str) -> tuple[bool, str]:
        text, diag = self.extract_llm_text_with_diag(llm_resp)
        if text:
            return True, "ok"
        logger.warning(
            f"[mc_log][{run_id}] {stage} LLM响应为空(candidate.content.parts可能为空): {json.dumps(diag, ensure_ascii=False)}"
        )
        return False, "empty_text_parts"

    def match_analyze_section_heading(self, line: str) -> tuple[str, str] | None:
        stripped = str(line or "").strip()
        if not stripped:
            return None
        stripped = re.sub(r"^\s{0,3}#{1,6}\s*", "", stripped)
        stripped = stripped.replace("**", "").strip("`_ \t")
        pattern = "|".join(re.escape(title) for title in ANALYZE_SECTION_ORDER)
        match = re.match(rf"^({pattern})\s*(?:[:：]\s*(.*))?$", stripped)
        if not match:
            return None
        return match.group(1), (match.group(2) or "").strip()

    def looks_like_extra_heading(self, line: str) -> bool:
        stripped = str(line or "").strip()
        if not stripped:
            return False
        if re.match(r"^\s{0,3}#{1,6}\s+\S+", stripped):
            return True
        stripped = stripped.replace("**", "").strip("`_ \t")
        if self.match_analyze_section_heading(stripped):
            return False
        if re.match(r"^[\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9 _/（）()【】\-]{1,24}\s*[:：]\s*$", stripped):
            return True
        return bool(
            re.match(
                r"^(?:免责声明|额外说明|补充说明|注意事项|更多建议|总结|结论|分析过程|补充约束)\s*[:：]",
                stripped,
                re.I,
            )
        )

    def cap_section_lines(self, title: str, lines: list[str]) -> list[str]:
        cleaned = [line.rstrip() for line in lines]
        while cleaned and not cleaned[0].strip():
            cleaned.pop(0)
        while cleaned and not cleaned[-1].strip():
            cleaned.pop()

        if title == "核心问题":
            for line in cleaned:
                if line.strip():
                    return [line.strip()]
            return []

        limit = 4 if title in ("关键证据", "解决步骤", "补充确认") else 8
        kept: list[str] = []
        non_empty = 0
        for line in cleaned:
            if not line.strip():
                if kept and kept[-1].strip():
                    kept.append("")
                continue
            non_empty += 1
            if non_empty > limit:
                break
            kept.append(line.strip())
        while kept and not kept[-1].strip():
            kept.pop()
        return kept

    def normalize_analyze_output(self, text: str) -> str:
        raw = str(text or "").strip()
        if not raw:
            return ""

        lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        has_network_notice = any("网络搜索" in line and "仅供参考" in line for line in lines)
        sections = {title: [] for title in ANALYZE_SECTION_ORDER}
        current: str | None = None
        found_section = False

        for line in lines:
            if line.strip().startswith("```"):
                continue
            matched = self.match_analyze_section_heading(line)
            if matched:
                current, inline_content = matched
                found_section = True
                if inline_content:
                    sections[current].append(inline_content)
                continue
            if not found_section:
                continue
            if self.looks_like_extra_heading(line):
                # Never allow an accidental colon-terminated line or subheading to wipe out an empty 核心问题 body
                if current == "核心问题" and not any(x.strip() for x in sections["核心问题"]):
                    sections[current].append(line)
                    continue
                current = None
                continue
            if current:
                if "网络搜索" in line and "仅供参考" in line:
                    continue
                sections[current].append(line)

        if not found_section:
            return raw

        blocks: list[str] = []
        for title in ANALYZE_SECTION_ORDER:
            blocks.append(f"{title}：")
            blocks.extend(self.cap_section_lines(title, sections[title]))
            blocks.append("")
        if has_network_notice:
            blocks.append(NETWORK_SEARCH_NOTICE)

        normalized = "\n".join(blocks).strip()
        return normalized or raw

    def parse_analyze_sections(self, text: str) -> dict[str, list[str]]:
        sections: dict[str, list[str]] = {title: [] for title in ANALYZE_SECTION_ORDER}
        raw = str(text or "").strip()
        if not raw:
            return sections
        current: str | None = None
        for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            if line.strip().startswith("```"):
                continue
            matched = self.match_analyze_section_heading(line)
            if matched:
                current, inline_content = matched
                if inline_content:
                    sections[current].append(inline_content)
                continue
            if current and line.strip():
                if "网络搜索" in line and "仅供参考" in line:
                    continue
                sections[current].append(line.strip())
        return sections

    def validate_refined_report(self, draft_report: str, refined_report: str) -> tuple[bool, str]:
        if not refined_report.startswith("核心问题："):
            return False, "missing_core_heading"
        draft_sections = self.parse_analyze_sections(draft_report)
        refined_sections = self.parse_analyze_sections(refined_report)
        if not refined_sections["核心问题"]:
            return False, "empty_core"
        for title in ("关键证据", "解决步骤", "补充确认"):
            if draft_sections[title] and not refined_sections[title]:
                return False, f"missing_section:{title}"
        id_re = re.compile(r"(?<![A-Za-z0-9_])E([1-9]\d*)(?![A-Za-z0-9_])")
        refined_defined = set(id_re.findall("\n".join(refined_sections["关键证据"])))
        refined_cited = set(id_re.findall("\n".join(refined_sections["解决步骤"])))
        draft_defined = set(id_re.findall("\n".join(draft_sections["关键证据"])))
        draft_cited = set(id_re.findall("\n".join(draft_sections["解决步骤"])))
        if refined_cited and not refined_defined:
            return False, "unanchored_evidence_refs"
        if draft_defined and draft_cited and not refined_defined:
            return False, "dropped_evidence_labels"
        draft_dangling = draft_cited - draft_defined
        refined_dangling = refined_cited - refined_defined
        new_dangling = refined_dangling - draft_dangling
        if new_dangling:
            ids = ",".join(f"E{item}" for item in sorted(new_dangling, key=int))
            return False, f"dangling_evidence_refs:{ids}"
        return True, ""

    async def analyze_with_llm(
        self,
        event,
        source_name: str,
        strategy: str,
        content: str,
        available_archive_files: list[str] | None,
        analyze_provider_id: str,
        run_id: str = "",
        deadline: float | None = None,
    ) -> str | None:
        toolset = self.tool_registry.build_toolset(["search_mc_sites", "read_archive_file", "check_mod_fix_status"])
        if hasattr(self.runtime, "set_active_primary_content"):
            self.runtime.set_active_primary_content(event, content)
        system_prompt = self.prompt_manager.get_prompt("analyze_system")
        analyze_user_tpl = self.prompt_manager.get_prompt("analyze_user")
        if not system_prompt or not analyze_user_tpl:
            logger.error("[mc_log] 最终分析失败：分析提示词缺失")
            return None
        user_prompt = self.prompt_manager.render_prompt(
            analyze_user_tpl,
            {
                "source_name": source_name,
                "strategy": strategy,
                "content": content,
                "available_files": "\n".join(available_archive_files or []),
            },
        )
        active_file_map = (
            self.runtime.get_active_archive_file_map(event)
            if hasattr(self.runtime, "get_active_archive_file_map")
            else None
        )
        active_auto_linked = (
            self.runtime.get_active_auto_linked_files(event)
            if hasattr(self.runtime, "get_active_auto_linked_files")
            else set()
        )
        user_prompt = user_prompt + "\n\n" + self.tool_registry.build_available_files_prompt_block(
            available_archive_files or [],
            file_map=active_file_map,
            primary_source=source_name,
            auto_linked=active_auto_linked,
        )
        tool_failed = False
        tool_failure_reason = ""
        tool_names = []
        if toolset:
            try:
                tool_names = [tool.name for tool in toolset.tools]
            except Exception:
                tool_names = []
        logger.info(
            f"[mc_log][{run_id}] 最终分析请求: provider={analyze_provider_id}, "
            f"system_chars={len(system_prompt)}, prompt_chars={len(user_prompt)}, "
            f"tools={tool_names}, max_steps={self._cfg()['max_tool_calls']}, archive_files={len(available_archive_files or [])}"
        )
        try:
            timeout_sec = min(float(self._cfg()["analyze_llm_timeout_sec"]), max(0.1, self.runtime.time_left(deadline)))
            llm_resp = None
            try:
                llm_resp = await asyncio.wait_for(
                    self.call_with_api_retry(
                        call_name="analyze_tool_loop_agent",
                        run_id=run_id,
                        deadline=deadline,
                        response_validator=lambda response: self.validate_llm_response_not_empty(
                            response,
                            run_id=run_id,
                            stage="analyze",
                        ),
                        coro_factory=lambda: self.context.tool_loop_agent(
                            event=event,
                            chat_provider_id=analyze_provider_id,
                            system_prompt=system_prompt,
                            prompt=user_prompt,
                            tools=toolset,
                            max_steps=self._cfg()["max_tool_calls"],
                            tool_call_timeout=self._cfg()["tool_timeout_sec"],
                        ),
                    ),
                    timeout=timeout_sec,
                )
                await self._record_token_usage(llm_resp, event, "analysis")
            except Exception as exc:
                tool_failed = True
                tool_failure_reason = str(exc)
                logger.warning(f"[mc_log][{run_id}] 工具循环失败，准备降级为无工具分析: {exc}")
                llm_resp = None

            if llm_resp is None:
                tool_note = "【工具状态】本次工具调用失败或超时；禁止依赖工具补全或臆测，仅基于日志证据给出最稳妥的低风险建议。"
                fallback_prompt = user_prompt + "\n\n" + tool_note
                llm_resp = await asyncio.wait_for(
                    self.call_with_api_retry(
                        call_name="analyze_llm_generate_fallback",
                        run_id=run_id,
                        deadline=deadline,
                        response_validator=lambda response: self.validate_llm_response_not_empty(
                            response,
                            run_id=run_id,
                            stage="analyze_fallback",
                        ),
                        coro_factory=lambda: self.context.llm_generate(
                            chat_provider_id=analyze_provider_id,
                            system_prompt=system_prompt,
                            prompt=fallback_prompt,
                        ),
                    ),
                    timeout=timeout_sec,
                )
                await self._record_token_usage(llm_resp, event, "analysis_fallback")
            text, diag = self.extract_llm_text_with_diag(llm_resp)
            text = text.strip()
            if text:
                suspect_reason = self.metrics_service.detect_suspect_analyze_text(text)
                if suspect_reason:
                    logger.warning(f"[mc_log][{run_id}] 最终分析返回疑似异常占位文本，触发无工具重试: reason={suspect_reason}")
                    fallback_prompt = (
                        user_prompt
                        + "\n\n"
                        + "【工具状态】上一次模型响应疑似异常占位文本；请忽略该异常信息，不要转述内部报错。"
                        "仅基于日志证据输出结构化结论；若证据不足请标注 UNCERTAIN。"
                    )
                    try:
                        fallback_resp = await asyncio.wait_for(
                            self.call_with_api_retry(
                                call_name="analyze_llm_generate_suspect_retry",
                                run_id=run_id,
                                deadline=deadline,
                                response_validator=lambda response: self.validate_llm_response_not_empty(
                                    response,
                                    run_id=run_id,
                                    stage="analyze_suspect_retry",
                                ),
                                coro_factory=lambda: self.context.llm_generate(
                                    chat_provider_id=analyze_provider_id,
                                    system_prompt=system_prompt,
                                    prompt=fallback_prompt,
                                ),
                            ),
                            timeout=timeout_sec,
                        )
                        await self._record_token_usage(fallback_resp, event, "analysis_retry")
                        fb_text, _ = self.extract_llm_text_with_diag(fallback_resp)
                        fb_text = fb_text.strip()
                        if fb_text:
                            logger.info(f"[mc_log][{run_id}] 疑似异常占位文本重试成功: chars={len(fb_text)}")
                            text = fb_text
                    except Exception as fb_exc:
                        logger.warning(f"[mc_log][{run_id}] 疑似异常占位文本重试失败，保留原结果: {fb_exc}")
                normalized_text = self.normalize_analyze_output(text)
                if normalized_text != text:
                    logger.info(f"[mc_log][{run_id}] 最终分析输出已按固定结构裁剪: before={len(text)}, after={len(normalized_text)}")
                    text = normalized_text
                if (
                    self._cfg().get("enable_self_verification", True)
                    and text.startswith("核心问题：")
                    and self.runtime.time_left(deadline) > 10.0
                ):
                    text = await self._self_verify_report(
                        event=event,
                        source_name=source_name,
                        content=content,
                        draft_report=text,
                        analyze_provider_id=analyze_provider_id,
                        run_id=run_id,
                        deadline=deadline,
                    )
                used_external_tools = bool(
                    self.runtime.get_external_tool_excerpts(event)
                    if hasattr(self.runtime, "get_external_tool_excerpts")
                    else []
                )
                if used_external_tools and text.startswith("核心问题：") and NETWORK_SEARCH_NOTICE not in text:
                    text = text.rstrip() + "\n\n" + NETWORK_SEARCH_NOTICE
                logger.info(f"[mc_log][{run_id}] 最终分析返回: chars={len(text)}")
                if tool_failed:
                    logger.info(f"[mc_log][{run_id}] 工具失败降级原因: {tool_failure_reason}")
                return text
            logger.error(f"[mc_log][{run_id}] 最终分析失败：LLM返回空内容, diag={json.dumps(diag, ensure_ascii=False)}")
        except asyncio.TimeoutError:
            logger.error(f"[mc_log][{run_id}] 最终分析LLM超时: {self._cfg()['analyze_llm_timeout_sec']}s")
            if self.runtime.time_left(deadline) <= 0:
                raise TimeoutError("global timeout reached during analyze")
        except Exception as exc:
            logger.error(f"[mc_log][{run_id}] 最终分析LLM异常: {exc}", exc_info=True)
        return None

    async def _self_verify_report(
        self,
        event,
        source_name: str,
        content: str,
        draft_report: str,
        analyze_provider_id: str,
        run_id: str = "",
        deadline: float | None = None,
    ) -> str:
        """Pass-2 evidence-grounding audit using the same LLM to catch over-claims and tool-output misses."""
        had_network_notice = NETWORK_SEARCH_NOTICE in draft_report
        excerpts = (
            self.runtime.get_archive_tool_excerpts(event)
            if hasattr(self.runtime, "get_archive_tool_excerpts")
            else []
        )
        ext_excerpts = (
            self.runtime.get_external_tool_excerpts(event)
            if hasattr(self.runtime, "get_external_tool_excerpts")
            else []
        )
        if ext_excerpts:
            had_network_notice = True
        auto_linked_files = re.findall(
            r"---\s*\[归档联动补充:\s*([^\]]+?)\s+前置核心报错\]\s*---",
            content,
        )
        extra_blocks = []
        evidence_was_truncated = False
        for fname, snippet in excerpts:
            if "...[中间内容已省略" in snippet:
                evidence_was_truncated = True
            extra_blocks.append(f"--- [已读取附加归档文件: {fname}] ---\n{snippet}")
        ext_blocks = []
        for label, snippet in ext_excerpts:
            ext_blocks.append(f"--- [外部联网核验工具结果: {label}] ---\n{snippet}")
        if len(content) > 80000:
            evidence_was_truncated = True
            evidence_blob = (
                content[:45000].rstrip()
                + "\n\n...[中间内容已省略，以下保留尾部系统详情与后续异常]...\n\n"
                + content[-35000:].lstrip()
            )
        else:
            evidence_blob = content
        if extra_blocks:
            evidence_blob = evidence_blob + "\n\n" + "\n\n".join(extra_blocks)
        if ext_blocks:
            evidence_blob = (
                evidence_blob
                + "\n\n【外部联网工具返回参考（仅供核对修复版本与社区线索，不可混同为本地日志或附加归档文件）】\n"
                + "\n\n".join(ext_blocks)
            )

        verify_system = (
            "你是 Minecraft 崩溃诊断严格审校员。请对照原始提取日志与（如有）已读取的附加归档内容，审校并修订初稿报告，消除超证据断言、漏读与自相矛盾。\n"
            "必须逐条检查并修正：\n"
            "1. 反超证据断言与忠实引用：删除或收敛一切日志未直接证明的因果断定（包括把原生/图形/OOM/缺类崩溃硬定为单一模组第一责任、无直接证据断定堆内存上限挤压非堆内存、把非致命网络/资源警告写成崩溃根因、把相邻日志行直接等同于已证实元凶、或断定缺失类必然源于文件未安装而非版本/兼容冲突）；若原文报错明确给出并列可能（如 `A or B`）或原生栈在 `jvm.dll` 下方还包含 `ucrtbase.dll`/`KERNEL32.DLL`/`ntdll.dll` 等系统 DLL 帧，必须如实完整保留，严禁擅自简化为单一情形或写“Native frames 全为 jvm.dll”；提取文本中形如 `...[提取器已折叠/已省略/已截断]...` 的标记是提取器压缩所致，绝不可误称为“原始日志未记录/未知”；涉及语法/URI 报错且带位置索引（如 `at index N`）时，严格对应实际非法字符，不得无依据断言中文或空格非法；无法证实的成因须标为“待核实可能”或将核心问题标为 `UNCERTAIN`。\n"
            "2. 反漏读与证据来源核对：严格核对主日志与已读取的附加归档内容（含显卡/驱动、模组具体版本、启动器窗口状态与进程返回值/退出码、前置已安装与缺前置矛盾等），若日志已明确提供则必须如实写入，并删除“补充确认”中重复索要或“日志未提供”的说法；注意区分启动器历史旧会话日志与当前崩溃实例；若本次并未读取任何附加归档文件，严禁在报告中出现“从附加归档确认/已核对附加归档”等虚假来源表述；若下方附有外部联网工具（`search_mc_sites`/`check_mod_fix_status`）结果，可用于核对初稿引用的修复版本与社区线索，但不得将外部工具结论误称为本地日志或附加归档内容。\n"
            "3. 区分阻断项与步骤优先级：仅在模组加载/依赖校验阶段明确导致启动中止的才可称为“阻断项”；若某错误发生后游戏/加载流程仍继续向后运行，只属于独立前期非致命异常，不得称其为独立阻断项。严禁仅凭模组 jar 文件名中含 `neoforge`/`fabric` 字样就断定存在跨加载器不兼容。解决步骤必须按证据强度与影响面排序：直接出现在崩溃堆栈/注册表校验中的致命异常与 Mixin、核心基础组件与加载器核查永远排在首位，次要单模组附带警告或无直接异常支撑的环境猜想不可排在前面。\n"
            "4. 证据编号、参数与高风险严谨性：`解决步骤` 中引用的所有 `E?` 编号必须全部在 `关键证据`（最多4条）中真实存在，禁止引用不存在的 E5/E6；严禁把启动器 `<版本名>.json` 元数据清单当成崩溃报告；涉及删除/清除实体、区块或修改存档的步骤必须明确要求先备份存档；若建议切换 Java 版本对照测试，须提醒同步检查当前 JVM 参数是否含仅限新版 Java 的专有开关；多依赖约束须保留完整推荐版本及所有独立阻断项；若日志同时存在独立的早期异常与后期原生崩溃，须分别客观说明，不强行串联因果。\n"
            "5. 严格保持 4 段固定输出结构（`核心问题：`、`关键证据：`、`解决步骤：`、`补充确认：`），不要使用 `#`、代码块或额外说明；四个段落均不可留空（若确实无需补充确认，可在 `补充确认：` 下写“无”）；每条步骤保留依据（E?）、可逆性、风险等级和端区分。若初稿已准确无误，可直接输出精炼一致的最终版本。"
        )
        if extra_blocks and auto_linked_files:
            evidence_header = (
                f"【主日志（含自动联动归档文件: {', '.join(auto_linked_files)}）与已读取附加归档证据】"
            )
        elif auto_linked_files:
            evidence_header = (
                f"【主日志与归档自动联动补充证据（已自动联动读取: {', '.join(auto_linked_files)}）】"
            )
        elif extra_blocks:
            evidence_header = "【主日志与已读取附加归档证据】"
        else:
            evidence_header = (
                "【主日志提取证据（本次未读取任何附加归档文件，严禁在报告中声称读取或核对了附加归档）】"
            )
        trunc_note = (
            "（注：下方标有「中间内容已省略」的区段在初稿分析时完整可见，不得仅因审校视图省略而误删初稿已准确引用的证据。）\n"
            if evidence_was_truncated
            else ""
        )
        verify_prompt = (
            f"主日志文件：`{source_name}`\n\n"
            f"【初稿报告】\n{draft_report}\n\n"
            f"{evidence_header}\n{trunc_note}{evidence_blob}"
        )
        try:
            timeout_sec = min(90.0, max(10.0, self.runtime.time_left(deadline) - 2.0))
            verify_resp = await asyncio.wait_for(
                self.context.llm_generate(
                    chat_provider_id=analyze_provider_id,
                    system_prompt=verify_system,
                    prompt=verify_prompt,
                ),
                timeout=timeout_sec,
            )
            await self._record_token_usage(verify_resp, event, "analysis_verify")
            refined_raw, _ = self.extract_llm_text_with_diag(verify_resp)
            refined_raw = refined_raw.strip()
            if not refined_raw:
                return draft_report
            refined = self.normalize_analyze_output(refined_raw)
            is_valid, reject_reason = self.validate_refined_report(draft_report, refined)
            if not is_valid:
                logger.warning(
                    f"[mc_log][{run_id}] 自审校输出未通过完整性校验({reject_reason})，保留初稿"
                )
                return draft_report
            if had_network_notice and NETWORK_SEARCH_NOTICE not in refined:
                refined = refined.rstrip() + "\n\n" + NETWORK_SEARCH_NOTICE
            logger.info(
                f"[mc_log][{run_id}] 自审校完成: draft={len(draft_report)}, refined={len(refined)}"
            )
            return refined
        except Exception as exc:
            logger.warning(f"[mc_log][{run_id}] 自审校跳过，保留初稿: {exc}")
            return draft_report
