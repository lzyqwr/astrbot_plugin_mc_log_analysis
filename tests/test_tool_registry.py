from __future__ import annotations

import shutil
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from tests.support import DATA_ROOT, FakeContext, FakeEvent, install_astrbot_stubs

install_astrbot_stubs()

from mc_log.adapters.files import FileAdapter
from mc_log.adapters.http_tools import HttpToolAdapter
from mc_log.config import ConfigManager
from mc_log.domain.extraction import ExtractionDomain
from mc_log.domain.metrics import MetricsService
from mc_log.domain.privacy import PrivacyService
from mc_log.runtime import PluginRuntime
from mc_log.services.analysis import AnalysisService, NETWORK_SEARCH_NOTICE
from mc_log.services.tool_registry import ToolRegistry


class DummyPromptManager:
    def __init__(self):
        self.prompts = {
            "analyze_system": "system",
            "analyze_user": "user {{content}}",
        }

    def get_prompt(self, key: str) -> str:
        return self.prompts.get(key, "")

    def render_prompt(self, template: str, values: dict[str, str]) -> str:
        out = template
        for key, value in values.items():
            out = out.replace(f"{{{{{key}}}}}", str(value))
        return out


class ToolRegistryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.case_root = DATA_ROOT / "tool_registry"
        shutil.rmtree(self.case_root, ignore_errors=True)
        self.case_root.mkdir(parents=True, exist_ok=True)
        self.config_manager = ConfigManager({"read_archive_file_limit": 1, "tool_snippet_chars": 5000})
        self.runtime = PluginRuntime()
        self.privacy = PrivacyService()
        self.extraction_domain = ExtractionDomain(self.config_manager.get)
        self.file_adapter = FileAdapter(self.config_manager, self.runtime)
        self.http_adapter = HttpToolAdapter(self.config_manager, self.privacy)
        self.context = FakeContext()
        self.registry = ToolRegistry(
            self.context,
            self.config_manager,
            self.runtime,
            self.file_adapter,
            self.http_adapter,
            self.privacy,
            self.extraction_domain,
        )
        self.event = FakeEvent(message_id="tool-mid")

    async def test_registers_unified_search_tool(self):
        self.registry.register_tools()
        self.assertEqual(set(self.context.tools.keys()), {"search_mc_sites", "read_archive_file", "check_mod_fix_status"})

    async def test_analysis_uses_unified_search_tool(self):
        captured = {}
        self.registry.register_tools()

        async def fake_tool_loop_agent(**kwargs):
            captured["tools"] = [tool.name for tool in kwargs.get("tools").tools]
            return SimpleNamespace(completion_text="分析结果")

        self.context.tool_loop_agent = fake_tool_loop_agent
        service = AnalysisService(
            self.context,
            self.config_manager,
            self.runtime,
            DummyPromptManager(),
            self.registry,
            MetricsService(),
        )

        result = await service.analyze_with_llm(
            event=self.event,
            source_name="latest.log",
            strategy="C",
            content="ERROR test",
            available_archive_files=[],
            analyze_provider_id="provider-a",
        )

        self.assertEqual(result, "分析结果")
        self.assertEqual(captured["tools"], ["search_mc_sites", "read_archive_file", "check_mod_fix_status"])

    async def test_analysis_trims_model_added_sections(self):
        self.registry.register_tools()
        self.context.next_llm_text = "\n".join(
            [
                "好的，我来分析。",
                "",
                "### 核心问题：缺少 Fabric API 导致启动失败",
                "",
                "关键证据：",
                "- E1: ClassNotFoundException: net.fabricmc.fabric.api.event.Event",
                "- E2: Mod foo requires fabric-api",
                "- E3: Loading Minecraft 1.20.1",
                "- E4: Fabric Loader 0.15.11",
                "- E5: 这条应该被裁剪",
                "",
                "解决步骤：",
                "1. 安装匹配版本 Fabric API；依据：E1/E2；可逆：先备份 mods [风险：低] [端：Both]",
                "2. 核对 MC/Loader/模组版本；依据：E3/E4；可逆：记录原版本 [风险：低] [端：Both]",
                "3. 检查客户端和服务端 mods 是否一致；依据：E2；可逆：备份列表 [风险：低] [端：Both]",
                "4. 临时移出 foo 验证；依据：E2；可逆：移回原目录 [风险：中] [端：Both]",
                "5. 这一步应该被裁剪",
                "",
                "补充确认：",
                "- 无",
                "",
                "免责声明：",
                "以上只是模型猜测。",
                "更多建议：",
                "可以随便删除模组。",
                "请注意，以下部分信息来源于网络搜索，仅供参考，请谨慎判断其准确性。",
            ]
        )
        service = AnalysisService(
            self.context,
            self.config_manager,
            self.runtime,
            DummyPromptManager(),
            self.registry,
            MetricsService(),
        )

        result = await service.analyze_with_llm(
            event=self.event,
            source_name="latest.log",
            strategy="C",
            content="ERROR test",
            available_archive_files=[],
            analyze_provider_id="provider-a",
        )

        self.assertTrue(result.startswith("核心问题："))
        self.assertIn("缺少 Fabric API", result)
        self.assertIn(NETWORK_SEARCH_NOTICE, result)
        self.assertNotIn("好的，我来分析", result)
        self.assertNotIn("E5", result)
        self.assertNotIn("5. 这一步", result)
        self.assertNotIn("免责声明", result)
        self.assertNotIn("更多建议", result)

    async def test_search_mc_sites_success_and_dedup(self):
        github_payload = {
            "items": [
                {
                    "html_url": "https://github.com/example/mod/issues/12",
                    "title": "Sodium crash on launch",
                    "body": "Game crashes during launch when Fabric API is missing.",
                    "repository_url": "https://api.github.com/repos/example/mod",
                    "number": 12,
                    "state": "open",
                },
                {
                    "html_url": "https://github.com/example/mod/pull/99",
                    "title": "This PR should be filtered",
                    "body": "pull request body",
                    "repository_url": "https://api.github.com/repos/example/mod",
                    "number": 99,
                    "state": "open",
                    "pull_request": {"url": "https://api.github.com/repos/example/mod/pulls/99"},
                },
            ]
        }
        modrinth_payload = {
            "hits": [
                {
                    "title": "Sodium crash on launch",
                    "slug": "sodium-crash-on-launch",
                    "project_type": "mod",
                    "description": "Duplicate title from Modrinth should be deduped.",
                    "display_categories": ["fabric"],
                    "versions": ["1.20.1", "1.20.2"],
                }
            ]
        }
        forum_html = """
        <html><body>
        <a href="/forums/support/java-edition-support/12345-sodium-crash-on-launch">Sodium crash on launch</a>
        </body></html>
        """

        async def fake_get_json(url, timeout, headers=None):
            if "api.github.com" in url:
                return github_payload
            if "api.modrinth.com" in url:
                return modrinth_payload
            raise AssertionError(f"unexpected url: {url}")

        self.http_adapter.http_get_json = AsyncMock(side_effect=fake_get_json)
        self.http_adapter.http_get_text = AsyncMock(return_value=forum_html)

        result = await self.registry.tool_search_mc_sites(self.event, "sodium crash")

        self.assertIn("[tool:mc_sites]", result)
        self.assertIn("【去重统计】原始结果 2 条，去重后 1 条，移除重复 1 条。", result)
        self.assertIn("【GitHub Issues】成功：原始 1 条，去重后 1 条", result)
        self.assertIn("example/mod#12 [open] Sodium crash on launch", result)
        self.assertIn("also seen in: Modrinth", result)
        self.assertNotIn("Minecraft Forum", result)
        self.assertIn("【Modrinth】成功：原始 1 条，去重后 0 条", result)
        self.assertIn("该站点结果已被更高优先级来源去重。", result)
        self.assertNotIn("This PR should be filtered", result)

    async def test_search_mc_sites_handles_failure_and_empty(self):
        modrinth_payload = {
            "hits": [
                {
                    "title": "FerriteCore fix",
                    "slug": "ferritecore-fix",
                    "project_type": "mod",
                    "description": "Modrinth result survives when others fail.",
                    "display_categories": ["forge"],
                    "versions": ["1.20.1"],
                }
            ]
        }

        async def fake_get_json(url, timeout, headers=None):
            if "api.github.com" in url:
                raise RuntimeError("github offline")
            if "api.modrinth.com" in url:
                return modrinth_payload
            raise AssertionError(f"unexpected url: {url}")

        self.http_adapter.http_get_json = AsyncMock(side_effect=fake_get_json)
        self.http_adapter.http_get_text = AsyncMock(return_value="<html><body>no threads</body></html>")

        result = await self.registry.tool_search_mc_sites(self.event, "ferritecore")

        self.assertIn("【GitHub Issues】失败：github offline", result)
        self.assertNotIn("Minecraft Forum", result)
        self.assertIn("【Modrinth】成功：原始 1 条，去重后 1 条", result)
        self.assertIn("FerriteCore fix", result)

    async def test_search_mc_sites_rejects_empty_query(self):
        result = await self.registry.tool_search_mc_sites(self.event, " \n ")
        self.assertEqual(result, "query 无效，请提供简短关键词。")

    async def test_read_archive_file_without_context(self):
        result = await self.registry.tool_read_archive_file(self.event, "latest.log")
        self.assertIn("没有可读取的压缩包文件", result)

    async def test_read_archive_file_primary_source_and_limit(self):
        primary = self.case_root / "latest.log"
        primary.write_text("hello", encoding="utf-8")
        secondary = self.case_root / "debug.log"
        secondary.write_text("[00:10:02] [main/ERROR]: secondary clue", encoding="utf-8")
        third = self.case_root / "pcl.txt"
        third.write_text("third file", encoding="utf-8")
        self.runtime.set_active_archive_file_map(
            self.event,
            {"logs/latest.log": primary, "logs/debug.log": secondary, "pcl.txt": third},
        )
        self.runtime.set_active_primary_source_name(self.event, "latest.log")
        # Requesting the primary file must NOT consume the read_archive_file_limit=1 quota
        result = await self.registry.tool_read_archive_file(self.event, "logs/latest.log")
        self.assertIn("无需重复读取", result)
        sec_res = await self.registry.tool_read_archive_file(self.event, "logs/debug.log")
        self.assertIn("secondary clue", sec_res)
        # Only after reading a non-primary file should the next call hit the limit
        third_res = await self.registry.tool_read_archive_file(self.event, "pcl.txt")
        self.assertIn("调用次数已达上限", third_res)

    async def test_read_archive_file_binary(self):
        path = self.case_root / "bin.dat"
        path.write_bytes(b"\x00\x01\x02abc")
        self.runtime.set_active_archive_file_map(self.event, {"bin.dat": path})
        result = await self.registry.tool_read_archive_file(self.event, "bin.dat")
        self.assertIn("二进制文件", result)

    async def test_read_archive_file_gb18030_text_is_readable(self):
        path = self.case_root / "latest.log"
        text = "[00:10:02] [main/ERROR]: 75服务端启动异常\nCaused by: 缺少依赖"
        path.write_bytes(text.encode("gb18030"))
        self.runtime.set_active_archive_file_map(self.event, {"logs/latest.log": path})

        result = await self.registry.tool_read_archive_file(self.event, "logs/latest.log")

        self.assertIn("75服务端启动异常", result)
        self.assertIn("缺少依赖", result)
        self.assertNotIn("二进制文件", result)

    async def test_read_archive_file_wrong_name_does_not_consume_limit(self):
        path = self.case_root / "latest.log"
        path.write_text("[00:10:02] [main/ERROR]: java.lang.RuntimeException: Boot failed", encoding="utf-8")
        self.runtime.set_active_archive_file_map(self.event, {"logs/latest.log": path})

        missing = await self.registry.tool_read_archive_file(self.event, "missing.log")
        result = await self.registry.tool_read_archive_file(self.event, "logs/latest.log")

        self.assertIn("未找到 `missing.log`", missing)
        self.assertIn("Boot failed", result)
        self.assertNotIn("调用次数已达上限", result)

    async def test_read_archive_file_uses_normal_extraction_strategy(self):
        path = self.case_root / "latest.log"
        lines = ["[00:10:02] [main/INFO]: Minecraft Version: 1.20.1"]
        lines.extend(f"[00:10:{index % 60:02d}] [main/INFO]: bootstrap line {index}" for index in range(1, 220))
        lines.append("[00:13:40] [main/INFO]: CHAT_NOISE_SHOULD_DROP")
        lines.extend(f"[00:14:{index % 60:02d}] [main/INFO]: middle line {index}" for index in range(221, 390))
        lines.extend(
            [
                "[00:20:00] [main/ERROR]: java.lang.RuntimeException: Boot failed",
                "Caused by: java.lang.ClassNotFoundException: com.example.MissingClass",
                "at com.example.Loader.load(Loader.java:42)",
            ]
        )
        path.write_text("\n".join(lines), encoding="utf-8")
        self.runtime.set_active_archive_file_map(self.event, {"logs/latest.log": path})

        result = await self.registry.tool_read_archive_file(self.event, "logs/latest.log", max_chars=35000)

        self.assertIn("提取策略：C", result)
        self.assertIn("Boot failed", result)
        self.assertIn("ClassNotFoundException", result)
        self.assertNotIn("CHAT_NOISE_SHOULD_DROP", result)

    async def test_search_tool_docs_updated(self):
        analyze_system = Path("assets/analyze_system.txt").read_text(encoding="utf-8")
        analyze_user = Path("assets/analyze_user.txt").read_text(encoding="utf-8")
        readme = Path("README.md").read_text(encoding="utf-8")

        self.assertIn("search_mc_sites", analyze_system)
        self.assertIn("check_mod_fix_status", analyze_system)
        self.assertNotIn("search_mcmod", analyze_system)
        self.assertNotIn("search_minecraft_wiki", analyze_system)
        self.assertIn("优先给出“核对并调整相关配置文件", analyze_system)
        self.assertIn("不得因为存在新版就建议更新", analyze_system)
        self.assertIn("禁止把“删除/卸载模组”作为前置建议", analyze_system)
        self.assertIn("优先给“检查并调整配置文件", analyze_user)
        self.assertIn("不能因为有新版就建议更新", analyze_user)
        self.assertIn("“删除/卸载模组”只能作为最后的隔离验证手段", analyze_user)
        self.assertIn("search_mc_sites", readme)
        self.assertIn("check_mod_fix_status", readme)
        self.assertNotIn("search_mcmod", readme)
        self.assertNotIn("search_minecraft_wiki", readme)

    async def test_check_mod_fix_status_likely_fix_from_modrinth_changelog(self):
        self.context.provider_ids.add("provider-a")
        self.config_manager.set_raw_config(
            {"analyze_select_provider": "provider-a", "tool_timeout_sec": 30, "tool_snippet_chars": 5000}
        )
        self.config_manager.reload()
        project = {
            "id": "project-sodium",
            "slug": "sodium",
            "title": "Sodium",
            "loaders": ["fabric"],
            "game_versions": ["1.21.8"],
            "source_url": "https://github.com/CaffeineMC/sodium",
        }
        versions = [
            {
                "id": "v-new",
                "project_id": "project-sodium",
                "version_number": "0.6.14",
                "name": "Sodium 0.6.14",
                "date_published": "2026-06-01T00:00:00Z",
                "loaders": ["fabric"],
                "game_versions": ["1.21.8"],
                "changelog": "Fixed a render thread crash in Sodium when starting Minecraft 1.21.8.",
                "files": [{"filename": "sodium-fabric-0.6.14+mc1.21.8.jar"}],
            },
            {
                "id": "v-current",
                "project_id": "project-sodium",
                "version_number": "0.6.13",
                "name": "Sodium 0.6.13",
                "date_published": "2026-05-01T00:00:00Z",
                "loaders": ["fabric"],
                "game_versions": ["1.21.8"],
                "changelog": "Current release.",
                "files": [{"filename": "sodium-fabric-0.6.13+mc1.21.8.jar"}],
            },
        ]

        async def fake_get_json(url, timeout, headers=None):
            if "api.modrinth.com/v2/project/project-sodium/version" in url:
                return versions
            if "api.modrinth.com/v2/project/sodium" in url:
                return project
            if "api.github.com/repos/" in url:
                return []
            raise AssertionError(f"unexpected url: {url}")

        async def fake_llm_generate(**kwargs):
            return SimpleNamespace(
                completion_text=json.dumps(
                    {
                        "fix_status": "fixed_likely",
                        "update_recommendation": "recommend_update",
                        "evidence": [
                            {
                                "evidence_id": "M1",
                                "quote": "Fixed a render thread crash in Sodium",
                                "why_related": "同为 render thread 与 Sodium 启动崩溃。",
                            }
                        ],
                        "reasoning": "新版 changelog 明确提到相同模块和崩溃类型。",
                    },
                    ensure_ascii=False,
                )
            )

        self.http_adapter.http_get_json = AsyncMock(side_effect=fake_get_json)
        self.context.llm_generate = fake_llm_generate

        raw = await self.registry.tool_check_mod_fix_status(
            self.event,
            problem="启动时崩溃，日志中出现 render thread 和 sodium 相关栈",
            mc_version="1.21.8",
            loader="fabric",
            mods=[
                {
                    "name": "Sodium",
                    "version": "0.6.13",
                    "mod_id": "sodium",
                    "filename": "sodium-fabric-0.6.13+mc1.21.8.jar",
                }
            ],
        )
        payload = json.loads(raw)

        self.assertEqual(payload["results"][0]["fix_status"], "fixed_likely")
        self.assertEqual(payload["results"][0]["update_recommendation"], "recommend_update")
        self.assertEqual(payload["results"][0]["evidence"][0]["evidence_id"], "M1")

    async def test_check_mod_fix_status_caps_generic_bugfix_to_possible(self):
        self.context.provider_ids.add("provider-a")
        self.config_manager.set_raw_config({"analyze_select_provider": "provider-a", "tool_timeout_sec": 30})
        self.config_manager.reload()
        project = {
            "id": "project-example",
            "slug": "examplemod",
            "title": "ExampleMod",
            "loaders": ["fabric"],
            "game_versions": ["1.21.8"],
        }
        versions = [
            {
                "id": "v-new",
                "project_id": "project-example",
                "version_number": "2.0.1",
                "date_published": "2026-06-01T00:00:00Z",
                "loaders": ["fabric"],
                "game_versions": ["1.21.8"],
                "changelog": "Bug fixes and compatibility improvements.",
            },
            {
                "id": "v-current",
                "project_id": "project-example",
                "version_number": "2.0.0",
                "date_published": "2026-05-01T00:00:00Z",
                "loaders": ["fabric"],
                "game_versions": ["1.21.8"],
                "changelog": "Current release.",
            },
        ]

        async def fake_get_json(url, timeout, headers=None):
            if "api.modrinth.com/v2/project/project-example/version" in url:
                return versions
            if "api.modrinth.com/v2/project/examplemod" in url:
                return project
            return []

        async def fake_llm_generate(**kwargs):
            return SimpleNamespace(
                completion_text=json.dumps(
                    {
                        "fix_status": "fixed_likely",
                        "update_recommendation": "recommend_update",
                        "evidence": [{"evidence_id": "M1", "quote": "Bug fixes", "why_related": "提到 bug fixes。"}],
                        "reasoning": "模型误判为明确修复。",
                    },
                    ensure_ascii=False,
                )
            )

        self.http_adapter.http_get_json = AsyncMock(side_effect=fake_get_json)
        self.context.llm_generate = fake_llm_generate

        raw = await self.registry.tool_check_mod_fix_status(
            self.event,
            "启动崩溃",
            "1.21.8",
            "fabric",
            [{"name": "ExampleMod", "version": "2.0.0", "mod_id": "examplemod"}],
        )
        payload = json.loads(raw)

        self.assertEqual(payload["results"][0]["fix_status"], "fixed_possible")
        self.assertEqual(payload["results"][0]["update_recommendation"], "consider_update")
        self.assertIn("generic_changelog_capped", payload["results"][0]["warnings"])

    async def test_check_mod_fix_status_not_found_without_relevant_evidence(self):
        self.context.provider_ids.add("provider-a")
        self.config_manager.set_raw_config({"analyze_select_provider": "provider-a", "tool_timeout_sec": 30})
        self.config_manager.reload()
        project = {
            "id": "project-example",
            "slug": "examplemod",
            "title": "ExampleMod",
            "loaders": ["fabric"],
            "game_versions": ["1.21.8"],
        }
        versions = [
            {
                "id": "v-new",
                "project_id": "project-example",
                "version_number": "2.0.1",
                "date_published": "2026-06-01T00:00:00Z",
                "loaders": ["fabric"],
                "game_versions": ["1.21.8"],
                "changelog": "Added a new config screen.",
            },
            {
                "id": "v-current",
                "project_id": "project-example",
                "version_number": "2.0.0",
                "date_published": "2026-05-01T00:00:00Z",
                "loaders": ["fabric"],
                "game_versions": ["1.21.8"],
                "changelog": "Current release.",
            },
        ]

        async def fake_get_json(url, timeout, headers=None):
            if "api.modrinth.com/v2/project/project-example/version" in url:
                return versions
            if "api.modrinth.com/v2/project/examplemod" in url:
                return project
            return []

        async def fake_llm_generate(**kwargs):
            return SimpleNamespace(
                completion_text=json.dumps(
                    {
                        "fix_status": "not_found",
                        "update_recommendation": "do_not_update",
                        "evidence": [],
                        "reasoning": "更新日志只提到配置界面，与启动崩溃无关。",
                    },
                    ensure_ascii=False,
                )
            )

        self.http_adapter.http_get_json = AsyncMock(side_effect=fake_get_json)
        self.context.llm_generate = fake_llm_generate

        raw = await self.registry.tool_check_mod_fix_status(
            self.event,
            "启动崩溃",
            "1.21.8",
            "fabric",
            [{"name": "ExampleMod", "version": "2.0.0", "mod_id": "examplemod"}],
        )
        payload = json.loads(raw)

        self.assertEqual(payload["results"][0]["fix_status"], "not_found")
        self.assertEqual(payload["results"][0]["update_recommendation"], "do_not_update")

    async def test_check_mod_fix_status_accepts_github_release_asset_correlation(self):
        self.context.provider_ids.add("provider-a")
        self.config_manager.set_raw_config({"analyze_select_provider": "provider-a", "tool_timeout_sec": 30})
        self.config_manager.reload()
        project = {
            "id": "project-example",
            "slug": "examplemod",
            "title": "ExampleMod",
            "loaders": ["fabric"],
            "game_versions": ["1.21.8"],
            "source_url": "https://github.com/example/examplemod",
        }
        versions = [
            {
                "id": "v-new",
                "project_id": "project-example",
                "version_number": "2.0.1+mc1.21.8",
                "date_published": "2026-06-01T00:00:00Z",
                "loaders": ["fabric"],
                "game_versions": ["1.21.8"],
                "changelog": "",
            },
            {
                "id": "v-current",
                "project_id": "project-example",
                "version_number": "2.0.0",
                "date_published": "2026-05-01T00:00:00Z",
                "loaders": ["fabric"],
                "game_versions": ["1.21.8"],
                "changelog": "Current release.",
            },
        ]
        github_releases = [
            {
                "id": 10,
                "tag_name": "release-2026-06",
                "name": "June maintenance",
                "published_at": "2026-06-02T00:00:00Z",
                "html_url": "https://github.com/example/examplemod/releases/tag/release-2026-06",
                "body": "Fixed a render thread crash during startup.",
                "assets": [{"name": "examplemod-fabric-2.0.1+mc1.21.8.jar"}],
            }
        ]

        async def fake_get_json(url, timeout, headers=None):
            if "api.modrinth.com/v2/project/project-example/version" in url:
                return versions
            if "api.modrinth.com/v2/project/examplemod" in url:
                return project
            if "api.github.com/repos/example/examplemod/releases" in url:
                return github_releases
            return []

        async def fake_llm_generate(**kwargs):
            prompt = kwargs["prompt"]
            self.assertIn("G1", prompt)
            self.assertIn("Fixed a render thread crash", prompt)
            return SimpleNamespace(
                completion_text=json.dumps(
                    {
                        "fix_status": "fixed_possible",
                        "update_recommendation": "consider_update",
                        "evidence": [
                            {
                                "evidence_id": "G1",
                                "quote": "Fixed a render thread crash",
                                "why_related": "GitHub release asset 关联到兼容版本。",
                            }
                        ],
                        "reasoning": "GitHub release 与新版文件名关联，且 changelog 提到相似崩溃。",
                    },
                    ensure_ascii=False,
                )
            )

        self.http_adapter.http_get_json = AsyncMock(side_effect=fake_get_json)
        self.context.llm_generate = fake_llm_generate

        raw = await self.registry.tool_check_mod_fix_status(
            self.event,
            "启动时 render thread 崩溃",
            "1.21.8",
            "fabric",
            [{"name": "ExampleMod", "version": "2.0.0", "mod_id": "examplemod"}],
        )
        payload = json.loads(raw)

        self.assertEqual(payload["results"][0]["fix_status"], "fixed_possible")
        self.assertEqual(payload["results"][0]["evidence"][0]["source"], "github_releases")

    async def test_read_archive_file_full_limit_raw_modlist_and_related_mod_versions(self):
        # Even with default small tool_snippet_chars, read_archive_file must honor max_chars and preserve <init>
        tight_cfg = ConfigManager({"read_archive_file_limit": 3, "tool_snippet_chars": 600})
        runtime = PluginRuntime()
        privacy = PrivacyService()
        extraction_domain = ExtractionDomain(tight_cfg.get)
        file_adapter = FileAdapter(tight_cfg, runtime)
        http_adapter = HttpToolAdapter(tight_cfg, privacy)
        registry = ToolRegistry(
            self.context,
            tight_cfg,
            runtime,
            file_adapter,
            http_adapter,
            privacy,
            extraction_domain,
        )

        modlist_path = self.case_root / "模组列表.txt"
        modlist_lines = ["|-> Travel Anchors: 缺少前置 ['libx']"] + [
            f"|  |-> FillerMod{i} (1.0.{i}) [filler-{i}.jar]" for i in range(40)
        ] + ["|  |-> LibX (1.21.1-6.0.6) [LibX-1.21.1-6.0.6.jar]"]
        modlist_path.write_text("\n".join(modlist_lines), encoding="utf-8")

        latest_path = self.case_root / "latest.log"
        latest_path.write_text(
            "\n".join(
                [
                    "[19:20:07] [main/INFO]: Found mod file \"[钠] sodium-neoforge-0.6.0-beta.1+mc1.21.jar\"",
                    "\t\tSodium 0.6.0-beta.1+mc1.21 (sodium)",
                    "[19:20:08] [main/ERROR]: at net.irisshaders.iris.Iris.<init>(Iris.java:10)",
                ]
            ),
            encoding="utf-8",
        )

        runtime.set_active_archive_file_map(
            self.event,
            {"模组列表.txt": modlist_path, "latest.log": latest_path},
        )
        runtime.set_active_primary_source_name(self.event, "crash-client.txt")
        runtime.set_active_primary_content(
            self.event,
            "java.lang.NoSuchMethodError: net.caffeinemc.mods.sodium.api.VertexSerializerRegistry.registerSerializer\n"
            "\tat net.irisshaders.iris.Iris.onRenderSystemInit(Iris.java:123)",
        )

        modlist_res = await registry.tool_read_archive_file(self.event, "模组列表.txt", max_chars=8000)
        self.assertIn("RAW_MODLIST", modlist_res)
        self.assertIn("LibX (1.21.1-6.0.6)", modlist_res)
        self.assertGreater(len(modlist_res), 1000)

        latest_res = await registry.tool_read_archive_file(self.event, "latest.log", max_chars=8000)
        self.assertIn("Sodium 0.6.0-beta.1+mc1.21 (sodium)", latest_res)
        self.assertIn("Iris.<init>", latest_res)

    async def test_self_verify_rejects_empty_core_problem_and_keeps_draft(self):
        self.registry.register_tools()
        draft = "\n".join(
            [
                "核心问题：",
                "缺少前置模组导致启动失败。",
                "",
                "关键证据：",
                "- E1: Missing dependency foo",
                "",
                "解决步骤：",
                "1. 安装 foo；依据：E1；可逆：备份 mods [风险：低] [端：Client]",
                "",
                "补充确认：",
                "- 无",
                "",
                NETWORK_SEARCH_NOTICE,
            ]
        )

        async def fake_llm_generate(**kwargs):
            # Simulate malformed verify output with empty 核心问题 body
            return SimpleNamespace(
                completion_text="核心问题：\n\n关键证据：\n- E1: Missing dependency foo\n\n解决步骤：\n1. 安装 foo\n\n补充确认：\n- 无"
            )

        self.context.llm_generate = fake_llm_generate
        service = AnalysisService(
            self.context,
            self.config_manager,
            self.runtime,
            DummyPromptManager(),
            self.registry,
            MetricsService(),
        )
        result = await service._self_verify_report(
            event=self.event,
            source_name="latest.log",
            content="ERROR Missing dependency foo",
            draft_report=draft,
            analyze_provider_id="provider-a",
            run_id="t-verify",
        )
        self.assertEqual(result, draft)

    async def test_self_verify_recognizes_auto_linked_and_preserves_all_excerpts(self):
        self.registry.register_tools()
        draft = "\n".join(
            [
                "核心问题：",
                "数据包注册表解析失败。",
                "",
                "关键证据：",
                "- E1: Failed to load registries due to above errors",
                "- E2: new/logs/latest.log 报告 Registry loading errors",
                "",
                "解决步骤：",
                "1. 修复对应数据包；依据：E1、E2；可逆：先备份；[风险：低] [端：Client]",
                "",
                "补充确认：",
                "- 无",
            ]
        )
        captured_prompts: list[str] = []

        async def fake_llm_generate(**kwargs):
            captured_prompts.append(kwargs.get("prompt", ""))
            return SimpleNamespace(completion_text=draft)

        self.context.llm_generate = fake_llm_generate
        service = AnalysisService(
            self.context,
            self.config_manager,
            self.runtime,
            DummyPromptManager(),
            self.registry,
            MetricsService(),
        )

        # Case A: Auto-linked latest.log embedded in content without manual tool excerpts
        auto_linked_content = (
            "java.lang.IllegalStateException: Failed to load registries due to above errors\n\n"
            "--- [归档联动补充: new/logs/latest.log 前置核心报错] ---\n"
            "Registry loading errors: broken_pack:item"
        )
        await service._self_verify_report(
            event=self.event,
            source_name="new/crash-reports/crash.txt",
            content=auto_linked_content,
            draft_report=draft,
            analyze_provider_id="provider-a",
            run_id="t-autolink-verify",
        )
        self.assertEqual(len(captured_prompts), 1)
        self.assertNotIn("本次未读取任何附加归档文件", captured_prompts[0])
        self.assertIn("已自动联动读取: new/logs/latest.log", captured_prompts[0])

        # Case B: 4 archive excerpts including one > 12000 chars are ALL preserved in verify prompt
        long_tail_marker = "TAIL_MARKER_PAST_12000_CHARS"
        long_excerpt = ("A" * 15000) + "\n" + long_tail_marker
        self.runtime.record_archive_tool_excerpt(self.event, "extra1.log", long_excerpt)
        self.runtime.record_archive_tool_excerpt(self.event, "extra2.log", "EXCERPT_TWO")
        self.runtime.record_archive_tool_excerpt(self.event, "extra3.log", "EXCERPT_THREE")
        self.runtime.record_archive_tool_excerpt(self.event, "extra4.log", "EXCERPT_FOUR")
        await service._self_verify_report(
            event=self.event,
            source_name="crash.txt",
            content="primary error content",
            draft_report=draft,
            analyze_provider_id="provider-a",
            run_id="t-4excerpts",
        )
        self.assertEqual(len(captured_prompts), 2)
        self.assertIn(long_tail_marker, captured_prompts[1])
        self.assertIn("EXCERPT_FOUR", captured_prompts[1])

    async def test_self_verify_rejects_truncated_and_dangling_citation_outputs(self):
        self.registry.register_tools()
        draft = "\n".join(
            [
                "核心问题：",
                "缺少前置模组导致启动失败。",
                "",
                "关键证据：",
                "- E1: Missing dependency foo",
                "- E2: Actual version: [MISSING]",
                "",
                "解决步骤：",
                "1. 安装 foo；依据：E1、E2；可逆：备份 mods [风险：低] [端：Client]",
                "",
                "补充确认：",
                "- 请确认整合包版本",
            ]
        )
        service = AnalysisService(
            self.context,
            self.config_manager,
            self.runtime,
            DummyPromptManager(),
            self.registry,
            MetricsService(),
        )

        # Subcase 1: Single-line truncated output must NOT overwrite complete draft
        async def fake_truncated(**kwargs):
            return SimpleNamespace(completion_text="核心问题：只返回一行")

        self.context.llm_generate = fake_truncated
        res_trunc = await service._self_verify_report(
            event=self.event,
            source_name="latest.log",
            content="ERROR Missing dependency foo",
            draft_report=draft,
            analyze_provider_id="provider-a",
            run_id="t-trunc",
        )
        self.assertEqual(res_trunc, draft)

        # Subcase 2: Dangling E3 citation introduced by Pass 2 must NOT overwrite draft
        async def fake_dangling(**kwargs):
            return SimpleNamespace(
                completion_text="\n".join(
                    [
                        "核心问题：",
                        "缺少前置模组。",
                        "",
                        "关键证据：",
                        "- E1: Missing dependency foo",
                        "",
                        "解决步骤：",
                        "1. 安装 foo；依据：E1、E3；可逆：备份 mods [风险：低] [端：Client]",
                        "",
                        "补充确认：",
                        "- 无",
                    ]
                )
            )

        self.context.llm_generate = fake_dangling
        res_dangling = await service._self_verify_report(
            event=self.event,
            source_name="latest.log",
            content="ERROR Missing dependency foo",
            draft_report=draft,
            analyze_provider_id="provider-a",
            run_id="t-dangling",
        )
        self.assertEqual(res_dangling, draft)

        # Subcase 3: Valid complete 4-section refined report with valid E1 citation IS accepted
        valid_refined = "\n".join(
            [
                "核心问题：",
                "缺少前置模组 foo 导致启动中止。",
                "",
                "关键证据：",
                "- E1: Missing dependency foo",
                "",
                "解决步骤：",
                "1. 安装 foo；依据：E1；可逆：备份 mods [风险：低] [端：Client]",
                "",
                "补充确认：",
                "- 无",
            ]
        )

        async def fake_valid(**kwargs):
            return SimpleNamespace(completion_text=valid_refined)

        self.context.llm_generate = fake_valid
        res_valid = await service._self_verify_report(
            event=self.event,
            source_name="latest.log",
            content="ERROR Missing dependency foo",
            draft_report=draft,
            analyze_provider_id="provider-a",
            run_id="t-valid",
        )
        self.assertIn("缺少前置模组 foo 导致启动中止。", res_valid)

    async def test_search_mc_sites_relaxes_query_uses_repo_hint_and_fetches_comments(self):
        seen_urls: list[str] = []

        async def fake_get_json(url, timeout, headers=None):
            seen_urls.append(url)
            if "api.modrinth.com/v2/search" in url:
                return {
                    "hits": [
                        {
                            "title": "Iris Shaders",
                            "slug": "iris",
                            "project_id": "proj-iris",
                            "project_type": "mod",
                            "description": "Modern shaders mod.",
                            "display_categories": ["fabric", "neoforge"],
                            "versions": ["1.16.5", "1.18.2", "1.19.4", "1.20.1", "1.20.4", "1.21.1"],
                        }
                    ]
                }
            if "api.modrinth.com/v2/project/proj-iris" in url:
                return {"id": "proj-iris", "slug": "iris", "issues_url": "https://github.com/IrisShaders/Iris/issues"}
            if "api.github.com/search/issues" in url:
                # Must not use sort=updated
                self.assertNotIn("sort=updated", url)
                if "IrisShaders" in url:
                    return {
                        "items": [
                            {
                                "html_url": "https://github.com/IrisShaders/Iris/issues/2501",
                                "title": "NoSuchMethodError VertexSerializerRegistry on Sodium 0.6",
                                "body": "### What happened?\n<!-- template -->\n- [x] I searched\nCrashes with VertexSerializerRegistry.registerSerializer on NeoForge 1.21.1.",
                                "repository_url": "https://api.github.com/repos/IrisShaders/Iris",
                                "number": 2501,
                                "state": "closed",
                                "state_reason": "completed",
                                "comments": 3,
                                "labels": [{"name": "bug"}],
                            }
                        ]
                    }
                return {"items": []}
            if "api.github.com/repos/IrisShaders/Iris/issues/2501/comments" in url:
                return [
                    {"user": {"login": "bot[bot]", "type": "Bot"}, "body": "Automated greeting message long enough."},
                    {"user": {"login": "user1", "type": "User"}, "body": "me too"},
                    {
                        "user": {"login": "IMS212", "type": "User"},
                        "author_association": "OWNER",
                        "body": "Fixed in Iris 1.8.0-beta.6! Please update both Iris and Sodium to 0.6.0-beta.2+.",
                        "reactions": {"+1": 12},
                    },
                ]
            raise AssertionError(f"unexpected url: {url}")

        self.http_adapter.http_get_json = AsyncMock(side_effect=fake_get_json)
        res = await self.registry.tool_search_mc_sites(
            self.event,
            "Iris 1.8.0-beta.4 VertexSerializerRegistry registerSerializer NoSuchMethodError Sodium 1.21.1",
        )
        # Modrinth search receives short mod name, not full stacktrace
        mod_search_urls = [u for u in seen_urls if "api.modrinth.com/v2/search" in u]
        self.assertTrue(mod_search_urls and "VertexSerializerRegistry" not in mod_search_urls[0])
        # Official repo hint was queried & newest Modrinth version (1.21.1) kept instead of oldest 1.16.5
        self.assertIn("IrisShaders/Iris#2501 [closed/completed]", res)
        self.assertIn("[维护者] Fixed in Iris 1.8.0-beta.6", res)
        self.assertNotIn("Automated greeting", res)
        self.assertIn("1.21.1", res)
        self.assertNotIn("1.16.5", res)
        # External tool excerpt was recorded for Pass-2 self-verification
        ext = self.runtime.get_external_tool_excerpts(self.event)
        self.assertEqual(len(ext), 1)
        self.assertIn("Iris 1.8.0-beta.6", ext[0][1])

    async def test_check_mod_fix_status_normalized_anchor_semver_fallback_and_generic_guard(self):
        self.context.provider_ids.add("provider-a")
        self.config_manager.set_raw_config({"analyze_select_provider": "provider-a", "tool_timeout_sec": 30})
        self.config_manager.reload()
        mfs = self.registry.mod_fix_status_service

        # Normalized anchoring handles MC/loader prefixes & suffixes
        self.assertEqual(mfs.normalize_version_core("1.20.1-1.7.0", "1.20.1", "forge"), "1.7.0")
        self.assertEqual(mfs.normalize_version_core("1.8.0-beta.4+1.21.1-neoforge", "1.21.1", "neoforge"), "1.8.0-beta.4")
        self.assertEqual(mfs.normalize_version_core("2.27.0+neoforge-1.21.1", "1.21.1", "neoforge"), "2.27.0")
        self.assertEqual(mfs.normalize_version_core("14.27-ForgeV3", "1.21.1", "neoforge"), "14.27")
        self.assertLess(mfs.parse_version_key("1.8.0-beta.4"), mfs.parse_version_key("1.8.0"))
        self.assertLess(mfs.parse_version_key("1.1.4"), mfs.parse_version_key("1.1.4-hotfix"))
        self.assertEqual(mfs.acronym_sig("Timeless and Classics Zero"), "tacz")

        # Concrete method/exception changelog must NOT be capped as generic bug fix
        self.assertFalse(mfs.only_generic_evidence("Fixed NullPointerException in Stinky.doMovement"))
        self.assertFalse(mfs.only_generic_evidence("Fixed crash in UseAnim (#412)"))
        self.assertTrue(mfs.only_generic_evidence("Bug fixes and compatibility improvements."))

        # End-to-end: Oculus 1.7.0 matches 1.20.1-1.7.0 and checks 1.20.1-1.8.0
        oculus_versions = [
            {
                "id": "v180",
                "project_id": "p-oculus",
                "version_number": "1.20.1-1.8.0",
                "date_published": "2026-06-01T00:00:00Z",
                "loaders": ["forge"],
                "game_versions": ["1.20.1"],
                "changelog": "Fixed MixinSodiumGameOptions writeToDisk crash with newer Embeddium/Rubidium.",
            },
            {
                "id": "v170",
                "project_id": "p-oculus",
                "version_number": "1.20.1-1.7.0",
                "date_published": "2026-04-01T00:00:00Z",
                "loaders": ["forge"],
                "game_versions": ["1.20.1"],
                "changelog": "Old release.",
            },
        ]

        async def fake_get_json(url, timeout, headers=None):
            if "api.modrinth.com/v2/project/p-oculus/version" in url:
                return oculus_versions
            if "api.modrinth.com/v2/project/oculus" in url:
                return {"id": "p-oculus", "slug": "oculus", "title": "Oculus", "loaders": ["forge"], "game_versions": ["1.20.1"]}
            raise AssertionError(f"unexpected url: {url}")

        async def fake_llm(**kwargs):
            return SimpleNamespace(
                completion_text=json.dumps(
                    {
                        "fix_status": "fixed_likely",
                        "update_recommendation": "recommend_update",
                        "evidence": [{"evidence_id": "M1", "quote": "Fixed MixinSodiumGameOptions writeToDisk", "why_related": "同方法崩溃"}],
                        "reasoning": "1.8.0 修复了 writeToDisk 崩溃。",
                    },
                    ensure_ascii=False,
                )
            )

        self.http_adapter.http_get_json = AsyncMock(side_effect=fake_get_json)
        self.context.llm_generate = fake_llm
        raw = await self.registry.tool_check_mod_fix_status(
            self.event, "MixinSodiumGameOptions writeToDisk crash", "1.20.1", "forge", [{"name": "Oculus", "version": "1.7.0", "mod_id": "oculus"}]
        )
        data = json.loads(raw)
        r0 = data["results"][0]
        self.assertEqual(r0["anchor_method"], "normalized")
        self.assertEqual(r0["latest_version"], "1.20.1-1.8.0")
        self.assertEqual(r0["fix_status"], "fixed_likely")
        self.assertEqual(r0["update_recommendation"], "recommend_update")

    async def test_check_mod_fix_status_supports_github_only_and_curseforge_fallback(self):
        self.context.provider_ids.add("provider-a")
        self.config_manager.set_raw_config(
            {"analyze_select_provider": "provider-a", "tool_timeout_sec": 30, "curseforge_api_key": "$2a$10$dummykeyvalue123456"}
        )
        self.config_manager.reload()

        async def fake_get_json(url, timeout, headers=None):
            if "api.modrinth.com/v2/project/" in url:
                raise RuntimeError("404")
            if "api.modrinth.com/v2/search" in url:
                return {"hits": []}
            if "api.curseforge.com/v1/mods/search" in url:
                self.assertEqual(headers.get("x-api-key"), "$2a$10$dummykeyvalue123456")
                return {
                    "data": [
                        {
                            "id": 999111,
                            "slug": "timeless-and-classics-zero",
                            "name": "Timeless and Classics Zero",
                            "links": {"websiteUrl": "https://www.curseforge.com/minecraft/mc-mods/timeless-and-classics-zero"},
                        }
                    ]
                }
            if "api.curseforge.com/v1/mods/999111/files/5552/changelog" in url:
                return {"data": "<p>Fixed GL_FRAMEBUFFER_UNSUPPORTED in RenderHelper.enableItemEntityStencilTest.</p>"}
            if "api.curseforge.com/v1/mods/999111/files" in url:
                return {
                    "data": [
                        {"id": 5552, "displayName": "tacz-1.20.1-1.1.6-all.jar", "fileName": "tacz-1.20.1-1.1.6-all.jar", "fileDate": "2026-06-01T00:00:00Z"},
                        {"id": 5551, "displayName": "tacz-1.20.1-1.1.4-hotfix-all.jar", "fileName": "tacz-1.20.1-1.1.4-hotfix-all.jar", "fileDate": "2026-04-01T00:00:00Z"},
                    ]
                }
            raise AssertionError(f"unexpected url: {url}")

        async def fake_llm(**kwargs):
            return SimpleNamespace(
                completion_text=json.dumps(
                    {
                        "fix_status": "fixed_likely",
                        "update_recommendation": "recommend_update",
                        "evidence": [{"evidence_id": "C1", "quote": "Fixed GL_FRAMEBUFFER_UNSUPPORTED", "why_related": "完全匹配"}],
                        "reasoning": "1.1.6 修复了帧缓冲异常。",
                    },
                    ensure_ascii=False,
                )
            )

        self.http_adapter.http_get_json = AsyncMock(side_effect=fake_get_json)
        self.context.llm_generate = fake_llm
        raw = await self.registry.tool_check_mod_fix_status(
            self.event, "GL_FRAMEBUFFER_UNSUPPORTED", "1.20.1", "forge", [{"name": "TaCZ", "version": "1.1.4-hotfix", "mod_id": "tacz"}]
        )
        r0 = json.loads(raw)["results"][0]
        self.assertEqual(r0["resolved_source"]["source"], "curseforge")
        self.assertEqual(r0["fix_status"], "fixed_likely")

        # Also test GitHub-only mod when curseforge key is empty
        self.config_manager.set_raw_config({"analyze_select_provider": "provider-a", "tool_timeout_sec": 30, "github_token": "ghp_testtoken123"})
        self.config_manager.reload()

        async def fake_gh_only(url, timeout, headers=None):
            if "api.modrinth.com/v2/project/" in url:
                raise RuntimeError("404")
            if "api.modrinth.com/v2/search" in url:
                return {"hits": []}
            if "api.github.com/repos/org/ghmod/releases" in url:
                self.assertEqual(headers.get("Authorization"), "Bearer ghp_testtoken123")
                return [
                    {
                        "id": 2,
                        "tag_name": "v1.2.0",
                        "name": "v1.2.0",
                        "published_at": "2026-06-01T00:00:00Z",
                        "html_url": "https://github.com/org/ghmod/releases/tag/v1.2.0",
                        "body": "Fixed NullPointerException in GhHandler.tick",
                        "assets": [{"name": "ghmod-1.20.1-forge-1.2.0.jar"}],
                    },
                    {
                        "id": 1,
                        "tag_name": "v1.3.0-fabric",
                        "name": "v1.3.0 Fabric",
                        "published_at": "2026-07-01T00:00:00Z",
                        "body": "Fabric only release.",
                        "assets": [{"name": "ghmod-1.21.1-fabric-1.3.0.jar"}],
                    },
                ]
            raise AssertionError(f"unexpected url: {url}")

        async def fake_llm_gh(**kwargs):
            self.assertNotIn("Fabric only release", kwargs["prompt"])
            return SimpleNamespace(
                completion_text=json.dumps(
                    {
                        "fix_status": "fixed_likely",
                        "update_recommendation": "recommend_update",
                        "evidence": [{"evidence_id": "G1", "quote": "Fixed NullPointerException in GhHandler.tick", "why_related": "匹配"}],
                        "reasoning": "v1.2.0 修复了 GhHandler.tick 空指针。",
                    },
                    ensure_ascii=False,
                )
            )

        self.http_adapter.http_get_json = AsyncMock(side_effect=fake_gh_only)
        self.context.llm_generate = fake_llm_gh
        raw_gh = await self.registry.tool_check_mod_fix_status(
            self.event,
            "GhHandler.tick NPE",
            "1.20.1",
            "forge",
            [{"name": "GhMod", "version": "1.1.0", "source_url": "https://github.com/org/ghmod"}],
        )
        r_gh = json.loads(raw_gh)["results"][0]
        self.assertEqual(r_gh["resolved_source"]["source"], "github")
        self.assertEqual(r_gh["fix_status"], "fixed_likely")

    async def test_read_archive_file_keyword_search_head_tail_and_pass2_external_evidence(self):
        cfg = ConfigManager({"read_archive_file_limit": 2, "tool_snippet_chars": 4000})
        reg = ToolRegistry(self.context, cfg, self.runtime, self.file_adapter, self.http_adapter, self.privacy, self.extraction_domain)
        big_debug = self.case_root / "debug.log"
        lines = [f"[00:00:00] [main/DEBUG]: filler {i}" for i in range(100)]
        lines.append("[00:01:00] [main/INFO]: TARGET_MOD_CLUE version=1.2.3")
        lines.extend(f"[00:02:00] [main/DEBUG]: tail filler {i}" for i in range(100))
        big_debug.write_text("\n".join(lines), encoding="utf-8")

        long_modlist = self.case_root / "mod_list.txt"
        long_modlist.write_text("HEAD_MARKER\n" + ("X" * 2000) + "\nTAIL_MARKER\n", encoding="utf-8")

        self.runtime.set_active_archive_file_map(
            self.event, {"logs/debug.log": big_debug, "mod_list.txt": long_modlist}
        )
        kw_res = await reg.tool_read_archive_file(self.event, "logs/debug.log", max_chars=5000, keyword="TARGET_MOD_CLUE")
        self.assertIn("KEYWORD(TARGET_MOD_CLUE)", kw_res)
        self.assertIn("L101: [00:01:00] [main/INFO]: TARGET_MOD_CLUE version=1.2.3", kw_res)

        ht_res = await reg.tool_read_archive_file(self.event, "mod_list.txt", max_chars=1200)
        self.assertIn("HEAD_MARKER", ht_res)
        self.assertIn("TAIL_MARKER", ht_res)
        self.assertIn("中间内容已省略", ht_res)

        # Pass-2 receives external_tool_excerpts WITHOUT confusing them with attached archive files
        ev2 = FakeEvent(message_id="ext-verify-mid")
        self.runtime.record_external_tool_excerpt(ev2, "check_mod_fix_status(1.20.1/forge)", "Oculus 1.8.0 fixed writeToDisk")
        captured: list[str] = []
        draft = "核心问题：\n问题。\n\n关键证据：\n- E1: err\n\n解决步骤：\n1. 升级；依据：E1；可逆：备份\n\n补充确认：\n- 无"

        async def fake_verify(**kwargs):
            captured.append(kwargs["prompt"])
            return SimpleNamespace(completion_text=draft)

        self.context.llm_generate = fake_verify
        svc = AnalysisService(self.context, cfg, self.runtime, DummyPromptManager(), reg, MetricsService())
        await svc._self_verify_report(ev2, "latest.log", "ERROR err", draft, "provider-a", run_id="t-ext")
        self.assertEqual(len(captured), 1)
        self.assertIn("外部联网核验工具结果: check_mod_fix_status(1.20.1/forge)", captured[0])
        self.assertIn("Oculus 1.8.0 fixed writeToDisk", captured[0])
        self.assertIn("本次未读取任何附加归档文件", captured[0])

    async def test_read_archive_file_quota_protection_and_file_size_tags(self):
        primary = self.case_root / "crash.txt"
        primary.write_text("crash body", encoding="utf-8")
        linked = self.case_root / "latest.log"
        linked.write_text("line1\nDEEP_CLUE_IN_LINKED\nline3\n", encoding="utf-8")
        empty = self.case_root / "empty.log"
        empty.write_text("", encoding="utf-8")
        big = self.case_root / "debug.log"
        big.write_text("A" * (300 * 1024), encoding="utf-8")

        fmap = {
            "crash-reports/crash.txt": primary,
            "logs/latest.log": linked,
            "logs/empty.log": empty,
            "logs/debug.log": big,
        }
        self.runtime.set_active_archive_file_map(self.event, fmap)
        self.runtime.set_active_primary_source_name(self.event, "crash.txt")
        self.runtime.set_active_auto_linked_files(self.event, ["logs/latest.log"])

        block = self.registry.build_available_files_prompt_block(
            sorted(fmap.keys()),
            file_map=fmap,
            primary_source="crash.txt",
            auto_linked={"logs/latest.log"},
        )
        self.assertIn("主日志-无需重读", block)
        self.assertIn("已自动联动-可用keyword深搜", block)
        self.assertIn("空文件-勿读", block)
        self.assertIn("大文件-建议传keyword", block)
        self.assertIn("0 B", block)
        self.assertIn("300.0 KB", block)

        # Empty file, full re-read of auto-linked file, and 2 zero-hit keyword probes must NOT consume limit=1
        r_empty = await self.registry.tool_read_archive_file(self.event, "logs/empty.log")
        self.assertIn("空文件", r_empty)
        r_linked_full = await self.registry.tool_read_archive_file(self.event, "logs/latest.log")
        self.assertIn("已在本", r_linked_full)
        r_miss1 = await self.registry.tool_read_archive_file(self.event, "logs/latest.log", keyword="NO_SUCH_1")
        self.assertIn("未消耗正式读取次数", r_miss1)
        r_miss2 = await self.registry.tool_read_archive_file(self.event, "logs/latest.log", keyword="NO_SUCH_2")
        self.assertIn("未消耗正式读取次数", r_miss2)
        # Actual keyword hit on auto-linked file succeeds and consumes the 1/1 quota
        r_hit = await self.registry.tool_read_archive_file(self.event, "logs/latest.log", keyword="DEEP_CLUE_IN_LINKED")
        self.assertIn("DEEP_CLUE_IN_LINKED", r_hit)
        r_over = await self.registry.tool_read_archive_file(self.event, "logs/debug.log")
        self.assertIn("调用次数已达上限", r_over)

    async def test_http_cache_and_github_rate_limit_short_circuit(self):
        # 1. TTL cache avoids duplicate network fetches & separates auth/anon keys
        adapter = HttpToolAdapter(self.config_manager, self.privacy)
        calls = 0

        class FakeResp:
            def raise_for_status(self):
                pass
            async def text(self, errors="replace"):
                return '{"ok": true}'
            async def __aenter__(self):
                return self
            async def __aexit__(self, *a):
                pass

        class FakeSession:
            closed = False
            def get(self, url, headers=None, timeout=None):
                nonlocal calls
                calls += 1
                return FakeResp()
            async def close(self):
                self.closed = True

        fake_session = FakeSession()
        adapter._get_session = AsyncMock(return_value=fake_session)
        adapter._session = fake_session
        r1 = await adapter.http_get_json("https://api.modrinth.com/v2/project/sodium", 10)
        r2 = await adapter.http_get_json("https://api.modrinth.com/v2/project/sodium", 10)
        r3 = await adapter.http_get_json("https://api.modrinth.com/v2/project/sodium", 10, headers={"Authorization": "Bearer x"})
        self.assertEqual(r1, {"ok": True})
        self.assertEqual(r2, {"ok": True})
        self.assertEqual(r3, {"ok": True})
        self.assertEqual(calls, 2)
        await adapter.close()
        self.assertTrue(fake_session.closed)

        # 2. GitHub 429 triggers friendly hint & short-circuits subsequent GitHub search calls in same event
        gh_calls = 0

        class RateLimitError(RuntimeError):
            status = 429

        async def fake_rl(url, timeout, headers=None):
            nonlocal gh_calls
            if "api.modrinth.com" in url:
                return {"hits": []}
            if "api.github.com" in url:
                gh_calls += 1
                raise RateLimitError("API rate limit exceeded")
            return {}

        self.http_adapter.http_get_json = AsyncMock(side_effect=fake_rl)
        res1 = await self.registry.tool_search_mc_sites(self.event, "someuniqueid123 crash")
        self.assertIn("github_token", res1)
        self.assertEqual(gh_calls, 1)
        res2 = await self.registry.tool_search_mc_sites(self.event, "anotheruniqueid456 crash")
        self.assertIn("已跳过重复请求", res2)
        self.assertEqual(gh_calls, 1)

    async def test_mod_fix_status_deps_wrong_build_token_stats_and_no_event_kwarg(self):
        self.context.provider_ids.add("provider-a")
        cfg = ConfigManager({"analyze_select_provider": "provider-a", "tool_timeout_sec": 30, "enable_self_verification": False})
        recorded_tokens: list[tuple] = []

        class FakeTokenStats:
            async def record(self, uid, sid, inp, out, src):
                recorded_tokens.append((uid, sid, inp, out, src))

        reg = ToolRegistry(
            self.context, cfg, self.runtime, self.file_adapter, self.http_adapter,
            self.privacy, self.extraction_domain, token_stats=FakeTokenStats(),
        )

        # Case 1: Modrinth dependencies resolved + judge_with_llm omits `event` kwarg & records token stats
        async def fake_deps_json(url, timeout, headers=None):
            if "api.modrinth.com/v2/project/p-iris/version" in url:
                return [
                    {
                        "id": "v2",
                        "project_id": "p-iris",
                        "version_number": "1.8.1",
                        "date_published": "2026-06-01T00:00:00Z",
                        "loaders": ["neoforge"],
                        "game_versions": ["1.21.1"],
                        "changelog": "Fixed Sodium VertexSerializerRegistry incompatibility.",
                    },
                    {
                        "id": "v1",
                        "project_id": "p-iris",
                        "version_number": "1.8.0",
                        "date_published": "2026-05-01T00:00:00Z",
                        "loaders": ["neoforge"],
                        "game_versions": ["1.21.1"],
                        "changelog": "Current.",
                        "dependencies": [
                            {"dependency_type": "required", "project_id": "p-sodium"},
                            {"dependency_type": "incompatible", "project_id": "p-bad"},
                        ],
                    },
                ]
            if "api.modrinth.com/v2/project/iris" in url:
                return {"id": "p-iris", "slug": "iris", "title": "Iris", "loaders": ["neoforge"], "game_versions": ["1.21.1"]}
            if "api.modrinth.com/v2/project/p-sodium" in url:
                return {"id": "p-sodium", "slug": "sodium"}
            if "api.modrinth.com/v2/project/p-bad" in url:
                return {"id": "p-bad", "slug": "badopt"}
            return []

        async def strict_llm_generate(*, chat_provider_id, system_prompt, prompt):
            # Must NOT receive stray `event` kwarg (matches AstrBot Context.llm_generate)
            self.assertIn("badopt", prompt)
            self.assertIn("incompatible", prompt)
            return SimpleNamespace(
                completion_text=json.dumps(
                    {
                        "fix_status": "fixed_likely",
                        "update_recommendation": "recommend_update",
                        "evidence": [{"evidence_id": "M1", "quote": "Fixed Sodium VertexSerializerRegistry", "why_related": "匹配"}],
                        "reasoning": "1.8.1 已修复。",
                    },
                    ensure_ascii=False,
                ),
                usage=SimpleNamespace(input=320, output=45),
            )

        self.http_adapter.http_get_json = AsyncMock(side_effect=fake_deps_json)
        self.context.llm_generate = strict_llm_generate
        raw = await reg.tool_check_mod_fix_status(
            self.event, "VertexSerializerRegistry error", "1.21.1", "neoforge",
            [{"name": "Iris", "version": "1.8.0", "mod_id": "iris"}],
        )
        r0 = json.loads(raw)["results"][0]
        self.assertEqual({d["project"] for d in r0["current_dependencies"]}, {"sodium", "badopt"})
        self.assertEqual(len(recorded_tokens), 1)
        self.assertEqual(recorded_tokens[0][2:], (320, 45, "mod_fix_status"))

        # Case 2: Wrong-MC/loader build detection via unfiltered version fallback
        async def fake_wrong_build(url, timeout, headers=None):
            if "api.modrinth.com/v2/project/p-foo/version?" in url:
                return []
            if url.endswith("api.modrinth.com/v2/project/p-foo/version"):
                return [{"id": "vf1", "version_number": "1.0.0-fabric", "game_versions": ["1.20.4"], "loaders": ["fabric"]}]
            if "api.modrinth.com/v2/project/foomod" in url:
                return {"id": "p-foo", "slug": "foomod", "title": "FooMod", "loaders": ["neoforge", "fabric"], "game_versions": ["1.20.4", "1.21.1"]}
            return []

        self.http_adapter.http_get_json = AsyncMock(side_effect=fake_wrong_build)
        raw_wb = await reg.tool_check_mod_fix_status(
            self.event, "class load error", "1.21.1", "neoforge",
            [{"name": "FooMod", "version": "1.0.0-fabric", "mod_id": "foomod"}],
        )
        r_wb = json.loads(raw_wb)["results"][0]
        self.assertIn("wrong_build_detected", r_wb)
        self.assertEqual(r_wb["wrong_build_detected"]["supported_loaders"], ["fabric"])
        self.assertIn("不匹配", r_wb["reasoning"])

        # Case 3: Deterministic NETWORK_SEARCH_NOTICE appended even when LLM omits it and Pass-2 is off
        reg.register_tools()
        self.context.tool_loop_agent = AsyncMock(
            return_value=SimpleNamespace(
                completion_text="核心问题：\n测试。\n\n关键证据：\n- E1: err\n\n解决步骤：\n1. 处理；依据：E1；可逆：备份\n\n补充确认：\n- 无"
            )
        )
        svc = AnalysisService(self.context, cfg, self.runtime, DummyPromptManager(), reg, MetricsService())
        final_md = await svc.analyze_with_llm(self.event, "latest.log", "C", "ERROR err", [], "provider-a")
        self.assertIn(NETWORK_SEARCH_NOTICE, final_md)


if __name__ == "__main__":
    unittest.main()
