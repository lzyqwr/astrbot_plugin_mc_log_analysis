from __future__ import annotations

# ruff: noqa: E402

import shutil
import unittest
from pathlib import Path

from tests.support import (
    DATA_ROOT,
    FakeContext,
    FakeEvent,
    FakeFileComponent,
    install_astrbot_stubs,
)

install_astrbot_stubs()

from main import LogAnalyzer


class FacadeAndCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.case_root = DATA_ROOT / "facade"
        shutil.rmtree(self.case_root, ignore_errors=True)
        self.case_root.mkdir(parents=True, exist_ok=True)

    async def collect_results(self, agen):
        return [item async for item in agen]

    async def test_send_debug_log(self):
        plugin = LogAnalyzer(FakeContext(), {})
        plugin.runtime.debug_log_path.write_text("debug log", encoding="utf-8")
        event = FakeEvent()
        results = await self.collect_results(plugin.send_debug_log(event))
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].payload)

    async def test_on_message_provider_not_configured(self):
        context = FakeContext(provider_ids={"provider-a"})
        plugin = LogAnalyzer(context, {})
        plugin.prompt_manager.prompts = {
            "analyze_system": "z",
            "analyze_user": "k",
        }
        plugin.prompt_manager.prompts_ready = True
        event = FakeEvent(
            messages=[
                FakeFileComponent(
                    name="latest.log", source=str(self.case_root / "latest.log")
                )
            ]
        )
        results = await self.collect_results(plugin.on_message(event))
        self.assertEqual(len(results), 1)
        self.assertIn("analyze_select_provider", results[0].payload)
        self.assertNotIn("map_select_provider", results[0].payload)

    async def test_on_message_runs_with_analyze_provider_only(self):
        log_path = self.case_root / "latest.log"
        log_path.write_text(
            "\n".join(
                [
                    "[00:10:02] [main/INFO]: Minecraft Version: 1.20.1",
                    "[00:10:03] [main/INFO]: Fabric Loader 0.15.11",
                    "[00:10:05] [main/ERROR]: java.lang.RuntimeException: Boot failed",
                    "[00:10:05] [main/ERROR]: Caused by: java.lang.ClassNotFoundException: com.example.MissingClass",
                    "[00:10:05] [main/ERROR]: at com.example.Loader.load(Loader.java:42)",
                ]
            ),
            encoding="utf-8",
        )
        context = FakeContext(provider_ids={"provider-a"})
        plugin = LogAnalyzer(context, {"analyze_select_provider": "provider-a"})
        plugin.prompt_manager.prompts = {
            "analyze_system": "z",
            "analyze_user": "k {{content}}",
        }
        plugin.prompt_manager.prompts_ready = True
        event = FakeEvent(
            messages=[FakeFileComponent(name="latest.log", source=str(log_path))]
        )

        results = await self.collect_results(plugin.on_message(event))

        self.assertGreaterEqual(len(results), 2)
        self.assertIn("正在分析", results[0].payload)
        self.assertTrue(results[-1].payload)

    async def test_html_render_downloads_url_image_for_forward_message(self):
        log_path = self.case_root / "latest-local-image.log"
        log_path.write_text(
            "\n".join(
                [
                    "[00:10:02] [main/INFO]: Minecraft Version: 1.20.1",
                    "[00:10:05] [main/ERROR]: java.lang.RuntimeException: Boot failed",
                ]
            ),
            encoding="utf-8",
        )
        context = FakeContext(provider_ids={"provider-a"})
        plugin = LogAnalyzer(context, {"analyze_select_provider": "provider-a"})
        plugin.prompt_manager.prompts = {
            "analyze_system": "z",
            "analyze_user": "k {{content}}",
        }
        plugin.prompt_manager.prompts_ready = True
        image_path = self.case_root / "downloaded-render.png"
        image_path.write_bytes(b"png")

        async def fake_html_render(template, values, options=None):
            self.assertEqual(options["viewport_width"], 640)
            self.assertEqual(options["viewport_height"], 640)
            return "https://example.com/rendered.png"

        async def fake_download_rendered_image(url):
            self.assertEqual(url, "https://example.com/rendered.png")
            return str(image_path)

        plugin.rendering_adapter.html_render_func = fake_html_render
        plugin.rendering_adapter.download_rendered_image = fake_download_rendered_image
        event = FakeEvent(
            messages=[FakeFileComponent(name="latest.log", source=str(log_path))]
        )

        results = await self.collect_results(plugin.on_message(event))

        forwarded_nodes = results[-1].payload[0].nodes
        image = forwarded_nodes[1].content[0]
        actual_path = Path(getattr(image, "value", None) or getattr(image, "path", ""))
        self.assertTrue(actual_path.exists())
        self.assertEqual(actual_path.read_bytes(), b"png")

    async def test_plain_text_render_mode_sends_plain_result(self):
        log_path = self.case_root / "latest-plain-text.log"
        log_path.write_text(
            "\n".join(
                [
                    "[00:10:02] [main/INFO]: Minecraft Version: 1.20.1",
                    "[00:10:05] [main/ERROR]: java.lang.RuntimeException: Boot failed",
                ]
            ),
            encoding="utf-8",
        )
        context = FakeContext(provider_ids={"provider-a"})
        context.next_llm_text = "纯文本分析结果"
        plugin = LogAnalyzer(
            context,
            {"analyze_select_provider": "provider-a", "render_mode": "plain_text"},
        )
        plugin.prompt_manager.prompts = {
            "analyze_system": "z",
            "analyze_user": "k {{content}}",
        }
        plugin.prompt_manager.prompts_ready = True
        event = FakeEvent(
            messages=[FakeFileComponent(name="latest.log", source=str(log_path))]
        )

        results = await self.collect_results(plugin.on_message(event))

        self.assertIsInstance(results[-1].payload, str)
        self.assertIn("分析完成", results[-1].payload)
        self.assertIn("纯文本分析结果", results[-1].payload)

    async def test_weixin_oc_hub_forces_plain_text_output(self):
        log_path = self.case_root / "latest-weixin-hub.log"
        log_path.write_text(
            "\n".join(
                [
                    "[00:10:02] [main/INFO]: Minecraft Version: 1.20.1",
                    "[00:10:05] [main/ERROR]: java.lang.RuntimeException: Boot failed",
                ]
            ),
            encoding="utf-8",
        )
        context = FakeContext(provider_ids={"provider-a"})
        context.next_llm_text = "Hub 纯文本分析结果"
        plugin = LogAnalyzer(
            context,
            {"analyze_select_provider": "provider-a", "render_mode": "html_to_image"},
        )
        plugin.prompt_manager.prompts = {
            "analyze_system": "z",
            "analyze_user": "k {{content}}",
        }
        plugin.prompt_manager.prompts_ready = True

        async def fail_html_render(template, values, options=None):
            raise AssertionError("weixin_oc_hub should not render HTML output")

        plugin.rendering_adapter.html_render_func = fail_html_render
        event = FakeEvent(
            messages=[FakeFileComponent(name="latest.log", source=str(log_path))],
            platform_name="weixin_oc_hub",
            session_id="wx_001%remote-user",
        )

        results = await self.collect_results(plugin.on_message(event))

        self.assertGreaterEqual(len(results), 2)
        self.assertIsInstance(results[-1].payload, str)
        self.assertIn("分析完成", results[-1].payload)
        self.assertIn("Hub 纯文本分析结果", results[-1].payload)
        self.assertFalse(hasattr(results[-1].payload, "nodes"))

    async def test_weixin_oc_hub_whitelist_matches_remote_user(self):
        log_path = self.case_root / "latest-hub-remote-whitelist.log"
        log_path.write_text(
            "\n".join(
                [
                    "[00:10:02] [main/INFO]: Minecraft Version: 1.20.1",
                    "[00:10:05] [main/ERROR]: java.lang.RuntimeException: Boot failed",
                ]
            ),
            encoding="utf-8",
        )
        context = FakeContext(provider_ids={"provider-a"})
        plugin = LogAnalyzer(
            context,
            {
                "analyze_select_provider": "provider-a",
                "session_whitelist": ["remote-user"],
            },
        )
        plugin.prompt_manager.prompts = {
            "analyze_system": "z",
            "analyze_user": "k {{content}}",
        }
        plugin.prompt_manager.prompts_ready = True
        event = FakeEvent(
            messages=[FakeFileComponent(name="latest.log", source=str(log_path))],
            platform_name="weixin_oc_hub",
            session_id="wx_001%remote-user",
        )

        results = await self.collect_results(plugin.on_message(event))

        self.assertGreaterEqual(len(results), 2)
        self.assertIn("正在分析", results[0].payload)

    async def test_weixin_oc_hub_whitelist_matches_unified_origin(self):
        log_path = self.case_root / "latest-hub-unified-whitelist.log"
        log_path.write_text(
            "\n".join(
                [
                    "[00:10:02] [main/INFO]: Minecraft Version: 1.20.1",
                    "[00:10:05] [main/ERROR]: java.lang.RuntimeException: Boot failed",
                ]
            ),
            encoding="utf-8",
        )
        unified_origin = "weixin_oc_hub:FriendMessage:wx_001%remote-user"
        context = FakeContext(provider_ids={"provider-a"})
        plugin = LogAnalyzer(
            context,
            {
                "analyze_select_provider": "provider-a",
                "session_whitelist": [unified_origin],
            },
        )
        plugin.prompt_manager.prompts = {
            "analyze_system": "z",
            "analyze_user": "k {{content}}",
        }
        plugin.prompt_manager.prompts_ready = True
        event = FakeEvent(
            messages=[FakeFileComponent(name="latest.log", source=str(log_path))],
            platform_name="weixin_oc_hub",
            session_id="wx_001%remote-user",
            unified_msg_origin=unified_origin,
        )

        results = await self.collect_results(plugin.on_message(event))

        self.assertGreaterEqual(len(results), 2)
        self.assertIn("正在分析", results[0].payload)

    async def test_blacklist_mode_ignores_blocked_session(self):
        plugin = LogAnalyzer(
            FakeContext(),
            {
                "session_filter_mode": "blacklist",
                "session_blacklist": ["session-blocked"],
            },
        )
        plugin.prompt_manager.prompts_ready = False
        event = FakeEvent(
            messages=[
                FakeFileComponent(
                    name="latest.log", source=str(self.case_root / "latest.log")
                )
            ],
            session_id="session-blocked",
        )

        results = await self.collect_results(plugin.on_message(event))

        self.assertEqual(results, [])

    async def test_blacklist_mode_allows_unlisted_session(self):
        log_path = self.case_root / "latest-blacklist-allowed.log"
        log_path.write_text(
            "\n".join(
                [
                    "[00:10:02] [main/INFO]: Minecraft Version: 1.20.1",
                    "[00:10:05] [main/ERROR]: java.lang.RuntimeException: Boot failed",
                ]
            ),
            encoding="utf-8",
        )
        context = FakeContext(provider_ids={"provider-a"})
        plugin = LogAnalyzer(
            context,
            {
                "analyze_select_provider": "provider-a",
                "session_filter_mode": "blacklist",
                "session_blacklist": ["session-blocked"],
            },
        )
        plugin.prompt_manager.prompts = {
            "analyze_system": "z",
            "analyze_user": "k {{content}}",
        }
        plugin.prompt_manager.prompts_ready = True
        event = FakeEvent(
            messages=[FakeFileComponent(name="latest.log", source=str(log_path))],
            session_id="session-allowed",
        )

        results = await self.collect_results(plugin.on_message(event))

        self.assertGreaterEqual(len(results), 2)
        self.assertIn("正在分析", results[0].payload)

    async def test_weixin_oc_hub_blacklist_matches_remote_user(self):
        plugin = LogAnalyzer(
            FakeContext(),
            {
                "session_filter_mode": "blacklist",
                "session_blacklist": ["remote-user"],
            },
        )
        plugin.prompt_manager.prompts_ready = False
        event = FakeEvent(
            messages=[
                FakeFileComponent(
                    name="latest.log", source=str(self.case_root / "latest.log")
                )
            ],
            platform_name="weixin_oc_hub",
            session_id="wx_001%remote-user",
        )

        results = await self.collect_results(plugin.on_message(event))

        self.assertEqual(results, [])

    async def test_on_message_runs_for_whitelisted_session(self):
        log_path = self.case_root / "latest-whitelist.log"
        log_path.write_text(
            "\n".join(
                [
                    "[00:10:02] [main/INFO]: Minecraft Version: 1.20.1",
                    "[00:10:03] [main/ERROR]: java.lang.RuntimeException: Boot failed",
                    "[00:10:03] [main/ERROR]: Caused by: java.lang.IllegalStateException: Missing dependency",
                ]
            ),
            encoding="utf-8",
        )
        context = FakeContext(provider_ids={"provider-a"})
        plugin = LogAnalyzer(
            context,
            {
                "analyze_select_provider": "provider-a",
                "session_whitelist": ["session-1", "session-2"],
            },
        )
        plugin.prompt_manager.prompts = {
            "analyze_system": "z",
            "analyze_user": "k {{content}}",
        }
        plugin.prompt_manager.prompts_ready = True
        event = FakeEvent(
            messages=[FakeFileComponent(name="latest.log", source=str(log_path))],
            session_id="session-2",
        )

        results = await self.collect_results(plugin.on_message(event))

        self.assertGreaterEqual(len(results), 2)
        self.assertIn("正在分析", results[0].payload)
        self.assertTrue(results[-1].payload)

    async def test_on_message_ignores_non_whitelisted_session(self):
        plugin = LogAnalyzer(FakeContext(), {"session_whitelist": ["session-allow"]})
        plugin.prompt_manager.prompts_ready = False
        event = FakeEvent(
            messages=[
                FakeFileComponent(
                    name="latest.log", source=str(self.case_root / "latest.log")
                )
            ],
            session_id="session-blocked",
        )

        results = await self.collect_results(plugin.on_message(event))

        self.assertEqual(results, [])

    async def test_on_message_prompt_missing(self):
        plugin = LogAnalyzer(FakeContext(), {})
        plugin.prompt_manager.prompts_ready = False
        plugin.prompt_manager.load_prompts = lambda: setattr(
            plugin.prompt_manager, "prompts_ready", False
        )
        event = FakeEvent(
            messages=[
                FakeFileComponent(
                    name="latest.log", source=str(self.case_root / "latest.log")
                )
            ]
        )
        results = await self.collect_results(plugin.on_message(event))
        self.assertEqual(len(results), 1)
        self.assertIn("模板缺失", results[0].payload)

    async def test_archive_auto_link_matches_instance_and_respects_limit(self):
        import zipfile

        hollow_crash = "\n".join(
            [
                "---- Minecraft Crash Report ----",
                "Time: 2026-04-01 12:00:00",
                "Description: mouseClicked event handler",
                "java.lang.IllegalStateException: Failed to load registries due to above errors",
                "\tat net.minecraft.class_7655.method_45121(class_7655.java:181)",
            ]
        )
        old_latest = "[10:00:00] [main/ERROR]: Registry loading errors: OLD_INSTANCE_MARKER"
        new_latest = "[12:00:00] [main/ERROR]: Registry loading errors: NEW_INSTANCE_MARKER"

        # Case 1: Only old instance has latest.log -> must NOT cross-link into new/crash-reports/crash.txt
        zip_cross = self.case_root / "cross_instance.zip"
        with zipfile.ZipFile(zip_cross, "w") as zf:
            zf.writestr("old/logs/latest.log", old_latest)
            zf.writestr("new/crash-reports/crash-2026-04-01.txt", hollow_crash)
        plugin_1 = LogAnalyzer(FakeContext(), {"read_archive_file_limit": 1})
        res_cross = await plugin_1.coordinator.extract_from_archive(
            zip_cross, self.case_root / "work_cross", run_id="t-cross"
        )
        self.assertNotIn("OLD_INSTANCE_MARKER", res_cross.content)
        self.assertNotIn("归档联动补充", res_cross.content)

        # Case 2: Both old and new instances have latest.log -> must link ONLY new/logs/latest.log
        zip_both = self.case_root / "both_instances.zip"
        with zipfile.ZipFile(zip_both, "w") as zf:
            zf.writestr("old/logs/latest.log", old_latest)
            zf.writestr("new/logs/latest.log", new_latest)
            zf.writestr("new/crash-reports/crash-2026-04-01.txt", hollow_crash)
        plugin_2 = LogAnalyzer(FakeContext(), {"read_archive_file_limit": 1})
        res_both = await plugin_2.coordinator.extract_from_archive(
            zip_both, self.case_root / "work_both", run_id="t-both"
        )
        self.assertIn("NEW_INSTANCE_MARKER", res_both.content)
        self.assertNotIn("OLD_INSTANCE_MARKER", res_both.content)
        self.assertIn("归档联动补充: new/logs/latest.log", res_both.content)

        # Case 3: read_archive_file_limit=0 disables auto-linking even for same instance
        plugin_0 = LogAnalyzer(FakeContext(), {"read_archive_file_limit": 0})
        res_disabled = await plugin_0.coordinator.extract_from_archive(
            zip_both, self.case_root / "work_limit0", run_id="t-limit0"
        )
        self.assertNotIn("NEW_INSTANCE_MARKER", res_disabled.content)
        self.assertNotIn("归档联动补充", res_disabled.content)


if __name__ == "__main__":
    unittest.main()
