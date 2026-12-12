from __future__ import annotations

# ruff: noqa: E402

import shutil
import unittest
from pathlib import Path

from jinja2 import Environment

from tests.support import (
    DATA_ROOT,
    FakeContext,
    FakeEvent,
    FakeFileComponent,
    install_astrbot_stubs,
)

install_astrbot_stubs()

from main import LogAnalyzer
from mc_log.adapters.report_html import (
    build_report_render_context,
    parse_diagnostic_report,
)

TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "assets" / "html_to_image.html.j2"


class HtmlRenderingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.case_root = DATA_ROOT / "html_rendering"
        shutil.rmtree(self.case_root, ignore_errors=True)
        self.case_root.mkdir(parents=True, exist_ok=True)

    def test_parse_structured_report_semicolon_and_bracket_steps(self):
        report_md = """核心问题：
RevelationFix 4.9 的 QuietusEffect.onDeath 抛出 NullPointerException 导致崩溃。

关键证据：
- E1: QuietusEffect.onDeath(QuietusEffect.java:83) 抛 NullPointerException
- E2: 崩溃实体为 goety:wither_skeleton_servant

解决步骤：
1. 先备份存档，再开启 forge-server.toml 的 removeErroringEntities = true；依据：E2；可逆：备份可回滚；风险：低；端：Client
2. 若仍复现，临时移出 RevelationFix 做隔离验证；可逆：保留原 jar 随时放回。[风险：中] [端：Both]

补充确认：
- 无

请注意，以下部分信息来源于网络搜索，仅供参考，请谨慎判断其准确性。"""

        parsed = parse_diagnostic_report(report_md)
        self.assertTrue(parsed.is_structured)
        self.assertFalse(parsed.is_uncertain)
        self.assertEqual(len(parsed.core_issue), 1)
        self.assertEqual(len(parsed.evidence), 2)
        self.assertEqual(parsed.evidence[0].tag, "E1")
        self.assertEqual(len(parsed.steps), 2)

        step1 = parsed.steps[0]
        self.assertEqual(step1.number, "1")
        self.assertEqual(step1.evidence, "E2")
        self.assertEqual(step1.reversible, "备份可回滚")
        self.assertEqual(step1.risk, "低")
        self.assertEqual(step1.side, "Client")
        self.assertNotIn("依据：", step1.action)

        step2 = parsed.steps[1]
        self.assertEqual(step2.number, "2")
        self.assertEqual(step2.reversible, "保留原 jar 随时放回")
        self.assertEqual(step2.risk, "中")
        self.assertEqual(step2.side, "Both")
        self.assertNotIn("[风险", step2.action)

        self.assertTrue(parsed.no_confirmation_needed)
        self.assertIn("网络搜索", parsed.network_notice)

    def test_uncertain_report_and_privacy_tags_and_xss_escaping(self):
        report_md = """核心问题：
UNCERTAIN：仅见主机 <HOST>（<IP>）断开与玩家 <USER> 超时，<script>alert(1)</script> 缺少堆栈。

关键证据：
- E1: 客户端地址 <LAN_IP>，安装路径 <PATH> 出现 IOException

解决步骤：
1. 核对服务端配置；依据：E1；可逆：无改动；风险：高；端：Server

补充确认：
- 请提供完整 latest.log"""

        ctx = build_report_render_context(
            report_md,
            time_str="2026/12/13 01:17",
            image_width=640,
            source_name="crash_<evil>.log",
            strategy="C",
            elapsed=12.34,
        )
        self.assertEqual(ctx["status_kind"], "uncertain")
        self.assertEqual(ctx["status_label"], "待补充确认")
        self.assertEqual(ctx["elapsed_text"], "12.3s")
        self.assertEqual(ctx["strategy_label"], "策略 C")

        report_html = str(ctx["report_html"])
        self.assertIn("hero-uncertain", report_html)
        self.assertIn("UNCERTAIN · 证据不足", report_html)
        self.assertIn("&lt;HOST&gt;", report_html)
        self.assertIn("&lt;IP&gt;", report_html)
        self.assertIn("&lt;PATH&gt;", report_html)
        self.assertIn("tok-privacy", report_html)
        self.assertIn("risk-high", report_html)
        self.assertIn("side-server", report_html)
        self.assertNotIn("<script>alert(1)</script>", report_html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", report_html)

        # Render template under both autoescape=False and autoescape=True
        tmpl_text = TEMPLATE_PATH.read_text(encoding="utf-8")
        for autoescape in (False, True):
            rendered = Environment(autoescape=autoescape).from_string(tmpl_text).render(**ctx)
            self.assertIn("hero-uncertain", rendered)
            self.assertIn("crash_&lt;evil&gt;.log", rendered)
            self.assertNotIn("<script>alert(1)</script>", rendered)
            self.assertNotIn("unpkg.com", rendered)

    def test_fallback_markdown_and_standalone_template(self):
        md = """## 非有效日志

请上传 `latest.log` 与 **crash-report**，忽略 <script>x</script>。

> 提示：可在 `.minecraft/logs/` 找到。

```text
line 1 <tag>
```"""
        ctx = build_report_render_context(
            md,
            time_str="2026/12/13 01:20",
            image_width=640,
        )
        self.assertEqual(ctx["status_kind"], "notice")
        html_part = str(ctx["report_html"])
        self.assertIn("fallback-card", html_part)
        self.assertIn("code-block", html_part)
        self.assertIn("md-quote", html_part)
        self.assertNotIn("<script>x</script>", html_part)
        self.assertIn("line 1 &lt;tag&gt;", html_part)

        # Standalone template render with legacy keys only (no report_html)
        tmpl_text = TEMPLATE_PATH.read_text(encoding="utf-8")
        standalone = Environment(autoescape=False).from_string(tmpl_text).render(
            message="legacy plain text",
            time="2026/12/13 01:20",
            image_width=640,
        )
        self.assertIn("raw-fallback", standalone)
        self.assertIn("legacy plain text", standalone)

    async def test_coordinator_passes_render_metadata_to_html_render(self):
        log_path = self.case_root / "crash-2026-12-13.txt"
        log_path.write_text(
            "\n".join(
                [
                    "---- Minecraft Crash Report ----",
                    "Minecraft Version: 1.20.1",
                    "java.lang.NullPointerException: boom",
                    "    at com.example.Mod.tick(Mod.java:42)",
                ]
            ),
            encoding="utf-8",
        )
        context = FakeContext(provider_ids={"provider-a"})
        context.next_llm_text = (
            "核心问题：\n示例模组抛 NullPointerException。\n\n"
            "关键证据：\n- E1: com.example.Mod.tick(Mod.java:42)\n\n"
            "解决步骤：\n1. 备份存档并反馈作者；依据：E1；可逆：无需改动；风险：低；端：Client\n\n"
            "补充确认：\n- 无"
        )
        plugin = LogAnalyzer(context, {"analyze_select_provider": "provider-a"})
        plugin.prompt_manager.prompts = {
            "analyze_system": "z",
            "analyze_user": "k {{content}}",
        }
        plugin.prompt_manager.prompts_ready = True
        captured: dict = {}
        image_path = self.case_root / "rendered.png"
        image_path.write_bytes(b"png")

        async def fake_html_render(template, values, options=None):
            captured["values"] = values
            captured["options"] = options
            return str(image_path)

        plugin.rendering_adapter.html_render_func = fake_html_render
        event = FakeEvent(
            messages=[FakeFileComponent(name="crash-2026-12-13.txt", source=str(log_path))]
        )

        results = [item async for item in plugin.on_message(event)]
        self.assertGreaterEqual(len(results), 2)
        self.assertEqual(captured["values"]["source_name"], "crash-2026-12-13.txt")
        self.assertEqual(captured["values"]["status_kind"], "diagnosed")
        self.assertTrue(captured["values"]["report_html"])
        self.assertTrue(captured["values"]["elapsed_text"])
        self.assertEqual(captured["options"]["viewport_width"], 640)
        self.assertEqual(captured["options"]["viewport_height"], 640)


if __name__ == "__main__":
    unittest.main()
