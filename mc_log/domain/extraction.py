from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable, Iterable

from astrbot.api import logger

from .privacy import is_likely_version_quad


MAX_SECTION_LINES = 400
STRATEGY_C_HEAD_TAIL_LINES = 180
STRATEGY_C_WINDOW_LINES = 8
STRATEGY_C_STRONG_SCORE = 4
DEFAULT_STRATEGY_C_MUST_KEEP_WINDOW_LINES = 12
STRATEGY_C_SILENT_TAIL_LINES = 12
STRATEGY_C_MAX_BLOCK_FRAMES_HEAD = 14
STRATEGY_C_MAX_BLOCK_FRAMES_TAIL = 4
STRATEGY_C_MAX_MOD_FRAMES_PER_SECTION = 24
STRATEGY_A_MAX_INLINE_MODS = 14
STRATEGY_A_MAX_HS_ERR_FRAMES = 28
MAX_SINGLE_LINE_CHARS = 1800

ERROR_LINE_RE = re.compile(
    r"(ERROR|WARN|Exception|Caused by|FATAL|SEVERE|Failed|Stacktrace|Problematic frame|siginfo|"
    r"EXCEPTION_ACCESS_VIOLATION|SIGSEGV|SIGABRT|exit code -?[1-9]|"
    r"Error:\s*(?:VM\s+option|The\s+unlock\s+option|Unrecognized|Invalid|Could\s+not\s+create|A\s+fatal\s+exception)|"
    r"Unrecognized\s+VM\s+option|Invalid\s+(?:initial|maximum)\s+heap\s+size)",
    re.IGNORECASE,
)
TIMESTAMP_LINE_RE = re.compile(
    r"^\s*(?:"
    r"\[\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?\]|"
    r"\[\d{1,2}(?:[A-Za-z]{3}|\d{1,2}月)\d{4}\s+\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?\]|"
    r"\[\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?\]|"
    r"\[\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?\s+(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|SEVERE)\]|"
    r"\[\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?\s+(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|SEVERE)\]|"
    r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,9}Z?)?|"
    r"\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?\s+[IWEFD]\s+|"
    r"\[\d{2}[/:]\d{2}[/:]\d{2}(?:\.\d{1,3})?\]"
    r")",
    re.I,
)
CAUSE_LINE_RE = re.compile(r"^\s*Caused by(?:\s+\d+)?:", re.I)
VERSION_LINE_RE = re.compile(
    r"^\s*(?:"
    r"Loading\s+Minecraft\b.*\b(?:Fabric\s+Loader|Forge|NeoForge|Quilt\s+Loader)\b|"
    r"Minecraft\s+Version(?:\s+ID)?(?:\s*[:=]|\s+\d)|"
    r"Launched\s+Version\s*:|"
    r"Starting\s+minecraft\s+server\s+version\s+\S+|"
    r"This\s+server\s+is\s+running\s+(?:Paper|Purpur|Spigot|CraftBukkit|Bukkit|Pufferfish|Leaf|Leaves|Folia|Mohist|Arclight|CatServer|Velocity|BungeeCord|Waterfall)\b|"
    r"Forge\s+Mod\s+Loader\s+version\s+\S+\s+for\s+Minecraft\s+\S+|"
    r"Detected\s+mod\s+loader\s+\S+|"
    r"ModLauncher\s+running:\s+args\s+\[|"
    r"(?:▷\s*)?(?:Minecraft\s+Info|Selected\s+Minecraft\s+version|Java\s+Runtime|Renderer)\s*:|"
    r"(?:Fabric|Quilt)\s*Loader(?:\s*Version)?(?:\s*[:=]|\s+\d)|"
    r"(?:Neo)?Forge(?:\s*Version)?(?:\s*[:=]|\s+\d)|"
    r"ModLauncher\s+\d+\S*\s+starting:\s+java\s+version\b|"
    r"Java\s+is\s+(?:Java\s+HotSpot|OpenJDK)\b|"
    r"JVM\s+identified\s+as\b|"
    r"-\s+java\s+\d+(?:\.\d+)*\b|"
    r"OpenJDK\s+(?:64-Bit|Android|Runtime)\b|"
    r"(?:Java|JVM|JRE|Runtime)(?:\s+VM)?\s*Version(?:\s*[:=]|\s+\d)|"
    r"#\s*(?:JRE\s+version|Java\s+VM)\s*:|"
    r"(?:JVM\s+Flags|jvm_args)\s*:|"
    r"Launch\s+command\s*:|"
    r"Command\s+Line\s*:|"
    r"Backend\s+(?:library|API)\s*:|"
    r"(?:Using\s+GLES|Targeting\s+OpenGL|Initialising\s+gl4es|Using\s+graphics\s+(?:backend|device)|Trying\s+GL\s+version)\b|"
    r"Dependencies\s+overridden\s+for\b|"
    r"(?:OpenGL|GPU|GL\s+info)\s*:|"
    r"OS\s*:|"
    r"CPU\s*:|"
    r"Memory\s*:|"
    r"Loaded\s+Shaderpack\s*:|"
    r"Unsupported\s+JNI\s+version\s+detected\b"
    r")",
    re.I,
)
ENV_SLOT_PATTERNS: tuple[tuple[str, re.Pattern[str], int], ...] = (
    (
        "mc_version",
        re.compile(
            r"^\s*(?:Loading\s+Minecraft\b|Minecraft\s+Version|Launched\s+Version:|"
            r"Starting\s+minecraft\s+server\s+version\b|Forge\s+Mod\s+Loader\s+version\s+\S+\s+for\s+Minecraft\b|"
            r"ModLauncher\s+running:\s+args\s+\[|(?:▷\s*)?Minecraft\s+Info:)",
            re.I,
        ),
        2,
    ),
    (
        "loader",
        re.compile(
            r"^\s*(?:(?:Fabric|Quilt)\s*Loader|(?:Neo)?Forge(?:\s*Version)?|Detected\s+mod\s+loader\b|"
            r"This\s+server\s+is\s+running\b)",
            re.I,
        ),
        2,
    ),
    (
        "java",
        re.compile(
            r"^\s*(?:(?:Java|JVM|JRE|Runtime)(?:\s+VM)?\s*Version|Java\s+is\s+(?:Java\s+HotSpot|OpenJDK)\b|"
            r"ModLauncher\s+\d+\S*\s+starting:\s+java\s+version\b|(?:▷\s*)?Java\s+Runtime:|"
            r"-\s+java\s+\d+(?:\.\d+)*\b|OpenJDK\s+(?:64-Bit|Android|Runtime)\b|"
            r"#\s*(?:JRE\s+version|Java\s+VM):)",
            re.I,
        ),
        2,
    ),
    (
        "launch_args",
        re.compile(r"^\s*(?:JVM\s+Flags:|jvm_args:|Launch\s+command:|Command\s+Line:)", re.I),
        2,
    ),
    (
        "hardware",
        re.compile(
            r"^\s*(?:Backend\s+(?:library|API):|OpenGL:|GPU:|GL\s+info:|Trying\s+GL\s+version\b|"
            r"Using\s+graphics\s+(?:backend|device)\b|(?:▷\s*)?Renderer:|OS:|CPU:|Memory:|Dependencies\s+overridden\s+for\b)",
            re.I,
        ),
        4,
    ),
    (
        "shader_pack",
        re.compile(r"^\s*Loaded\s+Shaderpack:", re.I),
        2,
    ),
)
CRASH_SAVED_RE = re.compile(
    r"(?:This\s+)?crash\s+report\s+(?:has\s+been\s+)?saved\s+to|"
    r"An\s+error\s+report\s+file\s+with\s+more\s+information\s+is\s+saved\s+as",
    re.I,
)
FAILED_STACKTRACE_RE = re.compile(
    r"\b(?:Failed\s+to|Could\s+not|Unable\s+to|Error\s+occurred\s+while|Encountered\s+an\s+unexpected)\b|"
    r"\bFailed\b|Stacktrace",
    re.I,
)
FATAL_EXCEPTION_RE = re.compile(
    r"\bFATAL\b|\bSEVERE\b|Exception|(?:\w+Error\b)|Throwable|LinkageError|"
    r"Caused\s+by(?:\s+\d+)?:|Suppressed:|Problematic\s+frame|siginfo|"
    r"EXCEPTION_ACCESS_VIOLATION|\bSIGSEGV\b|\bSIGABRT\b|\bSIGBUS\b|\bSIGILL\b|"
    r"A\s+fatal\s+error\s+has\s+been\s+detected|"
    r"Error:\s*(?:VM\s+option|The\s+unlock\s+option|Unrecognized\s+(?:VM\s+)?option|"
    r"Invalid\s+(?:initial|maximum)\s+heap\s+size|Could\s+not\s+create\s+the\s+Java\s+Virtual\s+Machine|"
    r"A\s+fatal\s+exception)|"
    r"Failure\s+details:|Timed\s+out\s+trying\s+to\s+setup\s+the\s+Game\s+Window|"
    r"Unrecognized\s+VM\s+option\b|Invalid\s+(?:initial|maximum)\s+heap\s+size\b|"
    r"(?:Process\s+(?:crashed|exited)\s+with\s+(?:exit\s*code|code)|Exit\s*Code|退出代码|返回码|返回值|已退出[，,]?\s*返回值|进程已退出)\s*[:=：]?\s*-?[1-9]\d*|返回值异常|窗口已加载",
    re.I,
)
NATIVE_CRASH_RE = re.compile(
    r"(?:A\s+fatal\s+error\s+has\s+been\s+detected|"
    r"EXCEPTION_ACCESS_VIOLATION|\bSIGSEGV\b|\bSIGABRT\b|\bSIGBUS\b|\bSIGILL\b|"
    r"Problematic\s+frame|siginfo:|"
    r"GLFW\s+error\s+\d+|"
    r"Error:\s*(?:VM\s+option|The\s+unlock\s+option|Could\s+not\s+create\s+the\s+Java\s+Virtual\s+Machine)|"
    r"Unrecognized\s+VM\s+option\b|"
    r"(?:Process\s+(?:crashed|exited)\s+with\s+(?:exit\s*code|code)|Exit\s*Code|退出代码|返回值|已退出[，,]?\s*返回值)\s*[:=：]?\s*-?[1-9]\d*)",
    re.I,
)
OOM_RE = re.compile(
    r"\b(?:OutOfMemoryError|Java\s+heap\s+space|GC\s+overhead\s+limit\s+exceeded|"
    r"Direct\s+buffer\s+memory|OutOfMemoryError[^;\n]*Metaspace|Metaspace\s+(?:OOM|exhausted|out\s+of\s+memory)|"
    r"Unable\s+to\s+create\s+(?:new\s+)?native\s+thread|"
    r"Compressed\s+class\s+space)\b",
    re.I,
)
WATCHDOG_RE = re.compile(
    r"(Watchdog.*Considering\s+it\s+to\s+be\s+crashed|"
    r"took\s+too\s+long|"
    r"server\s+watchdog|"
    r"A\s+single\s+server\s+tick\s+took\s+\d+|"
    r"The\s+server\s+has\s+not\s+responded\s+for\s+\d+\s+seconds|"
    r"Server\s+thread\s+dump\b|"
    r"DO\s+NOT\s+REPORT\s+THIS\s+TO\s+(?:PAPER|PURPUR|SPIGOT))",
    re.I,
)
TICKING_KEEP_UP_RE = re.compile(
    r"(Can't\s+keep\s+up!.*(?:Ticking\s+entity|Ticking\s+block\s+entity)|"
    r"(?:Ticking\s+entity|Ticking\s+block\s+entity).*Can't\s+keep\s+up!|"
    r"ReportedException:\s*Ticking\s+(?:entity|block\s+entity|world|player|memory\s+connection))",
    re.I,
)
ORDERED_STOP_RE = re.compile(
    r"^\s*(?:Stopping!|Stopping\s+(?:the\s+)?server\b|CloseGame\b|Shutting\s+down\s+internal\s+server\b)",
    re.I,
)
MC_DIAGNOSTIC_LINE_RE = re.compile(
    r"(Exception\s+caught\s+during\s+firing\s+event|Loading\s+errors\s+encountered|"
    r"Mod\s+loading\s+error\s+has\s+occurred|Mod\s+loading\s+issue\s+for|"
    r"A\s+potential\s+solution\s+has\s+been\s+determined|More\s+details:|"
    r"InvocationTargetException|Failure\s+message:|Exception\s+message:|"
    r"Failed\s+to\s+create\s+mod\s+instance|Encountered\s+an\s+unexpected\s+exception|"
    r"----\s*Minecraft\s+Crash\s+Report\s*----|"
    r"--\s*(?:Entity\s+being\s+ticked|Block\s+entity\s+being\s+ticked|Affected\s+level|"
    r"Affected\s+screen|Item\s+being\s+rendered|Ticking\s+connection|Overlay\s+render\s+details|"
    r"Initialization|Head|Mod\s+loading\s+issue\b[^-]*)\s*--)",
    re.I,
)
CONFIG_WORLD_NET_FAILURE_RE = re.compile(
    r"(Failed\s+to\s+load\s+(?:config|function|chunk|world|datapack|script)|"
    r"ParsingException|MalformedJsonException|JsonSyntaxException|"
    r"JsonParseException|YAMLException|InvalidConfigurationException|"
    r"FAILED\s+TO\s+BIND\s+TO\s+PORT|BindException|Address\s+already\s+in\s+use|"
    r"No\s+space\s+left\s+on\s+device|SessionLock|session\.lock|Failed\s+to\s+check\s+session\s+lock|"
    r"StitcherException|Unable\s+to\s+fit:|"
    r"DecoderException|EncoderException|Mismatched\s+mod\s+channel\s+list|"
    r"Incomplete\s+set\s+of\s+tags\s+received|Missing\s+registry|Frozen\s+registry|"
    r"Registry\s+loading\s+errors:|Failed\s+to\s+parse\s+(?:either|\S+\.json)|"
    r"Duplicate\s+registration|Unbound\s+values\s+in\s+registry|"
    r"Chunk\b.*\bcorrupted|RegionFile|"
    r"Could\s+not\s+pass\s+event|Error\s+occurred\s+while\s+(?:enabling|disabling)|"
    r"Task\s+#\d+\s+for\s+.+\s+generated\s+an\s+exception|"
    r"Could\s+not\s+load\s+'plugins/|InvalidPluginException|UnknownDependencyException|"
    r"Error\s+(?:in\s+['\"]?[^'\"\s]+|parsing\s+|loading\s+(?:skill|mob|item|config|script|datapack|plugin|mod))|"
    r"\b(?:TypeError|ReferenceError|SyntaxError):|"
    r"致命错误|严重错误|游戏崩溃|崩溃原因|启动失败|加载失败|初始化失败|无法加载|无法启动|缺少依赖|缺少前置|版本不兼容|端口被占用|内存不足)",
    re.I,
)
LOG_PREFIX_RE = re.compile(r"^\s*(?:\[[^\]]+\]:?\s*)+")
BRACKET_TOKEN_RE = re.compile(r"\[([^\]]+)\]")
LEVEL_TOKEN_RE = re.compile(
    r"^(.*?)/(TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|SEVERE)$",
    re.I,
)
TS_AND_LEVEL_TOKEN_RE = re.compile(
    r"^(\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?|\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?)\s+"
    r"(TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|SEVERE)$",
    re.I,
)
BARE_LEVEL_TOKEN_RE = re.compile(
    r"^(TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|SEVERE)$",
    re.I,
)
PLAIN_LOG4J_LINE_RE = re.compile(
    r"^\s*(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,3})?)\s+"
    r"(?:\[([^\]]+)\]\s+)?"
    r"(TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|SEVERE)\b\s*"
    r"(?:([A-Za-z0-9_.$@/-]+)\s*[-:]\s+)?(.*)$",
    re.I,
)
LOG_EVENT_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"(?:\[\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?\]\s*)?"
    r"(?:\[[^\]/\]]+/(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|SEVERE)\]\s*)+|"
    r"\[\d{1,2}(?:[A-Za-z]{3}|\d{1,2}月)\d{4}\s+\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?\]\s*"
    r"(?:\[[^\]/\]]+/(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|SEVERE)\]\s*)+|"
    r"\[\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?\s+(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|SEVERE)\]|"
    r"\[\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?\s+(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|SEVERE)\]|"
    r"\[\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?\]\s*\[(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|SEVERE)\]|"
    r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,9}Z?)?\s+(?:\[[^\]]+\]\s+)?(?:[A-Za-z0-9_.-]+\s+)?(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|SEVERE)\b"
    r")",
    re.I,
)
STACKTRACE_FRAME_RE = re.compile(
    r"^(?:"
    r"at\s+\S+\([^)]*\)"
    r"|\.\.\.\s+\d+\s+(?:more|common\s+frames\s+omitted)"
    r"|[jJCvV]\s+\S+"
    r")",
    re.I,
)
BARE_STACK_FRAME_RE = re.compile(
    r"^[a-z_$][\w$]*(?:\.[A-Za-z0-9_$<>-]+)+\([^)]*\)(?:\s+~?\[[^\]]*\])?(?:\s*\{[^}]*\})?$"
)
STACKTRACE_SEED_RE = re.compile(
    r"(Exception|(?:\w+Error\b)|Throwable|LinkageError|Caused\s+by(?:\s+\d+)?:|Suppressed:|"
    r"Stacktrace:|NoClassDefFoundError|ClassNotFoundException|ClassMetadataNotFoundException|"
    r"NoSuchMethodError|NoSuchFieldError|Problematic\s+frame|siginfo|"
    r"EXCEPTION_ACCESS_VIOLATION|\bSIGSEGV\b|\bSIGABRT\b|A\s+fatal\s+error\s+has\s+been\s+detected|"
    r"Mixin.*(?:error|fail)|MixinApplyError|MixinTransformerError|MixinPrepareError|"
    r"InvalidMixinException|InjectionError|InvalidInjectionException|"
    r"Loading\s+errors\s+encountered|Mod\s+loading\s+error\s+has\s+occurred|"
    r"Mod\s+loading\s+issue\s+for|InvocationTargetException|"
    r"Could\s+not\s+execute\s+entrypoint|Attempted\s+to\s+load\s+class|"
    r"Failed\s+to\s+(?:validate\s+datapack|load\s+config|stitch|start|create\s+mod\s+instance)|"
    r"Errors?\s+in\s+currently\s+selected\s+data\s*packs?|"
    r"shader\s+compilation\s+failed|failed\s+to\s+compile\s+shader|OpenGL\s+error|GLFW\s+error|"
    r"Could\s+not\s+pass\s+event|Error\s+occurred\s+while\s+(?:enabling|disabling)|"
    r"Task\s+#\d+\s+for\s+.+\s+generated\s+an\s+exception|"
    r"Encountered\s+an\s+unexpected\s+exception|FAILED\s+TO\s+BIND\s+TO\s+PORT|"
    r"The\s+server\s+has\s+not\s+responded\s+for\s+\d+\s+seconds|Server\s+thread\s+dump|"
    r"----\s*Minecraft\s+Crash\s+Report\s*----|"
    r"(?:Process\s+(?:crashed|exited)\s+with\s+exit\s+code|Exit\s+Code)\s*[:=]?\s*-?[1-9]\d*)",
    re.I,
)
STACKTRACE_CONT_RE = re.compile(
    r"(^at\s+\S+\([^)]*\)|"
    r"^\.\.\.\s+\d+\s+(?:more|common\s+frames\s+omitted)|"
    r"^Suppressed:|"
    r"^Caused\s+by(?:\s+\d+)?:|"
    r"^Exception\s+in\s+thread\b|"
    r"^(?:[A-Za-z0-9_.$/]+)(?:Exception|Error|Throwable|LinkageError)(?::|\b)|"
    r"^--\s+.*\s+--$|"
    r"^----\s*Minecraft\s+Crash\s+Report\s*----$|"
    r"^//\s+.*|"
    r"^Time:|"
    r"^Description:|"
    r"^Details:|"
    r"^Failure\s+message:|"
    r"^Exception\s+message:|"
    r"^Mod\s+(?:File|ID|Name|version|issues\s+URL):|"
    r"^Requested\s+by:|"
    r"^Suspected\s+Mods:|"
    r"^Stacktrace:|"
    r"^More\s+details:|"
    r"^Unmet\s+dependency\s+listing:|"
    r"^A\s+potential\s+solution\s+has\s+been\s+determined|"
    r"^确定了一种可能的解决方法|^更多信息[:：]|"
    r"^\s*-\s+(?:Install|Replace|Remove|Mod\s+'|将\s+|安装\s+|移除\s+|模组\s+').+|"
    r"^Currently,\s+.+\s+is\s+not\s+installed|"
    r"^(?:Entity\s+Type|Entity\s+ID|Entity's\s+Exact\s+location|Block\s+location|Block\s+type|"
    r"Screen\s+name|Item\s+name|Dimension|World|Stack|PID|Current\s+Thread|Locked\s+on|Waiting\s+on):|"
    r"^#\s*)",
    re.I,
)
DEPENDENCY_HEADER_RE = re.compile(
    r"(Incompatible\s+mod(?:s\s+found|\s+set)!?|Some\s+of\s+your\s+mods\s+are\s+incompatible|"
    r"Mod\s+resolution\s+(?:failed|encountered\s+an\s+incompatible\s+mod\s+set)|"
    r"Immediate\s+reason:\s*\[HARD_DEP|"
    r"Missing(?:\s+or\s+unsupported\s+mandatory)?\s+dependencies|Unmet\s+dependency\s+listing|"
    r"A\s+potential\s+solution\s+has\s+been\s+determined|确定了一种可能的解决方法)",
    re.I,
)
DEPENDENCY_DETAIL_RE = re.compile(
    r"^\s*(?:-\s+(?:Install|Replace|Remove)\s+.+|-\s+Mod\s+'.+?'\s+\(.+?\).+?"
    r"(?:requires|breaks|conflicts|depends).+|.+\bwhich\s+is\s+missing\b.*|"
    r".+\bbut\s+only\s+the\s+wrong\s+version\s+is\s+present\b.*|"
    r".+\bwhich\s+is\s+incompatible\b.*|"
    r"-\s+(?:将\s+.+\s+替换为|安装|移除|模组\s+'.+?'\s+\(.+?\)\s+需要).+|"
    r"Currently,\s+.+\s+is\s+not\s+installed\.?)$",
    re.I,
)
DEPENDENCY_LINE_RE = re.compile(
    r"(Missing(?:\s+or\s+unsupported\s+mandatory)?\s+dependencies|Could\s+not\s+find\s+required\s+mod|"
    r"requires\s+.+\{|minimum\s+version|dependency\s+(?:error|missing|resolution)|depends\s+on|"
    r"UnknownDependencyException)",
    re.I,
)
CLASSLOAD_LINE_RE = re.compile(
    r"(NoClassDefFoundError|ClassNotFoundException|NoSuchMethodError|NoSuchFieldError|"
    r"ClassMetadataNotFoundException|AbstractMethodError|BootstrapMethodError|VerifyError|"
    r"IncompatibleClassChangeError|IllegalAccessError|UnsupportedClassVersionError|"
    r"ExceptionInInitializerError|Mixin(?:\s+apply)?\s+(?:for\s+mod\s+\S+\s+)?failed|"
    r"MixinApplyError|MixinTransformerError|MixinPrepareError|InvalidMixinException|"
    r"InjectionError|InvalidInjectionException|Critical\s+injection\s+failure|EntrypointException|"
    r"@Mixin\s+target\b.*\bwas\s+not\s+found|Method\s+overwrite\s+conflict|"
    r"Access\s*widener.*(?:error|fail|does\s+not\s+exist|cannot)|"
    r"Access\s*transformer.*(?:error|fail)|"
    r"(?:is\s+)?not\s+compatible\s+with|incompatible\s+with|conflict\s+detected|"
    r"Failed\s+to\s+(?:load|apply|initialize|create\s+mod\s+instance|parse|validate|stitch|compile|start)|"
    r"Could\s+not\s+execute\s+entrypoint|Attempted\s+to\s+load\s+class|invalid\s+dist|"
    r"has\s+failed\s+to\s+load\s+correctly|has\s+been\s+compiled\s+by\s+a\s+more\s+recent\s+version)",
    re.I,
)
POSITION_INDEPENDENT_EVIDENCE_RE = re.compile(
    r"(Java8Detector|java\.base/|Nashorn.*(?:planned\s+to\s+be\s+removed|deprecated|removed)|"
    r"ScriptException|javax\.script|jdk\.nashorn|org\.openjdk\.nashorn|calculateFinalDamage|"
    r"Expected\b.+\bbut\s+found|ExceptionInInitializerError|<clinit>|"
    r"InaccessibleObjectException|IllegalAccessError|IllegalAccessException|NoSuchMethodException|"
    r"NoSuchMethodError|NoSuchFieldError|\baddURL\b|setAccessible|"
    r"module\s+.+\s+does\s+not\s+.+(?:opens|exports)|cannot\s+access\s+class|"
    r"EntityTransformEvent|UnsupportedClassVersionError)",
    re.I,
)
JAVA_BASE_FRAME_RE = re.compile(r"\bat\s+java\.base/", re.I)
MOD_INFO_LINE_RE = re.compile(
    r"(^\s*(?:Mod\s+File|Mod\s+version|Mod\s+ID|Mod\s+Name|Suspected\s+Mods)\b|"
    r"\b(?:entrypoint|coremod)\b)",
    re.I,
)
DATAPACK_FAILURE_RE = re.compile(
    r"(Failed\s+to\s+validate\s+datapack|Errors?\s+in\s+currently\s+selected\s+data\s*packs?|"
    r"failed\s+to\s+parse\s+.*\.json|could(?:n't|\s+not)\s+parse\s+(?:loot\s+table|recipe|tag|advancement|predicate|dimension)|"
    r"could\s+not\s+load\s+tag|duplicate\s+key\s+.*tags|loot\s+table\s+.*\s+(?:error|failed|invalid))",
    re.I,
)
SHADER_FAILURE_RE = re.compile(
    r"(shader\s+compilation\s+failed|failed\s+to\s+compile\s+shader|error\s+compiling\s+shader|"
    r"OpenGL\s+error|GL\s+error|GLFW\s+error|program\s+link\s+failed|"
    r"Iris\s+encountered\s+an\s+issue\s+trying\s+to\s+load\s+the\s+shader)",
    re.I,
)
LOW_VALUE_ASSET_RE = re.compile(
    r"\b(texture|textures|sprite|atlas|baked\s+model|modelbakery|font|glyph|particle|"
    r"loaded\s+recipe|loaded\s+\d+\s+(?:recipes|advancements|loot\s+tables)|"
    r"tag\s+loader|advancement|language\s+load|stitching\s+texture\s+atlas|"
    r"created:\s*\d+x\d+x\d+.*atlas)\b",
    re.I,
)
RESOURCE_RELOAD_NOISE_RE = re.compile(
    r"\b(reloading\s+resources|resource\s+reload|registered\s+resource\s+pack|"
    r"found\s+resource\s+pack|resourcemanager)\b",
    re.I,
)
ROUTINE_MOD_DISCOVERY_RE = re.compile(
    r"(^\s*Found\s+(?:mod\s+file|library\s+file|language\s+provider|game\s+library)\b|"
    r"^\s*ModLauncher\s+running:|"
    r"^\s*SpongePowered\s+MIXIN\s+Subsystem\b|"
    r"^\s*Loaded\s+configuration\s+file\s+for\b|"
    r"^\s*Initializing\s+MixinExtras\b|"
    r"^\s*Loading\s+\d+\s+mods:|"
    r"^\s*Force-disabling\s+mixin\b|"
    r"^\s*Mixin\s+config\s+\S+\s+does\s+not\s+specify\s+\"minVersion\"|"
    r"^\s*Adding\s+transformer\b|"
    r"^\s*Considering\s+mod\s+file\s+candidate\b|"
    r"^\s*(?:Adding|Instancing|Processing)\s+(?:mixin\s+platform|new\s+MixinPlatformAgent|prepare\(\)\s+for\s+PlatformAgent)|"
    r"^\s*MixinPlatformAgent\S*\s+(?:accepted|rejected)\b|"
    r"^\s*Ignoring\s+duplicate\s+module\s+on\s+SecureModuleFinder|"
    r"^\s*DLOPEN:\s+loading\b|"
    r"^\s*={5,}\s*DLOPEN\s*={5,}$|"
    r"^\s*glGetError\(\)\s+always\s+return\b|"
    r"^\s*(?:Env|Added\s+custom\s+env):\s+(?!JAVA_HOME)|"
    r"^\s*(?:Java\s+argument|JVMArg):\s+(?:--add-(?:opens|exports)|java\.\w+/|jdk\.\w+/|net\.neoforged\.|"
    r"-D(?:file\.encoding|stdout\.encoding|stderr\.encoding|java\.rmi\.|com\.sun\.jndi\.|"
    r"java\.net\.|libraryDirectory|glfwstub\.|log4j\.|jna\.|org\.lwjgl\.|io\.netty\.|minecraft\.launcher\.))|"
    r"^\s*Verified\s+asset\b|"
    r"^\s*Downloading\s+asset\b|"
    r"^\s*Checking\s+assets\b|"
    r"^\s*Launcher\s+idle\b|"
    r"^\s*Registering\s+(?:block|item|entity|biome|sound|particle|recipe|command|screen)\b|"
    r"^\s*Preparing\s+mod\s+assets\b|"
    r"^\s*Cleanup\s+thread\s+finished\b|"
    r"^\s*Shutting\s+down\s+worker\b|"
    r"^\s*Routine\s+tick\s+status\b|"
    r"^\s*Loaded\s+chunk\s+region\b)",
    re.I,
)
ROUTINE_FABRIC_MOD_BULLET_RE = re.compile(
    r"^\s+-\s+[a-z0-9_.-]+\s+[0-9A-Za-z._+~-]+(?:\s+via\s+\S+)?$"
)
BENIGN_WARN_NOISE_RE = re.compile(
    r"(Reference\s+map\s+'[^']*'\s+for\s+.+?\s+could\s+not\s+be\s+read|"
    r"Ambiguity\s+between\s+arguments|"
    r"Mixin\s+config\s+\S+\s+does\s+not\s+specify\s+\"minVersion\"|"
    r"Force-disabling\s+mixin|"
    r"No\s+data\s+fixer\s+registered\s+for\b|"
    r"Unknown\s+block\s+'.+?'\s+in\s+'(?:matchBlocks|tintBlock)'|"
    r"Method\s+'ctm'\s+requires\s+at\s+least\s+\d+\s+tiles|"
    r"Invalid\s+'tintIndex'\s+value\b|"
    r"Exception\s+loading\s+blockstate\s+definition:|"
    r"Unsupported\s+geometry\s+json\s+version\b|"
    r"Entity\s+\S+\s+is\s+using\s+legacy\s+invisible\s+texture|"
    r"(?:\[EMF\]:\s*)?(?:OptiFine\s+model\s+map\s+for\s+.+\s+already\s+exists|Variable\s+\[[^\]]+\]\s+not\s+found\s+in\s+animation|Possibly\s+invalid\s+UV\s+data\b)|"
    r"defineId\s+called\s+for:\s+class\s+\S+\s+from\s+class\b|"
    r"Ignored\s+non-lowercase\s+namespace:\s+\.DS_Store|"
    r"Found\s+'parent'\s+loop\s+while\s+loading\s+model\b|"
    r"Failed\s+to\s+find\s+block\s+entries\s+for\s+tag\s+key:|"
    r"Skipped\s+language\s+file:|"
    r"Failed\s+to\s+load\s+model\s+\S+\.json\b|"
    r"Detected\s+a\s+comment\s+that\s+is\s+all\s+whitespace\s+for\s+config\s+option|"
    r"Incorrect\s+key\s+.+?\s+was\s+corrected\s+from\b|"
    r"Error\(s\)\s+(?:found\s+while|encountered)\s+deserializing\s+config|"
    r"Deserialization\s+Error:|"
    r"Static\s+binding\s+violation:\s+PRIVATE\s+@Overwrite|"
    r"@Final\s+field\s+\S+\s+in\s+\S+(?:\s+from\s+mod\s+\S+)?\s+should\s+be\s+final|"
    r"Write\s+access\s+detected\s+to\s+@Final\s+field\b|"
    r"@Inject\(@At\([^)]*\)\)\s+Shift\.BY=|"
    r"Discarding\s+@Unique\s+public\s+field\b|"
    r"Renaming\s+synthetic\s+method\b|"
    r"Mixin\s+\S+\s+has\s+multiple\s+constructors\b|"
    r"Plugin\s+\S+\s+does\s+not\s+have\s+required\s+mod\s+\S+\s+loaded|"
    r"Registry\s+entry\s+listened\s+Registry\s+Entry\b|"
    r"Mod\s+'[^']+'\s+took\s+[\d.]+\s*s\s+to\s+run\s+a\s+deferred\s+task|"
    r"Could\s+not\s+apply\s+(?:rainbow\s+color|radiation\s+glow)\s+layer\s+to\b|"
    r"Shader\s+\S+\s+could\s+not\s+find\s+(?:sampler|uniform)\s+named\s+\S+\s+in\s+the\s+specified\s+shader\s+program|"
    r"Assets\s+URL\s+'union:[^']+'\s+uses\s+unexpected\s+schema|"
    r"One\s+or\s+more\s+BufferBuilders\s+have\s+been\s+leaked|"
    r"Game\s+took\s+[\d.]+\s+seconds\s+to\s+start|"
    r"Loading\s+Embeddium\+\+Config|"
    r"Could\s+not\s+find\s+any\s+graphics\s+adapters!|"
    r"Unable\s+to\s+determine\s+desktop\s+session\s+type\s+because\s+the\s+environment\s+variable\s+XDG_SESSION_TYPE|"
    r"Found\s+fine\s+program\s+match\s+for\b|"
    r"Failed\s+to\s+find\s+common\s+Minecraft\s+classes\s+and\s+resources\s+on\s+the\s+classpath|"
    r"Force\s+disabled\s+MC-\d+\s+because\s+it\s+only\s+applies\s+to\s+OS:|"
    r"Sodium\s+has\s+applied\s+one\s+or\s+more\s+workarounds|"
    r"This\s+is\s+not\s+necessarily\s+an\s+issue,\s+but\s+it\s+may\s+result|"
    r"Java\.awt\.headless\s+is\s+false\.\s+This\s+means\s+Distant\s+Horizons|"
    r"DistantHorizons\s+config\s+is\s+of\s+an\s+older\s+version|"
    r"Distant\s+Horizons:\s+G1\s+Garbage\s+collector\s+detected|"
    r"integration\s+disabled\s+\(unsupported\s+API\)|"
    r"(?:\[LauncherLogger\]\s*)?Warning:\s*Stream\s+injection\s+failed|"
    r"Did\s+not\s+find\s+udev\s+library|"
    r"File\s+not\s+found\s+or\s+not\s+readable:\s*/proc/stat|"
    r"JNA\s+Warning:\s*IOException\s+removing\s+temporary\s+files|"
    r"JNA\s+temporary\s+directory\s+'.+?'\s+is\s+not\s+writable|"
    r"Reflective\s+setAccessible\(true\)\s+disabled|"
    r"class\s+io\.netty\.util\.internal\.PlatformDependent0\S*\s+\(in\s+module\s+io\.netty\.common\)\s+cannot\s+access\s+class\s+jdk\.internal\.misc\.Unsafe|"
    r"^\s*>{8,}\s*$|"
    r"Texture\s+\S+\s+with\s+size\s+\d+x\d+\s+limits\s+mip\s+level|"
    r"dropping\s+miplevel\s+from\s+\d+\s+to\s+\d+|"
    r"which\s+isn't\s+compatible\s+with\s+Loader's\s+extended\s+semantic\s+version\s+format|"
    r"contains\s+invalid\s+entries\s+in\s+its\s+mod\s+json:|"
    r"Unsupported\s+root\s+entry\b|"
    r"Option\s+'mixin\.[^']+'\s+overriden\s+\(by\s+mods|"
    r"Disabling\s+config\s+\S+:\s*Incompatible\s+with\b|"
    r"^\s*Warnings\s+were\s+found!$|"
    r"Mod\s+'.+?'\s+\(.+?\).*?\brecommends\b.+?\bwhich\s+is\s+missing|"
    r"Mod\s+file\s+.+?\s+is\s+missing\s+mods\.toml\s+file|"
    r"Attempted\s+to\s+select\s+a\s+dependency\s+jar\s+for\s+JarJar\s+which\s+was\s+passed\s+in\s+as\s+source:|"
    r"Attribute\s+ID\s+'[^']+'\s+does\s+not\s+belong\s+to\s+a\s+known\s+attribute\.\s*This\s+entry\s+will\s+be\s+ignored|"
    r"Mod\s+mixin\s+into\s+Embeddium\s+internals\s+detected|"
    r"Mod\(s\)\s+\[[^\]]+\]\s+are\s+modifying\s+Embeddium\s+class\b|"
    r"Couldn't\s+load\s+(?:file|mod)/\S+\s+pack\s+metadata:\s*Pack\s+declares\s+support|"
    r"Mod\s+jar\([^)]+\)\s*>\s*jar\(|"
    r"appender\s+Console\s+has\s+no\s+parameter\s+that\s+matches\s+element\s+Policies|"
    r"Missing\s+sound\s+for\s+event|"
    r"Unable\s+to\s+play\s+empty\s+soundEvent|"
    r"File\s+\S+\s+does\s+not\s+exist,\s+cannot\s+add\s+it\s+to\s+event|"
    r"Sound\s+\S+\s+in\s+sounds\.json\s+doesn't\s+exist|"
    r"Unable\s+to\s+resolve\s+texture\s+reference|"
    r"Missing\s+textures\s+in\s+model|"
    r"Unable\s+to\s+load\s+model:|"
    r"Empty\s+or\s+non-existent\s+pool|"
    r"Ignoring\s+unknown\s+attribute|"
    r"Unknown\s+recipe\s+category|"
    r"Mismatch\s+in\s+destroy\s+block\s+pos|"
    r"Fetching\s+packet\s+for\s+removed\s+entity|"
    r"Keeping\s+entity\s+.+\s+that\s+already\s+exists\s+with\s+UUID|"
    r"Configuration\s+file\s+.+\s+is\s+not\s+correct\.\s*Correcting|"
    r"Potentially\s+Dangerous\s+alternative\s+prefix|"
    r"The\s+coremod\s+.+?\s+(?:is\s+not\s+signed!|does\s+not\s+have\s+a\s+MCVersion\s+annotation)|"
    r"Found\s+FMLCorePluginContainsFMLMod\s+marker\s+in\b|"
    r"Informal\s+item\s+stack\b|"
    r"Failed\s+to\s+process\s+update\s+information|"
    r"Can't\s+keep\s+up!\s+Is\s+the\s+server\s+overloaded\?)",
    re.I,
)
SOFT_UPDATE_NET_RE = re.compile(
    r"(?:(?:failed|could\s+not|unable|error)\s+(?:to\s+)?(?:check|fetch|query|download)\s+(?:for\s+)?(?:update|list\s+of\s+mod\s+incompatibilities|user\s+properties|Realms)|"
    r"(?:Failed|Could\s+not)\s+(?:to\s+)?retrieve\s+profile\s+key\s+pair|"
    r"Failed\s+to\s+verify\s+authentication|InvalidCredentialsException:\s*Status:\s*401|"
    r"Couldn't\s+connect\s+to\s+realms|Realms\s+authentication\s+error|"
    r"Could\s+not\s+authorize\s+you\s+against\s+Realms\s+server|"
    r"RealmsServiceException|MinecraftClientHttpException|"
    r"(?:\[Update\]\s*)?.+\s+has\s+an\s+update\s+available|"
    r"\bis\s+outdated\s*\([^)]+\)\.\s*Installed:|"
    r"\[Iris\s+Update\s+Check\]|This\s+version\s+doesn't\s+have\s+an\s+update\s+index|"
    r"io\s+exception\s+while\s+checking\s+versions:|"
    r"GET\s+request\s+failed\.\s*Response\s+Code:\s*404|"
    r"update\s*checker|version\s*check(?:er)?\s*(?:failed|error)|"
    r"Starting\s+version\s+check\s+at|Found\s+status:\s+(?:BETA|UP_TO_DATE|OUTDATED)\b|"
    r"checking\s+for\s+updates|a\s+new\s+version\s+is\s+available|"
    r"\bbstats\b|\btelemetry\b|failed\s+to\s+fetch\s+(?:cape|skin|news|promos))",
    re.I,
)
OPTIONAL_MIXIN_PROBE_RE = re.compile(
    r"^\s*Error\s+loading\s+class:\s+\S+\s+\(java\.lang\.ClassNotFoundException:",
    re.I,
)
NOISE_LINE_PATTERNS = (
    LOW_VALUE_ASSET_RE,
    re.compile(
        r"\b(soundengine|sound\s+engine|openal|channel\s+access|loaded\s+sound|"
        r"playing\s+sound|audio\s+stream|narrator\s+library)\b",
        re.I,
    ),
    RESOURCE_RELOAD_NOISE_RE,
    re.compile(r"\b(recipe\s+book|recipe\s+manager|datafixer|unoptimized\s+datafixer)\b", re.I),
    re.compile(
        r"\b(preparing\s+spawn\s+area|preparing\s+level|preparing\s+start\s+region|"
        r"download\s+terrain|chunk\s+render|render\s+distance|stitching\s+texture\s+atlas|"
        r"saving\s+chunks\s+for\s+level|saving\s+worlds|saving\s+players|"
        r"all\s+dimensions\s+are\s+saved|saved\s+the\s+game|threadedanvilchunkstorage|"
        r"time\s+elapsed:\s*\d+\s*ms|done\s*\([\d.]+s\)!\s*for\s+help|"
        r"loading\s+properties|default\s+game\s+type:|generating\s+keypair|"
        r"using\s+(?:epoll|default|native)\s+(?:channel\s+type|transport)|"
        r"setting\s+user:|environment:\s*authHost=|starting\s+gs4\s+status\s+listener|"
        r"thread\s+query\s+listener\s+started|rcon\s+running\s+on)\b",
        re.I,
    ),
    ROUTINE_MOD_DISCOVERY_RE,
    re.compile(
        r"(?:^\s*(?:\[[^\]]*CHAT[^\]]*\]\s*)?<[^>]{1,32}>\s+|"
        r"\b(?:joined\s+the\s+game|left\s+the\s+game|logged\s+in\s+with\s+entity\s+id|"
        r"UUID\s+of\s+player\s+\S+\s+is|lost\s+connection:\s*Disconnected|"
        r"issued\s+server\s+command:|has\s+made\s+the\s+advancement)\b)",
        re.I,
    ),
    re.compile(r"CHAT_NOISE", re.I),
)
C_NAME_RE = re.compile(r"(latest|fcl|pcl|game[-_ ]?output|run[-_ ]?output|崩溃前|游戏崩溃)", re.I)
B_NAME_RE = re.compile(r"\bdebug\b|日志|log", re.I)
MINECRAFT_RUN_HINT_RE = re.compile(
    r"\b(Loading\s+Minecraft|Launched\s+Version|Minecraft\s+Version|Fabric\s+Loader|"
    r"NeoForge|Forge|Quilt\s+Loader|Starting\s+minecraft\s+server|This\s+server\s+is\s+running)\b",
    re.I,
)
LOCAL_USER_PATH_RE = re.compile(r"(?i)([A-Z]:\\Users\\|/home/|/Users/)([^/\\\s]+)")
IP_ENDPOINT_RE = re.compile(
    r"\b(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}(?::\d{2,5})?\b"
)
CLASSPATH_ARG_RE = re.compile(r'(-(?:cp|classpath)\s+)(?:"[^"]{220,}"|\S{220,})', re.I)
JAVA_PATH_PROP_RE = re.compile(
    r'(-D(?:java\.class\.path|java\.library\.path|legacyClassPath|fml\.earlyprogresswindow|ignoreList|mergeModules)=)(?:"[^"]{220,}"|\S{220,})',
    re.I,
)
BARE_JAR_LIST_LINE_RE = re.compile(
    r'^(\s*(?:Java\s+argument|JVMArg|java_class_path\s*\(initial\))\s*:\s*)(.{220,})$',
    re.I,
)
JAVA_LIBRARY_PATH_MSG_RE = re.compile(
    r"(in\s+java\.library\.path\s*:\s*)(.{150,})$",
    re.I,
)
JVM_FLAGS_LINE_RE = re.compile(
    r"^(\s*(?:JVM\s+Flags\s*:\s*\d+\s+total;\s*|jvm_args\s*:\s*|Command\s+Line\s*:\s*))(.{160,})$",
    re.I,
)
JAVA_COMMAND_LINE_RE = re.compile(
    r"^(\s*java_command\s*:\s*)(.{260,})$",
    re.I,
)
BOILERPLATE_JVM_FLAG_RE = re.compile(
    r"^(?:-XX:(?:HeapDumpPath=MojangTricks|[+-]OmitStackTraceInFastThrow|[+-]IgnoreUnrecognizedVMOptions|"
    r"[+-]UnlockExperimentalVMOptions|G1NewSizePercent=|G1ReservePercent=|MaxGCPauseMillis=|"
    r"G1HeapRegionSize=|StackShadowPages=|[+-]DisableExplicitGC|[+-]ParallelRefProcEnabled|"
    r"[+-]AlwaysPreTouch|InitiatingHeapOccupancyPercent=|SurvivorRatio=|TargetSurvivorRatio=|"
    r"MaxTenuringThreshold=|[+-]UseAdaptiveSizePolicy|[+-]AggressiveOpts|[+-]UseStringDeduplication|"
    r"SoftRefLRUPolicyMSPerMB=|[+-]UseFastAccessorMethods)|"
    r"-D(?:fml\.ignoreInvalidMinecraftCertificates|fml\.ignorePatchDiscrepancies|"
    r"java\.rmi\.server\.useCodebaseOnly|com\.sun\.jndi\.|minecraft\.launcher\.|"
    r"org\.lwjgl\.util\.Debug|log4j2\.formatMsgNoLookups|stdout\.encoding|stderr\.encoding|"
    r"file\.encoding|java\.library\.path|jna\.tmpdir|org\.lwjgl\.system\.SharedLibraryExtractPath|"
    r"io\.netty\.native\.workdir|libraryDirectory|ignoreList|mergeModules|java\.net\.preferIPv6Addresses)=|"
    r"--add-(?:opens|exports|modules)=|--add-(?:opens|exports|modules)$)",
    re.I,
)
STACK_FRAME_BRACE_RE = re.compile(r"(\s*)\{([^{}]{70,})\}\s*$")
STACK_FRAME_GIT_HASH_RE = re.compile(r"(?:\+Jenkins-b\d+)?\.git-[0-9a-f]{12,}", re.I)
STACK_FRAME_MODULE_PREFIX_RE = re.compile(
    r"^(?:(?:SECURE-BOOTSTRAP|MC-BOOTSTRAP|TRANSFORMER|LAYER\s+PLUGIN)/[^\s/]+/|[A-Za-z0-9_.-]+(?:@[^\s/]+)?/)",
    re.I,
)
PLUMBING_FRAME_RE = re.compile(
    r"^(?:"
    r"java\.lang\.reflect\.|jdk\.internal\.reflect\.|sun\.reflect\.|"
    r"java\.util\.concurrent\.|java\.util\.Optional\.|java\.lang\.Iterable\.|java\.util\.ArrayList\.forEach|"
    r"java\.util\.stream\.|java\.util\.AbstractList\$|"
    r"java\.lang\.ClassLoader\.|jdk\.internal\.loader\.|java\.lang\.Class\.forName|"
    r"cpw\.mods\.(?:modlauncher|bootstraplauncher|securejarhandler|cl)\.|"
    r"org\.spongepowered\.asm\.(?:mixin\.transformer|mixin\.gen|service|launch)\.|"
    r"net\.minecraftforge\.(?:bootstrap|eventbus|fml\.loading|fml\.ModLoader|fml\.ModList|fml\.ModContainer|fml\.javafmlmod|logging\.CrashReportExtender|client\.loading|securemodules)\.|"
    r"net\.neoforged\.fml\.(?:startup|ModLoader|loading|classloading)\.|"
    r"net\.fabricmc\.loader\.impl\.launch\.|"
    r"oolloo\.jlw\.Wrapper\."
    r")",
    re.I,
)
HS_ERR_LONG_DESC_RE = re.compile(r"\(([^()]{90,})\)")
FOLD_QUOTED_SINGLE_RE = re.compile(r"'[^'\r\n]{1,320}'")
FOLD_QUOTED_DOUBLE_RE = re.compile(r'"[^"\r\n]{1,320}"')
FOLD_NAMESPACE_ID_RE = re.compile(r"\b[a-z0-9_.-]{2,32}:[a-z0-9_./-]{2,80}\b")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
FOLD_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.I,
)
FOLD_HEX_ID_RE = re.compile(r"\b0x[0-9a-f]+\b", re.I)
FOLD_ENTITY_ID_RE = re.compile(r"\b(entity|id|entity\s+id|eid)[=: #]+-?\d+\b", re.I)
FOLD_COORD_TRIPLE_RE = re.compile(
    r"(?<![\w.])-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?(?![\w.])"
)
FOLD_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
FOLD_IDENT_DIGITS_RE = re.compile(r"([A-Za-z_-])\d+")
THROWABLE_SIGNATURE_RE = re.compile(
    r"((?:[A-Za-z_$][\w$]*\.)*[A-Za-z_$][\w$]*(?:Exception|Error|Throwable|LinkageError))"
    r"(?::\s*([^\r\n]+))?"
)
FRAMEWORK_FRAME_PREFIX_RE = re.compile(
    r"^at\s+(?:java\.|javax\.|jdk\.|sun\.|com\.sun\.|org\.apache\.|io\.netty\.|"
    r"cpw\.mods\.|org\.spongepowered\.asm\.|net\.minecraftforge\.bootstrap\.|"
    r"net\.minecraft\.server\.|net\.minecraft\.world\.|net\.minecraft\.client\.|"
    r"net\.minecraft\.class_|net\.minecraftforge\.|net\.neoforged\.|net\.fabricmc\.loader\.|"
    r"org\.bukkit\.|org\.spigotmc\.|io\.papermc\.|com\.mojang\.|"
    r"TRANSFORMER/(?:minecraft|forge|neoforge)@|MC-BOOTSTRAP/|SECURE-BOOTSTRAP/|LAYER\s+PLUGIN/|knot//net\.minecraft\.)",
    re.I,
)
IDLE_THREAD_HEADER_RE = re.compile(
    r"^\s*Current\s+Thread:\s*(?:Netty|Worker-|Reference\s+Handler|Finalizer|Signal\s+Dispatcher|"
    r"Attach\s+Listener|Common-Cleaner|Notification\s+Thread|C[12]\s+CompilerThread|"
    r"GC\s+Thread|G1\s+|Timer-|Snooper|Keep-Alive|Async\s+Chat|Craft\s+Scheduler|pool-\d+)",
    re.I,
)
CRASH_SECTION_HEADER_RE = re.compile(r"^\s*--\s*(.+?)\s*--\s*$")
CRASH_MOD_LIST_START_RE = re.compile(
    r"^\s*(?:Mod\s+List|Fabric\s+Mods|Installed\s+Fabric\s+mods|Mods|Loaded\s+FML\s+mods)\s*:\s*$|"
    r"^\s*States:\s*'U'\s*=\s*Unloaded\b",
    re.I,
)
CRASH_MIXIN_TRACE_START_RE = re.compile(r"^\s*Mixins\s+in\s+Stacktrace\s*:\s*$", re.I)
CRASH_112_MOD_ROW_RE = re.compile(r"^\s*\|\s*[ULCHIJADE]{1,8}\s*\|")
CRASH_112_MOD_HEADER_RE = re.compile(r"^\s*\|\s*(?:State\s*\||:?-+\s*\|)", re.I)
CRASH_112_STATES_CONT_RE = re.compile(r"^\s*'[A-Z]'\s*=", re.I)
CRASH_MODULES_START_RE = re.compile(r"^\s*Modules\s*:\s*$", re.I)
CRASH_COREMOD_START_RE = re.compile(
    r"^\s*(?:WARNING:\s*coremods\s+are\s+present:|Loaded\s+coremods\s*\(and\s+transformers\)\s*:)",
    re.I,
)
CRASH_WINDOWS_DLL_RE = re.compile(
    r"^\s*[A-Za-z0-9_.-]+\.(?:dll|exe)\b(?::.*(?:Microsoft\s+Corporation|Azul\s+Systems|OpenJDK\s+Platform\s+binary|Oracle\s+Corporation|Eclipse\s+Adoptium|Apple\s+Inc\.|Java\(TM\)\s+Native\s+Access)|\s*$)",
    re.I,
)
CRASH_ANY_DLL_LINE_RE = re.compile(r"^\s*[A-Za-z0-9_.-]+\.(?:dll|exe)(?::|\s*$)", re.I)
CRASH_GPU_OR_KEY_DLL_RE = re.compile(
    r"^\s*[A-Za-z0-9_.-]*(?:glfw|lwjgl|opengl|glu32|vulkan|nvoglv|nvwgf|nvidia|atio6a|amd|igx|igc64|igdgmm|igdml|ig9|ig11|ig75|mesa|openal|sable|rapier|imgui|zink)[A-Za-z0-9_.-]*\.(?:dll|exe)\b",
    re.I,
)
CRASH_NATIVE_HEADER_RE = re.compile(
    r"(?:EXCEPTION_ACCESS_VIOLATION|SIGSEGV|SIGABRT|UnsatisfiedLinkError|GLFW\s+error|OpenGL\s+error)",
    re.I,
)
CRASH_MOD_REF_STOPWORDS = frozenset(
    {
        "java", "lang", "net", "com", "org", "minecraft", "forge", "neoforge", "fabric",
        "quilt", "fml", "fmlcore", "fmlloader", "modlauncher", "bootstraplauncher", "bootstrap",
        "eventbus", "mixin", "sponge", "server", "client", "common", "core", "mod", "mods",
        "api", "lib", "util", "utils", "main", "thread", "event", "world", "level", "create",
        "block", "item", "entity", "render", "renderer", "model", "screen", "config", "network",
        "registry", "resource", "system", "details", "error", "exception", "failed", "failure",
        "null", "true", "false", "unknown", "source", "native", "method", "class", "init",
        "load", "loaded", "loading", "crash", "report", "windows", "opengl", "nvidia", "intel",
        "amd", "memory", "bytes", "version", "total", "flags", "default", "transformer",
        "secure", "javafml", "lowcodefml", "none", "manifest", "nosignature", "done",
        "complete", "run", "start", "begin", "head", "stacktrace", "caused", "suppressed",
        "more", "line", "file", "data", "pack", "packs", "time", "description", "type",
        "state", "states", "process", "update", "setup", "construct", "vanilla", "universal",
        "srg", "patched", "wrapper", "loader", "compat", "impl", "internal", "handler",
        "manager", "helper", "provider", "builder", "factory", "service", "plugin", "issue",
        "issues", "url", "provided", "message", "missing", "found", "currently", "above",
        "below", "requires", "supports", "only", "and", "the", "for", "with", "from", "into",
        "not", "has", "was", "are", "this", "that", "your", "please", "before", "without",
        "report", "author", "authors", "contact", "connector", "tainted",
    }
)
CRASH_NOISY_SYS_DETAIL_RE = re.compile(
    r"^\s*(?:Memory\s+slot\s+#\d+\b|Space\s+in\s+storage\s+for\b|"
    r"Processor\s+Vendor:|Identifier:|Microarchitecture:|Frequency\s*\(GHz\):|"
    r"Number\s+of\s+physical\s+packages:|Number\s+of\s+physical\s+CPUs:|Number\s+of\s+logical\s+CPUs:|"
    r"Graphics\s+card\s+#\d+\s+(?:vendor|deviceId):|"
    r"Virtual\s+memory\s+(?:max|used)|Swap\s+memory\s+(?:total|used)|"
    r"Memory\s+\((?:heap|non-heap)\):|"
    r"Operating\s+System\s+Version:|"
    r"Process\s+(?:Elevated|Loads|Virtual\s+Size|Resident\s+Size|Resident\s+Private\s+Size)|"
    r"\d{2}\.\d{2}%:\s+neoforge\b|"
    r"Debug\s+Flags:\s*0\s+total|Universe:|Current\s+Language:|Locale:|"
    r"System\s+encoding:|File\s+encoding:|ModLauncher(?:\s+services|\s+launch\s+target|\s+naming)?:|"
    r"\S+\.jar\s+\S+\s+(?:PLUGINSERVICE|TRANSFORMATIONSERVICE|LANGUAGESERVICE)\b|"
    r"GL\s+debug\s+messages:\s*(?:<debugging\s+unavailable>|\s*$)|"
    r"GL\s+Caps:\s*Using\s+GL\s+1\.3|Using\s+GL\s+1\.3\s+texture\s+combiners|"
    r"Using\s+framebuffer\s+objects\s+because|Shaders\s+are\s+available\s+because|VBOs\s+are\s+available\s+because|"
    r"Fragments:\s*Back\s+Stack\s+Index:|FragmentManager\s+misc\s+state:|"
    r"mHost=|mContainer=|mCurState=|"
    r"Mod\s+Issue(?:s)?\s+URL:\s*(?:NOT\s+PROVIDED|<No\s+issues\s+URL\s+found>)|"
    r"Exception\s+message:\s*(?:MISSING\s+EXCEPTION\s+MESSAGE|<No\s+associated\s+exception\s+found>)|"
    r"//\s*Please\s+do\s+not\s+reach\s+out\s+for\s+Embeddium\s+support|"
    r"//\s*-{4,}|//\s*Hi\.\s*I'm\s+Connector|={10,}|"
    r"Please\s+verify\s+issues\s+are\s+not\s+caused\s+by\s+Connector|"
    r"If\s+you're\s+unsure,\s+file\s+a\s+report\s+on\s+Connector|"
    r"Connector's\s+issue\s+tracker\s+can\s+be\s+found|"
    r"Please\s+make\s+sure\s+this\s+issue\s+is\s+not\s+caused\s+by\s+Sable|"
    r"If\s+you\s+cannot\s+reproduce\s+it\s+without\s+Sable|"
    r"https://github\.com/ryanhcode/sable/issues)",
    re.I,
)
CRASH_PACK_LIST_LINE_RE = re.compile(
    r"^(\s*(?:Active\s+Data\s+Packs|Available\s+Data\s+Packs|Data\s+Packs|Resource\s+Packs|Packs)\s*:\s*)(.{200,})$",
    re.I,
)
HS_ERR_NOISY_SECTION_RE = re.compile(
    r"^\s*(?:Dynamic\s+libraries:|Other\s+Threads:|Java\s+Threads:|"
    r"All\s+threads\b|VM\s+state:|---------------\s+P\s+R\s+O\s+C\s+E\s+S\s+S|"
    r"Threads\s+with\s+active\s+compile\s+tasks:|"
    r"Registers:|Top\s+of\s+Stack:|Instructions:|"
    r"Register\s+to\s+memory\s+mapping:|Stack\s+slot\s+to\s+memory\s+mapping:|"
    r"Heap:|Card\s+table|CodeHeap|Metaspace\s+|"
    r"Deoptimization\s+events|Classes\s+unloaded|Classes\s+redefined|"
    r"Compilation\s+events|GC\s+Heap\s+History|Internal\s+exceptions|Events\s*\(\d+\s+events\)|"
    r"DLL\s+blocklist|Heap\s+regions:|Environment\s+Variables:|"
    r"Signal\s+Handlers:|Periodic\s+native\s+trim|Active\s+Locale:|Logging:|"
    r"\[Global\s+flags\])",
    re.I,
)
HS_ERR_ERGONOMIC_FLAG_RE = re.compile(
    r"^\s*(?:bool|uintx?|intx?|size_t|ccstr|double)\s+[A-Z][A-Za-z0-9_]+\s*=",
)
HS_ERR_IMPORTANT_SECTION_RE = re.compile(
    r"^\s*(?:---------------\s+S\s+U\s+M\s+M\s+A\s+R\s+Y|"
    r"---------------\s+T\s+H\s+R\s+E\s+A\s+D|"
    r"---------------\s+S\s+Y\s+S\s+T\s+E\s+M|"
    r"Current\s+thread|Current\s+CompileTask:|Stack:|Native\s+frames:|Java\s+frames:|siginfo:|"
    r"VM\s+Arguments:|Command\s+Line:|"
    r"OS:|uname:|CPU:|Memory:|Host:|Time:|elapsed\s+time:|vm_info:)",
    re.I,
)
DIAGNOSTIC_FAST_TOKENS: tuple[str, ...] = (
    "err", "excep", "fail", "fatal", "severe", "cause", "suppress",
    "stack", "crash", "mixin", "class", "method", "field", "dist", "entry",
    "depend", "incompat", "missing", "wrong version", "solution", "unmet", "not installed",
    "shader", "opengl", "gl ", "glfw", "datapack", "data pack", "loot", "parse", "tag",
    "oom", "memory", "heap", "metaspace", "gc ", "thread", "watchdog", "tick", "took", "keep up",
    "stop", "exit", "sig", "violation", "problematic", "java", "nashorn", "script",
    "timed out", "timeout", "closegame", "返回码", "返回值", "窗口已加载", "进程已退出",
    "clinit", "module", "access", "event", "bind", "port", "space", "lock", "stitch",
    "fit:", "registry", "packet", "channel", "corrupt", "chunk", "region", "plugin",
    "conflict", "not compatible", "could not", "unable", "expected", "mod loading",
    "mod file", "mod version", "mod id", "mod name", "suspected mods", "coremod",
    "details:", "description:", "config", "toml", "json", "yaml", "function",
    "calculated", "calculatefinal", "addurl", "not responded", "reported", "-- ", "#",
    "致命", "严重", "崩溃", "失败", "无法", "缺少", "不兼容", "冲突", "占用", "内存", "退出",
)


def _has_diagnostic_fast_token(lower_text: str) -> bool:
    for token in DIAGNOSTIC_FAST_TOKENS:
        if token in lower_text:
            return True
    return False


def _normalize_severity(raw_level: str | None) -> str | None:
    if not raw_level:
        return None
    upper = raw_level.upper()
    if upper == "WARNING":
        return "WARN"
    if upper == "SEVERE":
        return "ERROR"
    return upper


@dataclass(frozen=True)
class ParsedLogLine:
    raw: str
    body: str
    severity: str | None = None
    thread: str | None = None
    logger: str | None = None
    timestamp: str | None = None
    is_stderr: bool = False
    is_chat: bool = False


@dataclass(frozen=True)
class StrategyCLineRecord:
    index: int
    raw: str
    parsed: ParsedLogLine
    normalized: str
    score: int
    is_noise: bool
    is_env_meta: bool = False
    is_benign_warn: bool = False
    is_soft_update: bool = False


@dataclass
class IncidentBlock:
    block_id: int
    kind: str
    tier: int
    priority_score: int
    start: int
    end: int
    indexes: list[int]
    fingerprint: str
    repeat_count: int = 1
    core_indexes: set[int] = field(default_factory=set)


@dataclass
class OutputLineGroup:
    start: int
    end: int
    text: str
    repeat_count: int = 1
    repeat_label: str = "重复"
    suffix_note: str = ""


class ExtractionDomain:
    def __init__(self, cfg_getter: Callable[[], object]):
        self._cfg_getter = cfg_getter

    def _cfg(self):
        return self._cfg_getter()

    async def extract_path_by_strategy(
        self,
        path: Path,
        read_text_with_fallback: Callable[..., Awaitable[str]],
        run_id: str = "",
        deadline: float | None = None,
    ) -> tuple[str, str]:
        name_lower = path.name.lower()
        strategy = self.strategy_from_text_name(name_lower)
        if strategy == "B" and "debug" not in name_lower:
            try:
                peek_content = await read_text_with_fallback(path, deadline=deadline)
                strategy = self.strategy_from_name_and_peek(name_lower, peek_content)
            except Exception as exc:
                logger.warning(
                    f"[mc_log][{run_id}] 文本文件内容嗅探失败，沿用文件名策略: file={path.name}, error={exc}"
                )
        logger.info(
            f"[mc_log][{run_id}] 文本文件策略判定: file={path.name}, strategy={strategy}"
        )
        if strategy == "A":
            kind = "hs_err" if "hs_err" in name_lower else "crash"
            content = await self.strategy_a_extract(
                path,
                kind,
                read_text_with_fallback,
                deadline=deadline,
            )
            return content, strategy
        if strategy == "B":
            content = await self.strategy_b_extract(
                path, read_text_with_fallback, deadline=deadline
            )
            return content, strategy

        content = await self.strategy_c_extract(
            path,
            read_text_with_fallback,
            run_id=run_id,
            deadline=deadline,
        )
        return content, strategy

    async def strategy_a_extract(
        self,
        path: Path,
        kind: str,
        read_text_with_fallback: Callable[..., Awaitable[str]],
        deadline: float | None = None,
    ) -> str:
        cfg = self._cfg()
        content = await read_text_with_fallback(path, deadline=deadline)
        limit = int(cfg["total_char_limit"])
        denoised = self.build_strategy_a_denoised_text(content, kind, limit)
        if denoised.strip():
            return self.redact_strategy_c_output(denoised)
        if len(content) <= cfg["full_read_char_limit"]:
            return self.redact_strategy_c_output(
                self.apply_budget_with_must_keep(content, content, limit)
            )
        key_sections = self.extract_strategy_a_key_sections(content, kind)
        merged = "\n\n".join(key_sections).strip()
        if not merged:
            merged = self.build_error_focused_text(content)
        return self.redact_strategy_c_output(
            self.apply_budget_with_must_keep(merged, content, limit)
        )

    async def strategy_b_extract(
        self,
        path: Path,
        read_text_with_fallback: Callable[..., Awaitable[str]],
        deadline: float | None = None,
    ) -> str:
        cfg = self._cfg()
        content = await read_text_with_fallback(path, deadline=deadline)
        limit = int(cfg["total_char_limit"])
        lines = content.splitlines()
        if not lines:
            return ""
        if self.looks_like_structured_log(lines):
            return self.build_strategy_c_regex_text(
                content,
                run_id="strategy_b",
                budget_limit=limit,
            )
        if len(lines) <= 400 and len(content) <= limit:
            return self.redact_strategy_c_output(content)
        return self.build_strategy_c_regex_text(
            content,
            run_id="strategy_b",
            budget_limit=limit,
        )

    async def strategy_c_extract(
        self,
        path: Path,
        read_text_with_fallback: Callable[..., Awaitable[str]],
        run_id: str = "",
        deadline: float | None = None,
    ) -> str:
        cfg = self._cfg()
        content = await read_text_with_fallback(path, deadline=deadline)
        return self.build_strategy_c_regex_text(
            content,
            run_id=run_id,
            budget_limit=cfg["total_char_limit"],
        )

    def looks_like_structured_log(self, lines: list[str]) -> bool:
        sample = lines[:120]
        hits = 0
        for line in sample:
            if TIMESTAMP_LINE_RE.search(line) or LOG_EVENT_PREFIX_RE.search(line):
                hits += 1
            if hits >= 4:
                return True
        return False

    def _normalize_raw_text(self, text: str) -> str:
        if not text:
            return ""
        # PCL2 / HMCL Windows logs often use \r\r\n (double CR + LF) which creates a blank line after every line
        if "\r\r\n" in text:
            text = text.replace("\r\r\n", "\n")
        if "\r\n" in text:
            text = text.replace("\r\n", "\n")
        if "\r" in text:
            text = text.replace("\r", "\n")
        return text

    def build_strategy_a_denoised_text(self, content: str, kind: str, limit: int) -> str:
        lines = self._normalize_raw_text(content).splitlines()
        if not lines:
            return ""
        if kind == "hs_err" or any(
            re.search(r"A\s+fatal\s+error\s+has\s+been\s+detected|Problematic\s+frame", ln, re.I)
            for ln in lines[:30]
        ):
            out = self._denoise_hs_err_lines(lines)
        else:
            out = self._denoise_crash_report_lines(lines)
        if limit and len(out) > limit:
            out = self._fit_strategy_a_to_budget(out, limit)
        return out

    def _denoise_hs_err_lines(self, lines: list[str]) -> str:
        problematic_lib = ""
        problematic_is_unknown_addr = False
        is_render_thread_crash = any(
            re.search(r"Current\s+thread.*Render\s+thread|glUniform|glfw|lwjgl|OpenGL", ln, re.I)
            for ln in lines[:120]
        )
        is_gc_crash = any(
            re.search(r"g1HeapRegion|g1CollectedHeap|gcThread|GC\s+Thread|G1GC", ln, re.I)
            for ln in lines[:80]
        )
        for idx, line in enumerate(lines[:60]):
            if re.search(r"Problematic\s+frame", line, re.I) and idx + 1 < len(lines):
                frame_line = lines[idx + 1]
                lib_match = re.search(r"\[([^\]+]+)", frame_line)
                if lib_match:
                    problematic_lib = lib_match.group(1).strip().lower()
                if re.search(r"^\s*#\s*C\s+0x[0-9a-f]+|\[unknown\]", frame_line, re.I):
                    problematic_is_unknown_addr = True
                break
        keep_gpu_stack_clues = problematic_is_unknown_addr or is_render_thread_crash
        hs_gpu_lib_re = re.compile(
            r"(?:nvoglv|nvcuda|nvapi|atio6axx|amdvlk|amdocl|ig[0-9a-z]*icd|igxelpicd|"
            r"vulkan-1|opengl32|lwjgl|glfw|d3dcompiler|libGL|libEGL|libvulkan|mali|adreno)",
            re.I,
        )
        stack_slot_dll_kept = 0
        dyn_gpu_dll_kept = 0

        result: list[str] = []
        skip_section: str | None = None
        current_sub_section = ""
        skipped_count = 0
        in_frames_section = False
        frames_kept = 0
        frames_omitted = 0

        def flush_skipped() -> None:
            nonlocal skip_section, skipped_count
            if skip_section and skipped_count > 0:
                result.append(f"...[{skip_section}: 已省略 {skipped_count} 行冗余信息]...")
            skip_section = None
            skipped_count = 0

        def flush_frames() -> None:
            nonlocal in_frames_section, frames_kept, frames_omitted
            if in_frames_section and frames_omitted > 0:
                result.append(f"...[已省略 {frames_omitted} 行后续栈帧]...")
            in_frames_section = False
            frames_kept = 0
            frames_omitted = 0

        for line in lines:
            stripped = line.strip()
            if stripped.lower().startswith("java_class_path (initial):"):
                result.append("java_class_path (initial): <classpath omitted>")
                continue

            if HS_ERR_IMPORTANT_SECTION_RE.search(line):
                flush_skipped()
                flush_frames()
                if re.match(r"^\s*(?:Java\s+frames:|Native\s+frames:)", line, re.I):
                    in_frames_section = True
                    frames_kept = 0
                    frames_omitted = 0
                result.append(self.compact_long_line(line, preserve_gc_flags=is_gc_crash))
                continue

            # Ergonomic VM flag tables inside hs_err (e.g. `uintx ReservedCodeCacheSize = ... {ergonomic}`)
            if HS_ERR_ERGONOMIC_FLAG_RE.match(line):
                if skip_section is None:
                    flush_frames()
                    skip_section = "VM Ergonomic Flags"
                    skipped_count = 0
                skipped_count += 1
                continue

            noisy_match = HS_ERR_NOISY_SECTION_RE.match(line)
            if noisy_match:
                current_sub_section = stripped.rstrip(":").lower()
                if skip_section is not None:
                    # Already inside a skipped noisy section (e.g. Stack slot / Dynamic libraries under PROCESS)
                    skipped_count += 1
                    continue
                flush_frames()
                skip_section = stripped.rstrip(":")
                skipped_count = 0
                continue

            if skip_section is not None:
                if not stripped:
                    continue
                if stripped.startswith("=>"):
                    result.append(self.compact_long_line(line, preserve_gc_flags=is_gc_crash))
                elif problematic_lib and problematic_lib in stripped.lower():
                    result.append(self.compact_long_line(line, preserve_gc_flags=is_gc_crash))
                elif OOM_RE.search(stripped) or re.search(r"EXCEPTION_ACCESS_VIOLATION|SIGSEGV", stripped, re.I):
                    result.append(self.compact_long_line(line, preserve_gc_flags=is_gc_crash))
                elif (
                    keep_gpu_stack_clues
                    and ("stack slot" in current_sub_section or "top of stack" in current_sub_section)
                    and stack_slot_dll_kept < 8
                    and re.search(r"stack\s+at\s+sp\s*\+\s*\d+\s+slots?:.*\.(?:dll|so|dylib)\b", stripped, re.I)
                ):
                    result.append(self.compact_long_line(line, preserve_gc_flags=is_gc_crash))
                    stack_slot_dll_kept += 1
                elif (
                    keep_gpu_stack_clues
                    and "dynamic libraries" in current_sub_section
                    and dyn_gpu_dll_kept < 6
                    and hs_gpu_lib_re.search(stripped)
                ):
                    result.append(self.compact_long_line(line, preserve_gc_flags=is_gc_crash))
                    dyn_gpu_dll_kept += 1
                else:
                    skipped_count += 1
                continue

            if in_frames_section:
                if not stripped:
                    flush_frames()
                    result.append("")
                    continue
                if frames_kept < STRATEGY_A_MAX_HS_ERR_FRAMES:
                    frame_line = HS_ERR_LONG_DESC_RE.sub("(...)", line) if "(" in line and len(line) > 160 else line
                    result.append(self.compact_long_line(frame_line))
                    frames_kept += 1
                else:
                    frames_omitted += 1
                continue

            # Skip standalone raw memory/register/GC/thread-table lines outside skipped sections
            if re.match(
                r"^(?:0x[0-9a-f]{8,16}:\s+[0-9a-f]{8}|"
                r"0x[0-9a-f]{8,16}\s+(?:JavaThread|GCThread|CompilerThread|WatcherThread|VMThread|NotificationThread|UnknownThread|ServiceThread)\b|"
                r"R[A-Z0-9]{1,2}=0x[0-9a-f]+|Metaspace\s+used\b|Heap\s+(?:Initial|Parallel|Concurrent|Periodic)|"
                r"Pre-touch:|Parallel\s+Workers:|Concurrent\s+)",
                stripped,
                re.I,
            ):
                continue

            result.append(self.compact_long_line(line, preserve_gc_flags=is_gc_crash))

        flush_skipped()
        flush_frames()
        return "\n".join(result).strip()

    def _denoise_crash_report_lines(self, lines: list[str]) -> str:
        # First collect suspect identifiers ONLY from crash head/stacktrace/description/suspected-mods
        # (never from coremods list, Mixins in Stacktrace, Data Packs, Resource Packs, Modules, or System Details!)
        referenced_tokens: set[str] = set()
        priority_tokens: set[str] = set()
        top3_tokens: set[str] = set()
        top_stack_classes: set[str] = set()
        in_system_details = False
        in_header_coremods = False
        in_scan_modules = False
        in_scan_mixin_trace = False
        in_suspected_mod = False
        is_datapack_or_res_crash = False
        is_native_or_gl_crash = False
        is_mixin_or_linkage_crash = False
        is_gc_crash = any(
            re.search(r"OutOfMemoryError|GC\s+overhead|g1HeapRegion|G1GC", ln, re.I)
            for ln in lines[:80]
        )
        top_frames_seen = 0
        for line in lines:
            stripped_scan = line.strip()
            if CRASH_COREMOD_START_RE.match(line):
                in_header_coremods = True
                continue
            if in_header_coremods:
                if not stripped_scan or line.startswith(("Contact ", "//", "Time:", "Description:")):
                    in_header_coremods = False
                else:
                    continue
            if CRASH_MODULES_START_RE.match(line):
                in_scan_modules = True
                continue
            if in_scan_modules:
                if CRASH_ANY_DLL_LINE_RE.match(line):
                    continue
                in_scan_modules = False
            if CRASH_MIXIN_TRACE_START_RE.match(line):
                in_scan_mixin_trace = True
                continue
            if in_scan_mixin_trace:
                if not stripped_scan or CRASH_SECTION_HEADER_RE.match(line) or not line.startswith(("\t", "  ")):
                    in_scan_mixin_trace = False
                else:
                    continue
            if re.match(r"^\s*--\s*System\s+Details\s*--", line, re.I):
                in_system_details = True
            if DATAPACK_FAILURE_RE.search(line) or SHADER_FAILURE_RE.search(line):
                is_datapack_or_res_crash = True
            if CRASH_NATIVE_HEADER_RE.search(line):
                is_native_or_gl_crash = True
            if re.search(
                r"(?:Mixin|AbstractMethodError|NoSuchField(?:Error|Exception)|NoSuchMethod(?:Error|Exception)|InvalidAccessorException|InjectionError)",
                line,
                re.I,
            ) and not in_system_details:
                is_mixin_or_linkage_crash = True
            if re.match(r"^\s*Suspected\s+Mods?\s*:", line, re.I):
                in_suspected_mod = True
            elif in_suspected_mod and (not stripped_scan or not line.startswith(("\t", "  ")) or stripped_scan.startswith("Stacktrace:")):
                in_suspected_mod = False
            if not in_system_details and top_frames_seen < 8 and STACKTRACE_FRAME_RE.match(self.normalize_log_line(line)):
                cls_match = re.search(r"at\s+(?:[A-Za-z0-9_.-]+(?:@[^\s/]+)?/)*([A-Za-z0-9_.$]+)\.[A-Za-z0-9_$<>]+\(", line)
                cls_low = cls_match.group(1).lower() if cls_match else ""
                is_std_plumbing = cls_low.startswith(
                    ("java.", "javax.", "jdk.", "sun.", "com.google.common.", "it.unimi.dsi.")
                )
                if not is_std_plumbing:
                    top_frames_seen += 1
                    if cls_low:
                        top_stack_classes.add(cls_low)
            collect_this = (not in_system_details) or bool(
                re.match(
                    r"^\s*(?:Suspected\s+Mods?|Loaded\s+Shaderpack|GL\s+debug\s+messages|Sinytra\s+Connector|OptiFine\s+Version|RLTweaker\s+Error\s+Report)\s*:",
                    line,
                    re.I,
                )
            )
            if collect_this:
                # For top 8 stack frames, keep {pl:mixin:APP:...} tokens so crashing Mixin mods stay in referenced_tokens
                is_top_frame = (not in_system_details) and top_frames_seen <= 8 and STACKTRACE_FRAME_RE.match(self.normalize_log_line(line))
                scan_line = (
                    re.sub(r"\{[^}]*\}\s*$", "", line)
                    if ("{" in line and STACKTRACE_FRAME_RE.match(self.normalize_log_line(line)) and not is_top_frame)
                    else line
                )
                # Explicitly promote direct culprit mod IDs from Mixin/Caused-by lines (e.g. `from mod foo`, `mixins.foo.json`, `pl:mixin:APP:foo.mixins.json`)
                if not in_system_details:
                    is_ultra_top = in_suspected_mod or top_frames_seen <= 3 or bool(CAUSE_LINE_RE.match(stripped_scan))
                    for explicit_mod in re.findall(
                        r"(?:\bfrom\s+mod\s+|mixins?\.|pl:mixin:APP:|modid\s*[:=]\s*)([a-z0-9_-]{2,36})",
                        scan_line.lower(),
                    ):
                        clean_mid = explicit_mod.strip("._-")
                        if len(clean_mid) >= 2 and clean_mid not in CRASH_MOD_REF_STOPWORDS:
                            priority_tokens.add(clean_mid)
                            referenced_tokens.add(clean_mid)
                            if is_ultra_top:
                                top3_tokens.add(clean_mid)
                            nodash = clean_mid.replace("-", "").replace("_", "")
                            if len(nodash) >= 4:
                                priority_tokens.add(nodash)
                                referenced_tokens.add(nodash)
                                if is_ultra_top:
                                    top3_tokens.add(nodash)
                for token in re.findall(r"[a-z][a-z0-9_]{2,32}", scan_line.lower()):
                    if token not in CRASH_MOD_REF_STOPWORDS:
                        referenced_tokens.add(token)
                        if in_suspected_mod or top_frames_seen <= 8 or CAUSE_LINE_RE.match(stripped_scan):
                            priority_tokens.add(token)
                        if in_suspected_mod or top_frames_seen <= 3 or CAUSE_LINE_RE.match(stripped_scan):
                            top3_tokens.add(token)

        # Collapse repetitive identical FML `-- Mod loading issue for:` blocks from the same parent jar (e.g. 30+ fabric submodules)
        lines = self._collapse_repetitive_fml_issue_blocks(lines)
        # Collapse giant repetitive `Suppressed:` floods (e.g. 500+ Forge ObjectHolderRegistry missing-registry blocks)
        lines = self._collapse_repetitive_suppressed_blocks(lines)

        # Compact giant stacktrace runs, plumbing frames, AND deduplicate repeated stacktrace blocks across sections
        compacted_stack_lines = self._compact_stacktrace_lines(lines)

        result: list[str] = []
        in_mod_list = False
        mod_lines_buffer: list[str] = []
        in_coremods = False
        coremod_buffer: list[str] = []
        in_modules_section = False
        dll_omitted = 0
        in_mixin_trace = False
        mixin_trace_buffer: list[str] = []
        seen_mixin_trace_classes: set[str] = set()

        def flush_mixin_trace() -> None:
            nonlocal in_mixin_trace, mixin_trace_buffer
            if not in_mixin_trace:
                return
            kept_trace: list[str] = []
            current_cls = ""
            keep_current_cls = False
            kept_classes = 0
            kept_mixins = 0
            omitted_mixins = 0
            for ml in mixin_trace_buffer:
                st = ml.strip()
                if not st:
                    continue
                if st.endswith(":") and not ml.startswith(("\t\t", "        ")):
                    cls_key = st.rstrip(":").lower()
                    current_cls = cls_key
                    if cls_key in seen_mixin_trace_classes:
                        keep_current_cls = False
                    else:
                        seen_mixin_trace_classes.add(cls_key)
                        is_direct_top = cls_key in top_stack_classes
                        if is_direct_top and kept_classes < 2 and (is_mixin_or_linkage_crash or kept_mixins < 8):
                            keep_current_cls = True
                            kept_classes += 1
                            kept_trace.append(ml)
                        else:
                            keep_current_cls = False
                    continue
                if keep_current_cls and kept_mixins < 8:
                    kept_trace.append(self.compact_long_line(ml))
                    kept_mixins += 1
                else:
                    omitted_mixins += 1
            if kept_trace:
                result.append("Mixins in Stacktrace:")
                result.extend(kept_trace)
                if omitted_mixins > 0:
                    result.append(f"\t...[已折叠其余 {omitted_mixins} 条堆栈关联 Mixin 条目]...")
            elif omitted_mixins > 0:
                result.append(f"\t...[已折叠重复/非首帧 Mixins in Stacktrace: {omitted_mixins} 条]...")
            in_mixin_trace = False
            mixin_trace_buffer = []

        def flush_dlls() -> None:
            nonlocal dll_omitted
            if dll_omitted > 0:
                result.append(f"\t\t...[已折叠 {dll_omitted} 个常规系统/JDK DLL 模块]...")
                dll_omitted = 0

        def flush_coremods() -> None:
            nonlocal in_coremods, coremod_buffer
            if not in_coremods:
                return
            if len(coremod_buffer) <= 10:
                result.extend(self.compact_long_line(cm) for cm in coremod_buffer)
            else:
                kept = []
                for cm in coremod_buffer:
                    if self._mod_line_referenced(cm.lower(), referenced_tokens) or len(kept) < 3:
                        kept.append(self.compact_long_line(cm))
                kept = kept[:10]
                result.extend(kept)
                omitted = len(coremod_buffer) - len(kept)
                if omitted > 0:
                    result.append(f"  ...[已折叠其余 {omitted} 个 coremod 条目]...")
            in_coremods = False
            coremod_buffer = []

        def flush_mod_list() -> None:
            nonlocal in_mod_list, mod_lines_buffer
            if not in_mod_list:
                return
            if len(mod_lines_buffer) <= STRATEGY_A_MAX_INLINE_MODS:
                result.extend(self._compact_mod_list_row(ml) for ml in mod_lines_buffer)
            else:
                errored_idxs: list[int] = []
                top3_exact_idxs: list[int] = []
                core_and_exact_idxs: list[int] = []
                priority_idxs: list[int] = []
                other_ref_idxs: list[int] = []
                for buf_idx, mod_line in enumerate(mod_lines_buffer):
                    low = mod_line.lower()
                    # Detect 1.12.2 Forge Errored state (e.g. | LCE | or | UCE |) as well as modern |ERROR|
                    is_errored_state = bool(
                        re.match(r"^\s*\|\s*[ULCHIJAD]*E[ULCHIJAD]*\s*\|", mod_line)
                    )
                    if is_errored_state or any(tok in low for tok in ("|error", "failed", "suspect", "missing")):
                        errored_idxs.append(buf_idx)
                    elif self._mod_line_exact_id_match(low, top3_tokens):
                        top3_exact_idxs.append(buf_idx)
                    elif self._mod_line_exact_id_match(low, priority_tokens):
                        core_and_exact_idxs.append(buf_idx)
                    elif self._mod_line_referenced(low, priority_tokens):
                        priority_idxs.append(buf_idx)
                    elif self._mod_line_referenced(low, referenced_tokens):
                        other_ref_idxs.append(buf_idx)
                chosen_idxs: list[int] = []
                seen_idx: set[int] = set()
                for idx_m in (errored_idxs + top3_exact_idxs + core_and_exact_idxs + priority_idxs + other_ref_idxs):
                    if idx_m not in seen_idx:
                        seen_idx.add(idx_m)
                        chosen_idxs.append(idx_m)
                        if len(chosen_idxs) >= 16:
                            break
                # Preserve Fabric/Quilt nested jar-in-jar parent mod rows (e.g. `do_a_barrel_roll` -> `fabric-permissions-api-v0`)
                def _indent_width(s: str) -> int:
                    w = 0
                    for ch in s:
                        if ch == "\t":
                            w += 4
                        elif ch == " ":
                            w += 1
                        else:
                            break
                    return w

                is_fabric_tree = any(
                    re.match(r"^\s+[a-z0-9_-]{2,40}\s*:\s+\S+", ml, re.I) and "|" not in ml
                    for ml in mod_lines_buffer[:12]
                )
                if is_fabric_tree and chosen_idxs:
                    min_indent = min(_indent_width(ml) for ml in mod_lines_buffer if ml.strip())
                    parent_adds: set[int] = set()
                    for ci in list(chosen_idxs):
                        cur_w = _indent_width(mod_lines_buffer[ci])
                        if cur_w > min_indent:
                            target_w = cur_w
                            for back in range(ci - 1, -1, -1):
                                bw = _indent_width(mod_lines_buffer[back])
                                if bw < target_w:
                                    parent_adds.add(back)
                                    target_w = bw
                                    if target_w <= min_indent:
                                        break
                    final_idxs = sorted(set(chosen_idxs) | parent_adds)
                else:
                    final_idxs = chosen_idxs
                kept_mods = [self._compact_mod_list_row(mod_lines_buffer[i]) for i in final_idxs]
                result.extend(kept_mods)
                omitted = len(mod_lines_buffer) - len(kept_mods)
                if omitted > 0:
                    result.append(f"\t...[已折叠 {omitted} 个未直接关联崩溃堆栈的模组条目]...")
            in_mod_list = False
            mod_lines_buffer = []

        total_compacted = len(compacted_stack_lines)
        for idx_line, line in enumerate(compacted_stack_lines):
            stripped = line.strip()

            if CRASH_MIXIN_TRACE_START_RE.match(line):
                flush_dlls()
                flush_mod_list()
                flush_mixin_trace()
                in_modules_section = False
                in_mixin_trace = True
                mixin_trace_buffer = []
                continue

            if in_mixin_trace:
                if stripped and line.startswith(("\t", "  ")) and not CRASH_SECTION_HEADER_RE.match(line):
                    mixin_trace_buffer.append(line)
                    continue
                flush_mixin_trace()
                if not stripped:
                    result.append("")
                    continue

            if CRASH_COREMOD_START_RE.match(line):
                flush_dlls()
                flush_mod_list()
                in_modules_section = False
                result.append(self.compact_long_line(line, preserve_gc_flags=is_gc_crash))
                in_coremods = True
                coremod_buffer = []
                continue

            if in_coremods:
                if stripped and (
                    line.startswith((" ", "\t"))
                    or (
                        not stripped.startswith(("Contact ", "//", "Time:", "Description:", "GL info:", "-- "))
                        and (".jar)" in stripped or "FoamFix" in stripped or "coremod" in stripped.lower())
                    )
                ):
                    coremod_buffer.append(line)
                    continue
                if not stripped:
                    next_non_blank = ""
                    for look in range(idx_line + 1, min(total_compacted, idx_line + 3)):
                        if compacted_stack_lines[look].strip():
                            next_non_blank = compacted_stack_lines[look]
                            break
                    if next_non_blank and (
                        ".jar)" in next_non_blank
                        or next_non_blank.startswith("  ")
                        or "FoamFix" in next_non_blank
                    ) and not next_non_blank.strip().startswith(("GL info:", "-- ", "Contact ", "Time:", "Description:")):
                        continue
                flush_coremods()

            if CRASH_MODULES_START_RE.match(line):
                flush_dlls()
                flush_mod_list()
                in_modules_section = True
                result.append(self.compact_long_line(line, preserve_gc_flags=is_gc_crash))
                continue

            if in_modules_section:
                if CRASH_ANY_DLL_LINE_RE.match(line):
                    # Match referenced_tokens ONLY against the DLL filename stem before ':', never description/vendor!
                    dll_filename = stripped.split(":", 1)[0].lower()
                    dll_stem = re.sub(r"\.(?:dll|exe)$", "", dll_filename)
                    is_culprit_dll = len(dll_stem) >= 5 and any(
                        tok in dll_stem for tok in referenced_tokens if len(tok) >= 5
                    )
                    is_gpu_dll = bool(CRASH_GPU_OR_KEY_DLL_RE.match(line))
                    keep_dll = is_culprit_dll or (is_native_or_gl_crash and is_gpu_dll)
                    if not keep_dll:
                        dll_omitted += 1
                        continue
                    result.append(self.compact_long_line(line, preserve_gc_flags=is_gc_crash))
                    continue
                flush_dlls()
                in_modules_section = False

            if CRASH_MOD_LIST_START_RE.match(line) or (
                not in_mod_list and (CRASH_112_MOD_ROW_RE.match(line) or CRASH_112_MOD_HEADER_RE.match(line))
            ):
                flush_dlls()
                flush_mod_list()
                in_mod_list = True
                mod_lines_buffer = []
                if CRASH_112_MOD_ROW_RE.match(line):
                    mod_lines_buffer.append(line)
                elif not CRASH_112_MOD_HEADER_RE.match(line):
                    result.append(self.compact_long_line(line, preserve_gc_flags=is_gc_crash))
                continue

            if in_mod_list:
                if CRASH_112_STATES_CONT_RE.match(line) or CRASH_112_MOD_HEADER_RE.match(line):
                    # Skip 1.12.2 Forge `States:` continuation lines & ASCII table header/divider
                    continue
                if CRASH_SECTION_HEADER_RE.match(line) or (
                    stripped
                    and not line.startswith((" ", "\t"))
                    and ":" in stripped
                    and not stripped.startswith("|")
                ):
                    flush_mod_list()
                    result.append(self.compact_long_line(line, preserve_gc_flags=is_gc_crash))
                elif stripped and (
                    CRASH_112_MOD_ROW_RE.match(line)
                    or line.startswith(("\t\t", "        ", "    "))
                    or "|" in stripped
                    or ".jar" in stripped.lower()
                    or re.match(r"^\s*[-*]\s+", line)
                    or stripped.startswith("+-")
                ):
                    if not (stripped.startswith("+-") or stripped.startswith("| State") or stripped.startswith("| ===")):
                        mod_lines_buffer.append(line)
                elif not stripped:
                    # In 1.12.2 crash reports, a blank line often separates `States:` from the `| LCHIJA |` table!
                    next_non_blank = ""
                    for look in range(idx_line + 1, min(total_compacted, idx_line + 4)):
                        if compacted_stack_lines[look].strip():
                            next_non_blank = compacted_stack_lines[look]
                            break
                    if next_non_blank and (
                        CRASH_112_MOD_ROW_RE.match(next_non_blank)
                        or CRASH_112_MOD_HEADER_RE.match(next_non_blank)
                        or CRASH_112_STATES_CONT_RE.match(next_non_blank)
                    ):
                        continue
                    flush_mod_list()
                    result.append("")
                else:
                    flush_mod_list()
                    result.append(self.compact_long_line(line, preserve_gc_flags=is_gc_crash))
                continue

            # Compact routine Windows/JDK DLL entries even outside explicit `Modules:` header
            if CRASH_WINDOWS_DLL_RE.match(line) and not CRASH_GPU_OR_KEY_DLL_RE.search(line):
                dll_omitted += 1
                continue
            flush_dlls()

            # Drop verbose hardware/storage/service boilerplate lines
            if CRASH_NOISY_SYS_DETAIL_RE.match(line):
                continue

            # Compact huge Active/Available Data Packs or Resource Packs lines unless relevant
            if not is_datapack_or_res_crash:
                pack_match = CRASH_PACK_LIST_LINE_RE.match(line)
                if pack_match:
                    prefix = pack_match.group(1)
                    items = [p.strip() for p in pack_match.group(2).split(",") if p.strip()]
                    preview = ", ".join(items[:6])
                    result.append(f"{prefix}{preview}, ...[共 {len(items)} 项，其余已折叠]")
                    continue

            result.append(self.compact_long_line(line))

        flush_mixin_trace()
        flush_dlls()
        flush_coremods()
        flush_mod_list()
        # Collapse runs of 3+ blank lines down to 1 blank line
        cleaned: list[str] = []
        blank_run = 0
        for row in result:
            if not row.strip():
                blank_run += 1
                if blank_run <= 1:
                    cleaned.append("")
            else:
                blank_run = 0
                cleaned.append(row)
        return "\n".join(cleaned).strip()

    def _compact_mod_list_row(self, line: str) -> str:
        if "|" in line:
            leading_ws = line[: len(line) - len(line.lstrip(" \t"))]
            raw_cols = [col.strip() for col in line.strip().split("|")]
            # Strip trailing empty cell and noisy Manifest / SHA-256 signature column
            filtered_cols: list[str] = []
            for col in raw_cols:
                if not col:
                    continue
                if col.lower().startswith("manifest:"):
                    continue
                # Skip long hex signature hashes (1.12.2 Forge signature column)
                if re.fullmatch(r"[0-9a-f]{24,64}", col, re.I) or col.lower() == "none":
                    continue
                filtered_cols.append(col)
            if filtered_cols:
                return self.compact_long_line(f"{leading_ws}{' | '.join(filtered_cols)}")
        return self.compact_long_line(line)

    def _collapse_repetitive_fml_issue_blocks(self, lines: list[str]) -> list[str]:
        """Collapse repetitive `-- Mod loading issue for:` sections sharing the same parent jar and constraint."""
        issue_hdr_re = re.compile(r"^\s*--\s*Mod\s+loading\s+issue\s+for:\s*(.+?)\s*--\s*$", re.I)
        if sum(1 for ln in lines if issue_hdr_re.match(ln)) <= 8:
            return lines
        out: list[str] = []
        n = len(lines)
        i = 0
        # Collect contiguous/nearby issue blocks
        seen_groups: dict[tuple[str, str], list[list[str]]] = {}
        group_order: list[tuple[str, str]] = []
        block_positions: dict[tuple[str, str], int] = {}

        def parse_block_key(blk: list[str]) -> tuple[str, str]:
            outer_jar = ""
            fail_lines: list[str] = []
            for ln in blk:
                st = ln.strip()
                if st.lower().startswith("mod file:"):
                    m_jar = re.search(r"([^/\\!\s#]+\.jar)(?:#\d+)?!/", st, re.I)
                    if m_jar:
                        outer_jar = m_jar.group(1).lower()
                elif st.lower().startswith(("failure message:", "currently,")):
                    norm_fail = re.sub(r"\bmod\s+[a-z0-9_.-]+\s+", "mod <submod> ", st, flags=re.I)
                    fail_lines.append(norm_fail.lower())
            if outer_jar and fail_lines:
                return (outer_jar, " | ".join(fail_lines))
            return ("", "")

        while i < n:
            if issue_hdr_re.match(lines[i]):
                j = i + 1
                while j < n and not issue_hdr_re.match(lines[j]) and not re.match(r"^\s*--\s*(?!Mod\s+loading\s+issue)", lines[j], re.I):
                    j += 1
                blk = lines[i:j]
                key = parse_block_key(blk)
                if key[0]:
                    if key not in seen_groups:
                        seen_groups[key] = []
                        group_order.append(key)
                        block_positions[key] = len(out)
                        out.append(f"__FML_GROUP_PLACEHOLDER__:{len(group_order) - 1}")
                    seen_groups[key].append(blk)
                else:
                    out.extend(blk)
                i = j
            else:
                out.append(lines[i])
                i += 1

        final_lines: list[str] = []
        for row in out:
            if row.startswith("__FML_GROUP_PLACEHOLDER__:"):
                g_idx = int(row.split(":", 1)[1])
                key = group_order[g_idx]
                blks = seen_groups[key]
                if len(blks) <= 3:
                    for b in blks:
                        final_lines.extend(b)
                else:
                    for b in blks[:2]:
                        final_lines.extend(b)
                    final_lines.append(
                        f"\t...[同外层包 {key[0]} 另有 {len(blks) - 2} 个子模块报相同版本约束（{key[1][:140]}），已折叠]..."
                    )
                    final_lines.append("")
            else:
                final_lines.append(row)
        return final_lines

    def _collapse_repetitive_suppressed_blocks(self, lines: list[str]) -> list[str]:
        """Collapse huge floods of repetitive `Suppressed:` blocks in crash reports (e.g. 500+ Forge ObjectHolderRegistry
        missing-registry errors) while preserving at least one representative per distinct registry key / exception type."""
        sup_re = re.compile(r"^([ \t]*)Suppressed:\s*(.+)$", re.I)
        if sum(1 for ln in lines if sup_re.match(ln)) <= 8:
            return lines
        reg_key_re = re.compile(
            r'Unable\s+to\s+find\s+registry\s+with\s+key\s+([a-z0-9_.:/-]+)(?:\s+for\s+mod\s+"([^"]+)")?',
            re.I,
        )
        out: list[str] = []
        n = len(lines)
        i = 0
        # Group key -> (first_block_lines, total_count, sample_mods, placeholder_pos)
        groups: dict[tuple[int, str], list] = {}
        group_order: list[tuple[int, str]] = []

        def _indent_len(s: str) -> int:
            return len(s.expandtabs(4)) - len(s.lstrip(" \t").expandtabs(4))

        while i < n:
            m = sup_re.match(lines[i])
            if not m:
                out.append(lines[i])
                i += 1
                continue
            indent_w = len(m.group(1).expandtabs(4))
            # Outer wrapper `Suppressed:` (e.g. `Failed to apply some object holders, see suppressed exceptions for details`)
            # stays intact when immediately followed by deeper-indented child `Suppressed:` lines
            if "see suppressed exceptions" in m.group(2).lower():
                out.append(lines[i])
                i += 1
                continue
            j = i + 1
            while j < n:
                st = lines[j].strip()
                if not st:
                    j += 1
                    continue
                if re.match(r"^\s*--\s*.+\s*--\s*$", lines[j]):
                    break
                cur_w = _indent_len(lines[j])
                if sup_re.match(lines[j]) and cur_w <= indent_w:
                    break
                if cur_w < indent_w and not st.startswith(("at ", "Caused by", "... ")):
                    break
                j += 1
            blk = lines[i:j]
            header_msg = m.group(2).strip()
            m_reg = reg_key_re.search(header_msg)
            if m_reg:
                reg_key = m_reg.group(1).lower()
                mod_name = (m_reg.group(2) or "").strip()
                gkey = (indent_w, f"missing_registry:{reg_key}")
            else:
                norm_msg = re.sub(r'"[^"]+"', '"<str>"', header_msg)
                norm_msg = re.sub(r"\b\d+\b", "<n>", norm_msg)
                mod_name = ""
                gkey = (indent_w, norm_msg[:140].lower())
            if gkey not in groups:
                # Keep full header + Caused by + top 6 stack frames on the first representative of each distinct group
                compact_blk: list[str] = []
                frames_in_blk = 0
                omitted_frames = 0
                for bl in blk:
                    bst = bl.strip()
                    if not bst:
                        continue
                    if bst.startswith(("at ", "... ")):
                        if frames_in_blk < 6:
                            compact_blk.append(bl)
                            frames_in_blk += 1
                        else:
                            omitted_frames += 1
                    else:
                        if omitted_frames > 0:
                            compact_blk.append(f"{m.group(1)}\t...[已折叠同组其余 {omitted_frames} 行栈帧]...")
                            omitted_frames = 0
                        frames_in_blk = 0
                        compact_blk.append(bl)
                if omitted_frames > 0:
                    compact_blk.append(f"{m.group(1)}\t...[已折叠同组其余 {omitted_frames} 行栈帧]...")
                groups[gkey] = [compact_blk, 1, [mod_name] if mod_name else [], m.group(1)]
                group_order.append(gkey)
                out.append(f"__SUP_GROUP_PLACEHOLDER__:{len(group_order) - 1}")
            else:
                entry = groups[gkey]
                entry[1] += 1
                if mod_name and mod_name not in entry[2] and len(entry[2]) < 5:
                    entry[2].append(mod_name)
            i = j

        final_lines: list[str] = []
        for row in out:
            if row.startswith("__SUP_GROUP_PLACEHOLDER__:"):
                gkey = group_order[int(row.split(":", 1)[1])]
                compact_blk, cnt, mods, indent_str = groups[gkey]
                final_lines.extend(compact_blk)
                if cnt > 1:
                    mod_hint = f"，涉及模组示例：{', '.join(mods)}" if mods else ""
                    label = gkey[1]
                    final_lines.append(
                        f"{indent_str}...[同类型 Suppressed 异常（{label}）共出现 {cnt} 次，已折叠其余 {cnt - 1} 次{mod_hint}]..."
                    )
            else:
                final_lines.append(row)
        return final_lines

    def _mod_line_exact_id_match(self, mod_line_lower: str, priority_tokens: set[str]) -> bool:
        # Core runtime / loader rows always stay at top priority
        if re.match(r"^\s*(?:fabricloader|minecraft|java|quilt_loader|fabric-api)\s*:", mod_line_lower):
            return True
        cols = [col.strip() for col in mod_line_lower.split("|") if col.strip()]
        core_ids = {"minecraft", "forge", "neoforge", "fabricloader", "fml"}
        if len(cols) >= 4 and not re.fullmatch(r"[ulchijade]{1,8}", cols[0]):
            mod_id = cols[2]
            mod_nodash = mod_id.replace("_", "").replace("-", "")
            return (
                mod_id in core_ids
                or (len(mod_id) >= 3 and mod_id in priority_tokens)
                or (len(mod_nodash) >= 4 and mod_nodash in priority_tokens)
            )
        if len(cols) >= 3 and re.fullmatch(r"[ulchijade]{1,8}", cols[0]):
            mod_id = cols[1]
            mod_nodash = mod_id.replace("_", "").replace("-", "")
            return (
                mod_id in core_ids
                or mod_id == "optifine"
                or (len(mod_id) >= 3 and mod_id in priority_tokens)
                or (len(mod_nodash) >= 4 and mod_nodash in priority_tokens)
            )
        fab_mod_match = re.match(r"^\s*([a-z0-9_-]{2,40})\s*:\s*(.+)$", mod_line_lower)
        if fab_mod_match:
            fab_id = fab_mod_match.group(1)
            fab_id_nodash = fab_id.replace("-", "").replace("_", "")
            if fab_id in priority_tokens or (len(fab_id_nodash) >= 4 and fab_id_nodash in priority_tokens):
                return True
            # Match companion/bootstrap sub-mod sharing exact prefix (e.g. customskinloader-bootstrap when customskinloader is culprit)
            for tok in priority_tokens:
                if len(tok) >= 5 and (fab_id.startswith(tok + "-") or fab_id.startswith(tok + "_")):
                    return True
        return False

    def _mod_line_referenced(self, mod_line_lower: str, referenced_tokens: set[str]) -> bool:
        # Always retain Fabric/Quilt core loader/runtime entries (e.g. "fabricloader: Fabric Loader 0.19.5")
        if re.match(r"^\s*(?:fabricloader|minecraft|java|quilt_loader|fabric-api)\s*:", mod_line_lower):
            return True
        cols = [col.strip() for col in mod_line_lower.split("|") if col.strip()]
        # Always retain core Minecraft / loader rows in Mod List for environment grounding
        core_ids = {"minecraft", "forge", "neoforge", "fabricloader", "fml"}
        # Modern Forge/NeoForge/Connector table: jar | Name | modid | version | [status | Manifest]
        if len(cols) >= 4 and not re.fullmatch(r"[ulchijade]{1,8}", cols[0]):
            mod_id = cols[2]
            if mod_id in core_ids:
                return True
            if len(mod_id) >= 3 and mod_id not in CRASH_MOD_REF_STOPWORDS and mod_id in referenced_tokens:
                return True
            jar_col = cols[0]
            jar_match = re.search(r"([a-z0-9_.-]+)\.jar", jar_col)
            if jar_match:
                stem = re.split(r"[-+.0-9]", jar_match.group(1))[0]
                if len(stem) >= 4 and stem not in CRASH_MOD_REF_STOPWORDS and stem in referenced_tokens:
                    return True
            return False
        # 1.12.2 Forge table: State | modid | version | Source.jar | Signature
        if len(cols) >= 3 and re.fullmatch(r"[ulchijade]{1,8}", cols[0]):
            mod_id = cols[1]
            if mod_id in core_ids or mod_id == "optifine":
                return True
            if len(mod_id) >= 3 and mod_id not in CRASH_MOD_REF_STOPWORDS and mod_id in referenced_tokens:
                return True
            return False
        # Fabric/Quilt "modid: Mod Display Name version" indented list rows (e.g. "customskinloader: CustomSkinLoader 14.27")
        fab_mod_match = re.match(r"^\s*([a-z0-9_-]{2,40})\s*:\s*(.+)$", mod_line_lower)
        if fab_mod_match:
            fab_id = fab_mod_match.group(1)
            fab_id_nodash = fab_id.replace("-", "").replace("_", "")
            if fab_id in referenced_tokens or (len(fab_id_nodash) >= 4 and fab_id_nodash in referenced_tokens):
                return True
            for tok in re.findall(r"[a-z][a-z0-9_]{3,32}", fab_mod_match.group(2)):
                if tok not in CRASH_MOD_REF_STOPWORDS and tok in referenced_tokens:
                    return True
        # Fallback for Fabric bullet / coremod lines
        jar_match = re.search(r"([a-z0-9_.-]+)\.jar", mod_line_lower)
        if jar_match:
            stem = re.split(r"[-_+.0-9]", jar_match.group(1))[0]
            if len(stem) >= 4 and stem not in CRASH_MOD_REF_STOPWORDS and stem in referenced_tokens:
                return True
        for col in cols[:3]:
            if len(col) >= 3 and col not in CRASH_MOD_REF_STOPWORDS and col in referenced_tokens:
                return True
        return False

    def _normalize_stack_frame_sig(self, frame: str) -> str:
        norm = self.normalize_log_line(frame)
        norm = re.sub(r"^at\s+", "", norm, flags=re.I)
        norm = STACK_FRAME_MODULE_PREFIX_RE.sub("", norm)
        # Drop ~[jar] and {re:mixin} metadata to compare pure method frame identity
        norm = re.sub(r"\s+~?\[[^\]]*\].*$", "", norm)
        norm = re.sub(r"\s*\{[^}]*\}\s*$", "", norm)
        return norm.strip().lower()

    def _is_plumbing_frame(self, frame: str) -> bool:
        norm = self.normalize_log_line(frame)
        if not re.match(r"^at\s+", norm, re.I):
            return False
        after_at = re.sub(r"^at\s+", "", norm, flags=re.I)
        after_mod = STACK_FRAME_MODULE_PREFIX_RE.sub("", after_at)
        return bool(PLUMBING_FRAME_RE.match(after_mod))

    def _compact_stacktrace_lines(self, lines: list[str]) -> list[str]:
        out: list[str] = []
        frame_run: list[str] = []
        seen_frame_sigs: set[str] = set()

        def flush_frames() -> None:
            nonlocal frame_run
            if not frame_run:
                return
            frame_sigs = [self._normalize_stack_frame_sig(f) for f in frame_run]
            real_sigs = [s for s in frame_sigs if s and not s.startswith("... ")]

            # 1. Cross-section duplicate stacktrace detection (e.g. -- Head -- / -- MOD ... -- / Suppressed:)
            if len(real_sigs) >= 4 and seen_frame_sigs:
                overlap_count = sum(1 for s in real_sigs if s in seen_frame_sigs)
                if overlap_count / len(real_sigs) >= 0.72:
                    # Preserve up to 4 NEW unseen non-plumbing frames at the top so zero new clues are lost
                    new_top: list[str] = []
                    for f, sig in zip(frame_run, frame_sigs):
                        if sig and sig not in seen_frame_sigs and not sig.startswith("... ") and not self._is_plumbing_frame(f):
                            new_top.append(f)
                            seen_frame_sigs.add(sig)
                            if len(new_top) >= 4:
                                break
                    out.extend(new_top)
                    folded_n = len(frame_run) - len(new_top)
                    if folded_n > 0:
                        out.append(f"\t...[同前文主堆栈，已折叠 {folded_n} 行重复栈帧]...")
                    frame_run = []
                    return

                # Even if top frames are new, trim long already-seen trailing framework suffix (>=5 frames)
                tail_dup = 0
                for f, sig in zip(reversed(frame_run), reversed(frame_sigs)):
                    if sig.startswith("... ") or sig in seen_frame_sigs:
                        tail_dup += 1
                    else:
                        break
                if tail_dup >= 5 and len(frame_run) - tail_dup >= 2:
                    trimmed_run = frame_run[: len(frame_run) - tail_dup]
                    trimmed_sigs = frame_sigs[: len(frame_run) - tail_dup]
                    seen_frame_sigs.update(s for s in trimmed_sigs if s and not s.startswith("... "))
                    out.extend(self._compact_single_frame_run(trimmed_run))
                    out.append(f"\t...[已省略 {tail_dup} 行与前文重复的底层栈帧]...")
                    frame_run = []
                    return

            seen_frame_sigs.update(real_sigs)
            out.extend(self._compact_single_frame_run(frame_run))
            frame_run = []

        for line in lines:
            norm = self.normalize_log_line(line)
            if STACKTRACE_FRAME_RE.match(norm):
                frame_run.append(line)
            else:
                flush_frames()
                out.append(line)
        flush_frames()
        return out

    def _compact_single_frame_run(self, frame_run: list[str]) -> list[str]:
        # 1. Detect tight StackOverflowError recursion cycles
        if len(frame_run) > 16:
            norm_frames = [self.normalize_line_for_body_fold(self.normalize_log_line(f)) for f in frame_run]
            if len(set(norm_frames)) / len(norm_frames) <= 0.35:
                compacted: list[str] = []
                keep_pos: list[int] = []
                seen_counts: dict[str, int] = {}
                for pos, key in enumerate(norm_frames):
                    seen_counts[key] = seen_counts.get(key, 0) + 1
                    if seen_counts[key] <= 2 or pos >= len(frame_run) - 3:
                        keep_pos.append(pos)
                prev = -1
                for pos in keep_pos:
                    if prev >= 0 and pos > prev + 1:
                        compacted.append(f"\t...[已省略 {pos - prev - 1} 层重复递归栈帧]...")
                    compacted.append(frame_run[pos])
                    prev = pos
                return compacted

        # 2. Collapse contiguous runs of >=4 pure plumbing/reflection/ModLauncher/Mixin-internal frames
        #    while ALWAYS keeping the top 2 frames of every stacktrace and ALL mod/game frames!
        if len(frame_run) >= 6:
            plumbing_compacted: list[str] = []
            i = 0
            n = len(frame_run)
            while i < n:
                if i < 2 or not self._is_plumbing_frame(frame_run[i]):
                    plumbing_compacted.append(frame_run[i])
                    i += 1
                    continue
                j = i
                while j < n and self._is_plumbing_frame(frame_run[j]):
                    j += 1
                run_len = j - i
                if run_len >= 4:
                    plumbing_compacted.append(frame_run[i])
                    plumbing_compacted.append(f"\t...[已省略 {run_len - 2} 层框架/反射/Mixin内部栈帧]...")
                    plumbing_compacted.append(frame_run[j - 1])
                else:
                    plumbing_compacted.extend(frame_run[i:j])
                i = j
            frame_run = plumbing_compacted

        # 3. For very deep non-plumbing traces (>24 frames), keep head + tail + mod frames
        if len(frame_run) <= STRATEGY_C_MAX_BLOCK_FRAMES_HEAD + STRATEGY_C_MAX_BLOCK_FRAMES_TAIL + 6:
            return list(frame_run)
        keep_positions: set[int] = set(range(0, STRATEGY_C_MAX_BLOCK_FRAMES_HEAD))
        keep_positions.update(
            range(max(0, len(frame_run) - STRATEGY_C_MAX_BLOCK_FRAMES_TAIL), len(frame_run))
        )
        mod_kept = 0
        seen_mod_frames: set[str] = set()
        for pos, frame in enumerate(frame_run):
            if pos in keep_positions:
                continue
            norm = frame.strip()
            if not FRAMEWORK_FRAME_PREFIX_RE.match(norm):
                key = self.normalize_line_for_body_fold(norm)
                if key not in seen_mod_frames and mod_kept < STRATEGY_C_MAX_MOD_FRAMES_PER_SECTION:
                    keep_positions.add(pos)
                    seen_mod_frames.add(key)
                    mod_kept += 1
        out: list[str] = []
        prev = -1
        for pos in sorted(keep_positions):
            if prev >= 0 and pos > prev + 1:
                out.append(f"\t...[已省略 {pos - prev - 1} 层中间/框架栈帧]...")
            out.append(frame_run[pos])
            prev = pos
        return out

    def _fit_strategy_a_to_budget(self, text: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        lines = text.splitlines()
        # Keep top (header + root stacktrace) + bottom (system details / VM args)
        head_budget = int(limit * 0.68)
        tail_budget = max(200, limit - head_budget - 40)
        head_lines: list[str] = []
        used = 0
        for line in lines:
            if used + len(line) + 1 > head_budget:
                break
            head_lines.append(line)
            used += len(line) + 1
        tail_lines: list[str] = []
        used_tail = 0
        for line in reversed(lines[len(head_lines) :]):
            if used_tail + len(line) + 1 > tail_budget:
                break
            tail_lines.append(line)
            used_tail += len(line) + 1
        tail_lines.reverse()
        if tail_lines:
            combined = "\n".join(head_lines) + "\n...[中间冗余内容已省略]...\n" + "\n".join(tail_lines)
            return combined[:limit]
        return text[:limit]

    def compact_long_line(self, line: str, preserve_gc_flags: bool = False) -> str:
        if not line:
            return line
        compacted = CLASSPATH_ARG_RE.sub(self._replace_classpath_arg, line)
        compacted = JAVA_PATH_PROP_RE.sub(self._replace_classpath_arg, compacted)
        compacted = JAVA_LIBRARY_PATH_MSG_RE.sub(self._replace_library_path_msg, compacted)
        bare_jar_match = BARE_JAR_LIST_LINE_RE.match(compacted)
        if bare_jar_match and (".jar" in bare_jar_match.group(2) or bare_jar_match.group(2).count(":") >= 4 or bare_jar_match.group(2).count(";") >= 4):
            payload = bare_jar_match.group(2)
            sep = ";" if payload.count(";") >= payload.count(":") else ":"
            entries = max(1, payload.count(sep) + 1)
            compacted = f"{bare_jar_match.group(1)}<classpath: {entries} entries omitted>"
        jvm_flags_match = JVM_FLAGS_LINE_RE.match(compacted)
        if jvm_flags_match:
            compacted = self._compact_jvm_flags_line(
                jvm_flags_match.group(1), jvm_flags_match.group(2), preserve_gc_flags=preserve_gc_flags
            )
        java_cmd_match = JAVA_COMMAND_LINE_RE.match(compacted)
        if java_cmd_match:
            compacted = self._compact_java_command_line(java_cmd_match.group(1), java_cmd_match.group(2))
        if ".git-" in compacted:
            compacted = STACK_FRAME_GIT_HASH_RE.sub("", compacted)
        if compacted.endswith(" {}") and STACKTRACE_FRAME_RE.match(self.normalize_log_line(compacted)):
            compacted = compacted[:-3]
        if "{" in compacted and len(compacted) > 130 and STACKTRACE_FRAME_RE.match(self.normalize_log_line(compacted)):
            compacted = STACK_FRAME_BRACE_RE.sub(self._replace_stack_frame_brace, compacted)
        if len(compacted) > MAX_SINGLE_LINE_CHARS:
            head_len = MAX_SINGLE_LINE_CHARS - 260
            omitted = len(compacted) - MAX_SINGLE_LINE_CHARS + 60
            compacted = f"{compacted[:head_len]} ...[已省略 {omitted} 字符]... {compacted[-200:]}"
        return compacted

    def _replace_library_path_msg(self, match: re.Match[str]) -> str:
        prefix = match.group(1)
        payload = match.group(2)
        sep = ";" if payload.count(";") >= payload.count(":") else ":"
        entries = max(1, payload.count(sep) + 1)
        return f"{prefix}<library path: {entries} entries omitted>"

    def _compact_jvm_flags_line(self, prefix: str, flags_str: str, preserve_gc_flags: bool = False) -> str:
        # Split on JVM flag boundaries (NOT arbitrary spaces inside Windows paths like -Djava.library.path=C:\Program Files\...)
        tokens = [t.strip() for t in re.split(r"\s+(?=-(?:[XDJp]|-|javaagent:))", flags_str.strip()) if t.strip()]
        kept: list[str] = []
        omitted = 0
        changed = False
        for tok in tokens:
            if tok.startswith(("--add-opens", "--add-exports", "-p ", "--module-path")):
                omitted += 1
                continue
            if tok.startswith("-Xbootclasspath"):
                kept.append("-Xbootclasspath/<omitted>")
                changed = True
                continue
            if preserve_gc_flags and re.match(r"^-XX:(?:G1\w+|MaxGCPauseMillis|InitiatingHeapOccupancyPercent|[+-]UseG1GC)", tok):
                kept.append(tok)
                continue
            if BOILERPLATE_JVM_FLAG_RE.match(tok) or len(tok) > 140:
                omitted += 1
                continue
            kept.append(tok)
        if omitted == 0 and not changed:
            return f"{prefix}{flags_str}"
        summary = " ".join(kept)
        if omitted > 0:
            if summary:
                return f"{prefix}{summary} ...[已折叠 {omitted} 项常规 JVM 参数]"
            return f"{prefix}[已折叠 {omitted} 项常规 JVM 参数]"
        return f"{prefix}{summary}"

    def _compact_java_command_line(self, prefix: str, cmd_str: str) -> str:
        tokens = cmd_str.split()
        if len(tokens) <= 6:
            return f"{prefix}{cmd_str}"
        kept = [tokens[0]]
        i = 1
        while i < len(tokens):
            tok = tokens[i]
            if tok in ("--version", "--launchTarget", "--fml.forgeVersion", "--fml.mcVersion", "--fml.neoForgeVersion") and i + 1 < len(tokens):
                kept.extend([tok, tokens[i + 1]])
                i += 2
            else:
                i += 1
        omitted = max(0, len(tokens) - len(kept))
        if omitted > 0:
            return f"{prefix}{' '.join(kept)} ...[已折叠其余 {omitted} 项启动参数]"
        return f"{prefix}{cmd_str}"

    def _replace_stack_frame_brace(self, match: re.Match[str]) -> str:
        ws = match.group(1)
        inner = match.group(2)
        items = [part.strip() for part in inner.split(",") if part.strip()]
        if len(items) <= 2:
            return match.group(0)
        # Keep up to 4 pl:mixin:APP entries when frame has relatively few mixins (<=10), else compact to 2
        mixin_apps = [it for it in items if "pl:mixin:APP:" in it]
        if mixin_apps and len(mixin_apps) <= 6:
            head = items[:2]
            for ma in mixin_apps[:4]:
                if ma not in head:
                    head.append(ma)
            if len(head) >= len(items):
                return match.group(0)
            return f"{ws}{{{','.join(head)},...[提取器已折叠其余 {len(items) - len(head)} 项堆栈元数据]}}"
        head = items[:2]
        return f"{ws}{{{','.join(head)},...[提取器已折叠其余 {len(items) - len(head)} 项堆栈元数据]}}"

    def _replace_classpath_arg(self, match: re.Match[str]) -> str:
        prefix = match.group(1)
        payload = match.group(0)[len(prefix) :]
        sep = ";" if payload.count(";") >= payload.count(":") else ":"
        entries = max(1, payload.count(sep) + 1)
        return f"{prefix}<classpath: {entries} entries omitted>"

    def build_archive_file_map(self, files: Iterable[Path], root_dir: Path) -> dict[str, Path]:
        root = root_dir.resolve()
        mapped: dict[str, Path] = {}
        for path in files:
            try:
                resolved = path.resolve()
            except Exception:
                continue
            try:
                display = str(resolved.relative_to(root)).replace("\\", "/")
            except Exception:
                display = path.name
            if not display:
                display = path.name
            if display in mapped:
                suffix = 2
                new_name = f"{display} [{suffix}]"
                while new_name in mapped:
                    suffix += 1
                    new_name = f"{display} [{suffix}]"
                display = new_name
            mapped[display] = resolved
        return mapped

    async def pick_priority_file(
        self,
        files: Iterable[Path],
        read_text_with_fallback: Callable[..., Awaitable[str]] | None = None,
        deadline: float | None = None,
    ) -> Path | None:
        priority_groups = [
            ("hs_err",),
            ("crash",),
            ("latest", "游戏崩溃"),
            ("日志",),
            ("log",),
            ("debug",),
            ("fcl",),
            ("pcl",),
        ]
        files_list = list(files)
        lowered = [(path, path.name.lower()) for path in files_list]
        logger.info(f"[mc_log] 归档候选文件: {[path.name for path in files_list]}")
        for keys in priority_groups:
            hits = []
            for path, name in lowered:
                matched = [key for key in keys if key in name]
                if matched:
                    hits.append((path, max(matched, key=len)))
            if hits:
                ranked_hits = []
                fatal_trace_re = re.compile(
                    r"(?:Exception\s+in\s+thread\s+\"[^\"]+\"|Caused\s+by:\s*[A-Za-z0-9_.$]+(?:Exception|Error)|"
                    r"NoSuchElementException|NoClassDefFoundError|ClassNotFoundException|"
                    r"OutOfMemoryError|UnsatisfiedLinkError|A\s+fatal\s+error\s+has\s+been\s+detected|"
                    r"Unrecognized\s+VM\s+option|Could\s+not\s+create\s+the\s+Java\s+Virtual\s+Machine)",
                    re.I,
                )
                for hit_index, (path, key) in enumerate(hits):
                    char_count = -1
                    has_fatal_trace = 0
                    is_game_log_bonus = 0
                    if read_text_with_fallback is not None:
                        try:
                            text_loaded = await read_text_with_fallback(path, deadline=deadline)
                            char_count = len(text_loaded)
                            # In ("latest", "游戏崩溃") or ("log",) tiers, prefer a file containing a direct fatal JVM/Java error
                            if keys in {("latest", "游戏崩溃"), ("log",)} and len(hits) > 1:
                                has_fatal_trace = 1 if fatal_trace_re.search(text_loaded[-30000:]) else 0
                                if keys == ("log",) and has_fatal_trace and "minecraft" in path.name.lower():
                                    is_game_log_bonus = 1
                        except Exception as exc:
                            logger.warning(f"[mc_log] 归档候选文件读取失败: file={path.name}, error={exc}")
                    if char_count < 0:
                        try:
                            char_count = path.stat().st_size
                        except Exception:
                            char_count = 0
                    ranked_hits.append((path, key, char_count, hit_index, has_fatal_trace, is_game_log_bonus))
                path, key, char_count, _, _, _ = max(
                    ranked_hits,
                    key=lambda item: (item[5], item[4], item[2], len(item[1]), -item[3]),
                )
                logger.info(f"[mc_log] 归档优先命中: key={key}, file={path.name}, chars={char_count}")
                return path
        logger.debug(f"[mc_log] 归档内未找到优先关键词文件: {[path.name for path in files_list]}")
        return None

    def strategy_from_text_name(self, name_lower: str) -> str:
        if "hs_err" in name_lower or "crash" in name_lower:
            return "A"
        if C_NAME_RE.search(name_lower):
            return "C"
        if B_NAME_RE.search(name_lower):
            return "B"
        return "C"

    def looks_like_minecraft_run_log(self, head_lines: list[str]) -> bool:
        hits = 0
        for line in head_lines[:80]:
            if TIMESTAMP_LINE_RE.search(line) or LOG_EVENT_PREFIX_RE.search(line):
                hits += 1
            if MINECRAFT_RUN_HINT_RE.search(line):
                hits += 2
        return hits >= 6

    def strategy_from_name_and_peek(self, name_lower: str, content: str | None = None) -> str:
        strategy = self.strategy_from_text_name(name_lower)
        if strategy != "B" or "debug" in name_lower:
            return strategy
        if content and self.looks_like_minecraft_run_log(content.splitlines()[:80]):
            return "C"
        return strategy

    def extract_strategy_a_key_sections(self, content: str, kind: str) -> list[str]:
        lines = content.splitlines()
        patterns_hs_err = [
            ("fatal error", re.compile(r"fatal error|A fatal error has been detected", re.I)),
            ("problematic frame", re.compile(r"Problematic frame|siginfo", re.I)),
            ("java/native frames", re.compile(r"Java frames|Native frames", re.I)),
            ("vm arguments", re.compile(r"VM Arguments|Command Line", re.I)),
            ("system info", re.compile(r"OS:|CPU:|Memory:|Host:", re.I)),
        ]
        patterns_crash = [
            ("header/description", re.compile(r"Description:|---- Minecraft Crash Report ----", re.I)),
            ("stacktrace", re.compile(r"Stacktrace:|Exception Details:", re.I)),
            ("caused by chain", re.compile(r"Caused by(?:\s+\d+)?:", re.I)),
            ("affected context", re.compile(r"--\s*(?:Entity being ticked|Block entity being ticked|Affected screen|Affected level|Item being rendered)\s*--", re.I)),
            ("suspected mods", re.compile(r"Suspected Mods|Mod File|Mod List", re.I)),
            ("system details", re.compile(r"System Details|-- System Details --", re.I)),
        ]
        patterns = patterns_hs_err if kind == "hs_err" else patterns_crash
        sections = []
        for label, pattern in patterns:
            idx = (
                self.last_match_index(lines, pattern)
                if label == "caused by chain"
                else self.first_match_index(lines, pattern)
            )
            if idx is None:
                continue
            block = lines[idx : idx + MAX_SECTION_LINES]
            if not block:
                continue
            sections.append(f"[{label}]\n" + "\n".join(block))
        return sections

    def first_match_index(self, lines: list[str], pattern: re.Pattern) -> int | None:
        for index, line in enumerate(lines):
            if pattern.search(line):
                return index
        return None

    def last_match_index(self, lines: list[str], pattern: re.Pattern) -> int | None:
        for index in range(len(lines) - 1, -1, -1):
            if pattern.search(lines[index]):
                return index
        return None

    def normalize_log_line(self, line: str) -> str:
        raw = line or ""
        normalized = LOG_PREFIX_RE.sub("", raw)
        if normalized == raw:
            plain_match = PLAIN_LOG4J_LINE_RE.match(raw)
            if plain_match:
                normalized = plain_match.group(5) or ""
        return normalized.lstrip(": ").strip()

    def parse_log_line(self, line: str) -> ParsedLogLine:
        raw = line or ""
        prefix_slice = raw[:240]
        # Only inspect leading bracket tokens (before message body)
        prefix_match = LOG_PREFIX_RE.match(prefix_slice)
        prefix_text = prefix_match.group(0) if prefix_match else ""
        tokens = BRACKET_TOKEN_RE.findall(prefix_text)
        severity = None
        thread = None
        logger_name = None
        timestamp = None
        level_tokens: list[tuple[str, str]] = []
        fallback_logger = None
        saw_level_token = False
        is_stderr = False
        is_chat = False

        for token in tokens:
            token = token.strip()
            upper_tok = token.upper()
            if upper_tok == "STDERR" or upper_tok.endswith("/STDERR"):
                is_stderr = True
            if "CHAT" in upper_tok:
                is_chat = True

            ts_level_match = TS_AND_LEVEL_TOKEN_RE.match(token)
            if ts_level_match:
                timestamp = ts_level_match.group(1)
                saw_level_token = True
                severity = _normalize_severity(ts_level_match.group(2))
                continue

            if TIMESTAMP_LINE_RE.match(f"[{token}]"):
                timestamp = token
                continue

            level_match = LEVEL_TOKEN_RE.match(token)
            if level_match:
                saw_level_token = True
                level_tokens.append((level_match.group(1), _normalize_severity(level_match.group(2)) or ""))
                continue

            bare_level_match = BARE_LEVEL_TOKEN_RE.match(token)
            if bare_level_match and not saw_level_token:
                saw_level_token = True
                severity = _normalize_severity(bare_level_match.group(1))
                continue

            if saw_level_token and fallback_logger is None:
                fallback_logger = token

        if level_tokens:
            thread = level_tokens[0][0]
            severity = level_tokens[-1][1]
            if len(level_tokens) > 1:
                logger_name = level_tokens[-1][0]
            else:
                logger_name = fallback_logger
        elif fallback_logger is not None:
            logger_name = fallback_logger

        body = self.normalize_log_line(raw)
        if not saw_level_token:
            plain_match = PLAIN_LOG4J_LINE_RE.match(raw)
            if plain_match:
                timestamp = plain_match.group(1)
                thread = plain_match.group(2)
                severity = _normalize_severity(plain_match.group(3))
                logger_name = plain_match.group(4)
                body = (plain_match.group(5) or "").strip()

        if re.match(r"^(?:\[CHAT\]\s*)?<[^>]{1,32}>\s+", body, re.I):
            is_chat = True

        return ParsedLogLine(
            raw=raw,
            body=body,
            severity=severity,
            thread=thread,
            logger=logger_name,
            timestamp=timestamp,
            is_stderr=is_stderr,
            is_chat=is_chat,
        )

    def is_env_meta_line(self, line: str, normalized: str | None = None, parsed: ParsedLogLine | None = None) -> bool:
        parsed = parsed or self.parse_log_line(line)
        text = normalized if normalized is not None else parsed.body
        if not text or parsed.is_chat:
            return False
        if STACKTRACE_FRAME_RE.match(text):
            return False
        if parsed.severity in {"DEBUG", "TRACE"}:
            return False
        return bool(VERSION_LINE_RE.search(text) or VERSION_LINE_RE.search(parsed.raw))

    def is_strategy_c_key_line(self, line: str, normalized: str | None = None) -> bool:
        return self.strategy_c_line_score(line, normalized) > 0

    def strategy_c_line_score(
        self,
        line: str,
        normalized: str | None = None,
        parsed: ParsedLogLine | None = None,
    ) -> int:
        parsed = parsed or self.parse_log_line(line)
        text = normalized if normalized is not None else parsed.body
        if not text:
            return 0

        if parsed.is_chat:
            return 0

        # Fast-path skip for routine mod-discovery / mod-list / debug lines
        if parsed.severity in {"DEBUG", "TRACE"} and not parsed.is_stderr:
            if not re.search(
                r"(?:OutOfMemoryError|StackOverflowError|EXCEPTION_ACCESS_VIOLATION|\bSIGSEGV\b|"
                r"Mismatched\s+mod\s+channel\s+list|Incomplete\s+set\s+of\s+tags\s+received|"
                r"\bREJECTED\b|A\s+fatal\s+error\s+has\s+been\s+detected)",
                text,
                re.I,
            ):
                return 0
        if parsed.severity in {"INFO", "DEBUG", "TRACE", None} and not parsed.is_stderr:
            if ROUTINE_FABRIC_MOD_BULLET_RE.match(parsed.raw) or ROUTINE_MOD_DISCOVERY_RE.search(text):
                return 0

        score = 0
        if parsed.severity == "WARN":
            score += 1
        elif parsed.severity == "ERROR":
            score += 3
        elif parsed.severity == "FATAL":
            score += 5
        elif parsed.is_stderr:
            score += 2

        if self.is_env_meta_line(parsed.raw, text, parsed):
            score += 1

        lower_text = text.lower()
        is_benign_warn = False
        is_optional_mixin_probe = False
        is_soft_update = False
        is_ticking_keep_up = False

        if parsed.severity in {"WARN", "ERROR"} or _has_diagnostic_fast_token(lower_text):
            is_benign_warn = bool(BENIGN_WARN_NOISE_RE.search(text))
            is_optional_mixin_probe = (
                parsed.severity == "WARN" and bool(OPTIONAL_MIXIN_PROBE_RE.search(text))
            )
            is_soft_update = bool(SOFT_UPDATE_NET_RE.search(text)) or is_optional_mixin_probe
            is_ticking_keep_up = bool(TICKING_KEEP_UP_RE.search(text))

            # Suppress known 100%-harmless Mojang/ModLoader/ResourcePack spam (even if logged as ERROR or contains 'Exception')
            if is_benign_warn and not is_ticking_keep_up and not SHADER_FAILURE_RE.search(text):
                return 0
            if is_soft_update and parsed.severity not in {"FATAL"}:
                return 1

        if not _has_diagnostic_fast_token(lower_text):
            if parsed.severity in {"DEBUG", "TRACE"} and score < STRATEGY_C_STRONG_SCORE:
                return 0
            return score

        if MOD_INFO_LINE_RE.search(text) and not ROUTINE_MOD_DISCOVERY_RE.search(text):
            score += 1
        if CRASH_SAVED_RE.search(text):
            score += 5
        if FAILED_STACKTRACE_RE.search(text) and not is_soft_update:
            score += 2
        if (FATAL_EXCEPTION_RE.search(text) or parsed.severity == "FATAL") and not is_soft_update:
            score += 4
        if NATIVE_CRASH_RE.search(text) or (parsed.raw.lstrip().startswith("#") and NATIVE_CRASH_RE.search(parsed.raw)):
            score += 7
        if DEPENDENCY_HEADER_RE.search(text) or DEPENDENCY_DETAIL_RE.search(text) or DEPENDENCY_LINE_RE.search(text):
            score += 5
        if CLASSLOAD_LINE_RE.search(text) or MC_DIAGNOSTIC_LINE_RE.search(text):
            score += 5
        if CONFIG_WORLD_NET_FAILURE_RE.search(text):
            score += 5
        if POSITION_INDEPENDENT_EVIDENCE_RE.search(text):
            score += 1 if JAVA_BASE_FRAME_RE.search(text) else 9
        if DATAPACK_FAILURE_RE.search(text) or SHADER_FAILURE_RE.search(text):
            score += 5
        if OOM_RE.search(text):
            score += 8
        if WATCHDOG_RE.search(text):
            score += 8
        if is_ticking_keep_up:
            score += 6
        if ORDERED_STOP_RE.search(text):
            score += 4

        if parsed.severity in {"DEBUG", "TRACE"} and score < STRATEGY_C_STRONG_SCORE:
            return 0
        if is_soft_update and parsed.severity not in {"FATAL"}:
            return min(score, 1)
        return score

    def is_strategy_c_noise_line(
        self,
        line: str,
        normalized: str | None = None,
        parsed: ParsedLogLine | None = None,
    ) -> bool:
        parsed = parsed or self.parse_log_line(line)
        text = normalized if normalized is not None else parsed.body
        if not text:
            return True
        if parsed.is_chat:
            return True
        if parsed.severity in {"DEBUG", "TRACE"}:
            return True
        if ROUTINE_FABRIC_MOD_BULLET_RE.match(parsed.raw) and not DEPENDENCY_DETAIL_RE.search(text):
            return True
        if BENIGN_WARN_NOISE_RE.search(text) and not TICKING_KEEP_UP_RE.search(text):
            return True
        return any(pattern.search(text) for pattern in NOISE_LINE_PATTERNS)

    def build_strategy_c_records(self, lines: list[str]) -> list[StrategyCLineRecord]:
        records: list[StrategyCLineRecord] = []
        for index, line in enumerate(lines):
            parsed = self.parse_log_line(line)
            normalized = parsed.body
            score = self.strategy_c_line_score(line, normalized, parsed)
            is_env_meta = self.is_env_meta_line(line, normalized, parsed)
            lower_norm = normalized.lower()
            should_check_benign = (
                parsed.severity in {"WARN", "ERROR"}
                or score > 0
                or "keep up" in lower_norm
                or "reference map" in lower_norm
                or "ambiguity" in lower_norm
                or "disabling config" in lower_norm
                or "recommends" in lower_norm
                or "data fixer" in lower_norm
                or "blockstate" in lower_norm
                or "matchblocks" in lower_norm
                or "tintblock" in lower_norm
                or "tintindex" in lower_norm
                or "miplevel" in lower_norm
                or "mip level" in lower_norm
                or "embeddium" in lower_norm
                or "pack metadata" in lower_norm
                or "jna" in lower_norm
                or "setaccessible" in lower_norm
                or "platformdependent0" in lower_norm
                or "sodium" in lower_norm
                or "headless" in lower_norm
                or "deserializing" in lower_norm
                or "overwrite" in lower_norm
            )
            is_benign_warn = (
                should_check_benign
                and bool(BENIGN_WARN_NOISE_RE.search(normalized))
                and not bool(TICKING_KEEP_UP_RE.search(normalized))
            )
            is_optional_probe = (
                parsed.severity == "WARN"
                and "error loading class:" in lower_norm
                and bool(OPTIONAL_MIXIN_PROBE_RE.search(normalized))
            )
            is_soft_update = is_optional_probe or (
                (
                    parsed.severity in {"WARN", "ERROR"}
                    or score > 0
                    or "update" in lower_norm
                    or "bstats" in lower_norm
                    or "telemetry" in lower_norm
                    or "fetch" in lower_norm
                    or "realms" in lower_norm
                    or "profile key" in lower_norm
                    or "incompatibilities" in lower_norm
                    or "version check" in lower_norm
                    or "found status:" in lower_norm
                    or "httpexception" in lower_norm
                    or "response code: 404" in lower_norm
                    or "outdated" in lower_norm
                )
                and bool(SOFT_UPDATE_NET_RE.search(normalized))
            )
            is_noise = self.is_strategy_c_noise_line(line, normalized, parsed)
            records.append(
                StrategyCLineRecord(
                    index=index,
                    raw=line,
                    parsed=parsed,
                    normalized=normalized,
                    score=score,
                    is_noise=is_noise,
                    is_env_meta=is_env_meta,
                    is_benign_warn=is_benign_warn,
                    is_soft_update=is_soft_update,
                )
            )

        # Propagate DEBUG / benign-warning suppression down immediately attached unprefixed stacktraces
        # (e.g. Netty [DEBUG] UnsupportedOperationException, ModelManager JsonParseException, JNA temp dir IOException)
        # while NEVER suppressing critical JVM/fatal errors (OOM, StackOverflow, VerifyError, UnsupportedClassVersionError).
        critical_override_re = re.compile(
            r"(?:OutOfMemoryError|StackOverflowError|VerifyError|UnsupportedClassVersionError|"
            r"EXCEPTION_ACCESS_VIOLATION|\bSIGSEGV\b|A\s+fatal\s+error\s+has\s+been\s+detected|"
            r"Unsupported\s+class\s+file\s+major\s+version|Class\s+file\s+major\s+version\s+\d+\s+is\s+not\s+supported)",
            re.I,
        )
        in_suppressed_trace = False
        for i, rec in enumerate(records):
            has_prefix = bool(LOG_EVENT_PREFIX_RE.search(rec.raw) or TIMESTAMP_LINE_RE.search(rec.raw))
            if has_prefix:
                in_suppressed_trace = (
                    (rec.parsed.severity in {"DEBUG", "TRACE"} and rec.score == 0)
                    or rec.is_benign_warn
                )
                continue
            if not rec.normalized:
                in_suppressed_trace = False
                continue
            if rec.is_benign_warn:
                in_suppressed_trace = True
                continue
            if in_suppressed_trace:
                if critical_override_re.search(rec.normalized):
                    in_suppressed_trace = False
                    continue
                if STACKTRACE_FRAME_RE.match(rec.normalized) or CAUSE_LINE_RE.match(rec.normalized) or FATAL_EXCEPTION_RE.search(rec.normalized):
                    records[i] = StrategyCLineRecord(
                        index=rec.index,
                        raw=rec.raw,
                        parsed=rec.parsed,
                        normalized=rec.normalized,
                        score=0,
                        is_noise=True,
                        is_env_meta=False,
                        is_benign_warn=True,
                        is_soft_update=rec.is_soft_update,
                    )
                else:
                    in_suppressed_trace = False
        return records

    def has_strategy_c_failure_context(
        self,
        lines: list[str],
        index: int,
        radius: int = 5,
        records: list[StrategyCLineRecord] | None = None,
    ) -> bool:
        size = len(records) if records is not None else len(lines)
        lo = max(0, index - radius)
        hi = min(size, index + radius + 1)
        for offset in range(lo, hi):
            body = records[offset].normalized if records is not None else self.normalize_log_line(lines[offset])
            if SHADER_FAILURE_RE.search(body) or DATAPACK_FAILURE_RE.search(body):
                return True
        return False

    def is_stacktrace_continuation_line(
        self,
        line: str,
        normalized: str | None = None,
        allow_bare_frame: bool = False,
    ) -> bool:
        text = normalized if normalized is not None else self.normalize_log_line(line)
        if not text:
            return False
        if STACKTRACE_FRAME_RE.match(text):
            return True
        if allow_bare_frame and BARE_STACK_FRAME_RE.match(text):
            return True
        return bool(
            STACKTRACE_CONT_RE.search(text)
            or CLASSLOAD_LINE_RE.search(text)
            or DEPENDENCY_DETAIL_RE.search(text)
            or DATAPACK_FAILURE_RE.search(text)
            or SHADER_FAILURE_RE.search(text)
            or CRASH_SAVED_RE.search(text)
        )

    def is_strategy_c_block_seed(self, line: str, normalized: str | None = None) -> bool:
        text = normalized if normalized is not None else self.normalize_log_line(line)
        if not text:
            return False
        return bool(
            STACKTRACE_SEED_RE.search(text)
            or DEPENDENCY_HEADER_RE.search(text)
            or MC_DIAGNOSTIC_LINE_RE.search(text)
            or CONFIG_WORLD_NET_FAILURE_RE.search(text)
            or NATIVE_CRASH_RE.search(text)
            or WATCHDOG_RE.search(text)
            or OOM_RE.search(text)
            or TICKING_KEEP_UP_RE.search(text)
            or DATAPACK_FAILURE_RE.search(text)
            or SHADER_FAILURE_RE.search(text)
            or POSITION_INDEPENDENT_EVIDENCE_RE.search(text)
        )

    def _infer_block_seed_kind(self, record: StrategyCLineRecord) -> str | None:
        text = record.normalized
        if not text or record.parsed.is_chat:
            return None
        if record.is_soft_update and record.parsed.severity != "FATAL":
            return "soft_warn"
        if record.is_benign_warn and record.score < STRATEGY_C_STRONG_SCORE:
            return None
        # O(1) fast-path: lines with score <= 1 that aren't native '#' lines cannot be block seeds
        if record.score <= 1 and not record.raw.lstrip().startswith("#"):
            return None
        if NATIVE_CRASH_RE.search(text) or (
            record.raw.lstrip().startswith("#") and NATIVE_CRASH_RE.search(record.raw)
        ):
            return "native_crash"
        if re.search(r"----\s*Minecraft\s+Crash\s+Report\s*----", text, re.I):
            return "embedded_crash"
        if WATCHDOG_RE.search(text):
            return "watchdog"
        if DEPENDENCY_HEADER_RE.search(text):
            return "dependency"
        if re.search(
            r"Loading\s+errors\s+encountered|Mod\s+loading\s+error\s+has\s+occurred|"
            r"Mod\s+loading\s+issue\s+for|ModLoadingException|ModFileLoadingException|"
            r"EarlyLoadingException|Failed\s+to\s+create\s+mod\s+instance|"
            r"invalid\s+dist|has\s+failed\s+to\s+load\s+correctly",
            text,
            re.I,
        ):
            return "mod_issue"
        if self.is_strategy_c_block_seed(record.raw, text):
            return "stacktrace"
        if record.parsed.severity in {"ERROR", "FATAL"} or (
            record.parsed.is_stderr and record.score >= 2
        ):
            return "error"
        return None

    def _next_non_blank_index(self, records: list[StrategyCLineRecord], start: int, max_skip: int = 2) -> int | None:
        for offset in range(start, min(len(records), start + max_skip + 1)):
            if records[offset].normalized:
                return offset
        return None

    def _collect_typed_block(
        self,
        records: list[StrategyCLineRecord],
        start_index: int,
        kind: str,
    ) -> tuple[list[int], set[int]]:
        n = len(records)
        core: set[int] = {start_index}
        seed = records[start_index]

        # Targeted backward lookback for native crash '#' header or immediate trigger line
        if kind == "native_crash":
            back = start_index - 1
            while back >= max(0, start_index - 6):
                raw_strip = records[back].raw.strip()
                if raw_strip.startswith("#") or NATIVE_CRASH_RE.search(records[back].raw):
                    core.add(back)
                    back -= 1
                else:
                    break
        elif kind in {"mod_issue", "dependency", "stacktrace", "watchdog", "embedded_crash"}:
            # Pull up to 3 immediately preceding non-blank trigger/context lines (including registry/element headers)
            added_back = 0
            blanks_skipped = 0
            for back in range(start_index - 1, max(-1, start_index - 8), -1):
                rec = records[back]
                if not rec.normalized:
                    blanks_skipped += 1
                    if blanks_skipped > 2:
                        break
                    continue
                if rec.parsed.is_chat:
                    break
                is_reg_hdr = bool(re.match(r"^>+\s*Errors?\s+in\s+(?:registry|element)\b", rec.normalized, re.I))
                is_reload_ctx = bool(RESOURCE_RELOAD_NOISE_RE.search(rec.normalized)) and (
                    bool(SHADER_FAILURE_RE.search(seed.normalized))
                    or bool(DATAPACK_FAILURE_RE.search(seed.normalized))
                )
                is_trigger = (
                    is_reg_hdr
                    or rec.parsed.severity in {"ERROR", "FATAL"}
                    or rec.is_env_meta
                    or is_reload_ctx
                    or bool(MOD_INFO_LINE_RE.search(rec.normalized))
                    or bool(DEPENDENCY_HEADER_RE.search(rec.normalized))
                    or bool(MC_DIAGNOSTIC_LINE_RE.search(rec.normalized))
                    or bool(SHADER_FAILURE_RE.search(rec.normalized))
                    or bool(DATAPACK_FAILURE_RE.search(rec.normalized))
                )
                if is_trigger and (not rec.is_noise or is_reload_ctx or rec.is_env_meta or is_reg_hdr):
                    core.add(back)
                    added_back += 1
                    if added_back >= 3:
                        break
                else:
                    break

        # Forward extension
        idx = start_index + 1
        msg_cont_lines = 0
        saw_frame = STACKTRACE_FRAME_RE.match(seed.normalized) is not None
        in_embedded_mod_list = False
        embedded_mod_lines = 0
        seed_is_stderr = seed.parsed.is_stderr
        seed_is_shader_or_dp = bool(
            SHADER_FAILURE_RE.search(seed.normalized) or DATAPACK_FAILURE_RE.search(seed.normalized)
        )

        while idx < n:
            rec = records[idx]
            norm = rec.normalized
            raw_strip = rec.raw.strip()
            has_event_prefix = bool(LOG_EVENT_PREFIX_RE.search(rec.raw) or TIMESTAMP_LINE_RE.search(rec.raw))

            if kind == "native_crash":
                if not norm:
                    nxt = self._next_non_blank_index(records, idx + 1, max_skip=2)
                    if nxt is not None and (
                        records[nxt].raw.strip().startswith("#")
                        or NATIVE_CRASH_RE.search(records[nxt].raw)
                        or re.match(r"^(?:Java|Native)\s+frames:", records[nxt].normalized, re.I)
                    ):
                        idx += 1
                        continue
                    break
                if (
                    raw_strip.startswith("#")
                    or NATIVE_CRASH_RE.search(rec.raw)
                    or STACKTRACE_FRAME_RE.match(norm)
                    or re.match(r"^(?:Java|Native)\s+frames:|Current\s+thread|siginfo:", norm, re.I)
                    or CRASH_SAVED_RE.search(norm)
                ):
                    core.add(idx)
                    idx += 1
                    continue
                break

            if kind == "watchdog":
                if IDLE_THREAD_HEADER_RE.match(norm):
                    break
                if not norm:
                    nxt = self._next_non_blank_index(records, idx + 1, max_skip=1)
                    if nxt is not None and (
                        re.match(r"^(?:Current\s+Thread:|Stack:|PID:|Server\s+thread\s+dump)", records[nxt].normalized, re.I)
                        and not IDLE_THREAD_HEADER_RE.match(records[nxt].normalized)
                    ):
                        idx += 1
                        continue
                    break
                if (
                    WATCHDOG_RE.search(norm)
                    or self.is_stacktrace_continuation_line(rec.raw, norm, allow_bare_frame=True)
                    or (rec.parsed.severity in {"ERROR", "FATAL"} and re.match(r"^(?:Current\s+Thread|PID|Stack|Locked|Waiting|---|\S+\([^)]*\))", norm, re.I))
                ):
                    core.add(idx)
                    idx += 1
                    continue
                break

            if kind == "embedded_crash":
                if not norm:
                    nxt = self._next_non_blank_index(records, idx + 1, max_skip=2)
                    if nxt is not None and (
                        CRASH_SECTION_HEADER_RE.match(records[nxt].normalized)
                        or self.is_stacktrace_continuation_line(records[nxt].raw, records[nxt].normalized)
                        or CRASH_SAVED_RE.search(records[nxt].normalized)
                    ):
                        in_embedded_mod_list = False
                        idx += 1
                        continue
                    break
                if has_event_prefix and not CRASH_SAVED_RE.search(norm) and rec.parsed.severity not in {"ERROR", "FATAL"}:
                    break
                if CRASH_MOD_LIST_START_RE.match(norm):
                    in_embedded_mod_list = True
                    embedded_mod_lines = 0
                    idx += 1
                    continue
                if in_embedded_mod_list:
                    if CRASH_SECTION_HEADER_RE.match(norm) or CRASH_SAVED_RE.search(norm):
                        in_embedded_mod_list = False
                    else:
                        embedded_mod_lines += 1
                        if embedded_mod_lines > 400:
                            break
                        idx += 1
                        continue
                if (
                    CRASH_SECTION_HEADER_RE.match(norm)
                    or self.is_stacktrace_continuation_line(rec.raw, norm)
                    or CRASH_SAVED_RE.search(norm)
                    or rec.raw.startswith(("\t", "  "))
                    or re.match(r"^[A-Za-z][A-Za-z0-9 '._/-]{1,32}:\s+", norm)
                ):
                    core.add(idx)
                    idx += 1
                    continue
                break

            if kind == "dependency":
                if not norm:
                    nxt = self._next_non_blank_index(records, idx + 1, max_skip=2)
                    if nxt is not None and (
                        DEPENDENCY_HEADER_RE.search(records[nxt].normalized)
                        or DEPENDENCY_DETAIL_RE.search(records[nxt].normalized)
                        or self.is_stacktrace_continuation_line(records[nxt].raw, records[nxt].normalized)
                    ):
                        idx += 1
                        continue
                    break
                if has_event_prefix and rec.parsed.severity not in {"ERROR", "FATAL"} and not (
                    DEPENDENCY_HEADER_RE.search(norm)
                    or DEPENDENCY_DETAIL_RE.search(norm)
                    or self.is_stacktrace_continuation_line(rec.raw, norm)
                ):
                    break
                if (
                    DEPENDENCY_HEADER_RE.search(norm)
                    or DEPENDENCY_DETAIL_RE.search(norm)
                    or re.match(r"^\s*-\s+", norm)
                    or self.is_stacktrace_continuation_line(rec.raw, norm)
                ):
                    core.add(idx)
                    idx += 1
                    continue
                break

            if kind == "mod_issue":
                if not norm:
                    nxt = self._next_non_blank_index(records, idx + 1, max_skip=2)
                    if nxt is not None and (
                        re.search(
                            r"--\s*Mod\s+loading\s+issue|Details:|Mod\s+(?:file|version|ID):|"
                            r"Failure\s+message:|Exception\s+message:|Caused\s+by",
                            records[nxt].normalized,
                            re.I,
                        )
                        or self.is_stacktrace_continuation_line(records[nxt].raw, records[nxt].normalized)
                    ):
                        idx += 1
                        continue
                    break
                if has_event_prefix and not (
                    self.is_stacktrace_continuation_line(rec.raw, norm)
                    or MC_DIAGNOSTIC_LINE_RE.search(norm)
                    or CRASH_SAVED_RE.search(norm)
                ):
                    break
                if (
                    self.is_stacktrace_continuation_line(rec.raw, norm)
                    or MC_DIAGNOSTIC_LINE_RE.search(norm)
                    or CLASSLOAD_LINE_RE.search(norm)
                    or CRASH_SAVED_RE.search(norm)
                    or (not has_event_prefix and rec.raw.startswith(("\t", "  ")))
                ):
                    core.add(idx)
                    idx += 1
                    continue
                break

            # Default: stacktrace / error / soft_warn
            if not norm:
                nxt = self._next_non_blank_index(records, idx + 1, max_skip=2)
                if nxt is not None and (
                    re.search(r"----\s*Minecraft\s+Crash\s+Report\s*----", records[nxt].normalized, re.I)
                    or CAUSE_LINE_RE.match(records[nxt].normalized)
                    or re.match(r"^Suppressed:", records[nxt].normalized, re.I)
                    or re.match(r"^(?:Failure\s+details:|More\s+details:|>+\s*Errors?\s+in\s+(?:registry|element)\b)", records[nxt].normalized, re.I)
                ):
                    if re.search(r"----\s*Minecraft\s+Crash\s+Report\s*----", records[nxt].normalized, re.I):
                        kind = "embedded_crash"
                    idx += 1
                    continue
                break

            if STACKTRACE_FRAME_RE.match(norm):
                saw_frame = True
                core.add(idx)
                idx += 1
                continue

            # Never let a soft_warn swallow a new ERROR/FATAL event or any strong diagnostic/native_crash line
            if kind == "soft_warn" and (
                rec.score >= STRATEGY_C_STRONG_SCORE
                or (has_event_prefix and rec.parsed.severity in {"ERROR", "FATAL"})
            ):
                break

            # Once stack frames have been seen, a brand-new timestamped log event starts a new block
            # unless it is explicitly a Caused by / Suppressed / Crash-saved continuation
            if (
                has_event_prefix
                and saw_frame
                and not CAUSE_LINE_RE.match(norm)
                and not re.match(r"^Suppressed:", norm, re.I)
                and not CRASH_SAVED_RE.search(norm)
            ):
                break

            if self.is_stacktrace_continuation_line(rec.raw, norm):
                if has_event_prefix and rec.parsed.severity in {"ERROR", "FATAL"} and kind == "soft_warn":
                    break
                if re.search(r"----\s*Minecraft\s+Crash\s+Report\s*----", norm, re.I):
                    kind = "embedded_crash"
                if CAUSE_LINE_RE.match(norm) or re.match(r"^Suppressed:", norm, re.I):
                    saw_frame = False
                    msg_cont_lines = 0
                core.add(idx)
                idx += 1
                continue

            if seed_is_stderr and rec.parsed.is_stderr and (
                STACKTRACE_FRAME_RE.match(norm)
                or CAUSE_LINE_RE.match(norm)
                or FATAL_EXCEPTION_RE.search(norm)
                or rec.raw.endswith(")")
            ):
                core.add(idx)
                idx += 1
                continue

            # Immediately chained same-failure ERROR lines (e.g. shader/datapack/port-bind),
            # never gluing separate repetitive RecipeManager parse errors into one giant undeduplicatable block
            if has_event_prefix and rec.parsed.severity in {"ERROR", "FATAL"}:
                is_recipe_parse_err = bool(
                    re.match(r"^(?:Parsing\s+error\s+loading\s+recipe|Failed\s+to\s+parse\s+recipe)\b", norm, re.I)
                )
                if not is_recipe_parse_err and (
                    CRASH_SAVED_RE.search(norm)
                    or (seed_is_shader_or_dp and (SHADER_FAILURE_RE.search(norm) or DATAPACK_FAILURE_RE.search(norm)))
                    or (CONFIG_WORLD_NET_FAILURE_RE.search(seed.normalized) and FATAL_EXCEPTION_RE.search(norm))
                ):
                    core.add(idx)
                    idx += 1
                    continue
                break

            if has_event_prefix:
                break

            # Multi-line exception message continuation (unprefixed indented/detail lines before frames)
            if not saw_frame and msg_cont_lines < 10 and not rec.is_noise and not rec.parsed.is_chat:
                core.add(idx)
                msg_cont_lines += 1
                idx += 1
                continue

            break

        sorted_indexes = sorted(core)
        compacted_indexes = self._compact_block_frame_indexes(records, sorted_indexes)
        return compacted_indexes, core

    def _compact_block_frame_indexes(
        self,
        records: list[StrategyCLineRecord],
        indexes: list[int],
    ) -> list[int]:
        if len(indexes) <= 6:
            return indexes
        result: list[int] = []
        frame_run: list[int] = []

        def flush_run() -> None:
            nonlocal frame_run
            if not frame_run:
                return
            # 1. Detect tight StackOverflowError recursion cycles (e.g. A->B->A->B repeating 100+ times)
            if len(frame_run) > 16:
                norm_frames = [self.normalize_line_for_body_fold(records[i].normalized) for i in frame_run]
                unique_ratio = len(set(norm_frames)) / len(norm_frames)
                if unique_ratio <= 0.35:
                    keep_rec: list[int] = []
                    seen_counts: dict[str, int] = {}
                    for pos, rec_idx in enumerate(frame_run):
                        key = norm_frames[pos]
                        seen_counts[key] = seen_counts.get(key, 0) + 1
                        if seen_counts[key] <= 2 or pos >= len(frame_run) - 3:
                            keep_rec.append(rec_idx)
                    result.extend(keep_rec)
                    frame_run = []
                    return

            # 2. Collapse contiguous runs of >=4 pure plumbing/reflection/Mixin-internal/ModLauncher frames
            #    while ALWAYS keeping the top 2 frames of every stacktrace and ALL mod/game frames!
            if len(frame_run) >= 6:
                compacted_run: list[int] = []
                i = 0
                n = len(frame_run)
                while i < n:
                    if i < 2 or not self._is_plumbing_frame(records[frame_run[i]].raw):
                        compacted_run.append(frame_run[i])
                        i += 1
                        continue
                    j = i
                    while j < n and self._is_plumbing_frame(records[frame_run[j]].raw):
                        j += 1
                    run_len = j - i
                    if run_len >= 4:
                        compacted_run.append(frame_run[i])
                        compacted_run.append(frame_run[j - 1])
                    else:
                        compacted_run.extend(frame_run[i:j])
                    i = j
                frame_run = compacted_run

            if len(frame_run) <= STRATEGY_C_MAX_BLOCK_FRAMES_HEAD + STRATEGY_C_MAX_BLOCK_FRAMES_TAIL + 6:
                result.extend(frame_run)
                frame_run = []
                return
            keep: set[int] = set(range(0, STRATEGY_C_MAX_BLOCK_FRAMES_HEAD))
            keep.update(range(max(0, len(frame_run) - STRATEGY_C_MAX_BLOCK_FRAMES_TAIL), len(frame_run)))
            mod_kept = 0
            seen_keys: set[str] = set()
            for pos, rec_idx in enumerate(frame_run):
                if pos in keep:
                    continue
                norm = records[rec_idx].normalized
                if not FRAMEWORK_FRAME_PREFIX_RE.match(norm):
                    key = self.normalize_line_for_body_fold(norm)
                    if key not in seen_keys and mod_kept < STRATEGY_C_MAX_MOD_FRAMES_PER_SECTION:
                        keep.add(pos)
                        seen_keys.add(key)
                        mod_kept += 1
            for pos in sorted(keep):
                result.append(frame_run[pos])
            frame_run = []

        for rec_idx in indexes:
            if STACKTRACE_FRAME_RE.match(records[rec_idx].normalized):
                frame_run.append(rec_idx)
            else:
                flush_run()
                result.append(rec_idx)
        flush_run()
        return result

    def _compute_block_tier_and_priority(
        self,
        records: list[StrategyCLineRecord],
        kind: str,
        indexes: list[int],
    ) -> tuple[int, int]:
        if kind == "soft_warn":
            return 3, 2

        max_score = 0
        has_fatal = False
        has_critical_signal = False
        has_position_independent = False
        for idx in indexes:
            rec = records[idx]
            if rec.score > max_score:
                max_score = rec.score
            if rec.parsed.severity == "FATAL":
                has_fatal = True
            raw_or_body = f"{rec.raw}\n{rec.normalized}"
            if self.is_position_independent_evidence_record(rec):
                has_position_independent = True
            if (
                NATIVE_CRASH_RE.search(raw_or_body)
                or OOM_RE.search(raw_or_body)
                or WATCHDOG_RE.search(raw_or_body)
                or DEPENDENCY_HEADER_RE.search(rec.normalized)
                or CLASSLOAD_LINE_RE.search(rec.normalized)
                or MC_DIAGNOSTIC_LINE_RE.search(rec.normalized)
                or CONFIG_WORLD_NET_FAILURE_RE.search(rec.normalized)
                or SHADER_FAILURE_RE.search(rec.normalized)
                or DATAPACK_FAILURE_RE.search(rec.normalized)
                or CRASH_SAVED_RE.search(rec.normalized)
                or TICKING_KEEP_UP_RE.search(raw_or_body)
                or FATAL_EXCEPTION_RE.search(raw_or_body)
            ):
                has_critical_signal = True

        kind_bonus = {
            "native_crash": 30,
            "embedded_crash": 28,
            "watchdog": 26,
            "dependency": 26,
            "mod_issue": 26,
            "stacktrace": 18,
            "error": 10,
        }.get(kind, 5)

        priority = max_score + kind_bonus
        if has_fatal:
            priority += 12
        if has_position_independent:
            priority += 15
        if kind in {"native_crash", "embedded_crash", "watchdog", "dependency", "mod_issue"} or has_critical_signal:
            tier = 1
        elif has_fatal or max_score >= 3:
            tier = 2
        else:
            tier = 3
        return tier, priority

    def normalize_line_for_spam_cluster(self, text: str) -> str:
        clustered = FOLD_QUOTED_SINGLE_RE.sub("'<str>'", text or "")
        clustered = FOLD_QUOTED_DOUBLE_RE.sub('"<str>"', clustered)
        clustered = FOLD_NAMESPACE_ID_RE.sub("<ns:id>", clustered)
        if re.match(r"^(?:Parsing\s+error\s+loading\s+recipe|Failed\s+to\s+parse\s+recipe)\b", clustered, re.I):
            clustered = re.sub(
                r"^(Parsing\s+error\s+loading\s+recipe|Failed\s+to\s+parse\s+recipe).*$",
                r"\1 <recipe>",
                clustered,
                flags=re.I,
            )
        return self.normalize_line_for_body_fold(clustered)

    def _compute_block_fingerprint(self, records: list[StrategyCLineRecord], indexes: list[int]) -> str:
        # For stacktrace blocks, fingerprint by seed + exception headers + deepest Caused by + top 3 frames
        # so identical crashes with different trailing frame depths (e.g. `... 36 more` vs `... 44 more`) fold cleanly
        if len(indexes) >= 6:
            sig_lines: list[str] = []
            frame_count = 0
            last_caused_by = ""
            for idx in indexes:
                norm = records[idx].normalized
                if not norm:
                    continue
                if CAUSE_LINE_RE.match(norm):
                    last_caused_by = norm
                    continue
                if STACKTRACE_FRAME_RE.match(norm):
                    if frame_count < 3:
                        sig_lines.append(self._normalize_stack_frame_sig(records[idx].raw))
                        frame_count += 1
                    continue
                if len(sig_lines) < 5:
                    # Preserve distinct asset/config filename or registry key (e.g. crimson_roots.png, cat_variant vs cow_variant)
                    # on the seed or registry-header line so different broken assets/registries are not collapsed into one duplicate.
                    if (
                        not sig_lines
                        or re.match(r"^>+\s*Errors?\s+in\s+(?:registry|element)\b", norm, re.I)
                    ) and re.search(
                        r"\.(?:png|mcmeta|json|toml|ogg|cfg|properties)\b|ResourceKey\[|RegistryKey\[|_variant\b|^>+\s*Errors?\s+in\s+(?:registry|element)\b",
                        norm,
                        re.I,
                    ):
                        folded = self.normalize_line_for_body_fold(norm)
                    else:
                        folded = self.normalize_line_for_spam_cluster(norm)
                        folded = FOLD_IDENT_DIGITS_RE.sub(r"\1<n>", folded)
                    if folded:
                        sig_lines.append(folded[:140])
            if last_caused_by:
                folded_c = self.normalize_line_for_spam_cluster(last_caused_by)
                sig_lines.append(FOLD_IDENT_DIGITS_RE.sub(r"\1<n>", folded_c)[:120])
            if sig_lines:
                return "\n".join(sig_lines)

        parts: list[str] = []
        for idx in indexes[:12]:
            norm_s = records[idx].normalized
            if re.match(r"^>+\s*Errors?\s+in\s+(?:registry|element)\b", norm_s, re.I):
                folded = self.normalize_line_for_body_fold(norm_s)
            else:
                folded = self.normalize_line_for_spam_cluster(norm_s)
                folded = FOLD_IDENT_DIGITS_RE.sub(r"\1<n>", folded)
            if folded:
                parts.append(folded[:120])
        return "\n".join(parts)

    def collect_incident_blocks_from_records(
        self,
        records: list[StrategyCLineRecord],
    ) -> list[IncidentBlock]:
        blocks: list[IncidentBlock] = []
        covered: set[int] = set()
        n = len(records)
        i = 0
        while i < n:
            if i in covered:
                i += 1
                continue
            kind = self._infer_block_seed_kind(records[i])
            if kind is None:
                i += 1
                continue
            indexes, core = self._collect_typed_block(records, i, kind)
            if not indexes:
                i += 1
                continue
            # Merge with previous block if overlapping (never merge real errors into soft_warn)
            tier, priority = self._compute_block_tier_and_priority(records, kind, indexes)
            if blocks and indexes[0] <= blocks[-1].end and not (
                blocks[-1].kind == "soft_warn" and tier < blocks[-1].tier
            ):
                prev = blocks[-1]
                merged_indexes = sorted(set(prev.indexes) | set(indexes))
                merged_core = prev.core_indexes | core
                merged_kind = prev.kind if prev.tier <= tier else kind
                merged_tier, merged_priority = self._compute_block_tier_and_priority(
                    records, merged_kind, merged_indexes
                )
                blocks[-1] = IncidentBlock(
                    block_id=prev.block_id,
                    kind=merged_kind,
                    tier=min(prev.tier, merged_tier),
                    priority_score=max(prev.priority_score, merged_priority),
                    start=merged_indexes[0],
                    end=merged_indexes[-1],
                    indexes=merged_indexes,
                    fingerprint=self._compute_block_fingerprint(records, merged_indexes),
                    core_indexes=merged_core,
                )
                covered.update(range(merged_indexes[0], merged_indexes[-1] + 1))
                i = merged_indexes[-1] + 1
                continue

            block = IncidentBlock(
                block_id=len(blocks),
                kind=kind,
                tier=tier,
                priority_score=priority,
                start=indexes[0],
                end=indexes[-1],
                indexes=indexes,
                fingerprint=self._compute_block_fingerprint(records, indexes),
                core_indexes=core,
            )
            blocks.append(block)
            covered.update(range(block.start, block.end + 1))
            i = block.end + 1
        return blocks

    def deduplicate_incident_blocks(
        self,
        records: list[StrategyCLineRecord],
        blocks: list[IncidentBlock],
    ) -> tuple[list[IncidentBlock], dict[int, int]]:
        if not blocks:
            return [], {}
        grouped: dict[tuple[str, str], list[IncidentBlock]] = {}
        for block in blocks:
            key = (block.kind, block.fingerprint)
            grouped.setdefault(key, []).append(block)

        kept_blocks: list[IncidentBlock] = []
        repeat_notes: dict[int, int] = {}
        keep_ids: set[int] = set()

        for _, group in grouped.items():
            count = len(group)
            # Fold repeated multi-line stacktrace blocks starting at count >= 2; short blocks at count >= 3
            is_multiline = len(group[0].indexes) >= 6
            if count == 1 or (count == 2 and not is_multiline):
                for block in group:
                    keep_ids.add(block.block_id)
            else:
                first = group[0]
                first.repeat_count = count
                keep_ids.add(first.block_id)
                repeat_notes[first.indexes[-1]] = count

        # Cross-block duplicate frame trimming: keep every exception/Caused-by/header line intact,
        # only trim repeated stack-frame runs (>=5 frames) that >=75% already appeared in an earlier kept block
        seen_frame_sigs: set[str] = set()
        for block in blocks:
            if block.block_id not in keep_ids:
                continue
            if len(block.indexes) >= 6 and block.kind != "soft_warn":
                trimmed_indexes: list[int] = []
                run: list[int] = []

                def flush_block_run() -> None:
                    nonlocal run
                    if not run:
                        return
                    sigs = [self._normalize_stack_frame_sig(records[i].raw) for i in run]
                    real_sigs = [s for s in sigs if s and not s.startswith("... ")]
                    if len(real_sigs) >= 3 and seen_frame_sigs:
                        overlap = sum(1 for s in real_sigs if s in seen_frame_sigs)
                        if overlap / len(real_sigs) >= 0.72:
                            # Keep top 2 frames (or unseen non-plumbing frames) so stack anchor stays clear
                            kept_top: list[int] = []
                            for idx_f, sig in zip(run, sigs):
                                if sig and sig not in seen_frame_sigs and not self._is_plumbing_frame(records[idx_f].raw):
                                    kept_top.append(idx_f)
                                    seen_frame_sigs.add(sig)
                                    if len(kept_top) >= 3:
                                        break
                            if not kept_top:
                                kept_top = run[:2]
                            trimmed_indexes.extend(kept_top)
                            run = []
                            return
                        # Also trim long already-seen trailing duplicate frame suffixes (>=5 frames)
                        tail_dup = 0
                        for sig in reversed(sigs):
                            if sig.startswith("... ") or sig in seen_frame_sigs:
                                tail_dup += 1
                            else:
                                break
                        if tail_dup >= 5 and len(run) - tail_dup >= 2:
                            keep_prefix = run[: len(run) - tail_dup]
                            seen_frame_sigs.update(s for s in sigs[: len(run) - tail_dup] if s and not s.startswith("... "))
                            trimmed_indexes.extend(keep_prefix)
                            run = []
                            return
                    seen_frame_sigs.update(real_sigs)
                    trimmed_indexes.extend(run)
                    run = []

                for idx_line in block.indexes:
                    if STACKTRACE_FRAME_RE.match(records[idx_line].normalized):
                        run.append(idx_line)
                    else:
                        flush_block_run()
                        trimmed_indexes.append(idx_line)
                flush_block_run()
                block.indexes = trimmed_indexes
            kept_blocks.append(block)
        return kept_blocks, repeat_notes

    def collect_env_meta_indexes_from_records(
        self,
        records: list[StrategyCLineRecord],
    ) -> list[int]:
        slot_counts: dict[str, int] = {}
        seen_bodies: set[str] = set()
        selected: list[int] = []
        for rec in records:
            if not rec.is_env_meta:
                continue
            if rec.is_noise and not self._condense_modlauncher_args_line(rec.raw):
                continue
            body_key = rec.normalized.lower()
            if body_key in seen_bodies:
                continue
            matched_slot = "other"
            slot_cap = 2
            for slot_name, pattern, cap in ENV_SLOT_PATTERNS:
                if pattern.search(rec.normalized) or pattern.search(rec.raw):
                    matched_slot = slot_name
                    slot_cap = cap
                    break
            if slot_counts.get(matched_slot, 0) >= slot_cap:
                continue
            slot_counts[matched_slot] = slot_counts.get(matched_slot, 0) + 1
            seen_bodies.add(body_key)
            selected.append(rec.index)
        return selected

    def is_position_independent_evidence_record(self, record: StrategyCLineRecord) -> bool:
        if record.parsed.is_chat:
            return False
        raw_or_body = f"{record.raw}\n{record.normalized}"
        return bool(POSITION_INDEPENDENT_EVIDENCE_RE.search(raw_or_body))

    def extract_throwable_signature(self, record: StrategyCLineRecord) -> str | None:
        match = THROWABLE_SIGNATURE_RE.search(record.normalized)
        if not match:
            return None
        throwable = match.group(1)
        detail = self.normalize_line_for_body_fold(match.group(2) or "")
        return f"{throwable}:{detail[:120]}"

    def collect_priority_evidence_indexes_from_records(
        self,
        records: list[StrategyCLineRecord],
        window: int,
        max_throwable_signatures: int = 32,
    ) -> set[int]:
        if not records:
            return set()
        blocks = self.collect_incident_blocks_from_records(records)
        deduped_blocks, _ = self.deduplicate_incident_blocks(records, blocks)
        selected: set[int] = set(self.collect_env_meta_indexes_from_records(records))
        for block in deduped_blocks:
            if block.tier == 1:
                selected.update(block.indexes)
        for record in records:
            if self.is_position_independent_evidence_record(record):
                selected.add(record.index)
        return selected

    def has_actionable_failure_record(self, records: list[StrategyCLineRecord]) -> bool:
        for record in records:
            if record.score < STRATEGY_C_STRONG_SCORE and record.parsed.severity not in {"ERROR", "FATAL"}:
                continue
            if record.is_soft_update or record.is_benign_warn:
                continue
            text = record.normalized
            if (
                record.parsed.severity == "FATAL"
                or FATAL_EXCEPTION_RE.search(text)
                or NATIVE_CRASH_RE.search(text)
                or CLASSLOAD_LINE_RE.search(text)
                or MC_DIAGNOSTIC_LINE_RE.search(text)
                or CONFIG_WORLD_NET_FAILURE_RE.search(text)
                or DEPENDENCY_HEADER_RE.search(text)
                or DEPENDENCY_DETAIL_RE.search(text)
                or SHADER_FAILURE_RE.search(text)
                or DATAPACK_FAILURE_RE.search(text)
                or self.is_position_independent_evidence_record(record)
            ):
                return True
        return False

    def expand_indexes(self, size: int, center: int, radius: int) -> set[int]:
        if size <= 0:
            return set()
        lo = max(0, center - radius)
        hi = min(size, center + radius + 1)
        return set(range(lo, hi))

    def collect_strategy_c_block_indexes(self, lines: list[str], start_index: int) -> set[int]:
        records = self.build_strategy_c_records(lines)
        return self.collect_strategy_c_block_indexes_from_records(records, start_index)

    def collect_strategy_c_block_indexes_from_records(
        self,
        records: list[StrategyCLineRecord],
        start_index: int,
    ) -> set[int]:
        if start_index < 0 or start_index >= len(records):
            return set()
        kind = self._infer_block_seed_kind(records[start_index]) or "stacktrace"
        indexes, _ = self._collect_typed_block(records, start_index, kind)
        return set(indexes)

    def collect_strategy_c_noise_stats(self, lines: list[str]) -> tuple[int, int]:
        return self.collect_strategy_c_noise_stats_from_records(
            self.build_strategy_c_records(lines)
        )

    def collect_strategy_c_noise_stats_from_records(
        self, records: list[StrategyCLineRecord]
    ) -> tuple[int, int]:
        key_hits = 0
        noise_candidates = 0
        for record in records:
            if record.score > 0:
                key_hits += 1
            elif record.is_noise:
                noise_candidates += 1
        return key_hits, noise_candidates

    def prune_strategy_c_noise_indexes(self, lines: list[str], indexes: Iterable[int]) -> tuple[list[int], int]:
        return self.prune_strategy_c_noise_indexes_from_records(
            self.build_strategy_c_records(lines), indexes
        )

    def prune_strategy_c_noise_indexes_from_records(
        self,
        records: list[StrategyCLineRecord],
        indexes: Iterable[int],
        protected_block_indexes: set[int] | None = None,
    ) -> tuple[list[int], int]:
        selected: list[int] = []
        noise_removed = 0
        protected = protected_block_indexes or set()
        for index in sorted(set(indexes)):
            if index < 0 or index >= len(records):
                continue
            record = records[index]
            if record.parsed.is_chat:
                noise_removed += 1
                continue
            if index in protected:
                selected.append(index)
                continue
            normalized = record.normalized
            if not normalized:
                noise_removed += 1
                continue
            is_reload_noise = bool(RESOURCE_RELOAD_NOISE_RE.search(normalized))
            keep_reload_context = is_reload_noise and self.has_strategy_c_failure_context(
                [], index, records=records
            )
            if record.is_noise and record.score <= 0 and not keep_reload_context:
                noise_removed += 1
                continue
            selected.append(index)
        return selected, noise_removed

    def collect_strategy_c_indexes(self, lines: list[str]) -> tuple[set[int], int, int]:
        return self.collect_strategy_c_indexes_from_records(self.build_strategy_c_records(lines))

    def collect_strategy_c_indexes_from_records(
        self, records: list[StrategyCLineRecord]
    ) -> tuple[set[int], int, int]:
        selected, key_hits, strong_key_hits, _, _, _ = self._collect_strategy_c_structured_selection(records)
        return selected, key_hits, strong_key_hits

    def _collect_strategy_c_structured_selection(
        self,
        records: list[StrategyCLineRecord],
    ) -> tuple[set[int], int, int, list[IncidentBlock], set[int], dict[int, int]]:
        env_indexes = set(self.collect_env_meta_indexes_from_records(records))
        raw_blocks = self.collect_incident_blocks_from_records(records)
        deduped_blocks, repeat_notes = self.deduplicate_incident_blocks(records, raw_blocks)

        has_real_incident = any(block.tier in (1, 2) for block in deduped_blocks)
        selected: set[int] = set(env_indexes)
        protected_core: set[int] = set(env_indexes)

        for block in deduped_blocks:
            if block.tier == 3 and has_real_incident and block.kind == "soft_warn":
                # Drop noisy soft update-check warnings when real crashes exist
                continue
            selected.update(block.indexes)
            if block.tier in (1, 2):
                protected_core.update(block.core_indexes)

        # Include standalone non-noise WARN / scored lines outside incident blocks (radius=0 -> no INFO bloat!)
        block_covered: set[int] = set()
        for block in raw_blocks:
            block_covered.update(range(block.start, block.end + 1))

        standalone_warns: list[int] = []
        for rec in records:
            if rec.index in block_covered or rec.index in selected:
                continue
            if rec.is_noise or rec.is_benign_warn or (rec.is_soft_update and has_real_incident):
                continue
            if rec.score > 0:
                standalone_warns.append(rec.index)

        # Precompute prefix sum of non-prunable lines so gap noise checks run in O(1)
        non_noise_prefix = [0] * (len(records) + 1)
        for idx_p, rec_p in enumerate(records):
            is_prunable = rec_p.is_noise and rec_p.score <= 0
            non_noise_prefix[idx_p + 1] = non_noise_prefix[idx_p] + (0 if is_prunable else 1)

        # Non-adjacent deduplication for repetitive standalone warnings across full log (>=3 groups)
        warn_groups_by_tpl: dict[str, list[list[int]]] = {}
        for idx in standalone_warns:
            rec = records[idx]
            tpl = self.normalize_line_for_spam_cluster(rec.normalized)
            groups = warn_groups_by_tpl.setdefault(tpl, [])
            if groups and idx == groups[-1][-1] + 1:
                groups[-1].append(idx)
            elif groups and non_noise_prefix[idx] == non_noise_prefix[groups[-1][-1] + 1]:
                groups[-1].append(idx)
            else:
                groups.append([idx])

        for _, groups in warn_groups_by_tpl.items():
            total_occ = sum(len(grp) for grp in groups)
            if len(groups) <= 2 and total_occ < 20:
                for grp in groups:
                    selected.update(grp)
            else:
                selected.add(groups[0][0])
                repeat_notes[groups[0][0]] = total_occ
                if not has_real_incident and len(groups) > 1:
                    selected.add(groups[-1][-1])

        # Context-adaptive fallback: if NO real errors and NO standalone warnings exist,
        # keep a folded sample of Can't keep up! lag warnings if present
        if not has_real_incident and not standalone_warns:
            overload_indexes = [
                rec.index
                for rec in records
                if re.search(r"Can't\s+keep\s+up!", rec.normalized, re.I)
            ]
            if overload_indexes:
                selected.add(overload_indexes[0])
                protected_core.add(overload_indexes[0])
                if len(overload_indexes) > 1:
                    repeat_notes[overload_indexes[0]] = len(overload_indexes)

        key_hits = 0
        strong_key_hits = 0
        for rec in records:
            if rec.score > 0:
                key_hits += 1
                if rec.score >= STRATEGY_C_STRONG_SCORE:
                    strong_key_hits += 1

        return selected, key_hits, strong_key_hits, deduped_blocks, protected_core, repeat_notes

    def _collect_silent_crash_indexes(
        self,
        records: list[StrategyCLineRecord],
        env_indexes: set[int],
    ) -> set[int]:
        selected: set[int] = set(env_indexes)
        non_noise = [
            rec.index
            for rec in records
            if rec.normalized and not rec.is_noise and not rec.parsed.is_chat
        ]
        # Short truncated logs (<= 30 non-noise lines): preserve all non-noise lines so no startup clue is lost
        if len(non_noise) <= 30:
            selected.update(non_noise)
        else:
            if not env_indexes and non_noise:
                selected.update(non_noise[:3])
            if non_noise:
                selected.update(non_noise[-STRATEGY_C_SILENT_TAIL_LINES:])
        return selected

    def should_fallback_strategy_c(
        self,
        reduced_text: str,
        key_hits: int,
        strong_key_hits: int,
        original_lines: list[str],
    ) -> bool:
        if not reduced_text.strip():
            return True
        if key_hits <= 0:
            return True
        if len(original_lines) >= 300 and strong_key_hits <= 0:
            return True
        return False

    def should_compact_log_prefixes(self) -> bool:
        return bool(self._cfg().get("strategy_c_compact_prefix", True))

    def should_keep_strategy_c_timestamps(self) -> bool:
        return bool(self._cfg().get("strategy_c_keep_timestamps", False))

    def _condense_modlauncher_args_line(self, body: str) -> str | None:
        if "modlauncher running: args [" not in body.lower():
            return None
        pairs: list[str] = []
        for flag, label in (
            (r"--fml\.mcVersion,\s*([^\],]+)", "mcVersion"),
            (r"--fml\.forgeVersion,\s*([^\],]+)", "forgeVersion"),
            (r"--fml\.neoForgeVersion,\s*([^\],]+)", "neoForgeVersion"),
            (r"--launchTarget,\s*([^\],]+)", "launchTarget"),
            (r"--version,\s*([^\],]+)", "version"),
        ):
            m = re.search(flag, body, re.I)
            if m:
                val = m.group(1).strip()
                if val:
                    pairs.append(f"{label}={val}")
        if pairs:
            return "[env] ModLauncher args: " + ", ".join(pairs)
        return None

    def format_log_line_for_output(
        self,
        line: str,
        parsed: ParsedLogLine | None = None,
        compact_prefix: bool | None = None,
    ) -> str:
        condensed_ml = self._condense_modlauncher_args_line(line)
        if condensed_ml:
            return condensed_ml
        if compact_prefix is None:
            compact_prefix = self.should_compact_log_prefixes()
        if not compact_prefix:
            return self.compact_long_line(line)
        parsed = parsed or self.parse_log_line(line)
        if not parsed.severity:
            return self.compact_long_line(line)

        parts: list[str] = []
        if self.should_keep_strategy_c_timestamps() and parsed.timestamp:
            parts.append(parsed.timestamp)

        thread = (parsed.thread or "").strip()
        if thread and thread.lower() not in {"main", "render thread"}:
            parts.append(thread)

        level_part = parsed.severity
        if parsed.logger:
            level_part = f"{level_part} {parsed.logger}"
        parts.append(level_part)
        return self.compact_long_line(f"[{'/'.join(parts)}]: {parsed.body}")

    def normalize_line_for_body_fold(self, text: str) -> str:
        folded = FOLD_UUID_RE.sub("<uuid>", text or "")
        folded = FOLD_HEX_ID_RE.sub("<id>", folded)
        folded = FOLD_ENTITY_ID_RE.sub(r"\1=<id>", folded)
        folded = FOLD_COORD_TRIPLE_RE.sub("<coords>", folded)
        folded = FOLD_NUMBER_RE.sub("<num>", folded)
        return re.sub(r"\s+", " ", folded).strip().lower()

    def normalize_line_for_tail_fold(self, record: StrategyCLineRecord) -> str:
        without_timestamp = TIMESTAMP_LINE_RE.sub("", record.raw, count=1)
        return without_timestamp.strip()

    def fold_strategy_c_output_groups(
        self,
        records: list[StrategyCLineRecord],
        indexes: Iterable[int],
        repeat_notes: dict[int, int] | None = None,
    ) -> list[OutputLineGroup]:
        groups: list[OutputLineGroup] = []
        tail_start = max(0, len(records) - STRATEGY_C_HEAD_TAIL_LINES)
        prev_key: str | None = None
        prev_mode = ""
        notes = repeat_notes or {}

        for index in sorted(set(indexes)):
            if index < 0 or index >= len(records):
                continue
            record = records[index]
            in_tail = index >= tail_start
            if in_tail:
                mode = "tail"
                key = self.normalize_line_for_tail_fold(record)
            elif record.score >= STRATEGY_C_STRONG_SCORE:
                mode = "body_exact"
                key = record.normalized
            else:
                mode = "body"
                key = self.normalize_line_for_body_fold(record.normalized)

            can_fold = False
            if groups and mode == prev_mode and key == prev_key and index not in notes:
                if mode == "tail":
                    can_fold = index == groups[-1].end + 1
                else:
                    can_fold = True

            if can_fold:
                groups[-1].end = index
                groups[-1].repeat_count += 1
                groups[-1].repeat_label = "连续重复" if mode == "tail" else "重复"
            else:
                suffix_note = ""
                if index in notes and notes[index] > 1:
                    suffix_note = f" (同类异常/消息全文共出现 {notes[index]} 次，已折叠重复)"
                groups.append(
                    OutputLineGroup(
                        start=index,
                        end=index,
                        text=self.format_log_line_for_output(record.raw, record.parsed),
                        repeat_label="连续重复" if mode == "tail" else "重复",
                        suffix_note=suffix_note,
                    )
                )
            prev_key = key
            prev_mode = mode
        return groups

    def compose_line_groups_with_gaps(self, groups: list[OutputLineGroup]) -> str:
        if not groups:
            return ""
        result: list[str] = []
        prev_end = -2
        for group in groups:
            if group.start != prev_end + 1 and (prev_end != -2 or group.start > 0):
                result.append("...[中间内容已省略]...")
            text = group.text
            if group.repeat_count > 1:
                text = f"{text} ({group.repeat_label} {group.repeat_count} 次)"
            if group.suffix_note:
                text = f"{text}{group.suffix_note}"
            result.append(text)
            prev_end = group.end
        return "\n".join(result).strip()

    def compose_strategy_c_records_with_gaps(
        self,
        records: list[StrategyCLineRecord],
        indexes: Iterable[int],
        repeat_notes: dict[int, int] | None = None,
    ) -> str:
        return self.compose_line_groups_with_gaps(
            self.fold_strategy_c_output_groups(records, indexes, repeat_notes=repeat_notes)
        )

    def join_strategy_c_parts(self, termination_note: str, body: str) -> str:
        return "\n".join(part for part in (termination_note, body) if part)

    def compose_strategy_c_budgeted_text(
        self,
        records: list[StrategyCLineRecord],
        indexes: Iterable[int],
        termination_note: str,
        limit: int | None = None,
        priority_indexes: Iterable[int] | None = None,
        blocks: list[IncidentBlock] | None = None,
        env_indexes: set[int] | None = None,
        repeat_notes: dict[int, int] | None = None,
    ) -> str:
        selected = sorted(set(indexes))
        body = self.compose_strategy_c_records_with_gaps(records, selected, repeat_notes=repeat_notes)
        full = self.join_strategy_c_parts(termination_note, body)
        if not limit or len(full) <= limit:
            return full

        # Tiered block-atomic budget allocator:
        # Tier 0: Environment Spine (MC/Loader/Java/Launch args/Hardware)
        # Tier 1: Critical IncidentBlocks (ranked by priority_score + recency, atomic!)
        # Tier 2: Standard ERROR blocks & priority_indexes
        # Tier 3: Remaining standalone warnings / tail lines
        env_set = env_indexes if env_indexes is not None else set(self.collect_env_meta_indexes_from_records(records))
        if blocks is None:
            raw_blocks = self.collect_incident_blocks_from_records(records)
            blocks, _ = self.deduplicate_incident_blocks(records, raw_blocks)

        selected_set = set(selected)
        chosen: set[int] = set()
        current_len = len(termination_note)

        def try_add(candidate: Iterable[int]) -> bool:
            nonlocal current_len
            cand_new = [i for i in candidate if i not in chosen]
            if not cand_new:
                return True
            cand_set = chosen | set(cand_new)
            rendered = self.join_strategy_c_parts(
                termination_note,
                self.compose_strategy_c_records_with_gaps(records, cand_set, repeat_notes=repeat_notes),
            )
            if len(rendered) <= limit:
                chosen.update(cand_new)
                current_len = len(rendered)
                return True
            return False

        def try_add_prefix_binary(ordered_items: list[int]) -> None:
            fresh = [i for i in ordered_items if i not in chosen]
            if not fresh:
                return
            if try_add(fresh):
                return
            lo, hi = 1, len(fresh)
            best_k = 0
            while lo <= hi:
                mid = (lo + hi) // 2
                cand_set = chosen | set(fresh[:mid])
                rendered = self.join_strategy_c_parts(
                    termination_note,
                    self.compose_strategy_c_records_with_gaps(records, cand_set, repeat_notes=repeat_notes),
                )
                if len(rendered) <= limit:
                    best_k = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            if best_k > 0:
                try_add(fresh[:best_k])

        # 1. Pack Tier 0 (Environment Spine)
        env_in_selected = sorted(env_set & selected_set) or sorted(env_set)
        if env_in_selected and not try_add(env_in_selected):
            for idx in env_in_selected:
                if current_len >= limit:
                    break
                try_add([idx])

        # 2. Pack Tier 1 blocks (sorted by priority desc, preserving earliest root cause & latest fatal crash!)
        tier1_blocks = [b for b in blocks if b.tier == 1 and (set(b.indexes) & selected_set)]
        if tier1_blocks:
            first_id = tier1_blocks[0].block_id
            last_id = tier1_blocks[-1].block_id
            ranked_t1 = sorted(
                tier1_blocks,
                key=lambda b: (
                    -(b.priority_score + (6 if b.block_id in (first_id, last_id) else 0)),
                    b.start,
                ),
            )
            for block in ranked_t1:
                if current_len + 24 >= limit:
                    break
                if not try_add(block.indexes):
                    compact_block = self._shrink_block_for_tight_budget(records, block.indexes)
                    if not try_add(compact_block):
                        prioritized = self._prioritize_lines_inside_block(records, compact_block)
                        try_add_prefix_binary(prioritized)

        # 3. Pack Tier 2 blocks & explicit priority_indexes
        tier2_blocks = [b for b in blocks if b.tier == 2 and (set(b.indexes) & selected_set)]
        ranked_t2 = sorted(tier2_blocks, key=lambda b: (-b.priority_score, -b.end))
        for block in ranked_t2:
            if current_len + 24 >= limit:
                break
            try_add(block.indexes)

        extra_priority = sorted((set(priority_indexes or []) & selected_set) - chosen)
        if extra_priority and current_len + 24 < limit:
            try_add_prefix_binary(extra_priority)

        # 4. Pack remaining Tier 3 / standalone warnings / tail lines (preferring tail recency via binary search)
        remaining = [idx for idx in selected if idx not in chosen]
        if remaining and current_len + 24 < limit:
            try_add_prefix_binary(list(reversed(remaining)))

        if chosen:
            final_text = self.join_strategy_c_parts(
                termination_note,
                self.compose_strategy_c_records_with_gaps(records, chosen, repeat_notes=repeat_notes),
            )
            if len(final_text) <= limit:
                return final_text

        return termination_note[:limit]

    def _shrink_block_for_tight_budget(
        self,
        records: list[StrategyCLineRecord],
        indexes: list[int],
    ) -> list[int]:
        kept: list[int] = []
        frames_after_header = 0
        for idx in indexes:
            rec = records[idx]
            if STACKTRACE_FRAME_RE.match(rec.normalized):
                if frames_after_header < 3 or not FRAMEWORK_FRAME_PREFIX_RE.match(rec.normalized):
                    kept.append(idx)
                    frames_after_header += 1
            else:
                kept.append(idx)
                frames_after_header = 0
        return kept

    def _prioritize_lines_inside_block(
        self,
        records: list[StrategyCLineRecord],
        indexes: list[int],
    ) -> list[int]:
        if not indexes:
            return []
        deepest_cause_pos = -1
        for pos, idx in enumerate(indexes):
            if CAUSE_LINE_RE.match(records[idx].normalized):
                deepest_cause_pos = pos

        ordered: list[int] = []
        seen: set[int] = set()

        def push(idx: int) -> None:
            if idx not in seen:
                seen.add(idx)
                ordered.append(idx)

        # 1. Seed line
        push(indexes[0])
        # 2. Deepest Caused by + its top 2 frames (root cause!)
        if deepest_cause_pos >= 0:
            for pos in range(deepest_cause_pos, min(len(indexes), deepest_cause_pos + 3)):
                push(indexes[pos])
        # 3. Critical detail headers (Failure message, Mod file, Problematic frame, Entity Type, Crash saved)
        for idx in indexes:
            norm = records[idx].normalized
            if (
                CAUSE_LINE_RE.match(norm)
                or CRASH_SAVED_RE.search(norm)
                or NATIVE_CRASH_RE.search(records[idx].raw)
                or re.match(
                    r"^(?:Failure\s+message:|Mod\s+(?:file|version):|Entity\s+Type:|"
                    r"Description:|--\s+.+\s+--$|#\s*C\s+\[)",
                    norm,
                    re.I,
                )
            ):
                push(idx)
        # 4. All remaining lines in order
        for idx in indexes:
            push(idx)
        return ordered

    def collect_error_focused_indexes(self, lines: list[str]) -> set[int]:
        records = self.build_strategy_c_records(lines)
        env_indexes = set(self.collect_env_meta_indexes_from_records(records))
        selected = self._collect_silent_crash_indexes(records, env_indexes)
        selected.update(self.collect_error_window_indexes(lines, window=2, max_hits=100))
        return selected

    def collect_must_keep_indexes_from_records(
        self,
        records: list[StrategyCLineRecord],
        window: int,
    ) -> set[int]:
        if not records:
            return set()
        env_indexes = set(self.collect_env_meta_indexes_from_records(records))
        blocks = self.collect_incident_blocks_from_records(records)
        deduped_blocks, _ = self.deduplicate_incident_blocks(records, blocks)
        selected: set[int] = set(env_indexes)
        for block in deduped_blocks:
            if block.tier in (1, 2):
                selected.update(block.indexes)
        for record in records:
            if record.parsed.is_chat:
                continue
            if CRASH_SAVED_RE.search(record.normalized) or self.is_position_independent_evidence_record(record):
                selected.add(record.index)
        return selected

    def strategy_c_termination_note(self, records: list[StrategyCLineRecord]) -> str:
        if not records:
            return ""

        category = ""
        for record in reversed(records):
            if record.parsed.is_chat:
                continue
            if record.score < STRATEGY_C_STRONG_SCORE:
                continue
            text = record.normalized
            if OOM_RE.search(text):
                category = "OOM"
            elif NATIVE_CRASH_RE.search(text) or (
                record.raw.lstrip().startswith("#") and NATIVE_CRASH_RE.search(record.raw)
            ):
                category = "原生/JVM崩溃"
            elif WATCHDOG_RE.search(text):
                category = "watchdog卡死"
            elif TICKING_KEEP_UP_RE.search(text):
                category = "tick卡死"
            elif ORDERED_STOP_RE.search(text):
                category = "有序关闭"
            if category:
                break

        last_record = None
        for record in reversed(records):
            if record.normalized and not record.is_noise and not record.parsed.is_chat:
                last_record = record
                break
        if last_record is None:
            return ""

        last_logger = last_record.parsed.logger or last_record.parsed.thread or "unknown"
        last_line = self.format_log_line_for_output(last_record.raw, last_record.parsed)
        # Distinguish fatal/startup-abort evidence from non-fatal mid-session network/resource errors
        has_fatal_abort = False
        fatal_abort_re = re.compile(
            r"\bFATAL\b|ModLoadingException|EarlyLoadingException|FormattedException|UncheckedIOException|"
            r"NoClassDefFoundError|ClassNotFoundException|ClassCastException|NoSuchMethodError|UnsatisfiedLinkError|"
            r"URISyntaxException|ExceptionInInitializerError|LinkageError|AccessDeniedException|"
            r"InvocationTargetException|Invalid\s+module\s+name|"
            r"OutOfMemoryError|StackOverflowError|MixinError|ReportedException|ScriptException|"
            r"StitcherException|ParsingException|Shader\s+compilation\s+failed|"
            r"Errors\s+in\s+currently\s+selected\s+datapacks|"
            r"IllegalStateException:\s*(?:Cannot\s+find|Failed\s+to)|"
            r"Exception\s+in\s+thread\s+\"[^\"]+\"|Timed\s+out\s+trying\s+to\s+setup\s+the\s+Game\s+Window|"
            r"Registry\s+loading\s+errors|Missing\s+or\s+unsupported\s+mandatory\s+dependencies|"
            r"Error:\s*(?:VM\s+option|The\s+unlock\s+option|Could\s+not\s+create)|"
            r"Unrecognized\s+VM\s+option|Unable\s+to\s+launch|Failed\s+to\s+start\s+the\s+minecraft",
            re.I,
        )
        for rec in records:
            if rec.parsed.is_chat or rec.is_soft_update or rec.is_benign_warn:
                continue
            if rec.is_noise and rec.score <= 0:
                continue
            if (
                rec.parsed.severity == "FATAL"
                or fatal_abort_re.search(rec.normalized)
                or NATIVE_CRASH_RE.search(rec.normalized)
                or DEPENDENCY_HEADER_RE.search(rec.normalized)
            ):
                has_fatal_abort = True
                break
        if not category:
            if any(not rec.parsed.is_chat and CRASH_SAVED_RE.search(rec.normalized) for rec in records):
                category = "已生成崩溃报告"
                hint = ""
            elif has_fatal_abort:
                category = "异常终止"
                hint = "；前文已有异常/初始化失败证据，优先分析已保留的根因片段"
            else:
                category = "无声中断"
                # If the true final line of a long log was a filtered benign warning, note its logger only (avoid leaking noise)
                true_last_rec = None
                for rec in reversed(records):
                    if rec.normalized and not rec.parsed.is_chat:
                        true_last_rec = rec
                        break
                actual_tail_note = ""
                if (
                    len(records) >= 40
                    and true_last_rec is not None
                    and true_last_rec.index != last_record.index
                    and true_last_rec.is_benign_warn
                ):
                    tail_logger = true_last_rec.parsed.logger or true_last_rec.parsed.thread or "filtered_warn"
                    actual_tail_note = f"; actual_tail_filtered_logger={tail_logger}"
                hint = f"{actual_tail_note}；日志未记录致命异常或崩溃报告，无法仅凭本日志确认退出原因（若实际闪退，可补充核查是否存在独立 hs_err_pid*.log 或启动器日志）"
        else:
            hint = ""
        return f"[termination] type={category}; last_logger={last_logger}; last_non_noise={last_line}{hint}"

    def _find_embedded_hs_err_start(self, lines: list[str]) -> int:
        """Detect a full embedded JVM hs_err dump inside a .log file (e.g. Android FCL / Pojav / Zalith)."""
        candidate = -1
        for idx, line in enumerate(lines):
            if re.search(r"#\s*A\s+fatal\s+error\s+has\s+been\s+detected\s+by\s+the\s+Java\s+Runtime\s+Environment", line, re.I):
                tail_slice = lines[idx : min(len(lines), idx + 120)]
                # Only treat as full embedded hs_err dump when thread/stack sections are present
                if any(
                    re.search(r"Current\s+thread|Java\s+frames:|Native\s+frames:|---------------\s+S\s+U\s+M\s+M\s+A\s+R\s+Y", ln, re.I)
                    for ln in tail_slice
                ):
                    candidate = idx
        return candidate

    def build_strategy_c_regex_text(
        self,
        text: str,
        run_id: str = "",
        budget_limit: int | None = None,
    ) -> str:
        lines = self._normalize_raw_text(text).splitlines()
        if not lines:
            return ""

        # Handle .log files containing an embedded JVM hs_err native crash dump (e.g. FCL/Pojav/Zalith)
        hs_start = self._find_embedded_hs_err_start(lines)
        if hs_start >= 0:
            hs_text = self._denoise_hs_err_lines(lines[hs_start:])
            pre_lines = lines[:hs_start]
            pre_parts: list[str] = []
            if pre_lines:
                pre_records = self.build_strategy_c_records(pre_lines)
                env_idxs = self.collect_env_meta_indexes_from_records(pre_records)
                if env_idxs:
                    pre_parts.append(self.compose_lines_with_gaps(pre_lines, sorted(env_idxs)))
                # Keep up to 2 distinct pre-crash Tier-1 Java/linkage exception blocks (excluding duplicate hs_err preview & stubs)
                pre_blocks = self.collect_incident_blocks_from_records(pre_records)
                pre_deduped, _ = self.deduplicate_incident_blocks(pre_records, pre_blocks)
                t1_blocks = [
                    b
                    for b in pre_deduped
                    if b.tier == 1
                    and b.kind != "native_crash"
                    and not (
                        len(b.indexes) <= 2
                        and re.search(r"Preparing\s+crash\s+report\s+with\s+UUID", pre_records[b.start].normalized, re.I)
                    )
                ]
                if t1_blocks:
                    # Prioritize real linkage/OOM/Init/Mixin exception stacktraces alongside the latest distinct Tier-1 block
                    high_signal_re = re.compile(
                        r"UnsatisfiedLinkError|NoClassDefFoundError|ClassNotFoundException|OutOfMemoryError|"
                        r"ExceptionInInitializerError|MixinError|LinkageError",
                        re.I,
                    )
                    high_sig = [
                        b
                        for b in t1_blocks
                        if any(high_signal_re.search(pre_records[i].normalized) for i in b.indexes[:8])
                    ]
                    picked_t1: list[IncidentBlock] = []
                    if high_sig:
                        picked_t1.append(high_sig[-1])
                    for cand in reversed(t1_blocks):
                        if len(picked_t1) >= 2:
                            break
                        if all(cand.block_id != p.block_id for p in picked_t1):
                            picked_t1.append(cand)
                    picked_t1.sort(key=lambda b: b.start)
                    pre_idxs: list[int] = []
                    for blk in picked_t1:
                        pre_idxs.extend(sorted(blk.indexes)[:24])
                    snippet = self.compose_lines_with_gaps(pre_lines, sorted(set(pre_idxs)))
                    if snippet:
                        pre_parts.append("--- [原生崩溃前的前置日志异常（非必然导致下方原生崩溃）] ---\n" + snippet)
            combined_parts = []
            if pre_parts:
                combined_parts.append("\n\n".join(pre_parts))
            combined_parts.append("--- [嵌入的 JVM 原生崩溃转储 (hs_err)] ---\n" + hs_text)
            combined = "\n\n".join(combined_parts)
            if budget_limit and len(combined) > budget_limit:
                combined = self._fit_strategy_a_to_budget(combined, budget_limit)
            return self.redact_strategy_c_output(combined)

        records = self.build_strategy_c_records(lines)
        raw_key_hits, noise_candidates = self.collect_strategy_c_noise_stats_from_records(records)
        (
            selected,
            key_hits,
            strong_key_hits,
            deduped_blocks,
            protected_core,
            repeat_notes,
        ) = self._collect_strategy_c_structured_selection(records)
        env_indexes = set(self.collect_env_meta_indexes_from_records(records))
        # Rescue matching mod-list version entries (e.g. "- entityculling 1.10.5", "- jecharacters 4.6.0", "- java 21")
        # for mods referenced in the selected error blocks, plus immediate CoreMod line before fatal ClassNotFound
        ref_mod_tokens: set[str] = set()
        explicit_culprit_mods: set[str] = set()
        for idx_s in selected:
            if 0 <= idx_s < len(records):
                low_norm = records[idx_s].normalized.lower()
                for exp_mid in re.findall(
                    r"(?:\bfrom\s+mod\s+|\bfor\s+mod\s+|mixins?\.|requested\s+by:\s*')([a-z0-9_-]{2,36})",
                    low_norm,
                ):
                    clean_e = exp_mid.strip("._-'")
                    if len(clean_e) >= 2 and clean_e not in CRASH_MOD_REF_STOPWORDS:
                        explicit_culprit_mods.add(clean_e)
                        nod = clean_e.replace("-", "").replace("_", "")
                        if len(nod) >= 4:
                            explicit_culprit_mods.add(nod)
                for tok in re.findall(r"[a-z][a-z0-9_-]{2,32}", low_norm):
                    if tok not in CRASH_MOD_REF_STOPWORDS:
                        ref_mod_tokens.add(tok)
                        nodash = tok.replace("-", "").replace("_", "")
                        if len(nodash) >= 4:
                            ref_mod_tokens.add(nodash)
        rescued_priority: list[int] = []
        rescued_secondary: list[int] = []
        core_runtime_ids = {"java", "minecraft", "fabricloader", "forge", "neoforge"}
        for rec in records:
            m_fab = re.match(r"^\s*-\s+([a-z0-9_-]{2,36})\s+\S+", rec.raw, re.I)
            if m_fab:
                mid = m_fab.group(1).lower()
                mid_nodash = mid.replace("-", "").replace("_", "")
                if mid in core_runtime_ids or mid in explicit_culprit_mods or (
                    len(mid_nodash) >= 4 and mid_nodash in explicit_culprit_mods
                ):
                    rescued_priority.append(rec.index)
                elif mid in ref_mod_tokens or (len(mid_nodash) >= 4 and mid_nodash in ref_mod_tokens):
                    rescued_secondary.append(rec.index)
                continue
            # Also rescue referenced Forge/NeoForge pipe-table mod rows (e.g. `embeddium-0.3.31.jar | Embeddium | embeddium | 0.3.31 | DONE`)
            if "|" in rec.raw and ".jar" in rec.raw.lower():
                cols = [c.strip().lower() for c in rec.raw.split("|") if c.strip()]
                if len(cols) >= 4 and cols[2] not in CRASH_MOD_REF_STOPWORDS:
                    mid = cols[2]
                    mid_nodash = mid.replace("-", "").replace("_", "")
                    if mid in explicit_culprit_mods or (len(mid_nodash) >= 4 and mid_nodash in explicit_culprit_mods):
                        rescued_priority.append(rec.index)
                    elif mid in ref_mod_tokens or (len(mid_nodash) >= 4 and mid_nodash in ref_mod_tokens):
                        rescued_secondary.append(rec.index)
                continue
            # Also rescue NeoForge indented Mod List rows (e.g. `\t\tCustomSkinLoader 15.1 (customskinloader)`, `\t\tSodium 0.6.0 (sodium)`)
            m_neo = re.match(r"^\s+.+\s+[0-9][^\s()]*\s+\(([a-z0-9_-]{2,40})\)\s*$", rec.raw, re.I)
            if m_neo:
                mid = m_neo.group(1).lower()
                mid_nodash = mid.replace("-", "").replace("_", "")
                if mid in explicit_culprit_mods or (len(mid_nodash) >= 4 and mid_nodash in explicit_culprit_mods):
                    rescued_priority.append(rec.index)
                elif mid in ref_mod_tokens or (len(mid_nodash) >= 4 and mid_nodash in ref_mod_tokens):
                    rescued_secondary.append(rec.index)
        rescued_mod_indexes: set[int] = set((rescued_priority + rescued_secondary)[:16])
        # When a linkage/class-loading failure occurs, rescue up to 2 matching bytecode-transform / early-bootstrap lines
        if any(
            re.search(r"NoClassDefFoundError|ClassNotFoundException|LinkageError", records[i].normalized, re.I)
            for i in selected
            if 0 <= i < len(records)
        ):
            transform_kept = 0
            for rec in records:
                if transform_kept >= 2:
                    break
                if re.search(
                    r"Transformed\s+\S+\s+with\s+\[[^\]]+\]|(?:early\s+)?bootstrap\s+initialized",
                    rec.normalized,
                    re.I,
                ):
                    low_t = rec.normalized.lower()
                    if any(tok in low_t for tok in ref_mod_tokens if len(tok) >= 5):
                        rescued_mod_indexes.add(rec.index)
                        transform_kept += 1
        # If no explicit Forge/NeoForge version env line was captured, rescue 1 stack frame carrying fmlloader@<ver>
        has_loader_env = any(
            re.search(r"forgeVersion=|neoForgeVersion=|Forge\s+Mod\s+Loader|Fabric\s+Loader|NeoForge\s+\d", records[i].raw, re.I)
            for i in env_indexes
            if 0 <= i < len(records)
        )
        if not has_loader_env:
            for rec in records:
                if re.search(r"\b(?:fmlloader|neoforge|forge)@\d+\.\d+", rec.raw, re.I):
                    rescued_mod_indexes.add(rec.index)
                    break
        # Protect up to 3 non-blank mod/coremod/mixin-source/transform lines immediately preceding any Tier-1 fatal block
        pre_fatal_ctx_re = re.compile(
            r"Loading\s+mod:|FMLCorePlugin|CoreMod|interface-patch|"
            r"CustomSkinLoader\s+Bootstrap|Applying\s+transform|SpongePowered\s+MIXIN\s+Subsystem.*Source=",
            re.I,
        )
        for blk in deduped_blocks:
            if blk.tier == 1 and blk.start >= 1:
                non_blank_seen = 0
                for prev_i in range(blk.start - 1, max(-1, blk.start - 8), -1):
                    rec_prev = records[prev_i]
                    if not rec_prev.normalized:
                        continue
                    non_blank_seen += 1
                    is_coremod_or_loading = bool(
                        re.search(r"Loading\s+mod:|FMLCorePlugin|CoreMod", rec_prev.raw, re.I)
                    )
                    if (
                        (not rec_prev.is_noise or is_coremod_or_loading)
                        and (not rec_prev.is_benign_warn or is_coremod_or_loading)
                        and not ROUTINE_MOD_DISCOVERY_RE.search(rec_prev.normalized)
                        and pre_fatal_ctx_re.search(rec_prev.raw)
                    ):
                        rescued_mod_indexes.add(prev_i)
                    if non_blank_seen >= 3:
                        break
        # Also rescue Mixin Subsystem Source=...libraries/... line once when LibraryFinder / libraries path error occurs
        if any(re.search(r"LibraryFinder|Library\s+directory|libraries\s+directory|Cannot\s+find\s+libraries", records[i].normalized, re.I) for i in selected if 0 <= i < len(records)):
            for rec in records:
                if re.search(r"SpongePowered\s+MIXIN\s+Subsystem.*Source=.*libraries", rec.raw, re.I):
                    rescued_mod_indexes.add(rec.index)
                    break
        # Preserve ordered shutdown sequence (e.g. MainMenuOpen -> CloseGame!!!! -> Stopping!) near end of log
        non_blank_tail_recs = [r for r in records if r.normalized and not r.parsed.is_chat][-40:]
        for pos, rec in enumerate(non_blank_tail_recs):
            if ORDERED_STOP_RE.search(rec.normalized):
                for back_rec in non_blank_tail_recs[max(0, pos - 4) : pos + 1]:
                    if not back_rec.is_noise and not back_rec.parsed.is_chat:
                        rescued_mod_indexes.add(back_rec.index)
        termination_note = self.strategy_c_termination_note(records)
        # Short silent/incomplete logs with NO fatal crash (<= 55 non-blank lines, <= 4,500 chars):
        # preserve non-noise/non-soft-update lines so early-exit startup clues (e.g. I18nUpdate download) are never lost
        non_blank_all = [r for r in records if r.normalized and not r.parsed.is_chat]
        if (strong_key_hits == 0 or "type=无声中断" in termination_note) and len(non_blank_all) <= 55 and len(text) <= 4500:
            for rec in non_blank_all:
                if not rec.is_noise and not rec.is_benign_warn and not rec.is_soft_update and not rec.parsed.is_chat:
                    selected.add(rec.index)
                    protected_core.add(rec.index)
        selected |= rescued_mod_indexes
        protected_core |= rescued_mod_indexes
        env_indexes |= rescued_mod_indexes
        priority_indexes = {
            idx for block in deduped_blocks if block.tier == 1 for idx in block.indexes
        } | env_indexes

        unified_selected, noise_removed = self.prune_strategy_c_noise_indexes_from_records(
            records,
            selected,
            protected_block_indexes=protected_core,
        )

        if self.should_fallback_strategy_c(
            "x" if unified_selected else "",
            key_hits,
            strong_key_hits,
            lines,
        ):
            logger.warning(
                f"[mc_log][{run_id}] C策略有效强信号不足，启用静默中断精简提取: "
                f"raw_key_hits={raw_key_hits}, key_hits={key_hits}, strong_key_hits={strong_key_hits}, "
                f"noise_candidates={noise_candidates}"
            )
            silent_indexes = set(unified_selected) | self._collect_silent_crash_indexes(records, env_indexes)
            fallback_selected, _ = self.prune_strategy_c_noise_indexes_from_records(
                records,
                silent_indexes,
                protected_block_indexes=protected_core,
            )
            fallback = self.compose_strategy_c_budgeted_text(
                records,
                fallback_selected,
                termination_note,
                budget_limit,
                priority_indexes=priority_indexes,
                blocks=deduped_blocks,
                env_indexes=env_indexes,
                repeat_notes=repeat_notes,
            )
            return self.redact_strategy_c_output(fallback)

        reduced = self.compose_strategy_c_budgeted_text(
            records,
            unified_selected,
            termination_note,
            budget_limit,
            priority_indexes=priority_indexes,
            blocks=deduped_blocks,
            env_indexes=env_indexes,
            repeat_notes=repeat_notes,
        )
        reduced = self._collapse_repetitive_missing_dep_lines(reduced)

        logger.info(
            f"[mc_log][{run_id}] C策略结构化去噪完成: total_lines={len(lines)}, "
            f"blocks={len(deduped_blocks)}, env_lines={len(env_indexes)}, "
            f"priority_lines={len(priority_indexes)}, "
            f"unified_selected_lines={len(unified_selected)}, "
            f"raw_key_hits={raw_key_hits}, key_hits={key_hits}, strong_key_hits={strong_key_hits}, "
            f"noise_candidates={noise_candidates}, noise_removed={noise_removed}"
        )
        return self.redact_strategy_c_output(reduced)

    def _collapse_repetitive_missing_dep_lines(self, text: str) -> str:
        """Collapse huge floods of identical `Mod ID: 'X', Requested by: '...', Actual version: '[MISSING]'` lines
        while ALWAYS preserving the strictest lower bound, strictest finite upper bound (with exclusivity),
        special/exact/union ranges, and distinct Expected range requirements."""
        dep_re = re.compile(
            r"^\s*Mod\s+ID:\s*'([^']+)',\s*Requested\s+by:\s*'([^']+)',\s*Expected\s+range:\s*'([^']*)',\s*Actual\s+version:\s*'([^']*)'",
            re.I,
        )
        lines = text.splitlines()
        if sum(1 for ln in lines if dep_re.match(ln)) <= 12:
            return text

        def _ver_tuple5(raw_ver: str) -> tuple[int, int, int, int, int] | None:
            m_ver = re.search(r"(\d+(?:\.\d+)*)", raw_ver)
            if not m_ver:
                return None
            nums = [int(p) for p in m_ver.group(1).split(".")[:5]]
            while len(nums) < 5:
                nums.append(0)
            return (nums[0], nums[1], nums[2], nums[3], nums[4])

        def _parse_range_bounds(
            rng: str,
        ) -> tuple[
            tuple[tuple[int, int, int, int, int], bool] | None,
            tuple[tuple[int, int, int, int, int], bool] | None,
            bool,
        ]:
            s = rng.strip()
            if not s or s.lower() in {"*", "any", "[,)", "(,)"}:
                return None, None, False
            # Multi-interval union such as "[1.0,2.0],[3.0,4.0]"
            if re.search(r"[\])]\s*,\s*[\[(]", s):
                lo_v = _ver_tuple5(s.split(",", 1)[0])
                return ((lo_v, s.startswith("[")) if lo_v is not None else None), None, True
            m_iv = re.fullmatch(r"([\[(])\s*([^,\[\]()]*?)\s*(?:,\s*([^,\[\]()]*?)\s*)?([\])])", s)
            if m_iv:
                open_ch, left_s, right_s, close_ch = m_iv.groups()
                lo_inc = open_ch == "["
                hi_inc = close_ch == "]"
                if right_s is None:
                    v = _ver_tuple5(left_s)
                    if v is not None:
                        return (v, lo_inc), (v, hi_inc), True
                    return None, None, True
                lo_v = _ver_tuple5(left_s) if left_s.strip() else None
                hi_v = _ver_tuple5(right_s) if right_s.strip() else None
                lo_b = (lo_v, lo_inc) if lo_v is not None else None
                hi_b = (hi_v, hi_inc) if hi_v is not None else None
                return lo_b, hi_b, (lo_b is None and hi_b is None)
            lo_b = None
            hi_b = None
            m_ge = re.search(r"(>=|>)\s*([^\s,]+)", s)
            if m_ge:
                v = _ver_tuple5(m_ge.group(2))
                if v is not None:
                    lo_b = (v, m_ge.group(1) == ">=")
            m_le = re.search(r"(<=|<)\s*([^\s,]+)", s)
            if m_le:
                v = _ver_tuple5(m_le.group(2))
                if v is not None:
                    hi_b = (v, m_le.group(1) == "<=")
            if lo_b is not None or hi_b is not None:
                return lo_b, hi_b, False
            v_any = _ver_tuple5(s)
            return ((v_any, True) if v_any is not None else None), None, True

        out: list[str] = []
        run_items: list[tuple[str, str, str, str, str]] = []

        def flush_dep_run() -> None:
            if not run_items:
                return
            if len(run_items) <= 12:
                out.extend(item[4] for item in run_items)
                run_items.clear()
                return
            by_mod_act: dict[tuple[str, str], list[tuple[str, str, str, str, str]]] = {}
            group_order: list[tuple[str, str]] = []
            for item in run_items:
                key = (item[0], item[3])
                if key not in by_mod_act:
                    by_mod_act[key] = []
                    group_order.append(key)
                by_mod_act[key].append(item)

            for key in group_order:
                mid, act = key
                items = by_mod_act[key]
                if len(items) <= 4:
                    out.extend(it[4] for it in items)
                    continue
                # Group by distinct Expected range; always preserve BOTH strictest lower bound and strictest upper bound
                by_range: dict[str, list[tuple[str, str, str, str, str]]] = {}
                for it in items:
                    by_range.setdefault(it[2], []).append(it)
                parsed_bounds = {rng: _parse_range_bounds(rng) for rng in by_range}

                def _lower_key(rng: str) -> tuple[int, tuple[int, int, int, int, int], int]:
                    lo_b, _, _ = parsed_bounds[rng]
                    if lo_b is None:
                        return (0, (0, 0, 0, 0, 0), 0)
                    # Higher version is stricter; exclusive '(' (1) is stricter than inclusive '[' (0)
                    return (1, lo_b[0], 0 if lo_b[1] else 1)

                def _upper_key(rng: str) -> tuple[int, tuple[int, int, int, int, int], int]:
                    _, hi_b, _ = parsed_bounds[rng]
                    if hi_b is None:
                        return (1, (999999, 999999, 999999, 999999, 999999), 1)
                    # Finite upper bound (0) precedes unbounded (1); lower version is stricter; exclusive ')' (0) < inclusive ']' (1)
                    return (0, hi_b[0], 1 if hi_b[1] else 0)

                all_ranges = list(by_range.keys())
                # Pre-sort by upper strictness ascending, then lower strictness descending for deterministic tie-breaking
                sorted_by_lower = sorted(
                    sorted(all_ranges, key=_upper_key),
                    key=_lower_key,
                    reverse=True,
                )
                ranges_with_lower = [r for r in sorted_by_lower if parsed_bounds[r][0] is not None]
                ranges_with_upper = [r for r in sorted_by_lower if parsed_bounds[r][1] is not None]
                special_ranges = [r for r in sorted_by_lower if parsed_bounds[r][2]]

                strictest_lower = ranges_with_lower[0] if ranges_with_lower else (sorted_by_lower[0] if sorted_by_lower else "")
                strictest_upper = min(ranges_with_upper, key=_upper_key) if ranges_with_upper else ""

                selected_ranges: list[str] = []
                if strictest_lower:
                    selected_ranges.append(strictest_lower)
                if strictest_upper and strictest_upper not in selected_ranges:
                    selected_ranges.append(strictest_upper)
                for sr in special_ranges:
                    if len(selected_ranges) >= 4:
                        break
                    if sr not in selected_ranges:
                        selected_ranges.append(sr)
                target_distinct = max(4, len(selected_ranges))
                for rng in sorted_by_lower:
                    if len(selected_ranges) >= target_distinct:
                        break
                    if rng not in selected_ranges:
                        selected_ranges.append(rng)

                kept_lines: list[str] = []
                for r_idx, rng in enumerate(selected_ranges):
                    take = 2 if r_idx == 0 and len(selected_ranges) <= 2 else 1
                    for it in by_range[rng][:take]:
                        kept_lines.append(it[4])
                out.extend(kept_lines)
                omitted = len(items) - len(kept_lines)
                if omitted > 0:
                    if strictest_upper and strictest_upper != strictest_lower:
                        bound_desc = f"最严下界含 '{strictest_lower}', 最严上界含 '{strictest_upper}'"
                    else:
                        bound_desc = f"最严要求含 '{strictest_lower}'"
                    out.append(
                        f"\t...[其余 {omitted} 个模组同样报告缺少/不满足 '{mid}' (Actual: '{act}', {bound_desc})，已折叠]..."
                    )
            run_items.clear()

        for ln in lines:
            m = dep_re.match(ln)
            if m:
                run_items.append((m.group(1), m.group(2), m.group(3), m.group(4), ln))
            else:
                if run_items:
                    flush_dep_run()
                out.append(ln)
        if run_items:
            flush_dep_run()
        return "\n".join(out)

    def collect_error_window_indexes(self, lines: list[str], window: int, max_hits: int) -> list[int]:
        hits = []
        for index, line in enumerate(lines):
            if ERROR_LINE_RE.search(line):
                hits.append(index)
                if len(hits) >= max_hits:
                    break
        selected = set()
        for index in hits:
            lo = max(0, index - window)
            hi = min(len(lines), index + window + 1)
            selected.update(range(lo, hi))
        return sorted(selected)

    def compose_lines_with_gaps(
        self,
        lines: list[str],
        indexes: list[int],
        compact_prefix: bool | None = None,
    ) -> str:
        if not indexes:
            return ""
        result = []
        prev = -2
        for idx in indexes:
            if idx < 0 or idx >= len(lines):
                continue
            if idx != prev + 1 and (prev != -2 or idx > 0):
                result.append("...[中间内容已省略]...")
            result.append(
                self.format_log_line_for_output(lines[idx], compact_prefix=compact_prefix)
            )
            prev = idx
        return "\n".join(result).strip()

    def extract_must_keep_windows(self, content: str, window: int) -> list[str]:
        if not content:
            return []
        lines = content.splitlines()
        if not lines:
            return []
        records = self.build_strategy_c_records(lines)
        indexes = sorted(self.collect_must_keep_indexes_from_records(records, window))
        if not indexes:
            return []
        return ["[must_keep:deduped]\n" + self.compose_lines_with_gaps(lines, indexes)]

    def _replace_ip_endpoint(self, match: re.Match[str]) -> str:
        raw = match.group(0)
        if ":" in raw:
            return "<ip>"
        if is_likely_version_quad(match.string, match.start(), match.end()):
            return raw
        return "<ip>"

    def redact_strategy_c_output(self, text: str) -> str:
        if not text:
            return text
        out = LOCAL_USER_PATH_RE.sub(r"\1<user>", text)
        out = IP_ENDPOINT_RE.sub(self._replace_ip_endpoint, out)
        out = ANSI_RE.sub("", out)
        out = CONTROL_RE.sub("", out)
        return out

    def merge_with_must_keep(self, base_text: str, content: str) -> str:
        cfg = self._cfg()
        window = int(cfg.get("must_keep_window_lines", 30))
        must_keep_blocks = self.extract_must_keep_windows(content, window)
        if not must_keep_blocks:
            return base_text
        header = "【MustKeep Evidence】"
        return "\n\n".join([header] + must_keep_blocks + ["【Selected Evidence】", base_text])

    def apply_budget_with_must_keep(self, base_text: str, content: str, limit: int) -> str:
        merged = self.merge_with_must_keep(base_text, content)
        if len(merged) <= limit:
            return merged
        cfg = self._cfg()
        window = int(cfg.get("must_keep_window_lines", 30))
        must_keep_blocks = self.extract_must_keep_windows(content, window)
        if not must_keep_blocks:
            return merged[:limit]
        header = "【MustKeep Evidence】"
        must_keep = "\n\n".join([header] + must_keep_blocks)
        if len(must_keep) >= limit:
            return must_keep[:limit]
        remain = limit - len(must_keep) - len("\n\n【Selected Evidence】\n")
        clipped = base_text[: max(0, remain)]
        return must_keep + "\n\n【Selected Evidence】\n" + clipped

    def apply_total_budget(self, text: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        focused = self.build_strategy_c_regex_text(text, budget_limit=limit)
        if focused and len(focused) <= limit:
            return focused
        return focused[:limit] if focused else text[:limit]

    def build_error_focused_text(self, text: str) -> str:
        lines = text.splitlines()
        if not lines:
            return ""
        selected = self.collect_error_focused_indexes(lines)
        merged = self.compose_lines_with_gaps(lines, sorted(selected))
        return merged or "\n".join(lines[:500])
