from __future__ import annotations

import re


EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@(?=[A-Za-z0-9.-]*[A-Za-z])[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24}\b"
)
UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b", re.I)
IP_RE = re.compile(r"\b(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}\b")
LAN_IP_RE = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})\b")
WIN_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_\\])(?<![A-Za-z0-9]/)[A-Za-z]:[\\/](?:<user>|[^\s:\"'<>|；，。])+(?:[ ][^\s:\\/\"'<>|；，。]+\.(?:jar|zip|gz|toml|cfg|json|dll|so|txt|log)\b)?"
)
UNIX_PATH_RE = re.compile(
    r"/(?:home|root|Users|var|etc|opt|srv|mnt|tmp|storage|data)/(?:<user>|[^\s:\"'<>|；，。])+(?:[ ][^\s:\\/\"'<>|；，。]+\.(?:jar|zip|gz|toml|cfg|json|dll|so|txt|log)\b)?"
)
HOST_PORT_RE = re.compile(r"\b(?:[A-Za-z0-9-]+\.)+([A-Za-z]{2,})(?::(\d{1,5}))(?!\.\d)\b")
CODE_OR_LOG_EXTENSIONS = frozenset(
    {
        "java", "kt", "kts", "scala", "groovy", "js", "mjs", "cjs", "ts",
        "json", "json5", "toml", "yaml", "yml", "cfg", "conf", "ini", "properties",
        "mcfunction", "mcmeta", "fsh", "vsh", "gsh", "csh", "glsl", "class",
        "jar", "gz", "log", "txt", "xml", "zs", "lua",
        "cpp", "hpp", "dll", "dylib", "mca", "dat",
        "nbt", "png", "ogg", "wav", "lang", "snbt", "mixin", "refmap",
    }
)
VERSION_CONTEXT_BEFORE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:version|ver\.?|版本|正式版|测试版|预览版|java|jdk|jre|jvm|openjdk|forge|neoforge|fabric|quilt|minecraft|mc|"
    r"opengl|driver|build|release|mod|plugin|loader|api|sdk|nvidia|amd|intel|mesa|pcl|hmcl|fcl|"
    r"lwjgl|mixin|runtime|paper|spigot|purpur|bukkit)\s*[:：=#/@( -]{0,8}$|"
    r"(?:^|[\s(/@_+-])v$|"
    r"(?:>=|<=|≥|≤|==|!=)\s*$",
    re.I,
)
JAVA_QUAD_VERSION_RE = re.compile(r"^(?:8|11|17|21|25)\.0\.\d{1,3}\.\d{1,3}$")
LINE_VERSION_CONTEXT_RE = re.compile(
    r"(?:JRE\s+version|Java\s+VM|OpenJDK|Currently,|requires\s+[a-z0-9_.-]+|"
    r"\bor\s+(?:above|below)\b|Mod\s+[A-Za-z0-9_.-]+|版本|正式版|构建|"
    r"Forgelin|Forge|NeoForge|Fabric|Goety|PCL\s*正式版)",
    re.I,
)
NON_MOD_NETWORK_WORDS = frozenset(
    {
        "ip", "ipv4", "host", "hostname", "addr", "address", "server", "client",
        "remote", "local", "proxy", "bind", "listen", "listening", "connect",
        "connecting", "connected", "disconnect", "disconnected", "from", "to",
        "at", "on", "in", "via", "by", "for", "of", "is", "was", "are", "ping",
        "port", "endpoint", "url", "uri", "domain", "node", "peer", "source",
        "src", "dst", "dest", "target", "gateway", "dns", "wan", "lan", "nat",
        "udp", "tcp", "http", "https", "socket", "player", "user", "login",
        "joined", "kicked", "banned", "whitelist", "blacklist", "origin",
    }
)
NETWORK_CJK_BEFORE_RE = re.compile(
    r"(?:地址|服务器|服务端|客户端|连接|来自|目标|主机|代理|端口|节点|玩家|用户|公网|内网|局域网|网段|域名)\s*[:：= ]*$"
)
COMMON_PUBLIC_DNS_OR_EXAMPLE_IPS = frozenset(
    {"1.1.1.1", "1.0.0.1", "8.8.8.8", "8.8.4.4", "9.9.9.9", "1.2.3.4"}
)
LAN_OR_LOOPBACK_QUAD_RE = re.compile(
    r"^(?:0\.0\.0\.0|127\.\d{1,3}\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})$"
)
STRICT_LAN_OR_LOOPBACK_QUAD_RE = re.compile(
    r"^(?:0\.0\.0\.0|127\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})$"
)
DIAGNOSTIC_KV_TOKEN_RE = re.compile(
    r"^(?:ExceptionCode|ExceptionInformation|mask|flags|si_addr|si_code|si_signo|"
    r"MaxDirectMemorySize|ReservedCodeCacheSize|CompressedClassSpaceSize|"
    r"UnlockExperimentalVMOptions|InitialHeapSize|MaxHeapSize|NewSize|MaxNewSize|"
    r"G1NewSizePercent|G1MaxNewSizePercent|CICompilerCount|UseG1GC|UseZGC|UseShenandoahGC)"
    r"(?:=[A-Za-z0-9._+\-/]+)?$",
    re.I,
)
JVM_PROP_PATH_RE = re.compile(
    r"(-D[A-Za-z0-9_.-]+=)(?:([A-Za-z]:[\\/](?:[^\r\n\"<>|]+?))|(/(?:home|root|Users|var|etc|opt|srv|mnt|tmp|storage|data)/(?:[^\r\n\"<>|]+?)))(?=\s+-(?:[XDJp]|-|javaagent:)|\s*$|[\r\n\"])"
)
PRESERVED_MC_DIR_ANCHOR_RE = re.compile(
    r"(?:^|[\\/])(?:"
    r"(?:libraries|saves|serverconfig|config)[\\/].+|"
    r"mods[\\/][^\\/]+[\\/].+|"
    r"runtime[\\/][^\\/]+(?:[\\/]bin)?|"
    r"(?:saves|config|serverconfig|libraries|crash-reports|logs)"
    r")$",
    re.I,
)
SAVES_WORLD_NAME_RE = re.compile(r"((?:^|/)saves/)([^/]+)(/)", re.I)
PRESERVED_BASENAME_EXT_RE = re.compile(
    r"\.(?:jar|zip|gz|log|txt|toml|json|json5|yaml|yml|cfg|conf|ini|properties|"
    r"dll|so|dylib|fsh|vsh|gsh|csh|glsl|mcfunction|mca|dat|nbt|js|zs|sk|class)(?:%23\d+)?!?/?$",
    re.I,
)
SECRET_KV_RE = re.compile(
    r'(?<![A-Za-z0-9_])((?:"|\')?(?:[a-z0-9_-]{1,24}[_-])?(?:access[_-]?token|api[_-]?key|secret|password|token|auth[_-]?token)(?:"|\')?)(\s*[:=]\s*)(["\']?)([A-Za-z0-9._\-+/=$]{8,})(\3)',
    re.I,
)
AUTH_HEADER_RE = re.compile(r"(\bAuthorization\b\s*[:=]\s*)(Bearer\s+)?([A-Za-z0-9._\-+/=]{16,})", re.I)
JWT_LIKE_RE = re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])")
GENERIC_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z0-9_+\-/=]{24,})(?![A-Za-z0-9])")
MC_UUID_PLAYER_RE = re.compile(r"\b(UUID of player)\s+([A-Za-z0-9_]{2,32})\b", re.I)
USER_KV_RE = re.compile(r"\b(playername|username|user|ign|nickname|nick)\s*[:=]\s*([A-Za-z0-9_]{2,32})\b", re.I)


LOG_THREAD_PREFIX_TOKEN_RE = re.compile(
    r"^(?:[A-Za-z0-9_.-]+/(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|SEVERE)|"
    r"(?:Worker|ForkJoinPool|Thread|Netty|Server|Render|Client|Async|ModLoading|Download|pool)[-_A-Za-z0-9/]+)$",
    re.I,
)


def is_likely_version_quad(text: str, start: int, end: int) -> bool:
    matched = text[start:end]
    # 0.x.y.z (other than bind address 0.0.0.0) is never a routable IPv4; common 4-part mod version (e.g. 0.8.9.2)
    if matched.startswith("0.") and matched != "0.0.0.0":
        return True
    after = text[end : end + 16]
    if after.startswith(":") and len(after) > 1 and after[1].isdigit():
        return False
    if after and after[0] in "-+_":
        return True
    # 5+ dot-segment version string like 3.0.0.0.1.forge or 1.2.3.4.beta (never a valid IPv4)
    if re.match(r"^\.[A-Za-z0-9]", after):
        return True
    if re.match(r"^\.(?:jar|zip|tar|gz|dll|so)\b", after, re.I):
        return True
    # Non-routable bind/loopback/RFC1918 addresses (0.0.0.0, 127.x, 192.168.x, 172.16-31.x) are never software versions
    if STRICT_LAN_OR_LOOPBACK_QUAD_RE.match(matched):
        return False
    before = text[max(0, start - 40) : start]
    if before and before[-1] in "-_@+vV":
        if before[-1] not in "vV" or len(before) == 1 or not before[-2].isalnum():
            return True
    if VERSION_CONTEXT_BEFORE_RE.search(before):
        return True
    # Forge / NeoForge Mod List pipe-delimited version column: |3.11.1.6   | or |1.8.0.1 |
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end == -1:
        line_end = len(text)
    left_on_line = text[line_start:start]
    right_on_line = text[end:line_end]
    if left_on_line.rstrip().endswith("|") and right_on_line.lstrip().startswith("|"):
        return True
    # Windows crash report Modules: DLL/EXE file version field (e.g. extnet.dll:Zulu Platform:21.0.8.0:Azul)
    if (
        left_on_line.endswith(":")
        and right_on_line.startswith(":")
        and re.search(r"\.(?:dll|exe|so|dylib):", left_on_line, re.I)
    ):
        return True
    # Forge / NeoForge stack-frame jar version tag: ~[goety-2.5.61.1.jar%23300!/:2.5.61.1]
    if left_on_line.endswith("/:") and right_on_line.startswith("]"):
        return True
    # Pipe table cell at end of line (e.g. "LE | forgelin_continuous | 2.4.20.0")
    if left_on_line.rstrip().endswith("|") and not re.match(r"^\s*:\d", right_on_line):
        if matched not in COMMON_PUBLIC_DNS_OR_EXAMPLE_IPS and not LAN_OR_LOOPBACK_QUAD_RE.match(matched):
            return True
    # Mod/software/Java 4-part version in logs or analysis prose
    if matched not in COMMON_PUBLIC_DNS_OR_EXAMPLE_IPS and not LAN_OR_LOOPBACK_QUAD_RE.match(matched):
        prev_word_match = re.search(r"([A-Za-z]+)\s*[:= ]*$", before)
        prev_is_network_word = bool(
            prev_word_match and prev_word_match.group(1).lower() in NON_MOD_NETWORK_WORDS
        )
        prev_is_network_cjk = bool(NETWORK_CJK_BEFORE_RE.search(before))
        # Java 8/11/17/21/25.0.x.y version quad (e.g. 17.0.21.1, 21.0.8.0, 25.0.5.1)
        if JAVA_QUAD_VERSION_RE.match(matched) and not prev_is_network_word and not prev_is_network_cjk:
            return True
        # Explicit version/dependency phrasing right after or on the same line
        if re.match(r"^\s*(?:or\s+(?:above|below)\b|版本|版|前后|及以上|以上|以下|正常)", after, re.I):
            if not prev_is_network_cjk:
                return True
        if re.search(r"\bCurrently,\s+[A-Za-z0-9_.-]+\s+is\s+$", left_on_line, re.I):
            return True
        line_text = text[line_start:line_end]
        if (
            LINE_VERSION_CONTEXT_RE.search(line_text)
            and not prev_is_network_cjk
            and not (prev_is_network_word and prev_word_match.group(1).lower() != "is")
        ):
            try:
                first_octet_ctx = int(matched.split(".", 1)[0])
            except ValueError:
                first_octet_ctx = 999
            if first_octet_ctx <= 49:
                return True
        try:
            first_octet = int(matched.split(".", 1)[0])
        except ValueError:
            first_octet = 999
        if 1 <= first_octet <= 49 and not prev_is_network_cjk:
            mod_name_match = re.search(r"(?:^|[\s、，,;/(\[（【`])([A-Za-z][A-Za-z0-9_.-]{1,32})\s+$", before)
            if mod_name_match and mod_name_match.group(1).lower() not in NON_MOD_NETWORK_WORDS:
                return True
    return False


COMMON_NETWORK_TLDS = frozenset(
    {
        "com", "net", "org", "cn", "io", "gg", "top", "me", "xyz", "co", "uk",
        "de", "jp", "ru", "fr", "au", "ca", "tv", "cc", "icu", "site", "fun",
        "vip", "pro", "dev", "app", "edu", "gov", "info", "biz", "online",
        "store", "tech", "cloud", "local", "lan", "internal", "mc", "play",
    }
)


class PrivacyService:
    def replace_path_preserve_diagnostic_name(self, match: re.Match[str]) -> str:
        raw = match.group(0)
        trimmed = raw.rstrip(".,;)]}")
        trailing = raw[len(trimmed) :]
        # Preserve non-PII Minecraft-relative directory structure (e.g. .minecraft/libraries/... or saves/<WORLD>/serverconfig/...)
        anchor_match = PRESERVED_MC_DIR_ANCHOR_RE.search(trimmed)
        if anchor_match:
            rel = anchor_match.group(0).lstrip("\\/").replace("\\", "/")
            # Mask custom world save folder name while keeping saves/<WORLD>/serverconfig/... diagnostic layout
            rel = SAVES_WORLD_NAME_RE.sub(r"\1<WORLD>\3", rel, count=1)
            # Only preserve when it ends with a diagnostic file/extension or known MC config/library directory
            parts_rel = [p for p in rel.split("/") if p]
            last_seg = parts_rel[-1] if parts_rel else ""
            if last_seg and (
                PRESERVED_BASENAME_EXT_RE.search(last_seg)
                or last_seg.lower() in {"mods", "config", "serverconfig", "libraries", "logs", "crash-reports", "saves", "bin"}
                or parts_rel[0].lower() == "runtime"
            ):
                if len(rel) > 120:
                    # Keep top MC anchor + final 2 path segments so long paths stay concise
                    rel = f"{parts_rel[0]}/.../{'/'.join(parts_rel[-2:])}" if len(parts_rel) >= 3 else rel[-120:]
                return f"<PATH>/{rel}{trailing}"
        parts = re.split(r"[\\/]+", trimmed)
        basename = parts[-1] if parts else ""
        if basename and PRESERVED_BASENAME_EXT_RE.search(basename):
            return f"<PATH>/{basename}{trailing}"
        return f"<PATH>{trailing}"

    def replace_ip_if_not_version(self, match: re.Match[str]) -> str:
        if is_likely_version_quad(match.string, match.start(), match.end()):
            return match.group(0)
        return "<IP>"

    def replace_host_port(self, match: re.Match[str]) -> str:
        raw = match.group(0)
        tld_raw = match.group(1) or ""
        tld_or_ext = tld_raw.lower()
        host_part = raw.rsplit(":", 1)[0]
        labels = host_part.split(".")
        low = raw.lower()
        if low.startswith(("net.minecraft", "net.minecraftforge", "net.neoforged", "com.mojang", "org.spongepowered", "cpw.mods")):
            return raw
        if tld_or_ext in CODE_OR_LOG_EXTENSIONS:
            return raw
        if "$" in raw:
            return raw
        # Known network TLDs (com, net, org, cn, cc, gg, ...) must always be redacted regardless of casing
        if tld_or_ext in COMMON_NETWORK_TLDS:
            return "<HOST>"
        # Java/Kotlin qualified class with line number: lowercase package labels + PascalCase class name (e.g. foo.bar.EventBus:312)
        if (
            len(labels) >= 2
            and all(lbl.islower() for lbl in labels[:-1])
            and tld_raw[0].isupper()
            and any(ch.islower() for ch in tld_raw)
        ):
            return raw
        # Java/Kotlin ClassName.methodName:lineNumber (e.g. com.example.MoyuanMesh.sword:39, MoyuanMesh.sword:39)
        if (
            len(labels) >= 2
            and tld_raw.islower()
            and labels[-2]
            and labels[-2][0].isupper()
            and any(ch.islower() for ch in labels[-2])
            and (
                all(lbl.islower() for lbl in labels[:-2])
                if len(labels) > 2
                else sum(1 for ch in labels[-2] if ch.isupper()) >= 2
            )
        ):
            return raw
        return "<HOST>"

    def replace_secret_kv(self, match: re.Match[str]) -> str:
        return f"{match.group(1)}{match.group(2)}{match.group(3)}<TOKEN>{match.group(5)}"

    def replace_auth_header(self, match: re.Match[str]) -> str:
        bearer = match.group(2) or ""
        return f"{match.group(1)}{bearer}<TOKEN>"

    def is_structured_key_context(self, text: str, start: int, end: int) -> bool:
        left = text[:start].rstrip()
        right = text[end:]
        if not re.match(r'^\s*["\']?\s*:', right):
            return False
        if not left:
            return True
        return bool(re.search(r'["\'{,\[\s]$', left))

    def looks_like_secret_token(self, token: str) -> bool:
        if len(token) < 24:
            return False

        has_lower = any(char.islower() for char in token)
        has_upper = any(char.isupper() for char in token)
        has_digit = any(char.isdigit() for char in token)
        has_symbol = any(char in "_-+/=" for char in token)

        # Lowercase snake_case identifiers and UPPER_SNAKE_CASE constants/error codes (e.g. EXCEPTION_ACCESS_VIOLATION)
        if re.fullmatch(r"[a-z][a-z0-9_]{23,}", token):
            return False
        if re.fullmatch(r"[A-Z][A-Z0-9_]{23,}", token):
            return False
        # Minecraft mod/shaderpack names like ComplementaryReimagined_r5 or ExampleMod_v12
        if re.fullmatch(r"[A-Za-z]{8,}_[rvRV]?\d{1,4}", token):
            return False
        # JVM internal class paths & bytecode method descriptors (e.g. dev/tr7zw/.../Class, FLcom/mojang/.../PoseStack, IILnet/minecraft/class_8000)
        if token.count("/") >= 2 and re.fullmatch(
            r"(?:[ZBCSIJFDV]*L)?[a-z][a-z0-9_]*(?:/[a-z][a-z0-9_]*)+/[A-Za-z0-9_$]+", token
        ):
            return False
        # Native JNI/JVM/C++ frame symbols and address offsets (e.g. JVM_LookupDefineClass+0x4a, Java_java_lang_ClassLoader_defineClass0)
        if re.fullmatch(r"(?:JVM_|JNI_|Java_|_ZN)[A-Za-z0-9_$:+]+", token):
            return False
        if re.search(r"\+0x[0-9a-fA-F]+$", token):
            return False
        # Native/JIT hex address offset ranges and memory maps in hs_err (e.g. 0x0000000013815819+0x59 or 0x0800-0x0900)
        if re.fullmatch(r"0x[0-9a-fA-F]+(?:[-+]0x[0-9a-fA-F]+)?", token):
            return False
        # Binary signal masks / pure bitmasks (e.g. 11100100110111111111111111111111)
        if re.fullmatch(r"[01]{16,}", token):
            return False
        # Diagnostic JVM flags and hs_err siginfo/signal fields (ExceptionCode=0x..., mask=..., MaxDirectMemorySize=...)
        if DIAGNOSTIC_KV_TOKEN_RE.match(token):
            return False
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{3,40}=(?:0x[0-9a-fA-F]+|[01]{16,}|\d+[kKmMgG]?|true|false)", token):
            return False
        if LOG_THREAD_PREFIX_TOKEN_RE.match(token):
            return False
        if not (has_digit or has_symbol):
            return False
        if has_lower and has_upper and has_digit:
            # Guard against long CamelCase/hyphenated names with a single trailing digit
            if sum(c.isdigit() for c in token) < 2 and "_" in token:
                return False
            return True
        if has_symbol and (has_upper or has_digit):
            if not (has_lower and has_digit):
                return False
            return sum(c.isdigit() for c in token) >= 3
        if has_lower and has_digit and len(token) >= 32 and token.count("_") <= 1 and token.count("-") <= 2:
            return True
        return False

    def replace_generic_token(self, match: re.Match[str]) -> str:
        token = match.group(1)
        start, end = match.start(1), match.end(1)
        src = match.string
        if self.is_structured_key_context(src, start, end):
            return token
        # Never redact JVM flags (-XX:..., -D..., -X...) or path/filename/package segments adjacent to '.' or '/' or '\\'
        prev_ch = src[start - 1] if start > 0 else ""
        next_ch = src[end] if end < len(src) else ""
        if prev_ch in {".", "/", "\\"} or next_ch in {".", "/", "\\"}:
            return token
        # Minecraft resource locations (e.g. namespace:animations/item_foo_123) and lowercase resource/file paths
        if prev_ch == ":" and re.search(r"[a-z0-9_.-]+:$", src[max(0, start - 32) : start]):
            if "/" in token or "_" in token:
                return token
        if "/" in token and re.fullmatch(r"[a-z0-9_.-]+(?:/[a-z0-9_.-]+)+", token):
            return token
        prefix_ctx = src[max(0, start - 6) : start]
        if re.search(r"(?:-XX:[-+]?|-D|-X)$", prefix_ctx):
            return token
        if self.looks_like_secret_token(token):
            return "<TOKEN>"
        return token

    def replace_email_if_not_mod_version(self, match: re.Match[str]) -> str:
        raw = match.group(0)
        domain = raw.split("@", 1)[1] if "@" in raw else ""
        if re.match(r"^\d+\.\d+", domain):
            return raw
        # Never treat mod/file naming with '@' + non-TLD file extension (e.g. 469216@2@8.jar or mod@1.json) as an email
        ext = domain.rsplit(".", 1)[-1].lower() if "." in domain else ""
        if ext in CODE_OR_LOG_EXTENSIONS:
            return raw
        if ext == "zip" and re.match(r"^\d+\.zip$", domain, re.I):
            return raw
        return "<EMAIL>"

    def replace_lan_ip_if_not_version(self, match: re.Match[str]) -> str:
        if is_likely_version_quad(match.string, match.start(), match.end()):
            return match.group(0)
        return "<LAN_IP>"

    def replace_jvm_prop_path(self, match: re.Match[str]) -> str:
        prop_prefix = match.group(1)
        raw_path = match.group(2) or match.group(3) or ""
        # Reuse path-preservation logic on the full path (even when it contains spaces)
        fake_match = re.match(r".*", raw_path)
        assert fake_match is not None
        return prop_prefix + self.replace_path_preserve_diagnostic_name(fake_match)

    def redact_text(self, text: str) -> str:
        if not text:
            return text
        out = str(text)
        out = JVM_PROP_PATH_RE.sub(self.replace_jvm_prop_path, out)
        out = WIN_PATH_RE.sub(self.replace_path_preserve_diagnostic_name, out)
        out = UNIX_PATH_RE.sub(self.replace_path_preserve_diagnostic_name, out)
        out = MC_UUID_PLAYER_RE.sub(r"\1 <USER>", out)
        out = USER_KV_RE.sub(r"\1=<USER>", out)
        out = LAN_IP_RE.sub(self.replace_lan_ip_if_not_version, out)
        out = IP_RE.sub(self.replace_ip_if_not_version, out)
        out = HOST_PORT_RE.sub(self.replace_host_port, out)
        out = EMAIL_RE.sub(self.replace_email_if_not_mod_version, out)
        out = UUID_RE.sub("<UUID>", out)
        out = SECRET_KV_RE.sub(self.replace_secret_kv, out)
        out = AUTH_HEADER_RE.sub(self.replace_auth_header, out)
        out = JWT_LIKE_RE.sub("<TOKEN>", out)
        out = GENERIC_TOKEN_RE.sub(self.replace_generic_token, out)
        return out

    def sanitize_for_persistence(self, text: str, limit: int = 4000) -> str:
        if not text:
            return ""
        clean = self.redact_text(text)
        if len(clean) > limit:
            return clean[:limit] + "...[truncated]"
        return clean

    def guard_for_llm(self, text: str) -> str:
        return self.redact_text(text)

    def guard_for_output(self, text: str) -> str:
        return self.redact_text(text)
