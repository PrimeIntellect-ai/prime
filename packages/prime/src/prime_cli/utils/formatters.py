import re
from typing import Any, Dict, List, Optional, Union

ANSI_ESCAPE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
_TERMINAL_ESCAPE = re.compile(
    r"(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c|$)"
    r"|(?:\x1b[PX^_]|[\x90\x98\x9e\x9f])[^\x1b\x9c]*(?:\x1b\\|\x9c|$)"
    r"|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"
    r"|\x1b[ -/]*[@-~]"
)
_CONTROL_CHARS_MULTILINE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_CONTROL_CHARS_SINGLELINE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def strip_ansi(text: str) -> str:
    """Remove ANSI escape codes from text."""
    return ANSI_ESCAPE.sub("", text)


def sanitize_terminal_text(text: str, *, allow_newlines: bool = False) -> str:
    """Strip ANSI CSI/OSC/ESC sequences and C0/C1 control characters."""
    cleaned = _TERMINAL_ESCAPE.sub("", text)
    if allow_newlines:
        return _CONTROL_CHARS_MULTILINE.sub("", cleaned)
    return _CONTROL_CHARS_SINGLELINE.sub("", cleaned)


def obfuscate_env_vars(env_vars: Dict[str, Any]) -> Dict[str, str]:
    """Obfuscate environment variable values for display."""
    obfuscated: Dict[str, str] = {}
    for key, value in env_vars.items():
        str_value = str(value)  # Ensure value is a string
        if len(str_value) <= 3:
            obfuscated[key] = "*" * len(str_value)
        else:
            obfuscated[key] = str_value[:2] + "*" * (len(str_value) - 4) + str_value[-2:]
    return obfuscated


def obfuscate_secrets(secrets: Dict[str, Any]) -> Dict[str, str]:
    """Obfuscate secret values completely for display (keys only, all values as ***)."""
    obfuscated: Dict[str, str] = {}
    for key in secrets.keys():
        obfuscated[key] = "***"
    return obfuscated


def format_ip_display(ip: Optional[Union[str, List[str]]]) -> str:
    """Format IP address(es) for display, handling both single and list cases."""
    if not ip:
        return "N/A"
    if isinstance(ip, list):
        return ", ".join(ip) if ip else "N/A"
    return str(ip)


def format_usd(value: float) -> str:
    """Format a USD amount with sub-cent precision when the value is tiny.

    Used by `prime train usage` and `prime wallet` for table cells. Zero
    renders as `$0.00` (a real value, not "missing"); values below a cent
    render with extra decimals so they don't collapse to `$0.00`.
    """
    if value == 0:
        return "$0.00"
    if abs(value) < 0.01:
        return f"${value:.4f}"
    return f"${value:.2f}"


def format_price_per_mtok(value: Any) -> str:
    """Format USD per 1M tokens for display, trimming trailing zeros."""
    if value is None:
        return ""
    try:
        f = float(value)
        return f"${f:.6f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return str(value)


def format_resources(cpu_cores: float, memory_gb: float, gpu_count: int = 0) -> str:
    """Format resource specifications as compact string."""
    resources = f"{cpu_cores:g}CPU/{memory_gb:g}GB"
    if gpu_count > 0:
        resources += f"/{gpu_count}GPU"
    return resources


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format."""
    if size_bytes >= 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024 * 1024):.1f} GB"
    elif size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    elif size_bytes >= 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes} bytes"
