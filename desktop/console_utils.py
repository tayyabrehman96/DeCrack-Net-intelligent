"""Windows-safe console output (Gradio worker threads use cp1252 by default)."""

from __future__ import annotations

import builtins
import sys

_ASCII_REPLACEMENTS = (
    ("\u2713", "[OK]"),
    ("\u2717", "[X]"),
    ("\u26a0\ufe0f", "[WARN]"),
    ("\u26a0", "[WARN]"),
    ("\u2192", "->"),
    ("\u2013", "-"),
    ("\u2014", "-"),
)

_ORIGINAL_PRINT = builtins.print
_PATCHED = False


def configure_stdio() -> None:
    """Force UTF-8 stdout/stderr on Windows (main + Gradio threads)."""
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def safe_str(text: object) -> str:
    s = str(text)
    for old, new in _ASCII_REPLACEMENTS:
        s = s.replace(old, new)
    if sys.platform == "win32":
        try:
            enc = getattr(sys.stdout, "encoding", None) or "utf-8"
            s.encode(enc)
        except (UnicodeEncodeError, AttributeError, TypeError):
            s = s.encode("ascii", errors="replace").decode("ascii")
    return s


def _write_stream(stream, text: str, end: str = "\n") -> None:
    msg = text + end
    try:
        stream.write(msg)
        stream.flush()
    except UnicodeEncodeError:
        if hasattr(stream, "buffer"):
            stream.buffer.write(msg.encode("ascii", errors="replace"))
            stream.buffer.flush()
        else:
            _ORIGINAL_PRINT(msg.encode("ascii", errors="replace").decode("ascii"))


def safe_print(*args, **kwargs) -> None:
    configure_stdio()
    text = " ".join(safe_str(a) for a in args)
    end = kwargs.get("end", "\n")
    stream = kwargs.get("file") or sys.stdout
    _write_stream(stream, text, end=end)


def patch_builtin_print() -> None:
    """Replace builtins.print on Windows so Gradio threads never hit cp1252."""
    global _PATCHED
    if _PATCHED or sys.platform != "win32":
        return

    def _patched_print(*args, **kwargs):
        stream = kwargs.pop("file", None) or sys.stdout
        end = kwargs.pop("end", "\n")
        sep = kwargs.pop("sep", " ")
        text = sep.join(safe_str(a) for a in args)
        _write_stream(stream, text, end=end)

    builtins.print = _patched_print
    _PATCHED = True


# Auto-patch on import (must import console_utils before config on Windows)
configure_stdio()
patch_builtin_print()
