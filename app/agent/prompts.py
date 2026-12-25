"""Load the system prompt from prompts/<PROMPT_VERSION>/system.txt."""

from __future__ import annotations

from app.config import ROOT_DIR, Settings, get_settings


def load_system_prompt(settings: Settings | None = None) -> str:
    """Read the prompt file each call so edits apply without a code change."""
    settings = settings or get_settings()
    version = (settings.prompt_version or "v1").strip() or "v1"
    if "/" in version or "\\" in version or ".." in version:
        raise ValueError("PROMPT_VERSION must be a folder name like v1")
    path = ROOT_DIR / "prompts" / version / "system.txt"
    if not path.is_file():
        raise FileNotFoundError(
            f"No system prompt at {path}. Add prompts/{version}/system.txt "
            "or set PROMPT_VERSION to a folder that exists."
        )
    return path.read_text(encoding="utf-8")
