"""
Runtime helpers for the template bot: environment validation, startup/result
banners, and suppression of noisy upstream warnings.

Kept separate from main.py so that file can focus on the bot's forecasting
logic. main_with_no_framework.py keeps its own inline copies on purpose --
it's meant to be a single-file reference implementation.
"""
from __future__ import annotations

import logging
import os
import sys
import warnings
from typing import Any, Sequence


# Placeholder values shipped in .env.template. If a real env var still equals
# one of these the user forgot to replace it; we'd rather fail loudly here than
# inside the SDK three layers down.
_PLACEHOLDER_ENV_VALUES = {
    "1234567890",
    "REPLACE_ME",
    "your-token-here",
    "your-api-key-here",
}


def _is_real_env(name: str) -> bool:
    val = os.getenv(name)
    return bool(val and val.strip() and val.strip() not in _PLACEHOLDER_ENV_VALUES)


def has_openrouter_key() -> bool:
    """Return True if a valid OPENROUTER_API_KEY is configured."""
    return _is_real_env("OPENROUTER_API_KEY")


def has_vertex_ai_credentials() -> bool:
    """
    Return True if Google Cloud Vertex AI credentials are configured
    (either VERTEXAI_API_KEY + VERTEXAI_PROJECT, or service account/ADC env vars).
    """
    has_api_key_mode = _is_real_env("VERTEXAI_API_KEY") and _is_real_env(
        "VERTEXAI_PROJECT"
    )
    has_adc_mode = _is_real_env("VERTEXAI_PROJECT") and (
        _is_real_env("VERTEXAI_CREDENTIALS")
        or _is_real_env("GOOGLE_APPLICATION_CREDENTIALS")
    )
    return has_api_key_mode or has_adc_mode


_VERTEX_API_KEY_PATCHED = False


def configure_vertex_ai_if_needed() -> None:
    """
    Bridge LiteLLM's `vertex_ai/` provider to support `VERTEXAI_API_KEY`
    (Google Cloud Vertex AI API Key via `x-goog-api-key` header) when
    OAuth2 service-account JSON (`VERTEXAI_CREDENTIALS`) is not used.
    """
    global _VERTEX_API_KEY_PATCHED
    if _VERTEX_API_KEY_PATCHED:
        return

    try:
        from litellm.llms.vertex_ai.count_tokens.handler import (
            VertexAITokenCounter,
        )
        from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
    except ImportError:
        return

    orig_ensure_async = VertexBase._ensure_access_token_async
    orig_ensure_sync = VertexBase._ensure_access_token
    orig_validate_env = VertexAITokenCounter.validate_environment

    async def _patched_ensure_access_token_async(
        self: Any,
        credentials: Any,
        project_id: str | None,
        custom_llm_provider: Any,
    ) -> tuple[Any, str]:
        api_key = os.getenv("VERTEXAI_API_KEY", "").strip()
        if (
            custom_llm_provider != "gemini"
            and not credentials
            and api_key
            and api_key not in _PLACEHOLDER_ENV_VALUES
        ):
            resolved_project = (
                project_id or os.getenv("VERTEXAI_PROJECT", "").strip()
            )
            return {"x-goog-api-key": api_key}, resolved_project
        return await orig_ensure_async(
            self,
            credentials=credentials,
            project_id=project_id,
            custom_llm_provider=custom_llm_provider,
        )

    def _patched_ensure_access_token(
        self: Any,
        credentials: Any,
        project_id: str | None,
        custom_llm_provider: Any,
    ) -> tuple[Any, str]:
        api_key = os.getenv("VERTEXAI_API_KEY", "").strip()
        if (
            custom_llm_provider != "gemini"
            and not credentials
            and api_key
            and api_key not in _PLACEHOLDER_ENV_VALUES
        ):
            resolved_project = (
                project_id or os.getenv("VERTEXAI_PROJECT", "").strip()
            )
            return {"x-goog-api-key": api_key}, resolved_project
        return orig_ensure_sync(
            self,
            credentials=credentials,
            project_id=project_id,
            custom_llm_provider=custom_llm_provider,
        )

    async def _patched_validate_environment(
        self: Any, *args: Any, **kwargs: Any
    ) -> tuple[dict[str, Any], str]:
        headers, api_base = await orig_validate_env(self, *args, **kwargs)
        api_key = os.getenv("VERTEXAI_API_KEY", "").strip()
        if api_key and api_key not in _PLACEHOLDER_ENV_VALUES:
            headers = {"x-goog-api-key": api_key}
        return headers, api_base

    VertexBase._ensure_access_token_async = _patched_ensure_access_token_async  # type: ignore[method-assign]
    VertexBase._ensure_access_token = _patched_ensure_access_token  # type: ignore[method-assign]
    VertexAITokenCounter.validate_environment = _patched_validate_environment  # type: ignore[method-assign]
    _VERTEX_API_KEY_PATCHED = True


def silence_noisy_dependencies() -> None:
    """
    Quiet warnings from transitive deps that fire on import and confuse new
    users. Must be called *before* importing forecasting_tools.
    """
    warnings.filterwarnings(
        "ignore", message=r".*does not support cost tracking.*"
    )
    logging.getLogger("forecasting_tools.ai_models.model_tracker").setLevel(
        logging.ERROR
    )
    # Streamlit installs its own logger hierarchy; suppress via its own API.
    try:
        from streamlit.logger import set_log_level

        set_log_level("error")
    except ImportError:
        pass
    # LiteLLM is verbose at INFO; its WARNING level is enough for us.
    litellm_logger = logging.getLogger("LiteLLM")
    litellm_logger.setLevel(logging.ERROR)
    litellm_logger.propagate = False
    configure_vertex_ai_if_needed()


def check_environment(strict: bool = True) -> None:
    """
    Verify METACULUS_TOKEN and at least one LLM provider (OpenRouter, Vertex AI,
    OpenAI, or Anthropic) are set. On failure with strict=True, exits the
    process with a non-zero status.
    """
    configure_vertex_ai_if_needed()
    problems: list[str] = []

    if not _is_real_env("METACULUS_TOKEN"):
        problems.append(
            "METACULUS_TOKEN is missing or still a placeholder. "
            "Get one at https://www.metaculus.com/futureeval/participate/"
        )

    has_standard_llm_key = any(
        _is_real_env(k)
        for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")
    )
    has_llm_key = has_standard_llm_key or has_vertex_ai_credentials()
    if not has_llm_key:
        problems.append(
            "No LLM credentials set. Set OPENROUTER_API_KEY, Vertex AI "
            "(VERTEXAI_API_KEY + VERTEXAI_PROJECT), OPENAI_API_KEY, or "
            "ANTHROPIC_API_KEY."
        )

    if problems:
        print("❌  Setup problems:")
        for p in problems:
            print(f"    • {p}")
        if strict:
            sys.exit(1)


def print_startup_banner(run_mode: str, will_publish: bool) -> None:
    publish = "publish=yes" if will_publish else "publish=no (dry run)"
    print(f"🤖  Running mode={run_mode}, {publish}\n")


def print_run_summary_banner(
    forecast_reports: Sequence[Any],
    will_publish: bool,
    tournament_url: str | None = None,
) -> None:
    """
    End-of-run summary printed via print() (not logger) so it survives log
    filtering. Shows count, per-question URLs, and any failure tracebacks.
    If tournament_url is given, it's included as a footer link.
    """
    # Lazy import so this module is usable in contexts where forecasting_tools
    # isn't installed (e.g. unit tests of the banner format).
    from forecasting_tools import ForecastReport

    valid = [r for r in forecast_reports if isinstance(r, ForecastReport)]
    exceptions = [r for r in forecast_reports if isinstance(r, BaseException)]
    banner = "=" * 80

    print()
    print(banner)

    if not forecast_reports:
        print("ℹ️   No new questions to forecast on this run.")
        print(banner)
        print()
        return

    if valid and not exceptions:
        verb = "submitted" if will_publish else "produced (dry run)"
        print(f"🎉  Bot {verb} {len(valid)} forecast(s).")
    elif valid and exceptions:
        print(
            f"⚠️   Partial — {len(valid)} succeeded, {len(exceptions)} failed."
        )
    else:
        print(f"❌  All {len(exceptions)} attempt(s) failed.")

    if valid:
        print()
        for r in valid:
            note = f"  (with {len(r.errors)} minor error(s))" if r.errors else ""
            print(f"  ✅ {r.question.page_url}{note}")
        if will_publish and tournament_url:
            print(f"\n  Tournament: {tournament_url}")

    if exceptions:
        print()
        for exc in exceptions:
            msg = str(exc)
            if len(msg) > 200:
                msg = msg[:200] + "..."
            print(f"  ❌ {type(exc).__name__}: {msg}")

    print(banner)
    print()
