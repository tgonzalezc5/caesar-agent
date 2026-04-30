#!/usr/bin/env python3
"""Unit tests for the Exa backend in caesar.brave_search.BraveSearch.

These tests are fully mocked — no live API calls. They cover:
  * Backend selection: EXA_API_KEY auto-enables Exa when BRAVE_API_KEY is unset
  * Backend selection: explicit use_exa flag forces Exa
  * Brave-shaped reshape from typed exa_py Result objects
  * Description fallback cascade (highlights -> summary -> text)
  * x-exa-integration tracking header is set on the client
  * ImportError when exa-py is not installed surfaces a clear error
"""

import os
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from caesar.brave_search import BraveSearch, BraveSearchError
from caesar.caesar_config import CAESAR_CONFIG


def _make_agent(tmp_path: str) -> SimpleNamespace:
    """Minimal stand-in for the Caesar agent — BraveSearch only calls
    .get_log_dir() and .chat_completion() on it during search."""
    return SimpleNamespace(
        get_log_dir=lambda: tmp_path,
        chat_completion=lambda prompt: "shortened",
    )


def _exa_result(**kwargs):
    """Build a stand-in for an exa_py Result object. Result is read by
    attribute access in the production code, so SimpleNamespace matches
    the SDK's typed return shape closely enough for tests."""
    defaults = {
        "title": "Example Title",
        "url": "https://example.com/article",
        "published_date": "2025-01-15",
        "highlights": None,
        "summary": None,
        "text": None,
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def _exa_response(results):
    return SimpleNamespace(results=results)


@pytest.fixture
def search_config():
    """Config matching the BraveSearch defaults but with low retries so any
    exception path returns quickly."""
    config = dict(CAESAR_CONFIG["BraveSearch"])
    config["max_retries"] = 2
    config["retry_delay"] = 0
    config["num_results"] = 5
    return config


def test_exa_backend_auto_selected_when_only_exa_key_set(search_config, tmp_path):
    """When EXA_API_KEY is set and BRAVE_API_KEY is not, Exa should be picked
    over the DDGS fallback."""
    with patch.dict(os.environ, {"EXA_API_KEY": "test-key"}, clear=False):
        os.environ.pop("BRAVE_API_KEY", None)
        agent = _make_agent(str(tmp_path))
        bs = BraveSearch(agent, config=search_config)
        assert bs.use_exa is True
        assert bs.use_ddgs is False
        assert bs.exa_api_key == "test-key"


def test_use_exa_flag_forces_exa_even_without_env(search_config, tmp_path):
    """Setting use_exa=True in config should force the Exa backend."""
    config = dict(search_config)
    config["use_exa"] = True
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("BRAVE_API_KEY", None)
        os.environ.pop("EXA_API_KEY", None)
        agent = _make_agent(str(tmp_path))
        bs = BraveSearch(agent, config=config)
        assert bs.use_exa is True


def test_brave_takes_precedence_over_exa_when_both_keys_set(search_config, tmp_path):
    """When BRAVE_API_KEY is set, the Brave backend should still win — Exa
    only auto-enables in the absence of a Brave key."""
    with patch.dict(os.environ,
                    {"BRAVE_API_KEY": "brave-key", "EXA_API_KEY": "exa-key"},
                    clear=False):
        agent = _make_agent(str(tmp_path))
        bs = BraveSearch(agent, config=search_config)
        assert bs.use_exa is False
        assert bs.use_ddgs is False


def test_exa_search_reshapes_to_brave_format(search_config, tmp_path):
    """Exa results should be reshaped to the Brave-shaped dict the rest of
    the pipeline consumes."""
    config = dict(search_config)
    config["use_exa"] = True

    fake_results = [
        _exa_result(
            title="Caesar Agent Paper",
            url="https://arxiv.org/abs/2604.20855",
            highlights=["Caesar scored 25.29/30", "beat Gemini 3 by 3 points"],
            published_date="2026-01-15",
        ),
        _exa_result(
            title="Deep Research Comparison",
            url="https://example.com/compare",
            summary="A summary of deep research agents.",
            published_date="2026-02-01",
        ),
    ]

    fake_client = MagicMock()
    fake_client.headers = {}
    fake_client.search_and_contents.return_value = _exa_response(fake_results)

    with patch.dict(os.environ, {"EXA_API_KEY": "test-key"}, clear=False):
        os.environ.pop("BRAVE_API_KEY", None)
        # Mock at the source module — exa_py is imported lazily inside the
        # method body, so the consuming module's namespace won't have it bound.
        with patch("exa_py.Exa", return_value=fake_client):
            agent = _make_agent(str(tmp_path))
            bs = BraveSearch(agent, config=config)
            result = bs._search_exa_with_retry("caesar agent")

    assert "web" in result
    assert "results" in result["web"]
    assert len(result["web"]["results"]) == 2

    first = result["web"]["results"][0]
    assert first["title"] == "Caesar Agent Paper"
    assert first["url"] == "https://arxiv.org/abs/2604.20855"
    assert "Caesar scored" in first["description"]
    assert first["page_age"] == "2026-01-15"

    second = result["web"]["results"][1]
    assert second["description"] == "A summary of deep research agents."

    assert fake_client.headers["x-exa-integration"] == "caesar-agent"
    fake_client.search_and_contents.assert_called_once()


def test_description_cascade_highlights_then_summary_then_text():
    """The cascade should prefer highlights, then summary, then truncated text."""
    r_highlights = _exa_result(
        highlights=["one", "two"], summary="should not be used", text="ignored")
    assert "one ... two" == BraveSearch._exa_extract_description(r_highlights)

    r_summary = _exa_result(summary="summary only", text="should be ignored")
    assert "summary only" == BraveSearch._exa_extract_description(r_summary)

    r_text = _exa_result(text="just the body text")
    assert BraveSearch._exa_extract_description(r_text).startswith("just the body")

    r_empty = _exa_result()
    assert BraveSearch._exa_extract_description(r_empty) == ""


def test_exa_backend_disabled_when_no_keys_or_flag(search_config, tmp_path):
    """No BRAVE/EXA keys and no flag -> falls back to DDGS, not Exa."""
    config = dict(search_config)
    config["use_ddgs"] = False
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("BRAVE_API_KEY", None)
        os.environ.pop("EXA_API_KEY", None)
        agent = _make_agent(str(tmp_path))
        bs = BraveSearch(agent, config=config)
        assert bs.use_exa is False
        assert bs.use_ddgs is True


def test_exa_missing_package_raises_clear_error(search_config, tmp_path):
    """If exa-py isn't installed, the user gets an actionable error instead
    of a bare ImportError."""
    config = dict(search_config)
    config["use_exa"] = True

    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("BRAVE_API_KEY", None)
        os.environ.pop("EXA_API_KEY", None)
        agent = _make_agent(str(tmp_path))
        bs = BraveSearch(agent, config=config)

        # Force the lazy `from exa_py import Exa` to fail.
        with patch.dict(sys.modules, {"exa_py": None}):
            with pytest.raises(BraveSearchError, match="exa-py"):
                bs._search_exa_with_retry("anything")
