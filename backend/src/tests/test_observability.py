"""Tests for Sentry error tracking.

Sentry is optional. These tests verify init_sentry() returns False (no-op) when
SENTRY_DSN is unset or the SDK is missing, returns True and initialises with the
right context when both are present, and that set_request_context() is a safe
no-op until Sentry is active. The sentry-sdk package is never required to run
the suite — it's swapped for a MagicMock.
"""
from unittest.mock import MagicMock

import pytest

import api.observability as obs


@pytest.fixture(autouse=True)
def _reset_initialised():
    """Each test starts with Sentry considered un-initialised."""
    obs._initialized = False
    yield
    obs._initialized = False


class TestInitSentry:
    def test_returns_false_when_no_dsn(self, monkeypatch):
        monkeypatch.delenv("SENTRY_DSN", raising=False)
        assert obs.init_sentry() is False

    def test_returns_false_when_sdk_missing(self, monkeypatch):
        monkeypatch.setenv("SENTRY_DSN", "https://abc@o0.ingest.sentry.io/1")
        monkeypatch.setattr(obs, "sentry_sdk", None)
        assert obs.init_sentry() is False

    def test_initialises_when_dsn_and_sdk_present(self, monkeypatch):
        monkeypatch.setenv("SENTRY_DSN", "https://abc@o0.ingest.sentry.io/1")
        monkeypatch.setenv("APP_ENV", "production")
        fake = MagicMock()
        monkeypatch.setattr(obs, "sentry_sdk", fake)
        monkeypatch.setattr(obs, "FastApiIntegration", MagicMock())
        monkeypatch.setattr(obs, "StarletteIntegration", MagicMock())

        assert obs.init_sentry() is True
        assert fake.init.called
        kwargs = fake.init.call_args.kwargs
        assert kwargs["dsn"].startswith("https://")
        assert kwargs["environment"] == "production"
        assert kwargs["send_default_pii"] is False  # no PII by default


class TestSetRequestContext:
    def test_noop_when_not_initialised(self, monkeypatch):
        # Even with an SDK present, do nothing until init_sentry() has run.
        monkeypatch.setattr(obs, "sentry_sdk", MagicMock())
        obs._initialized = False
        obs.set_request_context(request_id="r1", user_email="a@b.com")  # must not raise

    def test_sets_tags_and_user_when_initialised(self, monkeypatch):
        fake = MagicMock()
        scope = MagicMock()
        fake.get_current_scope.return_value = scope
        monkeypatch.setattr(obs, "sentry_sdk", fake)
        obs._initialized = True

        obs.set_request_context(request_id="r1", user_email="a@b.com")

        scope.set_tag.assert_any_call("request_id", "r1")
        scope.set_user.assert_called_once_with({"email": "a@b.com"})

    def test_skips_user_when_email_missing(self, monkeypatch):
        fake = MagicMock()
        scope = MagicMock()
        fake.get_current_scope.return_value = scope
        monkeypatch.setattr(obs, "sentry_sdk", fake)
        obs._initialized = True

        obs.set_request_context(request_id="r1", user_email=None)

        scope.set_tag.assert_any_call("request_id", "r1")
        scope.set_user.assert_not_called()
