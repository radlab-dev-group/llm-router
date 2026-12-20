from unittest.mock import Mock, PropertyMock, patch

import pytest
import redis
from flask import Flask, request

from llm_router_api.core.auth.middleware import AuthMiddleware


@pytest.fixture
def app():
    return Flask(__name__)


@pytest.fixture
def mock_store():
    return Mock()


@pytest.fixture
def mock_limiter():
    return Mock()


@pytest.fixture
def middleware(mock_store, mock_limiter):
    return AuthMiddleware(
        key_store=mock_store,
        rate_limiter=mock_limiter,
        perm_engine=Mock(),
        auth_config={
            "auth_failure_limit": 5,
            "public_endpoints": "/health,/metrics",
        },
    )


def test_missing_key_redis_unavailable(app, middleware, mock_limiter):
    """Redis failure must not change missing-key response from 401 to 500."""

    mock_limiter.is_allowed.side_effect = redis.exceptions.ConnectionError(
        "Redis unavailable"
    )

    with patch.object(
        AuthMiddleware, "logger", new_callable=PropertyMock
    ) as mock_logger:
        with app.test_request_context("/api/ping"):
            result = middleware.get_auth_result(request)

    assert result.allowed is False
    assert result.status_code == 401
    assert result.reason == "missing_key"

    mock_limiter.is_allowed.assert_called_once_with(
        key_id="__auth_fail__",
        ip="unknown",
        limit=5,
    )

    mock_logger.return_value.warning.assert_called_once()


def test_invalid_key_redis_unavailable(app, middleware, mock_limiter, mock_store):
    """An invalid API key must still be rejected when Redis is unavailable."""

    mock_store.get_key_by_plain_sync.return_value = None

    mock_limiter.is_allowed.side_effect = redis.exceptions.ConnectionError(
        "Redis unavailable"
    )

    with patch.object(AuthMiddleware, "logger", new_callable=PropertyMock):
        with app.test_request_context(
            "/api/ping",
            headers={"Authorization": "Bearer invalid-key"},
        ):
            result = middleware.get_auth_result(request)

    assert result.allowed is False
    assert result.status_code == 401
    assert result.reason == "invalid_key"

    mock_store.get_key_by_plain_sync.assert_called_once_with("invalid-key")


def test_auth_failure_rate_limit_exceeded(app, middleware, mock_limiter):
    """Normal rate limiting must still return 429."""

    mock_limiter.is_allowed.return_value = Mock(
        allowed=False,
        retry_after=60,
    )

    with app.test_request_context("/api/ping"):
        result = middleware.get_auth_result(request)

    assert result.allowed is False
    assert result.status_code == 429
    assert result.reason == "rate_limit"
    assert result.headers["Retry-After"] == "60"


def test_auth_failure_within_limit(app, middleware, mock_limiter):
    """Failed authentication within the throttle limit returns 401."""

    mock_limiter.is_allowed.return_value = Mock(
        allowed=True,
        remaining=4,
    )

    with app.test_request_context("/api/ping"):
        result = middleware.get_auth_result(request)

    assert result.allowed is False
    assert result.status_code == 401
    assert result.reason == "missing_key"


def test_public_endpoint_without_redis(app, middleware, mock_limiter):
    """Public endpoints must bypass authentication."""

    mock_limiter.is_allowed.side_effect = redis.exceptions.ConnectionError(
        "Redis unavailable"
    )

    with app.test_request_context("/health"):
        result = middleware.get_auth_result(request)

    assert result.allowed is True
    assert result.status_code == 200
    assert result.reason == "public_endpoint"

    mock_limiter.is_allowed.assert_not_called()
