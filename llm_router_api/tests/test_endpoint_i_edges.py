"""
The edges of the endpoint base classes: the flag-wired init of the secure
section, the audit/masking/guardrail machinery, the Prometheus guards, the
response/normalizer helpers and the ``run_ep`` lifecycle branches the e2e
tests do not walk (the base ``NotImplementedError``, the re-raise arms, the
timeout 504 and the provider release in ``finally``).
"""

from __future__ import annotations

import importlib
import json
import os
import time

os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

from types import SimpleNamespace  # noqa: E402
from unittest import mock  # noqa: E402

import pytest  # noqa: E402
from flask import Flask  # noqa: E402

import llm_router_api.endpoints.endpoint_i as ep_mod  # noqa: E402
from llm_router_api.core.errors import NoProviderAvailable  # noqa: E402
from llm_router_api.endpoints.endpoint_i import (  # noqa: E402
    EndpointI,
    EndpointWithHttpRequestI,
)


class _DummyEndpoint(EndpointWithHttpRequestI):
    """Minimal concrete endpoint with the whole secure-section machinery."""

    def __init__(self, **kwargs):
        kwargs.setdefault("ep_name", "dummy_ep")
        kwargs.setdefault("api_types", ["openai"])
        kwargs.setdefault("model_handler", None)
        super().__init__(**kwargs)
        self.REQUIRED_ARGS = None

    def prepare_payload(self, params):
        return params


def _provider(name="m1", api_type="openai", tool_calling=False):
    return SimpleNamespace(
        id="prov-1",
        name=name,
        api_type=api_type,
        api_host="http://prov.local",
        model_path=name,
        tool_calling=tool_calling,
        fake=False,
        as_dict=lambda: {"name": name},
    )


_UNSET = object()


def _handler(provider=_UNSET, **overrides):
    fields = {
        "get_model_provider": mock.Mock(
            return_value=_provider() if provider is _UNSET else provider
        ),
        "put_model_provider": mock.Mock(),
        "api_model_config": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestSecureInitFlags:
    def test_every_flag_wires_its_machine(self, monkeypatch):
        monkeypatch.setattr(ep_mod, "USE_PROMETHEUS", True)
        monkeypatch.setattr(ep_mod, "FORCE_MASKING", True)
        monkeypatch.setattr(ep_mod, "MASKING_STRATEGY_PIPELINE", [])
        monkeypatch.setattr(ep_mod, "MASKING_WITH_AUDIT", True)
        monkeypatch.setattr(ep_mod, "FORCE_GUARDRAIL_REQUEST", True)
        monkeypatch.setattr(ep_mod, "GUARDRAIL_STRATEGY_PIPELINE_REQUEST", [])
        monkeypatch.setattr(ep_mod, "GUARDRAIL_WITH_AUDIT_REQUEST", True)
        monkeypatch.setattr(ep_mod, "FORCE_GUARDRAIL_RESPONSE", True)
        monkeypatch.setattr(ep_mod, "GUARDRAIL_STRATEGY_PIPELINE_RESPONSE", [])
        monkeypatch.setattr(ep_mod, "GUARDRAIL_WITH_AUDIT_RESPONSE", True)
        ep = _DummyEndpoint()
        assert ep._metrics is not None
        assert ep._masker_pipeline is not None
        assert ep._mask_auditor is not None
        assert ep._guardrails_pipeline_request is not None
        assert ep._guardrail_auditor_request is not None
        assert ep._guardrails_pipeline_response is not None
        assert ep._guardrail_auditor_response is not None

    def test_prepare_masker_pipeline_is_idempotent(self):
        ep = _DummyEndpoint()
        ep._prepare_masker_pipeline(plugins=[])
        first = ep._masker_pipeline
        ep._prepare_masker_pipeline(plugins=["other"])
        assert ep._masker_pipeline is first

    def test_prepare_guardrails_is_idempotent_per_direction(self):
        ep = _DummyEndpoint()
        ep._prepare_guardrails_pipeline(plugins=[], for_response_mode=False)
        request = ep._guardrails_pipeline_request
        ep._prepare_guardrails_pipeline(plugins=["x"], for_response_mode=False)
        assert ep._guardrails_pipeline_request is request
        ep._prepare_guardrails_pipeline(plugins=[], for_response_mode=True)
        response = ep._guardrails_pipeline_response
        ep._prepare_guardrails_pipeline(plugins=["x"], for_response_mode=True)
        assert ep._guardrails_pipeline_response is response


class TestMasking:
    def test_payload_none(self):
        ep = _DummyEndpoint()
        assert ep._do_masking_if_needed(None) == ({}, {})

    def test_anonymize_masks_and_audits(self, monkeypatch):
        monkeypatch.setattr(ep_mod, "MASKING_WITH_AUDIT", True)
        ep = _DummyEndpoint()
        ep._mask_auditor = mock.Mock()
        ep._metrics = mock.Mock()
        monkeypatch.setattr(
            ep,
            "_mask_whole_payload",
            lambda payload, algorithms=None: ({"masked": True}, {"k": "v"}),
        )
        masked, mappings = ep._do_masking_if_needed({"anonymize": True})
        assert masked == {"masked": True}
        assert mappings == {"k": "v"}
        ep._metrics.inc_masker_incident.assert_called_once()
        ep._mask_auditor.add_log.assert_called_once()

    def test_mask_whole_payload_builds_the_pipeline(self):
        ep = _DummyEndpoint()
        masked, mappings = ep._mask_whole_payload({"text": "hi"}, algorithms=[])
        assert masked == {"text": "hi"}
        assert mappings == {}


class TestEndAuditLog:
    def test_every_exit(self):
        ep = _DummyEndpoint()
        # no auditor at all: silent
        ep._end_audit_log_if_needed(
            payload={},
            mappings={},
            audit_log={"x": 1},
            auditor=None,
            force_end=False,
        )
        # no log, no force: silent
        ep._end_audit_log_if_needed(
            payload={},
            mappings={},
            audit_log=None,
            auditor=mock.Mock(),
            force_end=False,
        )
        # no log, forced: loud
        with pytest.raises(RuntimeError, match="Cannot end audit"):
            ep._end_audit_log_if_needed(
                payload={},
                mappings={},
                audit_log=None,
                auditor=mock.Mock(),
                force_end=True,
            )
        # unchanged payload: nothing to report
        auditor = mock.Mock()
        log = {"begin": {"payload": {"a": 1}}}
        ep._end_audit_log_if_needed(
            payload={"a": 1},
            mappings={},
            audit_log=log,
            auditor=auditor,
            force_end=False,
        )
        auditor.add_log.assert_not_called()
        # forced: reported even when nothing changed
        ep._end_audit_log_if_needed(
            payload={"a": 1},
            mappings={"m": 1},
            audit_log=log,
            auditor=auditor,
            force_end=True,
        )
        auditor.add_log.assert_called_once()


class TestGuardrailSafe:
    def test_unsafe_records_audit_and_metric(self, monkeypatch):
        monkeypatch.setattr(ep_mod, "GUARDRAIL_WITH_AUDIT_REQUEST", True)
        ep = _DummyEndpoint()
        ep._guardrails_pipeline_request = SimpleNamespace(
            apply=lambda payload: (False, "blocked by rule")
        )
        ep._guardrail_auditor_request = mock.Mock()
        ep._metrics = mock.Mock()
        assert ep._is_request_guardrail_safe({"x": 1}) is False
        ep._guardrail_auditor_request.add_log.assert_called_once()
        ep._metrics.inc_guardrail_incident.assert_called_once()

    def test_no_pipeline_short_circuits(self):
        ep = _DummyEndpoint()
        assert ep._is_request_guardrail_safe({"x": 1}) is True


class TestEndpointIHelpers:
    def test_base_run_ep_is_not_implemented(self):
        ep = _DummyEndpoint()
        with pytest.raises(NotImplementedError):
            EndpointI.run_ep(ep, params={})

    def test_api_types_required(self):
        with pytest.raises(RuntimeError, match="api type is required"):
            _DummyEndpoint(api_types=None)

    def test_unknown_api_type(self):
        with pytest.raises(RuntimeError, match="Supported api types"):
            _DummyEndpoint(api_types=["not_a_type"])

    def test_method_must_be_known(self):
        ep = _DummyEndpoint()
        with pytest.raises(ValueError, match="Unknown method"):
            ep._check_method_is_allowed(method="PATCH")

    def test_model_name_required(self):
        ep = _DummyEndpoint()
        with pytest.raises(ValueError, match="is required"):
            ep._model_name_from_params_or_model(params={})

    def test_get_model_provider_guards(self):
        # no handler at all
        ep = _DummyEndpoint()
        with pytest.raises(RuntimeError, match="Model handler"):
            ep.get_model_provider(params={"model": "m1"})
        # no model name in the payload
        ep2 = _DummyEndpoint(model_handler=_handler())
        with pytest.raises(ValueError):
            ep2.get_model_provider(params={})
        # the handler answers None: the whole chain is exhausted
        ep3 = _DummyEndpoint(model_handler=_handler(provider=None))
        with pytest.raises(NoProviderAvailable):
            ep3.get_model_provider(params={"model": "m1"})


class TestUtilsPipeline:
    def test_init_wires_the_pipeline(self, monkeypatch):
        monkeypatch.setattr(ep_mod, "UTILS_PLUGINS_PIPELINE", ["x"])
        monkeypatch.setattr(
            ep_mod,
            "UtilsPipeline",
            lambda plugin_names, logger: SimpleNamespace(applied=[]),
        )
        ep = _DummyEndpoint()
        assert ep._utils_pipeline is not None
        # second call: already wired, the plugins are ignored
        ep._prepare_utils_pipeline(plugins=["y"])
        assert ep._utils_pipeline.applied == []

    def test_construction_failure_propagates(self, monkeypatch):
        def _boom(plugin_names, logger):
            raise RuntimeError("no such plugin")

        monkeypatch.setattr(ep_mod, "UtilsPipeline", _boom)
        ep = _DummyEndpoint()
        with pytest.raises(RuntimeError, match="no such plugin"):
            ep._prepare_utils_pipeline(plugins=["ghost"])

    def test_run_utils_plugins_injects_model_and_reads_config(self):
        ep = _DummyEndpoint(
            model_handler=_handler(
                api_model_config=SimpleNamespace(
                    safe_active_models_config={"m1": {}}
                )
            )
        )
        ep._utils_pipeline = SimpleNamespace(
            apply=lambda payload, model_config=None: dict(payload)
        )
        result = ep._run_utils_plugins({"model_name": "m1"})
        # the injected model is popped again when the pipeline changes
        # nothing but the injected key
        assert result == {"model_name": "m1"}


class TestRouterMetricsGuards:
    def test_cached_metrics_win(self):
        ep = _DummyEndpoint()
        sentinel = object()
        ep._rm_cache = sentinel
        assert ep._get_router_metrics() is sentinel

    def test_metrics_from_app_extensions(self):
        ep = _DummyEndpoint()
        sentinel = object()
        app = Flask("edges")
        app.extensions["router_metrics"] = sentinel
        with app.app_context():
            assert ep._get_router_metrics() is sentinel
        assert ep._rm_cache is sentinel

    def test_record_provider_latency(self):
        ep = _DummyEndpoint()
        assert ep._record_provider_latency(time.time()) is None
        ep._rm_cache = mock.Mock()
        elapsed = ep._record_provider_latency(time.time())
        assert isinstance(elapsed, float)


class TestResolveProvider:
    def test_none_provider_raises(self, monkeypatch):
        ep = _DummyEndpoint(model_handler=_handler())
        monkeypatch.setattr(
            ep,
            "get_model_provider",
            lambda params, options=None, fake=False: None,
        )
        with pytest.raises(ValueError, match="isn't found"):
            ep._resolve_provider(params={"model": "m1"}, options=None)

    def test_provider_call_recorded(self):
        rm = mock.Mock()
        ep = _DummyEndpoint(model_handler=_handler())
        ep._rm_cache = rm
        provider = ep._resolve_provider(params={"model": "m1"}, options=None)
        assert provider is not None
        rm.record_pipeline_stage.assert_called_once()
        rm.record_provider_call.assert_called_once()

    def test_metrics_failure_never_breaks(self):
        rm = mock.Mock()
        rm.record_pipeline_stage.side_effect = RuntimeError("metrics down")
        ep = _DummyEndpoint(model_handler=_handler())
        ep._rm_cache = rm
        provider = ep._resolve_provider(params={"model": "m1"}, options=None)
        assert provider is not None

    def test_response_format_recorded(self):
        rm = mock.Mock()
        ep = _DummyEndpoint()
        ep._rm_cache = rm
        ep._record_response_format(fmt="streamed", api_model_provider=_provider())
        rm.record_response_format.assert_called_once()

    def test_response_format_metrics_failure(self):
        rm = mock.Mock()
        rm.record_response_format.side_effect = RuntimeError("metrics down")
        ep = _DummyEndpoint()
        ep._rm_cache = rm
        ep._record_response_format(
            fmt="non_streamed", api_model_provider=_provider()
        )


class TestReturnHttpResponse:
    def test_unparsable_body_becomes_raw_response(self):
        ep = _DummyEndpoint()

        class _BadJson:
            ok = True
            text = "not json"
            status_code = 200

            def json(self):
                raise json.JSONDecodeError("bad", "doc", 0)

        result = ep.return_http_response(_BadJson(), api_model_provider=None)
        assert result == {"raw_response": "not json"}


class TestClearAndNormalizer:
    def test_clear_payload_passes_through(self):
        assert EndpointWithHttpRequestI._clear_payload(None) is None
        assert EndpointWithHttpRequestI._clear_payload("") == ""
        assert EndpointWithHttpRequestI._clear_payload(()) == ()

    def test_normalizer_delegates(self):
        ep = _DummyEndpoint()
        messages = [
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
        ]
        assert ep._messages_need_fix(messages) is True
        built = ep._build_alternating_messages(messages)
        assert isinstance(built, list)
        assert built[0]["role"] == "user"


class TestPrepareParamsForProvider:
    def test_guards_and_conversions(self):
        ep = _DummyEndpoint()
        params = {"model": "m1"}
        assert (
            ep._prepare_params_for_provider(params=params, model_provider=None)
            is params
        )
        # no tool calling: tools/functions are stripped
        stripped = ep._prepare_params_for_provider(
            params={"tools": [{"x": 1}], "functions": [1], "model": "m1"},
            model_provider=_provider(tool_calling=False),
        )
        assert "tools" not in stripped
        assert "functions" not in stripped
        # the provider-specific converters run
        vllm_out = ep._prepare_params_for_provider(
            params={"model": "m1", "messages": []},
            model_provider=_provider(api_type="vllm", tool_calling=True),
        )
        assert isinstance(vllm_out, dict)
        anthropic_out = ep._prepare_params_for_provider(
            params={"model": "m1", "messages": []},
            model_provider=_provider(api_type="anthropic", tool_calling=True),
        )
        assert isinstance(anthropic_out, dict)


class TestRunEPLifecycle:
    def test_streaming_call_for_each_raises_and_releases(self):
        handler = _handler()
        ep = _DummyEndpoint(model_handler=handler, call_for_each_user_msg=True)
        ep._verbose_mode = True
        with pytest.raises(
            ValueError, match="Streaming is available only for single message"
        ):
            ep.run_ep(params={"model": "m1", "stream": True})
        # the finally released the provider back to the pool
        handler.put_model_provider.assert_called()

    def test_timeout_is_reported_as_504(self):
        handler = _handler(
            get_model_provider=mock.Mock(
                side_effect=TimeoutError("all providers busy")
            )
        )
        ep = _DummyEndpoint(model_handler=handler)
        body, status = ep.run_ep(params={"model": "m1"})
        assert status == 504
        assert body["status"] is False

    def test_none_params_become_empty_payload(self):
        handler = _handler()
        ep = _DummyEndpoint(model_handler=handler)
        # prepare_payload answers None -> {} -> no model name -> ValueError,
        # which the registrar maps to 400
        with pytest.raises(ValueError):
            ep.run_ep(params=None)

    def test_missing_model_handler(self):
        ep = _DummyEndpoint(model_handler=None)
        body, status = ep.run_ep(params={"model": "m1"})
        assert status == 500
        assert body["status"] is False

    def test_guardrail_blocked_response(self):
        ep = _DummyEndpoint()
        body, status = ep._guardrail_blocked_response(
            payload={"model": "m1"}, options=None, use_streaming=False
        )
        assert status == 500
        assert body["status"] is False

    def test_guardrail_blocked_streaming(self):
        handler = _handler()
        ep = _DummyEndpoint(model_handler=handler)
        chunks = list(
            ep._guardrail_blocked_response(
                payload={"model": "m1"},
                options=None,
                use_streaming=True,
            )
        )
        assert b"Content blocked by guardrail" in chunks[0]
        assert chunks[-1] == b"data: [DONE]\n\n"

    def test_run_ep_guardrail_block_short_circuits(self):
        handler = _handler()
        ep = _DummyEndpoint(model_handler=handler)
        ep._guardrails_pipeline_request = SimpleNamespace(
            apply=lambda payload: (False, "unsafe")
        )
        body, status = ep.run_ep(params={"model": "m1"})
        assert status == 500
        assert body["status"] is False
        # blocked before the provider was ever resolved
        handler.get_model_provider.assert_not_called()


class TestPreparePayloadBase:
    def test_base_prepare_payload_is_not_implemented(self):
        ep = _DummyEndpoint()
        with pytest.raises(NotImplementedError):
            EndpointI.prepare_payload(ep, params={})


class TestReturnResponseNotOkStatuses:
    def test_http_error_style_body_carries_its_status(self):
        """A body with ``response.status_code`` (requests-style) wins."""
        ep = _DummyEndpoint()
        body = SimpleNamespace(response=SimpleNamespace(status_code=502))
        error_body, status = ep.return_response_not_ok(body)
        assert status == 502
        assert error_body["error"]["code"] == 502

    def test_exception_with_int_status_is_used(self):
        """An OpenAI-style ``APIError`` exception maps through its status."""
        ep = _DummyEndpoint()
        body = SimpleNamespace(status_code=429)
        error_body, status = ep.return_response_not_ok(body)
        assert status == 429

    def test_not_found_text_maps_to_404(self):
        """The plain-text 'not found' heuristic answers a 404."""
        ep = _DummyEndpoint()
        error_body, status = ep.return_response_not_ok(Exception("Model not found"))
        assert status == 404


class TestGetModelProviderEdges:
    def test_unresolvable_model_name_raises(self):
        ep = _DummyEndpoint(model_handler=_handler())
        with mock.patch.object(
            ep, "_model_name_from_params_or_model", return_value=None
        ):
            with pytest.raises(ValueError, match="model_name cannot be None"):
                ep.get_model_provider(params={"model": "m1"})


class TestUnsetModelEdges:
    def test_none_provider_is_a_noop(self):
        ep = _DummyEndpoint(model_handler=_handler())
        assert ep.unset_model(None, {}) is None

    def test_fake_provider_is_never_released(self):
        """A guardrail-blocked ``fake=True`` provider was never locked."""
        handler = _handler()
        ep = _DummyEndpoint(model_handler=handler)
        ep.unset_model(SimpleNamespace(name="m1", fake=True), {"model": "m1"})
        handler.put_model_provider.assert_not_called()


_MISSING = object()


def _reload_with_flag(monkeypatch, constants_mod, action):
    """
    Reload :mod:`ep_mod` with the Prometheus flag on, run *action*, then put
    the module back exactly as it was.

    The restore is a state snapshot, not just a second reload: a reload
    re-executes the module and redefines every class, so the concrete
    endpoint classes (imported elsewhere, still bound to the original base
    classes) would end up orphaned on a stale chain and the endpoint
    auto-loader would no longer discover them.
    """
    saved_state = dict(vars(ep_mod))
    monkeypatch.setattr(constants_mod, "USE_PROMETHEUS", True)
    try:
        importlib.reload(ep_mod)
        action()
    finally:
        importlib.reload(ep_mod)
        vars(ep_mod).update(saved_state)


class TestPrometheusImportEdges:
    def test_reload_with_prometheus_enabled(self, monkeypatch):
        """With the flag on and the metrics module importable, the import runs."""
        import llm_router_api.base.constants as constants_mod

        def _action():
            assert ep_mod._RouterMetrics is not None

        _reload_with_flag(monkeypatch, constants_mod, _action)

    def test_reload_with_metrics_import_blocked(self, monkeypatch):
        """A blocked ``router_metrics`` import degrades to ``_RouterMetrics = None``."""
        import sys

        import llm_router_api.base.constants as constants_mod

        saved = sys.modules.get("llm_router_api.core.router_metrics", _MISSING)
        sys.modules["llm_router_api.core.router_metrics"] = None
        try:

            def _action():
                assert ep_mod._RouterMetrics is None

            _reload_with_flag(monkeypatch, constants_mod, _action)
        finally:
            if saved is _MISSING:
                sys.modules.pop("llm_router_api.core.router_metrics", None)
            else:
                sys.modules["llm_router_api.core.router_metrics"] = saved
