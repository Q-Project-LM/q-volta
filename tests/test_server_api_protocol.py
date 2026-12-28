#!/usr/bin/env python3
"""API protocol contract tests for qv_server (Blocks A, B, C, D).

Can be run with pytest or directly with `python3 tests/test_server_api_protocol.py`.
Uses `--backend mock` (no GPU weights required).
"""
import json
import os
import re
import sys
import tempfile

try:
    import pytest
except ImportError:  # allow standalone execution without pytest installed
    class _PytestStub:
        @staticmethod
        def fixture(*args, **kwargs):
            return lambda fn: fn

        @staticmethod
        def approx(x, *args, **kwargs):
            return x

        class _Mark:
            def __getattr__(self, _):
                return lambda *args, **kwargs: (lambda fn: fn)

        mark = _Mark()

    pytest = _PytestStub()
    sys.modules["pytest"] = pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault(
    "QV_SERVER",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "qv_server"),
)
import test_server_compat as T


QWEN4_TEMPLATE = """{%- set enable_thinking = enable_thinking | default(none) -%}
{%- if enable_thinking is not none and enable_thinking is not boolean -%}
    {{- raise_exception('Unexpected enable_thinking ' ~ enable_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}
{%- endif -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- if reasoning_effort == 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}
    {%- endif -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}
{%- for m in messages -%}
{{- '<|im_start|>' + m.role + '\\n' -}}
{%- if m.content is string -%}{{ m.content }}{%- else -%}{% for p in m.content %}{% if p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{%- endif -%}
{{- '<|im_end|>\\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\\n' -}}
{%- if effort == 'off' -%}{{- '<think>\\n\\n</think>\\n\\n' -}}{%- else -%}{{- '<think>\\n' -}}{%- endif -%}
{%- endif -%}"""


INKLING_TEMPLATE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "jinja", "templates", "Inkling-2-Mini.jinja"
)


def _write_temp(content, suffix):
    f = tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False, encoding="utf-8")
    f.write(content)
    f.close()
    return f.name


@pytest.fixture(scope="module")
def qwen4_tmpl():
    p = _write_temp(QWEN4_TEMPLATE, ".jinja")
    yield p
    try:
        os.unlink(p)
    except OSError:
        pass


def _make_inkling_tokenizer(base_tok_path):
    with open(base_tok_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    added = data.setdefault("added_tokens", [])
    if not any(t.get("content") == "<|content_thinking|>" for t in added):
        vocab = data.get("model", {}).get("vocab", {})
        max_id = max([int(v) for v in vocab.values()] + [int(t.get("id", 0)) for t in added] + [0])
        added.append({
            "id": max_id + 1,
            "content": "<|content_thinking|>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        })
    return _write_temp(json.dumps(data), ".json")


def _build_router_ini(tmpl_path, ink_tok_path):
    return _write_temp(
        f"""[*]
backend = mock
tokenizer = {T.TOKJSON}
chat-template-file = {tmpl_path}
mock-text = thought
mock-loop = true

[qwen4-high]
model = dummy-q4h.qv
max-context = 32768
parallel = 1
default-reasoning-effort = high

[qwen4-none]
model = dummy-q4n.qv
max-context = 131072
parallel = 1
default-reasoning-effort = none

[qwen4-off-flag]
model = dummy-q4o.qv
max-context = 65536
parallel = 1
reasoning = off
default-reasoning-effort = high

[inkling-preset]
model = dummy-ink.qv
tokenizer = {ink_tok_path}
max-context = 16384
parallel = 1
chat-template-file = {INKLING_TEMPLATE_PATH}
default-reasoning-effort = high
""",
        ".ini",
    )


@pytest.fixture(scope="module")
def router_srv(qwen4_tmpl):
    ink_tok = _make_inkling_tokenizer(T.TOKJSON)
    ini_path = _build_router_ini(qwen4_tmpl, ink_tok)
    s = T.Srv([T.QV_SERVER, "--models-preset", ini_path, "--port", "@PORT@"], name="proto_router")
    try:
        yield s
    finally:
        s.stop()
        for p in (ini_path, ink_tok):
            try:
                os.unlink(p)
            except OSError:
                pass


@pytest.fixture(scope="module")
def single_srv(qwen4_tmpl):
    s = T.Srv(
        T.qv_cmd(
            "--ctx-size", "8192", "--parallel", "2",
            "--chat-template-file", qwen4_tmpl,
            "--mock-text", "ok", "--mock-loop",
        ),
        name="proto_single",
    )
    try:
        yield s
    finally:
        s.stop()


def _chat(model, extra=None):
    b = {"model": model, "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 3}
    if extra:
        b.update(extra)
    return b


# ---------------------------------------------------------------------------- Block A: thinking <-> reasoning_effort
def test_block_a_truth_table_matrix(router_srv):
    s = router_srv
    st, _, _ = s.req("POST", "/models/load", {"model": "qwen4-high"})
    assert st == 200

    # Row 1: preset=high, nothing sent -> 200, thinking ON (high)
    st, _, tpl = s.req("POST", "/apply-template", _chat("qwen4-high"))
    assert st == 200 and "Reasoning effort is set to high." in tpl["prompt"], tpl
    st, _, resp = s.req("POST", "/v1/chat/completions", _chat("qwen4-high"))
    assert st == 200
    msg = resp["choices"][0]["message"]
    assert msg.get("reasoning_content"), msg

    # Row 2: preset=high, chat_template_kwargs.enable_thinking=false -> 200, thinking OFF, empty reasoning_content
    st, _, tpl = s.req("POST", "/apply-template", _chat("qwen4-high", {"chat_template_kwargs": {"enable_thinking": False}}))
    assert st == 200 and "Reasoning effort is set to off." in tpl["prompt"], tpl
    st, _, resp = s.req("POST", "/v1/chat/completions", _chat("qwen4-high", {"chat_template_kwargs": {"enable_thinking": False}}))
    assert st == 200
    msg = resp["choices"][0]["message"]
    assert not msg.get("reasoning_content"), msg
    assert msg.get("content"), msg

    # Row 3: preset=high, chat_template_kwargs.enable_thinking=true -> 200, thinking ON (high)
    st, _, tpl = s.req("POST", "/apply-template", _chat("qwen4-high", {"chat_template_kwargs": {"enable_thinking": True}}))
    assert st == 200 and "Reasoning effort is set to high." in tpl["prompt"], tpl

    # Row 4: preset=high, chat_template_kwargs.reasoning_effort="low" -> 200, thinking ON (low)
    st, _, tpl = s.req("POST", "/apply-template", _chat("qwen4-high", {"chat_template_kwargs": {"reasoning_effort": "low"}}))
    assert st == 200 and "Reasoning effort is set to low." in tpl["prompt"], tpl

    # Row 6: explicit client conflict enable_thinking=false + reasoning_effort="high" -> 400
    for payload in (
        _chat("qwen4-high", {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "high"}}),
        _chat("qwen4-high", {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "high"}),
    ):
        st, _, err = s.req("POST", "/v1/chat/completions", payload)
        assert st == 400 and err["error"]["type"] == "invalid_request_error", (st, err)

    # Row 7: explicit client conflict enable_thinking=true + reasoning_effort="none"|"off" -> 400
    for off_val in ("none", "off"):
        for payload in (
            _chat("qwen4-high", {"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": off_val}}),
            _chat("qwen4-high", {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": off_val}),
        ):
            st, _, err = s.req("POST", "/v1/chat/completions", payload)
            assert st == 400 and err["error"]["type"] == "invalid_request_error", (off_val, st, err)

    # Row 8: explicit compatible disable: enable_thinking=false + reasoning_effort="none"|"off" -> 200, thinking OFF
    for off_val in ("none", "off"):
        for payload in (
            _chat("qwen4-high", {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": off_val}}),
            _chat("qwen4-high", {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": off_val}),
        ):
            st, _, tpl = s.req("POST", "/apply-template", payload)
            assert st == 200 and "Reasoning effort is set to off." in tpl["prompt"], (off_val, st, tpl)
            st, _, resp = s.req("POST", "/v1/chat/completions", payload)
            assert st == 200 and not resp["choices"][0]["message"].get("reasoning_content"), resp

    # Row 5a: preset=none, chat_template_kwargs.enable_thinking=true -> 200, server "none" cleared, thinking ON
    st, _, tpl = s.req("POST", "/apply-template", _chat("qwen4-none", {"chat_template_kwargs": {"enable_thinking": True}}))
    assert st == 200 and "Reasoning effort is set to high." in tpl["prompt"], tpl
    st, _, resp = s.req("POST", "/v1/chat/completions", _chat("qwen4-none", {"chat_template_kwargs": {"enable_thinking": True}}))
    assert st == 200 and resp["choices"][0]["message"].get("reasoning_content"), resp

    # Row 5b: preset has reasoning=off + default-reasoning-effort=high, client sends enable_thinking=true -> 200, thinking ON
    st, _, tpl = s.req("POST", "/apply-template", _chat("qwen4-off-flag", {"chat_template_kwargs": {"enable_thinking": True}}))
    assert st == 200 and "Reasoning effort is set to high." in tpl["prompt"], tpl

    # Row 5c: preset=none, client sends nothing -> 200, thinking OFF
    st, _, tpl = s.req("POST", "/apply-template", _chat("qwen4-none"))
    assert st == 200 and "Reasoning effort is set to off." in tpl["prompt"], tpl


def test_block_a_locations_and_no_silent_remap(router_srv):
    s = router_srv
    # Dual location: top-level body.reasoning_effort vs chat_template_kwargs.reasoning_effort
    st, _, tpl = s.req(
        "POST",
        "/apply-template",
        _chat("qwen4-high", {"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "low"}}),
    )
    assert st == 200 and "Reasoning effort is set to low." in tpl["prompt"], tpl

    st, _, err = s.req(
        "POST",
        "/v1/chat/completions",
        _chat("qwen4-high", {"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "high"}}),
    )
    assert st == 400 and err["error"]["type"] == "invalid_request_error", (st, err)

    # Top-level reasoning_effort="none"|"off" clears preset=high -> thinking OFF
    for off_val in ("none", "off"):
        st, _, tpl = s.req("POST", "/apply-template", _chat("qwen4-high", {"reasoning_effort": off_val}))
        assert st == 200 and "Reasoning effort is set to off." in tpl["prompt"], (off_val, st, tpl)

    # Top-level reasoning_effort="low" overrides preset reasoning=off and preset effort=none -> thinking ON (low)
    for mdl in ("qwen4-none", "qwen4-off-flag"):
        st, _, tpl = s.req("POST", "/apply-template", _chat(mdl, {"reasoning_effort": "low"}))
        assert st == 200 and "Reasoning effort is set to low." in tpl["prompt"], (mdl, st, tpl)

    # Verbatim pass-through without silent remapping on Qwen4
    st, _, tpl = s.req("POST", "/apply-template", _chat("qwen4-high", {"reasoning_effort": "high"}))
    assert st == 200 and "Reasoning effort is set to high." in tpl["prompt"], tpl
    st, _, tpl = s.req("POST", "/apply-template", _chat("qwen4-high", {"reasoning_effort": "xhigh"}))
    assert st == 200 and "Reasoning effort is set to xhigh." in tpl["prompt"], tpl
    for unsupported in ("medium", "minimal"):
        st, _, err = s.req("POST", "/v1/chat/completions", _chat("qwen4-high", {"reasoning_effort": unsupported}))
        assert st == 400 and err["error"]["type"] == "invalid_request_error", (unsupported, st, err)

    # Inkling supports all levels verbatim + enable_thinking=false resets server effort=high
    st, _, tpl = s.req("POST", "/apply-template", _chat("inkling-preset", {"reasoning_effort": "minimal"}))
    assert st == 200 and "Thinking effort level: 0.1" in tpl["prompt"], tpl
    st, _, tpl = s.req("POST", "/apply-template", _chat("inkling-preset", {"reasoning_effort": "high"}))
    assert st == 200 and "Thinking effort level: 0.9" in tpl["prompt"], tpl
    st, _, tpl = s.req("POST", "/apply-template", _chat("inkling-preset", {"chat_template_kwargs": {"enable_thinking": False}}))
    assert st == 200 and "Thinking effort level: 0<|end_message|>" in tpl["prompt"], tpl


# ---------------------------------------------------------------------------- Block B: sampling parameter validation
def test_block_b_sampling_validation(single_srv):
    s = single_srv
    chat_ok = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}
    cmpl_ok = {"prompt": "hi", "max_tokens": 2}
    native_ok = {"prompt": "hi", "n_predict": 2}
    resp_ok = {"input": "hi", "max_output_tokens": 2}
    anth_ok = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}

    # Invalid max_tokens / max_completion_tokens
    for ep, base, field, vals in [
        ("/v1/chat/completions", chat_ok, "max_tokens", (-1, 0)),
        ("/v1/chat/completions", chat_ok, "max_completion_tokens", (-1, 0)),
        ("/v1/completions", cmpl_ok, "max_tokens", (-1, 0)),
        ("/completion", native_ok, "max_tokens", (-1, 0)),
        ("/v1/messages", anth_ok, "max_tokens", (-1, 0)),
    ]:
        for val in vals:
            b = dict(base)
            b[field] = val
            st, _, err = s.req("POST", ep, b)
            assert st == 400, (ep, field, val, st, err)
            e = err["error"]
            assert e["type"] == "invalid_request_error" and e["param"] == field and e["code"] == "invalid_value", e

    # /v1/responses translates max_output_tokens -> max_tokens
    for val in (-1, 0):
        b = dict(resp_ok, max_output_tokens=val)
        st, _, err = s.req("POST", "/v1/responses", b)
        assert st == 400 and err["error"]["code"] == "invalid_value" and err["error"]["param"] == "max_tokens", (val, err)

    # max_tokens: null -> valid (uses server default)
    st, _, _ = s.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": None})
    assert st == 200

    # Native /completion n_predict=-1 stays allowed for llama-server compatibility
    st, _, _ = s.req("POST", "/completion", {"prompt": "hi", "n_predict": -1, "stop": ["alpha"]})
    assert st == 200

    # Invalid temperature (< 0.0) across endpoints
    for ep, base in (
        ("/v1/chat/completions", chat_ok),
        ("/v1/completions", cmpl_ok),
        ("/completion", native_ok),
        ("/v1/responses", resp_ok),
        ("/v1/messages", anth_ok),
    ):
        st, _, err = s.req("POST", ep, dict(base, temperature=-0.5))
        assert st == 400, (ep, st, err)
        e = err["error"]
        assert e["type"] == "invalid_request_error" and e["param"] == "temperature" and e["code"] == "invalid_value", e

    # temperature: 0.0 and 1.0 are valid
    for temp in (0, 0.0, 1.0):
        st, _, _ = s.req("POST", "/v1/chat/completions", dict(chat_ok, temperature=temp))
        assert st == 200

    # Invalid top_p (<= 0.0 or > 1.0) across endpoints
    for ep, base in (
        ("/v1/chat/completions", chat_ok),
        ("/v1/completions", cmpl_ok),
        ("/completion", native_ok),
        ("/v1/responses", resp_ok),
        ("/v1/messages", anth_ok),
    ):
        for bad_top_p in (0.0, -0.1, 1.01, 2.0):
            st, _, err = s.req("POST", ep, dict(base, top_p=bad_top_p))
            assert st == 400, (ep, bad_top_p, st, err)
            e = err["error"]
            assert e["type"] == "invalid_request_error" and e["param"] == "top_p" and e["code"] == "invalid_value", e

    # top_p: (0.0, 1.0] valid
    for ok_top_p in (0.5, 1.0):
        st, _, _ = s.req("POST", "/v1/chat/completions", dict(chat_ok, top_p=ok_top_p))
        assert st == 200

    # Existing llama-server errors retain numeric HTTP status in error.code
    st, _, err = s.req("POST", "/v1/chat/completions", "{bad json")
    assert st == 400 and err["error"]["code"] == 400 and err["error"]["type"] == "invalid_request_error", err


# ---------------------------------------------------------------------------- Block C: unsupported modalities -> 400
def test_block_c_unsupported_modalities(single_srv):
    s = single_srv
    cases = [
        ({"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}, "audio modality is not supported"),
        ({"type": "audio_url", "audio_url": {"url": "https://example.com/a.wav"}}, "audio modality is not supported"),
        ({"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}}, "video modality is not supported"),
        ({"type": "image_url", "image_url": {"url": "https://example.com/i.png"}}, "image modality is not supported"),
        ({"type": "input_image", "image_url": "https://example.com/i.png"}, "image modality is not supported"),
        ({"type": "image", "image": "https://example.com/i.png"}, "image modality is not supported"),
    ]
    for part, expected in cases:
        body = {
            "messages": [{"role": "user", "content": [part, {"type": "text", "text": "describe"}]}],
            "max_tokens": 2,
        }
        st, _, err = s.req("POST", "/v1/chat/completions", body)
        assert st == 400, (part, st, err)
        assert err["error"]["type"] == "invalid_request_error", err
        assert expected in err["error"]["message"].lower(), err


# ---------------------------------------------------------------------------- Block D: max_model_len in /v1/models
def test_block_d_max_model_len_single(single_srv):
    for path in ("/v1/models", "/models"):
        st, _, m = single_srv.req("GET", path)
        assert st == 200
        # 8192 total context / 2 parallel slots = 4096 per slot
        assert m["data"][0]["max_model_len"] == 4096, m["data"][0]
        assert m["data"][0]["meta"]["n_ctx"] == 4096, m["data"][0]


def test_block_d_max_model_len_router(router_srv):
    # Check both unloaded and loaded presets report exact max_model_len
    st, _, m = router_srv.req("GET", "/v1/models")
    assert st == 200
    by_id = {d["id"]: d for d in m["data"]}
    assert by_id["qwen4-high"]["max_model_len"] == 32768
    assert by_id["qwen4-none"]["max_model_len"] == 131072
    assert by_id["qwen4-off-flag"]["max_model_len"] == 65536
    assert by_id["inkling-preset"]["max_model_len"] == 16384

    st, _, _ = router_srv.req("POST", "/models/load", {"model": "qwen4-none"})
    assert st == 200
    st, _, m2 = router_srv.req("GET", "/v1/models")
    assert st == 200
    by_id2 = {d["id"]: d for d in m2["data"]}
    assert by_id2["qwen4-none"]["status"]["value"] == "loaded"
    assert by_id2["qwen4-none"]["max_model_len"] == 131072
    assert by_id2["qwen4-high"]["max_model_len"] == 32768


_TASK_DONE_RE = re.compile(
    r"\[qv_server\] slot \d+ task done: "
    r"prompt=(\d+) cached=(\d+) gen=(\d+) reason=(\d+) stop=(\w+)(?: \(client aborted\))? "
    r"prompt=(\d+)ms \((\d+\.\d{2}) tok/s\) gen=(\d+)ms \((\d+\.\d{2}) tok/s\)"
)


def _last_task_done(log_path, offset):
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        tail = f.read()
    matches = _TASK_DONE_RE.findall(tail)
    assert matches, f"expected task done log line with prefill tok/s and reason count, got:\n{tail[-1000:]}"
    return matches[-1]


def test_task_done_log_prefill_and_reasoning(router_srv, qwen4_tmpl):
    # 1) Thinking OFF -> reason=0 and prefill tok/s present
    off0 = os.path.getsize(router_srv.log.name)
    st, _, _ = router_srv.req(
        "POST",
        "/v1/chat/completions",
        _chat("qwen4-high", {"max_tokens": 4, "chat_template_kwargs": {"enable_thinking": False}}),
    )
    assert st == 200
    m = _last_task_done(router_srv.log.name, off0)
    prompt_n, cached_n, gen_n, reason_n = map(int, m[:4])
    assert prompt_n > 0 and gen_n == 4 and reason_n == 0 and m[4] == "limit", m
    assert float(m[6]) >= 0.0 and float(m[8]) >= 0.0, m

    # 2) Thinking ON truncated at max_tokens=4 -> all 4 tokens counted in reason
    off1 = os.path.getsize(router_srv.log.name)
    st, _, _ = router_srv.req(
        "POST",
        "/v1/chat/completions",
        _chat("qwen4-high", {"max_tokens": 4, "reasoning_effort": "high"}),
    )
    assert st == 200
    m = _last_task_done(router_srv.log.name, off1)
    gen_n, reason_n = int(m[2]), int(m[3])
    assert gen_n == 4 and reason_n == 4 and m[4] == "limit", m

    # 3) Thinking ON with </think> transition -> 0 < reason < gen and stop=eos
    srv = T.Srv(
        T.qv_cmd(
            "--ctx-size", "4096", "--parallel", "1",
            "--chat-template-file", qwen4_tmpl,
            "--mock-text", "step one two</think>final answer here",
        ),
        name="proto_log_think",
    )
    try:
        off2 = os.path.getsize(srv.log.name)
        st, _, body = srv.req(
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64, "reasoning_effort": "high"},
        )
        assert st == 200, (st, body)
        m = _last_task_done(srv.log.name, off2)
        gen_n, reason_n = int(m[2]), int(m[3])
        assert 0 < reason_n < gen_n and m[4] == "eos", m
    finally:
        srv.stop()


def _run_standalone():
    q4 = _write_temp(QWEN4_TEMPLATE, ".jinja")
    ink_tok = _make_inkling_tokenizer(T.TOKJSON)
    ini = _build_router_ini(q4, ink_tok)
    rsrv = T.Srv([T.QV_SERVER, "--models-preset", ini, "--port", "@PORT@"], name="proto_router")
    ssrv = T.Srv(
        T.qv_cmd("--ctx-size", "8192", "--parallel", "2", "--chat-template-file", q4, "--mock-text", "ok", "--mock-loop"),
        name="proto_single",
    )
    try:
        tests = [
            ("test_block_a_truth_table_matrix", lambda: test_block_a_truth_table_matrix(rsrv)),
            ("test_block_a_locations_and_no_silent_remap", lambda: test_block_a_locations_and_no_silent_remap(rsrv)),
            ("test_block_b_sampling_validation", lambda: test_block_b_sampling_validation(ssrv)),
            ("test_block_c_unsupported_modalities", lambda: test_block_c_unsupported_modalities(ssrv)),
            ("test_block_d_max_model_len_single", lambda: test_block_d_max_model_len_single(ssrv)),
            ("test_block_d_max_model_len_router", lambda: test_block_d_max_model_len_router(rsrv)),
            ("test_task_done_log_prefill_and_reasoning", lambda: test_task_done_log_prefill_and_reasoning(rsrv, q4)),
        ]
        for name, fn in tests:
            fn()
            print(f"PASS {name}", flush=True)
        print(f"ALL {len(tests)} TESTS PASSED", flush=True)
    finally:
        rsrv.stop()
        ssrv.stop()
        for p in (q4, ini, ink_tok):
            try:
                os.unlink(p)
            except OSError:
                pass


if __name__ == "__main__":
    _run_standalone()
