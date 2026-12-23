"""Kiểm thử chuyên viên phân tích AI. Không gọi API thật: dùng client giả."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantamental import llm_analyst
from quantamental.models import (
    FinancialMetrics, FundamentalResult, NewsItem, QuantamentalSignal, SentimentResult,
)


def _signal(ticker="KO", revenue=45_000.0, news=3) -> QuantamentalSignal:
    items = [NewsItem(title=f"Tin số {i}", link="https://example.com", pub_date="2026-12-20",
                      source="Reuters", snippet=f"Tóm tắt {i}") for i in range(news)]
    return QuantamentalSignal(
        ticker=ticker, T=1, S=1, F=1, pattern_code="[1, 1, 1]", pattern_name="Tín hiệu Vàng",
        badge_color="green",
        sentiment=SentimentResult(ticker=ticker, score=0.72, flag=1, label="Tích cực",
                                  news_items=items, key_themes=["Cổ tức"]),
        fundamental=FundamentalResult(
            ticker=ticker, score=0.8, flag=1, label="Vững chắc",
            metrics=FinancialMetrics(revenue=revenue, revenue_growth_yoy=3.1, net_income=10_000,
                                     net_margin=22.0, pe_ratio=0.0, currency="USD"),
            criteria_passed=["Biên lợi nhuận cao"], criteria_failed=[],
        ),
        description="Đồng thuận ba trụ cột", recommendation="MUA", weight_action="Tối đa w",
    )


class FakeMessages:
    def __init__(self, response=None, exc=None):
        self.calls = []
        self.response = response
        self.exc = exc

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc:
            raise self.exc
        return self.response


def _client(text="**Tóm tắt tin tức**\n- Ổn", stop="end_turn", exc=None):
    resp = SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        stop_reason=stop, model=llm_analyst.MODEL,
        usage=SimpleNamespace(input_tokens=1200, output_tokens=400),
    )
    msgs = FakeMessages(resp, exc)
    return SimpleNamespace(beta=SimpleNamespace(messages=msgs)), msgs


def test_facts_mark_missing_values_and_list_news():
    facts = llm_analyst.build_facts(_signal(), {"last": 62.5, "ret_1m": 0.031}, as_of="2026-12-22")
    assert "MÃ: KO" in facts
    assert "P/E: không có" in facts          # 0 nghĩa là thiếu dữ liệu, không phải P/E = 0
    assert "Thay đổi 1 năm: không có" in facts
    assert "Thay đổi 1 tháng: +3.1%" in facts
    assert "[3] Tin số 2 (Reuters, 2026-12-20)" in facts
    assert "[1, 1, 1]" in facts


def test_facts_cap_news_count():
    facts = llm_analyst.build_facts(_signal(news=40))
    assert f"[{llm_analyst.MAX_NEWS}]" in facts
    assert f"[{llm_analyst.MAX_NEWS + 1}]" not in facts


def test_fingerprint_ignores_date_but_tracks_data():
    a = llm_analyst.build_facts(_signal(), as_of="2026-12-01")
    b = llm_analyst.build_facts(_signal(), as_of="2026-12-22")
    c = llm_analyst.build_facts(_signal(revenue=1.0), as_of="2026-12-22")
    assert llm_analyst.fingerprint(a) == llm_analyst.fingerprint(b)
    assert llm_analyst.fingerprint(a) != llm_analyst.fingerprint(c)


def test_price_snapshot():
    s = pd.Series(np.linspace(100, 130, 300))
    snap = llm_analyst.price_snapshot(s)
    assert snap["last"] == pytest.approx(130)
    assert snap["ret_1y"] > 0 and "vol_20d" in snap
    assert snap["drawdown"] == pytest.approx(0)
    assert llm_analyst.price_snapshot(None) == {}
    assert llm_analyst.price_snapshot(pd.Series([1.0])) == {}


def test_write_note_sends_request_and_caches(tmp_path):
    path = tmp_path / "notes.json"
    client, msgs = _client()
    note = llm_analyst.write_note(_signal(), {"last": 60}, client=client, cache_path=path)
    assert note.ok and "Tóm tắt tin tức" in note.text
    assert note.input_tokens == 1200 and not note.cached
    call = msgs.calls[0]
    assert call["model"] == "claude-opus-5-6"
    assert call["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in call["betas"]
    assert "MÃ: KO" in call["messages"][0]["content"]

    # Lần sau, dữ kiện không đổi: lấy từ bộ nhớ đệm, không gọi API.
    client2, msgs2 = _client()
    again = llm_analyst.write_note(_signal(), {"last": 60}, client=client2, cache_path=path)
    assert again.cached and again.text == note.text and msgs2.calls == []

    # force=True thì gọi lại.
    llm_analyst.write_note(_signal(), {"last": 60}, client=client2, cache_path=path, force=True)
    assert len(msgs2.calls) == 1


def test_write_note_refusal_and_errors_are_not_cached(tmp_path):
    path = tmp_path / "notes.json"
    client, _ = _client(stop="refusal", text="")
    note = llm_analyst.write_note(_signal(), client=client, cache_path=path)
    assert not note.ok and "từ chối" in note.error
    assert llm_analyst.load_cache(path) == {}

    client, _ = _client(exc=RuntimeError("boom"))
    note = llm_analyst.write_note(_signal(), client=client, cache_path=path)
    assert not note.ok and note.error


def test_auth_error_message():
    import anthropic
    import httpx2

    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    exc = anthropic.AuthenticationError("bad key", response=httpx2.Response(401, request=req), body=None)
    client, _ = _client(exc=exc)
    note = llm_analyst.write_note(_signal(), client=client, cache_path=None, force=True)
    assert not note.ok and "Khóa API" in note.error


def test_resolve_api_key_order():
    secrets = {"anthropic": {"api_key": "from-secrets"}}
    env = {"ANTHROPIC_API_KEY": "from-env"}
    assert llm_analyst.resolve_api_key(" typed ", secrets, env) == "typed"
    assert llm_analyst.resolve_api_key("", secrets, env) == "from-secrets"
    assert llm_analyst.resolve_api_key("", {}, env) == "from-env"
    assert llm_analyst.resolve_api_key("", {}, {}) is None
    assert llm_analyst.has_credentials(None, {}) is False
    assert llm_analyst.has_credentials(None, {"ANTHROPIC_AUTH_TOKEN": "t"}) is True


def test_chat_prompt_contains_rules_and_facts():
    facts = llm_analyst.build_facts(_signal(), as_of="2026-12-22")
    prompt = llm_analyst.build_chat_prompt(facts)
    assert prompt.startswith(llm_analyst.SYSTEM_PROMPT)
    assert "DỮ KIỆN:" in prompt and "MÃ: KO" in prompt


def test_save_manual_note_is_cached_like_api_note(tmp_path):
    path = tmp_path / "notes.json"
    empty = llm_analyst.save_manual_note(_signal(), "  ", cache_path=path)
    assert not empty.ok and llm_analyst.load_cache(path) == {}

    note = llm_analyst.save_manual_note(_signal(), "**Nhận định**\nỔn", {"last": 60},
                                        as_of="2026-12-22", cache_path=path)
    assert note.ok and note.model == llm_analyst.MANUAL_MODEL
    fp = llm_analyst.fingerprint(llm_analyst.build_facts(_signal(), {"last": 60}))
    hit = llm_analyst.cached_note("KO", fp, path)
    assert hit is not None and hit.text == "**Nhận định**\nỔn"


# ---------------------------------------------------------------- OpenAI (GPT)
class FakeCompletions:
    def __init__(self, response=None, exc=None):
        self.calls, self.response, self.exc = [], response, exc

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc:
            raise self.exc
        return self.response


def _openai_client(text="**Nhận định**\n- GPT viết", finish="stop", refusal=None, exc=None):
    resp = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=finish,
                                 message=SimpleNamespace(content=text, refusal=refusal))],
        model="gpt-5-mini-2026", usage=SimpleNamespace(prompt_tokens=900, completion_tokens=300),
    )
    comp = FakeCompletions(resp, exc)
    return SimpleNamespace(chat=SimpleNamespace(completions=comp)), comp


def test_openai_note_and_cache(tmp_path):
    path = tmp_path / "notes.json"
    client, comp = _openai_client()
    note = llm_analyst.write_note(_signal(), {"last": 60}, client=client, cache_path=path,
                                  provider="openai", model="gpt-5-mini")
    assert note.ok and "GPT viết" in note.text
    assert note.model == "gpt-5-mini-2026" and note.input_tokens == 900
    assert llm_analyst.estimate_cost_usd(note) is None      # không đoán giá OpenAI
    call = comp.calls[0]
    assert call["model"] == "gpt-5-mini"
    assert call["messages"][0] == {"role": "system", "content": llm_analyst.SYSTEM_PROMPT}
    assert "MÃ: KO" in call["messages"][1]["content"]

    client2, comp2 = _openai_client()
    again = llm_analyst.write_note(_signal(), {"last": 60}, client=client2, cache_path=path,
                                   provider="openai")
    assert again.cached and comp2.calls == []


def test_openai_refusal_empty_and_errors(tmp_path):
    path = tmp_path / "notes.json"
    c, _ = _openai_client(text=None, refusal="no")
    assert "từ chối" in llm_analyst.write_note(_signal(), client=c, cache_path=path,
                                               provider="openai").error
    c, _ = _openai_client(text="")
    assert not llm_analyst.write_note(_signal(), client=c, cache_path=path, provider="openai").ok
    assert llm_analyst.load_cache(path) == {}

    import httpx
    import openai

    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    quota = openai.RateLimitError(
        "insufficient_quota", response=httpx.Response(429, request=req),
        body={"error": {"code": "insufficient_quota"}})
    c, _ = _openai_client(exc=quota)
    note = llm_analyst.write_note(_signal(), client=c, cache_path=path, provider="openai")
    assert not note.ok and "hết tín dụng" in note.error

    bad = openai.AuthenticationError("bad", response=httpx.Response(401, request=req), body=None)
    c, _ = _openai_client(exc=bad)
    assert "Khóa OpenAI" in llm_analyst.write_note(_signal(), client=c, cache_path=path,
                                                   provider="openai").error


def test_resolve_openai_order():
    secrets = {"openai": {"api_key": "from-secrets", "model": "gpt-5"}}
    assert llm_analyst.resolve_openai("typed", secrets, {}) == ("typed", "gpt-5")
    assert llm_analyst.resolve_openai("", secrets, {}) == ("from-secrets", "gpt-5")
    assert llm_analyst.resolve_openai("", {}, {"OPENAI_API_KEY": "env"}) == (
        "env", llm_analyst.OPENAI_DEFAULT_MODEL)
    assert llm_analyst.resolve_openai("", {}, {}) == (None, llm_analyst.OPENAI_DEFAULT_MODEL)


def test_facts_state_money_unit():
    assert "triệu USD" in llm_analyst.build_facts(_signal())
    vn = _signal("FPT")
    vn.fundamental.metrics.currency = "VND"
    assert "tỷ đồng" in llm_analyst.build_facts(vn)


# ---------------------------------------------------------------- Hỏi đáp tự do
def _report_pf():
    report = SimpleNamespace(per_ticker={"KO": _signal("KO", news=10), "AAPL": _signal("AAPL")})
    idx = pd.bdate_range("2025-01-01", periods=300)
    md = SimpleNamespace(prices=pd.DataFrame({"KO": np.linspace(60, 70, 300),
                                              "AAPL": np.linspace(200, 250, 300)}, index=idx))
    pf = SimpleNamespace(weights=np.array([0.6, 0.4]), tickers=["KO", "AAPL"],
                         metrics={"sharpe": 1.234, "volatility": 18.5, "market_beta": 0.8})
    return report, md, pf


def test_portfolio_context_has_weights_metrics_and_each_ticker():
    report, md, pf = _report_pf()
    ctx = llm_analyst.build_portfolio_context(report, md, pf, as_of="2026-12-22")
    assert "KO 60.0%" in ctx and "AAPL 40.0%" in ctx
    assert "Sharpe: 1.23" in ctx and "Beta toàn kỳ: 0.80" in ctx
    assert "=== MÃ KO ===" in ctx and "=== MÃ AAPL ===" in ctx
    assert f"[{llm_analyst.CHAT_MAX_NEWS}]" in ctx and f"[{llm_analyst.CHAT_MAX_NEWS + 1}]" not in ctx
    assert "Giai đoạn dữ liệu giá: 2025-01-01" in ctx
    # Không có pf vẫn chạy
    assert "Tỷ trọng hiện tại: không có" in llm_analyst.build_portfolio_context(report, md, None)


def test_ask_openai_sends_question_history_and_context():
    client, comp = _openai_client(text="KO rủi ro thấp nhất.")
    hist = [{"role": "user", "content": "Chào"}, {"role": "assistant", "content": "Chào bạn", "meta": "x"}]
    rep = llm_analyst.ask("Mã nào rủi ro nhất?", "CTX-DATA", history=hist, provider="openai",
                          model="gpt-5.4-mini", client=client)
    assert rep.ok and rep.text == "KO rủi ro thấp nhất." and rep.input_tokens == 900
    msgs = comp.calls[0]["messages"]
    assert msgs[0]["role"] == "system" and "CTX-DATA" in msgs[0]["content"]
    assert msgs[1:] == [{"role": "user", "content": "Chào"},
                        {"role": "assistant", "content": "Chào bạn"},
                        {"role": "user", "content": "Mã nào rủi ro nhất?"}]
    assert not llm_analyst.ask("   ", "CTX").ok


def test_ask_claude_and_errors():
    client, msgs = _client(text="Trả lời của Claude")
    rep = llm_analyst.ask("Hỏi gì đó", "CTX-DATA", provider="claude", client=client)
    assert rep.ok and rep.text == "Trả lời của Claude"
    call = msgs.calls[0]
    assert "CTX-DATA" in call["system"] and call["messages"][-1]["content"] == "Hỏi gì đó"
    c, _ = _openai_client(exc=RuntimeError("boom"))
    assert not llm_analyst.ask("Hỏi", "CTX", provider="openai", client=c).ok


def test_cache_reused_same_day_even_if_news_changed(tmp_path):
    path = tmp_path / "notes.json"
    client, _ = _openai_client()
    first = llm_analyst.write_note(_signal(news=3), client=client, cache_path=path,
                                   provider="openai", as_of="2026-12-22")
    assert first.ok and first.day == "2026-12-22"
    # Tin tức đổi (thêm bài) nhưng cùng ngày dữ liệu: dùng lại, không gọi API.
    client2, comp2 = _openai_client()
    again = llm_analyst.write_note(_signal(news=5), client=client2, cache_path=path,
                                   provider="openai", as_of="2026-12-22")
    assert again.cached and comp2.calls == []
    # Sang ngày dữ liệu mới và dữ kiện khác: viết lại.
    llm_analyst.write_note(_signal(news=5), client=client2, cache_path=path,
                           provider="openai", as_of="2026-12-23")
    assert len(comp2.calls) == 1
