"""
quantamental/llm_analyst.py — Chuyên viên phân tích AI dùng Claude.

Với mỗi mã cổ phiếu, module gom các dữ kiện đã có sẵn trong ứng dụng
(chỉ số báo cáo tài chính, các bài báo đã thu thập, trạng thái [T, S, F],
diễn biến giá) thành một bản tóm tắt dữ kiện, rồi nhờ Claude viết một bản
nhận định bằng tiếng Việt gồm: tóm tắt tin tức, đánh giá sức khỏe tài
chính, nhận định chung và các rủi ro cần theo dõi.

Claude chỉ được dùng các dữ kiện trong bản tóm tắt, không tự bịa số liệu.
Kết quả được lưu vào data/llm_notes.json theo mã, ngày và dấu vân tay của
dữ kiện, nên mở lại trang không tốn thêm lượt gọi API.

Thông tin đăng nhập (theo thứ tự ưu tiên):
  1. Khóa nhập trên trình duyệt (chỉ giữ trong phiên, không ghi ra đĩa)
  2. st.secrets["anthropic"]["api_key"] trong .streamlit/secrets.toml
  3. Biến môi trường ANTHROPIC_API_KEY, hoặc hồ sơ `ant auth login`

Cũng gọi được OpenAI (GPT) với khóa OpenAI: st.secrets["openai"]["api_key"]
(tùy chọn ["openai"]["model"]) hoặc biến môi trường OPENAI_API_KEY.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from quantamental.models import QuantamentalSignal

MODEL = "claude-opus-5-6"
OPENAI_DEFAULT_MODEL = "gpt-5.4-mini"
MAX_TOKENS = 16000
MAX_NEWS = 15
CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "llm_notes.json"

SYSTEM_PROMPT = """Bạn là chuyên viên phân tích cổ phiếu, viết nhận định ngắn cho nhà đầu tư cá nhân Việt Nam.

Bạn nhận một bản DỮ KIỆN về một mã cổ phiếu do hệ thống thu thập: diễn biến giá, chỉ số báo cáo tài chính, danh sách bài báo gần đây và kết quả chấm điểm [T, S, F] của hệ thống (T = kỹ thuật, S = tin tức, F = báo cáo tài chính; 1 là tốt, 0 là xấu).

Quy tắc:
- Chỉ dùng dữ kiện được cung cấp. Không thêm số liệu, sự kiện hay tin tức nào khác, kể cả điều bạn biết từ trước. Chỉ số nào bằng 0 hoặc ghi "không có" thì coi là thiếu dữ liệu và nói rõ là thiếu, đừng diễn giải nó như giá trị thật.
- Khi nhắc tới một tin, nêu nguồn và ngày như trong dữ kiện.
- Nếu nhận định của bạn khác với kết luận [T, S, F] của hệ thống, nói rõ chỗ khác và lý do.
- Viết tiếng Việt có dấu, câu ngắn, dễ hiểu với người không chuyên. Thuật ngữ tài chính lần đầu xuất hiện thì giải thích trong ngoặc.
- Không đưa ra lệnh mua hay bán, không hứa hẹn lợi nhuận.

Trình bày bằng Markdown, đúng bốn mục sau, tổng cộng khoảng 250 đến 350 chữ:

**Tóm tắt tin tức**
2 đến 4 gạch đầu dòng về các chủ đề chính trong tin, mỗi ý kèm nguồn.

**Sức khỏe tài chính**
2 đến 4 gạch đầu dòng về doanh thu, lợi nhuận, dòng tiền, nợ và định giá.

**Nhận định**
Một đoạn 3 đến 5 câu kết hợp giá, tin tức và tài chính.

**Rủi ro cần theo dõi**
2 đến 3 gạch đầu dòng."""


# ---------------------------------------------------------------------------
# Kết quả
# ---------------------------------------------------------------------------
@dataclass
class AnalystNote:
    ticker: str
    ok: bool
    text: str = ""
    error: str = ""
    model: str = ""
    created: str = ""
    fingerprint: str = ""
    day: str = ""            # ngày của dữ liệu giá khi viết
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = field(default=False, compare=False)


# ---------------------------------------------------------------------------
# Thông tin đăng nhập
# ---------------------------------------------------------------------------
def resolve_api_key(
    session_key: str | None = None,
    secrets: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Trả về khóa API đầu tiên tìm thấy, hoặc None để SDK tự tìm."""
    if session_key and session_key.strip():
        return session_key.strip()
    try:
        sec = (secrets or {}).get("anthropic") or {}
        key = str(sec.get("api_key", "")).strip()
        if key:
            return key
    except Exception:
        pass
    env = os.environ if env is None else env
    key = str(env.get("ANTHROPIC_API_KEY", "")).strip()
    return key or None


def has_credentials(api_key: str | None, env: Mapping[str, str] | None = None) -> bool:
    """Có khóa API hay token để gọi Claude không.

    Hồ sơ `ant auth login` không kiểm tra được ở đây mà không gọi mạng, nên
    hàm chỉ nhìn khóa và hai biến môi trường mà SDK đọc trước tiên.
    """
    if api_key:
        return True
    env = os.environ if env is None else env
    return bool(env.get("ANTHROPIC_API_KEY") or env.get("ANTHROPIC_AUTH_TOKEN"))


def resolve_openai(
    session_key: str | None = None,
    secrets: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str | None, str]:
    """(khóa OpenAI, tên mô hình). Khóa nhập trên web > secrets.toml > OPENAI_API_KEY."""
    try:
        sec = (secrets or {}).get("openai") or {}
        sec_key = str(sec.get("api_key", "")).strip()
        model = str(sec.get("model", "")).strip() or OPENAI_DEFAULT_MODEL
    except Exception:
        sec_key, model = "", OPENAI_DEFAULT_MODEL
    env = os.environ if env is None else env
    key = (session_key or "").strip() or sec_key or str(env.get("OPENAI_API_KEY", "")).strip()
    return (key or None), model


# ---------------------------------------------------------------------------
# Gom dữ kiện
# ---------------------------------------------------------------------------
def price_snapshot(prices: pd.Series | None) -> dict[str, float]:
    """Các con số giá gọn để đưa vào dữ kiện. Bỏ qua chỉ số không đủ dữ liệu."""
    if prices is None:
        return {}
    s = pd.Series(prices).dropna()
    if len(s) < 2:
        return {}
    out: dict[str, float] = {"last": float(s.iloc[-1])}
    for label, n in (("ret_1m", 21), ("ret_3m", 63), ("ret_1y", 252)):
        if len(s) > n:
            out[label] = float(s.iloc[-1] / s.iloc[-1 - n] - 1)
    rets = s.pct_change().dropna()
    if len(rets) >= 20:
        out["vol_20d"] = float(rets.iloc[-20:].std() * np.sqrt(252))
    if len(s) >= 2:
        out["drawdown"] = float(s.iloc[-1] / s.max() - 1)
    return out


def _fmt_num(v: float, suffix: str = "") -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "không có"
    if v == 0 or not np.isfinite(v):
        return "không có"
    return f"{v:,.2f}{suffix}"


def _fmt_pct(v: float | None) -> str:
    return "không có" if v is None else f"{v * 100:+.1f}%"


def _money_unit(currency: str | None) -> str:
    """financials_engine lưu số Mỹ theo triệu USD, số Việt Nam theo tỷ đồng."""
    cur = (currency or "").upper()
    if cur == "USD":
        return "triệu USD"
    if cur in ("VND", "VNĐ"):
        return "tỷ đồng"
    return currency or "không rõ đơn vị"


def build_facts(sig: QuantamentalSignal, prices: dict[str, float] | None = None,
                as_of: str | None = None, max_news: int | None = None) -> str:
    """Bản dữ kiện dạng văn bản, là thứ duy nhất Claude được dùng."""
    p = prices or {}
    m = sig.fundamental.metrics
    lines = [
        f"MÃ: {sig.ticker}",
        f"NGÀY DỮ LIỆU: {as_of or datetime.now().strftime('%Y-%m-%d')}",
        "",
        "1. DIỄN BIẾN GIÁ",
        f"- Giá gần nhất: {_fmt_num(p.get('last'))}",
        f"- Thay đổi 1 tháng: {_fmt_pct(p.get('ret_1m'))}",
        f"- Thay đổi 3 tháng: {_fmt_pct(p.get('ret_3m'))}",
        f"- Thay đổi 1 năm: {_fmt_pct(p.get('ret_1y'))}",
        f"- Biến động 20 phiên (năm hóa): {_fmt_pct(p.get('vol_20d'))}",
        f"- Cách đỉnh trong dữ liệu: {_fmt_pct(p.get('drawdown'))}",
        "",
        "2. KẾT QUẢ CHẤM ĐIỂM CỦA HỆ THỐNG",
        f"- Trạng thái [T, S, F]: {sig.pattern_code} · {sig.pattern_name}",
        f"- Khuyến nghị tỷ trọng của hệ thống: {sig.weight_action}",
        f"- Mô tả: {sig.description}",
        "",
        f"3. BÁO CÁO TÀI CHÍNH (doanh thu, lợi nhuận, dòng tiền tính bằng {_money_unit(m.currency)};"
        " EPS tính bằng " + (m.currency or "không rõ") + " mỗi cổ phiếu)",
        f"- Doanh thu: {_fmt_num(m.revenue)}",
        f"- Tăng trưởng doanh thu so với cùng kỳ: {_fmt_num(m.revenue_growth_yoy, '%')}",
        f"- Lợi nhuận ròng: {_fmt_num(m.net_income)}",
        f"- Biên lợi nhuận ròng: {_fmt_num(m.net_margin, '%')}",
        f"- Dòng tiền từ hoạt động kinh doanh: {_fmt_num(m.ocf)}",
        f"- Nợ / vốn chủ sở hữu: {_fmt_num(m.debt_to_equity)}",
        f"- P/E: {_fmt_num(m.pe_ratio)}",
        f"- EPS: {_fmt_num(m.eps)}",
        f"- Điểm tài chính của hệ thống: {sig.fundamental.score:.2f}/1 ({sig.fundamental.label})",
    ]
    if sig.fundamental.criteria_passed:
        lines.append("- Tiêu chí đạt: " + "; ".join(sig.fundamental.criteria_passed))
    if sig.fundamental.criteria_failed:
        lines.append("- Tiêu chí không đạt: " + "; ".join(sig.fundamental.criteria_failed))

    news = sig.sentiment.news_items[:MAX_NEWS if max_news is None else max_news]
    lines += [
        "",
        f"4. TIN TỨC GẦN ĐÂY ({len(news)} bài, điểm tin tức của hệ thống "
        f"{sig.sentiment.score:.2f}/1, {sig.sentiment.label})",
    ]
    if sig.sentiment.key_themes:
        lines.append("- Chủ đề hệ thống nhận ra: " + "; ".join(sig.sentiment.key_themes))
    if not news:
        lines.append("- Không thu thập được bài báo nào.")
    for i, n in enumerate(news, 1):
        snippet = f" — {n.snippet.strip()[:300]}" if n.snippet and n.snippet.strip() else ""
        lines.append(f"[{i}] {n.title.strip()} ({n.source}, {n.pub_date}){snippet}")
    return "\n".join(lines)


def fingerprint(facts: str) -> str:
    """Dấu vân tay của dữ kiện (bỏ dòng ngày) để biết khi nào cần viết lại."""
    body = "\n".join(l for l in facts.splitlines() if not l.startswith("NGÀY DỮ LIỆU"))
    # Không gắn tên mô hình: bản đã viết (bằng Claude, GPT hay dán tay) dùng lại được
    # cho tới khi dữ kiện đổi. Dòng ghi chú dưới bản nhận định cho biết ai viết.
    return hashlib.sha256((SYSTEM_PROMPT + body).encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Bộ nhớ đệm trên đĩa
# ---------------------------------------------------------------------------
def load_cache(path: Path | None = None) -> dict[str, dict]:
    path = Path(path or CACHE_PATH)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_note(note: AnalystNote, path: Path | None = None) -> None:
    path = Path(path or CACHE_PATH)
    data = load_cache(path)
    d = asdict(note)
    d.pop("cached", None)
    data[note.ticker] = d
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def cached_note(ticker: str, fp: str, path: Path | None = None,
                day: str | None = None) -> AnalystNote | None:
    """Bản nhận định đã lưu, khi dữ kiện chưa đổi hoặc cùng ngày dữ liệu.

    Tin tức tải lại mỗi phiên thường đổi thứ tự hay thêm bớt một bài, làm dấu vân tay
    đổi theo dù nội dung gần như như cũ. Vì vậy bản viết cho cùng ngày dữ liệu giá được
    dùng lại; muốn viết mới thì chọn "Viết lại dù đã có".
    """
    d = load_cache(path).get(ticker)
    if not d or not d.get("ok"):
        return None
    if d.get("fingerprint") != fp and not (day and d.get("day") == day):
        return None
    allowed = {k: d[k] for k in AnalystNote.__dataclass_fields__ if k in d and k != "cached"}
    return AnalystNote(**allowed, cached=True)


# ---------------------------------------------------------------------------
# Gọi Claude
# ---------------------------------------------------------------------------
def _make_client(api_key: str | None):
    import anthropic

    # Không có khóa thì để SDK tự tìm ANTHROPIC_API_KEY hoặc hồ sơ `ant auth login`.
    return anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()


def _error_message(exc: Exception) -> str:
    try:
        import anthropic
    except ImportError:
        return "Chưa cài thư viện anthropic. Chạy: pip install anthropic"

    if isinstance(exc, anthropic.AuthenticationError):
        return "Khóa API không đúng hoặc đã bị thu hồi. Kiểm tra lại khóa."
    if isinstance(exc, anthropic.PermissionDeniedError):
        return "Khóa API không có quyền dùng mô hình này."
    if isinstance(exc, anthropic.NotFoundError):
        return f"Không tìm thấy mô hình {MODEL}."
    if isinstance(exc, anthropic.RateLimitError):
        return "Gọi quá nhiều trong thời gian ngắn hoặc hết hạn mức. Thử lại sau ít phút."
    if isinstance(exc, anthropic.BadRequestError):
        return f"Yêu cầu bị từ chối: {exc.message}"
    if isinstance(exc, anthropic.APIStatusError):
        if exc.status_code >= 500:
            return f"Máy chủ Claude đang lỗi ({exc.status_code}). Thử lại sau."
        return f"Lỗi API ({exc.status_code}): {exc.message}"
    if isinstance(exc, anthropic.APIConnectionError):
        return "Không kết nối được tới Claude. Kiểm tra mạng."
    if "api_key" in str(exc).lower() or "auth" in str(exc).lower():
        return "Chưa có khóa API. Nhập khóa ở ô bên trên hoặc thêm vào secrets.toml."
    return f"Lỗi không xác định: {exc}"


def write_note(
    sig: QuantamentalSignal,
    prices: dict[str, float] | None = None,
    api_key: str | None = None,
    client: Any = None,
    force: bool = False,
    cache_path: Path | None = None,
    as_of: str | None = None,
    provider: str = "claude",
    model: str | None = None,
) -> AnalystNote:
    """Viết (hoặc lấy lại từ bộ nhớ đệm) bản nhận định cho một mã.

    provider = "claude" (mặc định) hoặc "openai".
    """
    facts = build_facts(sig, prices, as_of=as_of)
    fp = fingerprint(facts)
    if not force:
        hit = cached_note(sig.ticker, fp, cache_path, day=as_of)
        if hit is not None:
            return hit

    if provider == "openai":
        return _write_note_openai(sig, facts, fp, api_key, model or OPENAI_DEFAULT_MODEL,
                                  client, cache_path, day=as_of or "")

    try:
        client = client or _make_client(api_key)
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": "DỮ KIỆN:\n\n" + facts}],
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except Exception as exc:  # noqa: BLE001 - mọi lỗi đều trả về giao diện
        return AnalystNote(ticker=sig.ticker, ok=False, error=_error_message(exc),
                           model=MODEL, fingerprint=fp)

    stop = getattr(response, "stop_reason", None)
    if stop == "refusal":
        return AnalystNote(ticker=sig.ticker, ok=False, model=MODEL, fingerprint=fp,
                           error="Claude từ chối viết nhận định cho dữ kiện này.")

    text = "\n".join(
        b.text for b in getattr(response, "content", []) if getattr(b, "type", "") == "text"
    ).strip()
    if not text:
        return AnalystNote(ticker=sig.ticker, ok=False, model=MODEL, fingerprint=fp,
                           error="Claude không trả về nội dung.")
    if stop == "max_tokens":
        text += "\n\n*(Bản nhận định bị cắt do quá dài.)*"

    usage = getattr(response, "usage", None)
    note = AnalystNote(
        ticker=sig.ticker,
        ok=True,
        text=text,
        model=str(getattr(response, "model", MODEL) or MODEL),
        created=datetime.now().strftime("%Y-%m-%d %H:%M"),
        fingerprint=fp,
        day=as_of or "",
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
    )
    _save_note(note, cache_path)
    return note


# ---------------------------------------------------------------------------
# Gọi OpenAI (GPT)
# ---------------------------------------------------------------------------
def _openai_error_message(exc: Exception, model: str) -> str:
    try:
        import openai
    except ImportError:
        return "Chưa cài thư viện openai. Chạy: pip install openai"

    if isinstance(exc, openai.AuthenticationError):
        return "Khóa OpenAI không đúng hoặc đã bị thu hồi. Kiểm tra lại khóa."
    if isinstance(exc, openai.PermissionDeniedError):
        return f"Khóa OpenAI không có quyền dùng mô hình {model}."
    if isinstance(exc, openai.NotFoundError):
        return f"Tài khoản OpenAI không dùng được mô hình {model}. Đổi tên mô hình rồi thử lại."
    if isinstance(exc, openai.RateLimitError):
        if "insufficient_quota" in str(exc):
            return "Tài khoản OpenAI đã hết tín dụng hoặc chạm giới hạn chi tiêu."
        return "Gọi quá nhiều trong thời gian ngắn. Thử lại sau ít phút."
    if isinstance(exc, openai.BadRequestError):
        return f"Yêu cầu bị OpenAI từ chối: {getattr(exc, 'message', exc)}"
    if isinstance(exc, openai.APIStatusError):
        return f"Lỗi OpenAI ({exc.status_code}): {getattr(exc, 'message', exc)}"
    if isinstance(exc, openai.APIConnectionError):
        return "Không kết nối được tới OpenAI. Kiểm tra mạng."
    if "api_key" in str(exc).lower():
        return "Chưa có khóa OpenAI. Nhập khóa ở ô bên trên hoặc thêm vào secrets.toml."
    return f"Lỗi không xác định: {exc}"


def _write_note_openai(sig, facts, fp, api_key, model, client, cache_path, day="") -> AnalystNote:
    try:
        if client is None:
            import openai

            client = openai.OpenAI(api_key=api_key) if api_key else openai.OpenAI()
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "DỮ KIỆN:\n\n" + facts},
            ],
        )
    except Exception as exc:  # noqa: BLE001
        return AnalystNote(ticker=sig.ticker, ok=False, model=model, fingerprint=fp,
                           error=_openai_error_message(exc, model))

    choice = (getattr(response, "choices", None) or [None])[0]
    message = getattr(choice, "message", None)
    if getattr(message, "refusal", None):
        return AnalystNote(ticker=sig.ticker, ok=False, model=model, fingerprint=fp,
                           error="Mô hình từ chối viết nhận định cho dữ kiện này.")
    text = (getattr(message, "content", None) or "").strip()
    if not text:
        return AnalystNote(ticker=sig.ticker, ok=False, model=model, fingerprint=fp,
                           error="Mô hình không trả về nội dung.")
    if getattr(choice, "finish_reason", None) == "length":
        text += "\n\n*(Bản nhận định bị cắt do quá dài.)*"

    usage = getattr(response, "usage", None)
    note = AnalystNote(
        ticker=sig.ticker,
        ok=True,
        text=text,
        model=str(getattr(response, "model", model) or model),
        created=datetime.now().strftime("%Y-%m-%d %H:%M"),
        fingerprint=fp,
        day=day,
        input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
    )
    _save_note(note, cache_path)
    return note


MANUAL_MODEL = "Claude Pro (claude.ai, dán tay)"


def build_chat_prompt(facts: str) -> str:
    """Câu lệnh đầy đủ để dán vào claude.ai (gói Pro không có API)."""
    return SYSTEM_PROMPT + "\n\n---\nDỮ KIỆN:\n\n" + facts


def save_manual_note(
    sig: QuantamentalSignal,
    text: str,
    prices: dict[str, float] | None = None,
    as_of: str | None = None,
    cache_path: Path | None = None,
) -> AnalystNote:
    """Lưu bản nhận định người dùng dán về từ claude.ai, gắn với dữ kiện hiện tại."""
    text = (text or "").strip()
    fp = fingerprint(build_facts(sig, prices, as_of=as_of))
    if not text:
        return AnalystNote(ticker=sig.ticker, ok=False, model=MANUAL_MODEL, fingerprint=fp,
                           error="Chưa dán nội dung trả lời của Claude.")
    note = AnalystNote(ticker=sig.ticker, ok=True, text=text, model=MANUAL_MODEL,
                       created=datetime.now().strftime("%Y-%m-%d %H:%M"), fingerprint=fp,
                       day=as_of or "")
    _save_note(note, cache_path)
    return note


def estimate_cost_usd(note: AnalystNote) -> float | None:
    """Chi phí ước tính theo giá niêm yết của Claude Opus 5.6 ($4 / $20 mỗi triệu token).

    Trả về None với mô hình khác (GPT): giá OpenAI thay đổi theo mô hình, xem trên trang OpenAI.
    """
    if not note.model.startswith("claude-opus-5-6"):
        return None
    return note.input_tokens * 4e-6 + note.output_tokens * 20e-6


# ---------------------------------------------------------------------------
# Hỏi đáp tự do về danh mục
# ---------------------------------------------------------------------------
CHAT_SYSTEM_PROMPT = """Bạn là trợ lý phân tích đầu tư gắn trong ứng dụng Portfolio Terminal của người dùng. Trả lời bằng tiếng Việt có dấu, ngắn gọn, dễ hiểu với người không chuyên.

Bên dưới là DỮ LIỆU ỨNG DỤNG: danh mục của người dùng (tỷ trọng, chỉ số hiệu quả và rủi ro) và dữ kiện từng mã (giá, báo cáo tài chính, tin tức, trạng thái [T, S, F]). Bạn chỉ thấy đúng phần dữ liệu này, không thấy màn hình hay các tab khác của ứng dụng.

Quy tắc:
- Câu hỏi về danh mục hay một mã cụ thể: dựa vào DỮ LIỆU ỨNG DỤNG, trích đúng con số trong đó. Không bịa số liệu.
- Nếu câu hỏi cần dữ liệu không có ở đây, nói rõ là ứng dụng chưa gửi dữ liệu đó, rồi trả lời phần còn lại nếu được.
- Được dùng kiến thức tài chính chung để giải thích khái niệm hoặc phương pháp, nhưng phải tách bạch với dữ liệu của ứng dụng (ví dụ mở đầu bằng "Về nguyên tắc chung, ...").
- Có thể nêu nhận xét và các phương án để người dùng cân nhắc, nhưng không ra lệnh mua bán chắc chắn và không hứa hẹn lợi nhuận.
- Chỉ số bằng 0 hoặc ghi "không có" là thiếu dữ liệu."""

CHAT_MAX_NEWS = 6


def build_portfolio_context(report, md=None, pf=None, as_of: str | None = None) -> str:
    """Toàn bộ dữ liệu ứng dụng gửi kèm câu hỏi: danh mục + dữ kiện từng mã (tin rút gọn)."""
    parts = ["=== DANH MỤC CỦA NGƯỜI DÙNG ==="]
    tickers = list(getattr(report, "per_ticker", {}) or {})
    weights = None
    if pf is not None and getattr(pf, "weights", None) is not None:
        try:
            weights = dict(zip(getattr(pf, "tickers", tickers), [float(x) for x in pf.weights]))
        except Exception:
            weights = None
    if weights:
        parts.append("Tỷ trọng hiện tại: " + ", ".join(f"{t} {w:.1%}" for t, w in weights.items()))
    else:
        parts.append("Tỷ trọng hiện tại: không có")
    metrics = getattr(pf, "metrics", None) or {}
    labels = {
        "total_return": ("Tổng lợi nhuận", "%"), "benchmark_total_return": ("Lợi nhuận chỉ số so sánh", "%"),
        "cagr": ("Tăng trưởng kép mỗi năm (CAGR)", "%"), "volatility": ("Biến động năm", "%"),
        "sharpe": ("Sharpe", ""), "alpha": ("Vượt chỉ số so sánh", " điểm %"),
        "market_beta": ("Beta toàn kỳ", ""), "rolling_beta_latest": ("Beta 20 phiên gần nhất", ""),
    }
    for k, (name, unit) in labels.items():
        if k in metrics:
            try:
                parts.append(f"- {name}: {float(metrics[k]):.2f}{unit}")
            except (TypeError, ValueError):
                pass
    try:
        idx = md.prices.index
        parts.append(f"- Giai đoạn dữ liệu giá: {pd.Timestamp(idx[0]):%Y-%m-%d} đến {pd.Timestamp(idx[-1]):%Y-%m-%d}")
    except Exception:
        pass

    for tk in tickers:
        try:
            prices = price_snapshot(md.prices[tk]) if md is not None else {}
        except Exception:
            prices = {}
        parts += ["", f"=== MÃ {tk} ===",
                  build_facts(report.per_ticker[tk], prices, as_of=as_of, max_news=CHAT_MAX_NEWS)]
    return "\n".join(parts)


@dataclass
class ChatReply:
    ok: bool
    text: str = ""
    error: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0


def ask(
    question: str,
    context: str,
    history: list[dict] | None = None,
    provider: str = "openai",
    api_key: str | None = None,
    model: str | None = None,
    client: Any = None,
) -> ChatReply:
    """Gửi một câu hỏi tự do kèm dữ liệu ứng dụng và lịch sử trò chuyện."""
    question = (question or "").strip()
    if not question:
        return ChatReply(ok=False, error="Chưa nhập câu hỏi.")
    system = CHAT_SYSTEM_PROMPT + "\n\n--- DỮ LIỆU ỨNG DỤNG ---\n\n" + context
    turns = [{"role": m["role"], "content": m["content"]} for m in (history or [])
             if m.get("role") in ("user", "assistant") and m.get("content")]
    turns.append({"role": "user", "content": question})

    if provider == "openai":
        model = model or OPENAI_DEFAULT_MODEL
        try:
            if client is None:
                import openai

                client = openai.OpenAI(api_key=api_key) if api_key else openai.OpenAI()
            r = client.chat.completions.create(
                model=model, messages=[{"role": "system", "content": system}] + turns)
        except Exception as exc:  # noqa: BLE001
            return ChatReply(ok=False, error=_openai_error_message(exc, model), model=model)
        choice = (getattr(r, "choices", None) or [None])[0]
        msg = getattr(choice, "message", None)
        if getattr(msg, "refusal", None):
            return ChatReply(ok=False, error="Mô hình từ chối trả lời câu hỏi này.", model=model)
        text = (getattr(msg, "content", None) or "").strip()
        usage = getattr(r, "usage", None)
        return ChatReply(ok=bool(text), text=text, error="" if text else "Mô hình không trả lời.",
                         model=str(getattr(r, "model", model) or model),
                         input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                         output_tokens=int(getattr(usage, "completion_tokens", 0) or 0))

    model = MODEL
    try:
        client = client or _make_client(api_key)
        r = client.beta.messages.create(
            model=model, max_tokens=MAX_TOKENS, system=system, messages=turns,
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
    except Exception as exc:  # noqa: BLE001
        return ChatReply(ok=False, error=_error_message(exc), model=model)
    if getattr(r, "stop_reason", None) == "refusal":
        return ChatReply(ok=False, error="Claude từ chối trả lời câu hỏi này.", model=model)
    text = "\n".join(b.text for b in getattr(r, "content", []) if getattr(b, "type", "") == "text").strip()
    usage = getattr(r, "usage", None)
    return ChatReply(ok=bool(text), text=text, error="" if text else "Claude không trả lời.",
                     model=str(getattr(r, "model", model) or model),
                     input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
                     output_tokens=int(getattr(usage, "output_tokens", 0) or 0))
