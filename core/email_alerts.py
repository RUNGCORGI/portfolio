"""Gửi cảnh báo rủi ro qua email (SMTP) — bổ sung cho webhook ở ``core/alerts.py``.

Cấu hình
--------
Thông tin đăng nhập KHÔNG nằm trong code. Hàm ``load_smtp_config`` đọc theo
thứ tự:

1. ``st.secrets["email"]`` — file ``.streamlit/secrets.toml`` trên máy chạy
   (thư mục ``.streamlit/`` đã nằm trong ``.gitignore``)::

       [email]
       host = "smtp.gmail.com"
       port = 587
       user = "ten.tai.khoan@gmail.com"
       password = "mat-khau-ung-dung-16-ky-tu"
       sender = "Portfolio Terminal <ten.tai.khoan@gmail.com>"   # tuỳ chọn

2. Biến môi trường ``SMTP_HOST``, ``SMTP_PORT``, ``SMTP_USER``,
   ``SMTP_PASSWORD``, ``SMTP_SENDER``.

Với Gmail, ``password`` là **mật khẩu ứng dụng** (App Password, cần bật xác
minh 2 bước), không phải mật khẩu đăng nhập. Cổng 587 dùng STARTTLS, cổng 465
dùng SSL.

Giống ``send_webhook``, mọi lỗi được trả về dưới dạng kết quả, không ném ngoại
lệ: dashboard không sập chỉ vì máy chủ mail từ chối.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import smtplib
import ssl
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from typing import Callable, Mapping

import pandas as pd

from core.alerts import Alert, Severity

_EMAIL_RE = re.compile(r"^[^@\s,;]+@[^@\s,;]+\.[^@\s,;]+$")


@dataclass
class SMTPConfig:
    host: str
    port: int
    user: str
    password: str
    sender: str = ""

    @property
    def from_addr(self) -> str:
        return self.sender or self.user


ACCOUNT_PATH = Path(__file__).resolve().parent.parent / "data" / "email_account.json"

# Máy chủ SMTP theo đuôi địa chỉ, để người dùng chỉ cần nhập email + mật khẩu.
_SMTP_BY_DOMAIN = {
    "gmail.com": ("smtp.gmail.com", 587),
    "googlemail.com": ("smtp.gmail.com", 587),
    "outlook.com": ("smtp.office365.com", 587),
    "hotmail.com": ("smtp.office365.com", 587),
    "live.com": ("smtp.office365.com", 587),
    "yahoo.com": ("smtp.mail.yahoo.com", 587),
}


def smtp_server_for(address: str) -> tuple[str, int]:
    """Máy chủ SMTP đoán từ địa chỉ; không nhận ra thì dùng của Gmail."""
    domain = address.rsplit("@", 1)[-1].strip().lower()
    return _SMTP_BY_DOMAIN.get(domain, ("smtp.gmail.com", 587))


def load_account(path: Path | None = None) -> dict:
    """Tài khoản gửi do người dùng nhập trên trang web (file JSON cục bộ)."""
    p = path or ACCOUNT_PATH
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_account(user: str, password: str, path: Path | None = None) -> dict:
    """Lưu tài khoản gửi; máy chủ SMTP tự suy ra từ đuôi địa chỉ."""
    host, port = smtp_server_for(user)
    acc = {"user": user.strip(), "password": password.replace(" ", "").strip(),
           "host": host, "port": port}
    p = path or ACCOUNT_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")
    return acc


def clear_account(path: Path | None = None) -> None:
    p = path or ACCOUNT_PATH
    if p.exists():
        p.unlink()


def _config_from(src: Mapping) -> SMTPConfig | None:
    host, user, password = src.get("host"), src.get("user"), src.get("password")
    if not (host and user and password):
        return None
    try:
        port = int(src.get("port") or 587)
    except (TypeError, ValueError):
        port = 587
    return SMTPConfig(str(host), port, str(user), str(password), str(src.get("sender") or ""))


def load_smtp_config(secrets: Mapping | None = None,
                     env: Mapping[str, str] | None = None,
                     account: Mapping | None = None) -> SMTPConfig | None:
    """Tài khoản gửi, lấy từ nguồn ĐẦY ĐỦ đầu tiên theo thứ tự:

    1. ``account`` — tài khoản nhập trên trang web (``load_account()``);
    2. ``secrets["email"]`` — file ``.streamlit/secrets.toml``;
    3. biến môi trường ``SMTP_HOST``, ``SMTP_PORT``, ``SMTP_USER``,
       ``SMTP_PASSWORD``, ``SMTP_SENDER``.

    Trả về ``None`` khi không nguồn nào có đủ host, user và password.
    """
    sec: dict = {}
    try:
        if secrets is not None and "email" in secrets:
            sec = dict(secrets["email"])
    except Exception:
        sec = {}
    env = os.environ if env is None else env
    env_src = {"host": env.get("SMTP_HOST"), "port": env.get("SMTP_PORT"),
               "user": env.get("SMTP_USER"), "password": env.get("SMTP_PASSWORD"),
               "sender": env.get("SMTP_SENDER")}
    for src in (account or {}, sec, env_src):
        cfg = _config_from(src)
        if cfg is not None:
            return cfg
    return None


def send_test_email(recipients: list[str], config: SMTPConfig | None, timeout: int = 15,
                    smtp_factory: Callable | None = None) -> dict:
    """Thư thử ngắn để kiểm tra tài khoản gửi. Không ném ngoại lệ."""
    if config is None:
        return {"sent": False, "reason": "Chưa có tài khoản gửi."}
    if not recipients:
        return {"sent": False, "reason": "Chưa có địa chỉ nhận hợp lệ."}
    msg = EmailMessage()
    msg["Subject"] = "[Thử] Portfolio Terminal đã kết nối email"
    msg["From"] = config.from_addr
    msg["To"] = ", ".join(recipients)
    msg.set_content("Nếu bạn đọc được thư này, tài khoản gửi đã hoạt động. "
                    "Cảnh báo rủi ro sẽ được gửi tới địa chỉ này.\n\n"
                    "Portfolio Terminal · Nhóm 4.")
    return _deliver(msg, config, timeout, smtp_factory, recipients)


def parse_recipients(raw: str) -> tuple[list[str], list[str]]:
    """Tách chuỗi địa chỉ (phẩy, chấm phẩy hoặc xuống dòng) → (hợp lệ, không hợp lệ)."""
    parts = [p.strip() for p in re.split(r"[,;\n]+", raw or "") if p.strip()]
    good = list(dict.fromkeys(p for p in parts if _EMAIL_RE.match(p)))
    bad = [p for p in parts if not _EMAIL_RE.match(p)]
    return good, bad


# --------------------------------------------------------------------------
# Nội dung thư
# --------------------------------------------------------------------------


def _subject(alerts: list[Alert], portfolio: str) -> str:
    crit = sum(1 for a in alerts if a.severity == Severity.CRITICAL)
    tag = "[Nghiêm trọng]" if crit else "[Cảnh báo]"
    return f"{tag} {portfolio}: {len(alerts)} cảnh báo rủi ro"


_PCT_COLS = {"Tỷ trọng", "Góp vào rủi ro", "Sụt giảm tối đa (1 năm)", "Biến động 20 phiên"}


def _fmt_cell(col: str, v) -> str:
    if isinstance(v, (int, float)) and pd.notna(v):
        if col in _PCT_COLS:
            return f"{v:.1%}"
        if col == "VaR 95%":
            return f"{v:.2%}"
        if col == "Beta":
            return f"{v:.2f}"
    return "—" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)


def build_email_text(alerts: list[Alert], portfolio: str,
                     risk_table: pd.DataFrame | None = None) -> str:
    """Bản thư dạng chữ thuần — cũng dùng cho chế độ xem trước."""
    crit = sum(1 for a in alerts if a.severity == Severity.CRITICAL)
    lines = [f"Cảnh báo rủi ro — {portfolio}",
             f"{len(alerts)} cảnh báo ({crit} nghiêm trọng)", ""]
    for a in alerts:
        lines += [f"• {a.severity.value} · {a.title}", f"  {a.message}", ""]
    if risk_table is not None and not risk_table.empty:
        risky = risk_table[risk_table.get("Vượt ngưỡng", "—") != "—"]
        if not risky.empty:
            lines.append("Mã vượt ngưỡng:")
            for _, r in risky.iterrows():
                lines.append(
                    f"  - {r['Mã']}: {r['Vượt ngưỡng']} "
                    f"(tỷ trọng {_fmt_cell('Tỷ trọng', r['Tỷ trọng'])}, "
                    f"góp {_fmt_cell('Góp vào rủi ro', r['Góp vào rủi ro'])} rủi ro)"
                )
            lines.append("")
    lines.append("Gửi tự động từ Portfolio Terminal · Nhóm 4.")
    return "\n".join(lines)


def build_email_html(alerts: list[Alert], portfolio: str,
                     risk_table: pd.DataFrame | None = None) -> str:
    """Bản thư HTML: danh sách cảnh báo + bảng rủi ro từng mã."""
    esc = html.escape
    crit = sum(1 for a in alerts if a.severity == Severity.CRITICAL)
    items = "".join(
        f"<li style='margin-bottom:8px'><b>{esc(a.severity.value)} · {esc(a.title)}</b>"
        f"<br>{esc(a.message)}</li>"
        for a in alerts
    )
    table_html = ""
    if risk_table is not None and not risk_table.empty:
        cols = list(risk_table.columns)
        head = "".join(f"<th style='text-align:left;padding:4px 8px;border-bottom:1px solid #ccc'>"
                       f"{esc(c)}</th>" for c in cols)
        body = ""
        for _, r in risk_table.iterrows():
            flagged = r.get("Vượt ngưỡng", "—") != "—"
            bg = " style='background:#fde8e4'" if flagged else ""
            cells = "".join(f"<td style='padding:4px 8px'>{esc(_fmt_cell(c, r[c]))}</td>"
                            for c in cols)
            body += f"<tr{bg}>{cells}</tr>"
        table_html = (
            "<h3 style='margin:16px 0 6px'>Mã nào gây rủi ro</h3>"
            f"<table style='border-collapse:collapse;font-size:13px'><tr>{head}</tr>{body}</table>"
            "<p style='color:#666;font-size:12px'>Dòng tô màu là mã có chỉ số vượt ngưỡng.</p>"
        )
    return (
        "<div style='font-family:Arial,sans-serif;font-size:14px;color:#222'>"
        f"<h2 style='margin:0 0 4px'>Cảnh báo rủi ro — {esc(portfolio)}</h2>"
        f"<p style='margin:0 0 12px;color:#555'>{len(alerts)} cảnh báo ({crit} nghiêm trọng)</p>"
        f"<ul style='padding-left:18px'>{items}</ul>{table_html}"
        "<p style='color:#888;font-size:12px'>Gửi tự động từ Portfolio Terminal · Nhóm 4.</p>"
        "</div>"
    )


def build_email(alerts: list[Alert], recipients: list[str], sender: str, portfolio: str,
                risk_table: pd.DataFrame | None = None) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = _subject(alerts, portfolio)
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    msg.set_content(build_email_text(alerts, portfolio, risk_table))
    msg.add_alternative(build_email_html(alerts, portfolio, risk_table), subtype="html")
    return msg


def preview_email(alerts: list[Alert], recipients: list[str], portfolio: str,
                  risk_table: pd.DataFrame | None = None, sender: str = "(chưa cấu hình)") -> str:
    """Nội dung thư sẽ gửi, dạng chữ — dùng khi bật "Chỉ xem trước"."""
    return (f"Từ: {sender}\nTới: {', '.join(recipients) or '(chưa nhập)'}\n"
            f"Tiêu đề: {_subject(alerts, portfolio)}\n\n"
            + build_email_text(alerts, portfolio, risk_table))


# --------------------------------------------------------------------------
# Gửi
# --------------------------------------------------------------------------


def send_email(
    alerts: list[Alert],
    recipients: list[str],
    config: SMTPConfig | None,
    portfolio: str = "Danh mục",
    risk_table: pd.DataFrame | None = None,
    timeout: int = 15,
    smtp_factory: Callable | None = None,
) -> dict:
    """Gửi thư cảnh báo. Trả về ``{"sent": bool, ...}``, không ném ngoại lệ.

    ``smtp_factory`` chỉ dùng cho kiểm thử (thay máy chủ thật bằng máy chủ giả).
    """
    if not alerts:
        return {"sent": False, "reason": "Không có cảnh báo nào để gửi."}
    if config is None:
        return {"sent": False, "reason": "Chưa cấu hình tài khoản gửi mail "
                "(xem mục [email] trong .streamlit/secrets.toml)."}
    if not recipients:
        return {"sent": False, "reason": "Chưa có địa chỉ nhận hợp lệ."}

    msg = build_email(alerts, recipients, config.from_addr, portfolio, risk_table)
    res = _deliver(msg, config, timeout, smtp_factory, recipients)
    if res.get("sent"):
        res["count"] = len(alerts)
    return res


def _deliver(msg: EmailMessage, config: SMTPConfig, timeout: int,
             smtp_factory: Callable | None, recipients: list[str]) -> dict:
    """Kết nối SMTP, đăng nhập và gửi một thư. Mọi lỗi trả về dưới dạng kết quả."""
    try:
        if smtp_factory is not None:
            server = smtp_factory(config.host, config.port, timeout=timeout)
            use_ssl = False
        elif config.port == 465:
            server = smtplib.SMTP_SSL(config.host, config.port, timeout=timeout,
                                      context=ssl.create_default_context())
            use_ssl = True
        else:
            server = smtplib.SMTP(config.host, config.port, timeout=timeout)
            use_ssl = False
        with server:
            if not use_ssl:
                server.starttls(context=ssl.create_default_context())
            server.login(config.user, config.password)
            server.send_message(msg)
        return {"sent": True, "recipients": recipients}
    except (smtplib.SMTPAuthenticationError, smtplib.SMTPServerDisconnected):
        # Gmail thường ngắt kết nối luôn (không báo lỗi 535) khi địa chỉ gửi không tồn tại.
        return {"sent": False, "reason": "Sai địa chỉ Gmail gửi hoặc mật khẩu ứng dụng. Kiểm tra lại từng chữ của địa chỉ. "
                "Với Gmail cần mật khẩu ứng dụng 16 ký tự, không phải mật khẩu đăng nhập."}
    except Exception as exc:
        return {"sent": False, "reason": f"Lỗi khi gửi mail: {exc}"}


# --------------------------------------------------------------------------
# Tự động gửi: nhớ địa chỉ nhận và chống gửi trùng
# --------------------------------------------------------------------------


SETTINGS_PATH = Path(__file__).resolve().parent.parent / "data" / "email_settings.json"
DEFAULT_COOLDOWN_HOURS = 24


def load_settings(path: Path | None = None) -> dict:
    """Địa chỉ nhận, trạng thái tự động gửi và lần gửi gần nhất (file JSON cục bộ)."""
    p = path or SETTINGS_PATH
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_settings(settings: dict, path: Path | None = None) -> None:
    p = path or SETTINGS_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")


def alert_signature(alerts: list[Alert], portfolio: str, recipients: list[str]) -> str:
    """Dấu vân tay của một lần gửi: cùng danh mục, cùng loại cảnh báo, cùng người nhận.

    Chỉ dùng mã luật + tên mã trong nội dung, không dùng con số, để tỷ trọng
    nhích 0,1% không bị coi là cảnh báo mới.
    """
    parts = [portfolio, ",".join(sorted(r.lower() for r in recipients))]
    for a in sorted(alerts, key=lambda x: x.code):
        tickers = ",".join(sorted(set(re.findall(r"\b[A-Z][A-Z0-9.^-]{0,9}\b(?= \()", a.message))))
        parts.append(f"{a.code}:{tickers}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def should_auto_send(signature: str, settings: dict, now: datetime | None = None,
                     cooldown_hours: float = DEFAULT_COOLDOWN_HOURS) -> tuple[bool, str]:
    """Gửi khi bộ cảnh báo khác lần trước, hoặc đã quá thời gian chờ."""
    now = now or datetime.now()
    last_sig = settings.get("last_signature")
    last_at = settings.get("last_sent_at")
    if last_sig != signature or not last_at:
        return True, "Có cảnh báo mới"
    try:
        nxt = datetime.fromisoformat(last_at) + timedelta(hours=cooldown_hours)
    except ValueError:
        return True, "Có cảnh báo mới"
    if now >= nxt:
        return True, f"Đã quá {cooldown_hours:g} giờ kể từ lần gửi trước"
    return False, f"Đã gửi lúc {datetime.fromisoformat(last_at):%H:%M %d/%m}, lần tới sau {nxt:%H:%M %d/%m}"


def auto_send(alerts: list[Alert], recipients: list[str], config: SMTPConfig | None,
              portfolio: str, risk_table: pd.DataFrame | None = None,
              settings_path: Path | None = None, now: datetime | None = None,
              smtp_factory: Callable | None = None) -> dict:
    """Gửi tự động nếu cần, ghi lại dấu vân tay để không gửi trùng.

    Trả về ``{"sent": bool, "skipped": bool, "reason": str}``.
    """
    if not alerts:
        return {"sent": False, "skipped": True, "reason": "Không có cảnh báo."}
    settings = load_settings(settings_path)
    sig = alert_signature(alerts, portfolio, recipients)
    ok, why = should_auto_send(sig, settings, now)
    if not ok:
        return {"sent": False, "skipped": True, "reason": why}
    res = send_email(alerts, recipients, config, portfolio, risk_table, smtp_factory=smtp_factory)
    if res.get("sent"):
        settings.update(last_signature=sig,
                        last_sent_at=(now or datetime.now()).isoformat(timespec="seconds"))
        save_settings(settings, settings_path)
        return {"sent": True, "skipped": False, "reason": why, **res}
    return {"sent": False, "skipped": False, "reason": res.get("reason", "")}
