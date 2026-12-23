"""Kiểm thử gửi cảnh báo qua email (``core/email_alerts.py``).

Dùng máy chủ SMTP giả: không có thư thật nào được gửi đi.

    pytest tests/test_email_alerts.py -v
"""

from __future__ import annotations

import smtplib

import pandas as pd
import pytest

from core import alerts
from core import email_alerts as em


def _alerts() -> list[alerts.Alert]:
    return [alerts.Alert("CONCENTRATION", "Danh mục quá tập trung",
                         "2 mã JNJ (28.7%), KO (28.2%) vượt ngưỡng 20.0%.",
                         alerts.Severity.WARNING, 0.287, 0.20)]


def _risk_table() -> pd.DataFrame:
    return pd.DataFrame([
        {"Mã": "JNJ", "Tỷ trọng": 0.287, "Góp vào rủi ro": 0.351,
         "Sụt giảm tối đa (1 năm)": -0.11, "Biến động 20 phiên": 0.214,
         "Beta": -0.03, "VaR 95%": -0.021, "Vượt ngưỡng": "tỷ trọng"},
        {"Mã": "AAPL", "Tỷ trọng": 0.102, "Góp vào rủi ro": 0.093,
         "Sụt giảm tối đa (1 năm)": -0.127, "Biến động 20 phiên": 0.226,
         "Beta": 0.58, "VaR 95%": -0.021, "Vượt ngưỡng": "—"},
    ])


CFG = em.SMTPConfig("smtp.example.com", 587, "bot@example.com", "app-pass", "Bot <bot@example.com>")


class FakeSMTP:
    """Ghi lại các bước thay vì kết nối mạng."""

    last: "FakeSMTP | None" = None

    def __init__(self, host, port, timeout=None, fail_login=False):
        self.host, self.port, self.calls, self.sent = host, port, [], []
        self.fail_login = fail_login
        FakeSMTP.last = self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.calls.append("quit")

    def starttls(self, context=None):
        self.calls.append("starttls")

    def login(self, user, password):
        self.calls.append(("login", user, password))
        if self.fail_login:
            raise smtplib.SMTPAuthenticationError(535, b"bad credentials")

    def send_message(self, msg):
        self.sent.append(msg)


# --------------------------------------------------------------------------
# Cấu hình & địa chỉ
# --------------------------------------------------------------------------


def test_config_from_secrets_and_env():
    sec = {"email": {"host": "smtp.gmail.com", "port": 465, "user": "a@gmail.com",
                     "password": "p"}}
    cfg = em.load_smtp_config(sec, env={})
    assert (cfg.host, cfg.port, cfg.from_addr) == ("smtp.gmail.com", 465, "a@gmail.com")

    env = {"SMTP_HOST": "h", "SMTP_USER": "u@x.com", "SMTP_PASSWORD": "p", "SMTP_SENDER": "S <u@x.com>"}
    cfg = em.load_smtp_config(None, env=env)
    assert cfg.port == 587 and cfg.from_addr == "S <u@x.com>"


def test_config_missing_returns_none():
    assert em.load_smtp_config(None, env={}) is None
    assert em.load_smtp_config({"email": {"host": "h", "user": "u"}}, env={}) is None


def test_parse_recipients():
    good, bad = em.parse_recipients("a@x.com, b@y.vn; a@x.com\nkhong-hop-le, c@z.io")
    assert good == ["a@x.com", "b@y.vn", "c@z.io"]
    assert bad == ["khong-hop-le"]


# --------------------------------------------------------------------------
# Nội dung thư
# --------------------------------------------------------------------------


def test_email_content_names_tickers():
    msg = em.build_email(_alerts(), ["a@x.com"], CFG.from_addr, "Danh mục HRP (Mỹ)", _risk_table())
    assert msg["Subject"] == "[Cảnh báo] Danh mục HRP (Mỹ): 1 cảnh báo rủi ro"
    assert msg["To"] == "a@x.com"
    text = msg.get_body(("plain",)).get_content()
    html_part = msg.get_body(("html",)).get_content()
    assert "JNJ (28.7%)" in text and "- JNJ: tỷ trọng" in text
    assert "AAPL:" not in text                         # mã không vượt ngưỡng không liệt kê
    assert "Mã nào gây rủi ro" in html_part and "28.7%" in html_part


def test_critical_subject_and_html_escaping():
    a = alerts.Alert("REGIME", "Thị trường <xấu>", "BEAR & giảm", alerts.Severity.CRITICAL, 0.9, 0.0)
    msg = em.build_email([a], ["a@x.com"], "b@x.com", "P")
    assert msg["Subject"].startswith("[Nghiêm trọng]")
    assert "&lt;xấu&gt;" in msg.get_body(("html",)).get_content()


def test_preview_shows_recipients_and_subject():
    out = em.preview_email(_alerts(), ["a@x.com"], "P", _risk_table(), sender="bot@example.com")
    assert out.startswith("Từ: bot@example.com\nTới: a@x.com\nTiêu đề: [Cảnh báo] P")


# --------------------------------------------------------------------------
# Gửi (máy chủ giả)
# --------------------------------------------------------------------------


def test_send_email_uses_starttls_login_and_sends():
    res = em.send_email(_alerts(), ["a@x.com"], CFG, "P", _risk_table(), smtp_factory=FakeSMTP)
    assert res == {"sent": True, "count": 1, "recipients": ["a@x.com"]}
    srv = FakeSMTP.last
    assert srv.calls[:2] == ["starttls", ("login", "bot@example.com", "app-pass")]
    assert len(srv.sent) == 1 and srv.sent[0]["From"] == "Bot <bot@example.com>"


def test_send_email_reports_bad_password():
    res = em.send_email(_alerts(), ["a@x.com"], CFG, smtp_factory=lambda h, p, timeout=None:
                        FakeSMTP(h, p, timeout, fail_login=True))
    assert not res["sent"] and "mật khẩu ứng dụng" in res["reason"]


@pytest.mark.parametrize("args, reason", [
    (([], ["a@x.com"], CFG), "Không có cảnh báo"),
    ((None, ["a@x.com"], None), "Chưa cấu hình"),
    ((None, [], CFG), "địa chỉ nhận"),
])
def test_send_email_guards(args, reason):
    fired, to, cfg = args
    res = em.send_email(_alerts() if fired is None else fired, to, cfg, smtp_factory=FakeSMTP)
    assert not res["sent"] and reason in res["reason"]


# --------------------------------------------------------------------------
# Tự động gửi (máy chủ giả, file cài đặt tạm)
# --------------------------------------------------------------------------

from datetime import datetime, timedelta


def _count_sends(monkeypatch):
    sent = []
    monkeypatch.setattr(em, "send_email",
                        lambda *a, **k: sent.append(a) or {"sent": True, "count": 1,
                                                          "recipients": a[1]})
    return sent


def test_auto_send_once_then_waits(tmp_path, monkeypatch):
    sent = _count_sends(monkeypatch)
    path, t0 = tmp_path / "s.json", datetime(2026, 12, 22, 9, 0)
    r1 = em.auto_send(_alerts(), ["a@x.com"], CFG, "P", settings_path=path, now=t0)
    r2 = em.auto_send(_alerts(), ["a@x.com"], CFG, "P", settings_path=path,
                      now=t0 + timedelta(hours=3))
    assert r1["sent"] and not r2["sent"] and r2["skipped"]
    assert len(sent) == 1
    assert em.load_settings(path)["last_sent_at"] == "2026-12-22T09:00:00"


def test_auto_send_again_after_cooldown(tmp_path, monkeypatch):
    sent = _count_sends(monkeypatch)
    path, t0 = tmp_path / "s.json", datetime(2026, 12, 22, 9, 0)
    em.auto_send(_alerts(), ["a@x.com"], CFG, "P", settings_path=path, now=t0)
    r = em.auto_send(_alerts(), ["a@x.com"], CFG, "P", settings_path=path,
                     now=t0 + timedelta(hours=24, minutes=1))
    assert r["sent"] and len(sent) == 2


def test_auto_send_new_ticker_counts_as_new_alert(tmp_path, monkeypatch):
    sent = _count_sends(monkeypatch)
    path, t0 = tmp_path / "s.json", datetime(2026, 12, 22, 9, 0)
    em.auto_send(_alerts(), ["a@x.com"], CFG, "P", settings_path=path, now=t0)
    changed = [alerts.Alert("CONCENTRATION", "Danh mục quá tập trung",
                            "3 mã JNJ (28.7%), KO (28.2%), XOM (21.0%) vượt ngưỡng 20.0%.",
                            alerts.Severity.WARNING, 0.287, 0.20)]
    r = em.auto_send(changed, ["a@x.com"], CFG, "P", settings_path=path,
                     now=t0 + timedelta(minutes=5))
    assert r["sent"] and len(sent) == 2


def test_signature_ignores_small_number_changes():
    a1 = _alerts()
    a2 = [alerts.Alert("CONCENTRATION", "Danh mục quá tập trung",
                       "2 mã JNJ (28.9%), KO (28.1%) vượt ngưỡng 20.0%.",
                       alerts.Severity.WARNING, 0.289, 0.20)]
    assert em.alert_signature(a1, "P", ["a@x.com"]) == em.alert_signature(a2, "P", ["A@x.com"])


def test_failed_auto_send_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(em, "send_email", lambda *a, **k: {"sent": False, "reason": "mạng lỗi"})
    path = tmp_path / "s.json"
    r = em.auto_send(_alerts(), ["a@x.com"], CFG, "P", settings_path=path)
    assert not r["sent"] and not r["skipped"] and r["reason"] == "mạng lỗi"
    assert "last_signature" not in em.load_settings(path)   # lần sau vẫn thử lại


# --------------------------------------------------------------------------
# Tài khoản gửi nhập trên trang web
# --------------------------------------------------------------------------


def test_save_and_load_account_infers_server(tmp_path):
    p = tmp_path / "acc.json"
    acc = em.save_account(" me@gmail.com ", "abcd efgh ijkl mnop", path=p)
    assert acc == {"user": "me@gmail.com", "password": "abcdefghijklmnop",
                   "host": "smtp.gmail.com", "port": 587}
    assert em.load_account(p) == acc
    assert em.smtp_server_for("x@outlook.com") == ("smtp.office365.com", 587)
    em.clear_account(p)
    assert em.load_account(p) == {}


def test_browser_account_wins_over_incomplete_secrets():
    secrets = {"email": {"host": "smtp.gmail.com", "user": "old@gmail.com", "password": ""}}
    account = {"host": "smtp.gmail.com", "port": 587, "user": "me@gmail.com", "password": "p"}
    cfg = em.load_smtp_config(secrets, env={}, account=account)
    assert cfg.user == "me@gmail.com" and cfg.password == "p"
    # tài khoản thiếu mật khẩu thì không dùng, rơi về nguồn kế tiếp
    assert em.load_smtp_config(secrets, env={}, account={"user": "me@gmail.com"}) is None


def test_send_test_email_with_fake_server():
    res = em.send_test_email(["a@x.com"], CFG, smtp_factory=FakeSMTP)
    assert res == {"sent": True, "recipients": ["a@x.com"]}
    assert FakeSMTP.last.sent[0]["Subject"].startswith("[Thử]")
    assert not em.send_test_email(["a@x.com"], None)["sent"]
