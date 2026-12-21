"""
quantamental/optimizer_bridge.py — Cầu nối Quantamental AI -> Black-Litterman & Order Sizing.

Chuyển hóa bộ ba tín hiệu [T, S, F] và điểm số từ Dual-RAG thành:
  1. Vector quan điểm kỳ vọng lợi suất (Views Q) & độ tin cậy (Omega)
  2. Ràng buộc trần tỷ trọng theo Ma trận Chân lý 8 trạng thái (VD: Bull Trap = 0%, FOMO <= 10%)
  3. Lợi suất hậu nghiệm Black-Litterman kết hợp ma trận hiệp phương sai co ngót Ledoit-Wolf
  4. Tỷ trọng tối ưu có kiểm soát rủi ro (Constrained Max Sharpe) + Phiếu lệnh thực thi.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from core.alloc_lab import TRADING_DAYS, ledoit_wolf_cov, performance

# Quy tắc ánh xạ 8 trạng thái [T, S, F] -> (alpha_tilt_range, base_confidence, max_weight_cap, status_tag)
# - alpha_tilt: mức cộng/trừ vào lợi suất cân bằng thị trường (năm hóa)
# - base_confidence: độ tin cậy của quan điểm trong mô hình Black-Litterman (0 -> 1)
# - cap_mode: "max" (dùng trần danh mục), "tight" (giới hạn chặt), "zero" (blacklist 0%)
VIEW_RULES: Dict[str, Dict[str, object]] = {
    "[1, 1, 1]": {
        "tilt_base": 0.05,
        "tilt_bonus": 0.05,
        "confidence": 0.80,
        "cap": None,  # dùng max_weight của người dùng
        "tag": "⭐ Tín hiệu Vàng · Tăng vốn BL",
        "role": "boosted",
    },
    "[1, 0, 1]": {
        "tilt_base": 0.03,
        "tilt_bonus": 0.04,
        "confidence": 0.70,
        "cap": None,
        "tag": "💎 Ngọc Trong Đá · Tích lũy BL",
        "role": "boosted",
    },
    "[0, 1, 1]": {
        "tilt_base": 0.01,
        "tilt_bonus": 0.02,
        "confidence": 0.55,
        "cap": 0.25,
        "tag": "⏳ Vùng Nén · Giữ thăm dò (≤25%)",
        "role": "capped",
    },
    "[1, 1, 0]": {
        "tilt_base": -0.02,
        "tilt_bonus": 0.0,
        "confidence": 0.50,
        "cap": 0.10,
        "tag": "⚠️ FOMO · Ép trần (≤10%)",
        "role": "capped",
    },
    "[0, 0, 1]": {
        "tilt_base": -0.04,
        "tilt_bonus": 0.0,
        "confidence": 0.55,
        "cap": 0.08,
        "tag": "🪤 Bẫy Giá Trị · Hạn chế (≤8%)",
        "role": "capped",
    },
    "[1, 0, 0]": {
        "tilt_base": -0.10,
        "tilt_bonus": 0.0,
        "confidence": 0.90,
        "cap": 0.0,
        "tag": "🚨 Bull Trap · Blacklist (0%)",
        "role": "blacklisted",
    },
    "[0, 1, 0]": {
        "tilt_base": -0.10,
        "tilt_bonus": 0.0,
        "confidence": 0.88,
        "cap": 0.0,
        "tag": "📢 Bánh Vẽ PR · Blacklist (0%)",
        "role": "blacklisted",
    },
    "[0, 0, 0]": {
        "tilt_base": -0.12,
        "tilt_bonus": 0.0,
        "confidence": 0.92,
        "cap": 0.0,
        "tag": "⛔ Né Tránh · Blacklist (0%)",
        "role": "blacklisted",
    },
}


@dataclass
class QuantamentalBLResult:
    """Kết quả phân bổ Black-Litterman được dẫn hướng bởi Quantamental AI."""

    tickers: List[str]
    weights: np.ndarray
    prior_weights: np.ndarray
    pi_mu: pd.Series
    views_q: pd.Series
    confidences: pd.Series
    bl_mu: pd.Series
    max_caps: pd.Series
    expected_return: float
    volatility: float
    sharpe: float
    blacklisted: List[str] = field(default_factory=list)
    boosted: List[str] = field(default_factory=list)
    capped: List[str] = field(default_factory=list)
    views_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    all_blacklisted_fallback: bool = False


def _regularized_cov(returns: pd.DataFrame) -> pd.DataFrame:
    """Tính hiệp phương sai Ledoit-Wolf năm hóa có bảo vệ ma trận suy biến."""
    clean = returns.dropna(how="all").fillna(0.0)
    if len(clean) >= 3 and clean.shape[1] >= 2:
        cov = ledoit_wolf_cov(clean)
    else:
        cov = clean.cov() * TRADING_DAYS

    cov = cov.fillna(0.0)
    arr = cov.to_numpy(dtype=float).copy()
    # Đảm bảo ma trận đối xứng và xác định dương nhẹ khi dữ liệu quá phẳng (như fixture tuyến tính)
    arr = 0.5 * (arr + arr.T)
    diag = np.diag(arr)
    floor_var = 1e-6
    if np.any(diag < floor_var):
        np.fill_diagonal(arr, np.maximum(diag, floor_var))
    return pd.DataFrame(arr, index=cov.index, columns=cov.columns)


def build_quantamental_views(
    tickers: List[str],
    report,
    pi_mu: pd.Series,
    max_weight: float = 0.50,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, str], List[str], List[str], List[str]]:
    """
    Chuyển QuantamentalReport thành:
      - views: dict[ticker, expected_return_view]
      - confs: dict[ticker, confidence in (0, 1)]
      - caps:  dict[ticker, upper_bound_weight]
      - tags:  dict[ticker, action_tag]
      - blacklisted, boosted, capped
    """
    views: Dict[str, float] = {}
    confs: Dict[str, float] = {}
    caps: Dict[str, float] = {}
    tags: Dict[str, str] = {}
    blacklisted: List[str] = []
    boosted: List[str] = []
    capped: List[str] = []

    for tk in tickers:
        sig = report.per_ticker.get(tk) if report is not None else None
        pi_i = float(pi_mu.get(tk, 0.08))

        if sig is None:
            views[tk] = pi_i
            confs[tk] = 0.50
            caps[tk] = float(max_weight)
            tags[tk] = "Giữ trung tính"
            continue

        rule = VIEW_RULES.get(sig.pattern_code)
        if rule is None:
            views[tk] = pi_i
            confs[tk] = 0.50
            caps[tk] = float(max_weight)
            tags[tk] = "Giữ trung tính"
            continue

        s_score = float(np.clip(sig.sentiment.score, 0.0, 1.0))
        f_score = float(np.clip(sig.fundamental.score, 0.0, 1.0))
        quality = 0.45 * s_score + 0.55 * f_score

        tilt = float(rule["tilt_base"]) + float(rule["tilt_bonus"]) * quality
        views[tk] = pi_i + tilt

        # Độ tin cậy điều chỉnh theo mức độ rõ nét của điểm số S, F
        base_c = float(rule["confidence"])
        clarity = abs(quality - 0.5) * 0.20
        confs[tk] = float(np.clip(base_c + clarity, 0.15, 0.95))

        cap_val = rule["cap"]
        if cap_val is None:
            caps[tk] = float(max_weight)
        else:
            caps[tk] = float(min(float(cap_val), max_weight)) if float(cap_val) > 0 else 0.0

        tags[tk] = str(rule["tag"])
        role = rule["role"]
        if role == "blacklisted":
            blacklisted.append(tk)
        elif role == "boosted":
            boosted.append(tk)
        elif role == "capped":
            capped.append(tk)

    return views, confs, caps, tags, blacklisted, boosted, capped


def black_litterman_per_asset(
    cov: pd.DataFrame,
    prior_weights: np.ndarray,
    views: Dict[str, float],
    confidences: Dict[str, float],
    risk_aversion: float = 2.5,
    tau: float = 0.05,
) -> Tuple[pd.Series, pd.Series]:
    """
    Tính lợi suất cân bằng thị trường Π và lợi suất hậu nghiệm Black-Litterman μ_BL
    với độ tin cậy riêng biệt c_i cho từng cổ phiếu (He & Litterman / Idzorek diagonal Omega).
    """
    assets = list(cov.index)
    n = len(assets)
    w_mkt = np.asarray(prior_weights, dtype=float).ravel()
    if w_mkt.sum() <= 0:
        w_mkt = np.repeat(1.0 / max(n, 1), n)
    else:
        w_mkt = w_mkt / w_mkt.sum()

    sigma = cov.to_numpy(dtype=float)
    pi = risk_aversion * (sigma @ w_mkt)
    pi_series = pd.Series(pi, index=assets, name="pi_mu")

    rows, q_vals, omega_diag = [], [], []
    tau_sigma = tau * sigma

    for idx, tk in enumerate(assets):
        if tk not in views:
            continue
        row = np.zeros(n, dtype=float)
        row[idx] = 1.0
        rows.append(row)
        q_vals.append(float(views[tk]))
        c_i = float(np.clip(confidences.get(tk, 0.5), 1e-3, 0.999))
        prior_view_var = max(float(row @ tau_sigma @ row.T), 1e-8)
        omega_diag.append(prior_view_var * (1.0 - c_i) / c_i)

    if not rows:
        return pi_series, pi_series.rename("bl_mu")

    P = np.vstack(rows)
    Q = np.asarray(q_vals, dtype=float)
    Omega = np.diag(omega_diag)

    inv_ts = np.linalg.pinv(tau_sigma)
    inv_om = np.linalg.pinv(Omega)
    post = np.linalg.pinv(inv_ts + P.T @ inv_om @ P) @ (inv_ts @ pi + P.T @ inv_om @ Q)
    return pi_series, pd.Series(post, index=assets, name="bl_mu")


def _solve_constrained_max_sharpe(
    mu: pd.Series,
    cov: pd.DataFrame,
    upper_bounds: np.ndarray,
    rf: float = 0.0,
) -> np.ndarray:
    """
    Giải bài toán tối ưu Max Sharpe với trần tỷ trọng riêng w_i <= upper_bounds[i].
    Tự động xử lý trường hợp tổng trần < 1.0 (nới nhẹ cho các mã không bị blacklist).
    """
    n = len(mu)
    hi = np.asarray(upper_bounds, dtype=float).copy()
    active_mask = hi > 1e-9

    if not np.any(active_mask):
        return np.repeat(1.0 / n, n)

    # Nếu tổng các trần > 0 nhưng < 1 (VD chỉ có 1 mã [1,1,1] và 1 mã [0,1,1] trần 25%),
    # nới đều trần của nhóm active để bài toán có nghiệm tổng bằng 1.0
    if hi[active_mask].sum() < 1.0 - 1e-6:
        scale = 1.0 / hi[active_mask].sum()
        hi[active_mask] = np.minimum(1.0, hi[active_mask] * scale)

    bounds = tuple((0.0, float(hi[i])) for i in range(n))
    x0 = hi.copy()
    x0 = x0 / x0.sum()

    mu_arr = mu.to_numpy(dtype=float)
    cov_arr = cov.to_numpy(dtype=float)

    def neg_sharpe(w: np.ndarray) -> float:
        ret = float(w @ mu_arr)
        vol = float(np.sqrt(max(float(w @ cov_arr @ w), 1e-12)))
        return -(ret - rf) / vol

    res = minimize(
        neg_sharpe,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=({"type": "eq", "fun": lambda x: np.sum(x) - 1.0},),
        options={"maxiter": 400, "ftol": 1e-10},
    )

    if res.success and np.isfinite(res.x).all():
        w = np.clip(res.x, 0.0, hi)
    else:
        w = x0

    # Đảm bảo mã bị blacklist = 0 tuyệt đối
    w[~active_mask] = 0.0
    s = w.sum()
    return (w / s) if s > 0 else np.repeat(1.0 / n, n)


def optimize_quantamental_bl(
    returns: pd.DataFrame,
    report,
    prior_weights: Optional[np.ndarray] = None,
    max_weight: float = 0.55,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
) -> QuantamentalBLResult:
    """
    Pipeline hoàn chỉnh:
      Quantamental [T, S, F] -> Views (Q, c) & Bounds -> Black-Litterman -> Constrained Max Sharpe.
    """
    tickers = list(returns.columns)
    n = len(tickers)
    if n == 0:
        raise ValueError("Danh sách cổ phiếu rỗng.")

    if prior_weights is None or len(prior_weights) != n or np.sum(prior_weights) <= 0:
        w_prior = np.repeat(1.0 / n, n)
    else:
        w_prior = np.asarray(prior_weights, dtype=float)
        w_prior = w_prior / w_prior.sum()

    cov = _regularized_cov(returns)

    # 1. Tính lợi suất cân bằng thị trường sơ cấp Π = λ Σ w_prior
    pi_mu = pd.Series(
        risk_aversion * (cov.to_numpy(dtype=float) @ w_prior),
        index=tickers,
        name="pi_mu",
    )

    # 2. Sinh Investor Views & Trần tỷ trọng từ Ma trận Chân lý
    views, confs, caps, tags, blacklisted, boosted, capped = build_quantamental_views(
        tickers=tickers,
        report=report,
        pi_mu=pi_mu,
        max_weight=max_weight,
    )

    # 3. Pha trộn Bayes Black-Litterman
    pi_series, bl_mu = black_litterman_per_asset(
        cov=cov,
        prior_weights=w_prior,
        views=views,
        confidences=confs,
        risk_aversion=risk_aversion,
        tau=tau,
    )

    # 4. Tối ưu hóa tỷ trọng có ràng buộc rủi ro & trần trạng thái
    upper_bounds = np.array([caps[t] for t in tickers], dtype=float)
    all_blacklisted = bool(np.all(upper_bounds <= 1e-9))
    if all_blacklisted:
        w_opt = w_prior.copy()
    else:
        w_opt = _solve_constrained_max_sharpe(bl_mu, cov, upper_bounds)

    exp_ret, vol, sharpe = performance(w_opt, bl_mu, cov)

    # 5. Bảng giải trình chi tiết từng mã
    rows = []
    for i, tk in enumerate(tickers):
        sig = report.per_ticker.get(tk) if report is not None else None
        p_code = sig.pattern_code if sig else "N/A"
        tsf_score = (
            round(0.30 * sig.T + 0.30 * sig.sentiment.score + 0.40 * sig.fundamental.score, 2)
            if sig else 0.50
        )
        rows.append({
            "Mã CP": tk,
            "Trạng thái [T,S,F]": p_code,
            "Điểm TSF": tsf_score,
            "Cân bằng Π": round(float(pi_series[tk]) * 100, 2),
            "View AI (Q)": round(float(views[tk]) * 100, 2),
            "Hậu nghiệm μ_BL": round(float(bl_mu[tk]) * 100, 2),
            "Độ tin cậy": round(float(confs[tk]) * 100, 0),
            "Trần w_max %": round(float(caps[tk]) * 100, 1),
            "Tỷ trọng cũ %": round(float(w_prior[i]) * 100, 1),
            "Tỷ trọng BL %": round(float(w_opt[i]) * 100, 1),
            "Chênh lệch %": round((float(w_opt[i]) - float(w_prior[i])) * 100, 1),
            "Hành động": "⚠️ Fallback (Toàn rổ xấu)" if all_blacklisted else tags[tk],
        })

    views_df = pd.DataFrame(rows)

    return QuantamentalBLResult(
        tickers=tickers,
        weights=w_opt,
        prior_weights=w_prior,
        pi_mu=pi_series,
        views_q=pd.Series([views[t] for t in tickers], index=tickers, name="views_q"),
        confidences=pd.Series([confs[t] for t in tickers], index=tickers, name="confidences"),
        bl_mu=bl_mu,
        max_caps=pd.Series([caps[t] for t in tickers], index=tickers, name="max_caps"),
        expected_return=exp_ret,
        volatility=vol,
        sharpe=sharpe,
        blacklisted=blacklisted,
        boosted=boosted,
        capped=capped,
        views_df=views_df,
        all_blacklisted_fallback=all_blacklisted,
    )
