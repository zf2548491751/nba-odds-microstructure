"""
src/output/notifier.py — Standard JSON Alert Payload Builder & Webhook Dispatcher.

Implements AI_AGENT_SPEC v2.0 Section 3.2 [OUT-2]:
- Standardized JSON payload containing match_id, side, p_sharp, p_final, residual_logit,
  odds_target, ev, stake_pct, stake_amt, top_3_shap_reasons, paper_trading.
- Supports Telegram / DingTalk / generic HTTP JSON webhooks; logs locally if URL is unset.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Sequence

import requests

logger = logging.getLogger(__name__)


def build_signal_payload(
    *,
    match_id: str,
    home_team: str,
    away_team: str,
    side: str,
    market_type: str,
    target_book: str,
    p_sharp: float,
    p_final: float,
    residual_logit: float,
    odds_target: float,
    ev: float,
    stake_pct: float,
    stake_amt: float,
    action: str,
    top_3_shap_reasons: Sequence[dict[str, Any]] | None = None,
    paper_trading: bool = True,
) -> dict[str, Any]:
    """Construct canonical alert payload for logging and webhook delivery."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "paper_trading": bool(paper_trading),
        "action": action,
        "match_id": match_id,
        "matchup": f"{away_team} @ {home_team}",
        "market_type": market_type,
        "target_book": target_book,
        "side": side,
        "p_sharp": round(float(p_sharp), 5),
        "p_final": round(float(p_final), 5),
        "residual_logit": round(float(residual_logit), 5),
        "odds_target": round(float(odds_target), 4),
        "ev": round(float(ev), 4),
        "stake_pct": round(float(stake_pct), 5),
        "stake_amt": round(float(stake_amt), 2),
        "top_3_shap_reasons": list(top_3_shap_reasons or []),
    }


def send_webhook_alert(
    payload: dict[str, Any],
    webhook_url: str | None = None,
    timeout: int = 10,
) -> bool:
    """
    Dispatch JSON payload to configured webhook (Telegram/DingTalk/Webhook).
    If webhook_url is empty, logs the formatted JSON payload locally and returns True.
    """
    if not webhook_url:
        logger.info("SIGNAL_ALERT (local log): %s", json.dumps(payload, ensure_ascii=False))
        return True

    try:
        resp = requests.post(webhook_url, json=payload, timeout=timeout)
        if 200 <= resp.status_code < 300:
            return True
        logger.warning("Webhook returned HTTP %d: %s", resp.status_code, resp.text[:200])
        return False
    except requests.RequestException as exc:
        logger.warning("Webhook dispatch failed: %s", exc)
        return False
