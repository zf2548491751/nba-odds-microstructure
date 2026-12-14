"""
scripts/run_collector.py — 24/7 Adaptive Tiered APScheduler Daemon for NBA Odds Collection.

Usage:
    python scripts/run_collector.py          # Run continuous 24/7 APScheduler daemon
    python scripts/run_collector.py --once   # Execute a single poll + score backfill and exit
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from apscheduler.schedulers.blocking import BlockingScheduler

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.input.odds_collector import OddsCollector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_collector")


def run_daemon(settings_path: str, db_path: str | None) -> None:
    collector = OddsCollector(settings_path=settings_path, db_path=db_path)
    scheduler = BlockingScheduler(timezone=timezone.utc)

    def _adaptive_poll_job() -> None:
        try:
            summary = collector.poll_once()
            next_min = int(summary["next_interval_minutes"])
        except Exception as exc:
            logger.exception("Poll failed: %s; retrying in 5 minutes.", exc)
            next_min = 5

        next_run = datetime.now(timezone.utc) + timedelta(minutes=next_min)
        scheduler.add_job(
            _adaptive_poll_job,
            trigger="date",
            run_date=next_run,
            id="adaptive_odds_poll",
            replace_existing=True,
        )
        logger.info("Scheduled next adaptive poll in %d min at %s", next_min, next_run.isoformat())

    def _score_backfill_job() -> None:
        try:
            collector.backfill_scores(days_from=3)
        except Exception as exc:
            logger.exception("Score backfill failed: %s", exc)

    # Kick off immediate poll on startup + periodic score backfill every 6 hours
    scheduler.add_job(
        _adaptive_poll_job,
        trigger="date",
        run_date=datetime.now(timezone.utc),
        id="adaptive_odds_poll",
        replace_existing=True,
    )
    scheduler.add_job(
        _score_backfill_job,
        trigger="interval",
        hours=6,
        id="score_backfill",
        replace_existing=True,
    )

    logger.info("Starting 24/7 NBA Odds Collector daemon (UTC)...")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Collector daemon stopped cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA 3-Market Adaptive Odds Collector")
    parser.add_argument("--settings", default="config/settings.yaml", help="Path to settings.yaml")
    parser.add_argument("--db", default=None, help="Optional override path for SQLite DB")
    parser.add_argument("--once", action="store_true", help="Run one poll + score backfill and exit")
    args = parser.parse_args()

    if args.once:
        collector = OddsCollector(settings_path=args.settings, db_path=args.db)
        collector.poll_once()
        collector.backfill_scores(days_from=3)
    else:
        run_daemon(args.settings, args.db)


if __name__ == "__main__":
    main()
