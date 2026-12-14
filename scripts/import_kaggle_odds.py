"""
scripts/import_kaggle_odds.py — Offline Local Kaggle CSV / Parquet Importer.

Imports historical NBA odds snapshots from local CSV or Parquet files into the
canonical SQLite WAL database (matches + odds_snapshots) for zero-cost offline backtesting.

Strict invariants enforced:
- Normalizes NBA team names via canonical 30-team dictionary.
- Converts American/HK odds to Decimal odds if odds_format != 'decimal'.
- Enforces mins_to_tipoff > 0 (100% live/in-play exclusion).
- Sets last_seen_utc = captured_utc when last_seen_utc is absent.

Usage:
    python scripts/import_kaggle_odds.py --input path/to/nba_odds.parquet --db data/nba_odds_market.db
    python scripts/import_kaggle_odds.py --input path/to/nba_odds.csv --odds-format american
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.input.db_manager import (
    DEFAULT_DB_PATH,
    DEFAULT_SETTINGS_PATH,
    get_connection,
    init_db,
    insert_odds_snapshots,
    load_settings,
    upsert_match,
)
from src.input.nba_schedule_sync import infer_nba_season, normalize_nba_team
from src.input.odds_collector import (
    classify_book_tier,
    parse_utc_iso,
    to_decimal_odds,
    to_utc_iso,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("import_kaggle_odds")


def _deterministic_match_id(tipoff_iso: str, home_team: str, away_team: str) -> str:
    raw = f"basketball_nba|{tipoff_iso[:10]}|{home_team}|{away_team}"
    return "kaggle_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def import_historical_odds_file(
    input_path: str | Path,
    db_path: str | Path = DEFAULT_DB_PATH,
    settings_path: str | Path = DEFAULT_SETTINGS_PATH,
    *,
    odds_format: str = "decimal",
    default_bookmaker: str = "pinnacle",
    default_market_type: str = "h2h",
    default_lead_minutes: float = 60.0,
) -> dict[str, int]:
    """
    Load a local CSV or Parquet historical NBA odds file into SQLite WAL.

    Expected columns (flexible):
      Required: home_team, away_team, tipoff_utc (or commence_time/game_date),
                odds_home, odds_away
      Optional: match_id, captured_utc, last_seen_utc, bookmaker, book_tier,
                market_type, line_value, is_suspended, home_score, away_score, league
    """
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"Input file not found: {src}")

    suffix = src.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(src)
    elif suffix == ".csv":
        df = pd.read_csv(src)
    else:
        raise ValueError(f"Unsupported file format {suffix!r}; expected .csv or .parquet")

    cfg = load_settings(settings_path)
    init_db(db_path)

    tip_col = next((c for c in ("tipoff_utc", "commence_time", "game_date") if c in df.columns), None)
    if tip_col is None:
        raise ValueError("Input file must contain a 'tipoff_utc', 'commence_time', or 'game_date' column.")

    matches_seen: set[str] = set()
    snapshot_rows: list[dict[str, Any]] = []
    skipped_live = 0

    conn = get_connection(db_path)
    try:
        for row in df.to_dict(orient="records"):
            home_team = normalize_nba_team(row["home_team"])
            away_team = normalize_nba_team(row["away_team"])
            tip_dt = parse_utc_iso(str(row[tip_col]))
            tip_iso = to_utc_iso(tip_dt)

            if "captured_utc" in row and pd.notna(row["captured_utc"]):
                cap_dt = parse_utc_iso(str(row["captured_utc"]))
            else:
                cap_dt = tip_dt - pd.Timedelta(minutes=default_lead_minutes)
            cap_iso = to_utc_iso(cap_dt)

            if "last_seen_utc" in row and pd.notna(row["last_seen_utc"]):
                last_seen_iso = to_utc_iso(parse_utc_iso(str(row["last_seen_utc"])))
            else:
                last_seen_iso = cap_iso

            match_id = (
                str(row["match_id"])
                if "match_id" in row and pd.notna(row["match_id"])
                else _deterministic_match_id(tip_iso, home_team, away_team)
            )

            home_score = int(row["home_score"]) if "home_score" in row and pd.notna(row["home_score"]) else None
            away_score = int(row["away_score"]) if "away_score" in row and pd.notna(row["away_score"]) else None
            home_win = None
            if home_score is not None and away_score is not None and home_score != away_score:
                home_win = 1 if home_score > away_score else 0

            if match_id not in matches_seen:
                upsert_match(
                    conn,
                    {
                        "match_id": match_id,
                        "league": str(row.get("league") or "basketball_nba"),
                        "season": infer_nba_season(tip_dt),
                        "tipoff_utc": tip_iso,
                        "home_team": home_team,
                        "away_team": away_team,
                        "home_score": home_score,
                        "away_score": away_score,
                        "home_win": home_win,
                    },
                )
                matches_seen.add(match_id)

            mtt = (tip_dt - cap_dt).total_seconds() / 60.0
            if mtt <= 0.0:
                skipped_live += 1
                continue

            bookmaker = str(row.get("bookmaker") or default_bookmaker).strip().lower()
            book_tier = (
                str(row["book_tier"]).strip().lower()
                if "book_tier" in row and pd.notna(row["book_tier"])
                else (classify_book_tier(bookmaker, cfg) or "soft")
            )
            market_type = str(row.get("market_type") or default_market_type).strip().lower()
            line_val = float(row["line_value"]) if "line_value" in row and pd.notna(row["line_value"]) else None
            odds_h = to_decimal_odds(row["odds_home"], odds_format=odds_format)
            odds_a = to_decimal_odds(row["odds_away"], odds_format=odds_format)

            snapshot_rows.append(
                {
                    "match_id": match_id,
                    "captured_utc": cap_iso,
                    "last_seen_utc": last_seen_iso,
                    "mins_to_tipoff": mtt,
                    "bookmaker": bookmaker,
                    "book_tier": book_tier,
                    "market_type": market_type,
                    "line_value": line_val,
                    "odds_home": odds_h,
                    "odds_away": odds_a,
                    "is_suspended": int(row.get("is_suspended", 0) or 0),
                }
            )

        inserted, dropped_db = insert_odds_snapshots(conn, snapshot_rows)
        conn.commit()
    finally:
        conn.close()

    summary = {
        "matches_upserted": len(matches_seen),
        "snapshots_inserted": inserted,
        "live_excluded": skipped_live + dropped_db,
    }
    logger.info("Offline import finished: %s", summary)
    return summary


# ---------------------------------------------------------------------------
# Dual-Dataset Real 2025-26 NBA Historical Importer -> data/kaggle_backtest.db
# ---------------------------------------------------------------------------

ARCHIVE_BOOKMAKER_MAP: dict[str, str] = {
    "Betano": "betano",
    "eFortuna PL": "efortuna_pl",
    "CloudBet": "cloudbet",
    "Stake": "stake",
    "FanDuel": "fanduel",
    "Bet365": "bet365",
    "Superbet": "superbet",
    "888Sport": "888sport",
    "Norsk Tipping": "norsk_tipping",
    "1xbet": "1xbet",
}

ARCHIVE_MARKET_MAP: dict[str, str] = {
    "ML": "h2h",
    "Spread": "spreads",
    "Totals": "totals",
}


def _valid_odds_pair(oh: Any, oa: Any) -> tuple[float, float] | None:
    try:
        h, a = float(oh), float(oa)
    except (TypeError, ValueError):
        return None
    if not (pd.notna(h) and pd.notna(a)):
        return None
    if not (1.01 < h < 50.0 and 1.01 < a < 50.0):
        return None
    return h, a


def import_nba_2025_26_dual_datasets(
    csv1_path: str | Path = "data/raw/nba_2025_26_closing_lines_ats.csv",
    archive_dir: str | Path = "data/raw/archive",
    db_path: str | Path = "data/kaggle_backtest.db",
    *,
    rebuild: bool = True,
) -> dict[str, Any]:
    """
    Import real 2025-26 NBA dual historical datasets into an ISOLATED SQLite WAL DB
    (data/kaggle_backtest.db) without touching data/nba_odds_market.db.

    Enforces all 5 anti-pitfall rules:
    1. Isolated DB (data/kaggle_backtest.db).
    2. archive filtered to league == "NBA"; team names normalized ("LA Clippers" -> "Los Angeles Clippers");
       merged strictly via normalized home/away + merge_asof(direction="nearest", tolerance=2h);
       asserts 100% score equality on all matched games.
    3. Offline sharp anchor: CSV1 21-book consensus open (T-1440m) & fair close (T-2m)
       stored as bookmaker="consensus_sharp", book_tier="sharp".
       Archive 10 real books (ML/Spread/Totals) stored as book_tier="soft" at T-2m.
    4. Zero fabrication of 15m/30m/60m/240m intraday snapshots.
    """
    csv1_file = Path(csv1_path)
    arch_dir = Path(archive_dir)
    events_file = arch_dir / "events.csv"
    odds_file = arch_dir / "closing_odds.csv"
    target_db = Path(db_path)

    if str(target_db.resolve()).lower() == str(Path(DEFAULT_DB_PATH).resolve()).lower():
        raise ValueError("Refusing to write Kaggle historical data into live DB data/nba_odds_market.db!")

    if rebuild and target_db.exists():
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(target_db) + suffix)
            if p.exists():
                p.unlink()

    init_db(target_db)

    # --- 1. Load & normalize CSV1 (1,315 games) ---
    csv1 = pd.read_csv(csv1_file)
    csv1["home_canon"] = csv1["home_team"].apply(normalize_nba_team)
    csv1["away_canon"] = csv1["away_team"].apply(normalize_nba_team)
    csv1["start_ts"] = pd.to_datetime(csv1["start_time_utc"], utc=True)

    # --- 2. Load archive/events.csv filtered strictly to league == "NBA" ---
    ev = pd.read_csv(events_file)
    ev_nba = ev[ev["league"] == "NBA"].copy()
    ev_nba["home_canon"] = ev_nba["home_team"].apply(normalize_nba_team)
    ev_nba["away_canon"] = ev_nba["away_team"].apply(normalize_nba_team)
    ev_nba["kick_ts"] = pd.to_datetime(ev_nba["kickoff_utc"], utc=True)

    # --- 3. Anti-collision exact merge_asof (normalized teams + |dt| <= 2h) ---
    merged = pd.merge_asof(
        ev_nba.sort_values("kick_ts", kind="mergesort"),
        csv1.sort_values("start_ts", kind="mergesort"),
        left_on="kick_ts",
        right_on="start_ts",
        by=["home_canon", "away_canon"],
        direction="nearest",
        tolerance=pd.Timedelta(hours=2),
        suffixes=("_arch", "_csv1"),
    )
    matched = merged[merged["game_id"].notna()].copy()

    # HARD ASSERTION: 100% score match & zero duplicate game_id
    score_ok = (
        (matched["home_score_arch"].astype(int) == matched["home_score_csv1"].astype(int))
        & (matched["away_score_arch"].astype(int) == matched["away_score_csv1"].astype(int))
    )
    assert score_ok.all(), (
        f"Score mismatch detected on {(~score_ok).sum()} matched games! Aborting import."
    )
    assert matched["game_id"].duplicated().sum() == 0, "Duplicate game_id collision detected!"

    event_to_game: dict[int, tuple[str, pd.Timestamp]] = {
        int(r.event_id): (str(r.game_id), pd.Timestamp(r.start_ts))
        for r in matched.itertuples(index=False)
    }

    # --- 4. Populate matches + consensus_sharp open (T-1440m) & close (T-2m) ---
    sharp_snaps: list[dict[str, Any]] = []
    conn = get_connection(target_db)
    try:
        for r in csv1.itertuples(index=False):
            gid = str(r.game_id)
            tip_ts = pd.Timestamp(r.start_ts)
            tip_iso = to_utc_iso(tip_ts.to_pydatetime())
            hs = int(r.home_score)
            aws = int(r.away_score)
            hw = 1 if hs > aws else 0

            upsert_match(
                conn,
                {
                    "match_id": gid,
                    "league": "basketball_nba",
                    "season": str(r.season),
                    "tipoff_utc": tip_iso,
                    "home_team": str(r.home_canon),
                    "away_team": str(r.away_canon),
                    "home_score": hs,
                    "away_score": aws,
                    "home_win": hw,
                },
            )

            open_iso = to_utc_iso((tip_ts - pd.Timedelta(minutes=1440)).to_pydatetime())
            close_iso = to_utc_iso((tip_ts - pd.Timedelta(minutes=2)).to_pydatetime())

            # Consensus Sharp OPEN (T-1440m)
            if pd.notna(r.open_home_win_prob):
                p_open = float(r.open_home_win_prob)
                if 0.021 < p_open < 0.979:
                    sharp_snaps.append(
                        {
                            "match_id": gid,
                            "captured_utc": open_iso,
                            "last_seen_utc": open_iso,
                            "mins_to_tipoff": 1440.0,
                            "bookmaker": "consensus_sharp",
                            "book_tier": "sharp",
                            "market_type": "h2h",
                            "line_value": None,
                            "odds_home": 1.0 / p_open,
                            "odds_away": 1.0 / (1.0 - p_open),
                            "is_suspended": 0,
                        }
                    )
            if pd.notna(r.open_spread_home):
                sharp_snaps.append(
                    {
                        "match_id": gid,
                        "captured_utc": open_iso,
                        "last_seen_utc": open_iso,
                        "mins_to_tipoff": 1440.0,
                        "bookmaker": "consensus_sharp",
                        "book_tier": "sharp",
                        "market_type": "spreads",
                        "line_value": float(r.open_spread_home),
                        "odds_home": 2.0,
                        "odds_away": 2.0,
                        "is_suspended": 0,
                    }
                )
            if pd.notna(r.open_total):
                sharp_snaps.append(
                    {
                        "match_id": gid,
                        "captured_utc": open_iso,
                        "last_seen_utc": open_iso,
                        "mins_to_tipoff": 1440.0,
                        "bookmaker": "consensus_sharp",
                        "book_tier": "sharp",
                        "market_type": "totals",
                        "line_value": float(r.open_total),
                        "odds_home": 2.0,
                        "odds_away": 2.0,
                        "is_suspended": 0,
                    }
                )

            # Consensus Sharp CLOSE (T-2m)
            fair_pair = _valid_odds_pair(r.close_fair_home_odds, r.close_fair_away_odds)
            if fair_pair is not None:
                sharp_snaps.append(
                    {
                        "match_id": gid,
                        "captured_utc": close_iso,
                        "last_seen_utc": close_iso,
                        "mins_to_tipoff": 2.0,
                        "bookmaker": "consensus_sharp",
                        "book_tier": "sharp",
                        "market_type": "h2h",
                        "line_value": None,
                        "odds_home": fair_pair[0],
                        "odds_away": fair_pair[1],
                        "is_suspended": 0,
                    }
                )
            if pd.notna(r.close_spread_home):
                p_cov = float(r.close_home_cover_prob) if pd.notna(r.close_home_cover_prob) else 0.5
                p_cov = min(max(p_cov, 0.05), 0.95)
                sharp_snaps.append(
                    {
                        "match_id": gid,
                        "captured_utc": close_iso,
                        "last_seen_utc": close_iso,
                        "mins_to_tipoff": 2.0,
                        "bookmaker": "consensus_sharp",
                        "book_tier": "sharp",
                        "market_type": "spreads",
                        "line_value": float(r.close_spread_home),
                        "odds_home": 1.0 / p_cov,
                        "odds_away": 1.0 / (1.0 - p_cov),
                        "is_suspended": 0,
                    }
                )
            if pd.notna(r.close_total):
                p_ov = float(r.close_over_prob) if pd.notna(r.close_over_prob) else 0.5
                p_ov = min(max(p_ov, 0.05), 0.95)
                sharp_snaps.append(
                    {
                        "match_id": gid,
                        "captured_utc": close_iso,
                        "last_seen_utc": close_iso,
                        "mins_to_tipoff": 2.0,
                        "bookmaker": "consensus_sharp",
                        "book_tier": "sharp",
                        "market_type": "totals",
                        "line_value": float(r.close_total),
                        "odds_home": 1.0 / p_ov,
                        "odds_away": 1.0 / (1.0 - p_ov),
                        "is_suspended": 0,
                    }
                )

        sharp_inserted, _ = insert_odds_snapshots(conn, sharp_snaps)

        # --- 5. Populate Archive 10 Real Bookmakers' Closing Odds (ML/Spread/Totals) ---
        co = pd.read_csv(odds_file)
        co_nba = co[(co["league"] == "NBA") & (co["event_id"].isin(event_to_game.keys()))].copy()

        soft_snaps: list[dict[str, Any]] = []
        skipped_invalid = 0
        for r in co_nba.itertuples(index=False):
            mtype = ARCHIVE_MARKET_MAP.get(str(r.market))
            if mtype is None:
                continue
            bm = ARCHIVE_BOOKMAKER_MAP.get(str(r.bookmaker), str(r.bookmaker).strip().lower().replace(" ", "_"))
            gid, tip_ts = event_to_game[int(r.event_id)]
            close_iso = to_utc_iso((tip_ts - pd.Timedelta(minutes=2)).to_pydatetime())

            if mtype == "totals":
                pair = _valid_odds_pair(r.price_over, r.price_under)
                line_val = float(r.line) if pd.notna(r.line) else None
            elif mtype == "spreads":
                pair = _valid_odds_pair(r.price_home, r.price_away)
                line_val = float(r.line) if pd.notna(r.line) else None
            else:  # h2h
                pair = _valid_odds_pair(r.price_home, r.price_away)
                line_val = None

            if pair is None:
                skipped_invalid += 1
                continue

            soft_snaps.append(
                {
                    "match_id": gid,
                    "captured_utc": close_iso,
                    "last_seen_utc": close_iso,
                    "mins_to_tipoff": 2.0,
                    "bookmaker": bm,
                    "book_tier": "soft",
                    "market_type": mtype,
                    "line_value": line_val,
                    "odds_home": pair[0],
                    "odds_away": pair[1],
                    "is_suspended": 0,
                }
            )

        soft_inserted, _ = insert_odds_snapshots(conn, soft_snaps)
        conn.commit()
    finally:
        conn.close()

    summary = {
        "db_path": str(target_db),
        "csv1_total_matches": int(len(csv1)),
        "archive_nba_events": int(len(ev_nba)),
        "matched_matches_100pct_score_verified": int(len(matched)),
        "sharp_consensus_snapshots_inserted": int(sharp_inserted),
        "archive_10book_snapshots_inserted": int(soft_inserted),
        "archive_invalid_odds_skipped": int(skipped_invalid),
    }
    logger.info("Dual-dataset 2025-26 NBA import complete: %s", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Import local Kaggle NBA odds CSV/Parquet into SQLite WAL.")
    parser.add_argument("--dual-2025-26", action="store_true", help="Run dual-dataset 2025-26 NBA import into data/kaggle_backtest.db")
    parser.add_argument("--csv1", default="data/raw/nba_2025_26_closing_lines_ats.csv")
    parser.add_argument("--archive-dir", default="data/raw/archive")
    parser.add_argument("--input", default=None, help="Path to single local .csv or .parquet odds file")
    parser.add_argument("--db", default="data/kaggle_backtest.db", help="Target SQLite DB path")
    parser.add_argument("--settings", default=str(DEFAULT_SETTINGS_PATH), help="Path to settings.yaml")
    parser.add_argument("--odds-format", default="decimal", choices=["decimal", "american", "hk"])
    args = parser.parse_args()

    if args.dual_2025_26 or args.input is None:
        res = import_nba_2025_26_dual_datasets(
            csv1_path=args.csv1,
            archive_dir=args.archive_dir,
            db_path=args.db,
        )
        print(res)
    else:
        import_historical_odds_file(
            input_path=args.input,
            db_path=args.db,
            settings_path=args.settings,
            odds_format=args.odds_format,
        )


if __name__ == "__main__":
    main()
