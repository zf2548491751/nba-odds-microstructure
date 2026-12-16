"""
experiments/simple_ensemble_predictor/models_abc.py — Upgraded Zero-Leakage Rolling Fundamental Models A, B, C.

Pure historical scores & schedule dates ONLY (0 external paid data, 100% causal):
- Model A (Advanced Dynamic Elo):
    Init 1500, K=20, NBA MOV multiplier, +70 HCA, -40 B2B penalty,
    -25 3-in-4 dense schedule penalty, and -20 road-trip (>=3 consecutive away games) penalty.
- Model B (Home/Away Split Net Rating + EWM Pace):
    Separates Home team's home net/off/def vs Away team's away net/off/def,
    blended with EWM recent form (last-5 & last-15) and fatigue decay.
- Model C (SOS-Adjusted Pythagorean + Team Volatility):
    Strength-of-Schedule weighted Pythagorean win expectation (exp=14.0) + Log5 matchup,
    paired with each team's recent scoring/margin volatility (shrunk toward NBA priors)
    to compute analytical H2H, Spreads, and Totals probabilities.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm

SPREAD_SIGMA_DEFAULT = 12.5
TOTAL_SIGMA_DEFAULT = 17.5

# League-specific priors (NBA 48-min defaults preserved 100% unchanged; EuroLeague 40-min isolated)
LEAGUE_PRIORS: dict[str, dict[str, float]] = {
    "NBA": {
        "base_team_pts": 113.0,
        "spread_sigma": 12.5,
        "total_sigma": 17.5,
        "elo_k": 20.0,
        "elo_hca": 70.0,
        "elo_b2b_penalty": 40.0,
        "elo_3in4_penalty": 25.0,
        "elo_roadtrip_penalty": 20.0,
        "pyth_exp": 14.0,
        "margin_hca": 2.2,
        "logit_hca": 0.30,
        "elo_to_margin_div": 28.0,
        "b2b_max_hours": 30.0,
        "dense_window_hours": 96.0,
        "dense_min_prev_games": 2.0,
        "roadtrip_min_prev_away": 2.0,
        "fatigue_net_b2b": 1.5,
        "fatigue_net_dense": 0.8,
        "fatigue_net_rt": 0.7,
        "fatigue_tot_b2b": 1.2,
        "fatigue_tot_dense": 0.6,
        "fatigue_tot_rt": 0.5,
        "fatigue_logit_b2b": 0.18,
        "fatigue_logit_dense": 0.10,
        "fatigue_logit_rt": 0.08,
        "pyth_pts_floor": 60.0,
    },
    "EUROLEAGUE": {
        # 40-minute FIBA rules: ~81 pts/team (~162 total), stronger European HCA,
        # double-week fatigue (rest <= 2 days / <= 60h) and away-trip rhythm.
        "base_team_pts": 81.0,
        "spread_sigma": 10.8,
        "total_sigma": 14.5,
        "elo_k": 22.0,
        "elo_hca": 95.0,
        "elo_b2b_penalty": 30.0,       # EuroLeague double-week (<= 60h / <= 2 rest days)
        "elo_3in4_penalty": 18.0,      # Dense 2+ games in 5 days (120h)
        "elo_roadtrip_penalty": 22.0,  # >= 2 consecutive away games across Europe
        "pyth_exp": 12.5,
        "margin_hca": 3.4,
        "logit_hca": 0.40,
        "elo_to_margin_div": 25.0,
        "b2b_max_hours": 60.0,         # Double-week (e.g., Tue/Thu or Wed/Fri)
        "dense_window_hours": 120.0,
        "dense_min_prev_games": 2.0,
        "roadtrip_min_prev_away": 2.0,
        "fatigue_net_b2b": 1.2,
        "fatigue_net_dense": 0.6,
        "fatigue_net_rt": 0.8,
        "fatigue_tot_b2b": 1.0,
        "fatigue_tot_dense": 0.5,
        "fatigue_tot_rt": 0.5,
        "fatigue_logit_b2b": 0.14,
        "fatigue_logit_dense": 0.08,
        "fatigue_logit_rt": 0.09,
        "pyth_pts_floor": 45.0,
    },
}


def _prob_to_logit(p: float) -> float:
    pc = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(math.log(pc / (1.0 - pc)))


def _sigmoid(x: float) -> float:
    xc = float(np.clip(x, -30.0, 30.0))
    return float(1.0 / (1.0 + math.exp(-xc)))


def _ewm_mean(values: deque, alpha: float = 0.25) -> float:
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    weights = (1.0 - alpha) ** np.arange(n - 1, -1, -1, dtype=np.float64)
    return float(np.sum(arr * weights) / max(np.sum(weights), 1e-12))


def margin_to_win_prob(margin: float, line_home: float = 0.0, sigma: float = SPREAD_SIGMA_DEFAULT) -> float:
    """Convert expected home margin into P(home_score + line_home > away_score)."""
    sig = max(float(sigma), 5.0)
    return float(np.clip(1.0 - norm.cdf((-float(line_home) - float(margin)) / sig), 1e-6, 1.0 - 1e-6))


def total_to_over_prob(exp_total: float, total_line: float, sigma: float = TOTAL_SIGMA_DEFAULT) -> float:
    """Convert expected game total into P(home_score + away_score > total_line)."""
    sig = max(float(sigma), 7.0)
    return float(np.clip(1.0 - norm.cdf((float(total_line) - float(exp_total)) / sig), 1e-6, 1.0 - 1e-6))


@dataclass
class TeamState:
    elo: float = 1500.0
    recent_tipoffs: deque = field(default_factory=lambda: deque(maxlen=6))
    consec_away_games: int = 0
    games: int = 0
    pts_for: float = 0.0
    pts_against: float = 0.0
    # Home/Away split accumulators
    home_games: int = 0
    home_pf_sum: float = 0.0
    home_pa_sum: float = 0.0
    away_games: int = 0
    away_pf_sum: float = 0.0
    away_pa_sum: float = 0.0
    # SOS-weighted Pythagorean accumulators
    sos_pf_sum: float = 0.0
    sos_pa_sum: float = 0.0
    sos_weight_sum: float = 0.0
    # Recent rolling windows for EWM & volatility
    last5_margins: deque = field(default_factory=lambda: deque(maxlen=5))
    last15_margins: deque = field(default_factory=lambda: deque(maxlen=15))
    last5_pf: deque = field(default_factory=lambda: deque(maxlen=5))
    last5_pa: deque = field(default_factory=lambda: deque(maxlen=5))
    last15_pf: deque = field(default_factory=lambda: deque(maxlen=15))
    last15_pa: deque = field(default_factory=lambda: deque(maxlen=15))
    last15_totals: deque = field(default_factory=lambda: deque(maxlen=15))


class RollingFundamentalEngine:
    """
    Strict chronological rolling engine for upgraded Models A (Elo+Fatigue),
    B (Home/Away Split Net+Pace), and C (SOS Pythagorean+Volatility).
    """

    def __init__(
        self,
        *,
        league: str = "NBA",
        elo_k: float | None = None,
        elo_hca: float | None = None,
        elo_b2b_penalty: float | None = None,
        elo_3in4_penalty: float | None = None,
        elo_roadtrip_penalty: float | None = None,
        pyth_exp: float | None = None,
    ) -> None:
        self.league = str(league or "NBA").upper()
        priors = LEAGUE_PRIORS.get(self.league, LEAGUE_PRIORS["NBA"])
        self.priors = dict(priors)
        self.elo_k = float(priors["elo_k"] if elo_k is None else elo_k)
        self.elo_hca = float(priors["elo_hca"] if elo_hca is None else elo_hca)
        self.elo_b2b_penalty = float(priors["elo_b2b_penalty"] if elo_b2b_penalty is None else elo_b2b_penalty)
        self.elo_3in4_penalty = float(priors["elo_3in4_penalty"] if elo_3in4_penalty is None else elo_3in4_penalty)
        self.elo_roadtrip_penalty = float(
            priors["elo_roadtrip_penalty"] if elo_roadtrip_penalty is None else elo_roadtrip_penalty
        )
        self.pyth_exp = float(priors["pyth_exp"] if pyth_exp is None else pyth_exp)
        self.teams: dict[str, TeamState] = {}
        self.current_season: str | None = None
        # Expanding league-level empirical accumulators (strictly causal, used for non-NBA leagues)
        self._league_games: int = 0
        self._league_team_pts_sum: float = 0.0
        self._league_margins: list[float] = []
        self._league_totals: list[float] = []

    def _effective_league_priors(self) -> tuple[float, float, float]:
        """
        Return (base_team_pts, spread_sigma, total_sigma).
        For NBA, returns exact original constants (113.0, 12.5, 17.5) for 100% backward compatibility.
        For EUROLEAGUE (and other 40-min leagues), blends Expanding empirical history with league priors.
        """
        p_pts = float(self.priors["base_team_pts"])
        p_sp = float(self.priors["spread_sigma"])
        p_tot = float(self.priors["total_sigma"])
        if self.league == "NBA" or self._league_games < 20:
            return p_pts, p_sp, p_tot
        n = float(self._league_games)
        w = n / (n + 40.0)
        emp_pts = self._league_team_pts_sum / (2.0 * n)
        emp_sp = float(np.std(self._league_margins, ddof=1))
        emp_tot = float(np.std(self._league_totals, ddof=1))
        base_pts = float(w * emp_pts + (1.0 - w) * p_pts)
        sp_sig = float(np.clip(w * emp_sp + (1.0 - w) * p_sp, p_sp * 0.70, p_sp * 1.40))
        tot_sig = float(np.clip(w * emp_tot + (1.0 - w) * p_tot, p_tot * 0.70, p_tot * 1.40))
        return base_pts, sp_sig, tot_sig

    def _get(self, team: str) -> TeamState:
        if team not in self.teams:
            self.teams[team] = TeamState()
        return self.teams[team]

    def _handle_season_rollover(self, season: str) -> None:
        if self.current_season is not None and season != self.current_season:
            for st in self.teams.values():
                new_elo = 0.75 * st.elo + 0.25 * 1500.0
                st.elo = new_elo
                st.recent_tipoffs.clear()
                st.consec_away_games = 0
                st.games = 0
                st.pts_for = 0.0
                st.pts_against = 0.0
                st.home_games = 0
                st.home_pf_sum = 0.0
                st.home_pa_sum = 0.0
                st.away_games = 0
                st.away_pf_sum = 0.0
                st.away_pa_sum = 0.0
                st.sos_pf_sum = 0.0
                st.sos_pa_sum = 0.0
                st.sos_weight_sum = 0.0
                st.last5_margins.clear()
                st.last15_margins.clear()
                st.last5_pf.clear()
                st.last5_pa.clear()
                st.last15_pf.clear()
                st.last15_pa.clear()
                st.last15_totals.clear()
        self.current_season = season

    def _fatigue_flags(self, st: TeamState, tip_ts: pd.Timestamp, is_away: bool) -> tuple[int, int, int]:
        """Return (is_b2b_or_double_week, is_dense_schedule, is_roadtrip) strictly from prior game timestamps."""
        b2b_h = float(self.priors["b2b_max_hours"])
        dense_h = float(self.priors["dense_window_hours"])
        dense_n = int(self.priors["dense_min_prev_games"])
        rt_n = int(self.priors["roadtrip_min_prev_away"])
        b2b = 0
        games_in_win = 0
        for prev_ts in st.recent_tipoffs:
            dh = (tip_ts - prev_ts).total_seconds() / 3600.0
            if 0.0 < dh <= b2b_h:
                b2b = 1
            if 0.0 < dh <= dense_h:
                games_in_win += 1
        three_in_4 = 1 if games_in_win >= dense_n else 0
        road_trip = 1 if (is_away and st.consec_away_games >= rt_n) else 0
        return b2b, three_in_4, road_trip

    def predict_pregame(
        self,
        *,
        home_team: str,
        away_team: str,
        tip_ts: pd.Timestamp,
        season: str,
        is_neutral_venue: bool = False,
    ) -> dict[str, float]:
        """Compute strictly causal pre-game predictions from upgraded Models A, B, and C."""
        self._handle_season_rollover(season)
        th = self._get(home_team)
        ta = self._get(away_team)

        base_pts, spread_sig_prior, total_sig_prior = self._effective_league_priors()
        hca_mult = 0.0 if is_neutral_venue else 1.0

        b2b_h, t34_h, _ = self._fatigue_flags(th, tip_ts, is_away=False)
        b2b_a, t34_a, rt_a = self._fatigue_flags(ta, tip_ts, is_away=True)

        # ---- Model A: Advanced Dynamic Elo + HCA + B2B/Double-Week + Dense + Road-Trip ----
        elo_h_eff = (
            th.elo
            + self.elo_hca * hca_mult
            - b2b_h * self.elo_b2b_penalty
            - t34_h * self.elo_3in4_penalty
        )
        elo_a_eff = (
            ta.elo
            - b2b_a * self.elo_b2b_penalty
            - t34_a * self.elo_3in4_penalty
            - rt_a * self.elo_roadtrip_penalty
        )
        elo_diff = elo_h_eff - elo_a_eff
        p_elo = float(1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0)))
        margin_elo = float(elo_diff / float(self.priors["elo_to_margin_div"]))

        # ---- Model B: Home/Away Split Net Rating + EWM Recent Form & Pace ----
        def _split_off_def(st: TeamState, is_home: bool) -> tuple[float, float, float]:
            s_pf = (st.pts_for + 5.0 * base_pts) / (st.games + 5.0)
            s_pa = (st.pts_against + 5.0 * base_pts) / (st.games + 5.0)
            if is_home:
                sp_pf = (st.home_pf_sum + 4.0 * s_pf) / (st.home_games + 4.0)
                sp_pa = (st.home_pa_sum + 4.0 * s_pa) / (st.home_games + 4.0)
            else:
                sp_pf = (st.away_pf_sum + 4.0 * s_pf) / (st.away_games + 4.0)
                sp_pa = (st.away_pa_sum + 4.0 * s_pa) / (st.away_games + 4.0)

            ewm_pf5 = _ewm_mean(st.last5_pf, alpha=0.35) if len(st.last5_pf) >= 2 else s_pf
            ewm_pa5 = _ewm_mean(st.last5_pa, alpha=0.35) if len(st.last5_pa) >= 2 else s_pa
            ewm_pf15 = _ewm_mean(st.last15_pf, alpha=0.18) if len(st.last15_pf) >= 3 else s_pf
            ewm_pa15 = _ewm_mean(st.last15_pa, alpha=0.18) if len(st.last15_pa) >= 3 else s_pa

            off = 0.40 * sp_pf + 0.35 * ewm_pf15 + 0.25 * ewm_pf5
            defn = 0.40 * sp_pa + 0.35 * ewm_pa15 + 0.25 * ewm_pa5
            return off, defn, off - defn

        h_off, h_def, h_net = _split_off_def(th, True)
        a_off, a_def, a_net = _split_off_def(ta, False)

        fn_b2b = float(self.priors["fatigue_net_b2b"])
        fn_den = float(self.priors["fatigue_net_dense"])
        fn_rt = float(self.priors["fatigue_net_rt"])
        fatigue_net_adj = (
            -fn_b2b * b2b_h - fn_den * t34_h
            + fn_b2b * b2b_a + fn_den * t34_a + fn_rt * rt_a
        )
        margin_net = float((h_net - a_net) + float(self.priors["margin_hca"]) * hca_mult + fatigue_net_adj)
        p_net = margin_to_win_prob(margin_net, line_home=0.0, sigma=spread_sig_prior)

        total_season = (
            0.5 * ((th.pts_for + 5 * base_pts) / (th.games + 5) + (ta.pts_against + 5 * base_pts) / (ta.games + 5))
            + 0.5 * ((ta.pts_for + 5 * base_pts) / (ta.games + 5) + (th.pts_against + 5 * base_pts) / (th.games + 5))
        )
        total_split_ewm = 0.5 * (h_off + a_def) + 0.5 * (a_off + h_def)
        ft_b2b = float(self.priors["fatigue_tot_b2b"])
        ft_den = float(self.priors["fatigue_tot_dense"])
        ft_rt = float(self.priors["fatigue_tot_rt"])
        fatigue_tot_adj = -ft_b2b * (b2b_h + b2b_a) - ft_den * (t34_h + t34_a) - ft_rt * rt_a
        total_pace = float(total_split_ewm + fatigue_tot_adj)
        total_last15 = float(
            0.5 * (_ewm_mean(th.last15_totals, 0.20) if len(th.last15_totals) >= 3 else total_season)
            + 0.5 * (_ewm_mean(ta.last15_totals, 0.20) if len(ta.last15_totals) >= 3 else total_season)
        )

        # ---- Model C: SOS-Adjusted Pythagorean + Log5 + Team Volatility ----
        pts_floor = float(self.priors["pyth_pts_floor"])

        def _sos_pyth_win(st: TeamState) -> float:
            pf = (st.sos_pf_sum + 4.0 * base_pts) / (st.sos_weight_sum + 4.0)
            pa = (st.sos_pa_sum + 4.0 * base_pts) / (st.sos_weight_sum + 4.0)
            pf_e = max(pf, pts_floor) ** self.pyth_exp
            pa_e = max(pa, pts_floor) ** self.pyth_exp
            return float(np.clip(pf_e / (pf_e + pa_e), 0.08, 0.92))

        wh = _sos_pyth_win(th)
        wa = _sos_pyth_win(ta)
        p_log5_raw = (wh * (1.0 - wa)) / max(wh * (1.0 - wa) + wa * (1.0 - wh), 1e-9)
        fl_b2b = float(self.priors["fatigue_logit_b2b"])
        fl_den = float(self.priors["fatigue_logit_dense"])
        fl_rt = float(self.priors["fatigue_logit_rt"])
        logit_adj = (
            float(self.priors["logit_hca"]) * hca_mult
            - fl_b2b * b2b_h - fl_den * t34_h
            + fl_b2b * b2b_a + fl_den * t34_a + fl_rt * rt_a
        )
        p_pyth = _sigmoid(_prob_to_logit(p_log5_raw) + logit_adj)

        # Team-specific shrunk volatility (margin std & total std)
        def _shrunk_std(vals: deque, prior_std: float) -> float:
            if len(vals) < 4:
                return prior_std
            emp = float(np.std(vals, ddof=1))
            w = len(vals) / (len(vals) + 10.0)
            return float(np.clip(w * emp + (1.0 - w) * prior_std, prior_std * 0.65, prior_std * 1.45))

        sigma_margin_c = 0.5 * (_shrunk_std(th.last15_margins, spread_sig_prior) + _shrunk_std(ta.last15_margins, spread_sig_prior))
        sigma_total_c = 0.5 * (_shrunk_std(th.last15_totals, total_sig_prior) + _shrunk_std(ta.last15_totals, total_sig_prior))
        margin_pyth = float(sigma_margin_c * float(norm.ppf(np.clip(p_pyth, 1e-5, 1.0 - 1e-5))))

        return {
            "elo_home": float(th.elo),
            "elo_away": float(ta.elo),
            "b2b_home": float(b2b_h),
            "b2b_away": float(b2b_a),
            "three_in_4_home": float(t34_h),
            "three_in_4_away": float(t34_a),
            "road_trip_away": float(rt_a),
            "p_elo": p_elo,
            "margin_elo": margin_elo,
            "p_net": p_net,
            "margin_net": margin_net,
            "p_pyth": p_pyth,
            "margin_pyth": margin_pyth,
            "sigma_margin_c": float(sigma_margin_c),
            "sigma_total_c": float(sigma_total_c),
            "total_pace": total_pace,
            "total_season": float(total_season),
            "total_last15": total_last15,
        }

    def update_postgame(
        self,
        *,
        home_team: str,
        away_team: str,
        home_score: int,
        away_score: int,
        tip_ts: pd.Timestamp,
        season: str,
    ) -> None:
        """Update team states strictly AFTER the game has finished."""
        self._handle_season_rollover(season)
        th = self._get(home_team)
        ta = self._get(away_team)

        hs, aws = float(home_score), float(away_score)
        margin = hs - aws
        tot_pts = hs + aws
        home_won = 1.0 if margin > 0 else 0.0

        # Pre-game Elo snapshot for SOS weighting & Elo update
        pre_elo_h = th.elo
        pre_elo_a = ta.elo

        elo_diff = (pre_elo_h + self.elo_hca) - pre_elo_a
        p_exp_h = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))
        elo_diff_winner = elo_diff if home_won == 1.0 else -elo_diff
        mov_mult = ((abs(margin) + 3.0) ** 0.8) / (7.5 + 0.006 * max(elo_diff_winner, -400.0))
        delta_elo = self.elo_k * mov_mult * (home_won - p_exp_h)

        th.elo += delta_elo
        ta.elo -= delta_elo
        th.recent_tipoffs.append(tip_ts)
        ta.recent_tipoffs.append(tip_ts)
        th.consec_away_games = 0
        ta.consec_away_games += 1

        # SOS weights: stronger opponent -> higher weight on offensive performance, inverse on defensive
        w_h = float(np.clip(pre_elo_a / 1500.0, 0.80, 1.25))
        w_a = float(np.clip(pre_elo_h / 1500.0, 0.80, 1.25))

        th.games += 1
        th.pts_for += hs
        th.pts_against += aws
        th.home_games += 1
        th.home_pf_sum += hs
        th.home_pa_sum += aws
        th.sos_pf_sum += hs * w_h
        th.sos_pa_sum += aws / w_h
        th.sos_weight_sum += 1.0
        th.last5_margins.append(margin)
        th.last15_margins.append(margin)
        th.last5_pf.append(hs)
        th.last5_pa.append(aws)
        th.last15_pf.append(hs)
        th.last15_pa.append(aws)
        th.last15_totals.append(tot_pts)

        ta.games += 1
        ta.pts_for += aws
        ta.pts_against += hs
        ta.away_games += 1
        ta.away_pf_sum += aws
        ta.away_pa_sum += hs
        ta.sos_pf_sum += aws * w_a
        ta.sos_pa_sum += hs / w_a
        ta.sos_weight_sum += 1.0
        ta.last5_margins.append(-margin)
        ta.last15_margins.append(-margin)
        ta.last5_pf.append(aws)
        ta.last5_pa.append(hs)
        ta.last15_pf.append(aws)
        ta.last15_pa.append(hs)
        ta.last15_totals.append(tot_pts)

        # Update expanding league-level empirical stats strictly post-game
        self._league_games += 1
        self._league_team_pts_sum += tot_pts
        self._league_margins.append(margin)
        self._league_totals.append(tot_pts)


def compute_vote_consensus(probs_abc: tuple[float, float, float]) -> tuple[int, int]:
    """
    Return (consensus_count, majority_side_first):
      - consensus_count == 3 if all 3 models agree (>=0.5 or <0.5), else 2 (2-vs-1 split).
      - majority_side_first == 1 if >=2 models predict >=0.5, else 0.
    """
    votes_first = sum(1 for p in probs_abc if p >= 0.5)
    if votes_first in (0, 3):
        return 3, (1 if votes_first == 3 else 0)
    return 2, (1 if votes_first >= 2 else 0)
