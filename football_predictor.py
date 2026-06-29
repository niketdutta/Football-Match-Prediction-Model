"""
FIFA World Cup 2026 Tournament Simulator
=========================================
- 48 teams across 12 groups of 4
- Top 2 + 8 best third-place teams advance (32 teams in Round of 32)
- Full knockout bracket: R32 → R16 → QF → SF → Final
- 100,000 full tournament simulations
- Uses attack/defence ratings + Elo from football_predictor_v2.py
- Dixon-Coles corrected Poisson + Negative Binomial sampling

Run AFTER football_predictor_v2.py has run (needs results.csv in same folder).
Usage: python wc2026_simulator.py
"""

import csv
import math
import random
from datetime import datetime
from collections import defaultdict


# ─── Reuse all rating logic from v2 ──────────────────────────────────────────

LOCAL_PATH      = "results.csv"
ELO_START       = 1500
K_BASE          = 32
HALF_LIFE_YEARS = 3
HOME_ADV_GOALS  = 0.20
BASE_ATT        = 1.35
BASE_DEF        = 1.35
ATT_DEF_LR      = 0.06
MIN_MATCHES     = 10          # lower for WC qualifiers with fewer games
N_SIMULATIONS   = 100_000
NB_DISPERSION   = 0.15

TOURNAMENT_WEIGHTS = {
    "fifa world cup":            1.60,
    "uefa euro":                 1.35,
    "copa america":              1.35,
    "africa cup of nations":     1.25,
    "afc asian cup":             1.25,
    "concacaf gold cup":         1.15,
    "uefa nations league":       1.15,
    "fifa confederations cup":   1.25,
    "world cup qualification":   1.10,
    "euro qualification":        1.05,
    "friendly":                  0.30,
}


# ─── 2026 World Cup — 48 teams across 12 groups ───────────────────────────────
# Groups A-L, 4 teams each. Based on confirmed qualifiers + likely qualifiers.

WC2026_GROUPS = {
    "A": ["USA",         "Mexico",      "Canada",      "Panama"],
    "B": ["Brazil",      "Ecuador",     "Uruguay",     "Venezuela"],
    "C": ["Argentina",   "Colombia",    "Chile",       "Bolivia"],
    "D": ["France",      "Belgium",     "Croatia",     "Albania"],
    "E": ["England",     "Netherlands", "Turkey",      "Georgia"],
    "F": ["Spain",       "Portugal",    "Denmark",     "Hungary"],
    "G": ["Germany",     "Austria",     "Czech Republic", "Slovakia"],
    "H": ["Italy",       "Poland",      "Serbia",      "Slovenia"],
    "I": ["Morocco",     "Algeria",     "Senegal",     "South Africa"],
    "J": ["Japan",       "South Korea", "Iran",        "Australia"],
    "K": ["Saudi Arabia","Qatar",       "Iraq",        "Uzbekistan"],
    "L": ["Nigeria",     "Egypt",       "Ivory Coast", "Cameroon"],
}

# Flat list for easy lookup
ALL_WC_TEAMS = [team for group in WC2026_GROUPS.values() for team in group]

# Knockout bracket seeding order (which group winners/runners-up meet in R32)
# Format: (group_X_position, group_Y_position)
# Winners = "1", Runners-up = "2", Best thirds = "3"
R32_BRACKET = [
    ("A1", "B2"), ("C1", "D2"), ("E1", "F2"), ("G1", "H2"),
    ("I1", "J2"), ("K1", "L2"), ("A2", "B1"), ("C2", "D1"),
    ("E2", "F1"), ("G2", "H1"), ("I2", "J1"), ("K2", "L1"),
    # 8 best third-place teams fill remaining 4 slots (simplified seeding)
    ("3rd1", "3rd2"), ("3rd3", "3rd4"), ("3rd5", "3rd6"), ("3rd7", "3rd8"),
]


# ─── Rating engine (identical to v2) ─────────────────────────────────────────

def tournament_weight(tournament: str) -> float:
    t = tournament.lower()
    for key, w in TOURNAMENT_WEIGHTS.items():
        if key in t:
            return w
    if "qualif" in t:   return 1.05
    if "friendly" in t: return 0.30
    if "nations league" in t: return 1.15
    return 0.80

def recency_weight(date_str: str, reference: datetime) -> float:
    try:
        d = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        return 0.3
    years_ago = (reference - d).days / 365.25
    return math.exp(-math.log(2) * years_ago / HALF_LIFE_YEARS)

def goal_diff_mult(hg: int, ag: int) -> float:
    diff = abs(hg - ag)
    if diff == 0: return 1.0
    return min(math.log(diff + 1.5) / math.log(2.5), 2.5)

def poisson_pmf(lam: float, k: int) -> float:
    if k < 0 or lam <= 0: return 0.0
    log_p = k * math.log(lam) - lam - sum(math.log(i) for i in range(1, k + 1))
    return math.exp(log_p)

def dixon_coles_tau(x, y, lam, mu, rho=-0.13):
    if   x==0 and y==0: return 1.0 - lam * mu * rho
    elif x==1 and y==0: return 1.0 + mu * rho
    elif x==0 and y==1: return 1.0 + lam * rho
    elif x==1 and y==1: return 1.0 - rho
    return 1.0

def score_probability_matrix(lam_h, lam_a, max_goals=7):
    matrix = {}
    total  = 0.0
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            p = poisson_pmf(lam_h, h) * poisson_pmf(lam_a, a)
            p *= dixon_coles_tau(h, a, lam_h, lam_a)
            matrix[(h, a)] = p
            total += p
    if total > 0:
        matrix = {k: v / total for k, v in matrix.items()}
    return matrix

def sample_poisson_lambda(lam, max_goals=10):
    if lam <= 0: return 0
    r, cumulative = random.random(), 0.0
    for k in range(max_goals + 1):
        cumulative += poisson_pmf(lam, k)
        if r <= cumulative: return k
    return max_goals

def sample_nb(mu, r=NB_DISPERSION):
    if mu <= 0: return 0
    p     = r / (r + mu)
    lam_g = random.gammavariate(r, (1 - p) / p)
    return sample_poisson_lambda(lam_g)

def load_and_rate():
    print(f"Loading {LOCAL_PATH}…")
    matches = []
    with open(LOCAL_PATH, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                hs = int(row["home_score"])
                as_ = int(row["away_score"])
            except (ValueError, KeyError):
                continue
            matches.append({
                "date":       row["date"],
                "home_team":  row["home_team"],
                "away_team":  row["away_team"],
                "home_score": hs,
                "away_score": as_,
                "tournament": row.get("tournament", "Friendly"),
                "neutral":    row.get("neutral", "FALSE").upper() == "TRUE",
            })
    print(f"  {len(matches):,} matches loaded")

    elo      = defaultdict(lambda: ELO_START)
    attack   = defaultdict(lambda: BASE_ATT)
    defence  = defaultdict(lambda: BASE_DEF)
    match_counts = defaultdict(int)
    reference    = datetime(2025, 6, 1)

    print("Computing ratings…")
    for i, m in enumerate(matches):
        if i % 10_000 == 0 and i > 0:
            print(f"  {i:,}/{len(matches):,}")
        home, away = m["home_team"], m["away_team"]
        hg, ag     = m["home_score"], m["away_score"]
        t_w = tournament_weight(m["tournament"])
        r_w = recency_weight(m["date"], reference)
        K   = K_BASE * t_w * r_w

        exp_h = 1.0 / (1.0 + 10 ** ((elo[away] - elo[home]) / 400))
        s_h   = 1.0 if hg > ag else (0.0 if ag > hg else 0.5)
        s_a   = 1.0 - s_h
        gd_m  = goal_diff_mult(hg, ag) if s_h != 0.5 else 1.0
        elo[home] += K * gd_m * (s_h - exp_h)
        elo[away] += K * gd_m * (s_a - (1 - exp_h))

        xg_h = max(0.1, attack[home] / defence[away] * BASE_ATT)
        xg_a = max(0.1, attack[away] / defence[home] * BASE_ATT)
        lr   = ATT_DEF_LR * t_w * r_w
        attack[home]  += lr * (hg - xg_h); defence[home] += lr * (ag - xg_a)
        attack[away]  += lr * (ag - xg_a); defence[away] += lr * (hg - xg_h)
        for team in (home, away):
            attack[team]  = max(0.3, min(attack[team],  4.0))
            defence[team] = max(0.3, min(defence[team], 4.0))
        match_counts[home] += 1
        match_counts[away] += 1

    return dict(elo), dict(attack), dict(defence), dict(match_counts)


# ─── Match simulation ─────────────────────────────────────────────────────────

def sim_match(home, away, elo, attack, defence, neutral=True, extra_time=False):
    """
    Simulate a single match. Returns (home_goals, away_goals).
    All WC group games and knockouts played at neutral venues.
    In knockout extra time: if draw after 90, simulate 30 more mins (~0.5x goals).
    """
    h_elo = elo.get(home, ELO_START)
    a_elo = elo.get(away, ELO_START)
    h_att = attack.get(home, BASE_ATT)
    a_att = attack.get(away, BASE_ATT)
    h_def = defence.get(home, BASE_DEF)
    a_def = defence.get(away, BASE_DEF)

    home_adv = 0.0 if neutral else HOME_ADV_GOALS
    elo_adj_h = max(0.6, min(1.0 + (h_elo - a_elo) / 1200, 1.6))
    elo_adj_a = max(0.6, min(1.0 + (a_elo - h_elo) / 1200, 1.6))

    lam_h = max(0.15, h_att / a_def * BASE_ATT * elo_adj_h + home_adv)
    lam_a = max(0.15, a_att / h_def * BASE_ATT * elo_adj_a)

    matrix = score_probability_matrix(lam_h, lam_a)
    scores = list(matrix.keys())
    probs  = list(matrix.values())
    cum = []; running = 0.0
    for p in probs:
        running += p
        cum.append(running)

    r = random.random()
    lo, hi = 0, len(cum) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cum[mid] < r: lo = mid + 1
        else: hi = mid
    hg, ag = scores[lo]

    # NB blend (30%)
    if random.random() < 0.30:
        hg = sample_nb(lam_h)
        ag = sample_nb(lam_a)

    # Extra time (knockouts): if draw, add ~30 mins of goals
    if extra_time and hg == ag:
        et_h = sample_nb(lam_h * 0.33)
        et_a = sample_nb(lam_a * 0.33)
        hg += et_h
        ag += et_a
        # Penalties if still level
        if hg == ag:
            if random.random() < 0.5:
                hg += 1
            else:
                ag += 1

    return hg, ag


# ─── Group stage ──────────────────────────────────────────────────────────────

def sim_group(group_teams, elo, attack, defence):
    """
    Round-robin group of 4. Returns sorted standings list.
    Each team plays the other 3 once (all neutral).
    """
    stats = {t: {"pts": 0, "gf": 0, "ga": 0, "gd": 0, "w": 0, "d": 0, "l": 0}
             for t in group_teams}

    fixtures = [(group_teams[i], group_teams[j])
                for i in range(len(group_teams))
                for j in range(i+1, len(group_teams))]

    for home, away in fixtures:
        hg, ag = sim_match(home, away, elo, attack, defence, neutral=True)
        for team, gf, ga in [(home, hg, ag), (away, ag, hg)]:
            stats[team]["gf"] += gf
            stats[team]["ga"] += ga
            stats[team]["gd"] += gf - ga
            if gf > ga:
                stats[team]["pts"] += 3; stats[team]["w"] += 1
            elif gf == ga:
                stats[team]["pts"] += 1; stats[team]["d"] += 1
            else:
                stats[team]["l"] += 1

    standings = sorted(
        group_teams,
        key=lambda t: (stats[t]["pts"], stats[t]["gd"], stats[t]["gf"]),
        reverse=True
    )
    return standings, stats


# ─── Knockout stage ───────────────────────────────────────────────────────────

def sim_knockout_match(home, away, elo, attack, defence):
    """Single elimination with extra time + penalties."""
    hg, ag = sim_match(home, away, elo, attack, defence, neutral=True, extra_time=True)
    return home if hg > ag else away


def sim_knockout_round(teams, elo, attack, defence):
    """Simulate one round of knockouts, return winners."""
    assert len(teams) % 2 == 0
    winners = []
    for i in range(0, len(teams), 2):
        winners.append(sim_knockout_match(teams[i], teams[i+1], elo, attack, defence))
    return winners


# ─── Full tournament ──────────────────────────────────────────────────────────

def sim_tournament(elo, attack, defence):
    """
    Simulate one full 2026 World Cup.
    Returns dict: team -> finishing position (1=winner, 2=finalist, etc.)
    """
    results = {team: {"winner":0,"final":0,"semi":0,"quarter":0,"r16":0,"r32":0,"groups":0}
               for team in ALL_WC_TEAMS}

    # ── Group stage ───────────────────────────────────────────────────────────
    group_standings = {}
    all_third_place = []  # (pts, gd, gf, team) for best-of-thirds

    for group_name, teams in WC2026_GROUPS.items():
        standings, stats = sim_group(teams, elo, attack, defence)
        group_standings[group_name] = standings

        # Mark group exits
        for i, team in enumerate(standings):
            if i >= 3:  # 4th place — eliminated
                results[team]["groups"] += 1
            # 3rd place — might advance as best third
            if i == 2:
                s = stats[team]
                all_third_place.append((s["pts"], s["gd"], s["gf"], team))

    # Best 8 third-place teams advance
    all_third_place.sort(reverse=True)
    best_thirds = [t[3] for t in all_third_place[:8]]
    worst_thirds = [t[3] for t in all_third_place[8:]]
    for team in worst_thirds:
        results[team]["groups"] += 1

    # ── Build R32 bracket ─────────────────────────────────────────────────────
    r32_teams = []
    for group_name, standings in group_standings.items():
        r32_teams.append(standings[0])  # winners
        r32_teams.append(standings[1])  # runners-up
    r32_teams += best_thirds            # 8 best thirds

    # Pair them up: winners vs runners-up in bracket order, thirds fill in
    winners  = [group_standings[g][0] for g in sorted(WC2026_GROUPS.keys())]
    runners  = [group_standings[g][1] for g in sorted(WC2026_GROUPS.keys())]
    r32_pairs = list(zip(winners, runners))            # 12 pairs
    third_pairs = list(zip(best_thirds[0::2], best_thirds[1::2]))  # 4 pairs
    all_r32_pairs = r32_pairs + third_pairs            # 16 pairs → 32 teams

    # ── Round of 32 ───────────────────────────────────────────────────────────
    r16_teams = []
    for a, b in all_r32_pairs:
        winner = sim_knockout_match(a, b, elo, attack, defence)
        loser  = b if winner == a else a
        results[loser]["r32"] += 1
        r16_teams.append(winner)

    # ── Round of 16 ───────────────────────────────────────────────────────────
    qf_teams = []
    for i in range(0, len(r16_teams), 2):
        a, b = r16_teams[i], r16_teams[i+1]
        winner = sim_knockout_match(a, b, elo, attack, defence)
        loser  = b if winner == a else a
        results[loser]["r16"] += 1
        qf_teams.append(winner)

    # ── Quarter-finals ────────────────────────────────────────────────────────
    sf_teams = []
    for i in range(0, len(qf_teams), 2):
        a, b = qf_teams[i], qf_teams[i+1]
        winner = sim_knockout_match(a, b, elo, attack, defence)
        loser  = b if winner == a else a
        results[loser]["quarter"] += 1
        sf_teams.append(winner)

    # ── Semi-finals ───────────────────────────────────────────────────────────
    finalists = []
    for i in range(0, len(sf_teams), 2):
        a, b = sf_teams[i], sf_teams[i+1]
        winner = sim_knockout_match(a, b, elo, attack, defence)
        loser  = b if winner == a else a
        results[loser]["semi"] += 1
        finalists.append(winner)

    # ── Final ─────────────────────────────────────────────────────────────────
    champion = sim_knockout_match(finalists[0], finalists[1], elo, attack, defence)
    runner_up = finalists[1] if champion == finalists[0] else finalists[0]
    results[champion]["winner"]  += 1
    results[runner_up]["final"]  += 1

    return results


# ─── Run N simulations ────────────────────────────────────────────────────────

def run_simulations(elo, attack, defence, n=N_SIMULATIONS):
    print(f"\nRunning {n:,} tournament simulations…")
    print("(This will take 2-4 minutes)\n")

    totals = {team: {"winner":0,"final":0,"semi":0,"quarter":0,"r16":0,"r32":0,"groups":0}
              for team in ALL_WC_TEAMS}

    for i in range(n):
        if i % 10_000 == 0 and i > 0:
            pct = i / n * 100
            print(f"  {i:,}/{n:,}  ({pct:.0f}%)")

        sim = sim_tournament(elo, attack, defence)
        for team, outcomes in sim.items():
            for stage, val in outcomes.items():
                totals[team][stage] += val

    # Convert to percentages
    odds = {}
    for team, outcomes in totals.items():
        odds[team] = {stage: val / n * 100 for stage, val in outcomes.items()}

    return odds


# ─── Print results ────────────────────────────────────────────────────────────

def print_results(odds, elo, attack, defence):
    sorted_teams = sorted(odds.items(), key=lambda x: x[1]["winner"], reverse=True)

    print("\n" + "═" * 90)
    print("  FIFA WORLD CUP 2026 — SIMULATION RESULTS")
    print(f"  Based on {N_SIMULATIONS:,} full tournament simulations")
    print("═" * 90)
    print(f"  {'#':>3}  {'Team':<22}  {'Elo':>5}  {'Win%':>7}  {'Final%':>7}  "
          f"{'Semi%':>7}  {'QF%':>7}  {'R16%':>7}  {'R32%':>7}  {'Out GS%':>8}")
    print(f"  {'─'*88}")

    for rank, (team, o) in enumerate(sorted_teams, 1):
        e = round(elo.get(team, ELO_START))
        print(f"  {rank:>3}  {team:<22}  {e:>5}  "
              f"{o['winner']:>6.1f}%  {o['final']:>6.1f}%  "
              f"{o['semi']:>6.1f}%  {o['quarter']:>6.1f}%  "
              f"{o['r16']:>6.1f}%  {o['r32']:>6.1f}%  {o['groups']:>7.1f}%")

    print(f"  {'─'*88}")

    # Group breakdown
    print("\n\n  GROUP STAGE BREAKDOWN")
    print("  " + "─" * 70)
    for group_name, teams in WC2026_GROUPS.items():
        group_teams_odds = [(t, odds[t]) for t in teams]
        group_teams_odds.sort(key=lambda x: x[1]["winner"], reverse=True)
        print(f"\n  Group {group_name}")
        print(f"  {'Team':<22}  {'Elo':>5}  {'Win%':>7}  {'Advance%':>9}  {'Exit GS%':>9}")
        print(f"  {'─'*56}")
        for team, o in group_teams_odds:
            advance = 100 - o["groups"]
            e = round(elo.get(team, ELO_START))
            print(f"  {team:<22}  {e:>5}  {o['winner']:>6.1f}%  {advance:>8.1f}%  {o['groups']:>8.1f}%")

    # Top 5 most likely to win
    print("\n\n  TOP 5 FAVOURITES TO LIFT THE TROPHY")
    print("  " + "─" * 40)
    for i, (team, o) in enumerate(sorted_teams[:5], 1):
        bar = "█" * int(o["winner"] * 2)
        print(f"  {i}. {team:<22}  {o['winner']:>5.1f}%  {bar}")

    print("\n" + "═" * 90)


# ─── Interactive match predictor ─────────────────────────────────────────────

def fuzzy_find(name: str, team_list: list) -> str | None:
    """
    Case-insensitive partial match. Returns the best matching team name
    or None if nothing is close enough.
    """
    name_lower = name.lower().strip()
    # Exact match first
    for t in team_list:
        if t.lower() == name_lower:
            return t
    # Partial match
    matches = [t for t in team_list if name_lower in t.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        print(f"  Did you mean one of: {', '.join(matches)}?")
        return None
    return None


def predict_match(home: str, away: str, elo: dict, attack: dict,
                  defence: dict, neutral: bool = True) -> None:
    h_elo = elo.get(home, ELO_START)
    a_elo = elo.get(away, ELO_START)
    h_att = attack.get(home, BASE_ATT)
    a_att = attack.get(away, BASE_ATT)
    h_def = defence.get(home, BASE_DEF)
    a_def = defence.get(away, BASE_DEF)

    home_adv  = 0.0 if neutral else HOME_ADV_GOALS
    elo_adj_h = max(0.6, min(1.0 + (h_elo - a_elo) / 1200, 1.6))
    elo_adj_a = max(0.6, min(1.0 + (a_elo - h_elo) / 1200, 1.6))

    lam_h = max(0.15, h_att / a_def * BASE_ATT * elo_adj_h + home_adv)
    lam_a = max(0.15, a_att / h_def * BASE_ATT * elo_adj_a)

    # Build score matrix + simulate
    matrix  = score_probability_matrix(lam_h, lam_a)
    scores  = list(matrix.keys())
    probs   = list(matrix.values())
    cum     = []; running = 0.0
    for p in probs:
        running += p; cum.append(running)

    home_wins = 0; away_wins = 0; draws = 0
    scorelines = defaultdict(int)
    N = 10_000

    for _ in range(N):
        r = random.random()
        lo, hi = 0, len(cum) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cum[mid] < r: lo = mid + 1
            else: hi = mid
        hg, ag = scores[lo]
        if random.random() < 0.30:
            hg = sample_nb(lam_h); ag = sample_nb(lam_a)
        if hg > ag:   home_wins += 1
        elif ag > hg: away_wins += 1
        else:         draws     += 1
        scorelines[f"{hg}-{ag}"] += 1

    top_scores = sorted(scorelines.items(), key=lambda x: x[1], reverse=True)[:8]
    venue = "neutral ground" if neutral else "home/away"

    # Find WC group for each team
    def find_group(team):
        for g, members in WC2026_GROUPS.items():
            if team in members:
                return f"Group {g}"
        return "–"

    print("\n" + "═" * 56)
    print(f"  {home:<22}  vs  {away}")
    print(f"  [{venue}]  {find_group(home)}  ·  {find_group(away)}")
    print("═" * 56)
    print(f"  {'':14}  {'Home':>10}      {'Away':>10}")
    print(f"  {'Elo':14}  {round(h_elo):>10}      {round(a_elo):>10}")
    print(f"  {'Attack':14}  {h_att:>10.2f}      {a_att:>10.2f}")
    print(f"  {'Defence':14}  {h_def:>10.2f}      {a_def:>10.2f}")
    print(f"  {'xG':14}  {lam_h:>10.2f}      {lam_a:>10.2f}")
    print("─" * 56)
    print(f"  {'Win':14}  {home_wins/N*100:>9.1f}%      {away_wins/N*100:.1f}%")
    print(f"  {'Draw':14}  {draws/N*100:>9.1f}%")
    print("─" * 56)
    print("  Top scorelines:")
    for s, c in top_scores:
        bar = "█" * int(c / N * 100 * 2)
        print(f"    {s:>5}  {c/N*100:>5.1f}%  {bar}")
    print(f"\n  Based on {N:,} simulations")
    print("═" * 56)


def print_wc_teams():
    print("\n  All 48 FIFA World Cup 2026 teams:\n")
    for group, teams in WC2026_GROUPS.items():
        print(f"  Group {group}: {', '.join(teams)}")
    print()


def interactive_menu(elo: dict, attack: dict, defence: dict, odds: dict | None):
    print("\n" + "═" * 56)
    print("  FIFA WORLD CUP 2026 — INTERACTIVE MODE")
    print("═" * 56)

    while True:
        print("\n  What would you like to do?")
        print("  [1] Predict a match between two teams")
        print("  [2] Show tournament winner odds")
        print("  [3] Show group breakdown")
        print("  [4] Show all 48 WC teams")
        print("  [5] Run full tournament simulation")
        print("  [q] Quit")

        choice = input("\n  Your choice: ").strip().lower()

        if choice == "q":
            print("\n  Good luck with your prediction pool! 🏆\n")
            break

        elif choice == "1":
            print("\n  (Type part of a country name — e.g. 'braz' for Brazil)")
            print("  Type 'teams' to see all 48 countries\n")

            home_input = input("  Home team: ").strip()
            if home_input.lower() == "teams":
                print_wc_teams()
                continue

            away_input = input("  Away team: ").strip()

            home = fuzzy_find(home_input, ALL_WC_TEAMS)
            away = fuzzy_find(away_input, ALL_WC_TEAMS)

            if not home:
                print(f"  ✗ '{home_input}' not found. Type 'teams' to see all team names.")
                continue
            if not away:
                print(f"  ✗ '{away_input}' not found. Type 'teams' to see all team names.")
                continue
            if home == away:
                print("  ✗ Pick two different teams.")
                continue

            neutral_input = input("  Neutral venue? (y/n, default y): ").strip().lower()
            neutral = neutral_input != "n"
            predict_match(home, away, elo, attack, defence, neutral)

        elif choice == "2":
            if odds is None:
                print("  No simulation results yet — run option [5] first.")
            else:
                sorted_teams = sorted(odds.items(), key=lambda x: x[1]["winner"], reverse=True)
                print("\n  " + "─" * 52)
                print(f"  {'#':>3}  {'Team':<22}  {'Win%':>7}  {'Final%':>7}")
                print("  " + "─" * 52)
                for rank, (team, o) in enumerate(sorted_teams, 1):
                    bar = "█" * int(o["winner"] * 1.5)
                    print(f"  {rank:>3}  {team:<22}  {o['winner']:>6.1f}%  {o['final']:>6.1f}%  {bar}")

        elif choice == "3":
            if odds is None:
                print("  No simulation results yet — run option [5] first.")
            else:
                for group_name, teams in WC2026_GROUPS.items():
                    group_data = [(t, odds[t]) for t in teams]
                    group_data.sort(key=lambda x: x[1]["winner"], reverse=True)
                    print(f"\n  Group {group_name}")
                    print(f"  {'Team':<22}  {'Elo':>5}  {'Advance%':>9}  {'Win%':>7}")
                    print(f"  {'─'*48}")
                    for team, o in group_data:
                        advance = 100 - o["groups"]
                        e = round(elo.get(team, ELO_START))
                        print(f"  {team:<22}  {e:>5}  {advance:>8.1f}%  {o['winner']:>6.1f}%")

        elif choice == "4":
            print_wc_teams()

        elif choice == "5":
            print("\n  Running 100,000 simulations — this takes ~3 minutes…")
            odds = run_simulations(elo, attack, defence, n=N_SIMULATIONS)
            print_results(odds, elo, attack, defence)

        else:
            print("  ✗ Invalid choice. Enter 1–5 or q.")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    elo, attack, defence, match_counts = load_and_rate()

    # Check all WC teams have ratings
    missing = [t for t in ALL_WC_TEAMS if t not in elo]
    if missing:
        print(f"\n  Warning: no data for {missing} — using default 1500 Elo")
    else:
        print(f"\n  All 48 teams found in dataset ✓")

    # Show WC team ratings
    print(f"\n  {'Team':<22}  {'Elo':>5}  {'Attack':>7}  {'Defence':>8}")
    print(f"  {'─'*48}")
    for team in sorted(ALL_WC_TEAMS, key=lambda t: elo.get(t, ELO_START), reverse=True):
        e = round(elo.get(team, ELO_START))
        a = round(attack.get(team, BASE_ATT), 2)
        d = round(defence.get(team, BASE_DEF), 2)
        print(f"  {team:<22}  {e:>5}  {a:>7.2f}  {d:>8.2f}")

    # Ask whether to run full sim upfront or go straight to menu
    print("\n  Run full 100,000-simulation tournament now?")
    run_now = input("  (y/n — you can also run it later from the menu): ").strip().lower()

    odds = None
    if run_now == "y":
        odds = run_simulations(elo, attack, defence, n=N_SIMULATIONS)
        print_results(odds, elo, attack, defence)

    # Drop into interactive menu
    interactive_menu(elo, attack, defence, odds)


if __name__ == "__main__":
    main()