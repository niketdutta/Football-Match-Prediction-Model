# ⚽ Football Match Prediction Engine

A statistical football match prediction system built entirely in Python with no external dependencies. Uses **Elo ratings**, **attack/defence strength indices**, **Dixon-Coles correction**, and **Monte Carlo simulation** to predict match outcomes and simulate the full **FIFA World Cup 2026** tournament.

---

## Features

- **Elo strength index** — every team rated across 50,000+ international matches since 1872
- **Separate attack / defence ratings** — captures teams that grind out 1-0 wins vs teams that play open football
- **Dixon-Coles correction** — fixes Poisson's tendency to over/underestimate low-scoring draws
- **Negative binomial sampling** — more realistic goal variance than plain Poisson
- **Recency decay** — recent matches count more (3-year half-life)
- **Tournament weighting** — World Cup games worth far more than friendlies
- **Neutral ground detection** — home advantage only applied at non-neutral venues
- **Form window** — last 10 matches get an extra weight multiplier
- **Head-to-head adjustment** — historical record between two teams nudges the prediction
- **Full WC 2026 simulator** — 100,000 tournament simulations, group tables, knockout bracket, winner odds

---

## Project Structure

```
football-predictor/
│
├── results.csv                  # Match dataset (download separately — see below)
├── football_predictor_v2.py     # Single match predictor
├── wc2026_simulator.py          # Full World Cup 2026 simulator
└── README.md
```

---

## Dataset

This project uses the open-source international football results dataset maintained by **Mart Jürisoo**:

🔗 [github.com/martj42/international_results](https://github.com/martj42/international_results)

It contains every international match played since 1872 — over 50,000 games — with home team, away team, score, tournament, and neutral ground flag.

### Download the dataset

**Option 1 — curl (recommended):**
```bash
curl -o results.csv https://raw.githubusercontent.com/martj42/international_results/master/results.csv
```

**Option 2 — wget:**
```bash
wget -O results.csv https://raw.githubusercontent.com/martj42/international_results/master/results.csv
```

**Option 3 — manual:**
Go to the [raw CSV link](https://raw.githubusercontent.com/martj42/international_results/master/results.csv), right-click → Save As → save as `results.csv` in the project folder.

Place `results.csv` in the **same folder** as the Python scripts.

### Keeping data fresh

The dataset is updated regularly after major match windows. Re-run the curl command above before each use to get the latest matches.

To check how recent your local copy is:
```bash
tail -5 results.csv
```

---

## Requirements

- Python 3.8 or higher
- No external libraries — uses only the Python standard library (`csv`, `math`, `random`, `datetime`, `collections`)

---

## Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/football-predictor.git
cd football-predictor

# Download the dataset
curl -o results.csv https://raw.githubusercontent.com/martj42/international_results/master/results.csv
```

That's it. No `pip install` needed.

---

## Usage

### 1. Single match predictor

```bash
python football_predictor_v2.py
```

On first run it loads and rates all 50,000+ matches (takes ~15 seconds), then:

- Prints the **top 20 teams** by current Elo strength
- Runs **three example predictions** (Argentina vs France, Brazil vs England, South Africa vs Canada)
- Drops into an **interactive prompt** where you type any two team names

**Example session:**
```
Home team: Brazil
Away team: Germany
Neutral venue? (y/n, default n): y
```

**Example output:**
```
════════════════════════════════════════════════════════
  Brazil                  vs  Germany
  [neutral ground]
════════════════════════════════════════════════════════
                    Home            Away
  Elo               1923            1876
  Rank                #2              #5
  Attack            1.84            1.71
  Defence           1.21            1.18
  Form (x)          1.09            1.04
  xG                1.68            1.52
────────────────────────────────────────────────────────
  Win               48.2%           36.1%
  Draw              15.7%
────────────────────────────────────────────────────────
  Top scorelines (Dixon-Coles corrected):
    1-0    9.8%  ████████████████████
    2-1    9.2%  ██████████████████
    1-1    8.7%  █████████████████
    2-0    8.1%  ████████████████
    0-1    6.9%  █████████████
    1-2    6.4%  ████████████

  10,000 Monte Carlo simulations · NB dispersion=0.15
════════════════════════════════════════════════════════
```

**Team name tip:** Names must match the dataset exactly. Use the rankings table printed at startup as your reference. Type `rank` at the home team prompt to reprint it.

---

### 2. World Cup 2026 simulator

```bash
python wc2026_simulator.py
```

Simulates the **entire 2026 FIFA World Cup** 100,000 times and prints:

- All 48 teams with current Elo, attack, and defence ratings
- **Full odds table** — Win / Final / Semi / Quarter-final / R16 / R32 / Group exit %
- **Group-by-group breakdown** — each group's advance/exit probabilities
- **Top 5 favourites** to win the trophy

> ⏱ Runtime: approximately 3–5 minutes for 100,000 simulations on a modern laptop.

**Example output (excerpt):**
```
══════════════════════════════════════════════════════════════════════════════════════════
  FIFA WORLD CUP 2026 — SIMULATION RESULTS
  Based on 100,000 full tournament simulations
══════════════════════════════════════════════════════════════════════════════════════════
    #  Team                    Elo    Win%   Final%   Semi%    QF%    R16%    R32%  Out GS%
  ────────────────────────────────────────────────────────────────────────────────────────
    1  Argentina              1923   18.4%   28.1%   41.2%   58.3%   74.1%   88.2%    11.8%
    2  France                 1901   14.2%   24.6%   38.8%   55.1%   71.4%   86.9%    13.1%
    3  Brazil                 1889   13.1%   22.9%   36.4%   53.2%   69.8%   85.4%    14.6%
  ...

  TOP 5 FAVOURITES TO LIFT THE TROPHY
  ────────────────────────────────────────────
  1. Argentina              18.4%  ████████████████████████████████████
  2. France                 14.2%  ████████████████████████████
  3. Brazil                 13.1%  ██████████████████████████
  4. England                 9.8%  ███████████████████
  5. Spain                   8.4%  ████████████████
```

---

## How the model works

### Step 1 — Elo ratings

Every team starts at **1500**. After each match, points transfer from the loser to the winner based on:

- **Expected result** — beating a stronger team moves the needle more
- **Tournament weight** — World Cup (1.6×) vs friendly (0.3×)
- **Recency decay** — exponential decay with a 3-year half-life
- **Goal difference multiplier** — a 4-0 win shifts ratings more than 1-0, capped at 2.5×

### Step 2 — Attack / defence ratings

Separate from Elo, each team maintains an **attack score** (goals scored tendency) and **defence score** (goals conceded tendency). These update via a gradient step after every match — how far actual goals deviated from expected goals. This means:

- A team that consistently wins 1-0 gets a high defence rating, not just a high Elo
- A team that wins 4-3 gets a high attack rating but a weak defence rating

### Step 3 — Expected goals (xG)

For a given match, expected goals are computed as:

```
xG_home = (attack_home / defence_away) × base_goals × elo_adjustment × form_multiplier + home_advantage
xG_away = (attack_away / defence_home) × base_goals × elo_adjustment × form_multiplier
```

Where:
- `elo_adjustment` scales between 0.6 and 1.6 based on Elo difference
- `form_multiplier` is 0.85–1.15 based on results in the last 10 matches
- `home_advantage` is +0.20 goals (not applied at neutral venues)
- Head-to-head record adds a small nudge (±0.08 goals)

### Step 4 — Dixon-Coles correction

Standard Poisson overestimates 0-0 draws and underestimates 1-1 draws. The Dixon-Coles correction applies a small adjustment factor (τ) specifically to scorelines involving 0 or 1 goals, making low-scoring predictions more realistic.

### Step 5 — Monte Carlo simulation

10,000 (single match) or 100,000 (tournament) independent matches are simulated by sampling from the corrected score distribution. A 30% negative binomial blend adds realistic variance — real football produces more 0-0s and more 5-0s than pure Poisson predicts.

For knockout matches, extra time is simulated (⅓ of regular-time goal rate over 30 minutes) followed by a 50/50 penalty shootout if still level.

---

## Customising the World Cup groups

Edit the `WC2026_GROUPS` dictionary at the top of `wc2026_simulator.py` to swap in confirmed qualifiers as they are announced:

```python
WC2026_GROUPS = {
    "A": ["USA", "Mexico", "Canada", "Panama"],
    "B": ["Brazil", "Ecuador", "Uruguay", "Venezuela"],
    # ... etc
}
```

Team names must match the dataset exactly (check with `tail -5 results.csv` or the rankings printout).

---

## Tuning the model

Key parameters at the top of each script:

| Parameter | Default | Effect |
|---|---|---|
| `K_BASE` | 32 | How fast Elo ratings change |
| `HALF_LIFE_YEARS` | 3 | How quickly old matches fade |
| `HOME_ADV_GOALS` | 0.20 | Home advantage in expected goals |
| `NB_DISPERSION` | 0.15 | Variance in goal sampling (higher = more upsets) |
| `FORM_WINDOW` | 10 | Number of recent matches for form rating |
| `N_SIMULATIONS` | 10,000 / 100,000 | More = more accurate, slower |

---

## Limitations

- **No player-level data** — injuries, suspensions, and squad rotation are not modelled
- **No in-game data** — xG from shots, possession, etc. are not used
- **Historical data only** — a newly promoted team with few matches gets a weaker rating than reality
- **Group draw** — the 2026 groups used are based on expected qualifiers; update `WC2026_GROUPS` once the official draw is confirmed

---

## Data source credit

Match data from [martj42/international_results](https://github.com/martj42/international_results) — an open dataset of all international football results since 1872, maintained by Mart Jürisoo.

---

## License

MIT License — free to use, modify, and distribute.
