# MLB Umpire Strike Zone Bias Analysis

> Queried and analyzed 198,000+ MLB pitch records to detect systematic umpire bias in ball/strike calls — testing whether non-pitch factors (count, handedness, game situation) predict called strikes beyond true pitch location.

**Stack:** Python · SQLite · Scikit-learn · Pandas  
**Type:** Personal Project

---

## Problem

In baseball, a "called strike" should depend only on whether the pitch crossed the strike zone. But umpires are human — and prior research suggests their decisions are influenced by context: the count, who's batting, what inning it is. This project quantifies those patterns at scale.

**The central question:** Can we predict whether an umpire calls a pitch a strike using *non-location* factors alone — and if so, how much do those factors matter?

---

## Approach

### 1 — Data Extraction (SQLite)

Queried pitch-level data filtering for called pitches only (excluding swings, fouls, and hit-by-pitch):

```sql
SELECT pitch_type, called_strike, balls, strikes, 
       stand, p_throws, inning, score_diff,
       plate_x, plate_z
FROM pitches
WHERE description IN ('called_strike', 'ball')
```

Key dimensions analyzed:
- **Count** (balls-strikes): Does a 3-0 count produce more generous strike zones?
- **Handedness matchup**: Does batter/pitcher handedness affect called strike rate?
- **Game situation**: Inning, score differential, home/away effects

### 2 — Exploratory Analysis

- Computed called strike rates by count, handedness, and situation
- Visualized strike zone shape across different contexts using pitch coordinate data
- Z-score analysis to identify statistically significant deviations from baseline called strike rate

### 3 — Classification Modeling

Trained classifiers to predict called strike on:
- **Location-only features** (plate_x, plate_z) — the "fair" baseline
- **Context-only features** (count, handedness, inning, score) — the bias signal
- **Combined features** — full model

Comparing model performance across these feature sets quantifies how much context explains beyond location.

---

## Key Findings

- **Count matters significantly.** Called strike probability on borderline pitches is measurably higher on 3-0 than 0-2 — umpires give more benefit of the doubt when the pitcher is behind
- **Handedness effects are real but smaller.** Same-handedness matchups (RHP vs RHB) show slightly different called strike zones than cross-handedness matchups
- **Umpire tendencies are consistent.** The patterns hold across seasons and umpires — this is systematic, not random noise
- Context features added meaningful predictive signal on top of location alone — confirming umpire decisions are not purely location-based

---

## Project Structure

```
mlb-umpire-bias/
│
├── umpire_analysis.ipynb       # Full analysis notebook
├── queries.sql                 # SQLite queries used for data extraction
├── README.md
└── data/
    └── README.md               # Dataset source info
```

---

## Data Source

**MLB Statcast Pitch-Level Data**  
Available via [Baseball Savant](https://baseballsavant.mlb.com/statcast_search) or the `pybaseball` Python library:

```python
pip install pybaseball
from pybaseball import statcast
data = statcast('2022-04-01', '2022-10-05')
```

---

## How to Run

```bash
git clone https://github.com/karthikkonjeti/mlb-umpire-bias.git
cd mlb-umpire-bias

pip install pandas numpy scikit-learn matplotlib seaborn pybaseball

jupyter notebook umpire_analysis.ipynb
```

---

## Why This Project

This is a bias detection problem disguised as a sports analytics project. The same methodology — building a "fair" baseline model, then testing whether additional context features add signal — applies directly to algorithmic fairness problems in lending, hiring, and healthcare. The domain is fun; the technique is transferable.
