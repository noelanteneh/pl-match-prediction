# Premier League Match Predictor

A small Streamlit app that predicts the result of an English Premier League match (home win, draw or away win) from each team's recent form. A random forest is trained on every league match since the 2000/01 season, and the app shows the predicted outcome with probabilities for all three results.

## Features

- Pick any two current Premier League teams and get the most likely result plus win/draw/loss probabilities.
- Shows the form numbers behind the prediction (points per game, weighted form, goals scored and conceded).
- Optional live data: with a [football-data.org](https://www.football-data.org/) API key, the app adds this season's finished matches to the historical data and shows team crests. Without a key it runs on the CSV alone.
- Falls back to the CSV automatically if the API is unreachable.

## Project structure

```
match_predictor/
├── app.py              # Streamlit UI
├── predictor.py        # Data loading, feature engineering, model training, prediction
├── all_matches.csv     # Historical matches, 2000-08-19 to 2026-05-24 (9,880 matches)
├── requirements.txt    # Python dependencies
└── .streamlit/
    └── secrets.toml    # Local API key (git-ignored)
```

## Getting started

Requires Python 3.9+.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. Run it from the project folder, because `all_matches.csv` is loaded by relative path.

### Optional: live data

Get a free API key from [football-data.org](https://www.football-data.org/client/register), then provide it in one of two ways:

1. **Streamlit secrets** (local): create `.streamlit/secrets.toml` containing

   ```toml
   FOOTBALL_DATA_KEY = "your-api-key"
   ```

2. **Environment variable**:

   ```bash
   export FOOTBALL_DATA_KEY="your-api-key"
   ```

The sidebar tells you whether the API data was loaded. API results are cached for one hour.

> `secrets.toml` is listed in `.gitignore`. Never commit or share it. If you deploy to Streamlit Community Cloud, add the key under *Settings → Secrets* instead.

## How it works

**Data.** `all_matches.csv` has one row per match with the score, result, shots, fouls, corners and cards. The model only uses goals, results and shots on target. API matches are merged in by date and team names, skipping duplicates. Team names from the API are mapped to the CSV's short names via `NAME_MAP` in `predictor.py`.

**Features.** For each match, every team's stats are computed *before* kickoff (shifted by one match, so there is no leakage from the match itself):

| Feature group | Description |
|---|---|
| Form | Average points over the last 5 matches |
| Weighted form | Same window, newest match weighted most (weights 1–5) |
| Goals | Average goals scored and conceded over the last 5 matches |
| Shots on target | Average over the last 5 matches |
| Strength | Average points per game over the last 38 matches |
| Differences | Home-minus-away gaps for form, weighted form, goals scored, goals conceded and strength |

In total there are 17 features. Matches where either team has fewer than 5 prior matches are excluded from training.

**Model.** `RandomForestClassifier` (300 trees, max depth 6, min 20 samples per leaf, `random_state=42`), trained at app start and cached.

**Prediction.** The app uses each team's most recent rolling stats as input and reports the model's class probabilities for `H`, `D` and `A`.

## Configuration

Constants at the top of `predictor.py`:

| Constant | Default | Meaning |
|---|---|---|
| `WINDOW` | `5` | Matches used for form and goal averages |
| `STRENGTH_WINDOW` | `38` | Matches used for long-run strength (about one season) |
| `CSV_PATH` | `all_matches.csv` | Historical data file |

## Limitations

- Football is high-variance. Draws are hard to predict, and the model is best treated as a rough guide, not betting advice.
- No injuries, lineups, transfers, home/away splits, head-to-head history or odds are used.
- Teams promoted since the CSV's last season may have little history until API data is added.
- API matches don't include shots on target, so for those matches the last known value per team is carried forward.
- No train/test evaluation is included in the repo, so accuracy is not reported here.

## Data and credits

Match data follows the [football-data.co.uk](https://www.football-data.co.uk/) column format. Live results and crests come from the [football-data.org](https://www.football-data.org/) API. Check their terms before redistributing the data.
