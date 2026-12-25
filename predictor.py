import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier

CSV_PATH = 'all_matches.csv'
WINDOW = 5
STRENGTH_WINDOW = 38   
API_URL = 'https://api.football-data.org/v4/competitions/PL/matches?status=FINISHED'


NAME_MAP = {
    'Coventry City FC': 'Coventry',
    'Manchester City FC': 'Man City',
    'Manchester United FC': 'Man United',
    'Tottenham Hotspur FC': 'Tottenham',
    'Wolverhampton Wanderers FC': 'Wolves',
    'Brighton & Hove Albion FC': 'Brighton',
    'Nottingham Forest FC': "Nott'm Forest",
    'Newcastle United FC': 'Newcastle',
    'West Ham United FC': 'West Ham',
    'Leeds United FC': 'Leeds',
    'Leicester City FC': 'Leicester',
    'Norwich City FC': 'Norwich',
    'Ipswich Town FC': 'Ipswich',
    'West Bromwich Albion FC': 'West Brom',
    'Luton Town FC': 'Luton',
    'Cardiff City FC': 'Cardiff',
    'Swansea City AFC': 'Swansea',
    'Stoke City FC': 'Stoke',
    'Hull City AFC': 'Hull',
    'Huddersfield Town AFC': 'Huddersfield',
    'Queens Park Rangers FC': 'QPR',
}

FEATURES = [
    'home_form_points_avg', 'away_form_points_avg', 'form_diff',
    'home_weighted_form', 'away_weighted_form', 'weighted_form_diff',
    'home_avg_goals_scored', 'home_avg_goals_conceded',
    'away_avg_goals_scored', 'away_avg_goals_conceded',
    'goal_scoring_diff', 'goal_conceding_diff',
    'home_avg_shots_on_target', 'away_avg_shots_on_target',
    'home_strength_points_avg', 'away_strength_points_avg', 'strength_diff',
]
LABEL_MAP = {'H': 'Home Win', 'D': 'Draw', 'A': 'Away Win'}



def load_csv(path=CSV_PATH):
    df = pd.read_csv(path)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    df['match_id'] = df.index
    return df


def to_csv_name(api_name):
    if api_name in NAME_MAP:
        return NAME_MAP[api_name]
    return api_name.replace(' AFC', '').replace('AFC ', '').replace(' FC', '')


def fetch_api_matches(api_key):
    """Finished Premier League matches of the current season.
    Returns (DataFrame with the CSV's column names, {team: crest url})."""
    r = requests.get(API_URL, headers={'X-Auth-Token': api_key}, timeout=15)
    r.raise_for_status()

    rows, crests = [], {}
    for m in r.json()['matches']:
        home, away = to_csv_name(m['homeTeam']['name']), to_csv_name(m['awayTeam']['name'])
        crests[home], crests[away] = m['homeTeam'].get('crest'), m['awayTeam'].get('crest')
        hg, ag = m['score']['fullTime']['home'], m['score']['fullTime']['away']
        if hg is None or ag is None:
            continue
        rows.append({
            'Date': pd.to_datetime(m['utcDate']).tz_convert(None).normalize(),
            'Home Team': home, 'Away Team': away,
            'Full Time Home Team Goals': hg, 'Full Time Away Team Goals': ag,
            'Full Time Result': 'H' if hg > ag else ('A' if hg < ag else 'D'),
        })  
    return pd.DataFrame(rows), crests


def add_api_matches(df, api_df):
    """Add API matches that aren't already in the CSV."""
    combined = pd.concat([df.drop(columns='match_id'), api_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=['Date', 'Home Team', 'Away Team'])
    combined = combined.sort_values('Date').reset_index(drop=True)
    combined['match_id'] = combined.index
    return combined


def build_long_format(df):
    """One row per team per match, from that team's own perspective."""
    home_rows = df[['match_id', 'Date', 'Home Team', 'Away Team',
                    'Full Time Home Team Goals', 'Full Time Away Team Goals',
                    'Home Team Shots on Target', 'Full Time Result']].copy()
    home_rows.columns = ['match_id', 'Date', 'team', 'opponent',
                         'goals_scored', 'goals_conceded', 'shots_on_target', 'ftr']
    home_rows['points'] = home_rows['ftr'].map({'H': 3, 'D': 1, 'A': 0})

    away_rows = df[['match_id', 'Date', 'Away Team', 'Home Team',
                    'Full Time Away Team Goals', 'Full Time Home Team Goals',
                    'Away Team Shots on Target', 'Full Time Result']].copy()
    away_rows.columns = ['match_id', 'Date', 'team', 'opponent',
                         'goals_scored', 'goals_conceded', 'shots_on_target', 'ftr']
    away_rows['points'] = away_rows['ftr'].map({'A': 3, 'D': 1, 'H': 0})

    long_df = pd.concat([home_rows, away_rows], ignore_index=True)
    return long_df.sort_values(['team', 'Date']).reset_index(drop=True)


def weighted_mean(x):
    """Last 5 matches, newest counts most: weights 1,2,3,4,5 (oldest -> newest)."""
    return np.average(x, weights=np.arange(1, len(x) + 1))


def add_rolling_stats(long_df, shift=True):
    grp = long_df.groupby('team')

    def roll(series):
        s = series.shift(1) if shift else series
        return s.rolling(WINDOW, min_periods=1).mean()

    def roll_weighted(series):
        s = series.shift(1) if shift else series
        return s.rolling(WINDOW, min_periods=1).apply(weighted_mean, raw=True)

    def long_run(series):
        s = series.shift(1) if shift else series
        return s.rolling(STRENGTH_WINDOW, min_periods=1).mean()

    long_df['form_points_avg'] = grp['points'].transform(roll)
    long_df['weighted_form'] = grp['points'].transform(roll_weighted)
    long_df['avg_goals_scored'] = grp['goals_scored'].transform(roll)
    long_df['avg_goals_conceded'] = grp['goals_conceded'].transform(roll)
    long_df['avg_shots_on_target'] = grp['shots_on_target'].transform(roll)
    long_df['strength_points_avg'] = grp['points'].transform(long_run)
    if shift:
        long_df['n_prior_matches'] = grp.cumcount()
    return long_df


def build_training_table(df):
    long_df = build_long_format(df)
    long_df = add_rolling_stats(long_df, shift=True)

    feat_cols = ['form_points_avg', 'weighted_form', 'avg_goals_scored', 'avg_goals_conceded',
                 'avg_shots_on_target', 'strength_points_avg', 'n_prior_matches']

    home_feats = long_df.merge(df[['match_id', 'Home Team']], left_on=['match_id', 'team'],
                               right_on=['match_id', 'Home Team'])[['match_id'] + feat_cols]
    home_feats.columns = ['match_id'] + ['home_' + c for c in feat_cols]

    away_feats = long_df.merge(df[['match_id', 'Away Team']], left_on=['match_id', 'team'],
                               right_on=['match_id', 'Away Team'])[['match_id'] + feat_cols]
    away_feats.columns = ['match_id'] + ['away_' + c for c in feat_cols]

    model_df = df.merge(home_feats, on='match_id').merge(away_feats, on='match_id')
    model_df['form_diff'] = model_df['home_form_points_avg'] - model_df['away_form_points_avg']
    model_df['weighted_form_diff'] = model_df['home_weighted_form'] - model_df['away_weighted_form']
    model_df['strength_diff'] = model_df['home_strength_points_avg'] - model_df['away_strength_points_avg']
    model_df['goal_scoring_diff'] = model_df['home_avg_goals_scored'] - model_df['away_avg_goals_scored']
    model_df['goal_conceding_diff'] = model_df['away_avg_goals_conceded'] - model_df['home_avg_goals_conceded']

    model_df = model_df[(model_df['home_n_prior_matches'] >= WINDOW) &
                        (model_df['away_n_prior_matches'] >= WINDOW)].reset_index(drop=True)
    return model_df


def train_model(df):
    model_df = build_training_table(df)
    rf = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20, random_state=42)
    rf.fit(model_df[FEATURES], model_df['Full Time Result'])
    return rf


def get_latest_team_stats(df):
    long_df = build_long_format(df)
    long_df['shots_on_target'] = long_df.groupby('team')['shots_on_target'].ffill()
    long_df['shots_on_target'] = long_df['shots_on_target'].fillna(long_df['shots_on_target'].mean())
    long_df = add_rolling_stats(long_df, shift=False)
    return long_df.sort_values('Date').groupby('team').tail(1).set_index('team')


def get_current_teams(latest_stats):
    """Teams whose last match was in the most recent season."""
    season = latest_stats['Date'].apply(lambda d: d.year if d.month >= 7 else d.year - 1)
    return sorted(latest_stats.index[season == season.max()])


def predict_match(home_team, away_team, model, latest_stats):
    h, a = latest_stats.loc[home_team], latest_stats.loc[away_team]
    row = pd.DataFrame([{
        'home_form_points_avg': h['form_points_avg'],
        'away_form_points_avg': a['form_points_avg'],
        'form_diff': h['form_points_avg'] - a['form_points_avg'],
        'home_weighted_form': h['weighted_form'],
        'away_weighted_form': a['weighted_form'],
        'weighted_form_diff': h['weighted_form'] - a['weighted_form'],
        'home_avg_goals_scored': h['avg_goals_scored'],
        'home_avg_goals_conceded': h['avg_goals_conceded'],
        'away_avg_goals_scored': a['avg_goals_scored'],
        'away_avg_goals_conceded': a['avg_goals_conceded'],
        'goal_scoring_diff': h['avg_goals_scored'] - a['avg_goals_scored'],
        'goal_conceding_diff': a['avg_goals_conceded'] - h['avg_goals_conceded'],
        'home_avg_shots_on_target': h['avg_shots_on_target'],
        'away_avg_shots_on_target': a['avg_shots_on_target'],
        'home_strength_points_avg': h['strength_points_avg'],
        'away_strength_points_avg': a['strength_points_avg'],
        'strength_diff': h['strength_points_avg'] - a['strength_points_avg'],
    }])[FEATURES]

    proba = dict(zip(model.classes_, model.predict_proba(row)[0]))
    pred = model.predict(row)[0]
    return pred, proba
