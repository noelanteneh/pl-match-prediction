import os
import streamlit as st
import predictor as pl

st.set_page_config(page_title='PL Match Predictor')

with open('style.css') as f:
    st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return pl.train_model(pl.load_csv())


@st.cache_data(ttl=3600)   
def get_latest(api_key):
    df = pl.load_csv()
    crests, message = {}, ''
    if api_key:   
        api_df, crests = pl.fetch_api_matches(api_key)
        unknown = sorted(set(api_df['Home Team']) - set(df['Home Team']))
        df = pl.add_api_matches(df, api_df)
        message = f"API: {len(api_df)} matches this season, latest {api_df['Date'].max().date()}"
        if unknown:
            message += f". Not in your CSV (check NAME_MAP): {', '.join(unknown)}"
    return pl.get_latest_team_stats(df), crests, message


@st.cache_data
def get_latest_csv_only():
    return pl.get_latest_team_stats(pl.load_csv())



try:
    api_key = st.secrets['FOOTBALL_DATA_KEY']        
except Exception:
    api_key = os.environ.get('FOOTBALL_DATA_KEY', '')  

model = get_model()
try:
    latest, crests, message = get_latest(api_key)
    ok = bool(message)
except Exception as e:
    latest, crests, ok = get_latest_csv_only(), {}, False
    message = f'API not reachable right now, using the CSV only (no badges). Try again later. ({type(e).__name__})'
if message and not ok:
    st.sidebar.warning(message)
elif not api_key:
    st.sidebar.warning('No API key set: using the CSV data only.')

st.title(" Premier League Match Predictor")

teams = pl.get_current_teams(latest)
col1, col2 = st.columns(2)
with col1:
    home = st.selectbox('Home team', teams, index=teams.index('Arsenal') if 'Arsenal' in teams else 0)
    if crests.get(home):
        st.image(crests[home], width=90)
with col2:
    away = st.selectbox('Away team', teams, index=teams.index('Chelsea') if 'Chelsea' in teams else 1)
    if crests.get(away):
        st.image(crests[away], width=90)

if st.button('Predict', type='primary'):
    if home == away:
        st.error('Pick two different teams.')
    else:
        pred, proba = pl.predict_match(home, away, model, latest)
        names = {'H': f'{home} win', 'D': 'Draw', 'A': f'{away} win'}

        st.subheader(f'Most likely: {names[pred]}')
        for key in ['H', 'D', 'A']:
            st.write(f'{names[key]}: {proba.get(key, 0) * 100:.1f}%')
            st.progress(float(proba.get(key, 0)))

        st.caption('Current form going into this match')
        cols = ['Date', 'form_points_avg', 'weighted_form', 'avg_goals_scored', 'avg_goals_conceded']
        table = latest.loc[[home, away], cols]
        table['Date'] = table['Date'].dt.strftime('%d %b %Y')
        table.columns = ['Last match used', 'Points/game (last 5)', 'Weighted points (last 5)', 'Goals scored', 'Goals conceded']
        st.dataframe(table.round(2))
