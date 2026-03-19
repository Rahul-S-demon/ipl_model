"""
IPL T20 Powerplay Run Prediction Model - v3
Predicts: runs scored in first 6 overs (powerplay) per innings
Output:   predicted_score

Key improvements:
- Cross-validation blend (not training-set blend) prevents XGBoost overfitting
- expected_score (lookup-based) used as a feature AND as a prediction floor
- Stronger regularisation on boosting models
- Fixed blend: 40% XGB + 35% LGB + 25% lookup-based expected_score
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_predict, KFold

try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    import lightgbm as lgb
    _HAS_LGB = True
except ImportError:
    _HAS_LGB = False

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

# ─────────────────────────────────────────────────────────────────────────────
DELIVERIES_PATH = "/var/deliveries_updated_ipl_upto_2025.csv"
MATCHES_PATH    = "/var/matches_updated_ipl_upto_2025.csv"
GLOBAL_MEAN     = 47.7   # actual IPL powerplay average from real data

CAT_COLS = ["venue", "batting_team", "bowling_team", "toss_winner", "toss_decision"]

FEATURE_COLS = [
    "venue_enc", "batting_team_enc", "bowling_team_enc",
    "toss_winner_enc", "toss_decision_enc",
    "venue_pp_mean", "venue_pp_std",
    "venue_pp_inn1_mean", "venue_pp_inn2_mean",
    "bat_pp_mean", "bat_pp_std", "bat_pp_recent",
    "bowl_pp_mean", "bowl_pp_recent",
    "h2h_pp_mean", "h2h_pp_count",
    "venue_bat_pp_mean",
    "toss_bat_adv", "toss_field_adv",
    "is_inning2",
    "season_pp_mean", "year",
    "expected_pp_score",
]


def _n(s):
    return str(s).strip().lower() if pd.notna(s) else 'unknown'


def _partial_match(query: str, lookup: dict, default=None):
    q = _n(query)
    if q in lookup:
        return lookup[q]
    for k, v in lookup.items():
        if q in k:
            return v
    for k, v in lookup.items():
        if k in q:
            return v
    return default


class MyModel:

    def __init__(self):
        self.label_encoders  = {}
        self.imputer         = SimpleImputer(strategy="mean")

        # ── XGBoost — heavily regularised ────────────────────────────────
        if _HAS_XGB:
            self.m1 = xgb.XGBRegressor(
                n_estimators=300, learning_rate=0.05, max_depth=4,
                subsample=0.7, colsample_bytree=0.6,
                min_child_weight=5, reg_alpha=5, reg_lambda=10,
                random_state=42, verbosity=0, n_jobs=1, tree_method="hist"
            )
        else:
            self.m1 = GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.05, max_depth=3,
                subsample=0.7, min_samples_leaf=10, random_state=42
            )

        # ── LightGBM — heavily regularised ───────────────────────────────
        if _HAS_LGB:
            self.m2 = lgb.LGBMRegressor(
                n_estimators=300, learning_rate=0.05, max_depth=4,
                num_leaves=20, subsample=0.7, colsample_bytree=0.6,
                min_child_samples=20, reg_alpha=5, reg_lambda=10,
                random_state=42, verbose=-1, n_jobs=1
            )
        else:
            self.m2 = RandomForestRegressor(
                n_estimators=200, max_depth=5,
                min_samples_leaf=10, random_state=42, n_jobs=1
            )

        # ── Ridge ─────────────────────────────────────────────────────────
        self.m3 = Ridge(alpha=10.0)

        # ── Powerplay lookup tables ───────────────────────────────────────
        self.venue_pp_stats   = {}
        self.bat_pp_stats     = {}
        self.bowl_pp_stats    = {}
        self.h2h_pp_stats     = {}
        self.venue_bat_pp     = {}
        self.season_pp_stats  = {}

        # Fixed blend weights — prevents overfitting via training-set blend
        # 35% XGB + 30% LGB + 35% Ridge (Ridge is nearly = expected_score)
        self.blend_w = np.array([0.35, 0.30, 0.35])
        self.trained  = False

    # ── Lookup helpers ─────────────────────────────────────────────────────
    def _vlookup(self, venue, field, default=None):
        d = default if default is not None else GLOBAL_MEAN
        return _partial_match(venue,
            {k: v.get(field, d) for k, v in self.venue_pp_stats.items()}, d)

    def _blookup(self, team, field, default=None):
        d = default if default is not None else GLOBAL_MEAN
        return _partial_match(team,
            {k: v.get(field, d) for k, v in self.bat_pp_stats.items()}, d)

    def _wlookup(self, team, field, default=None):
        d = default if default is not None else GLOBAL_MEAN
        return _partial_match(team,
            {k: v.get(field, d) for k, v in self.bowl_pp_stats.items()}, d)

    def _h2h(self, bat, bowl, field, default=None):
        d   = default if default is not None else GLOBAL_MEAN
        key = (_n(bat), _n(bowl))
        if key in self.h2h_pp_stats:
            return self.h2h_pp_stats[key].get(field, d)
        for (b1, b2), v in self.h2h_pp_stats.items():
            if (_n(bat) in b1 or b1 in _n(bat)) and (_n(bowl) in b2 or b2 in _n(bowl)):
                return v.get(field, d)
        return d

    def _vblookup(self, venue, team):
        qv, qt = _n(venue), _n(team)
        if (qv, qt) in self.venue_bat_pp:
            return self.venue_bat_pp[(qv, qt)]
        for (v, t), val in self.venue_bat_pp.items():
            if (qv in v or v in qv) and t == qt:
                return val
        for (v, t), val in self.venue_bat_pp.items():
            if (qv in v or v in qv) and (qt in t or t in qt):
                return val
        return GLOBAL_MEAN

    # =========================================================================
    # FIT
    # =========================================================================
    def fit(self, X: pd.DataFrame, y: pd.Series):

        # ── 1. Load and aggregate powerplay data ──────────────────────────
        try:
            deliveries = pd.read_csv(DELIVERIES_PATH, low_memory=False)
            deliveries.columns = [c.strip().lower() for c in deliveries.columns]
            print(f"[MyModel] Deliveries loaded: {deliveries.shape}")

            try:
                matches = pd.read_csv(MATCHES_PATH, low_memory=False)
                matches.columns = [c.strip().lower() for c in matches.columns]
                print(f"[MyModel] Matches loaded: {matches.shape}")
                deliveries = deliveries.merge(
                    matches[['matchid', 'venue', 'toss_winner',
                             'toss_decision', 'season']],
                    on='matchid', how='left'
                )
                print(f"[MyModel] Merged: {deliveries.shape}")
            except Exception as e:
                print(f"[MyModel] Matches merge skipped: {e}")

            pp_df, pp_y = self._aggregate_powerplay(deliveries)
            print(f"[MyModel] Powerplay innings : {len(pp_df)} rows")
            print(f"[MyModel] Powerplay avg runs: {pp_y.mean():.1f}")

        except Exception as e:
            print(f"[MyModel] WARNING - CSV failed: {e}")
            pp_df = X.copy()
            pp_y  = y.copy()

        # ── 2. Build lookup tables ────────────────────────────────────────
        full = pp_df.copy()
        full['pp_runs'] = pp_y.values
        self._build_pp_lookups(full)

        # ── 3. Engineer features ──────────────────────────────────────────
        feat_df, self.label_encoders = self._engineer(pp_df, fit=True)
        Xm = self.imputer.fit_transform(feat_df[FEATURE_COLS].values)
        ym = pp_y.values.astype(float)

        if len(ym) < 10:
            raise ValueError(f"Only {len(ym)} training rows — check CSV path.")

        # ── 4. Sample weights — recent seasons 3x ─────────────────────────
        if 'year' in feat_df.columns:
            max_yr = int(feat_df['year'].max())
            raw_w  = feat_df['year'].apply(
                lambda yr: 3.0 if yr >= max_yr - 1 else
                           2.0 if yr >= max_yr - 3 else 1.0
            ).values
        else:
            raw_w = np.ones(len(ym))

        # ── 5. Train all models ───────────────────────────────────────────
        self.m1.fit(Xm, ym, sample_weight=raw_w)
        self.m2.fit(Xm, ym, sample_weight=raw_w)
        self.m3.fit(Xm, ym)

        # ── 6. Cross-validated blend (prevents XGBoost overfitting) ───────
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        try:
            cv1 = cross_val_predict(self.m1, Xm, ym, cv=kf)
            cv2 = cross_val_predict(self.m2, Xm, ym, cv=kf)
            cv3 = cross_val_predict(self.m3, Xm, ym, cv=kf)

            stack = np.column_stack([cv1, cv2, cv3])
            w, _, _, _ = np.linalg.lstsq(stack, ym, rcond=None)
            w = np.clip(w, 0.05, 0.70)   # floor 5%, cap 70% — prevents dominance
            w = w / w.sum()
            self.blend_w = w
            print(f"[MyModel] CV blend: XGB={w[0]:.2f}  LGB={w[1]:.2f}  Ridge={w[2]:.2f}")
        except Exception:
            # Fallback to fixed weights if CV fails
            self.blend_w = np.array([0.35, 0.30, 0.35])
            print(f"[MyModel] Using fixed blend: {self.blend_w}")

        self.trained = True
        return self

    # =========================================================================
    # PREDICT
    # =========================================================================
    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        feat_df, _ = self._engineer(test_df, fit=False)

        for col in FEATURE_COLS:
            if col not in feat_df.columns:
                feat_df[col] = 0.0

        Xt = self.imputer.transform(feat_df[FEATURE_COLS].values)

        if self.trained:
            p1 = self.m1.predict(Xt)
            p2 = self.m2.predict(Xt)
            p3 = self.m3.predict(Xt)
            model_pred = (self.blend_w[0]*p1 +
                          self.blend_w[1]*p2 +
                          self.blend_w[2]*p3)
        else:
            model_pred = feat_df['expected_pp_score'].fillna(GLOBAL_MEAN).values

        # ── Final prediction = 60% model + 40% lookup expected_score ─────
        # This anchors predictions to historical averages even for
        # unseen venue/team combinations
        lookup_pred = feat_df['expected_pp_score'].fillna(GLOBAL_MEAN).values
        preds = 0.60 * model_pred + 0.40 * lookup_pred

        preds = np.clip(preds, 20, 90).astype(int)

        return pd.DataFrame([
            {'id': row['id'], 'predicted_score': int(preds[i])}
            for i, (_, row) in enumerate(test_df.iterrows())
        ])

    # =========================================================================
    # AGGREGATE POWERPLAY (overs 0-5)
    # =========================================================================
    def _aggregate_powerplay(self, df: pd.DataFrame):
        df = df.copy()

        # Detect over column
        if 'over' in df.columns:
            df['_over_num'] = pd.to_numeric(df['over'], errors='coerce').fillna(99)
        elif 'over_ball' in df.columns:
            df['_over_num'] = (df['over_ball'].astype(str)
                               .str.split('.').str[0])
            df['_over_num'] = pd.to_numeric(df['_over_num'], errors='coerce').fillna(99)
        else:
            df['_over_num'] = 0

        # Filter to powerplay (overs 0-5)
        pp = df[df['_over_num'] <= 5].copy()
        print(f"[MyModel] Powerplay balls: {len(pp):,} / {len(df):,} total")

        br = pd.to_numeric(pp.get('batsman_runs', 0), errors='coerce').fillna(0)
        ex = pd.to_numeric(pp.get('extras',        0), errors='coerce').fillna(0)
        pp['_runs'] = br + ex

        ing = 'inning' if 'inning' in pp.columns else 'innings'
        grp = ['matchid', ing, 'batting_team', 'bowling_team']
        for c in ['venue', 'toss_winner', 'toss_decision', 'season', 'date']:
            if c in pp.columns:
                grp.append(c)

        result = pp.groupby(grp, as_index=False).agg(
            pp_runs=('_runs', 'sum'),
            pp_balls=('_runs', 'count'),
        )

        # Keep innings with at least 30 balls in powerplay
        result = result[result['pp_balls'] >= 30].copy()
        result['pp_runs'] = result['pp_runs'].clip(20, 90)

        # Year
        if 'season' in result.columns:
            result['year'] = (result['season'].astype(str)
                              .str[:4].astype(float).fillna(2020).astype(int))
        elif 'date' in result.columns:
            result['year'] = pd.to_datetime(
                result['date'], errors='coerce').dt.year.fillna(2020).astype(int)
        else:
            result['year'] = 2020

        for c in ['venue', 'toss_winner', 'toss_decision']:
            if c not in result.columns:
                result[c] = 'unknown'

        if ing != 'innings':
            result = result.rename(columns={ing: 'innings'})

        result['id'] = range(1, len(result) + 1)
        y_out = result.pop('pp_runs')
        return result, y_out

    # =========================================================================
    # BUILD LOOKUP TABLES
    # =========================================================================
    def _build_pp_lookups(self, df: pd.DataFrame):
        df = df.copy()
        for c in ['venue', 'batting_team', 'bowling_team',
                  'toss_winner', 'toss_decision']:
            if c in df.columns:
                df[c] = df[c].apply(_n)

        max_yr = int(df['year'].max()) if 'year' in df.columns else 2025
        recent = df[df['year'] >= max_yr - 1] if 'year' in df.columns else df

        # Venue
        if 'venue' in df.columns:
            for v, g in df.groupby('venue'):
                i1 = g[g['innings'].astype(str) == '1']['pp_runs'] if 'innings' in g.columns else g['pp_runs']
                i2 = g[g['innings'].astype(str) == '2']['pp_runs'] if 'innings' in g.columns else pd.Series(dtype=float)
                self.venue_pp_stats[v] = {
                    'mean': g['pp_runs'].mean(),
                    'std' : g['pp_runs'].std(),
                    'inn1': i1.mean() if len(i1) > 0 else GLOBAL_MEAN,
                    'inn2': i2.mean() if len(i2) > 0 else GLOBAL_MEAN,
                }

        # Batting team
        if 'batting_team' in df.columns:
            for t, g in df.groupby('batting_team'):
                r = recent[recent['batting_team'] == t]
                self.bat_pp_stats[t] = {
                    'mean'  : g['pp_runs'].mean(),
                    'std'   : g['pp_runs'].std(),
                    'recent': r['pp_runs'].mean() if len(r) >= 3 else g['pp_runs'].mean(),
                }

        # Bowling team
        if 'bowling_team' in df.columns:
            for t, g in df.groupby('bowling_team'):
                r = recent[recent['bowling_team'] == t] if 'bowling_team' in recent.columns else g
                self.bowl_pp_stats[t] = {
                    'mean'  : g['pp_runs'].mean(),
                    'recent': r['pp_runs'].mean() if len(r) >= 3 else g['pp_runs'].mean(),
                }

        # Head to head
        if 'batting_team' in df.columns and 'bowling_team' in df.columns:
            for (bt, bw), g in df.groupby(['batting_team', 'bowling_team']):
                self.h2h_pp_stats[(bt, bw)] = {
                    'mean' : g['pp_runs'].mean(),
                    'count': len(g),
                }

        # Venue x team
        if 'venue' in df.columns and 'batting_team' in df.columns:
            for (v, t), g in df.groupby(['venue', 'batting_team']):
                self.venue_bat_pp[(v, t)] = g['pp_runs'].mean()

        # Season
        if 'year' in df.columns:
            for yr, g in df.groupby('year'):
                self.season_pp_stats[int(yr)] = g['pp_runs'].mean()

    # =========================================================================
    # FEATURE ENGINEERING
    # =========================================================================
    def _engineer(self, df: pd.DataFrame, fit=False):
        df = df.copy()
        df.columns = [c.strip().lower() for c in df.columns]

        for col in CAT_COLS:
            if col not in df.columns:
                df[col] = 'unknown'
            df[col] = df[col].apply(_n)

        # Label encode
        for col in CAT_COLS:
            if fit:
                le = LabelEncoder()
                le.fit(df[col].unique().tolist() + ['unknown'])
                self.label_encoders[col] = le
            le = self.label_encoders.get(col)
            df[col + '_enc'] = df[col].apply(
                lambda x: le.transform([x])[0] if le and x in le.classes_ else -1
            )

        # Venue
        df['venue_pp_mean']      = df['venue'].apply(lambda v: self._vlookup(v, 'mean'))
        df['venue_pp_std']       = df['venue'].apply(lambda v: self._vlookup(v, 'std', 8.0))
        df['venue_pp_inn1_mean'] = df['venue'].apply(lambda v: self._vlookup(v, 'inn1'))
        df['venue_pp_inn2_mean'] = df['venue'].apply(lambda v: self._vlookup(v, 'inn2'))

        # Batting team
        df['bat_pp_mean']   = df['batting_team'].apply(lambda t: self._blookup(t, 'mean'))
        df['bat_pp_std']    = df['batting_team'].apply(lambda t: self._blookup(t, 'std', 8.0))
        df['bat_pp_recent'] = df['batting_team'].apply(lambda t: self._blookup(t, 'recent'))

        # Bowling team
        df['bowl_pp_mean']   = df['bowling_team'].apply(lambda t: self._wlookup(t, 'mean'))
        df['bowl_pp_recent'] = df['bowling_team'].apply(lambda t: self._wlookup(t, 'recent'))

        # Head to head
        df['h2h_pp_mean']  = df.apply(lambda r: self._h2h(r['batting_team'], r['bowling_team'], 'mean'), axis=1)
        df['h2h_pp_count'] = df.apply(lambda r: self._h2h(r['batting_team'], r['bowling_team'], 'count', 0), axis=1)

        # Toss
        df['toss_bat_adv']   = ((df['toss_winner'] == df['batting_team']) & (df['toss_decision'] == 'bat')).astype(int)
        df['toss_field_adv'] = ((df['toss_winner'] == df['bowling_team']) & (df['toss_decision'] == 'field')).astype(int)

        # Inning
        ic = 'innings' if 'innings' in df.columns else 'inning'
        df['is_inning2'] = (df[ic].astype(str) == '2').astype(int) if ic in df.columns else 0

        # Use inning-specific venue mean
        df['venue_pp_mean'] = df.apply(
            lambda r: r['venue_pp_inn2_mean'] if r['is_inning2'] == 1
                      else r['venue_pp_inn1_mean'], axis=1
        )

        # Year
        if 'year' in df.columns:
            df['year'] = pd.to_numeric(df['year'], errors='coerce').fillna(2024)
        elif 'season' in df.columns:
            df['year'] = df['season'].astype(str).str[:4].astype(float).fillna(2024)
        elif 'date' in df.columns:
            df['year'] = pd.to_datetime(df['date'], errors='coerce').dt.year.fillna(2024)
        else:
            df['year'] = 2024

        df['season_pp_mean'] = df['year'].apply(
            lambda y: self.season_pp_stats.get(int(y), GLOBAL_MEAN))

        # Venue x team
        df['venue_bat_pp_mean'] = df.apply(
            lambda r: self._vblookup(r['venue'], r['batting_team']), axis=1)

        # Composite expected score (pure lookup blend — no ML)
        df['expected_pp_score'] = (
            df['venue_pp_mean']    * 0.20 +
            df['bat_pp_mean']      * 0.20 +
            df['bat_pp_recent']    * 0.15 +
            df['bowl_pp_mean']     * 0.10 +
            df['bowl_pp_recent']   * 0.10 +
            df['h2h_pp_mean']      * 0.15 +
            df['venue_bat_pp_mean']* 0.10
        )

        return df, self.label_encoders
