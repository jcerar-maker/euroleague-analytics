#!/usr/bin/env python3
"""
Sistema de predicción de la EuroLeague (multicapa)
==================================================

Capas del modelo
  1. Elo con margen de victoria, ventaja de campo y regresión a la media entre
     temporadas (hiperparámetros afinados por log-loss).
  2. Ratings ofensivos/defensivos por regresión ridge ponderada con decaimiento
     temporal (tipo Massey/RAPM a nivel equipo), reajustados cada jornada.
  3. Feature engineering: forma reciente, descanso, carga de partidos,
     puntos anotados/recibidos, % de victorias de la temporada...
  4. Gradient boosting (clasificador de victoria + regresor de margen).
  4b. (Opcional, con boxscores) Ratings por factores: eficiencia de tiro (eFG%),
     pérdidas, rebote ofensivo, tiros libres y ritmo, con ridge + decaimiento.
     Menos ruidosos que los puntos (que dependen mucho de la suerte en el tiro).
  5. Stacking: regresión logística sobre los logits de los modelos base.
  6. Validación walk-forward (sin fuga de datos del futuro).
  7. Simulación Monte Carlo del resto de la temporada regular
     (probabilidades de Top 6, play-in Top 10, 1.º puesto, etc.).

Formato del CSV de entrada (columnas):
  date, home, away, home_pts, away_pts
Los partidos futuros se dejan con home_pts/away_pts vacíos.

Uso
  python euroleague_model.py demo                  # datos sintéticos de prueba
  python euroleague_model.py run --data games.csv  # con tus datos reales
  python euroleague_model.py backtest --data games.csv   # ¿está calibrada la simulación?
Si existe boxscores.csv (download_boxscores.py) se usa automáticamente; --no-box lo ignora.
"""
import argparse
import copy
import os
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Configuración
# --------------------------------------------------------------------------
CFG = dict(
    elo_init=1500.0,
    elo_carry=0.75,            # fracción del Elo que se conserva entre temporadas
    elo_grid_k=(6, 8, 12, 16, 20, 28, 36),
    elo_grid_hca=(40, 70, 100, 130, 160, 200),
    elo_grid_carry=(0.6, 0.75, 0.9),
    ridge_grid_hl=(30, 60, 90, 120, 180, 240, 480),
    ridge_grid_lam=(0.3, 1, 3, 10, 30),
    fridge_grid_hl=(90, 240, 600),
    fridge_grid_lam=(3, 10, 30, 100),
    ridge_half_life=120,       # días
    ridge_lambda=10.0,
    ridge_min_games=80,
    min_train=400,             # partidos mínimos antes de empezar walk-forward
    block=60,                  # tamaño del bloque de test en walk-forward
    n_sims=20000,
    team_shock_sd=1.5,         # incertidumbre de fuerza de equipo por simulación (pts)
    direct_playoff=6,          # Top 6 directo a playoffs
    playin=10,                 # 7-10 play-in
    seed=42,
)


def season_of(ts):
    return ts.year if ts.month >= 8 else ts.year - 1


# --------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------
def load_games(path, box=None):
    df = prepare(pd.read_csv(path, parse_dates=["date"]))
    if box:
        df = attach_boxscores(df, box)
    return df


def prepare(df):
    df = df.sort_values("date", kind="stable").reset_index(drop=True)
    df["played"] = df.home_pts.notna() & df.away_pts.notna()
    if df.played.any():  # partidos sin resultado de fechas pasadas = cancelados (p.ej. COVID)
        last = df.loc[df.played, "date"].max()
        stale = (~df.played) & (df.date < last - pd.Timedelta(days=7))
        if stale.any():
            print(f"[Datos] Descarto {int(stale.sum())} partidos pasados sin resultado (cancelados).")
        df = df[~stale].reset_index(drop=True)
    if "season" not in df.columns:
        df["season"] = df.date.map(season_of)
    return df


def generate_demo(seed=7, seasons=(2023, 2024, 2025), hidden_frac=0.4):
    """Datos sintéticos (fuerzas aleatorias, NO reflejan equipos reales)."""
    rng = np.random.default_rng(seed)
    teams = ["Real Madrid", "FC Barcelona", "Olympiacos", "Panathinaikos",
             "Fenerbahce", "Anadolu Efes", "Maccabi Tel Aviv", "Monaco",
             "Baskonia", "Partizan", "Crvena Zvezda", "Virtus Bologna",
             "Olimpia Milano", "Bayern Munich", "ASVEL", "Zalgiris",
             "Valencia Basket", "Dubai Basketball", "Hapoel Tel Aviv",
             "Paris Basketball"]
    T = len(teams)
    off = rng.normal(0, 3.5, T)
    dfn = rng.normal(0, 3.5, T)
    rows = []
    for s in seasons:
        off = 0.7 * off + rng.normal(0, 2.5, T)
        dfn = 0.7 * dfn + rng.normal(0, 2.5, T)
        order = list(range(T))
        rounds = []
        for _ in range(T - 1):  # método del círculo
            half = T // 2
            rounds.append([(order[i], order[T - 1 - i]) for i in range(half)])
            order = [order[0]] + [order[-1]] + order[1:-1]
        rounds += [[(b, a) for a, b in r] for r in rounds]
        start = pd.Timestamp(f"{s}-10-03")
        for r, pairs in enumerate(rounds):
            for (h, a) in pairs:
                d = start + pd.Timedelta(days=7 * r + int(rng.integers(0, 3)))
                mu = 82.0
                hp = mu + 1.75 + off[h] - dfn[a] + rng.normal(0, 8.5)
                ap = mu - 1.75 + off[a] - dfn[h] + rng.normal(0, 8.5)
                rows.append((d, teams[h], teams[a], round(hp), round(ap)))
    df = pd.DataFrame(rows, columns=["date", "home", "away", "home_pts", "away_pts"])
    df = df.sort_values("date").reset_index(drop=True)
    cut = df.index[-int(38 * 10 * hidden_frac)]
    df.loc[cut:, ["home_pts", "away_pts"]] = np.nan  # futuros
    return prepare(df)


DEMO_TEAMS = ["Real Madrid", "FC Barcelona", "Olympiacos", "Panathinaikos",
              "Fenerbahce", "Anadolu Efes", "Maccabi Tel Aviv", "Monaco",
              "Baskonia", "Partizan", "Crvena Zvezda", "Virtus Bologna",
              "Olimpia Milano", "Bayern Munich", "ASVEL", "Zalgiris",
              "Valencia Basket", "Dubai Basketball", "Hapoel Tel Aviv",
              "Paris Basketball"]


def generate_demo_box(seed=7, seasons=(2020, 2021, 2022, 2023, 2024, 2025), hidden_frac=0.4):
    """Datos sintéticos con boxscore (los puntos salen de simular tiros, rebotes...)."""
    rng = np.random.default_rng(seed)
    T = len(DEMO_TEAMS)
    sds = dict(q_off=.025, q_def=.025, tv_off=.012, tv_def=.012,
               or_off=.03, or_def=.03, fr_off=.04, fr_def=.04, pace=2.5)
    A = {k: rng.normal(0, sd, T) for k, sd in sds.items()}
    rows, box = [], []
    for s in seasons:
        for k, sd in sds.items():
            A[k] = 0.75 * A[k] + rng.normal(0, sd * 0.66, T)
        order = list(range(T))
        rounds = []
        for _ in range(T - 1):
            half = T // 2
            rounds.append([(order[i], order[T - 1 - i]) for i in range(half)])
            order = [order[0]] + [order[-1]] + order[1:-1]
        rounds += [[(b, a) for a, b in r] for r in rounds]
        start, gid = pd.Timestamp(f"{s}-10-03"), 0
        for r, pairs in enumerate(rounds):
            for (h, a) in pairs:
                gid += 1
                d = start + pd.Timedelta(days=7 * r + int(rng.integers(0, 3)))
                poss = max(60.0, rng.normal(72 + (A["pace"][h] + A["pace"][a]) / 2, 2.5))
                st = {}
                for t, o, home in ((h, a, 1), (a, h, 0)):
                    dq = A["q_off"][t] - A["q_def"][o] + (0.006 if home else -0.006)
                    tov = rng.binomial(int(poss), np.clip(0.155 + A["tv_off"][t] + A["tv_def"][o], .05, .3))
                    fga = int(round((poss - tov) * 0.9))
                    fga3 = rng.binomial(fga, 0.38)
                    fga2 = fga - fga3
                    fgm3 = rng.binomial(fga3, np.clip(0.355 + 0.8 * dq, .2, .5))
                    fgm2 = rng.binomial(fga2, np.clip(0.515 + dq, .35, .7))
                    fta = int(round(fga * np.clip(0.27 + A["fr_off"][t] + A["fr_def"][o], .1, .5)))
                    ftm = rng.binomial(fta, .76)
                    miss = fga - fgm2 - fgm3
                    oreb = rng.binomial(miss, np.clip(0.29 + A["or_off"][t] - A["or_def"][o], .1, .5))
                    st[home] = dict(fgm2=fgm2, fga2=fga2, fgm3=fgm3, fga3=fga3, ftm=ftm, fta=fta,
                                    oreb=oreb, tov=tov, miss=miss)
                for home, other in ((1, 0), (0, 1)):
                    x, y = st[home], st[other]
                    x["dreb"] = y["miss"] - y["oreb"]
                    x["pts"] = 2 * x["fgm2"] + 3 * x["fgm3"] + x["ftm"]
                if st[1]["pts"] == st[0]["pts"]:
                    st[1]["pts"] += 1; st[1]["ftm"] += 1; st[1]["fta"] += 1
                for home in (1, 0):
                    x = st[home]
                    x["ast"] = rng.binomial(x["fgm2"] + x["fgm3"], .55)
                    x["stl"], x["blk"], x["pf"] = rng.poisson(7), rng.poisson(3), rng.poisson(19)
                rows.append((d, DEMO_TEAMS[h], DEMO_TEAMS[a], st[1]["pts"], st[0]["pts"], gid))
                b = {"season": s, "game": gid}
                b.update({f"h_{f}": st[1][f] for f in BOX_FIELDS})
                b.update({f"a_{f}": st[0][f] for f in BOX_FIELDS})
                box.append(b)
    df = pd.DataFrame(rows, columns=["date", "home", "away", "home_pts", "away_pts", "game"])
    df = df.sort_values("date", kind="stable").reset_index(drop=True)
    df["season"] = df.date.map(season_of)
    n_hide = int(38 * 10 * hidden_frac)
    hid = df.iloc[-n_hide:]
    hidden = set(zip(hid.season, hid.game))
    df.loc[df.index[-n_hide:], ["home_pts", "away_pts"]] = np.nan
    bx = pd.DataFrame(box)
    bx = bx[[(a, b) not in hidden for a, b in zip(bx.season, bx.game)]]
    return prepare(df), bx.reset_index(drop=True)


# --------------------------------------------------------------------------
# Capa 1: Elo
# --------------------------------------------------------------------------
def run_elo(df, k, hca, carry=CFG["elo_carry"], init=CFG["elo_init"]):
    elo, out_h, out_a = {}, [], []
    cur_season = None
    for r in df.itertuples(index=False):
        if cur_season is not None and r.season != cur_season:
            for t in elo:
                elo[t] = carry * elo[t] + (1 - carry) * init
        cur_season = r.season
        eh, ea = elo.get(r.home, init), elo.get(r.away, init)
        out_h.append(eh)
        out_a.append(ea)
        if r.played:
            exp_h = 1 / (1 + 10 ** (-(eh - ea + hca) / 400))
            margin = r.home_pts - r.away_pts
            win = 1.0 if margin > 0 else 0.0
            diff_w = (eh - ea + hca) if win else -(eh - ea + hca)
            mult = np.log(abs(margin) + 1) * 2.2 / (0.001 * diff_w + 2.2)
            delta = k * mult * (win - exp_h)
            elo[r.home], elo[r.away] = eh + delta, ea - delta
    return np.array(out_h), np.array(out_a)


def tune_elo(df, upto):
    """Busca K, ventaja de campo y arrastre entre temporadas.
    Solo evalúa los partidos [150, upto) para no ver el tramo de test."""
    played = df.played.values
    y = (df.home_pts > df.away_pts).values[played].astype(int)
    skip, best, best_ll = 150, None, 9.0
    for k in CFG["elo_grid_k"]:
        for hca in CFG["elo_grid_hca"]:
            for carry in CFG["elo_grid_carry"]:
                eh, ea = run_elo(df, k, hca, carry)
                p = 1 / (1 + 10 ** (-(eh - ea + hca) / 400))
                p = np.clip(p[played], 1e-4, 1 - 1e-4)
                ll = log_loss(y[skip:upto], p[skip:upto])
                if ll < best_ll:
                    best, best_ll = dict(k=k, hca=hca, carry=carry), ll
    return best, best_ll


# --------------------------------------------------------------------------
# Capa 2: ratings ofensivo/defensivo ridge con decaimiento temporal
# --------------------------------------------------------------------------
class RidgeRatings:
    """pts_equipo ~ mu + hca*(local) + ataque_equipo - defensa_rival"""

    def __init__(self, df, teams, hl=None, lam=None):
        self.T = len(teams)
        self.hl = hl or CFG["ridge_half_life"]
        self.lam = lam or CFG["ridge_lambda"]
        self.ix = {t: i for i, t in enumerate(teams)}
        p = df[df.played]
        n = len(p)
        T = self.T
        X = np.zeros((2 * n, 2 + 2 * T))
        y = np.zeros(2 * n)
        d = np.zeros(2 * n)
        for j, r in enumerate(p.itertuples(index=False)):
            h, a = self.ix[r.home], self.ix[r.away]
            X[2 * j, 0] = 1; X[2 * j, 1] = 1
            X[2 * j, 2 + h] = 1; X[2 * j, 2 + T + a] = 1
            X[2 * j + 1, 0] = 1; X[2 * j + 1, 1] = -1
            X[2 * j + 1, 2 + a] = 1; X[2 * j + 1, 2 + T + h] = 1
            y[2 * j], y[2 * j + 1] = r.home_pts, r.away_pts
            d[2 * j] = d[2 * j + 1] = r.date.value / 8.64e13
        self.X, self.y, self.d = X, y, d
        self.cache = {}

    def with_params(self, hl, lam):
        new = copy.copy(self)
        new.hl, new.lam, new.cache = hl, lam, {}
        return new

    def beta(self, date):
        key = date.value
        if key in self.cache:
            return self.cache[key]
        day = date.value / 8.64e13
        m = self.d < day
        if m.sum() < 2 * CFG["ridge_min_games"]:
            self.cache[key] = None
            return None
        w = 0.5 ** ((day - self.d[m]) / self.hl)
        X, y = self.X[m], self.y[m]
        XtW = X.T * w
        pen = np.diag([0, 0] + [self.lam] * (2 * self.T))
        b = np.linalg.solve(XtW @ X + pen, XtW @ y)
        self.cache[key] = b
        return b

    def predict(self, date, home, away):
        b = self.beta(date)
        if b is None or home not in self.ix or away not in self.ix:
            return np.nan, np.nan
        T, h, a = self.T, self.ix[home], self.ix[away]
        hp = b[0] + b[1] + b[2 + h] + b[2 + T + a]
        ap = b[0] - b[1] + b[2 + a] + b[2 + T + h]
        return hp, ap


def tune_ridge(df, base, upto):
    """Elige vida media y lambda minimizando el error de margen en [0, upto)."""
    p = df[df.played].reset_index(drop=True).iloc[:upto]
    best, best_rmse = None, 1e9
    for hl in CFG["ridge_grid_hl"]:
        for lam in CFG["ridge_grid_lam"]:
            r = base.with_params(hl, lam)
            errs = []
            for row in p.itertuples(index=False):
                hp, ap = r.predict(row.date, row.home, row.away)
                if not np.isnan(hp):
                    errs.append((row.home_pts - row.away_pts) - (hp - ap))
            rmse = float(np.sqrt(np.mean(np.square(errs))))
            if rmse < best_rmse:
                best, best_rmse = (hl, lam), rmse
    return best[0], best[1], best_rmse


# --------------------------------------------------------------------------
# Capa 2b: ratings por factores (estadísticas de boxscore)
# --------------------------------------------------------------------------
BOX_FIELDS = ["pts", "fgm2", "fga2", "fgm3", "fga3", "ftm", "fta", "oreb", "dreb",
              "ast", "stl", "tov", "blk", "pf"]
BOX_COLS = [f"{s}_{f}" for s in ("h", "a") for f in BOX_FIELDS]
FACT = ["pace", "efg", "tov", "orb", "ftr", "ortg"]
BOX_FEATS = ["eff_margin", "eff_margin_d", "eff_total", "pace_pred", "efg_h", "efg_a",
             "tov_h", "tov_a", "orb_h", "orb_a", "ftr_h", "ftr_a", "ortg_h", "ortg_a"]


def team_game_factors(g):
    """Factores por partido (local, visitante): ritmo, eFG%, %pérdidas, %rebote ofensivo,
    tasa de tiros libres y valoración ofensiva (puntos por 100 posesiones)."""
    x = {s: {f: g[f"{s}_{f}"].values.astype(float) for f in BOX_FIELDS} for s in ("h", "a")}

    def poss(t):
        return t["fga2"] + t["fga3"] - t["oreb"] + t["tov"] + 0.44 * t["fta"]

    ph, pa = poss(x["h"]), poss(x["a"])
    pace = (ph + pa) / 2
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for s, o, p in (("h", "a", ph), ("a", "h", pa)):
            m, y = x[s], x[o]
            fga = m["fga2"] + m["fga3"]
            out[s] = np.column_stack([
                pace,
                (m["fgm2"] + 1.5 * m["fgm3"]) / fga,
                m["tov"] / p,
                m["oreb"] / (m["oreb"] + y["dreb"]),
                m["fta"] / fga,
                100 * m["pts"] / p])
    return out["h"], out["a"]


class FactorRidge:
    """Cada factor ~ media + ventaja local + capacidad del equipo + del rival (ridge,
    decaimiento temporal). Los betas se recalculan por bloques de 3 días usando solo
    partidos anteriores al bloque (sin fuga)."""
    NEED = [f"{s}_{f}" for s in ("h", "a")
            for f in ("pts", "fgm2", "fga2", "fgm3", "fga3", "fta", "oreb", "dreb", "tov")]

    def __init__(self, df, teams):
        self.T = len(teams)
        self.ix = {t: i for i, t in enumerate(teams)}
        ok = df.played.values & df[self.NEED].notna().all(axis=1).values
        sub = df[ok]
        Yh, Ya = team_game_factors(sub)
        fin = np.isfinite(Yh).all(1) & np.isfinite(Ya).all(1)
        sub, Yh, Ya = sub[fin], Yh[fin], Ya[fin]
        T, n = self.T, len(sub)
        h = sub.home.map(self.ix).values.astype(int)
        a = sub.away.map(self.ix).values.astype(int)
        day = np.array([t.value for t in sub.date], dtype=float) / 8.64e13
        r = np.arange(n)
        X = np.zeros((2 * n, 2 + 2 * T))
        X[2 * r, 0] = 1; X[2 * r, 1] = 1
        X[2 * r, 2 + h] = 1; X[2 * r, 2 + T + a] = 1
        X[2 * r + 1, 0] = 1; X[2 * r + 1, 1] = -1
        X[2 * r + 1, 2 + a] = 1; X[2 * r + 1, 2 + T + h] = 1
        Y = np.empty((2 * n, len(FACT)))
        Y[0::2], Y[1::2] = Yh, Ya
        self.X, self.Y, self.d = X, Y, np.repeat(day, 2)
        self.games = list(zip(day, h, a, Yh, Ya))
        self.n_games = n
        self.cache, self.params, self.groups = {}, None, {}

    def with_params(self, params):
        new = copy.copy(self)          # comparte la caché de betas
        new.params, new.groups = params, {}
        for j, cfg in params.items():
            new.groups.setdefault(cfg, []).append(j)
        return new

    def beta(self, hl, lam, day):
        b = np.floor(day / 3.0) * 3.0
        key = (hl, lam, b)
        if key in self.cache:
            return self.cache[key]
        m = self.d < b
        if m.sum() < 2 * CFG["ridge_min_games"]:
            self.cache[key] = None
            return None
        w = 0.5 ** ((b - self.d[m]) / hl)
        X, Y = self.X[m], self.Y[m]
        XtW = X.T * w
        pen = np.diag([0.0, 0.0] + [lam] * (2 * self.T))
        beta = np.linalg.solve(XtW @ X + pen, XtW @ Y)
        self.cache[key] = beta
        return beta

    def predict_ix(self, day, h, a):
        T = self.T
        vh = np.full(len(FACT), np.nan)
        va = vh.copy()
        for (hl, lam), idx in self.groups.items():
            b = self.beta(hl, lam, day)
            if b is None:
                continue
            vh[idx] = (b[0] + b[1] + b[2 + h] + b[2 + T + a])[idx]
            va[idx] = (b[0] - b[1] + b[2 + a] + b[2 + T + h])[idx]
        return vh, va

    def predict(self, date, home, away):
        if home not in self.ix or away not in self.ix:
            return None, None
        return self.predict_ix(date.value / 8.64e13, self.ix[home], self.ix[away])


def tune_factor_ridge(fr, cut_day):
    """Para cada factor elige (vida media, lambda) minimizando el error cuadrático
    pre-partido en los partidos anteriores a cut_day. Devuelve (params, % varianza explicada)."""
    games = [g for g in fr.games if g[0] < cut_day]
    if len(games) < 100:
        return None
    F = len(FACT)
    allv = np.vstack([g[3] for g in games] + [g[4] for g in games])
    var = allv.var(axis=0)
    best = {j: (None, np.inf) for j in range(F)}
    for hl in CFG["fridge_grid_hl"]:
        for lam in CFG["fridge_grid_lam"]:
            grp = fr.with_params({j: (hl, lam) for j in range(F)})
            se, n = np.zeros(F), 0
            for day, h, a, yh, ya in games:
                vh, va = grp.predict_ix(day, h, a)
                if np.isnan(vh).any():
                    continue
                se += (vh - yh) ** 2 + (va - ya) ** 2
                n += 2
            if n == 0:
                continue
            mse = se / n
            for j in range(F):
                if mse[j] < best[j][1]:
                    best[j] = ((hl, lam), mse[j])
    if any(best[j][0] is None for j in range(F)):
        return None
    params = {j: best[j][0] for j in range(F)}
    skill = {j: 1 - best[j][1] / var[j] for j in range(F)}
    return params, skill


def fit_ortg_ols(fr, cut_day):
    """ORtg ≈ c0 + c1·eFG + c2·%pérdidas + c3·%reb.of. + c4·tasaTL (coeficientes de la liga)."""
    games = [g for g in fr.games if g[0] < cut_day]
    if len(games) < 100:
        return None
    Z = np.vstack([g[3] for g in games] + [g[4] for g in games])
    A = np.column_stack([np.ones(len(Z)), Z[:, 1:5]])
    return np.linalg.lstsq(A, Z[:, 5], rcond=None)[0]


def attach_boxscores(df, box):
    """Une boxscores (DataFrame o ruta CSV) por (season, game) y valida contra el marcador."""
    bx = pd.read_csv(box) if isinstance(box, str) else box.copy()
    if "game" not in df.columns:
        print("[Boxscore] games.csv no tiene la columna 'game': ejecuta de nuevo "
              "download_games.py. Sigo sin boxscores.")
        return df
    miss = [c for c in BOX_COLS if c not in bx.columns]
    if miss:
        print(f"[Boxscore] faltan columnas {miss[:4]}...; sigo sin boxscores.")
        return df
    bx = bx[["season", "game"] + BOX_COLS].drop_duplicates(["season", "game"])
    d = df.drop(columns=[c for c in BOX_COLS if c in df.columns]).merge(
        bx, on=["season", "game"], how="left")
    hc = [f"h_{f}" for f in BOX_FIELDS]
    ac = [f"a_{f}" for f in BOX_FIELDS]
    has = d.h_pts.notna() & d.played
    close = lambda x, y: (x - y).abs() <= 2
    ok = has & close(d.h_pts, d.home_pts) & close(d.a_pts, d.away_pts)
    sw = has & ~ok & close(d.h_pts, d.away_pts) & close(d.a_pts, d.home_pts)
    if sw.any():                       # local/visitante intercambiados en el boxscore
        hv, av = d.loc[sw, hc].values.copy(), d.loc[sw, ac].values.copy()
        d.loc[sw, hc], d.loc[sw, ac] = av, hv
    bad = has & ~ok & ~sw
    d.loc[bad, BOX_COLS] = np.nan
    n_has = int(has.sum())
    frac = (int(ok.sum()) + int(sw.sum())) / max(n_has, 1)
    print(f"[Boxscore] {n_has} partidos con estadísticas; {int(ok.sum()) + int(sw.sum())} "
          f"coinciden con el marcador oficial ({frac:.0%}), {int(sw.sum())} con local/visitante "
          f"intercambiados, {int(bad.sum())} descartados.")
    if n_has == 0 or frac < 0.9:
        print("[!] Los boxscores no cuadran con los marcadores (¿campos mal asignados?). "
              "Los ignoro.")
        return df
    return d


# --------------------------------------------------------------------------
# Capa 3: feature engineering
# --------------------------------------------------------------------------
FEATS = ["elo_h", "elo_a", "elo_diff", "elo_p", "r_hp", "r_ap", "r_margin",
         "r_total", "form5_h", "form5_a", "form10_diff", "rest_h", "rest_a",
         "rest_diff", "g7_h", "g7_a", "pf8_h", "pa8_h", "pf8_a", "pa8_a",
         "wpct_h", "wpct_a", "matchup_off", "matchup_def"]


def build_features(df, elo, ridge, fridge=None, coef=None):
    teams = sorted(set(df.home) | set(df.away))
    elo_hca = elo["hca"]
    eh, ea = run_elo(df, elo["k"], elo["hca"], elo["carry"])
    st = {t: dict(m=[], pf=[], pa=[], dates=[], w=0, g=0, season=None)
          for t in teams}
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        f = dict(elo_h=eh[i], elo_a=ea[i])
        f["elo_diff"] = eh[i] - ea[i]
        f["elo_p"] = 1 / (1 + 10 ** (-(f["elo_diff"] + elo_hca) / 400))
        hp, ap = ridge.predict(r.date, r.home, r.away)
        f.update(r_hp=hp, r_ap=ap, r_margin=hp - ap, r_total=hp + ap)
        if fridge is not None:
            vh, va = fridge.predict(r.date, r.home, r.away)
            if vh is not None and not np.isnan(vh).any():
                pace = 0.5 * (vh[0] + va[0])
                oh = coef[0] + coef[1:] @ vh[1:5]    # ORtg compuesto con factores
                oa = coef[0] + coef[1:] @ va[1:5]
                f.update(eff_margin=(oh - oa) * pace / 100, eff_total=(oh + oa) * pace / 100,
                         eff_margin_d=(vh[5] - va[5]) * pace / 100, pace_pred=pace,
                         efg_h=vh[1], efg_a=va[1], tov_h=vh[2], tov_a=va[2],
                         orb_h=vh[3], orb_a=va[3], ftr_h=vh[4], ftr_a=va[4],
                         ortg_h=vh[5], ortg_a=va[5])
        for side, t in (("h", r.home), ("a", r.away)):
            s = st[t]
            if s["season"] != r.season:
                s["w"] = s["g"] = 0
                s["season"] = r.season
            f[f"form5_{side}"] = np.mean(s["m"][-5:]) if s["m"] else np.nan
            f[f"rest_{side}"] = min((r.date - s["dates"][-1]).days, 14) if s["dates"] else 7
            f[f"g7_{side}"] = sum((r.date - d).days <= 7 for d in s["dates"][-4:])
            f[f"pf8_{side}"] = np.mean(s["pf"][-8:]) if s["pf"] else np.nan
            f[f"pa8_{side}"] = np.mean(s["pa"][-8:]) if s["pa"] else np.nan
            f[f"wpct_{side}"] = s["w"] / s["g"] if s["g"] else np.nan
            f[f"_m10_{side}"] = np.mean(s["m"][-10:]) if s["m"] else np.nan
        f["form10_diff"] = f.pop("_m10_h") - f.pop("_m10_a")
        f["rest_diff"] = f["rest_h"] - f["rest_a"]
        f["matchup_off"] = f["pf8_h"] - f["pa8_a"]   # ataque local vs defensa visitante
        f["matchup_def"] = f["pf8_a"] - f["pa8_h"]
        rows.append(f)
        # actualizar estado
        for t in (r.home, r.away):
            st[t]["dates"].append(r.date)
        if r.played:
            m = r.home_pts - r.away_pts
            for t, mm, pf, pa in ((r.home, m, r.home_pts, r.away_pts),
                                  (r.away, -m, r.away_pts, r.home_pts)):
                s = st[t]
                s["m"].append(mm); s["pf"].append(pf); s["pa"].append(pa)
                s["g"] += 1; s["w"] += int(mm > 0)
    cols = FEATS + (BOX_FEATS if fridge is not None else [])
    return pd.DataFrame(rows).reindex(columns=cols)


# --------------------------------------------------------------------------
# Capas 4-5: GBM + stacking
# --------------------------------------------------------------------------
def make_clf():
    return HistGradientBoostingClassifier(max_depth=2, learning_rate=0.03,
                                          max_iter=150, l2_regularization=5.0,
                                          min_samples_leaf=40, random_state=0)


def make_reg():
    return HistGradientBoostingRegressor(max_depth=2, learning_rate=0.03,
                                         max_iter=150, l2_regularization=5.0,
                                         min_samples_leaf=40, random_state=0)


def logit(p):
    p = np.clip(p, 0.02, 0.98)
    return np.log(p / (1 - p))


SIGMA0 = 11.0


def base_preds(Xtr, ytr_win, ytr_mar, Xte):
    clf, reg = make_clf().fit(Xtr, ytr_win), make_reg().fit(Xtr, ytr_mar)
    out = pd.DataFrame(index=Xte.index)
    out["p_elo"] = Xte.elo_p.values
    out["m_ridge"] = Xte.r_margin.fillna(0).values
    out["p_ridge"] = norm.cdf(out.m_ridge / SIGMA0)
    out["p_gbm"] = clf.predict_proba(Xte)[:, 1]
    out["m_gbm"] = reg.predict(Xte)
    out["p_gbm_reg"] = norm.cdf(out.m_gbm / SIGMA0)
    if "eff_margin" in Xte.columns and Xte.eff_margin.notna().any():
        out["m_eff"] = Xte.eff_margin.fillna(0).values
        out["p_eff"] = norm.cdf(out.m_eff / SIGMA0)
    return out


ALL_STACK = ["p_elo", "p_ridge", "p_eff", "p_gbm", "p_gbm_reg"]


def cols_of(b):
    return [c for c in ALL_STACK if c in b.columns]


def stack_X(b):
    return np.column_stack([logit(b[c].values) for c in cols_of(b)])


def walk_forward(X, y_win, y_mar):
    n, parts = len(X), []
    start = CFG["min_train"]
    for s in range(start, n, CFG["block"]):
        e = min(s + CFG["block"], n)
        parts.append(base_preds(X.iloc[:s], y_win[:s], y_mar[:s], X.iloc[s:e]))
    return pd.concat(parts)


def report(oof, y_win):
    y = y_win[oof.index]
    rows = []
    for c in cols_of(oof) + ["p_stack", "p_base"]:
        p = np.clip(oof[c].values, 1e-4, 1 - 1e-4)
        rows.append(dict(modelo=c, log_loss=log_loss(y, p),
                         brier=brier_score_loss(y, p),
                         accuracy=accuracy_score(y, p > 0.5)))
    return pd.DataFrame(rows).set_index("modelo").round(4)


# --------------------------------------------------------------------------
# Capa 7: simulación Monte Carlo
# --------------------------------------------------------------------------
def simulate(df, fut, sigma, cfg=CFG):
    rng = np.random.default_rng(cfg["seed"])
    season = fut.season.min()
    cur = df[(df.season == season) & df.played]
    teams = sorted(set(df[df.season == season].home) | set(df[df.season == season].away))
    ix = {t: i for i, t in enumerate(teams)}
    wins0 = np.zeros(len(teams))
    for r in cur.itertuples(index=False):
        wins0[ix[r.home if r.home_pts > r.away_pts else r.away]] += 1
    S, T = cfg["n_sims"], len(teams)
    wins = np.tile(wins0, (S, 1))
    shock = rng.normal(0, cfg["team_shock_sd"], (S, T))
    for r in fut.itertuples(index=False):
        h, a = ix[r.home], ix[r.away]
        mu = sigma * norm.ppf(np.clip(r.p_home, 0.01, 0.99)) + shock[:, h] - shock[:, a]
        margin = mu + rng.normal(0, sigma, S)
        hw = margin > 0
        wins[hw, h] += 1
        wins[~hw, a] += 1
    key = wins + rng.random((S, T)) * 0.5  # desempate aleatorio
    rank = (-key).argsort(1).argsort(1) + 1
    out = pd.DataFrame({
        "equipo": teams,
        "victorias_actuales": wins0.astype(int),
        "victorias_esperadas": wins.mean(0).round(2),
        "P_1er_puesto": (rank == 1).mean(0),
        "P_top6_directo": (rank <= cfg["direct_playoff"]).mean(0),
        "P_top10_playin": (rank <= cfg["playin"]).mean(0),
        "P_ultimo": (rank == T).mean(0),
        "rank_medio": rank.mean(0).round(2),
    }).sort_values("victorias_esperadas", ascending=False)
    pct = ["P_1er_puesto", "P_top6_directo", "P_top10_playin", "P_ultimo"]
    out[pct] = (out[pct] * 100).round(1)
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
PRED_COLS = ["date", "home", "away", "p_home", "margen_esperado", "total_esperado"]

# rejillas reducidas para el backtest (muchas ejecuciones seguidas)
QUICK = dict(elo_grid_k=(8, 16, 28), elo_grid_hca=(70, 100, 130),
             elo_grid_carry=(0.6, 0.75), ridge_grid_hl=(60, 120, 240),
             ridge_grid_lam=(1, 3, 10), fridge_grid_hl=(120, 360),
             fridge_grid_lam=(10, 50))


@contextmanager
def cfg_override(**kw):
    old = {k: CFG[k] for k in kw}
    CFG.update(kw)
    try:
        yield
    finally:
        CFG.update(old)


def run_model(df, verbose=True, quick=False):
    """Ajusta todas las capas con los partidos jugados y predice los pendientes."""
    say = print if verbose else (lambda *a, **k: None)
    with cfg_override(**(QUICK if quick else {})):
        played = df.played.values
        n_played = int(played.sum())
        # los hiperparámetros se afinan SOLO con el tramo anterior al test (sin fuga)
        test_start = max(CFG["min_train"] + (n_played - CFG["min_train"]) // 2, 250)

        elo, ll = tune_elo(df, test_start)
        say(f"[Elo] {elo} (log-loss afinación {ll:.4f})")
        teams = sorted(set(df.home) | set(df.away))
        ridge0 = RidgeRatings(df, teams)
        hl, lam, rmse = tune_ridge(df, ridge0, test_start)
        say(f"[Ridge] vida media={hl} días, lambda={lam} (RMSE margen {rmse:.2f} pts)")
        ridge = ridge0.with_params(hl, lam)

        # estadísticas de boxscore (opcional)
        fr = coef = None
        if "h_fga2" in df.columns and bool(df.h_fga2.notna().any()):
            pl = df[df.played]
            cut_day = pl.date.iloc[min(test_start, len(pl) - 1)].value / 8.64e13
            fr0 = FactorRidge(df, teams)
            tuned = tune_factor_ridge(fr0, cut_day)
            coef = fit_ortg_ols(fr0, cut_day) if tuned else None
            if tuned is None or coef is None:
                say("[Boxscore] datos insuficientes para los ratings por factores; se omiten.")
            else:
                params, skill = tuned
                fr = fr0.with_params(params)
                say(f"[Boxscore] {fr0.n_games} partidos con estadísticas. "
                    "Varianza de cada factor explicada por los ratings antes del partido:")
                say("   " + ", ".join(f"{FACT[j]}={skill[j]:.0%}" for j in range(len(FACT))))
                say("   (vida media, lambda):", {FACT[j]: params[j] for j in range(len(FACT))})

        X = build_features(df, elo, ridge, fr, coef)
        Xp, dp = X[played].reset_index(drop=True), df[played].reset_index(drop=True)
        y_win = (dp.home_pts > dp.away_pts).astype(int).values
        y_mar = (dp.home_pts - dp.away_pts).values.astype(float)

        say(f"[Datos] {len(dp)} partidos jugados, {(~played).sum()} por jugar")
        oof = walk_forward(Xp, y_win, y_mar)

        # stacking evaluado con corte temporal 50/50 sobre las predicciones OOF
        half = len(oof) // 2
        ytr = y_win[oof.index[:half]]
        meta_eval = LogisticRegression(C=1.0).fit(stack_X(oof.iloc[:half]), ytr)
        test = oof.iloc[half:].copy()
        test["p_stack"] = meta_eval.predict_proba(stack_X(test))[:, 1]
        test["p_base"] = ytr.mean()  # referencia: tasa de victoria local constante
        if verbose:
            print("\n[Validación walk-forward, 2.ª mitad de predicciones fuera de muestra]")
            print(report(test, y_win))

        meta = LogisticRegression(C=1.0).fit(stack_X(oof), y_win[oof.index])
        say("\n[Pesos del stacking sobre logits]",
            {c: round(float(v), 3) for c, v in zip(cols_of(oof), meta.coef_[0])},
            "intercepto", round(float(meta.intercept_[0]), 3))

        m_avg = 0.5 * oof.m_ridge + 0.5 * oof.m_gbm
        sigma = float(np.std(y_mar[oof.index] - m_avg))
        say(f"[Incertidumbre] sigma de margen ≈ {sigma:.2f} pts")

        fut_df = df[~played].reset_index(drop=True)
        if len(fut_df):
            Xf = X[~played].reset_index(drop=True)
            bp = base_preds(Xp, y_win, y_mar, Xf)
            fut_df["p_home"] = meta.predict_proba(stack_X(bp))[:, 1]
            fut_df["margen_esperado"] = (sigma * norm.ppf(np.clip(fut_df.p_home, .01, .99))).round(1)
            fut_df["total_esperado"] = Xf.r_total.round(1)
            fut_df["p_home"] = fut_df.p_home.round(3)
    return dict(fut=fut_df, sigma=sigma)


# --------------------------------------------------------------------------
# Salidas con boxscore: log por equipo, resumen y predicciones enriquecidas
# --------------------------------------------------------------------------
LOG_RAW = ["fgm2", "fga2", "fgm3", "fga3", "ftm", "fta", "oreb", "dreb",
           "ast", "stl", "tov", "blk", "pf"]
SUMM_AVG = ["pts", "pts_rival", "reb", "ast", "stl", "tov", "blk", "fg_pct", "t3_pct",
            "tl_pct", "efg", "tov_pct", "orb_pct", "ftr", "ortg", "drtg", "pace"]
SUMM_LAST = ["pts", "pts_rival", "efg", "tov_pct", "orb_pct", "ortg", "drtg"]
PRED_STATS = ["pts", "pts_rival", "efg", "tov_pct", "orb_pct", "ortg", "drtg", "pace",
              "ortg_u5", "drtg_u5"]

LEGEND = [
    ("fecha, temporada, equipo, rival, condicion", "Partido visto desde el equipo (Local/Visitante)"),
    ("resultado, pts, pts_rival", "G/P, puntos anotados y recibidos"),
    ("fgm2/fga2, fgm3/fga3, ftm/fta", "Tiros de 2, de 3 y libres: anotados / intentados"),
    ("oreb, dreb, reb", "Rebotes ofensivos, defensivos y totales"),
    ("ast, stl, tov, blk, pf", "Asistencias, robos, pérdidas, tapones y faltas cometidas"),
    ("rival_*", "Las mismas estadísticas del equipo rival en ese partido"),
    ("fg_pct, t2_pct, t3_pct, tl_pct", "% de tiro de campo, de 2, de 3 y de tiros libres"),
    ("efg", "eFG% = (T2 anotados + 1,5·T3 anotados) / tiros de campo intentados"),
    ("tov_pct", "% de pérdidas por posesión"),
    ("orb_pct", "% de rebotes ofensivos capturados (sobre los disponibles)"),
    ("ftr", "Tiros libres intentados por cada 100 tiros de campo"),
    ("ortg / drtg", "Puntos anotados / recibidos por 100 posesiones"),
    ("pace", "Posesiones por partido (estimadas)"),
    ("..._u5", "Media de los últimos 5 partidos"),
    ("loc_* / vis_*", "Estadísticas medias de la temporada del equipo local / visitante"),
]


def team_game_log(df):
    """Una fila por equipo y partido jugado, con su boxscore, el del rival y métricas derivadas."""
    sub = df[df.played & df[FactorRidge.NEED].notna().all(axis=1)].copy()
    Yh, Ya = team_game_factors(sub)
    parts = []
    for side, opp, own, rv, cond in (("h", "a", Yh, Ya, "Local"), ("a", "h", Ya, Yh, "Visitante")):
        t = pd.DataFrame({
            "fecha": sub.date.dt.strftime("%Y-%m-%d").values,
            "temporada": sub.season.values,
            "equipo": sub["home" if side == "h" else "away"].values,
            "rival": sub["away" if side == "h" else "home"].values,
            "condicion": cond})
        pts, rpts = sub[f"{side}_pts"].values, sub[f"{opp}_pts"].values
        t["resultado"] = np.where(pts > rpts, "G", "P")
        t["pts"], t["pts_rival"] = pts, rpts
        for f in LOG_RAW:
            t[f] = sub[f"{side}_{f}"].values
        t["reb"] = t.oreb + t.dreb
        for f in LOG_RAW:
            t[f"rival_{f}"] = sub[f"{opp}_{f}"].values
        t["rival_reb"] = t.rival_oreb + t.rival_dreb
        pct = lambda n, d: np.round(100 * n / d.replace(0, np.nan), 1)
        t["fg_pct"] = pct(t.fgm2 + t.fgm3, t.fga2 + t.fga3)
        t["t2_pct"], t["t3_pct"] = pct(t.fgm2, t.fga2), pct(t.fgm3, t.fga3)
        t["tl_pct"] = pct(t.ftm, t.fta)
        t["efg"], t["tov_pct"], t["orb_pct"] = (np.round(100 * own[:, k], 1) for k in (1, 2, 3))
        t["ftr"] = np.round(100 * own[:, 4], 1)
        t["ortg"], t["drtg"], t["pace"] = np.round(own[:, 5], 1), np.round(rv[:, 5], 1), np.round(own[:, 0], 1)
        parts.append(t)
    log = pd.concat(parts).sort_values(["fecha", "equipo"], kind="stable").reset_index(drop=True)
    return log


def team_summary(log, season, last_n=5):
    """Media por partido de la temporada y de los últimos last_n partidos, por equipo."""
    rows = []
    for team, x in log[log.temporada == season].groupby("equipo"):
        x = x.sort_values("fecha")
        r = dict(equipo=team, partidos=len(x), G=int((x.resultado == "G").sum()),
                 P=int((x.resultado == "P").sum()))
        for c in SUMM_AVG:
            r[c] = x[c].mean()
        r["dif"] = r["pts"] - r["pts_rival"]
        r["net"] = r["ortg"] - r["drtg"]
        last = x.tail(last_n)
        for c in SUMM_LAST:
            r[f"{c}_u{last_n}"] = last[c].mean()
        rows.append(r)
    out = pd.DataFrame(rows).sort_values("net", ascending=False).reset_index(drop=True)
    num = out.columns.difference(["equipo", "partidos", "G", "P"])
    out[num] = out[num].round(1)
    return out


def attach_team_stats(pred, summ):
    """Añade a cada partido futuro las estadísticas medias de local y visitante."""
    cols = ["equipo"] + [c for c in PRED_STATS if c in summ.columns]
    for side, key in (("loc", "home"), ("vis", "away")):
        m = summ[cols].rename(columns={c: f"{side}_{c}" for c in cols if c != "equipo"})
        pred = pred.merge(m, left_on=key, right_on="equipo", how="left").drop(columns="equipo")
    return pred


def export_excel(path, sheets):
    try:
        import openpyxl
        from openpyxl.utils import get_column_letter
    except ImportError:
        print("\n[Excel] No se generó el .xlsx: instala openpyxl con  pip install openpyxl")
        return False
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        for name, d in sheets.items():
            d.to_excel(w, sheet_name=name, index=False)
            ws = w.sheets[name]
            ws.freeze_panes = "A2"
            for i, col in enumerate(d.columns, 1):
                width = max([len(str(col))] + [len(str(v)) for v in d[col].head(300)]) + 2
                ws.column_dimensions[get_column_letter(i)].width = min(width, 42)
    return True


def pipeline(df, out_prefix="euroleague"):
    res = run_model(df)
    fut_df, sigma = res["fut"], res["sigma"]
    if len(fut_df) == 0:
        print("No hay partidos futuros en el CSV.")
        return
    sim = simulate(df, fut_df, sigma)
    pred = fut_df[PRED_COLS].copy()
    pred["date"] = pred.date.dt.strftime("%Y-%m-%d")

    has_box = "h_fga2" in df.columns and bool(df.h_fga2.notna().any())
    log = summ = None
    if has_box:
        log = team_game_log(df)
        summ = team_summary(log, int(fut_df.season.min()))
        pred = attach_team_stats(pred, summ)

    enc = dict(index=False, encoding="utf-8-sig")  # utf-8-sig: Excel muestra bien los acentos
    pred.to_csv(f"{out_prefix}_predicciones.csv", **enc)
    sim.to_csv(f"{out_prefix}_simulacion.csv", **enc)
    sheets = {"Predicciones": pred, "Simulación": sim}
    if has_box:
        summ.to_csv(f"{out_prefix}_resumen_equipos.csv", **enc)
        log.to_csv(f"{out_prefix}_boxscores_equipos.csv", **enc)
        sheets.update({"Resumen equipos": summ, "Boxscores por partido": log,
                       "Leyenda": pd.DataFrame(LEGEND, columns=["columna", "significado"])})

    print("\n[Próximos partidos]")
    print(fut_df[PRED_COLS].head(10).to_string(index=False))
    if has_box:
        print(f"\n[Boxscore medio por equipo, temporada {int(fut_df.season.min())} "
              "(ordenado por rating neto; _u5 = últimos 5 partidos)]")
        show = ["equipo", "partidos", "G", "P", "pts", "pts_rival", "reb", "ast", "tov", "efg",
                "tov_pct", "orb_pct", "ortg", "drtg", "pace", "ortg_u5", "drtg_u5"]
        print(summ[show].to_string(index=False))
    print(f"\n[Simulación Monte Carlo: {CFG['n_sims']} temporadas]")
    print(sim.to_string(index=False))

    print("\nArchivos generados:")
    files = [f"{out_prefix}_predicciones.csv", f"{out_prefix}_simulacion.csv"]
    if has_box:
        files += [f"{out_prefix}_resumen_equipos.csv", f"{out_prefix}_boxscores_equipos.csv"]
    if export_excel(f"{out_prefix}_resultados.xlsx", sheets):
        files.append(f"{out_prefix}_resultados.xlsx  (todas las hojas en un solo Excel)")
    for f in files:
        print("  ", f)


# --------------------------------------------------------------------------
# Backtest de la simulación de temporada
# --------------------------------------------------------------------------
def season_cut_date(season_games, k):
    """Primera fecha en la que el equipo mediano lleva k partidos jugados."""
    counts = dict.fromkeys(set(season_games.home) | set(season_games.away), 0)
    for d, g in season_games.groupby("date", sort=True):
        for r in g.itertuples(index=False):
            counts[r.home] += 1
            counts[r.away] += 1
        if np.median(list(counts.values())) >= k:
            return d
    return None


def frac_top(values, k):
    """1 si el equipo acaba entre los k primeros; crédito fraccional si empata en el corte."""
    v = np.asarray(values, float)
    thr = np.sort(v)[::-1][k - 1]
    above, tied = (v > thr).sum(), (v == thr).sum()
    y = np.where(v > thr, 1.0, 0.0)
    y[v == thr] = (k - above) / tied
    return y


def _ll(p, y):
    p = np.clip(p, 0.005, 0.995)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def backtest(df, cuts=(9, 16), seasons=None, shock_grid=(0, 1.5, 2.5, 3.5, 5),
             quick=True, n_sims=5000, min_history=450, out="backtest_detalle.csv"):
    complete = {}
    for s, g in df.groupby("season"):
        T = len(set(g.home) | set(g.away))
        complete[s] = bool(g.played.all() and len(g) == T * (T - 1))
    targets = [s for s in sorted(complete) if complete[s]
               and (seasons is None or s in seasons)
               and df[(df.season < s) & df.played].shape[0] >= min_history]
    print(f"[Backtest] temporadas completas evaluadas: {targets}; cortes en jornada {list(cuts)}")
    print("          (se omiten las temporadas incompletas: COVID, equipos retirados...)")

    rows = []
    for S in targets:
        full = df[df.season == S]
        wins = pd.concat([full.loc[full.home_pts > full.away_pts, "home"],
                          full.loc[full.home_pts < full.away_pts, "away"]]).value_counts()
        T = len(set(full.home) | set(full.away))
        K1, K2 = int(round(0.3 * T)), int(round(0.5 * T))
        for k in cuts:
            cut = season_cut_date(full, k)
            sub = df[df.season <= S].copy()
            mask = (sub.season == S) & (sub.date > cut)
            sub.loc[mask, ["home_pts", "away_pts"]] = np.nan
            bc = [c for c in BOX_COLS if c in sub.columns]   # el boxscore del futuro también se oculta
            if bc:
                sub.loc[mask, bc] = np.nan
            sub = prepare(sub.drop(columns=["played", "season"]))
            res = run_model(sub, verbose=False, quick=quick)
            print(f"  temporada {S}, tras jornada ~{k}: {int(sub.played.sum())} partidos usados, "
                  f"{len(res['fut'])} simulados")
            for sd in shock_grid:
                cfg = dict(CFG, team_shock_sd=sd, n_sims=n_sims,
                           direct_playoff=K1, playin=K2)
                sim = simulate(sub, res["fut"], res["sigma"], cfg).set_index("equipo")
                w = wins.reindex(sim.index).fillna(0).values
                events = {"1.º": ("P_1er_puesto", frac_top(w, 1), 1),
                          f"top{K1}": ("P_top6_directo", frac_top(w, K1), K1),
                          f"top{K2}": ("P_top10_playin", frac_top(w, K2), K2),
                          "último": ("P_ultimo", frac_top(-w, 1), 1)}
                for ev, (col, y, kk) in events.items():
                    ev_name = {"1.º": "1.º", "último": "último"}.get(ev, "top30%" if kk == K1 else "top50%")
                    for team, p, yy in zip(sim.index, sim[col].values / 100, y):
                        rows.append((S, k, sd, ev_name, team, p, yy, kk / T if ev_name.startswith("top") else 1 / T))
    r = pd.DataFrame(rows, columns=["temporada", "jornada", "shock_sd", "evento", "equipo", "p", "y", "p_base"])
    r.to_csv(out, index=False)

    evs = ["1.º", "top30%", "top50%", "último"]
    tab = {}
    for sd, g in r.groupby("shock_sd"):
        tab[f"shock={sd}"] = {e: _ll(g[g.evento == e].p.values, g[g.evento == e].y.values) for e in evs}
    g0 = r[r.shock_sd == r.shock_sd.min()]
    tab["base (prob. fija)"] = {e: _ll(g0[g0.evento == e].p_base.values, g0[g0.evento == e].y.values) for e in evs}
    tab = pd.DataFrame(tab).T
    tab["media"] = tab.mean(axis=1)
    print("\n[Log-loss de la simulación por incertidumbre de equipo (menor = mejor)]")
    print(tab.round(4).to_string())
    best = min((c for c in tab.index if c.startswith("shock")), key=lambda c: tab.loc[c, "media"])
    best_sd = float(best.split("=")[1])
    print(f"\n=> Mejor incertidumbre de equipo (team_shock_sd): {best_sd}")

    b = r[r.shock_sd == best_sd]
    bins = [0, .05, .2, .4, .6, .8, .95, 1.0001]
    for e in ("top30%", "top50%"):
        g = b[b.evento == e].copy()
        g["tramo"] = pd.cut(g.p, bins, right=False)
        rel = g.groupby("tramo", observed=True).agg(n=("p", "size"), prob_media=("p", "mean"),
                                                    frecuencia_real=("y", "mean")).round(3)
        print(f"\n[Calibración, evento {e}, shock={best_sd}] (prob_media ≈ frecuencia_real = bien calibrado)")
        print(rel.to_string())

    print(f"\n[Por jornada de corte, shock={best_sd}] log-loss modelo / base")
    for k, g in b.groupby("jornada"):
        line = ", ".join(f"{e}: {_ll(g[g.evento == e].p.values, g[g.evento == e].y.values):.3f}"
                         f"/{_ll(g[g.evento == e].p_base.values, g[g.evento == e].y.values):.3f}"
                         for e in evs)
        print(f"  jornada {k}: {line}")
    print(f"\nDetalle guardado en {out}")
    return best_sd


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo")
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    b = sub.add_parser("backtest")
    b.add_argument("--data", required=True)
    b.add_argument("--cuts", type=int, nargs="+", default=[9, 16],
                   help="jornadas de corte (por defecto 9 y 16)")
    b.add_argument("--seasons", type=int, nargs="+", default=None)
    b.add_argument("--sims", type=int, default=5000)
    b.add_argument("--full", action="store_true", help="rejillas completas (mucho más lento)")
    for q in (r, b):
        q.add_argument("--box", default="boxscores.csv",
                       help="CSV de boxscores (por defecto boxscores.csv si existe)")
        q.add_argument("--no-box", action="store_true", help="ignorar los boxscores")
    args = ap.parse_args()
    if args.cmd == "demo":
        df, bx = generate_demo_box()
        df.to_csv("demo_games.csv", index=False)
        bx.to_csv("demo_boxscores.csv", index=False)
        pipeline(attach_boxscores(df, bx), "demo")
        return
    box = None if args.no_box or not os.path.exists(args.box) else args.box
    if box is None and not args.no_box:
        print(f"[Boxscore] no encuentro {args.box}; el modelo usa solo marcadores.")
    df = load_games(args.data, box)
    if args.cmd == "run":
        pipeline(df)
    else:
        backtest(df, cuts=tuple(args.cuts), seasons=args.seasons,
                 n_sims=args.sims, quick=not args.full)


if __name__ == "__main__":
    main()
