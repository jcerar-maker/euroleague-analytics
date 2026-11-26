#!/usr/bin/env python3
"""
Impacto de cada jugador en su equipo (estilo RAPM, a partir de boxscores).

Idea: en cada partido y para cada equipo se mira su rating ofensivo (puntos por
100 posesiones) y se explica con la fracción del partido que jugó cada jugador
propio (ataque) y cada rival (defensa). Una regresión ridge, con varias temporadas
y más peso a lo reciente, reparte el mérito entre los jugadores. Como los jugadores
cambian de equipo y de compañeros, el modelo puede separar el efecto de cada uno.

Lee boxscore_cache/ (no llama a la API) y escribe:
  - impacto_<temporada>.csv
  - la hoja "Impacto <temporada>" en euroleague_resultados.xlsx (se añade o se
    reemplaza sin tocar las demás hojas; cierra el Excel antes de ejecutar).

Uso:
  python player_impact.py
  python player_impact.py --season 2026 --years 3 --half-life 1.0
  python player_impact.py --no-excel

Nota: si luego ejecutas `euroleague_model.py run`, el Excel se regenera y las hojas
de jugadores desaparecen; vuelve a ejecutar player_stats.py y player_impact.py.
"""
import argparse
import math
import sys

import numpy as np
import pandas as pd

from player_stats import collect, to_excel

LAMBDAS = [1, 2, 5, 10, 20, 40, 80, 160, 320, 640]


def build(df):
    """Matriz de diseño: [intercepto, local, ataque_1..P, defensa_1..P]."""
    df = df[df.tmin > 0].copy()
    df["f"] = df["min"] / (df["tmin"] / 5)            # fracción del partido jugada (0..1)
    pids = sorted(df.pid.unique())
    idx = {p: i for i, p in enumerate(pids)}
    P = len(pids)
    X, y, date, gid, poss_l, margin = [], [], [], [], [], []
    for n, ((season, game), g) in enumerate(df.groupby(["season", "game"])):
        h, a = g[g.home == 1], g[g.home == 0]
        if h.empty or a.empty:
            continue
        poss = (h.t_poss.iloc[0] + a.t_poss.iloc[0]) / 2
        if poss <= 0:
            continue
        poss_l.append(poss)
        margin.append(h.t_pts.iloc[0] - a.t_pts.iloc[0])
        for own, opp, is_home in ((h, a, 1), (a, h, 0)):
            row = np.zeros(2 * P + 2)
            row[0], row[1] = 1.0, is_home
            for r in own.itertuples():
                row[2 + idx[r.pid]] += r.f
            for r in opp.itertuples():
                row[2 + P + idx[r.pid]] += r.f
            X.append(row)
            y.append(own.t_pts.iloc[0] / poss * 100)
            date.append(pd.Timestamp(own.date.iloc[0]))
            gid.append(n)
    return (np.array(X), np.array(y), pd.Series(date), np.array(gid), pids,
            float(np.mean(poss_l)), float(np.std(margin)))


def ridge(X, y, w, lam):
    pen = np.full(X.shape[1], float(lam))
    pen[:2] = 0.0                                      # intercepto y localía sin penalizar
    Xw = X * w[:, None]
    A = X.T @ Xw + np.diag(pen)
    beta = np.linalg.solve(A, Xw.T @ y)
    return beta, A


def cross_val(X, y, w, gid, k=5, seed=0):
    """RMSE fuera de muestra por lambda (los dos equipos de un partido van al mismo pliegue)."""
    rng = np.random.default_rng(seed)
    games = np.unique(gid)
    fold_of = dict(zip(games, rng.permutation(len(games)) % k))
    folds = np.array([fold_of[g] for g in gid])
    out = {}
    for lam in LAMBDAS + ["base"]:
        err, wt = 0.0, 0.0
        for f in range(k):
            tr, te = folds != f, folds == f
            if lam == "base":
                beta, _ = ridge(X[tr][:, :2], y[tr], w[tr], 0.0)
                pred = X[te][:, :2] @ beta
            else:
                beta, _ = ridge(X[tr], y[tr], w[tr], lam)
                pred = X[te] @ beta
            err += float((w[te] * (y[te] - pred) ** 2).sum())
            wt += float(w[te].sum())
        out[lam] = math.sqrt(err / wt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="games.csv")
    ap.add_argument("--cache", default="boxscore_cache")
    ap.add_argument("--season", type=int, default=None, help="temporada a mostrar (por defecto la última)")
    ap.add_argument("--years", type=int, default=3, help="temporadas usadas para ajustar (incluida la actual)")
    ap.add_argument("--half-life", type=float, default=1.0,
                    help="vida media del peso por antigüedad, en temporadas (por defecto 1)")
    ap.add_argument("--lam", type=float, default=None, help="fuerza ridge fija (por defecto se elige por validación)")
    ap.add_argument("--excel", default="euroleague_resultados.xlsx")
    ap.add_argument("--no-excel", action="store_true")
    a = ap.parse_args()

    g = pd.read_csv(a.games)
    g = g[g.home_pts.notna() & g.away_pts.notna()]
    target = a.season or int(g.season.max())
    seasons = [s for s in range(target - a.years + 1, target + 1) if s in set(g.season)]

    frames = []
    for s in seasons:
        d, bad = collect(s, g, a.cache)
        if len(d):
            frames.append(d)
        print(f"Temporada {s}: {d.game.nunique() if len(d) else 0} partidos con jugadores"
              + (f" ({bad} ilegibles)" if bad else ""))
    if not frames:
        sys.exit("No hay boxscores de jugadores. ¿Ejecutaste download_boxscores.py?")
    df = pd.concat(frames, ignore_index=True)

    X, y, date, gid, pids, poss_game, sd_margin = build(df)
    P = len(pids)
    age = (date.max() - date).dt.days.values / 365.0
    w = 0.5 ** (age / a.half_life)
    print(f"\n{len(y) // 2} partidos, {P} jugadores, {X.shape[1]} parámetros, "
          f"posesiones/partido ≈ {poss_game:.0f}, sd del margen ≈ {sd_margin:.1f}")

    cv = cross_val(X, y, w, gid)
    lam = a.lam or min(LAMBDAS, key=lambda l: cv[l])
    print("\n[Validación cruzada: RMSE de puntos/100 posesiones por partido y equipo (menor = mejor)]")
    print(f"  solo intercepto + localía: {cv['base']:.2f}")
    for l in LAMBDAS:
        print(f"  ridge lambda={l:<4}: {cv[l]:.2f}" + ("   <-- elegido" if l == lam else ""))
    print(f"  mejora sobre la base: {100 * (1 - cv[lam] / cv['base']):.1f}%  "
          f"(el ruido de un partido es grande, mejoras de 1-4% ya indican señal)")

    beta, A = ridge(X, y, w, lam)
    resid = y - X @ beta
    sigma2 = float((w * resid ** 2).sum() / w.sum())
    V = sigma2 * np.linalg.inv(A)
    off, dfn = beta[2:2 + P], -beta[2 + P:]            # defensa: positivo = mejor
    var_off = np.diag(V)[2:2 + P]
    var_def = np.diag(V)[2 + P:]
    cov_od = np.array([V[2 + i, 2 + P + i] for i in range(P)])
    se = np.sqrt(np.maximum(var_off + var_def - 2 * cov_od, 0))   # net = off - coef_def
    imp = pd.DataFrame({"pid": pids, "off": off, "dfn": dfn, "net": off + dfn, "se": se})

    # ---- jugadores de la temporada a mostrar, por equipo ----
    cur = df[(df.season == target) & (df.tmin > 0)].copy()
    cur["f"] = cur["min"] / (cur["tmin"] / 5)
    win_min = df.groupby("pid")["min"].sum()
    tm_games = cur.groupby("team").game.nunique()
    agg = cur.groupby(["pid", "name", "team"], as_index=False).agg(
        PJ=("game", "nunique"), MINT=("min", "sum"), F=("f", "sum"))
    agg["MPJ"] = agg.MINT / agg.PJ
    agg["x_play"] = agg.F / agg.PJ                      # fracción del partido cuando juega
    agg["x_avg"] = agg.F / agg.team.map(tm_games)       # fracción media por partido del equipo
    agg = agg.merge(imp, on="pid", how="left")
    agg["min_win"] = agg.pid.map(win_min)

    slope = 0.3989 / sd_margin                          # d(prob. victoria)/d(punto) en un partido igualado
    res = []
    for team, t in agg.groupby("team"):
        for r in t.itertuples():
            others = t[t.pid != r.pid]
            wsum = others.x_avg.sum()
            avg_others = (others.x_avg * others.net).sum() / wsum if wsum > 0 else 0.0
            d100 = r.x_play * (avg_others - r.net)       # cambio del neto del equipo por 100 posesiones
            dpts = d100 * poss_game / 100
            res.append((r.name, team, r.PJ, round(r.MPJ, 1), int(round(r.min_win)),
                        r.off, r.dfn,
                        r.net, r.se, r.x_play * r.net, dpts, 100 * slope * dpts))
    out = pd.DataFrame(res, columns=["Jugador", "Equipo", "PJ", "MPJ", "Min. ventana", "Ataque", "Defensa",
                                     "Neto", "± error", "Aporte (pts/100)", "Si falta (pts/partido)",
                                     "Si falta (prob. victoria, pp)"])
    out["Fiabilidad"] = np.where(out["Min. ventana"] >= 600, "alta",
                                 np.where(out["Min. ventana"] >= 250, "media", "baja"))
    num = out.select_dtypes("number").columns.difference(["PJ", "Min. ventana"])
    out[num] = out[num].round(2)
    out = out.sort_values(["Equipo", "Neto"], ascending=[True, False]).reset_index(drop=True)

    csv = f"impacto_{target}.csv"
    out.to_csv(csv, index=False)
    print(f"\nGuardado {csv}: {len(out)} jugadores de {out.Equipo.nunique()} equipos")
    if not a.no_excel:
        sheet = f"Impacto {target}"
        try:
            to_excel(out, a.excel, sheet)
            print(f"Hoja '{sheet}' añadida a {a.excel}")
        except PermissionError:
            print(f"[!] No pude escribir en {a.excel}: ¿lo tienes abierto? Ciérralo y repite.")

    top = out[out["Min. ventana"] >= 250].sort_values("Neto", ascending=False).head(10)
    print("\nTop 10 por impacto neto (mín. 250 minutos en la ventana):")
    print(top[["Jugador", "Equipo", "MPJ", "Ataque", "Defensa", "Neto", "± error",
               "Si falta (pts/partido)"]].to_string(index=False))


if __name__ == "__main__":
    main()
