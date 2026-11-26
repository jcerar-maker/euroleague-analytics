#!/usr/bin/env python3
"""
Estadística avanzada por jugador de una temporada, calculada a partir de los
boxscores que ya tienes en boxscore_cache/ (NO llama a la API, así que no hay 429).

Salida:
  - jugadores_<temporada>.csv
  - una hoja "Jugadores <temporada>" dentro de euroleague_resultados.xlsx
    (si el Excel existe se AÑADE/reemplaza la hoja sin tocar las demás;
     si no existe, se crea uno nuevo). Cierra el Excel antes de ejecutar.

Uso:
  python player_stats.py                    # última temporada de games.csv
  python player_stats.py --season 2025
  python player_stats.py --excel otro.xlsx
  python player_stats.py --no-excel         # solo CSV

Nota: si lanzas luego `euroleague_model.py run`, ese comando regenera el Excel
desde cero y la hoja de jugadores desaparece; vuelve a ejecutar este script después.

Fórmulas (estilo Basketball-Reference, adaptadas a 40 min y a EuroLeague).
Los totales de equipo "con el jugador en pista" se aproximan con los totales del
equipo en los partidos en que el jugador jugó, ponderados por sus minutos.
"""
import argparse
import glob
import json
import os
import sys

import pandas as pd

from download_boxscores import team_totals  # reutiliza el parser de totales de equipo

# nombre interno -> posibles nombres del campo en la API (minúsculas)
PF = {
    "pid":   ["player_id", "playerid", "id", "code"],
    "name":  ["player", "playername", "name"],
    "min":   ["minutes", "min", "time"],
    "pts":   ["points", "pts"],
    "fgm2":  ["fieldgoalsmade2", "fgm2"],
    "fga2":  ["fieldgoalsattempted2", "fga2"],
    "fgm3":  ["fieldgoalsmade3", "fgm3"],
    "fga3":  ["fieldgoalsattempted3", "fga3"],
    "ftm":   ["freethrowsmade", "ftm"],
    "fta":   ["freethrowsattempted", "fta"],
    "oreb":  ["offensiverebounds", "oreb"],
    "dreb":  ["defensiverebounds", "dreb"],
    "ast":   ["assistances", "assists", "ast"],
    "stl":   ["steals", "stl"],
    "tov":   ["turnovers", "tov"],
    "blk":   ["blocksfavour", "blocks", "blk"],
    "blka":  ["blocksagainst"],
    "pf":    ["foulscommited", "foulscommitted", "fouls", "pf"],
    "fr":    ["foulsreceived"],
    "val":   ["valuation", "pir"],
    "pm":    ["plusminus"],
    "start": ["isstarter", "starter"],
}
NUM = ["pts", "fgm2", "fga2", "fgm3", "fga3", "ftm", "fta", "oreb", "dreb",
       "ast", "stl", "tov", "blk", "blka", "pf", "fr", "val", "pm"]
NOT_PLAYERS = {"", "team", "total", "totals", "equipo", "nan", "none"}


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def parse_min(x):
    """'23:45' -> 23.75 ; 'DNP'/vacío -> 0 ; número -> número."""
    if x is None:
        return 0.0
    s = str(x).strip()
    if ":" in s:
        try:
            m, sec = s.split(":")[:2]
            return int(m) + int(sec) / 60
        except ValueError:
            return 0.0
    return fnum(s)


def get(low, key):
    for c in PF[key]:
        if c in low:
            return low[c]
    return None


def parse_player(p):
    low = {str(k).lower(): v for k, v in p.items()}
    name = str(get(low, "name") or "").strip()
    if name.lower() in NOT_PLAYERS:
        return None
    mins = parse_min(get(low, "min"))
    if mins <= 0:
        return None
    r = {"name": name, "pid": str(get(low, "pid") or name).strip(), "min": mins,
         "start": 1 if str(get(low, "start")).lower() in ("1", "true", "1.0") else 0}
    for k in NUM:
        r[k] = fnum(get(low, k))
    r["reb"] = r["oreb"] + r["dreb"]
    r["fga"] = r["fga2"] + r["fga3"]
    r["fgm"] = r["fgm2"] + r["fgm3"]
    if r["val"] == 0 and get(low, "val") is None:     # PIR si la API no lo trae
        r["val"] = (r["pts"] + r["reb"] + r["ast"] + r["stl"] + r["blk"] + r["fr"]
                    - (r["fga"] - r["fgm"]) - (r["fta"] - r["ftm"]) - r["tov"] - r["blka"] - r["pf"])
    return r


def tm(t):
    """Totales de equipo derivados."""
    t = dict(t)
    t["fga"] = t["fga2"] + t["fga3"]
    t["fgm"] = t["fgm2"] + t["fgm3"]
    t["reb"] = t["oreb"] + t["dreb"]
    t["poss"] = t["fga"] - t["oreb"] + t["tov"] + 0.44 * t["fta"]
    return t


def collect(season, games, cache):
    """Una fila por jugador y partido, con los totales de su equipo y del rival."""
    rows, bad = [], 0
    g = games[games.season == season]
    names = {int(r.game): (r.home, r.away, r.date) for r in g.itertuples()}
    for path in sorted(glob.glob(os.path.join(cache, f"{season}_*.json"))):
        game = int(os.path.basename(path).split("_")[1].split(".")[0])
        if game not in names:
            continue
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data, list) or len(data) < 2:
            bad += 1
            continue
        t0, t1 = team_totals(data[0]), team_totals(data[1])
        if t0 is None or t1 is None:
            bad += 1
            continue
        sides = [(data[0], names[game][0], tm(t0), tm(t1), 1),
                 (data[1], names[game][1], tm(t1), tm(t0), 0)]
        for side, team, mine, opp, is_home in sides:
            plist = [parse_player(p) for p in (side.get("PlayersStats") or [])]
            plist = [p for p in plist if p]
            tmin = sum(p["min"] for p in plist)
            for p in plist:
                p.update(team=team, game=game, tmin=tmin, home=is_home, season=season, date=names[game][2])
                p.update({f"t_{k}": v for k, v in mine.items()})
                p.update({f"o_{k}": v for k, v in opp.items()})
                rows.append(p)
    return pd.DataFrame(rows), bad


def advanced(df):
    """Agrega por jugador+equipo y calcula las métricas."""
    # pesos por minutos: la fracción de partido que jugó, para ponderar totales de equipo
    df = df.copy()
    df["w"] = df["min"] / (df["tmin"] / 5)          # fracción del partido en pista (0..1)
    for k in ["fga", "fta", "tov", "fgm", "reb", "oreb", "dreb", "poss"]:
        df[f"tw_{k}"] = df[f"t_{k}"] * df["w"]
        df[f"ow_{k}"] = df[f"o_{k}"] * df["w"]
    df["ow_fga2"] = df["o_fga2"] * df["w"]

    sums = ["min", "pts", "fgm", "fga", "fgm2", "fga2", "fgm3", "fga3", "ftm", "fta", "oreb", "dreb",
            "reb", "ast", "stl", "tov", "blk", "blka", "pf", "fr", "val", "pm", "start",
            "tw_fga", "tw_fta", "tw_tov", "tw_fgm", "tw_reb", "tw_oreb", "tw_dreb",
            "ow_reb", "ow_oreb", "ow_dreb", "ow_poss", "ow_fga2"]
    key = ["pid", "name", "team"]
    a = df.groupby(key, as_index=False).agg(PJ=("game", "nunique"), **{k: (k, "sum") for k in sums})

    def pct(n, d):
        return (100 * n / d).where(d > 0)

    m = a["min"]
    out = pd.DataFrame({"Jugador": a["name"], "Equipo": a["team"], "PJ": a["PJ"], "Tit": a["start"].astype(int),
                        "MIN": m.round(0).astype(int), "MPJ": (m / a["PJ"]).round(1)})
    pg = lambda k: (a[k] / a["PJ"])
    out["PTS"], out["REB"], out["AST"] = pg("pts"), pg("reb"), pg("ast")
    out["ROB"], out["TAP"], out["PERD"] = pg("stl"), pg("blk"), pg("tov")
    out["PIR"] = pg("val")
    out["+/-"] = pg("pm")
    p40 = lambda k: (a[k] * 40 / m).where(m > 0)
    out["PTS/40"], out["REB/40"], out["AST/40"] = p40("pts"), p40("reb"), p40("ast")
    out["PIR/40"] = p40("val")

    tsa = a["fga"] + 0.44 * a["fta"]
    out["TS%"] = pct(a["pts"], 2 * tsa)
    out["eFG%"] = pct(a["fgm"] + 0.5 * a["fgm3"], a["fga"])
    out["2P%"] = pct(a["fgm2"], a["fga2"])
    out["3P%"] = pct(a["fgm3"], a["fga3"])
    out["TL%"] = pct(a["ftm"], a["fta"])
    out["3PAr%"] = pct(a["fga3"], a["fga"])
    out["FTr%"] = pct(a["fta"], a["fga"])
    teamplays = a["tw_fga"] + 0.44 * a["tw_fta"] + a["tw_tov"]          # jugadas de equipo con él en pista
    out["USG%"] = pct(tsa + a["tov"], teamplays)
    out["TOV%"] = pct(a["tov"], tsa + a["tov"])
    out["AST%"] = pct(a["ast"], a["tw_fgm"] - a["fgm"])
    out["ORB%"] = pct(a["oreb"], a["tw_oreb"] + a["ow_dreb"])
    out["DRB%"] = pct(a["dreb"], a["tw_dreb"] + a["ow_oreb"])
    out["TRB%"] = pct(a["reb"], a["tw_reb"] + a["ow_reb"])
    out["STL%"] = pct(a["stl"], a["ow_poss"])
    out["BLK%"] = pct(a["blk"], a["ow_fga2"])
    out["AST/TOV"] = (a["ast"] / a["tov"]).where(a["tov"] > 0)

    num = out.select_dtypes("number").columns.difference(["PJ", "Tit", "MIN"])
    out[num] = out[num].round(1)
    return out.sort_values("MIN", ascending=False).reset_index(drop=True)


def to_excel(df, path, sheet):
    from openpyxl import load_workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter
    mode = "a" if os.path.exists(path) else "w"
    kw = {"if_sheet_exists": "replace"} if mode == "a" else {}
    with pd.ExcelWriter(path, engine="openpyxl", mode=mode, **kw) as w:
        df.to_excel(w, sheet_name=sheet, index=False)
        ws = w.sheets[sheet]
        ws.freeze_panes = "C2"
        ws.auto_filter.ref = ws.dimensions
        for c in ws[1]:
            c.font = Font(bold=True)
        for i, col in enumerate(df.columns, 1):
            width = max([len(str(col))] + [len(str(v)) for v in df[col].head(300)]) + 2
            ws.column_dimensions[get_column_letter(i)].width = min(width, 32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="games.csv")
    ap.add_argument("--cache", default="boxscore_cache")
    ap.add_argument("--season", type=int, default=None)
    ap.add_argument("--excel", default="euroleague_resultados.xlsx")
    ap.add_argument("--no-excel", action="store_true")
    a = ap.parse_args()

    g = pd.read_csv(a.games)
    g = g[g.home_pts.notna() & g.away_pts.notna()]
    season = a.season or int(g.season.max())

    df, bad = collect(season, g, a.cache)
    if df.empty:
        # ayuda para ajustar nombres de campos si la estructura no es la esperada
        sample = sorted(glob.glob(os.path.join(a.cache, f"{season}_*.json")))
        if sample:
            with open(sample[0]) as f:
                d = json.load(f)
            ps = d[0].get("PlayersStats") if isinstance(d, list) and d and isinstance(d[0], dict) else None
            print("[!] No pude leer jugadores. Claves de PlayersStats[0]:",
                  list(ps[0].keys()) if ps else "(no hay PlayersStats)")
        sys.exit("Sin datos de jugadores para la temporada %d en %s." % (season, a.cache))

    res = advanced(df)
    print(f"Temporada {season}: {df.game.nunique()} partidos, {len(res)} jugadores"
          + (f" ({bad} partidos ilegibles)" if bad else ""))
    csv = f"jugadores_{season}.csv"
    res.to_csv(csv, index=False)
    print("Guardado", csv)
    if not a.no_excel:
        sheet = f"Jugadores {season}"
        try:
            to_excel(res, a.excel, sheet)
            print(f"Hoja '{sheet}' añadida a {a.excel}")
        except PermissionError:
            print(f"[!] No pude escribir en {a.excel}: ¿lo tienes abierto en Excel? Ciérralo y repite.")
    print("\nTop 10 por PIR/40 (mín. 150 minutos):")
    top = res[res.MIN >= 150].sort_values("PIR/40", ascending=False).head(10)
    print(top[["Jugador", "Equipo", "PJ", "MPJ", "PTS", "TS%", "USG%", "AST%", "TRB%", "PIR/40"]].to_string(index=False))


if __name__ == "__main__":
    main()
