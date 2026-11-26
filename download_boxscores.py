#!/usr/bin/env python3
"""
Descarga los totales de boxscore por equipo de cada partido jugado de games.csv
y genera boxscores.csv (una fila por partido, columnas h_* local y a_* visitante).

Requisito: games.csv generado con download_games.py (debe tener 'season' y 'game').

Es reanudable: cada partido se guarda en boxscore_cache/<temporada>_<partido>.json,
así que si se corta o falla alguno, vuelve a ejecutarlo y solo descarga lo que falta.

Uso:
  python download_boxscores.py                     # todo games.csv
  python download_boxscores.py --limit 5           # prueba con 5 partidos
  python download_boxscores.py --start-season 2020 # solo desde esa temporada
  python download_boxscores.py --workers 4
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

# nombre interno -> posibles nombres del campo en la API (en minúsculas)
FIELDS = {
    "pts":   ["points", "score", "pts"],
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
    "pf":    ["foulscommited", "foulscommitted", "fouls", "pf"],
}
ESSENTIAL = ["pts", "fgm2", "fga2", "fgm3", "fga3", "ftm", "fta", "oreb", "dreb", "tov"]

_bs = None


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def fetch(season, game, cache_dir, tries=6):
    """Descarga un partido. Solo se cachea si la respuesta es utilizable;
    una caché antigua con datos inservibles se borra y se vuelve a pedir."""
    global _bs
    path = os.path.join(cache_dir, f"{season}_{game}.json")
    if os.path.exists(path):
        try:
            with open(path) as f:
                data = json.load(f)
            if parse_game(data) is not None:
                return data
        except Exception:
            pass
        os.remove(path)          # caché corrupta/vacía: reintentar
    if _bs is None:
        from euroleague_api.boxscore_data import BoxScoreData
        _bs = BoxScoreData("E")
    last = None
    for t in range(tries):
        try:
            data = _bs.get_boxscore_data(int(season), int(game), "Stats")
            if parse_game(data) is None:
                raise RuntimeError("respuesta sin estadísticas (¿partido aún sin boxscore?)")
            with open(path, "w") as f:
                json.dump(data, f)
            return data
        except Exception as e:
            last = e
            time.sleep((30 if "429" in str(e) else 2) * (t + 1))
    raise RuntimeError(f"{last}")


def pick_fields(d):
    """Dict de la API -> dict interno, o None si faltan campos esenciales."""
    low = {str(k).lower(): v for k, v in d.items()}
    out = {}
    for name, cands in FIELDS.items():
        for c in cands:
            if c in low:
                out[name] = num(low[c])
                break
    if any(f not in out for f in ESSENTIAL):
        return None
    for name in FIELDS:
        out.setdefault(name, 0.0)
    return out


def team_totals(side):
    """side = dict de un equipo (con 'totr', 'tmr' y 'PlayersStats')."""
    tot = side.get("totr")
    if isinstance(tot, list):
        tot = tot[0] if tot else None
    if isinstance(tot, dict):
        r = pick_fields(tot)
        if r is not None:
            return r
    # alternativa: sumar jugadores + fila de equipo
    parts = list(side.get("PlayersStats") or [])
    tmr = side.get("tmr")
    if isinstance(tmr, dict):
        parts.append(tmr)
    elif isinstance(tmr, list):
        parts.extend(tmr)
    if not parts:
        return None
    acc = {}
    for p in parts:
        low = {str(k).lower(): v for k, v in p.items()}
        for name, cands in FIELDS.items():
            for c in cands:
                if c in low:
                    acc[name] = acc.get(name, 0.0) + num(low[c])
                    break
    return acc if all(f in acc for f in ESSENTIAL) else None


def parse_game(data):
    if not isinstance(data, list) or len(data) < 2:
        return None
    h, a = team_totals(data[0]), team_totals(data[1])
    if h is None or a is None:
        return None
    return h, a


def show_structure(data):
    print("\n[!] No reconozco la estructura de la respuesta. Claves encontradas:")
    if isinstance(data, list) and data:
        side = data[0]
        print("  nivel 1 (por equipo):", list(side.keys()) if isinstance(side, dict) else type(side))
        if isinstance(side, dict):
            for k in ("totr", "tmr"):
                v = side.get(k)
                v = v[0] if isinstance(v, list) and v else v
                if isinstance(v, dict):
                    print(f"  {k}:", list(v.keys()))
            ps = side.get("PlayersStats")
            if ps:
                print("  PlayersStats[0]:", list(ps[0].keys()))
    else:
        print("  ", type(data))
    with open("boxscore_sample.json", "w") as f:
        json.dump(data, f)
    print("Guardé boxscore_sample.json. Pégame esas claves y ajusto el script.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="games.csv")
    ap.add_argument("--out", default="boxscores.csv")
    ap.add_argument("--cache", default="boxscore_cache")
    ap.add_argument("--start-season", type=int, default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    g = pd.read_csv(a.games)
    if not {"season", "game"} <= set(g.columns):
        sys.exit("games.csv no tiene las columnas 'season' y 'game'. "
                 "Vuelve a ejecutar: python download_games.py --start 2016 --end 2026")
    g = g[g.home_pts.notna() & g.away_pts.notna()]
    if a.start_season:
        g = g[g.season >= a.start_season]
    tasks = list(g[["season", "game"]].drop_duplicates().itertuples(index=False, name=None))
    if a.limit:
        tasks = tasks[:a.limit]
    os.makedirs(a.cache, exist_ok=True)
    print(f"{len(tasks)} partidos jugados a procesar "
          f"({sum(os.path.exists(os.path.join(a.cache, f'{s}_{k}.json')) for s, k in tasks)} ya en caché)")

    print("Descargando (los partidos sin boxscore se saltan y se listan al final)...")

    failed = []

    def work(t):
        try:
            return t, fetch(t[0], t[1], a.cache)
        except Exception as e:
            failed.append((t, str(e)))
            return t, None

    rows, done, t0 = [], 0, time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for (s, k), data in ex.map(work, tasks):
            done += 1
            if done % 100 == 0:
                print(f"  {done}/{len(tasks)}  ({time.time() - t0:.0f}s)")
            if data is None:
                continue
            res = parse_game(data)
            if res is None:
                failed.append(((s, k), "estructura inesperada"))
                continue
            h, aw = res
            row = {"season": s, "game": k}
            row.update({f"h_{f}": v for f, v in h.items()})
            row.update({f"a_{f}": v for f, v in aw.items()})
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(f"\nGuardado {a.out}: {len(rows)} partidos con boxscore.")

    # cobertura por temporada: partidos jugados vs partidos con boxscore
    have = set(zip(out.season, out.game)) if len(out) else set()
    cov = g.assign(ok=[(s, k) in have for s, k in zip(g.season, g.game)])
    print("\nCobertura (jugados / con boxscore):")
    for s, x in cov.groupby("season"):
        miss = int((~x.ok).sum())
        print(f"  {s}: {len(x)} / {int(x.ok.sum())}" + (f"   <-- faltan {miss}" if miss else ""))
    if failed:
        print(f"\n[!] {len(failed)} partidos fallaron. VUELVE A EJECUTAR este script para reintentarlos "
              f"(solo descarga lo que falta). Ejemplos:")
        for t, e in failed[:5]:
            print("   ", t, e[:120])


if __name__ == "__main__":
    main()
