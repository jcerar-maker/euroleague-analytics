#!/usr/bin/env python3
"""
Descarga calendario + resultados de la EuroLeague y genera games.csv
en el formato que espera euroleague_model.py.

  - Calendario (todos los partidos, también los pendientes): Schedule.get_schedule
  - Marcadores: endpoint v1/results de la misma API (se une por número de partido)

Uso:
  python download_games.py                    # temporadas 2022..2026
  python download_games.py --start 2023 --end 2026
  python download_games.py --offline          # reutiliza los raw_*.csv ya descargados
"""
import argparse
import os
import sys
import time

import pandas as pd


def cell_text(x):
    if isinstance(x, dict):
        for k in ("name", "#text", "code"):
            if k in x:
                return str(x[k]).strip()
        return str(x)
    return None if pd.isna(x) else str(x).strip()


def retry(fn, tries=6):
    """Reintenta con espera creciente (la API devuelve 429 si se la satura)."""
    last = None
    for t in range(tries):
        try:
            return fn()
        except Exception as e:
            last = e
            wait = 30 * (t + 1) if "429" in str(e) else 3 * (t + 1)
            print(f"    reintento {t + 1}/{tries} en {wait}s ({str(e)[:60]})")
            time.sleep(wait)
    raise last


def fetch_schedule(season, offline):
    path = f"raw_schedule_{season}.csv"
    if offline and os.path.exists(path):
        return pd.read_csv(path, dtype=str)
    from euroleague_api.schedule import Schedule
    df = retry(lambda: Schedule("E").get_schedule(season))
    df.to_csv(path, index=False)
    return df.astype(str)


def fetch_results(season, offline):
    path = f"raw_results_{season}.csv"
    if offline and os.path.exists(path):
        return pd.read_csv(path, dtype=str)
    import xmltodict
    from euroleague_api.utils import get_requests
    r = retry(lambda: get_requests("https://api-live.euroleague.net/v1/results/",
                                   params={"seasonCode": f"E{season}"}))
    items = xmltodict.parse(r.content)["results"].get("game", [])
    if isinstance(items, dict):
        items = [items]
    df = pd.DataFrame(items)
    df.to_csv(path, index=False)
    return df.astype(str)


def convert(sched, res, season):
    need = ["date", "hometeam", "awayteam", "game"]
    miss = [c for c in need if c not in sched.columns]
    if miss:
        print(f"[!] Temporada {season}: faltan columnas {miss} en el calendario.")
        print("    Columnas:", list(sched.columns))
        raise ValueError("columnas inesperadas")

    out = pd.DataFrame({
        "game": pd.to_numeric(sched["game"], errors="coerce"),
        "date": pd.to_datetime(sched["date"].map(cell_text), errors="coerce"),
        "home": sched["hometeam"].map(cell_text),
        "away": sched["awayteam"].map(cell_text),
        "hcode": sched["homecode"].map(cell_text) if "homecode" in sched else None,
        "acode": sched["awaycode"].map(cell_text) if "awaycode" in sched else None,
        "phase": sched["round"].map(cell_text) if "round" in sched else None,
        "flag": sched["played"].str.lower().eq("true") if "played" in sched else True,
    })

    # marcadores desde el endpoint de resultados
    if len(res) and {"gamenumber", "homescore", "awayscore"} <= set(res.columns):
        sc = pd.DataFrame({
            "game": pd.to_numeric(res["gamenumber"], errors="coerce"),
            "home_pts": pd.to_numeric(res["homescore"], errors="coerce"),
            "away_pts": pd.to_numeric(res["awayscore"], errors="coerce"),
        }).drop_duplicates("game")
        out = out.merge(sc, on="game", how="left")
    else:
        if len(res):
            print(f"[!] Temporada {season}: columnas de resultados inesperadas: {list(res.columns)}")
            raise ValueError("columnas inesperadas")
        out["home_pts"] = float("nan")
        out["away_pts"] = float("nan")

    ok = out.home_pts.notna() & out.away_pts.notna() & ((out.home_pts + out.away_pts) > 0) & out.flag
    out.loc[~ok, ["home_pts", "away_pts"]] = float("nan")
    out["season"] = season

    # solo temporada regular (en este calendario la columna 'round' vale RS / PI / PO / FF)
    if out.phase.notna().any():
        rs = out.phase.str.upper().eq("RS")
        if rs.any():
            out = out[rs]
        else:
            print(f"[!] {season}: fases {out.phase.dropna().unique().tolist()}; no veo 'RS', dejo todo.")
    return out.dropna(subset=["date", "home", "away", "game"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2022)
    ap.add_argument("--end", type=int, default=2026)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--refresh-from", type=int, default=None,
                    help="re-descarga solo desde esta temporada; las anteriores salen de los raw_*.csv "
                         "(por defecto: solo la última)")
    ap.add_argument("--out", default="games.csv")
    a = ap.parse_args()

    refresh_from = a.refresh_from if a.refresh_from is not None else a.end
    parts, errors = [], []
    for s in range(a.start, a.end + 1):
        try:
            off = a.offline or s < refresh_from
            sched = fetch_schedule(s, off)
            res = fetch_results(s, off)
        except Exception as e:
            print(f"[!] Temporada {s}: no se pudo descargar ({e}).")
            errors.append(s)
            continue
        try:
            df = convert(sched, res, s)
        except ValueError as e:
            print(f"[!] Temporada {s}: formato inesperado ({e}). La omito.")
            continue
        print(f"Temporada {s}: {len(df)} partidos RS, {df.home_pts.notna().sum()} jugados, "
              f"{len(set(df.home) | set(df.away))} equipos")
        parts.append(df)
    if errors:
        sys.exit(f"\n[!] Fallaron las temporadas {errors}. NO sobrescribo {a.out} para no perder datos. "
                 f"Espera unos minutos (límite de la API) y vuelve a ejecutar.")
    if not parts:
        sys.exit("No se descargó ninguna temporada.")

    df = pd.concat(parts).sort_values("date", kind="stable").reset_index(drop=True)

    # unificar nombres por código de equipo (nombre más reciente de cada código)
    if df.hcode.notna().all() and df.acode.notna().all():
        pairs = pd.concat([df[["date", "hcode", "home"]].set_axis(["date", "code", "name"], axis=1),
                           df[["date", "acode", "away"]].set_axis(["date", "code", "name"], axis=1)])
        latest = pairs.sort_values("date").groupby("code").name.last()
        df["home"] = df.hcode.map(latest)
        df["away"] = df.acode.map(latest)
        print("\nNombres unificados por código de equipo.")

    by_season = {s: set(g.home) | set(g.away) for s, g in df.groupby("season")}
    for t in sorted(set().union(*by_season.values())):
        n = [s for s, ts in by_season.items() if t in ts]
        if len(n) == 1 and len(by_season) > 1:
            print(f"  aviso: '{t}' solo aparece en la temporada {n[0]} (¿cambio de nombre o equipo nuevo?)")

    out = df[["date", "home", "away", "home_pts", "away_pts"]].copy()
    out["date"] = out.date.dt.strftime("%Y-%m-%d")
    out["season"] = df.season.astype(int)   # claves para unir con los boxscores
    out["game"] = df.game.astype(int)
    out.to_csv(a.out, index=False)
    print(f"\nGuardado {a.out}: {len(df)} partidos "
          f"({df.home_pts.notna().sum()} jugados, {df.home_pts.isna().sum()} pendientes)")


if __name__ == "__main__":
    main()
