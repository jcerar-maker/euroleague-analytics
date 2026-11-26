# 🏀 EuroLeague Analytics

Sistema de **predicción y análisis de la EuroLeague** construido con datos de la API oficial.
Descarga calendario y boxscores, entrena un modelo multicapa, simula el resto de la temporada
y genera un Excel que se visualiza en un panel web (**Basket Analytics Studio**) sin servidor ni instalación.

> Proyecto personal, de código abierto y abierto a colaboraciones. No está afiliado a la EuroLeague ni a sus clubes.

---

## ✨ Qué hace

- **Predicción de partidos**: probabilidad de victoria y margen esperado para los próximos partidos.
- **Simulación Monte Carlo** (20.000 temporadas por defecto): probabilidad de Top 6 (playoffs directos), play-in (7-10), 1.º puesto, etc.
- **Resumen de equipos** a partir de boxscores: eFG%, pérdidas, rebote ofensivo, ORtg/DRtg, ritmo, forma de los últimos 5 partidos.
- **Estadística avanzada de jugadores** (TS%, USG%, AST%, TRB%, STL%, BLK%, PIR/40…).
- **Impacto de jugadores estilo RAPM**: ataque, defensa y neto por 100 posesiones, con error estimado y efecto en puntos y probabilidad de victoria si el jugador falta.
- **Panel web** (`basket_analytics_studio.html`): arrastras el Excel y se generan tablas y gráficos.

## 🧠 Cómo funciona el modelo (`euroleague_model.py`)

| Capa | Descripción |
|------|-------------|
| 1. Elo | Con margen de victoria, ventaja de campo y regresión a la media entre temporadas. Hiperparámetros afinados por log-loss. |
| 2. Ridge ofensivo/defensivo | Regresión ridge ponderada con decaimiento temporal (tipo Massey a nivel equipo), reajustada cada jornada. |
| 3. Feature engineering | Forma reciente, descanso, carga de partidos, puntos anotados/recibidos, % de victorias… |
| 4. Gradient boosting | Clasificador de victoria + regresor de margen (`HistGradientBoosting`). |
| 4b. Ratings por factores | *(Con boxscores)* eficiencia de tiro, pérdidas, rebote ofensivo, tiros libres y ritmo. Menos ruidosos que los puntos. |
| 5. Stacking | Regresión logística sobre los logits de los modelos base. |
| 6. Validación walk-forward | Sin fuga de datos del futuro. |
| 7. Simulación Monte Carlo | Del resto de la temporada regular, con incertidumbre de fuerza por equipo. |

El impacto de jugadores (`player_impact.py`) explica el rating ofensivo por 100 posesiones de cada equipo en cada partido
con la fracción jugada por cada jugador propio (ataque) y rival (defensa). Una ridge con varias temporadas y más peso a lo
reciente reparte el mérito; la fuerza de regularización se elige por validación cruzada.

## 📁 Estructura

```
├── download_games.py        # Calendario + resultados  -> games.csv
├── download_boxscores.py    # Boxscores por equipo     -> boxscores.csv (+ boxscore_cache/)
├── euroleague_model.py      # Modelo, simulación y backtest -> euroleague_resultados.xlsx
├── player_stats.py          # Estadística avanzada por jugador -> hoja "Jugadores <temporada>"
├── player_impact.py         # Impacto estilo RAPM             -> hoja "Impacto <temporada>"
├── basket_analytics_studio.html   # Panel web (se abre en el navegador)
├── requirements.txt
└── LICENSE
```

## ⚙️ Instalación

Requiere **Python 3.9+**.

```bash
git clone https://github.com/TU_USUARIO/euroleague-analytics.git
cd euroleague-analytics

# Entorno virtual
python -m venv venv
venv\Scripts\activate.bat        # Windows (cmd)
# source venv/bin/activate       # Linux / macOS

pip install -r requirements.txt
```

## 🚀 Uso paso a paso

Ejecuta los scripts **en este orden**:

```bash
# 1. Calendario y resultados (temporadas 2016 a 2026)
python download_games.py --start 2016 --end 2026

# 2. Boxscores de cada partido jugado (reanudable)
python download_boxscores.py

# 3. Modelo: predicciones + simulación + Excel
python euroleague_model.py run --data games.csv

# 4. Estadística avanzada de jugadores (añade una hoja al Excel)
python player_stats.py

# 5. Impacto de jugadores (añade otra hoja al Excel)
python player_impact.py
```

Después, **abre `basket_analytics_studio.html` en el navegador y arrastra `euroleague_resultados.xlsx`**
(o pulsa «Cargar Excel»). Todo se procesa en local, en tu navegador: no se sube ningún dato a ningún sitio.

> ⚠️ **Cierra el Excel antes de ejecutar** los scripts de jugadores, o no podrán escribir en él.
> ⚠️ `euroleague_model.py run` **regenera el Excel desde cero**: si lo vuelves a ejecutar, repite los pasos 4 y 5.

### Opciones útiles

| Script | Opción | Descripción |
|--------|--------|-------------|
| `download_games.py` | `--start` / `--end` | Rango de temporadas (por defecto 2022–2026) |
| `download_games.py` | `--offline` | Reutiliza los `raw_*.csv` ya descargados |
| `download_games.py` | `--refresh-from AÑO` | Re-descarga solo desde esa temporada (por defecto, solo la última) |
| `download_boxscores.py` | `--limit N` | Prueba con N partidos |
| `download_boxscores.py` | `--start-season AÑO` | Solo desde esa temporada |
| `download_boxscores.py` | `--workers N` | Descargas en paralelo (por defecto 2; súbelo con cuidado) |
| `euroleague_model.py` | `demo` | Ejecuta con datos sintéticos para probar |
| `euroleague_model.py` | `backtest --data games.csv` | Comprueba si la simulación está calibrada |
| `euroleague_model.py` | `--no-box` | Ignora `boxscores.csv` |
| `player_stats.py` | `--season AÑO`, `--no-excel` | Temporada a calcular / solo CSV |
| `player_impact.py` | `--season`, `--years`, `--half-life`, `--lam` | Temporada, ventana en años, vida media del peso y ridge fija |

### Sin datos reales

```bash
python euroleague_model.py demo
```

## 🛠️ Solución de problemas

- **Error 429 (demasiadas peticiones)**: la API limita las peticiones. Los scripts reintentan solos; si falla, espera unos minutos y vuelve a ejecutar. Los boxscores ya descargados no se piden de nuevo.
- **`download_games.py` falla en alguna temporada**: no sobrescribe `games.csv` para no perder datos. Vuelve a lanzarlo.
- **«Faltan columnas season y game»**: regenera `games.csv` con `download_games.py`.
- **`PermissionError` al escribir el Excel**: ciérralo.
- **Estructura de la API no reconocida**: `download_boxscores.py` guarda `boxscore_sample.json`; abre un issue adjuntando las claves.

## ⚠️ Limitaciones

- Los modelos de deporte tienen mucho ruido: un partido es una muestra pequeña. Úsalo como herramienta de análisis, **no como garantía de resultados**.
- El impacto de jugadores es una estimación con error: fíjate en la columna `Fiabilidad` (minutos en la ventana) y en `± error`.
- Los totales de equipo «con el jugador en pista» en `player_stats.py` son una aproximación ponderada por minutos.
- Los datos pertenecen a la EuroLeague; revisa sus condiciones de uso antes de redistribuirlos. Por eso este repositorio **no incluye datos**, solo el código.

## 🤝 Contribuir

¡Toda ayuda es bienvenida! Algunas ideas:

- [ ] Incluir playoffs y Final Four en el modelo
- [ ] Lesiones y rotaciones en las predicciones
- [ ] Más gráficos en el panel web
- [ ] Tests automáticos y CI con GitHub Actions
- [ ] Traducción del código y la documentación al inglés
- [ ] Soporte para EuroCup u otras competiciones

Cómo colaborar:

1. Haz un *fork* del repositorio.
2. Crea una rama: `git checkout -b mi-mejora`
3. Haz tus cambios y commit: `git commit -m "Describe el cambio"`
4. Sube la rama: `git push origin mi-mejora`
5. Abre un *Pull Request* explicando qué cambia y por qué.

Si encuentras un fallo o tienes una idea, abre un *Issue*.

## 🙏 Agradecimientos

- [`euroleague-api`](https://pypi.org/project/euroleague-api/) por el acceso a los datos.
- Inspiración metodológica: Elo, Massey, RAPM y las métricas de Basketball-Reference.

## 📄 Licencia

[MIT](LICENSE): puedes usar, modificar y distribuir el código libremente, citando al autor.
