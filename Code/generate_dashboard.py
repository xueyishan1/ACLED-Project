"""
generate_dashboard.py
POLI3148: Data Science in Politics and Public Administration
Author: Xue Yishan  |  University ID: 3035951404
-------------------------------------------------------------
Reads acled_clean.csv and writes docs/index.html
Usage:
    python code/generate_dashboard.py
"""

import os, json
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(ROOT, "data", "acled_clean.csv")
OUT_HTML = os.path.join(ROOT, "docs", "index.html")
os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)

# ── Load & prepare data ────────────────────────────────────────────────────────
print("Loading data ...")
df = pd.read_csv(DATA_CSV, parse_dates=["event_date"])
WAR  = pd.Timestamp("2023-04-15")
COUP = pd.Timestamp("2021-10-25")

df["year"] = df["year"].astype(int)
war_df = df[df["event_date"] >= WAR]
vac_df = df[df["event_type"] == "Violence against civilians"]

# Monthly aggregation
monthly = (
    df.groupby(df["event_date"].dt.to_period("M"))
    .agg(events=("event_id_cnty", "count"), fatalities=("fatalities", "sum"))
    .reset_index()
)
monthly["ym"]   = monthly["event_date"].astype(str)
monthly["year"] = monthly["event_date"].dt.year.astype(int)
monthly = monthly[["ym", "year", "events", "fatalities"]]

# By event type and year
by_type_year = (
    df.groupby(["year", "event_type"])
    .agg(events=("event_id_cnty", "count"), fatalities=("fatalities", "sum"))
    .reset_index()
)
by_type_year["year"] = by_type_year["year"].astype(int)

# By conflict zone and year
by_zone_year = (
    df.groupby(["year", "conflict_zone"])
    .agg(events=("event_id_cnty", "count"), fatalities=("fatalities", "sum"))
    .reset_index()
)
by_zone_year["year"] = by_zone_year["year"].astype(int)

# By actor and year
TOP_ACTORS = ["SAF", "RSF", "SPLM-N", "Communal Militia (Darfur)", "Other Armed Group", "Protesters", "Police"]
by_actor_year = (
    df[df["actor1_simplified"].isin(TOP_ACTORS)]
    .groupby(["year", "actor1_simplified"])
    .agg(events=("event_id_cnty", "count"), fatalities=("fatalities", "sum"))
    .reset_index()
)
by_actor_year["year"] = by_actor_year["year"].astype(int)

# VAC actor by year
vac_actor = (
    vac_df.groupby(["year", "actor1_simplified"])
    .agg(events=("event_id_cnty", "count"), fatalities=("fatalities", "sum"))
    .reset_index()
)
vac_actor["year"] = vac_actor["year"].astype(int)

# Scatter (aggregated by location+year+event_type)
scatter_raw = df[["year", "event_type", "actor1_simplified", "admin1",
                   "location", "latitude", "longitude", "fatalities", "sub_event_type"]].copy()
scatter_raw["year"]      = scatter_raw["year"].astype(int)
scatter_raw["latitude"]  = scatter_raw["latitude"].round(3)
scatter_raw["longitude"] = scatter_raw["longitude"].round(3)
scatter_raw["fatalities"]= scatter_raw["fatalities"].astype(int)
scatter = (
    scatter_raw.groupby(["year","latitude","longitude","event_type","admin1","location","actor1_simplified"])
    .agg(fatalities=("fatalities","sum"), count=("fatalities","count"))
    .reset_index()
)
scatter["year"] = scatter["year"].astype(int)

# By state and year
by_state_year = (
    df.groupby(["year", "admin1"])
    .agg(events=("event_id_cnty", "count"), fatalities=("fatalities", "sum"))
    .reset_index()
)
by_state_year["year"] = by_state_year["year"].astype(int)

# ── Spatial analysis additions ─────────────────────────────────────────────────
# RSF civil war dots — aggregated by location (for RSF dot & bubble maps)
rsf_war_df = war_df[war_df["actor1_simplified"] == "RSF"].copy()
rsf_war_df["latitude"]  = rsf_war_df["latitude"].round(3)
rsf_war_df["longitude"] = rsf_war_df["longitude"].round(3)
rsf_dots = (
    rsf_war_df.groupby(["latitude", "longitude", "location", "admin1"])
    .agg(events=("event_id_cnty", "count"), fatalities=("fatalities", "sum"))
    .reset_index()
)
rsf_dots["fatalities"] = rsf_dots["fatalities"].astype(int)
rsf_dots["events"]     = rsf_dots["events"].astype(int)

# RSF top-5 locations (for annotation labels in bubble map)
rsf_top5 = rsf_dots.nlargest(5, "fatalities")[["location","latitude","longitude","fatalities","events"]].to_dict("records")

# State × phase comparison (pre-war vs civil war, top 15 states by total)
df["_phase"] = df["event_date"].apply(lambda d: "Civil War (Phase 3)" if d >= WAR else "Pre-war (Phase 1 & 2)")
top15_states = df["admin1"].value_counts().head(15).index.tolist()
by_state_phase = (
    df[df["admin1"].isin(top15_states)]
    .groupby(["admin1", "_phase"])
    .agg(events=("event_id_cnty","count"), fatalities=("fatalities","sum"))
    .reset_index()
    .rename(columns={"_phase":"phase"})
)

# Monthly zone breakdown for civil war period only (for stacked area chart)
_wdf = df[df["event_date"] >= WAR].copy()
war_zone_monthly = (
    _wdf.groupby([_wdf["event_date"].dt.to_period("M"), "conflict_zone"])
    .agg(events=("event_id_cnty","count"), fatalities=("fatalities","sum"))
    .reset_index()
)
war_zone_monthly["ym"] = war_zone_monthly["event_date"].astype(str)
war_zone_monthly = war_zone_monthly[["ym","conflict_zone","events","fatalities"]]

# Conflict density grid (0.5° bins, civil war phase — approximates KDE)
_den = _wdf.dropna(subset=["latitude","longitude"]).copy()
_den["lat_bin"] = (_den["latitude"]  * 2).round() / 2
_den["lon_bin"] = (_den["longitude"] * 2).round() / 2
density_grid = (
    _den.groupby(["lat_bin","lon_bin"])
    .size().reset_index(name="count")
)
density_grid.columns = ["lat","lon","count"]

# ── Additional analysis data ───────────────────────────────────────────────────
# Event type breakdown — civil war only (for donut chart, Fig 12)
war_event_types = (
    war_df.groupby("event_type")
    .agg(events=("event_id_cnty","count"), fatalities=("fatalities","sum"))
    .reset_index()
)

# Quarterly fatalities by state — civil war, top 12 (heatmap, Fig 13)
_war2 = war_df.copy()
_war2["quarter"] = _war2["event_date"].dt.to_period("Q").astype(str)
_qheat = (
    _war2.groupby(["admin1","quarter"])["fatalities"].sum()
    .reset_index()
    .rename(columns={"fatalities":"val"})
)
top12_states = (
    _war2.groupby("admin1")["fatalities"].sum()
    .nlargest(12).index.tolist()
)
_qheat = _qheat[_qheat["admin1"].isin(top12_states)]
quarterly_state_fatal = _qheat.to_dict("records")
quarters_list = sorted(_qheat["quarter"].unique().tolist())

# Sub-event type monthly evolution — violence-related types, top 6 (Fig 14)
_violence_types = ["Battles","Violence against civilians","Explosions/Remote violence"]
_war_violence = war_df[war_df["event_type"].isin(_violence_types)].copy()
_subtype_monthly = (
    _war_violence.groupby([_war_violence["event_date"].dt.to_period("M"), "sub_event_type"])
    .agg(events=("event_id_cnty","count"))
    .reset_index()
)
_subtype_monthly["ym"] = _subtype_monthly["event_date"].astype(str)
top6_subtypes = (
    _subtype_monthly.groupby("sub_event_type")["events"].sum()
    .nlargest(6).index.tolist()
)
subtype_monthly = (
    _subtype_monthly[_subtype_monthly["sub_event_type"].isin(top6_subtypes)]
    [["ym","sub_event_type","events"]]
)

# Air / drone strikes monthly + by actor (Fig 15)
drone_df = war_df[war_df["sub_event_type"] == "Air/drone strike"].copy()
drone_monthly = (
    drone_df.groupby(drone_df["event_date"].dt.to_period("M"))
    .agg(events=("event_id_cnty","count"), fatalities=("fatalities","sum"))
    .reset_index()
)
drone_monthly["ym"] = drone_monthly["event_date"].astype(str)
drone_monthly = drone_monthly[["ym","events","fatalities"]]
drone_by_actor = (
    drone_df.groupby("actor1_simplified")
    .agg(events=("event_id_cnty","count"), fatalities=("fatalities","sum"))
    .reset_index()
    .sort_values("events", ascending=False)
    .head(6)
)

# SAF vs RSF fatalities by event type (Fig 16)
saf_rsf = war_df[war_df["actor1_simplified"].isin(["SAF","RSF"])].copy()
saf_rsf_by_type = (
    saf_rsf.groupby(["actor1_simplified","event_type"])
    .agg(events=("event_id_cnty","count"), fatalities=("fatalities","sum"))
    .reset_index()
)

# Summary stats
stats = {
    "total_events":    int(len(df)),
    "war_events":      int(len(war_df)),
    "total_fatalities":int(df["fatalities"].sum()),
    "war_fatalities":  int(war_df["fatalities"].sum()),
    "vac_events":      int(len(vac_df)),
    "vac_fatalities":  int(vac_df["fatalities"].sum()),
    "drone_events":    int(len(war_df[war_df["sub_event_type"] == "Air/drone strike"])),
    "darfur_fatal":    int(war_df[war_df["conflict_zone"] == "Darfur Region"]["fatalities"].sum()),
    "khartoum_fatal":  int(war_df[war_df["conflict_zone"] == "Khartoum"]["fatalities"].sum()),
}

DATA = {
    "monthly":             monthly.to_dict("records"),
    "by_type_year":        by_type_year.to_dict("records"),
    "by_zone_year":        by_zone_year.to_dict("records"),
    "by_actor_year":       by_actor_year.to_dict("records"),
    "vac_actor":           vac_actor.to_dict("records"),
    "by_state_year":       by_state_year.to_dict("records"),
    "scatter":             scatter.to_dict("records"),
    "years":               sorted(df["year"].unique().astype(int).tolist()),
    "stats":               stats,
    # Spatial additions
    "rsf_dots":            rsf_dots.to_dict("records"),
    "rsf_top5":            rsf_top5,
    "by_state_phase":      by_state_phase.to_dict("records"),
    "war_zone_monthly":    war_zone_monthly.to_dict("records"),
    "density_grid":        density_grid.to_dict("records"),
    # New analysis additions
    "war_event_types":     war_event_types.to_dict("records"),
    "quarterly_state_fatal": quarterly_state_fatal,
    "quarters_list":       quarters_list,
    "top12_states":        top12_states,
    "subtype_monthly":     subtype_monthly.to_dict("records"),
    "drone_monthly":       drone_monthly.to_dict("records"),
    "drone_by_actor":      drone_by_actor.to_dict("records"),
    "saf_rsf_by_type":     saf_rsf_by_type.to_dict("records"),
}

DATA_JSON = json.dumps(DATA)
print(f"  Dataset size: {len(DATA_JSON)/1e6:.2f} MB")

# ── Build HTML ─────────────────────────────────────────────────────────────────
HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>From Revolution to Civil War: Sudan Conflict Analysis | POLI3148</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,700;1,400&family=Source+Serif+4:ital,wght@0,400;0,600;1,400&family=JetBrains+Mono:wght@400&display=swap" rel="stylesheet">
<style>
/* ================================================================
   DESIGN SYSTEM
================================================================ */
:root {{
  --navy:    #0f2a45;
  --navy2:   #1a3f63;
  --red:     #c0392b;
  --red2:    #e74c3c;
  --gold:    #c9a84c;
  --gold2:   #f0d080;
  --cream:   #f8f5ef;
  --white:   #ffffff;
  --text:    #1a1a1a;
  --muted:   #6b7280;
  --border:  #d4c9b0;
  --light:   #f0ebe0;
  --shadow:  0 4px 20px rgba(15,42,69,0.12);
  --chart-bg:#fdfaf4;
}}
*, *::before, *::after {{ box-sizing:border-box; margin:0; padding:0; }}
html {{ scroll-behavior: smooth; }}
body {{
  font-family: "Source Serif 4", Georgia, serif;
  background: var(--cream);
  color: var(--text);
  line-height: 1.8;
}}

/* ── Masthead ── */
.masthead {{
  background: var(--navy);
  padding: 0;
  border-bottom: 4px solid var(--gold);
  position: relative;
  overflow: hidden;
}}
.masthead::before {{
  content: "";
  position: absolute; inset: 0;
  background: repeating-linear-gradient(
    -45deg,
    transparent, transparent 40px,
    rgba(201,168,76,0.03) 40px,
    rgba(201,168,76,0.03) 41px
  );
}}
.masthead-inner {{
  position: relative;
  max-width: 1100px;
  margin: 0 auto;
  padding: 2.5rem 2rem 2rem;
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 2rem;
  align-items: end;
}}
.masthead-left {{ flex: 1; }}
.masthead-badge {{
  font-family: "JetBrains Mono", monospace;
  font-size: 0.7rem;
  letter-spacing: 2px;
  text-transform: uppercase;
  color: var(--gold);
  margin-bottom: 0.5rem;
}}
.masthead h1 {{
  font-family: "Playfair Display", serif;
  font-size: clamp(1.8rem, 4vw, 2.8rem);
  font-weight: 700;
  color: var(--white);
  line-height: 1.2;
  max-width: 720px;
}}
.masthead .subtitle {{
  font-style: italic;
  color: #b0c4de;
  font-size: 1.05rem;
  margin-top: 0.6rem;
}}
.masthead-meta {{
  background: rgba(201,168,76,0.08);
  border: 1px solid rgba(201,168,76,0.25);
  border-radius: 8px;
  padding: 1rem 1.2rem;
  min-width: 220px;
}}
.masthead-meta p {{
  font-family: "JetBrains Mono", monospace;
  font-size: 0.72rem;
  color: #a0b4c8;
  line-height: 1.9;
}}
.masthead-meta strong {{ color: var(--gold2); }}

/* ── Nav ── */
nav {{
  background: var(--navy2);
  position: sticky;
  top: 0;
  z-index: 200;
  border-bottom: 2px solid rgba(201,168,76,0.3);
}}
.nav-inner {{
  max-width: 1100px;
  margin: 0 auto;
  display: flex;
  overflow-x: auto;
  scrollbar-width: none;
}}
.nav-inner a {{
  white-space: nowrap;
  padding: 0.75rem 1.1rem;
  color: #8fafc8;
  text-decoration: none;
  font-family: "JetBrains Mono", monospace;
  font-size: 0.72rem;
  letter-spacing: 0.5px;
  transition: color 0.2s;
  border-bottom: 3px solid transparent;
}}
.nav-inner a:hover {{
  color: var(--gold2);
  border-bottom-color: var(--gold);
}}

/* ── Layout ── */
.page {{
  max-width: 1100px;
  margin: 0 auto;
  padding: 0 1.5rem 4rem;
}}

/* ── Stat ribbon ── */
.stat-ribbon {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 1px;
  background: var(--border);
  margin: 2rem 0;
  border-radius: 10px;
  overflow: hidden;
  box-shadow: var(--shadow);
}}
.stat-cell {{
  background: var(--white);
  padding: 1.4rem 1rem;
  text-align: center;
  transition: background 0.15s;
}}
.stat-cell:hover {{ background: var(--light); }}
.stat-num {{
  font-family: "Playfair Display", serif;
  font-size: 2rem;
  font-weight: 700;
  color: var(--navy);
  line-height: 1;
}}
.stat-cell.danger .stat-num {{ color: var(--red); }}
.stat-cell.gold   .stat-num {{ color: #8b6914; }}
.stat-lbl {{
  font-family: "JetBrains Mono", monospace;
  font-size: 0.68rem;
  letter-spacing: 1px;
  text-transform: uppercase;
  color: var(--muted);
  margin-top: 0.4rem;
}}

/* ── Data note ── */
.data-note {{
  background: #eaf4fb;
  border-left: 4px solid #2471a3;
  border-radius: 0 8px 8px 0;
  padding: 0.9rem 1.2rem;
  font-size: 0.88rem;
  color: #1a3a5c;
  margin: 1.5rem 0;
  font-style: italic;
}}

/* ── Sections ── */
.section {{
  background: var(--white);
  border-radius: 12px;
  padding: 2.5rem 2.8rem;
  margin-bottom: 2rem;
  box-shadow: var(--shadow);
  border: 1px solid var(--border);
  overflow: visible;
}}
.section-label {{
  font-family: "JetBrains Mono", monospace;
  font-size: 0.68rem;
  letter-spacing: 2px;
  text-transform: uppercase;
  color: var(--gold);
  margin-bottom: 0.4rem;
}}
h2 {{
  font-family: "Playfair Display", serif;
  font-size: 1.7rem;
  color: var(--navy);
  border-bottom: 2px solid var(--gold);
  padding-bottom: 0.4rem;
  margin-bottom: 1.2rem;
}}
h3 {{
  font-family: "Playfair Display", serif;
  font-size: 1.15rem;
  color: var(--navy2);
  margin: 1.5rem 0 0.6rem;
}}
p {{ margin-bottom: 0.9rem; text-align: justify; }}
.lead {{ font-size: 1.1rem; line-height: 1.9; color: #2c3e50; }}

/* ── Callout ── */
.callout {{
  border-left: 4px solid var(--navy);
  background: #eef3f8;
  padding: 1rem 1.3rem;
  border-radius: 0 8px 8px 0;
  margin: 1.2rem 0;
  color: #1a3a5c;
}}
.callout.red  {{ border-color: var(--red);  background: #fdf3f2; color: #7b241c; }}
.callout.gold {{ border-color: var(--gold); background: #fdf9ec; color: #6d4c0c; }}
.callout p:last-child {{ margin-bottom: 0; }}

/* ── Chart card ── */
.chart-card {{
  background: var(--chart-bg);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1.5rem 1.5rem 1rem;
  margin: 1.8rem 0;
  box-shadow: 0 2px 8px rgba(0,0,0,0.06);
  overflow: visible;
  position: relative;
}}
.chart-title {{
  font-family: "JetBrains Mono", monospace;
  font-size: 0.72rem;
  letter-spacing: 1px;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.8rem;
}}
.chart-inner {{ width: 100%; overflow: visible; }}

/* Force Plotly SVG layers to not clip hover tooltips */
.js-plotly-plot .main-svg,
.js-plotly-plot .main-svg > .hoverlayer,
.js-plotly-plot svg {{ overflow: visible !important; }}
.js-plotly-plot {{ overflow: visible !important; }}

/* ── Slider ── */
.slider-wrap {{
  margin-top: 1rem;
  padding: 0.8rem 0.5rem 0.3rem;
  border-top: 1px dashed var(--border);
  display: flex;
  align-items: center;
  gap: 1rem;
}}
.slider-label {{
  font-family: "JetBrains Mono", monospace;
  font-size: 0.72rem;
  color: var(--muted);
  white-space: nowrap;
}}
.slider-value {{
  font-family: "JetBrains Mono", monospace;
  font-size: 0.9rem;
  font-weight: bold;
  color: var(--navy);
  min-width: 3.5rem;
  text-align: center;
  background: var(--light);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 0.2rem 0.5rem;
}}
input[type=range] {{
  flex: 1;
  -webkit-appearance: none;
  height: 6px;
  border-radius: 3px;
  background: var(--border);
  cursor: pointer;
  outline: none;
}}
input[type=range]::-webkit-slider-thumb {{
  -webkit-appearance: none;
  width: 18px; height: 18px;
  border-radius: 50%;
  background: var(--navy);
  border: 2px solid var(--gold);
  cursor: pointer;
}}
input[type=range]::-moz-range-thumb {{
  width: 18px; height: 18px;
  border-radius: 50%;
  background: var(--navy);
  border: 2px solid var(--gold);
  cursor: pointer;
  border: none;
}}
.chart-caption {{
  font-size: 0.82rem;
  color: var(--muted);
  font-style: italic;
  margin-top: 0.6rem;
  padding-top: 0.5rem;
  border-top: 1px solid var(--border);
}}

/* ── References ── */
.ref-list {{
  list-style: none;
  padding: 0;
}}
.ref-list li {{
  padding: 0.6rem 0 0.6rem 2rem;
  text-indent: -2rem;
  font-size: 0.9rem;
  border-bottom: 1px solid var(--light);
  line-height: 1.7;
}}

/* ── Footer ── */
footer {{
  background: var(--navy);
  color: #8fafc8;
  text-align: center;
  padding: 2rem 1rem;
  font-family: "JetBrains Mono", monospace;
  font-size: 0.72rem;
  letter-spacing: 0.5px;
  margin-top: 3rem;
}}
footer a {{ color: var(--gold2); text-decoration: none; }}

/* ── Responsive ── */
@media (max-width: 700px) {{
  .masthead-inner {{ grid-template-columns: 1fr; }}
  .section {{ padding: 1.5rem; }}
}}
</style>
</head>
<body>

<!-- ================================================================
     MASTHEAD
================================================================ -->
<header class="masthead">
  <div class="masthead-inner">
    <div class="masthead-left">
      <div class="masthead-badge">POLI3148 &nbsp;|&nbsp; Data Science in Politics and Public Administration &nbsp;|&nbsp; Assignment 1</div>
      <h1>From Revolution to Civil War: A Data-Driven Analysis of Armed Conflict in Sudan, 2019 to 2025</h1>
      <p class="subtitle">Using ACLED event-level data to examine escalation, geography, and civilian harm in Sudan's multiphase crisis</p>
    </div>
    <div class="masthead-meta">
      <p><strong>Student:</strong> Xue Yishan</p>
      <p><strong>University ID:</strong> 3035951404</p>
      <p><strong>Course:</strong> POLI3148</p>
      <p><strong>Data:</strong> ACLED (Retrieved Apr 2026)</p>
      <p><strong>Coverage:</strong> Jan 2019 to Apr 2025</p>
    </div>
  </div>
</header>

<!-- Navigation -->
<nav><div class="nav-inner">
  <a href="#introduction">Introduction</a>
  <a href="#rq1">Conflict Phases</a>
  <a href="#rq2">Geography</a>
  <a href="#rq3">Civilian Targeting</a>
  <a href="#rq4">Actors and Tactics</a>
  <a href="#conclusion">Conclusion</a>
  <a href="#limitations">Limitations</a>
  <a href="#references">References</a>
</div></nav>

<!-- ================================================================
     PAGE CONTENT
================================================================ -->
<div class="page">

<!-- ================================================================
     STAT RIBBON
================================================================ -->
<div class="stat-ribbon">
  <div class="stat-cell"><div class="stat-num">{stats['total_events']:,}</div><div class="stat-lbl">Total Events<br>2019 to 2025</div></div>
  <div class="stat-cell danger"><div class="stat-num">{stats['total_fatalities']:,}</div><div class="stat-lbl">Total Recorded<br>Fatalities</div></div>
  <div class="stat-cell danger"><div class="stat-num">{stats['war_fatalities']:,}</div><div class="stat-lbl">Civil War<br>Fatalities</div></div>
  <div class="stat-cell gold"><div class="stat-num">{stats['vac_events']:,}</div><div class="stat-lbl">Civilian Targeting<br>Events</div></div>
  <div class="stat-cell"><div class="stat-num">{stats['drone_events']:,}</div><div class="stat-lbl">Air and Drone<br>Strikes</div></div>
  <div class="stat-cell danger"><div class="stat-num">{stats['darfur_fatal']:,}</div><div class="stat-lbl">Darfur Region<br>Fatalities</div></div>
</div>

<!-- ================================================================
     SECTION 1: INTRODUCTION
================================================================ -->
<section class="section" id="introduction">
  <div class="section-label">Introduction</div>
  <h2>Sudan at a Crossroads: Understanding a Multiphase Crisis</h2>

  <p>When fighting between Sudan's two most powerful armed factions erupted in Khartoum on April 15, 2023, it set in motion what the United Nations would describe as one of the world's worst humanitarian catastrophes. The Sudan Armed Forces (SAF) and the paramilitary Rapid Support Forces (RSF) — long uneasy partners in governing the country — turned their weapons on each other and, increasingly, on the civilian populations caught between them. Within weeks, the conflict had spread beyond the capital into the Darfur region, the Kordofan states, and eventually across much of Sudan's territory. By early 2025, the United Nations estimated that over ten million people had been internally displaced, the largest internal displacement crisis in the world (ACLED, 2024).</p>

  <p>Yet Sudan's current catastrophe did not materialize suddenly. The country had experienced nearly five years of mounting political turbulence before the first shells fell on Khartoum. A popular revolution in April 2019 toppled the three-decade dictatorship of Omar al-Bashir, opening a fragile transitional period that held genuine promise for democratic reform. The military coup of October 25, 2021, extinguished that promise and returned the country to authoritarian governance, accelerating the accumulation of arms and grievances that would produce the civil war. Understanding what the ACLED data reveals about each phase of this trajectory — and how the phases connect — is the animating purpose of this report.</p>

  <p>This report analyzes Sudan's conflict from January 2019 to April 2025 using event-level data from the Armed Conflict Location and Event Data Project (ACLED), first systematically documented by Raleigh et al. (2010). The dataset contains {stats['total_events']:,} georeferenced events covering battles, civilian targeting, protests, explosions, riots, and strategic developments across Sudan's nineteen states. Three analytical periods are defined by key political turning points: Phase 1, January 2019 to October 2021 (revolution and transition); Phase 2, October 2021 to April 2023 (coup and authoritarian consolidation); and Phase 3, April 2023 to April 2025 (full-scale civil war). All fatality figures represent conservative minima, as ACLED (2024) documents in detail: access constraints, telecommunications blackouts, and the displacement of witness populations all substantially reduce reporting rates.</p>

  <div class="callout">
    <p><strong>RQ1:</strong> How did conflict intensity change across the three political phases of Sudan's crisis from 2019 to 2025?</p>
    <p><strong>RQ2:</strong> How did the geographic distribution of violence shift as the civil war progressed?</p>
    <p><strong>RQ3:</strong> What is the pattern and scale of civilian targeting, and which actors bear responsibility?</p>
    <p><strong>RQ4:</strong> How did armed actor involvement and tactical methods evolve over the course of the conflict?</p>
  </div>

  <div class="data-note">
    <strong>Important note on fatality figures:</strong> ACLED records only deaths directly caused by discrete incidents of political violence. Indirect deaths from famine, disease, or healthcare collapse are excluded. These figures represent a conservative minimum floor. A November 2024 <em>Lancet</em> study estimated over 26,000 violent deaths in Khartoum state alone in the war's first fourteen months — substantially higher than ACLED's national total for the same period (ACLED, 2024).
  </div>

  <h3>Data and Methodology</h3>
  <p>The primary dataset was downloaded from the ACLED Data Export Tool on April 23, 2026, covering all event types in Sudan from January 1, 2019, to April 23, 2025. Event classification follows the ACLED codebook (ACLED, 2023), which distinguishes six main event types and twenty-four sub-event types. The analysis uses Python for data processing and visualization, with all code available in the accompanying Jupyter notebooks. Three analytical periods are defined based on key political turning points: Phase 1 covering January 2019 to October 2021 (revolution and transitional period), Phase 2 covering October 2021 to April 2023 (military coup and consolidation), and Phase 3 covering April 2023 to April 2025 (full-scale civil war). All fatality figures carry the interpretive caveat documented by ACLED (2024): they represent a conservative minimum of direct violent deaths and exclude indirect conflict mortality.</p>
</section>

<!-- ================================================================
     SECTION 2: RQ1 — PHASES
================================================================ -->
<section class="section" id="rq1">
  <div class="section-label">Research Question 1</div>
  <h2>Conflict Intensity Across Three Political Phases</h2>

  <p>Sudan's conflict from 2019 to 2025 divides clearly into three phases defined by political ruptures, each with a distinct intensity profile and dominant mode of violence. Figure 1 presents monthly event counts and fatalities across the full study period, with the two phase boundaries marked. The visual discontinuity at April 2023 is dramatic: monthly events rise from a Phase 2 baseline of roughly 150 to 250 per month to a sustained civil war average exceeding 600 per month, while monthly fatalities increase by an order of magnitude. The {stats['war_fatalities']:,} fatalities recorded in Phase 3 exceed the combined totals of Phases 1 and 2, and the elevated intensity shows no downward trajectory as of the data's April 2025 endpoint.</p>

  <!-- FIGURE 1: Timeline -->
  <div class="chart-card">
    <div class="chart-title">Figure 1. Monthly Conflict Events and Fatalities — Sudan, January 2019 to April 2025</div>
    <div class="chart-inner" id="fig1" style="height:520px;"></div>
    <div class="slider-wrap">
      <span class="slider-label">From:</span>
      <input type="range" id="sl1"  min="2019" max="2025" value="2019" step="1">
      <span id="sl1-val" class="slider-val">2019</span>
      <span class="slider-label" style="margin-left:1rem;">To:</span>
      <input type="range" id="sl1b" min="2019" max="2025" value="2025" step="1">
      <span id="sl1b-val" class="slider-val">2025</span>
    </div>
    <div class="chart-caption">Left axis (blue): total conflict events per month. Right axis (red): total recorded fatalities per month. Coloured backgrounds indicate the three analytical phases. Dashed vertical lines mark the October 2021 coup and the April 2023 civil war outbreak. Use the sliders to zoom into any sub-period.</div>
  </div>

  <p>Phase 1 (January 2019 to October 2021) is defined by high protest activity and comparatively contained political violence. The overthrow of al-Bashir in April 2019 opened a period of civic mobilization in which demonstrations and sit-ins were widespread, reflecting genuine popular pressure for democratic civilian governance (International Crisis Group, 2019). Fatalities during this phase, while not trivial, were driven primarily by security force responses to protesters and by persistent intercommunal violence in Darfur, where pastoral and farming communities had long competed for resources under dynamics that De Waal (2015) describes as a "political marketplace" in which armed actors compete for resource flows from the political center. These Darfur tensions, rooted in the Janjaweed militia mobilization of the early 2000s documented by Flint and De Waal (2008), recur throughout all three phases as a structural feature of Sudan's conflict landscape.</p>

  <p>Phase 2 (October 2021 to April 2023) begins with the military coup that dissolved the transitional government and returned full power to the SAF under General Abdel Fattah al-Burhan (International Crisis Group, 2021). The coup suppressed protest activity as security forces used lethal force against demonstrations, and it critically accelerated the consolidation of rival armed power in the SAF and the RSF under Mohamed Hamdan Dagalo — without the civilian institutional constraints that might have managed their competition peacefully. The ACLED data shows a modest but sustained increase in both events and fatalities relative to Phase 1, reflecting both the protest suppression and continued Darfur violence. The political and organizational conditions for large-scale war were being assembled throughout this phase.</p>

  <p>Figure 2 disaggregates events by type for each year, revealing the compositional shift across phases. In 2019 and 2020, protests dominate the event count, accounting for over half of all recorded events. By 2023 and 2024, battles and violence against civilians jointly dominate both event counts and associated fatalities. This shift in event-type composition is analytically important: it marks not merely an increase in violence but a qualitative transformation in the nature of Sudan's conflict — from a civic-political contest to a full military confrontation with systematic civilian harm.</p>

  <!-- FIGURE 2: Event type by year -->
  <div class="chart-card">
    <div class="chart-title">Figure 2. Conflict Events by Type and Year — Sudan, 2019 to 2025</div>
    <div class="chart-inner" id="fig2" style="height:420px;"></div>
    <div class="slider-wrap">
      <span class="slider-label">Year:</span>
      <input type="range" id="sl2" min="2019" max="2025" value="2023" step="1">
      <span id="sl2-val" class="slider-val">2023</span>
    </div>
    <div class="chart-caption">Grouped bar chart showing events (left axis) and fatalities (right axis) for each of ACLED's six event-type categories in the selected year. The slider allows year-by-year comparison. Note the shift from protest-dominated (2019–2020) to battle-dominated (2023–2024) composition.</div>
  </div>
</section>

<!-- ================================================================
     SECTION 3: RQ2 — GEOGRAPHY
================================================================ -->
<section class="section" id="rq2">
  <div class="section-label">Research Question 2</div>
  <h2>The Geographic Spread of Violence</h2>

  <p>One of the defining features of Sudan's civil war is its spatial evolution from an urban conflict centered on Khartoum into a near-national war that has drawn in regions with no direct stake in the original SAF-RSF rivalry. Figure 3 maps the geographic distribution of all conflict events during the civil war phase, with point size representing event frequency at each location. The map reveals simultaneous conflict presence across Khartoum state, all five Darfur states, and expanding zones in Kordofan and the Nile corridor states — a spatial footprint that distinguishes this conflict from previous Sudanese crises that were largely confined to the western and southern periphery.</p>

  <!-- FIGURE 3: Map -->
  <div class="chart-card">
    <div class="chart-title">Figure 3. Geographic Distribution of Conflict Events by Type — Civil War Phase</div>
    <div class="chart-inner" id="fig3" style="height:600px;"></div>
    <div class="slider-wrap">
      <span class="slider-label">Year:</span>
      <input type="range" id="sl3" min="2023" max="2025" value="2023" step="1">
      <span id="sl3-val" class="slider-val">2023</span>
    </div>
    <div class="chart-caption">Each point is a georeferenced conflict event, colored by ACLED event type. Point size reflects the number of events at each location. Use the year slider to observe how the conflict's spatial footprint expanded between 2023 and 2025. Hover over points for location, event type, and fatality details.</div>
  </div>

  <p>The civil war erupted first in Khartoum state, which accounts for {stats['khartoum_fatal']:,} recorded fatalities over the civil war period. The capital's dense urban environment became an active battlefield almost immediately, with fighting reported in residential neighborhoods across Omdurman, Khartoum North, and central Khartoum. Both sides deployed heavy weaponry in civilian-populated areas, generating among the highest urban casualty concentrations of any active conflict in 2023–2024 (International Crisis Group, 2023). From late April 2023, violence simultaneously erupted in West Darfur, where RSF-aligned Arab militias conducted systematic attacks against the Massalit community in El Geneina. The RSF's pre-existing organizational presence in Darfur — rooted in its origins from the Janjaweed militia formations of the early 2000s (Flint &amp; De Waal, 2008) — gave it a structural first-mover advantage that enabled rapid territorial control across all five Darfur states. The Darfur region ultimately accounts for {stats['darfur_fatal']:,} recorded fatalities during the civil war period, making it the single most lethal zone in the dataset.</p>

  <p>Figure 4 shows the zone-level breakdown of fatalities by year, making the geographic shift over time explicit. In 2023, Khartoum and Darfur share roughly equal fatality burdens, reflecting the conflict's dual opening fronts. By 2024, Darfur's share grows substantially as the RSF consolidates control over Khartoum state and turns operational attention to the south and west. The Kordofan region and a residual category of other states emerge as increasingly significant conflict theaters in 2024 and 2025, reflecting the RSF's advance into Al Jazirah (Gezira) state in November 2023 and subsequent operations in White Nile and Sennar states. This geographic diffusion demonstrates that the conflict has moved beyond a bilateral urban contest into a broad territorial war with no settled front lines, drawing in regions that had minimal conflict presence before April 2023.</p>

  <!-- FIGURE 4: Zone fatalities -->
  <div class="chart-card">
    <div class="chart-title">Figure 4. Conflict Events and Fatalities by Geographic Zone — Selected Year</div>
    <div class="chart-inner" id="fig4" style="height:400px;"></div>
    <div class="slider-wrap">
      <span class="slider-label">Year:</span>
      <input type="range" id="sl4" min="2019" max="2025" value="2023" step="1">
      <span id="sl4-val" class="slider-val">2023</span>
    </div>
    <div class="chart-caption">Grouped bar chart showing events (left axis) and fatalities (right axis) for each conflict zone in the selected year. Khartoum, Darfur, Kordofan, and Other states are compared. The slider reveals the shifting geographic balance of the conflict across years.</div>
  </div>

  <!-- FIGURE 5: State pre-war vs civil war -->
  <div class="chart-card">
    <div class="chart-title">Figure 5. Conflict Events by State — Top 15 States, Pre-war vs Civil War Phase</div>
    <div class="chart-inner" id="fig9" style="height:520px;"></div>
    <div class="chart-caption">Horizontal stacked bars compare total conflict events in Sudan's fifteen most affected states across the pre-war period (Phases 1 and 2 combined) and the civil war (Phase 3). States such as Al Jazirah, Sennar, and White Nile show near-zero pre-war conflict and substantial civil war totals, illustrating the conflict's territorial expansion.</div>
  </div>

  <p>Figure 5 provides the most direct evidence of how the civil war transformed states that had previously been peripheral to Sudan's conflicts. Al Jazirah, Sennar, and White Nile — states in central Sudan that recorded minimal conflict during Phases 1 and 2 — appear as active conflict zones in the civil war column. This is not an artifact of reporting or data collection: these states entered the conflict as the RSF advanced beyond its original western strongholds, leveraging pre-positioned logistics and allied militia networks rather than a conventional front-line military advance (International Crisis Group, 2023).</p>
</section>

<!-- ================================================================
     SECTION 4: RQ3 — CIVILIANS
================================================================ -->
<section class="section" id="rq3">
  <div class="section-label">Research Question 3</div>
  <h2>The Scale and Pattern of Civilian Targeting</h2>

  <p>ACLED records {stats['vac_events']:,} events classified as violence against civilians in the full dataset, producing {stats['vac_fatalities']:,} recorded fatalities in this category. These figures are not incidental byproducts of combat: they reflect a pattern of deliberate civilian targeting that constitutes a persistent structural feature of the conflict rather than episodic excess. Figure 6 illustrates the event-type composition of civil war violence. The 21 percent share attributable to Violence against civilians is striking in context — it is roughly equal in frequency to Strategic developments, a category tracking territorial gains and group reorganizations. The negligible share of Protests underscores how completely the civil war has displaced civic mobilization as a mode of political contestation: the same population that mounted mass demonstrations in 2019 is now primarily a target rather than an actor.</p>

  <!-- FIGURE 6: Event type donut -->
  <div class="chart-card">
    <div class="chart-title">Figure 6. Event Type Composition — Civil War Phase (April 2023 to April 2025)</div>
    <div class="chart-inner" id="fig12" style="height:420px;"></div>
    <div class="chart-caption">Donut chart showing the share of each ACLED event type among all civil war events. Battles (32%) and Explosions/Remote violence (24%) together account for over half of recorded events, confirming the conventional military character of the SAF-RSF confrontation. Violence against civilians (21%) constitutes a substantial and persistent share. Hover for absolute counts and fatality totals.</div>
  </div>

  <p>Figure 7 disaggregates violence against civilians by perpetrator for the civil war period. RSF forces are consistently associated with the largest share of recorded civilian fatalities, particularly in 2023 and 2024. The pattern in Darfur closely mirrors the Janjaweed atrocities documented during the 2003 to 2005 conflict: systematic attacks on farming and non-Arab communities, looting, sexual violence, and forced displacement (Flint &amp; De Waal, 2008; Human Rights Watch, 2023). Communal militias allied with the RSF amplify this violence, particularly in North and West Darfur, adding ethnic dimensions to what the principal SAF-RSF confrontation initially framed as a military competition. The SAF's contribution to civilian harm takes a qualitatively different form: air and drone strikes on populated areas in Khartoum, El Fasher, and Darfur state capitals. ACLED records {stats['drone_events']:,} air and drone strike events during the civil war period, a significant share of which resulted in civilian casualties (Human Rights Watch, 2023; ACLED, 2024). This tactical divergence is analytically important — the two principal belligerents harm civilians through structurally different mechanisms, with distinct implications for accountability and protection frameworks.</p>

  <!-- FIGURE 7: VAC by actor -->
  <div class="chart-card">
    <div class="chart-title">Figure 7. Violence Against Civilians — Events and Fatalities by Perpetrator, Selected Year</div>
    <div class="chart-inner" id="fig5" style="height:440px;"></div>
    <div class="slider-wrap">
      <span class="slider-label">Year:</span>
      <input type="range" id="sl5" min="2019" max="2025" value="2023" step="1">
      <span id="sl5-val" class="slider-val">2023</span>
    </div>
    <div class="chart-caption">Butterfly chart showing the top actors by violence-against-civilians events (left panel) and fatalities (right panel) for the selected year. The RSF and communal militias consistently dominate the fatality panel. The SAF appears more prominently in the events panel through air strike events. Use the slider to compare across years.</div>
  </div>

  <div class="callout">
    <p><strong>Underreporting caveat:</strong> Civilian targeting — particularly sexual violence and killings in remote areas — is the most severely undercounted category in ACLED Sudan data. Internet blackouts covering much of Sudan during the civil war, witness displacement, and the insecurity facing local journalists and monitors mean that the figures presented here likely capture only a fraction of actual civilian harm. A November 2024 <em>Lancet</em> study estimated over 26,000 violent deaths in Khartoum state alone in the war's first fourteen months — substantially higher than ACLED's national figure for the same period (ACLED, 2024).</p>
  </div>
</section>

<!-- ================================================================
     SECTION 5: RQ4 — ACTORS & TACTICS
================================================================ -->
<section class="section" id="rq4">
  <div class="section-label">Research Question 4</div>
  <h2>Actor Involvement and Tactical Evolution</h2>

  <p>Sudan's civil war is at its core a confrontation between the SAF and RSF, two institutions that emerged from the same state security apparatus but developed divergent organizational cultures and geographic bases. Understanding the conflict requires disaggregating actor behavior, tracking how tactical patterns evolve over time, and accounting for the growing involvement of third-party armed groups that have progressively been drawn into the fighting. Figure 8 provides an overview of actor-level events and fatalities during the civil war, establishing the relative scale of each actor's involvement before examining them in detail.</p>

  <!-- FIGURE 8: Actor overview -->
  <div class="chart-card">
    <div class="chart-title">Figure 8. Conflict Events and Fatalities by Actor — Civil War Phase, Selected Year</div>
    <div class="chart-inner" id="fig6" style="height:460px;"></div>
    <div class="slider-wrap">
      <span class="slider-label">Year:</span>
      <input type="range" id="sl6" min="2023" max="2025" value="2023" step="1">
      <span id="sl6-val" class="slider-val">2023</span>
    </div>
    <div class="chart-caption">Butterfly chart showing civil war events (left) and fatalities (right) by actor for the selected year. SAF and RSF together account for the majority of civil war activity, but communal militias and other armed groups represent a meaningful third dimension. The slider allows year-by-year comparison of actor prominence.</div>
  </div>

  <p>The SAF entered the war with formal command of Sudan's air force and conventional military structure. Facing early and significant territorial losses in Khartoum — where RSF forces seized strategic installations within days of the war's outbreak — the SAF increasingly relied on airpower as a force multiplier. Air and drone strikes grew substantially from late 2023 onward, documented in Khartoum, El Fasher, and multiple Darfur state capitals. This tactical escalation reflects a pattern identified in other contemporary civil wars where state forces facing well-organized non-state adversaries compensate for ground disadvantages through aerial bombardment, often at significant cost to civilian populations in contested urban areas (De Waal, 2015). The RSF's conflict profile is structurally different: high event counts across geographically dispersed locations, consistent with a strategy of rapid territorial seizure and control of population centers rather than fixed front-line defense. RSF-associated events include a disproportionate share of civilian targeting, looting, and abduction events, reflecting the predatory organizational incentive structures that Flint and De Waal (2008) first identified in the Janjaweed's conduct during the 2003–2005 Darfur conflict.</p>

  <p>Figure 9 makes the SAF-RSF tactical contrast analytically precise. RSF-attributed fatalities are concentrated in Violence against civilians and Battles, reflecting its combined strategy of territorial conquest and civilian predation. SAF-attributed fatalities are more heavily concentrated in Explosions and Remote violence, reflecting airpower reliance. Critically, neither actor confines its harm to combatants: both generate substantial civilian fatality records, with RSF's share of violence-against-civilians events substantially larger in absolute terms (International Crisis Group, 2023; Human Rights Watch, 2023). Beyond the SAF-RSF dyad, Arab militias allied with the RSF perpetrated some of the conflict's most egregious civilian targeting in Darfur, including mass killings of the Massalit community documented by Human Rights Watch (2023). Armed groups such as the SPLM-N factions in South Kordofan and the Darfur Joint Forces — initially aligned with neither principal belligerent — have progressively been drawn into the conflict as it expanded geographically (International Crisis Group, 2023). The involvement of these additional actors substantially complicates any bilateral negotiated settlement and adds ethnic and regional dimensions to what began as a competition between military commanders.</p>

  <!-- FIGURE 9: SAF vs RSF -->
  <div class="chart-card">
    <div class="chart-title">Figure 9. SAF vs RSF — Fatalities by Event Type, Civil War Phase</div>
    <div class="chart-inner" id="fig15" style="height:430px;"></div>
    <div class="chart-caption">Grouped bar chart comparing total recorded fatalities attributable to SAF and RSF across each ACLED event-type category during the civil war. RSF fatalities peak in Battles and Violence against civilians; SAF fatalities peak in Explosions/Remote violence. Hover for exact figures per category.</div>
  </div>
</section>

<!-- ================================================================
     SECTION 6: CONCLUSION
================================================================ -->
<section class="section" id="conclusion">
  <div class="section-label">Conclusion</div>
  <h2>Sudan's Crisis in Data: Four Key Findings</h2>

  <p>This report has used ACLED event-level data to trace Sudan's conflict arc across three political phases and four analytical dimensions. Four findings warrant emphasis as the central analytical contributions.</p>

  <p>First, the April 2023 outbreak represents a fundamental structural break — not a point on a continuum. The Phase 3 fatality and event totals are categorically different from the preceding phases, and the elevated intensity sustains rather than subsides. The institutional collapse produced by the 2021 coup, which simultaneously removed civilian constraints on SAF-RSF competition and deprived the political system of any mechanism for managing their rivalry, is the proximate cause of this discontinuity (International Crisis Group, 2021).</p>

  <p>Second, the war's geographic evolution follows a deliberate military logic shaped by the RSF's organizational inheritance. The RSF's pre-existing networks in Darfur enabled rapid territorial gains outside Khartoum; its subsequent expansion into Kordofan and the Nile corridor states indicates a conflict that has moved from urban to territorial, with Darfur accounting for the largest recorded fatality share at {stats['darfur_fatal']:,} deaths over the civil war period.</p>

  <p>Third, civilian targeting is a structural feature of this conflict, not an aberration. The scale, geographic distribution, and actor-level patterns of violence-against-civilians events demonstrate that civilian harm is in many cases strategic rather than incidental — a calculated instrument of territorial control and ethnic violence, particularly in Darfur (Flint &amp; De Waal, 2008; Human Rights Watch, 2023).</p>

  <p>Fourth, the conflict has become multi-actor and multi-front in ways that significantly complicate any resolution pathway. The SAF-RSF confrontation is analytically distinct from the ethnic militia violence in Darfur, the rebel group involvement in Kordofan, and the communal violence in the Nile corridor states. Each of these sub-conflicts has its own actors, grievances, and dynamics — and each will require its own political solution. The ACLED data, as of April 2025, reveals no trajectory toward de-escalation in any of these dimensions.</p>
</section>

<!-- ================================================================
     SECTION 7: LIMITATIONS
================================================================ -->
<section class="section" id="limitations">
  <div class="section-label">Limitations</div>
  <h2>Limitations of the Analysis</h2>

  <p><strong>Fatality undercount:</strong> ACLED fatality figures for Sudan represent a conservative minimum that excludes indirect conflict deaths from disease, malnutrition, and healthcare collapse. ACLED (2024) documents in detail how access constraints, telecommunications blackouts, and witness displacement suppress reporting rates. Independent mortality estimates substantially exceed ACLED figures for the same periods.</p>

  <p><strong>Geographic reporting bias:</strong> Events in remote or inaccessible areas are systematically less likely to be captured than events in better-connected locations, introducing a bias toward urban centers and areas with functioning communications infrastructure. Violence in remote Darfur and Kordofan localities is likely understated relative to Khartoum.</p>

  <p><strong>Actor attribution uncertainty:</strong> In fluid combat environments, distinguishing SAF from RSF and from affiliated militias is analytically difficult. ACLED coders make best-effort attributions, but the actor labels carry uncertainty particularly for events in areas with multiple active armed groups operating simultaneously.</p>
</section>

<!-- ================================================================
     SECTION 8: REFERENCES
================================================================ -->
<section class="section" id="references">
  <div class="section-label">References</div>
  <h2>References</h2>
  <ul class="ref-list">
    <li>ACLED. (2023). <em>ACLED codebook</em>. Armed Conflict Location and Event Data Project. https://acleddata.com/acleddatanew/wp-content/uploads/dlm_uploads/2023/06/ACLED_Codebook_2023.pdf</li>
    <li>ACLED. (2024). <em>How to interpret ACLED's fatality records in Sudan</em>. Armed Conflict Location and Event Data Project. https://acleddata.com/methodology/how-interpret-acleds-fatality-records-sudan</li>
    <li>De Waal, A. (2015). <em>The real politics of the Horn of Africa: Money, war and the business of power</em>. Polity Press.</li>
    <li>Flint, J., &amp; De Waal, A. (2008). <em>Darfur: A new history of a long war</em> (2nd ed.). Zed Books.</li>
    <li>Human Rights Watch. (2023). World report 2024: Sudan events of 2023. Human Rights Watch. https://www.hrw.org/world-report/2024/country-chapters/sudan</li>
    <li>International Crisis Group. (2019, October 28). <em>Safeguarding Sudan's revolution</em> (Africa Report No. 281). International Crisis Group. https://www.crisisgroup.org/africa/horn-africa/sudan/281-safeguarding-sudans-revolution</li>
    <li>International Crisis Group. (2023, July 21). Time to try again to end Sudan's war. International Crisis Group. https://www.crisisgroup.org/africa/horn-africa/sudan/time-try-again-end-sudans-war</li>
    <li>International Crisis Group. (2023b, September 7). A race against time to halt Sudan's collapse (Africa Briefing No. 190). International Crisis Group. https://www.crisisgroup.org/brf/africa/horn-africa/sudan/b190-race-against-time-halt-sudans-collapse</li>
    <li>Raleigh, C., Linke, A., Hegre, H., &amp; Karlsen, J. (2010). Introducing ACLED: An armed conflict location and event dataset. <em>Journal of Peace Research</em>, <em>47</em>(5), 651–660. https://doi.org/10.1177/0022343310378914</li>
  </ul>
</section>

</div><!-- end .page -->

<footer>
  POLI3148: Data Science in Politics and Public Administration &nbsp;|&nbsp; Xue Yishan (3035951404) &nbsp;|&nbsp;
  Data: <a href="https://acleddata.com" target="_blank">ACLED</a> &nbsp;|&nbsp; Retrieved April 23, 2026
</footer>

<!-- ================================================================
     DATA + JAVASCRIPT
================================================================ -->
<script>
const DATA = {DATA_JSON};

// ── Colour palettes ──────────────────────────────────────────────────────────
const TYPE_COLORS = {{
  "Battles":                    "#1a5276",
  "Violence against civilians": "#c0392b",
  "Protests":                   "#27ae60",
  "Riots":                      "#e67e22",
  "Explosions/Remote violence": "#8e44ad",
  "Strategic developments":     "#7f8c8d"
}};
const ZONE_COLORS = {{
  "Khartoum":        "#2471a3",
  "Darfur Region":   "#e74c3c",
  "Kordofan Region": "#d4ac0d",
  "Other":           "#7fb3d3"
}};
const ACTOR_COLORS = {{
  "SAF":                        "#1a5276",
  "RSF":                        "#c0392b",
  "SPLM-N":                     "#27ae60",
  "Communal Militia (Darfur)":  "#8e44ad",
  "Other Armed Group":          "#95a5a6",
  "Protesters":                 "#2ecc71",
  "Police":                     "#e67e22"
}};

const PLOTLY_LAYOUT = {{
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor:  "#fdfaf4",
  font: {{ family: "Source Serif 4, Georgia, serif", size: 12, color: "#1a1a1a" }},
  margin: {{ t: 30, b: 70, l: 70, r: 90 }},
  legend: {{ bgcolor: "rgba(255,255,255,0.9)", bordercolor: "#d4c9b0", borderwidth: 1,
             x: 1, y: 1, xanchor: "right" }},
  hoverlabel: {{ bgcolor: "#0f2a45", font: {{ color: "#fff", size: 12 }}, bordercolor: "#c9a84c", namelength: -1 }},
}};

// ── Helpers ──────────────────────────────────────────────────────────────────
function getYears() {{ return DATA.years; }}
function filterByYear(arr, yr) {{ return arr.filter(d => d.year === yr); }}
function filterByYearRange(arr, y1, y2) {{ return arr.filter(d => d.year >= y1 && d.year <= y2); }}

function sliderSetup(id, displayId, onUpdate) {{
  const sl = document.getElementById(id);
  const vl = document.getElementById(displayId);
  sl.addEventListener("input", () => {{ vl.textContent = sl.value; onUpdate(); }});
  vl.textContent = sl.value;
}}

// ── FIGURE 1: Timeline ───────────────────────────────────────────────────────
function drawFig1() {{
  const y1 = parseInt(document.getElementById("sl1").value);
  const y2 = parseInt(document.getElementById("sl1b").value);
  const d  = filterByYearRange(DATA.monthly, Math.min(y1,y2), Math.max(y1,y2));

  const phases = [
    {{ x0:"2019-01", x1:"2021-10", color:"rgba(174,214,241,0.35)", name:"Phase 1: Revolution" }},
    {{ x0:"2021-10", x1:"2023-04", color:"rgba(253,235,208,0.4)",  name:"Phase 2: Military Rule" }},
    {{ x0:"2023-04", x1:"2025-05", color:"rgba(250,219,216,0.4)",  name:"Phase 3: Civil War" }},
  ];

  const shapes = phases.map(p => ({{
    type:"rect", xref:"x", yref:"paper",
    x0:p.x0, x1:p.x1, y0:0, y1:1,
    fillcolor:p.color, line:{{width:0}}, layer:"below"
  }}));
  shapes.push(
    {{ type:"line", xref:"x", yref:"paper", x0:"2021-10", x1:"2021-10", y0:0, y1:1,
       line:{{color:"#d4ac0d", width:1.5}} }},
    {{ type:"line", xref:"x", yref:"paper", x0:"2023-04", x1:"2023-04", y0:0, y1:1,
       line:{{color:"#c0392b", width:2}} }}
  );

  const traces = [
    {{
      x: d.map(r=>r.ym), y: d.map(r=>r.events),
      name:"Events", type:"scatter", mode:"lines",
      line:{{color:"#1a5276", width:2}},
      fill:"tozeroy", fillcolor:"rgba(26,82,118,0.15)",
      yaxis:"y1",
      hovertemplate:"<b>%{{x}}</b><br>Events: %{{y:,}}<extra></extra>"
    }},
    {{
      x: d.map(r=>r.ym), y: d.map(r=>r.fatalities),
      name:"Fatalities", type:"scatter", mode:"lines",
      line:{{color:"#c0392b", width:2}},
      fill:"tozeroy", fillcolor:"rgba(192,57,43,0.15)",
      yaxis:"y2",
      hovertemplate:"<b>%{{x}}</b><br>Fatalities: %{{y:,}}<extra></extra>"
    }}
  ];

  const layout = Object.assign({{}}, PLOTLY_LAYOUT, {{
    shapes: shapes,
    xaxis: {{ title:"Month", tickangle:-30 }},
    yaxis:  {{ title:"Events per Month", side:"left", tickformat:",d", nticks:8 }},
    yaxis2: {{ title:{{ text:"Fatalities per Month", standoff:10 }}, side:"right", overlaying:"y",
               tickformat:",d", nticks:8, automargin:true }},
    legend: {{ orientation:"h", x:0.5, y:-0.28, xanchor:"center", yanchor:"top",
               bgcolor:"rgba(255,255,255,0.9)", bordercolor:"#d4c9b0", borderwidth:1 }},
    margin: {{ t:40, b:120, l:75, r:150 }},
    annotations: [
      {{ xref:"x", yref:"paper", x:"2019-09", y:0.88, text:"Phase 1", showarrow:false,
         font:{{color:"#1a4f72", size:11, weight:"bold"}},
         bgcolor:"rgba(255,255,255,0.6)", borderpad:3 }},
      {{ xref:"x", yref:"paper", x:"2022-03", y:0.88, text:"Phase 2", showarrow:false,
         font:{{color:"#784212", size:11, weight:"bold"}},
         bgcolor:"rgba(255,255,255,0.6)", borderpad:3 }},
      {{ xref:"x", yref:"paper", x:"2024-01", y:0.08, text:"Phase 3", showarrow:false,
         font:{{color:"#922b21", size:11, weight:"bold"}},
         bgcolor:"rgba(255,255,255,0.65)", borderpad:3 }},
    ],
    hovermode:"x unified"
  }});

  Plotly.react("fig1", traces, layout, {{responsive:true, displayModeBar:false}});
}}

sliderSetup("sl1",  "sl1-val",  drawFig1);
sliderSetup("sl1b", "sl1b-val", drawFig1);

// ── FIGURE 2: Events by type per year ────────────────────────────────────────
function drawFig2() {{
  const yr  = parseInt(document.getElementById("sl2").value);
  const raw = filterByYear(DATA.by_type_year, yr);
  const types = ["Battles","Violence against civilians","Protests","Riots",
                 "Explosions/Remote violence","Strategic developments"];
  const traces = [
    {{
      x: raw.map(r=>r.event_type), y: raw.map(r=>r.events),
      name:"Events", type:"bar",
      marker:{{ color: raw.map(r=>TYPE_COLORS[r.event_type] || "#95a5a6") }},
      hovertemplate:"<b>%{{x}}</b><br>Year: "+yr+"<br>Events: %{{y:,}}<br>Fatalities: %{{customdata:,}}<extra></extra>",
      customdata: raw.map(r=>r.fatalities),
      yaxis:"y1"
    }},
    {{
      x: raw.map(r=>r.event_type), y: raw.map(r=>r.fatalities),
      name:"Fatalities", type:"bar",
      marker:{{ color: raw.map(r=>TYPE_COLORS[r.event_type] || "#95a5a6"), opacity:0.45 }},
      hovertemplate:"<b>%{{x}}</b><br>Fatalities: %{{y:,}}<extra></extra>",
      yaxis:"y2"
    }}
  ];
  const layout = Object.assign({{}}, PLOTLY_LAYOUT, {{
    barmode:"group",
    xaxis:{{ title:"Event Type", tickangle:-20 }},
    yaxis: {{ title:"Number of Events", tickformat:",d" }},
    yaxis2:{{ title:"Fatalities", side:"right", overlaying:"y", tickformat:",d" }},
    legend: {{ orientation:"h", x:0.5, y:-0.35, xanchor:"center", yanchor:"top",
               bgcolor:"rgba(255,255,255,0.9)", bordercolor:"#d4c9b0", borderwidth:1 }},
    margin: {{ t:40, b:130, l:70, r:90 }},
    title:{{ text:"Year: "+yr, font:{{size:14, color:"#0f2a45"}} }}
  }});
  Plotly.react("fig2", traces, layout, {{responsive:true, displayModeBar:false}});
}}
sliderSetup("sl2","sl2-val",drawFig2);

// ── FIGURE 3: Dot Map ─────────────────────────────────────────────────────────
function drawFig3() {{
  const yr  = parseInt(document.getElementById("sl3").value);
  const raw = filterByYear(DATA.scatter, yr);
  const types = [...new Set(raw.map(r=>r.event_type))];

  const traces = types.map(t => {{
    const sub = raw.filter(r=>r.event_type===t);
    return {{
      type:"scattergeo",
      mode:"markers",
      lat: sub.map(r=>r.latitude),
      lon: sub.map(r=>r.longitude),
      name: t,
      marker:{{
        size: sub.map(r=>Math.max(4, Math.sqrt(r.count+1)*3.5)),
        color: TYPE_COLORS[t] || "#95a5a6",
        opacity:0.7,
        line:{{width:0}}
      }},
      text: sub.map(r=>`<b>${{r.location}}</b>, ${{r.admin1}}<br>Type: ${{r.event_type}}<br>Events: ${{r.count}}<br>Fatalities: ${{r.fatalities}}`),
      hoverinfo:"text"
    }};
  }});

  // Size legend: invisible dummy traces to show what circle sizes mean
  const sizeLegendDefs = [
    {{ count:1,  label:"1 event" }},
    {{ count:10, label:"10 events" }},
    {{ count:50, label:"50 events" }},
  ];
  const sizeLegendTraces = sizeLegendDefs.map(d => ({{
    type:"scattergeo", mode:"markers",
    lat:[null], lon:[null],
    name: d.label,
    legendgroup: "size",
    legendgrouptitle: d.label === "1 event" ? {{text:"● Circle size"}} : {{}},
    marker:{{
      size: Math.max(4, Math.sqrt(d.count+1)*3.5),
      color:"#555", opacity:0.75, line:{{width:0}}
    }},
    showlegend:true,
    hoverinfo:"none"
  }}));

  const layout = Object.assign({{}}, PLOTLY_LAYOUT, {{
    geo:{{
      scope:"africa",
      center:{{lat:16, lon:30}},
      projection:{{type:"mercator", scale:4}},
      showland:true, landcolor:"#f0ebe0",
      showocean:true, oceancolor:"#d6e8f5",
      showrivers:true, rivercolor:"#a9c9e0",
      showcountries:true, countrycolor:"#8b8070",
      showlakes:true, lakecolor:"#d6e8f5",
      bgcolor:"rgba(0,0,0,0)"
    }},
    margin:{{t:30,b:0,l:0,r:0}},
    title:{{ text:"Year: "+yr+" — Point size = event count at location", font:{{size:13, color:"#0f2a45"}} }},
    legend:{{ x:0, y:1, bgcolor:"rgba(255,255,255,0.88)", bordercolor:"#d4c9b0", borderwidth:1 }}
  }});
  Plotly.react("fig3", traces.concat(sizeLegendTraces), layout, {{responsive:true, displayModeBar:false}});
}}
sliderSetup("sl3","sl3-val",drawFig3);

// ── FIGURE 4: Zone breakdown by year ─────────────────────────────────────────
function drawFig4() {{
  const yr   = parseInt(document.getElementById("sl4").value);
  const raw  = filterByYear(DATA.by_zone_year, yr);
  const zones = ["Khartoum","Darfur Region","Kordofan Region","Other"];

  const traces = zones.map(z => {{
    const row = raw.find(r=>r.conflict_zone===z) || {{events:0, fatalities:0}};
    return {{
      x:[z], y:[row.fatalities],
      name:z, type:"bar",
      marker:{{ color:ZONE_COLORS[z] }},
      hovertemplate:"<b>"+z+"</b><br>Year: "+yr+"<br>Fatalities: %{{y:,}}<br>Events: "+row.events+"<extra></extra>"
    }};
  }});

  const layout = Object.assign({{}}, PLOTLY_LAYOUT, {{
    barmode:"group",
    xaxis:{{ title:"Conflict Zone" }},
    yaxis:{{ title:"Recorded Fatalities", tickformat:",d" }},
    title:{{ text:"Zone Fatalities — Year: "+yr, font:{{size:13}} }},
    margin: {{ t:40, b:70, l:75, r:90 }},
    showlegend:false
  }});
  Plotly.react("fig4", traces, layout, {{responsive:true, displayModeBar:false}});
}}
sliderSetup("sl4","sl4-val",drawFig4);

// ── FIGURE 5: VAC by actor ────────────────────────────────────────────────────
function drawFig5() {{
  const yr  = parseInt(document.getElementById("sl5").value);
  const raw = filterByYear(DATA.vac_actor, yr)
               .sort((a,b)=>b.fatalities-a.fatalities).slice(0,8);

  const traces = [
    {{
      y: raw.map(r=>r.actor1_simplified),
      x: raw.map(r=>r.fatalities),
      type:"bar", orientation:"h", name:"Fatalities",
      marker:{{ color: raw.map(r=>ACTOR_COLORS[r.actor1_simplified] || "#95a5a6") }},
      hovertemplate:"<b>%{{y}}</b><br>Fatalities: %{{x:,}}<br>Events: %{{customdata:,}}<extra></extra>",
      customdata: raw.map(r=>r.events),
      xaxis:"x1"
    }},
    {{
      y: raw.map(r=>r.actor1_simplified),
      x: raw.map(r=>r.events),
      type:"bar", orientation:"h", name:"Events",
      marker:{{ color: raw.map(r=>ACTOR_COLORS[r.actor1_simplified] || "#95a5a6"), opacity:0.4 }},
      hovertemplate:"<b>%{{y}}</b><br>Events: %{{x:,}}<extra></extra>",
      xaxis:"x2"
    }}
  ];

  const layout = Object.assign({{}}, PLOTLY_LAYOUT, {{
    barmode:"overlay",
    xaxis: {{ title:"Fatalities", side:"bottom", domain:[0,0.5], tickformat:",d" }},
    xaxis2:{{ title:"Events",    side:"bottom", domain:[0.55,1], tickformat:",d" }},
    yaxis: {{ title:"Actor" }},
    legend: {{ orientation:"h", x:0.5, y:-0.22, xanchor:"center", yanchor:"top",
               bgcolor:"rgba(255,255,255,0.9)", bordercolor:"#d4c9b0", borderwidth:1 }},
    title:{{ text:"Violence Against Civilians by Perpetrator — Year: "+yr, font:{{size:13}} }},
    margin:{{ l:200, t:40, b:110, r:20 }}
  }});
  Plotly.react("fig5", traces, layout, {{responsive:true, displayModeBar:false}});
}}
sliderSetup("sl5","sl5-val",drawFig5);

// ── FIGURE 6: Actor comparison ────────────────────────────────────────────────
function drawFig6() {{
  const yr  = parseInt(document.getElementById("sl6").value);
  const raw = filterByYear(DATA.by_actor_year, yr)
               .sort((a,b)=>b.events-a.events);

  const traces = [
    {{
      y: raw.map(r=>r.actor1_simplified),
      x: raw.map(r=>r.events),
      type:"bar", orientation:"h", name:"Events",
      marker:{{ color: raw.map(r=>ACTOR_COLORS[r.actor1_simplified]||"#95a5a6"), opacity:0.85 }},
      hovertemplate:"<b>%{{y}}</b><br>Events: %{{x:,}}<br>Fatalities: %{{customdata:,}}<extra></extra>",
      customdata: raw.map(r=>r.fatalities),
      xaxis:"x1"
    }},
    {{
      y: raw.map(r=>r.actor1_simplified),
      x: raw.map(r=>r.fatalities),
      type:"bar", orientation:"h", name:"Fatalities",
      marker:{{ color: raw.map(r=>ACTOR_COLORS[r.actor1_simplified]||"#95a5a6"), opacity:0.4 }},
      hovertemplate:"<b>%{{y}}</b><br>Fatalities: %{{x:,}}<extra></extra>",
      xaxis:"x2"
    }}
  ];

  const layout = Object.assign({{}}, PLOTLY_LAYOUT, {{
    barmode:"overlay",
    xaxis: {{ title:"Events",    domain:[0,0.48], tickformat:",d" }},
    xaxis2:{{ title:"Fatalities",domain:[0.52,1], anchor:"y", tickformat:",d" }},
    yaxis: {{ title:"Actor" }},
    legend: {{ orientation:"h", x:0.5, y:-0.22, xanchor:"center", yanchor:"top",
               bgcolor:"rgba(255,255,255,0.9)", bordercolor:"#d4c9b0", borderwidth:1 }},
    title:{{ text:"All Events and Fatalities by Actor — Year: "+yr, font:{{size:13}} }},
    margin:{{ l:220, t:40, b:110, r:20 }}
  }});
  Plotly.react("fig6", traces, layout, {{responsive:true, displayModeBar:false}});
}}
sliderSetup("sl6","sl6-val",drawFig6);

// ── FIGURE 7: RSF dot map (civil war) ────────────────────────────────────────
function drawFig7() {{
  const raw = DATA.rsf_dots;
  const dotTrace = {{
    type:"scattergeo", mode:"markers",
    lat: raw.map(r=>r.latitude),
    lon: raw.map(r=>r.longitude),
    name:"RSF Attack",
    marker:{{
      size: raw.map(r=>Math.max(4, Math.sqrt(r.events+1)*3.2)),
      color:"#c0392b", opacity:0.65, line:{{width:0}}
    }},
    text: raw.map(r=>`<b>${{r.location}}</b>, ${{r.admin1}}<br>RSF Events: ${{r.events}}<br>Fatalities: ${{r.fatalities}}`),
    hoverinfo:"text"
  }};
  const sizeLegend = [1,10,40].map(s=>{{
    const n = s===1?"1 event":s===10?"10 events":"40 events";
    return {{ type:"scattergeo", mode:"markers", lat:[null], lon:[null], name:n,
              legendgroup:"size",
              legendgrouptitle: s===1 ? {{text:"● Circle size"}} : {{}},
              marker:{{ size:Math.max(4,Math.sqrt(s+1)*3.2), color:"#888", opacity:0.7 }},
              showlegend:true, hoverinfo:"none" }};
  }});
  const layout = Object.assign({{}}, PLOTLY_LAYOUT, {{
    geo:{{ scope:"africa", center:{{lat:16,lon:30}},
           projection:{{type:"mercator",scale:4}},
           showland:true, landcolor:"#f0ebe0",
           showocean:true, oceancolor:"#d6e8f5",
           showrivers:true, rivercolor:"#a9c9e0",
           showcountries:true, countrycolor:"#8b8070",
           showlakes:true, lakecolor:"#d6e8f5", bgcolor:"rgba(0,0,0,0)" }},
    margin:{{t:40,b:10,l:0,r:0}},
    title:{{ text:"RSF Attacks — Apr 2023 to Apr 2025 (point size = event count at location)", font:{{size:12,color:"#0f2a45"}} }},
    legend:{{ x:0, y:1, bgcolor:"rgba(255,255,255,0.9)", bordercolor:"#d4c9b0", borderwidth:1 }}
  }});
  Plotly.react("fig7", [dotTrace].concat(sizeLegend), layout, {{responsive:true, displayModeBar:false}});
}}

// ── FIGURE 8: RSF fatality bubble map ────────────────────────────────────────
function drawFig8() {{
  const raw = DATA.rsf_dots.filter(r=>r.fatalities>0).sort((a,b)=>b.fatalities-a.fatalities);
  const maxFat = Math.max(...raw.map(r=>r.fatalities), 1);

  const bubbleTrace = {{
    type:"scattergeo", mode:"markers+text",
    lat: raw.map(r=>r.latitude),
    lon: raw.map(r=>r.longitude),
    name:"Fatalities",
    marker:{{
      size: raw.map(r=>Math.max(5, Math.sqrt(r.fatalities/maxFat)*55)),
      color: raw.map(r=>r.fatalities),
      colorscale:"YlOrRd", showscale:true,
      colorbar:{{ title:"Fatalities", x:1.01, len:0.5 }},
      opacity:0.72,
      line:{{color:"#5a0000", width:0.4}}
    }},
    text: DATA.rsf_top5.map(r=>r.location),
    textposition:"top center",
    textfont:{{ size:9, color:"#1a1a1a" }},
    customdata: raw.map(r=>[r.location, r.admin1, r.events]),
    hovertemplate:"<b>%{{customdata[0]}}</b>, %{{customdata[1]}}<br>Fatalities: %{{marker.color:,}}<br>Events: %{{customdata[2]:,}}<extra></extra>"
  }};
  const layout = Object.assign({{}}, PLOTLY_LAYOUT, {{
    geo:{{ scope:"africa", center:{{lat:16,lon:30}},
           projection:{{type:"mercator",scale:4}},
           showland:true, landcolor:"#f0ebe0",
           showocean:true, oceancolor:"#d6e8f5",
           showrivers:true, rivercolor:"#a9c9e0",
           showcountries:true, countrycolor:"#8b8070",
           showlakes:true, lakecolor:"#d6e8f5", bgcolor:"rgba(0,0,0,0)" }},
    margin:{{t:40,b:10,l:0,r:60}},
    title:{{ text:"RSF Fatality Hotspots — Civil War Phase (bubble size and color = total fatalities per location)", font:{{size:12,color:"#0f2a45"}} }},
    showlegend:false
  }});
  Plotly.react("fig8", [bubbleTrace], layout, {{responsive:true, displayModeBar:false}});
}}

// ── FIGURE 9: State-level stacked bar ────────────────────────────────────────
function drawFig9() {{
  const raw   = DATA.by_state_phase;
  const states= [...new Set(raw.map(r=>r.admin1))];
  const totals= {{}};
  raw.forEach(r=>{{ totals[r.admin1]=(totals[r.admin1]||0)+r.events; }});
  const sorted= states.sort((a,b)=>totals[a]-totals[b]);

  const prewar = sorted.map(s=>{{ const r=raw.find(d=>d.admin1===s&&d.phase==="Pre-war (Phase 1 & 2)"); return r?r.events:0; }});
  const civil  = sorted.map(s=>{{ const r=raw.find(d=>d.admin1===s&&d.phase==="Civil War (Phase 3)");   return r?r.events:0; }});

  const traces = [
    {{ y:sorted, x:prewar, name:"Phase 1 & 2 (Pre-war)", type:"bar", orientation:"h",
       marker:{{ color:"rgba(174,214,241,0.85)", line:{{color:"#2471a3",width:1}} }},
       hovertemplate:"<b>%{{y}}</b><br>Pre-war events: %{{x:,}}<extra></extra>" }},
    {{ y:sorted, x:civil,  name:"Phase 3 (Civil War)",   type:"bar", orientation:"h",
       marker:{{ color:"rgba(192,57,43,0.82)",  line:{{color:"#922b21",width:1}} }},
       hovertemplate:"<b>%{{y}}</b><br>Civil war events: %{{x:,}}<extra></extra>" }}
  ];
  const layout = Object.assign({{}}, PLOTLY_LAYOUT, {{
    barmode:"stack",
    xaxis:{{ title:"Total Conflict Events", tickformat:",d" }},
    yaxis:{{ title:"State (Admin 1)", automargin:true }},
    legend:{{ orientation:"h", x:0.5, y:-0.18, xanchor:"center",
              bgcolor:"rgba(255,255,255,0.9)", bordercolor:"#d4c9b0", borderwidth:1 }},
    margin:{{t:45,b:90,l:165,r:60}},
    title:{{ text:"Top 15 States by Total Events — Pre-war vs Civil War", font:{{size:13,color:"#0f2a45"}} }}
  }});
  Plotly.react("fig9", traces, layout, {{responsive:true, displayModeBar:false}});
}}

// ── FIGURE 10: Zone monthly stacked area (civil war) ─────────────────────────
let _fig10metric = "events";
function setFig10(m) {{
  _fig10metric = m;
  document.getElementById("btn10-events").style.background = m==="events" ? "var(--navy)" : "var(--light)";
  document.getElementById("btn10-events").style.color      = m==="events" ? "#fff" : "var(--navy)";
  document.getElementById("btn10-fatal").style.background  = m==="fatalities" ? "var(--navy)" : "var(--light)";
  document.getElementById("btn10-fatal").style.color       = m==="fatalities" ? "#fff" : "var(--navy)";
  drawFig10();
}}
function drawFig10() {{
  const zones = ["Khartoum","Darfur Region","Kordofan Region","Other"];
  const raw   = DATA.war_zone_monthly;
  const yms   = [...new Set(raw.map(r=>r.ym))].sort();
  const m     = _fig10metric;

  const traces = zones.map(z=>{{
    const vals = yms.map(ym=>{{ const r=raw.find(d=>d.ym===ym&&d.conflict_zone===z); return r?r[m]:0; }});
    return {{
      x:yms, y:vals, name:z, type:"scatter", mode:"lines",
      stackgroup:"one",
      line:{{ color:ZONE_COLORS[z], width:1.5 }},
      fillcolor:ZONE_COLORS[z]+"bb",
      hovertemplate:"<b>"+z+"</b><br>%{{x}}<br>"+(m==="events"?"Events":"Fatalities")+": %{{y:,}}<extra></extra>"
    }};
  }});
  const layout = Object.assign({{}}, PLOTLY_LAYOUT, {{
    xaxis:{{ title:"Month", tickangle:-30 }},
    yaxis:{{ title:m==="events"?"Events per Month":"Fatalities per Month", tickformat:",d" }},
    legend:{{ orientation:"h", x:0.5, y:-0.25, xanchor:"center",
              bgcolor:"rgba(255,255,255,0.9)", bordercolor:"#d4c9b0", borderwidth:1 }},
    margin:{{t:45,b:110,l:75,r:90}},
    title:{{ text:"Geographic Spread of "+(m==="events"?"Events":"Fatalities")+" by Zone — Civil War Phase", font:{{size:13,color:"#0f2a45"}} }}
  }});
  Plotly.react("fig10", traces, layout, {{responsive:true, displayModeBar:false}});
}}

// ── FIGURE 11: Conflict density grid ─────────────────────────────────────────
function drawFig11() {{
  const raw    = DATA.density_grid;
  const maxCnt = Math.max(...raw.map(r=>r.count), 1);
  const trace  = {{
    type:"scattergeo", mode:"markers",
    lat: raw.map(r=>r.lat),
    lon: raw.map(r=>r.lon),
    name:"Event density",
    marker:{{
      size:  raw.map(r=>Math.max(6, Math.sqrt(r.count/maxCnt)*38)),
      color: raw.map(r=>r.count),
      colorscale:"Inferno", reversescale:false, showscale:true,
      colorbar:{{ title:"Events in cell", x:1.01, len:0.5 }},
      opacity:0.78, line:{{width:0}}
    }},
    hovertemplate:"Lat %{{lat:.1f}}°, Lon %{{lon:.1f}}°<br>Events: %{{marker.color:,}}<extra></extra>"
  }};
  const layout = Object.assign({{}}, PLOTLY_LAYOUT, {{
    geo:{{ scope:"africa", center:{{lat:16,lon:30}},
           projection:{{type:"mercator",scale:4}},
           showland:true, landcolor:"#f0ebe0",
           showocean:true, oceancolor:"#d6e8f5",
           showrivers:true, rivercolor:"#a9c9e0",
           showcountries:true, countrycolor:"#8b8070",
           showlakes:true, lakecolor:"#d6e8f5", bgcolor:"rgba(0,0,0,0)" }},
    margin:{{t:40,b:10,l:0,r:60}},
    title:{{ text:"Conflict Density — Civil War Phase (0.5° grid cells, darker = more events)", font:{{size:12,color:"#0f2a45"}} }},
    showlegend:false
  }});
  Plotly.react("fig11", [trace], layout, {{responsive:true, displayModeBar:false}});
}}

// ── FIGURE 12: Event-type donut — civil war ───────────────────────────────────
function drawFig12() {{
  const raw = DATA.war_event_types;
  const TYPE_COLORS = {{
    "Battles":                     "#1a5276",
    "Explosions/Remote violence":  "#e67e22",
    "Protests":                    "#27ae60",
    "Riots":                       "#d4ac0d",
    "Strategic developments":      "#95a5a6",
    "Violence against civilians":  "#c0392b"
  }};
  const trace = {{
    type:"pie", hole:0.45,
    labels: raw.map(r=>r.event_type),
    values: raw.map(r=>r.events),
    marker:{{ colors: raw.map(r=>TYPE_COLORS[r.event_type]||"#888") }},
    textinfo:"label+percent",
    textposition:"outside",
    hovertemplate:"<b>%{{label}}</b><br>Events: %{{value:,}}<br>Share: %{{percent}}<br>Fatalities: %{{customdata:,}}<extra></extra>",
    customdata: raw.map(r=>r.fatalities),
    pull: raw.map(r=>r.event_type==="Violence against civilians"?0.06:0)
  }};
  const layout = Object.assign({{}}, PLOTLY_LAYOUT, {{
    margin:{{t:60,b:30,l:80,r:80}},
    title:{{ text:"Event Type Composition — Civil War Phase (Apr 2023–Apr 2025)", font:{{size:13,color:"#0f2a45"}} }},
    legend:{{ orientation:"h", x:0.5, y:-0.08, xanchor:"center",
              bgcolor:"rgba(255,255,255,0.9)", bordercolor:"#d4c9b0", borderwidth:1 }},
    showlegend:true
  }});
  Plotly.react("fig12", [trace], layout, {{responsive:true, displayModeBar:false}});
}}

// ── FIGURE 14: Sub-event type monthly evolution ───────────────────────────────
function drawFig13() {{
  const raw       = DATA.subtype_monthly;
  const subtypes  = [...new Set(raw.map(r=>r.sub_event_type))];
  const yms       = [...new Set(raw.map(r=>r.ym))].sort();
  const PALETTE14 = ["#1a5276","#c0392b","#d4ac0d","#8e44ad","#27ae60","#e67e22"];

  const traces = subtypes.map((s,i) => {{
    const vals = yms.map(ym => {{
      const r = raw.find(d=>d.ym===ym&&d.sub_event_type===s);
      return r ? r.events : 0;
    }});
    return {{
      x:yms, y:vals, name:s, type:"scatter", mode:"lines+markers",
      line:{{ color:PALETTE14[i%PALETTE14.length], width:2 }},
      marker:{{ size:4 }},
      hovertemplate:"<b>%{{fullData.name}}</b><br>%{{x}}<br>Events: %{{y:,}}<extra></extra>"
    }};
  }});
  const layout = Object.assign({{}}, PLOTLY_LAYOUT, {{
    xaxis:{{ title:"Month", tickangle:-35 }},
    yaxis:{{ title:"Events per Month", tickformat:",d" }},
    legend:{{ orientation:"h", x:0.5, y:-0.32, xanchor:"center",
              bgcolor:"rgba(255,255,255,0.9)", bordercolor:"#d4c9b0", borderwidth:1 }},
    margin:{{t:45,b:130,l:75,r:60}},
    title:{{ text:"Monthly Sub-type Evolution — Civil War Phase (Top 6 Sub-types)", font:{{size:13,color:"#0f2a45"}} }}
  }});
  Plotly.react("fig13", traces, layout, {{responsive:true, displayModeBar:false}});
}}

// ── FIGURE 15: Air/drone strikes — trend + actor toggle ───────────────────────
let _fig14view = "trend";
function setFig14(v) {{
  _fig14view = v;
  document.getElementById("btn14-trend").style.background = v==="trend" ? "var(--navy)" : "var(--light)";
  document.getElementById("btn14-trend").style.color      = v==="trend" ? "#fff" : "var(--navy)";
  document.getElementById("btn14-actor").style.background = v==="actor" ? "var(--navy)" : "var(--light)";
  document.getElementById("btn14-actor").style.color      = v==="actor" ? "#fff" : "var(--navy)";
  drawFig14();
}}
function drawFig14() {{
  let traces, layout;
  if (_fig14view === "trend") {{
    const dm = DATA.drone_monthly;
    traces = [
      {{ x:dm.map(r=>r.ym), y:dm.map(r=>r.events), name:"Strike Events", type:"bar",
         marker:{{ color:"#1a5276", opacity:0.85 }},
         hovertemplate:"%{{x}}<br>Events: %{{y:,}}<extra>Air/Drone Strikes</extra>" }},
      {{ x:dm.map(r=>r.ym), y:dm.map(r=>r.fatalities), name:"Fatalities", type:"scatter",
         mode:"lines+markers", yaxis:"y2",
         line:{{ color:"#c0392b", width:2 }}, marker:{{ size:5 }},
         hovertemplate:"%{{x}}<br>Fatalities: %{{y:,}}<extra></extra>" }}
    ];
    layout = Object.assign({{}}, PLOTLY_LAYOUT, {{
      xaxis:{{ title:"Month", tickangle:-35 }},
      yaxis:{{ title:"Strike Events", tickformat:",d" }},
      yaxis2:{{ title:"Fatalities", overlaying:"y", side:"right", tickformat:",d" }},
      legend:{{ orientation:"h", x:0.5, y:-0.28, xanchor:"center",
                bgcolor:"rgba(255,255,255,0.9)", bordercolor:"#d4c9b0", borderwidth:1 }},
      margin:{{t:45,b:110,l:75,r:90}},
      title:{{ text:"Monthly Air/Drone Strike Events and Fatalities — Civil War Phase", font:{{size:13,color:"#0f2a45"}} }}
    }});
  }} else {{
    const da = DATA.drone_by_actor.slice().sort((a,b)=>a.events-b.events);
    traces = [{{
      y:da.map(r=>r.actor1_simplified), x:da.map(r=>r.events),
      type:"bar", orientation:"h", name:"Events",
      marker:{{ color:"#1a5276", opacity:0.85 }},
      hovertemplate:"<b>%{{y}}</b><br>Events: %{{x:,}}<extra></extra>"
    }},{{
      y:da.map(r=>r.actor1_simplified), x:da.map(r=>r.fatalities),
      type:"bar", orientation:"h", name:"Fatalities", xaxis:"x2",
      marker:{{ color:"#c0392b", opacity:0.82 }},
      hovertemplate:"<b>%{{y}}</b><br>Fatalities: %{{x:,}}<extra></extra>"
    }}];
    layout = Object.assign({{}}, PLOTLY_LAYOUT, {{
      barmode:"group",
      xaxis:{{ title:"Strike Events", domain:[0,0.48], tickformat:",d" }},
      xaxis2:{{ title:"Fatalities", domain:[0.52,1], anchor:"y", tickformat:",d" }},
      yaxis:{{ automargin:true }},
      legend:{{ orientation:"h", x:0.5, y:-0.22, xanchor:"center",
                bgcolor:"rgba(255,255,255,0.9)", bordercolor:"#d4c9b0", borderwidth:1 }},
      margin:{{t:45,b:90,l:180,r:20}},
      title:{{ text:"Air/Drone Strikes by Actor — Civil War Phase", font:{{size:13,color:"#0f2a45"}} }}
    }});
  }}
  Plotly.react("fig14", traces, layout, {{responsive:true, displayModeBar:false}});
}}

// ── FIGURE 16: SAF vs RSF fatalities by event type ────────────────────────────
function drawFig15() {{
  const raw = DATA.saf_rsf_by_type;
  const types = [...new Set(raw.map(r=>r.event_type))];

  // Sort types by total fatalities descending
  const totals = {{}};
  raw.forEach(r=>{{ totals[r.event_type]=(totals[r.event_type]||0)+r.fatalities; }});
  types.sort((a,b)=>totals[b]-totals[a]);

  const saf = types.map(t=>{{ const r=raw.find(d=>d.actor1_simplified==="SAF"&&d.event_type===t); return r?r.fatalities:0; }});
  const rsf = types.map(t=>{{ const r=raw.find(d=>d.actor1_simplified==="RSF"&&d.event_type===t); return r?r.fatalities:0; }});

  const traces = [
    {{ x:types, y:saf, name:"SAF", type:"bar",
       marker:{{ color:"#1a5276", opacity:0.85, line:{{color:"#0f2a45",width:1}} }},
       hovertemplate:"<b>SAF</b> — %{{x}}<br>Fatalities: %{{y:,}}<extra></extra>" }},
    {{ x:types, y:rsf, name:"RSF", type:"bar",
       marker:{{ color:"#c0392b", opacity:0.85, line:{{color:"#7b241c",width:1}} }},
       hovertemplate:"<b>RSF</b> — %{{x}}<br>Fatalities: %{{y:,}}<extra></extra>" }}
  ];
  const layout = Object.assign({{}}, PLOTLY_LAYOUT, {{
    barmode:"group",
    xaxis:{{ title:{{ text:"Event Type", standoff:18 }}, tickangle:-35, automargin:true }},
    yaxis:{{ title:"Recorded Fatalities", tickformat:",d" }},
    legend:{{ orientation:"h", x:0.5, y:-0.42, xanchor:"center",
              bgcolor:"rgba(255,255,255,0.9)", bordercolor:"#d4c9b0", borderwidth:1 }},
    margin:{{t:45,b:160,l:80,r:60}},
    title:{{ text:"SAF vs RSF: Fatalities by Event Type — Civil War Phase", font:{{size:13,color:"#0f2a45"}} }}
  }});
  Plotly.react("fig15", traces, layout, {{responsive:true, displayModeBar:false}});
}}

// ── Initial render ────────────────────────────────────────────────────────────
window.addEventListener("DOMContentLoaded", () => {{
  drawFig1(); drawFig2(); drawFig3(); drawFig4();
  drawFig9();   // Fig 5 display: state pre-war vs civil war
  drawFig5();   // Fig 7 display: VAC by actor
  drawFig12();  // Fig 6 display: event type donut
  drawFig6();   // Fig 8 display: actor overview
  drawFig15();  // Fig 9 display: SAF vs RSF
}});
</script>
</body>
</html>"""

# Embed data
HTML = HTML.replace("{DATA_JSON}", DATA_JSON)

# Write output
with open(OUT_HTML, "w", encoding="utf-8") as f:
    f.write(HTML)

size_mb = len(HTML.encode("utf-8")) / 1e6
print(f"Report written: {OUT_HTML}")
print(f"File size: {size_mb:.2f} MB")
print("Done. Open docs/index.html in your browser.")
