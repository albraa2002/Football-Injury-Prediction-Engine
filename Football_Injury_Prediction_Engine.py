# ============================================================
# ⚽ FOOTBALL WORKLOAD & INJURY PREDICTION ENGINE
# Senior Sports Data Scientist | Medical Informatics
# Single-Cell Google Colab Script — Week 21 Risk Assessment
# ============================================================

# ── IMPORTS ──────────────────────────────────────────────────
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

try:
    from google.colab import files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

print("✅ Libraries loaded successfully.")

# ════════════════════════════════════════════════════════════
# STEP 1 — SIMULATE GPS & MEDICAL DATA (SPORTS SCIENCE LOGIC)
# ════════════════════════════════════════════════════════════
np.random.seed(42)

N_PLAYERS = 30
N_WEEKS   = 20

PLAYER_NAMES = [
    "Luca Moretti","Carlos Vega","Amara Diallo","Tomáš Novák","James Okafor",
    "Riku Tanaka","Pierre Dubois","Alexei Volkov","Niko Papadakis","Emre Şahin",
    "Yusuf Al-Rashid","Finn Bergström","Diego Herrera","Samuel Mensah","Ivan Petrov",
    "Karim Benali","Hugo Lacroix","Mateus Rodrigues","Seun Abiodun","Takeshi Mori",
    "Andrei Constantin","Liam Gallagher","Oumar Touré","Ján Kováč","Marco Pellegrini",
    "Bakar Diop","Søren Dalgaard","Rafał Kowalski","Emeka Obi","Cristian Moldovan"
]

POSITIONS = ["GK","CB","CB","LB","RB","CDM","CDM","CM","CM","CAM",
             "LW","RW","ST","CB","LB","RB","CM","CDM","CAM","LW",
             "RW","ST","CB","CM","LW","RW","ST","GK","CB","CM"]

# Position-based workload multipliers (strikers/wingers run more)
POS_MULTIPLIER = {
    "GK":0.70,"CB":0.85,"LB":1.05,"RB":1.05,
    "CDM":0.95,"CM":1.00,"CAM":1.05,
    "LW":1.15,"RW":1.15,"ST":1.10
}

records = []

for week in range(1, N_WEEKS + 1):
    # Seasonal fatigue accumulation — higher in mid-season
    season_load = 1.0 + 0.02 * np.sin(np.pi * week / 10)
    is_match_week = (week % 2 == 0)  # every other week has a match

    for i, (name, pos) in enumerate(zip(PLAYER_NAMES, POSITIONS)):
        mult = POS_MULTIPLIER[pos]

        # Base physical metrics
        base_dist  = np.random.normal(10.5, 1.2) * mult * season_load
        base_hsr   = np.random.normal(700, 120)  * mult
        base_sprints = int(np.random.normal(18, 4) * mult)

        # Match week spikes
        if is_match_week:
            base_dist    *= np.random.uniform(1.10, 1.25)
            base_hsr     *= np.random.uniform(1.10, 1.20)
            base_sprints  = int(base_sprints * np.random.uniform(1.10, 1.20))

        base_dist    = max(5.0, base_dist)
        base_hsr     = max(200, base_hsr)
        base_sprints = max(5, base_sprints)

        # Sleep & Fatigue (inversely correlated with load)
        sleep_quality = np.clip(np.random.normal(6.5, 1.2) - (base_dist - 10) * 0.1, 3.0, 10.0)
        fatigue_index = np.clip(np.random.normal(5.5, 1.5) + (base_dist - 10) * 0.25, 1.0, 10.0)
        if is_match_week:
            fatigue_index = np.clip(fatigue_index + np.random.uniform(0.5, 1.5), 1.0, 10.0)

        records.append({
            "Player_Name":          name,
            "Position":             pos,
            "Week":                 week,
            "Is_Match_Week":        int(is_match_week),
            "Total_Distance_km":    round(base_dist, 2),
            "High_Speed_Running_m": round(base_hsr, 1),
            "Sprints_Count":        base_sprints,
            "Sleep_Quality_Score":  round(sleep_quality, 2),
            "Fatigue_Index":        round(fatigue_index, 2),
        })

df = pd.DataFrame(records)

# ── CALCULATE ACWR (Acute:Chronic Workload Ratio) ──────────
# Acute  = rolling 1-week load
# Chronic = rolling 4-week avg load
# ACWR = Acute / Chronic

df.sort_values(["Player_Name","Week"], inplace=True)
df.reset_index(drop=True, inplace=True)

def compute_acwr(group):
    dist = group["Total_Distance_km"].values
    acwr_vals = []
    for i in range(len(dist)):
        acute   = dist[i]                                        # current week
        chronic = np.mean(dist[max(0, i-3):i+1])                # rolling 4-week avg
        acwr    = acute / chronic if chronic > 0 else 1.0
        # Inject realistic danger zone spikes (~15% of weeks)
        if np.random.rand() < 0.15:
            acwr *= np.random.uniform(1.15, 1.45)
        acwr_vals.append(round(acwr, 3))
    group = group.copy()
    group["ACWR"] = acwr_vals
    return group

df = df.groupby("Player_Name", group_keys=False).apply(compute_acwr)

# ── INJURY RISK TARGET VARIABLE ─────────────────────────────
# Base rule: ACWR > 1.45 AND Fatigue > 7
df["Injury_Risk_Base"] = ((df["ACWR"] > 1.45) & (df["Fatigue_Index"] > 7.0)).astype(int)

# Add realistic noise (~8% flip rate)
noise_mask = np.random.rand(len(df)) < 0.08
df["Injury_Risk"] = df["Injury_Risk_Base"].copy()
df.loc[noise_mask, "Injury_Risk"] = 1 - df.loc[noise_mask, "Injury_Risk"]
df["Injury_Risk"] = df["Injury_Risk"].astype(int)

print(f"✅ Data simulated: {len(df)} rows | {df['Injury_Risk'].sum()} injury-risk events "
      f"({df['Injury_Risk'].mean()*100:.1f}% prevalence)")

# ════════════════════════════════════════════════════════════
# STEP 2 — MACHINE LEARNING MODEL
# ════════════════════════════════════════════════════════════
FEATURES = ["Total_Distance_km","High_Speed_Running_m","Sprints_Count",
            "Sleep_Quality_Score","Fatigue_Index","ACWR"]
TARGET   = "Injury_Risk"

X = df[FEATURES].values
y = df[TARGET].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

y_pred     = rf_model.predict(X_test)
y_prob     = rf_model.predict_proba(X_test)[:, 1]
auc_score  = roc_auc_score(y_test, y_prob)

print(f"\n🎯 Model Performance  |  AUC-ROC: {auc_score:.3f}")
print(classification_report(y_test, y_pred, target_names=["Safe","At Risk"]))

# ── FEATURE IMPORTANCES ─────────────────────────────────────
feature_importance_df = pd.DataFrame({
    "Feature":    FEATURES,
    "Importance": rf_model.feature_importances_
}).sort_values("Importance", ascending=True)

FEATURE_LABELS = {
    "Total_Distance_km":    "Total Distance (km)",
    "High_Speed_Running_m": "High-Speed Running (m)",
    "Sprints_Count":        "Sprint Count",
    "Sleep_Quality_Score":  "Sleep Quality Score",
    "Fatigue_Index":        "Fatigue Index",
    "ACWR":                 "Acute:Chronic Workload Ratio"
}
feature_importance_df["Feature_Label"] = feature_importance_df["Feature"].map(FEATURE_LABELS)

# ── WEEK 21 PREDICTION ───────────────────────────────────────
# Project week-21 values: assume match week, use player's last-3-week trend
week21_rows = []
for name in PLAYER_NAMES:
    player_hist = df[df["Player_Name"] == name].tail(4)
    last_row    = player_hist.iloc[-1]
    pos         = last_row["Position"]
    mult        = POS_MULTIPLIER[pos]

    dist_w21    = player_hist["Total_Distance_km"].mean()   * np.random.uniform(1.05, 1.20)
    hsr_w21     = player_hist["High_Speed_Running_m"].mean()* np.random.uniform(1.05, 1.15)
    spr_w21     = int(player_hist["Sprints_Count"].mean()   * np.random.uniform(1.00, 1.15))
    sleep_w21   = np.clip(last_row["Sleep_Quality_Score"]   + np.random.normal(-0.3, 0.5), 3.0, 10.0)
    fatigue_w21 = np.clip(last_row["Fatigue_Index"]         + np.random.uniform(0.2, 1.2),  1.0, 10.0)

    # ACWR: acute = projected dist / chronic avg of last 4 weeks
    chronic_avg = player_hist["Total_Distance_km"].mean()
    acwr_w21    = dist_w21 / chronic_avg if chronic_avg > 0 else 1.0
    acwr_w21    = round(acwr_w21, 3)

    week21_rows.append({
        "Player_Name":          name,
        "Position":             pos,
        "Total_Distance_km":    round(dist_w21, 2),
        "High_Speed_Running_m": round(hsr_w21, 1),
        "Sprints_Count":        spr_w21,
        "Sleep_Quality_Score":  round(sleep_w21, 2),
        "Fatigue_Index":        round(fatigue_w21, 2),
        "ACWR":                 acwr_w21,
    })

df_w21 = pd.DataFrame(week21_rows)

X_w21       = scaler.transform(df_w21[FEATURES].values)
df_w21["Injury_Probability_pct"] = (rf_model.predict_proba(X_w21)[:, 1] * 100).round(1)
df_w21["Risk_Level"] = df_w21["Injury_Probability_pct"].apply(
    lambda p: "🔴 HIGH RISK" if p >= 55 else ("🟡 MODERATE" if p >= 30 else "🟢 SAFE")
)
df_w21.sort_values("Injury_Probability_pct", ascending=False, inplace=True)

highest_risk_player = df_w21.iloc[0]
red_zone_count      = (df_w21["Injury_Probability_pct"] >= 55).sum()
squad_avg_acwr      = df_w21["ACWR"].mean()

print(f"\n📊 Week 21 Forecast")
print(f"   Highest Risk: {highest_risk_player['Player_Name']} — "
      f"{highest_risk_player['Injury_Probability_pct']}% injury probability")
print(f"   Players in Red Zone: {red_zone_count}")
print(f"   Squad Avg ACWR: {squad_avg_acwr:.2f}")

# ════════════════════════════════════════════════════════════
# STEP 3 — PLOTLY VISUALIZATIONS
# ════════════════════════════════════════════════════════════

# ── Colour Palette ───────────────────────────────────────────
C_BG        = "#0D1117"
C_CARD      = "#161B22"
C_BORDER    = "#30363D"
C_CRIMSON   = "#DC143C"
C_EMERALD   = "#10B981"
C_AMBER     = "#F59E0B"
C_SLATE     = "#8B949E"
C_TEXT      = "#E6EDF3"
C_TEXT_DIM  = "#7D8590"
C_GRID      = "#21262D"

PLOTLY_LAYOUT_BASE = dict(
    paper_bgcolor=C_CARD,
    plot_bgcolor =C_CARD,
    font=dict(family="'IBM Plex Mono', monospace", color=C_TEXT, size=12),
    margin=dict(l=50, r=30, t=60, b=50),
    xaxis=dict(gridcolor=C_GRID, zerolinecolor=C_BORDER, color=C_SLATE),
    yaxis=dict(gridcolor=C_GRID, zerolinecolor=C_BORDER, color=C_SLATE),
)

# ── FIG 1 — Risk Zone Scatter ────────────────────────────────
# Use week-21 data for the scatter
scatter_colors = df_w21["Injury_Probability_pct"].apply(
    lambda p: C_CRIMSON if p >= 55 else (C_AMBER if p >= 30 else C_EMERALD)
)
scatter_sizes = (df_w21["Injury_Probability_pct"] / 100 * 18 + 8).clip(8, 26)

fig_scatter = go.Figure()

# Background danger-zone shading
fig_scatter.add_shape(type="rect",
    x0=1.45, x1=df_w21["ACWR"].max()+0.15,
    y0=7.0,  y1=df_w21["Fatigue_Index"].max()+0.5,
    fillcolor="rgba(220,20,60,0.08)", line=dict(width=0)
)

# Threshold lines — use shapes instead of add_vline/add_hline
fig_scatter.add_shape(type="line",
    x0=1.45, x1=1.45, y0=0, y1=11,
    line=dict(color=C_CRIMSON, width=1.5, dash="dot")
)
fig_scatter.add_shape(type="line",
    x0=0, x1=df_w21["ACWR"].max()+0.2, y0=7.0, y1=7.0,
    line=dict(color=C_CRIMSON, width=1.5, dash="dot")
)

for _, row in df_w21.iterrows():
    dot_color = C_CRIMSON if row["Injury_Probability_pct"] >= 55 \
                else (C_AMBER if row["Injury_Probability_pct"] >= 30 else C_EMERALD)
    fig_scatter.add_trace(go.Scatter(
        x=[row["ACWR"]],
        y=[row["Fatigue_Index"]],
        mode="markers+text",
        text=[row["Player_Name"].split()[0]],
        textposition="top center",
        textfont=dict(size=9, color=dot_color),
        marker=dict(
            size=scatter_sizes[row.name],
            color=dot_color,
            opacity=0.88,
            line=dict(color="rgba(255,255,255,0.15)", width=1)
        ),
        hovertemplate=(
            f"<b>{row['Player_Name']}</b><br>"
            f"Position: {row['Position']}<br>"
            f"ACWR: {row['ACWR']:.2f}<br>"
            f"Fatigue: {row['Fatigue_Index']:.1f}<br>"
            f"Injury Prob: <b>{row['Injury_Probability_pct']}%</b><extra></extra>"
        ),
        showlegend=False
    ))

# Legend markers
for label, color in [("High Risk (≥55%)", C_CRIMSON),
                     ("Moderate (30–54%)", C_AMBER),
                     ("Safe (<30%)", C_EMERALD)]:
    fig_scatter.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers",
        marker=dict(size=10, color=color),
        name=label
    ))

# Annotations for threshold lines
fig_scatter.add_annotation(
    x=1.47, y=10.8, text="ACWR Danger Zone", showarrow=False,
    font=dict(color=C_CRIMSON, size=10), xanchor="left"
)
fig_scatter.add_annotation(
    x=df_w21["ACWR"].max()+0.12, y=7.2, text="Fatigue Threshold",
    showarrow=False, font=dict(color=C_CRIMSON, size=10), xanchor="right"
)

fig_scatter.update_layout(
    **{k: v for k, v in PLOTLY_LAYOUT_BASE.items() if k not in ("xaxis","yaxis")},
    xaxis=dict(**PLOTLY_LAYOUT_BASE["xaxis"],
               title="ACWR (Acute:Chronic Workload Ratio)",
               range=[df_w21["ACWR"].min()-0.1, df_w21["ACWR"].max()+0.2]),
    yaxis=dict(**PLOTLY_LAYOUT_BASE["yaxis"],
               title="Fatigue Index (1–10)",
               range=[0, 11]),
    title=dict(text="⚠️ INJURY RISK ZONE MAP — Week 21 Squad Assessment",
               font=dict(size=14, color=C_TEXT), x=0.5, xanchor="center"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11), x=0.01, y=0.01),
    height=480,
)

# ── FIG 2 — Feature Importance Horizontal Bar ───────────────
bar_colors = [
    C_CRIMSON if imp >= 0.20 else (C_AMBER if imp >= 0.12 else C_EMERALD)
    for imp in feature_importance_df["Importance"]
]

fig_bar = go.Figure(go.Bar(
    x=feature_importance_df["Importance"],
    y=feature_importance_df["Feature_Label"],
    orientation="h",
    marker=dict(
        color=bar_colors,
        line=dict(color="rgba(255,255,255,0.1)", width=0.5)
    ),
    text=[f"{v:.1%}" for v in feature_importance_df["Importance"]],
    textposition="outside",
    textfont=dict(color=C_TEXT, size=11),
    hovertemplate="<b>%{y}</b><br>Importance: %{x:.3f}<extra></extra>",
))

fig_bar.add_vline(x=feature_importance_df["Importance"].mean(),
    line=dict(color=C_SLATE, dash="dash", width=1),
    annotation_text="Squad Avg",
    annotation_font=dict(color=C_SLATE, size=10)
)

fig_bar.update_layout(
    **{k: v for k, v in PLOTLY_LAYOUT_BASE.items() if k not in ("xaxis","yaxis")},
    xaxis=dict(**PLOTLY_LAYOUT_BASE["xaxis"],
               title="Relative Feature Importance",
               tickformat=".0%",
               range=[0, feature_importance_df["Importance"].max()*1.18]),
    yaxis=dict(**PLOTLY_LAYOUT_BASE["yaxis"],
               title="", tickfont=dict(size=11)),
    title=dict(text="🧠 ML FEATURE IMPORTANCE — Injury Risk Drivers",
               font=dict(size=14, color=C_TEXT), x=0.5, xanchor="center"),
    height=380,
    bargap=0.30,
)

# ── FIG 3 — Gauge for Highest Risk Player ───────────────────
gauge_val  = float(highest_risk_player["Injury_Probability_pct"])
gauge_name = highest_risk_player["Player_Name"]
gauge_pos  = highest_risk_player["Position"]

fig_gauge = go.Figure(go.Indicator(
    mode="gauge+number+delta",
    value=gauge_val,
    number=dict(suffix="%", font=dict(size=44, color=C_CRIMSON)),
    delta=dict(reference=30, increasing=dict(color=C_CRIMSON),
               decreasing=dict(color=C_EMERALD), font=dict(size=16)),
    gauge=dict(
        axis=dict(range=[0, 100], tickwidth=1,
                  tickcolor=C_SLATE, tickfont=dict(color=C_SLATE, size=11)),
        bar=dict(color=C_CRIMSON, thickness=0.25),
        bgcolor=C_GRID,
        borderwidth=1,
        bordercolor=C_BORDER,
        steps=[
            dict(range=[0,  30], color="rgba(16,185,129,0.18)"),
            dict(range=[30, 55], color="rgba(245,158,11,0.18)"),
            dict(range=[55,100], color="rgba(220,20,60,0.22)"),
        ],
        threshold=dict(
            line=dict(color=C_CRIMSON, width=3),
            thickness=0.80,
            value=55
        )
    ),
    title=dict(
        text=f"<b>{gauge_name}</b><br>"
             f"<span style='font-size:13px;color:{C_SLATE}'>"
             f"Position: {gauge_pos} · Week 21 Injury Risk Probability</span>",
        font=dict(size=16, color=C_TEXT)
    )
))

fig_gauge.update_layout(
    paper_bgcolor=C_CARD,
    font=dict(family="'IBM Plex Mono', monospace", color=C_TEXT),
    margin=dict(l=40, r=40, t=80, b=30),
    height=360,
)

print("\n✅ All 3 Plotly figures generated.")

# ════════════════════════════════════════════════════════════
# STEP 4 — STANDALONE HTML DASHBOARD EXPORT
# ════════════════════════════════════════════════════════════

scatter_html = fig_scatter.to_html(full_html=False, include_plotlyjs=False)
bar_html     = fig_bar.to_html    (full_html=False, include_plotlyjs=False)
gauge_html   = fig_gauge.to_html  (full_html=False, include_plotlyjs=False)

# ── Player Risk Table rows ────────────────────────────────────
def risk_badge(level):
    if "HIGH" in level:
        return f'<span class="badge badge-red">{level}</span>'
    elif "MODERATE" in level:
        return f'<span class="badge badge-amber">{level}</span>'
    return f'<span class="badge badge-green">{level}</span>'

table_rows = ""
for _, row in df_w21.iterrows():
    prob = row["Injury_Probability_pct"]
    bar_pct = int(prob)
    bar_color = "#DC143C" if prob >= 55 else ("#F59E0B" if prob >= 30 else "#10B981")
    table_rows += f"""
    <tr>
      <td class="td-name">{row['Player_Name']}</td>
      <td class="td-pos">{row['Position']}</td>
      <td>{row['ACWR']:.2f}</td>
      <td>{row['Fatigue_Index']:.1f}</td>
      <td>
        <div class="prob-bar-wrap">
          <div class="prob-bar" style="width:{bar_pct}%;background:{bar_color}"></div>
          <span class="prob-label">{prob}%</span>
        </div>
      </td>
      <td>{risk_badge(row['Risk_Level'])}</td>
    </tr>"""

# ── AUC badge ────────────────────────────────────────────────
auc_color   = "#10B981" if auc_score >= 0.80 else ("#F59E0B" if auc_score >= 0.70 else "#DC143C")

# ── KPI VALUES ───────────────────────────────────────────────
kpi_acwr    = f"{squad_avg_acwr:.2f}"
kpi_red     = str(red_zone_count)
kpi_moderate= str((df_w21["Injury_Probability_pct"].between(30,54)).sum())
kpi_auc     = f"{auc_score:.3f}"

acwr_color  = "#DC143C" if squad_avg_acwr > 1.3 else ("#F59E0B" if squad_avg_acwr > 1.0 else "#10B981")

html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Football Injury Prediction Engine</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;600;700&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap" rel="stylesheet">
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

    :root {{
      --bg:        #0D1117;
      --card:      #161B22;
      --border:    #30363D;
      --crimson:   #DC143C;
      --emerald:   #10B981;
      --amber:     #F59E0B;
      --slate:     #8B949E;
      --text:      #E6EDF3;
      --text-dim:  #7D8590;
      --grid:      #21262D;
      --mono:      'IBM Plex Mono', monospace;
      --sans:      'IBM Plex Sans', sans-serif;
    }}

    html {{ scroll-behavior: smooth; }}

    body {{
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      min-height: 100vh;
      line-height: 1.6;
    }}

    /* ── HEADER ── */
    .header {{
      background: linear-gradient(135deg, #0D1117 0%, #1A0A0E 50%, #0D1117 100%);
      border-bottom: 1px solid var(--border);
      padding: 28px 40px 24px;
      display: flex; align-items: center; justify-content: space-between;
      position: relative; overflow: hidden;
    }}
    .header::before {{
      content: '';
      position: absolute; inset: 0;
      background: radial-gradient(ellipse 60% 80% at 15% 50%, rgba(220,20,60,0.08), transparent);
      pointer-events: none;
    }}
    .header-left {{ display: flex; align-items: center; gap: 16px; }}
    .header-icon {{
      width: 52px; height: 52px; border-radius: 12px;
      background: linear-gradient(135deg, #DC143C, #7F0021);
      display: flex; align-items: center; justify-content: center;
      font-size: 24px; box-shadow: 0 0 20px rgba(220,20,60,0.35);
    }}
    .header-title {{
      font-family: var(--mono); font-size: 22px; font-weight: 700;
      letter-spacing: -0.5px; color: var(--text);
    }}
    .header-sub {{
      font-family: var(--mono); font-size: 11px; color: var(--slate);
      letter-spacing: 2px; text-transform: uppercase; margin-top: 2px;
    }}
    .header-right {{ display: flex; align-items: center; gap: 12px; }}
    .model-badge {{
      background: rgba(220,20,60,0.12); border: 1px solid rgba(220,20,60,0.3);
      color: var(--crimson); font-family: var(--mono); font-size: 11px;
      padding: 6px 14px; border-radius: 6px; letter-spacing: 1px;
    }}
    .week-badge {{
      background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.3);
      color: var(--emerald); font-family: var(--mono); font-size: 11px;
      padding: 6px 14px; border-radius: 6px; letter-spacing: 1px;
    }}

    /* ── CONTENT WRAPPER ── */
    .main {{ padding: 28px 40px; max-width: 1400px; margin: 0 auto; }}

    /* ── SECTION LABELS ── */
    .section-label {{
      font-family: var(--mono); font-size: 10px; letter-spacing: 3px;
      text-transform: uppercase; color: var(--slate);
      margin-bottom: 14px; display: flex; align-items: center; gap: 10px;
    }}
    .section-label::after {{
      content: ''; flex: 1; height: 1px; background: var(--border);
    }}

    /* ── KPI GRID ── */
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(4,1fr); gap: 16px;
      margin-bottom: 32px;
    }}
    .kpi-card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 20px 22px;
      position: relative; overflow: hidden;
      transition: transform .2s, border-color .2s;
    }}
    .kpi-card:hover {{ transform: translateY(-2px); border-color: var(--slate); }}
    .kpi-card::before {{
      content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px;
      border-radius: 12px 12px 0 0;
    }}
    .kpi-card.danger::before  {{ background: var(--crimson); }}
    .kpi-card.warning::before {{ background: var(--amber); }}
    .kpi-card.safe::before    {{ background: var(--emerald); }}
    .kpi-card.info::before    {{ background: #58A6FF; }}
    .kpi-label {{
      font-family: var(--mono); font-size: 10px; letter-spacing: 2px;
      text-transform: uppercase; color: var(--slate); margin-bottom: 8px;
    }}
    .kpi-value {{
      font-family: var(--mono); font-size: 34px; font-weight: 700;
      line-height: 1; margin-bottom: 4px;
    }}
    .kpi-card.danger  .kpi-value {{ color: var(--crimson); }}
    .kpi-card.warning .kpi-value {{ color: var(--amber); }}
    .kpi-card.safe    .kpi-value {{ color: var(--emerald); }}
    .kpi-card.info    .kpi-value {{ color: #58A6FF; }}
    .kpi-sub {{
      font-size: 12px; color: var(--text-dim);
    }}

    /* ── PLOT CARDS ── */
    .plot-row {{
      display: grid; gap: 20px; margin-bottom: 24px;
    }}
    .plot-row-2 {{ grid-template-columns: 1fr 1fr; }}
    .plot-row-1 {{ grid-template-columns: 1fr; }}

    .plot-card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; overflow: hidden;
    }}
    .plot-card-header {{
      padding: 14px 20px 0; border-bottom: 1px solid var(--border);
      background: rgba(0,0,0,0.2);
    }}
    .plot-card-title {{
      font-family: var(--mono); font-size: 12px; color: var(--text-dim);
      text-transform: uppercase; letter-spacing: 1.5px; padding-bottom: 12px;
    }}
    .plot-card-body {{ padding: 4px; }}

    /* ── ALERT BANNER ── */
    .alert-banner {{
      background: rgba(220,20,60,0.08);
      border: 1px solid rgba(220,20,60,0.25);
      border-left: 4px solid var(--crimson);
      border-radius: 10px; padding: 14px 20px;
      display: flex; align-items: center; gap: 14px;
      margin-bottom: 24px; font-size: 13px; color: var(--text);
    }}
    .alert-icon {{ font-size: 20px; }}

    /* ── TABLE ── */
    .table-card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; overflow: hidden; margin-bottom: 32px;
    }}
    .table-header {{
      padding: 16px 24px; border-bottom: 1px solid var(--border);
      display: flex; justify-content: space-between; align-items: center;
    }}
    .table-title {{ font-family: var(--mono); font-size: 13px; color: var(--text); }}
    .table-count {{
      font-family: var(--mono); font-size: 11px; color: var(--slate);
      background: var(--grid); padding: 4px 10px; border-radius: 20px;
    }}
    table {{ width: 100%; border-collapse: collapse; }}
    thead tr {{ background: var(--grid); }}
    th {{
      padding: 10px 16px; font-family: var(--mono); font-size: 10px;
      text-transform: uppercase; letter-spacing: 1.5px; color: var(--slate);
      text-align: left; white-space: nowrap;
    }}
    td {{
      padding: 11px 16px; font-size: 13px; border-bottom: 1px solid var(--grid);
      white-space: nowrap;
    }}
    tbody tr:hover {{ background: rgba(255,255,255,0.02); }}
    tbody tr:last-child td {{ border-bottom: none; }}
    .td-name {{ font-weight: 600; color: var(--text); }}
    .td-pos {{
      font-family: var(--mono); font-size: 11px; color: var(--slate);
      background: var(--grid); padding: 2px 8px; border-radius: 4px; display: inline-block;
    }}

    /* ── PROBABILITY BAR ── */
    .prob-bar-wrap {{
      display: flex; align-items: center; gap: 10px; min-width: 140px;
    }}
    .prob-bar {{
      height: 6px; border-radius: 3px; transition: width .4s ease;
      min-width: 4px;
    }}
    .prob-label {{ font-family: var(--mono); font-size: 12px; color: var(--text); }}

    /* ── BADGES ── */
    .badge {{
      font-family: var(--mono); font-size: 10px; letter-spacing: 0.5px;
      padding: 3px 10px; border-radius: 20px; font-weight: 600;
    }}
    .badge-red   {{ background:rgba(220,20,60,0.15);  color:var(--crimson); border:1px solid rgba(220,20,60,0.3); }}
    .badge-amber {{ background:rgba(245,158,11,0.15); color:var(--amber);   border:1px solid rgba(245,158,11,0.3); }}
    .badge-green {{ background:rgba(16,185,129,0.15); color:var(--emerald); border:1px solid rgba(16,185,129,0.3); }}

    /* ── FOOTER ── */
    .footer {{
      border-top: 1px solid var(--border); padding: 20px 40px;
      display: flex; justify-content: space-between; align-items: center;
      font-family: var(--mono); font-size: 11px; color: var(--text-dim);
    }}
    .footer-dot {{ width:6px; height:6px; border-radius:50%; background:var(--crimson); display:inline-block; margin-right:8px; animation: pulse 2s infinite; }}
    @keyframes pulse {{ 0%,100% {{ opacity:1; }} 50% {{ opacity:.3; }} }}

    /* ── RESPONSIVE ── */
    @media (max-width: 900px) {{
      .main {{ padding: 16px 16px; }}
      .kpi-grid {{ grid-template-columns: repeat(2,1fr); }}
      .plot-row-2 {{ grid-template-columns: 1fr; }}
      .header {{ padding: 20px 16px; }}
    }}
  </style>
</head>
<body>

<!-- ══ HEADER ══ -->
<header class="header">
  <div class="header-left">
    <div class="header-icon">⚽</div>
    <div>
      <div class="header-title">INJURY PREDICTION ENGINE</div>
      <div class="header-sub">Football Workload &amp; Medical Analytics Platform</div>
    </div>
  </div>
  <div class="header-right">
    <div class="model-badge">RandomForest · AUC {kpi_auc}</div>
    <div class="week-badge">▶ WEEK 21 FORECAST</div>
  </div>
</header>

<!-- ══ MAIN ══ -->
<main class="main">

  <!-- KPI CARDS -->
  <div class="section-label">Squad Overview — Week 21 Risk Assessment</div>
  <div class="kpi-grid">
    <div class="kpi-card danger">
      <div class="kpi-label">🔴 Red Zone Players</div>
      <div class="kpi-value">{kpi_red}</div>
      <div class="kpi-sub">Injury Prob ≥ 55%</div>
    </div>
    <div class="kpi-card warning">
      <div class="kpi-label">🟡 Moderate Risk</div>
      <div class="kpi-value">{kpi_moderate}</div>
      <div class="kpi-sub">Injury Prob 30–54%</div>
    </div>
    <div class="kpi-card {'danger' if squad_avg_acwr > 1.3 else 'warning' if squad_avg_acwr > 1.0 else 'safe'}">
      <div class="kpi-label">⚡ Squad Avg ACWR</div>
      <div class="kpi-value">{kpi_acwr}</div>
      <div class="kpi-sub">{'⚠ Above optimal range' if squad_avg_acwr > 1.3 else 'Within normal range'}</div>
    </div>
    <div class="kpi-card info">
      <div class="kpi-label">🧠 Model AUC-ROC</div>
      <div class="kpi-value">{kpi_auc}</div>
      <div class="kpi-sub">RF Classifier · 200 trees</div>
    </div>
  </div>

  <!-- ALERT BANNER -->
  <div class="alert-banner">
    <span class="alert-icon">🚨</span>
    <div>
      <strong>Highest Risk Player: {highest_risk_player['Player_Name']}</strong>
      ({highest_risk_player['Position']}) &nbsp;·&nbsp;
      Injury Probability: <strong style="color:var(--crimson)">{highest_risk_player['Injury_Probability_pct']}%</strong>
      &nbsp;·&nbsp; ACWR: <strong>{highest_risk_player['ACWR']:.2f}</strong>
      &nbsp;·&nbsp; Fatigue: <strong>{highest_risk_player['Fatigue_Index']:.1f}/10</strong>
      &nbsp;—&nbsp; <em>Recommend reduced training load and physiotherapy evaluation.</em>
    </div>
  </div>

  <!-- SCATTER + GAUGE -->
  <div class="section-label">Risk Mapping &amp; Player Monitoring</div>
  <div class="plot-row plot-row-2" style="grid-template-columns:3fr 2fr;">
    <div class="plot-card">
      <div class="plot-card-header"><div class="plot-card-title">Risk Zone Scatter — ACWR vs Fatigue Index</div></div>
      <div class="plot-card-body">{scatter_html}</div>
    </div>
    <div class="plot-card">
      <div class="plot-card-header"><div class="plot-card-title">Highest Risk Player — Injury Probability Gauge</div></div>
      <div class="plot-card-body">{gauge_html}</div>
    </div>
  </div>

  <!-- FEATURE IMPORTANCE -->
  <div class="section-label">ML Model Insights — Injury Risk Drivers</div>
  <div class="plot-row plot-row-1">
    <div class="plot-card">
      <div class="plot-card-header"><div class="plot-card-title">Feature Importance — What Drives Muscle Injuries?</div></div>
      <div class="plot-card-body">{bar_html}</div>
    </div>
  </div>

  <!-- PLAYER RISK TABLE -->
  <div class="section-label">Full Squad Risk Register — Week 21</div>
  <div class="table-card">
    <div class="table-header">
      <div class="table-title">📋 Player-by-Player Risk Assessment</div>
      <div class="table-count">{N_PLAYERS} players · Sorted by Risk</div>
    </div>
    <table>
      <thead>
        <tr>
          <th>Player</th><th>Position</th><th>ACWR</th>
          <th>Fatigue</th><th>Injury Probability</th><th>Risk Level</th>
        </tr>
      </thead>
      <tbody>{table_rows}</tbody>
    </table>
  </div>

</main>

<!-- ══ FOOTER ══ -->
<footer class="footer">
  <div><span class="footer-dot"></span>Football Injury Prediction Engine · Sports Science &amp; Medical Analytics</div>
  <div>Model: RandomForestClassifier · Features: GPS + Biometric + ACWR · Week 21 Forecast</div>
</footer>

</body>
</html>"""

# ── WRITE & DOWNLOAD ──────────────────────────────────────────
output_filename = "Injury_Predictor_Dashboard.html"

with open(output_filename, "w", encoding="utf-8") as f:
    f.write(html_template)

print(f"\n✅ Dashboard exported → {output_filename}")
print(f"   File size: {len(html_template)/1024:.1f} KB")

if IN_COLAB:
    files.download(output_filename)
    print("📥 Auto-download triggered in Colab.")
else:
    print("💡 Run in Google Colab for auto-download, or open the file locally.")

print("\n" + "="*60)
print("  ⚽ INJURY PREDICTION ENGINE — COMPLETE")
print(f"  Squad: {N_PLAYERS} players | Training weeks: {N_WEEKS}")
print(f"  Model AUC-ROC: {auc_score:.3f}")
print(f"  Red Zone Players (Week 21): {red_zone_count}/{N_PLAYERS}")
print(f"  Highest Risk: {highest_risk_player['Player_Name']} "
      f"({highest_risk_player['Injury_Probability_pct']}%)")
print("="*60)
