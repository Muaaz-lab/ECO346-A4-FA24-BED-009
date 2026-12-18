"""
ECO346 - Assignment 4 (Fall 2026), Section A
Data Visualization Techniques for Economists

Reproducible pipeline: reads every file directly from the course repository
(no local copies), computes district and provincial food-insecurity shares
from PSLM 2019-20, and writes all figures (SVG) to figures/ and the derived
tables to outputs/.

Runs either as a script or inside a notebook cell (Jupyter / Google Colab):
  - as a script:        python code/a4_analysis.py
  - in a Colab cell:    paste this file into a cell and run it, or run
                        !python code/a4_analysis.py  after cloning the repo
Deps: pandas, numpy, geopandas, pyogrio, shapely, pyproj, mapclassify, matplotlib
      (in Colab: !pip -q install geopandas mapclassify pyogrio)
"""
from __future__ import annotations

import os
import tempfile
import urllib.request
from pathlib import Path

import geopandas as gpd
import mapclassify as mc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# --------------------------------------------------------------------------
# 0. Paths, source URLs, constants
# --------------------------------------------------------------------------
def _resolve_dirs():
    """Work out where figures/ and outputs/ should live, both when this file
    is run as a script (__file__ exists) and when it is pasted into a
    notebook cell such as Google Colab (__file__ does not exist)."""
    if "__file__" in globals():                      # running as a .py script
        here = Path(__file__).resolve().parent       # .../code
        return here, here.parent                     # code dir, repo root
    if os.environ.get("A4_CODE_DIR"):                # explicit override
        here = Path(os.environ["A4_CODE_DIR"]).resolve()
        return here, here.parent
    cwd = Path.cwd().resolve()                       # notebook / Colab
    if cwd.name == "code":                           # notebook started inside code/
        return cwd, cwd.parent
    if (cwd / "code").is_dir():                      # notebook at the repo root
        return cwd / "code", cwd
    return cwd, cwd                                  # e.g. /content in Colab


HERE, ROOT = _resolve_dirs()
FIG = ROOT / "figures"
OUT = HERE / "outputs"
FIG.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

BASE = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
URL_HH = BASE + "pslm_hh_subset.csv"
URL_CODES = BASE + "geo/pslm2019_district_codes.csv"
URL_MAP = BASE + "geo/pak_districts_pslm2019.gpkg"

FOCUS_REG = "FA24-BED-009"
FOCUS_K = ((9 - 1) % 126) + 1  # last three digits N = 9 -> k = 9

# Projection: Pakistan Albers Equal-Area Conic (WGS84)
AEA = ("+proj=aea +lat_0=30 +lon_0=69 +lat_1=25 +lat_2=37 "
       "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs")
PROJ_NOTE = ("Projection: Albers Equal-Area Conic (WGS84), standard parallels "
             "25°N and 37°N, central meridian 69°E")

# Same five-colour sequential palette (ColorBrewer YlOrRd) for every map
PALETTE = ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"]
GRAY = "#d4d4d4"
PROV_COLORS = {"Khyber Pakhtunkhwa": "#1b9e77",
               "Punjab": "#7570b3",
               "Sindh": "#e7298a",
               "Balochistan": "#d95f02"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "svg.fonttype": "none",          # keep text as text in SVG
    "svg.hashsalt": "eco346-a4",     # stable element ids -> identical SVG on every run
    "axes.titlesize": 12.5,
    "figure.dpi": 110,
})
PREVIEW_DIR = os.environ.get("A4_PREVIEW_DIR")  # optional PNG copies for review


def save(fig, name: str):
    fig.savefig(FIG / f"{name}.svg", format="svg", bbox_inches="tight",
                metadata={"Date": None})
    if PREVIEW_DIR:
        Path(PREVIEW_DIR).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(PREVIEW_DIR) / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# 1. Read data directly from the course repository
# --------------------------------------------------------------------------
def read_geo(url):
    """Read the GeoPackage straight from the repository URL. If the local
    GDAL build cannot stream https URLs (some Colab images), fall back to
    streaming the same URL to a temporary file inside this code path."""
    try:
        return gpd.read_file(url)
    except Exception as exc:  # pragma: no cover - environment fallback
        print(f"[info] direct URL read failed ({exc}); streaming to a temp file")
        tmp = Path(tempfile.gettempdir()) / Path(url).name
        urllib.request.urlretrieve(url, tmp)
        return gpd.read_file(tmp)


hh = pd.read_csv(URL_HH, low_memory=False)
codes = pd.read_csv(URL_CODES)                      # 126 districts, in order
gdf = read_geo(URL_MAP).to_crs(AEA)                 # 133 map units

codes["rank"] = np.arange(1, len(codes) + 1)        # k-th district in file order
focus_code = int(codes.loc[codes["rank"] == FOCUS_K, "dist_code"].iloc[0])
focus_name = codes.loc[codes["dist_code"] == focus_code, "pslm_name"].iloc[0]

# Food insecurity: fies_raw >= 4; missing fies_raw excluded from every share
resp = hh.dropna(subset=["fies_raw"]).copy()
resp["fi"] = (resp["fies_raw"] >= 4).astype(float)


def wshare(df):
    """Survey-weighted share of food-insecure households, in percent."""
    return 100.0 * np.average(df["fi"], weights=df["hhweight"])


# --------------------------------------------------------------------------
# 2. Q1 - district shares and the join
# --------------------------------------------------------------------------
dist = (hh.groupby("dist_code")
          .agg(n_hh=("hhid", "size"), n_resp=("fies_raw", "count"))
          .reset_index())
dist = dist.merge(resp.groupby("dist_code").agg(n_insecure=("fi", "sum")),
                  on="dist_code", how="left")
w = (resp.groupby("dist_code")
         .apply(lambda d: wshare(d))
         .rename("wshare").reset_index())
dist = dist.merge(w, on="dist_code", how="left")
dist = codes.merge(dist, on="dist_code", how="left")
assert len(dist) == 126 and dist["wshare"].notna().all()
prov_map = dict(zip(gdf.loc[gdf["in_pslm"] == 1, "dist_code"].astype(int),
                    gdf.loc[gdf["in_pslm"] == 1, "pslm_prov"].astype(int)))
dist["pslm_prov"] = dist["dist_code"].map(prov_map)

# Join to the map on dist_code
gdf["dist_code"] = gdf["dist_code"].astype("Int64")
mp = gdf.merge(dist[["dist_code", "wshare", "n_hh", "n_resp", "n_insecure"]],
               on="dist_code", how="left")
n_units_with_value = int(mp["wshare"].notna().sum())
n_not_surveyed = int(mp["wshare"].isna().sum())
small = dist[dist["n_hh"] < 50].copy()
small_codes = set(small["dist_code"])
n_small = len(small)

print("=" * 70)
print(f"Q1  map units: {len(mp)} | with a value: {n_units_with_value} | "
      f"not surveyed: {n_not_surveyed} | districts with <50 hh: {n_small}")
print(f"    households: {len(hh)} | with fies_raw: {len(resp)} | missing: {hh['fies_raw'].isna().sum()}")
print("    small-sample districts:")
print(small[["dist_code", "pslm_name", "n_hh", "n_resp", "n_insecure", "wshare"]]
      .to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# --------------------------------------------------------------------------
# 3. Q2 - two classifications (5 classes each)
# --------------------------------------------------------------------------
v = dist["wshare"].to_numpy()
q5 = mc.Quantiles(v, k=5)
fj5 = mc.FisherJenks(v, k=5)
dist["cls_q"] = q5.yb + 1      # 1 = lowest ... 5 = highest
dist["cls_fj"] = fj5.yb + 1


def breaks_table(clf, name):
    rows = []
    lo = v.min()
    for i, hi in enumerate(clf.bins):
        rows.append({"scheme": name, "class": i + 1,
                     "lower": lo if i == 0 else clf.bins[i - 1],
                     "upper": hi, "n_districts": int(clf.counts[i])})
        lo = hi
    return pd.DataFrame(rows)


bt = pd.concat([breaks_table(q5, "Quantile"), breaks_table(fj5, "Fisher-Jenks")],
               ignore_index=True)
print("\nQ2  class breaks (upper limits, %)")
print(bt.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print("    quantile breaks:", [round(b, 2) for b in q5.bins])
print("    fisher-jenks breaks:", [round(b, 2) for b in fj5.bins])


def class_labels(bins, vmin):
    lo = vmin
    out = []
    for b in bins:
        out.append(f"{lo:.1f}–{b:.1f}")
        lo = b
    return out


labels_q = class_labels(q5.bins, v.min())
labels_fj = class_labels(fj5.bins, v.min())


# --------------------------------------------------------------------------
# 4. Q3 - province shares
# --------------------------------------------------------------------------
prov_names = {1: "Khyber Pakhtunkhwa", 2: "Punjab", 3: "Sindh", 4: "Balochistan"}
resp = resp.assign(pslm_prov=resp["dist_code"].map(prov_map))
prov = (resp.groupby("pslm_prov")
        .apply(lambda d: pd.Series({"wshare": wshare(d), "n_resp": len(d)}))
        .reset_index())
prov["province"] = prov["pslm_prov"].map(prov_names)
prov["n_hh"] = prov["pslm_prov"].map(hh["dist_code"].map(prov_map).value_counts())
print("\nQ3  provincial weighted shares (%)")
print(prov[["pslm_prov", "province", "wshare", "n_hh", "n_resp"]]
      .to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# --------------------------------------------------------------------------
# 5. Design-based standard errors (strata: prov x urban/rural, cluster: psu)
#    Used for Q4 reliability and the Q5 redesign.
# --------------------------------------------------------------------------

def svy_share_se(df, ycol="fi", wcol="hhweight"):
    """Weighted share (fraction) and linearised SE with psu clusters,
    stratified by province x urban/rural."""
    df = df.copy()
    W = df[wcol].sum()
    p = (df[wcol] * df[ycol]).sum() / W
    df["z"] = df[wcol] * (df[ycol] - p) / W
    z = df.groupby(["pslm_prov", "urban_rural", "psu"])["z"].sum().reset_index()
    var = 0.0
    for _, g in z.groupby(["pslm_prov", "urban_rural"]):
        nh = len(g)
        if nh > 1:
            var += nh / (nh - 1) * ((g["z"] - g["z"].mean()) ** 2).sum()
    return p, np.sqrt(var)


se_rows = []
for dc, d in resp.groupby("dist_code"):
    p, se = svy_share_se(d)
    se_rows.append({"dist_code": dc, "share": p * 100, "se": se * 100,
                    "ci_lo": max(0.0, (p - 1.96 * se) * 100),
                    "ci_hi": min(100.0, (p + 1.96 * se) * 100)})
ci = pd.DataFrame(se_rows)
dist = dist.merge(ci, on="dist_code", how="left")
dist["ci_width"] = dist["ci_hi"] - dist["ci_lo"]

# focus district facts
fr = dist.loc[dist["dist_code"] == focus_code].iloc[0]
print(f"\nQ4  focus district: k={FOCUS_K} -> {focus_name} (dist_code {focus_code})")
print(f"    share={fr.wshare:.2f}%  n_hh={int(fr.n_hh)}  n_resp={int(fr.n_resp)}  "
      f"insecure hh (unweighted)={int(fr.n_insecure)}  class Q={int(fr.cls_q)}  class FJ={int(fr.cls_fj)}")
print(f"    95% CI [{fr.ci_lo:.1f}, {fr.ci_hi:.1f}]  se={fr.se:.2f}")

# --------------------------------------------------------------------------
# 6. Tables for the repository
# --------------------------------------------------------------------------
out_tbl = dist[["rank", "dist_code", "pslm_name", "n_hh", "n_resp", "n_insecure",
                "wshare", "cls_q", "cls_fj", "se", "ci_lo", "ci_hi"]].copy()
out_tbl.columns = ["rank", "dist_code", "district", "households", "households_responding",
                   "insecure_households_unweighted", "share_pct", "class_quantile",
                   "class_fisher_jenks", "se_pct", "ci95_lo", "ci95_hi"]
out_tbl.to_csv(OUT / "district_shares.csv", index=False, float_format="%.4f")
bt.to_csv(OUT / "class_breaks.csv", index=False, float_format="%.4f")
prov.to_csv(OUT / "province_shares.csv", index=False, float_format="%.4f")

# ==========================================================================
# 7. FIGURES
# ==========================================================================
FOOT_Q = ("Food insecurity: household reports 4 or more of the 8 FIES items "
          "(fies_raw ≥ 4); survey-weighted with hhweight; missing FIES excluded.\n"
          "Source: PSLM 2019–20 household file, course repository "
          "(rafi-amiruddin/DVTE).  " + PROJ_NOTE + ".")


def draw_district_map(ax, gdf_plot, bins, labels, title, show_legend=True,
                      legend_title="Share of food-insecure households (%)",
                      annotate_gray=True):
    """Choropleth of the 126 surveyed districts + gray not-surveyed units."""
    d = gdf_plot.copy()
    d["cls"] = pd.cut(d["wshare"], bins=[-np.inf] + list(bins),
                      labels=False, right=True)
    # gray units
    nd = d[d["wshare"].isna()]
    sv = d[d["wshare"].notna()]
    nd.plot(ax=ax, color=GRAY, edgecolor="#9a9a9a", linewidth=0.4, zorder=1)
    sv.plot(ax=ax, color=[PALETTE[int(c)] for c in sv["cls"]],
            edgecolor="white", linewidth=0.35, zorder=2)
    # mark districts with fewer than 50 households (hatched overlay)
    sm = sv[sv["n_hh"] < 50]
    # diagonal hatch overlay marks the small-sample districts
    plt.rcParams["hatch.linewidth"] = 1.25
    sm.plot(ax=ax, facecolor="none", edgecolor="#111111", linewidth=1.0,
            hatch="//////", zorder=3)
    plt.rcParams["hatch.linewidth"] = 1.0
    # direct "Not surveyed" labels inside the two large gray units
    for name, label in [("Gilgit-Baltistan", "Not surveyed"),
                        ("Chagai", "Not surveyed")]:
        row = nd[nd["district"] == name]
        if len(row):
            pt = row.geometry.representative_point().iloc[0]
            ax.text(pt.x, pt.y, label, ha="center", va="center", fontsize=8.5,
                    color="#3a3a3a", style="italic", zorder=5)
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", pad=6)
    ax.set_axis_off()
    x0, y0, x1, y1 = gdf_plot.total_bounds
    ax.set_xlim(x0 - 20000, x1 + 20000)
    ax.set_ylim(y0 - 20000, y1 + 20000)
    if show_legend:
        handles = [Patch(facecolor=PALETTE[i], edgecolor="white", label=labels[i])
                   for i in range(5)]
        handles.append(Patch(facecolor=GRAY, edgecolor="#9a9a9a",
                             label="Not surveyed (no data)"))
        handles.append(Patch(facecolor="white", edgecolor="#1a1a1a", hatch="//////",
                             label=f"Fewer than 50 households (n = {n_small})"))
        ax.legend(handles=handles, title=legend_title, loc="upper left",
                  bbox_to_anchor=(0.0, 1.0), fontsize=8.6, title_fontsize=8.8,
                  frameon=True, framealpha=0.95, edgecolor="#cccccc",
                  borderpad=0.7, labelspacing=0.55, handlelength=1.6)
    return ax


def footer(fig, text=FOOT_Q, y=0.035):
    fig.text(0.01, y, text, fontsize=7.6, color="#444444", ha="left", va="bottom",
             linespacing=1.45)


# ---- Figure 3: two maps side by side (quantile vs Fisher-Jenks) -----------
fig, axes = plt.subplots(1, 2, figsize=(15.5, 8.6))
draw_district_map(axes[0], mp, q5.bins, labels_q,
                  "A. Quantile breaks (5 classes): food insecurity by district, PSLM 2019–20")
draw_district_map(axes[1], mp, fj5.bins, labels_fj,
                  "B. Fisher–Jenks breaks (5 classes): food insecurity by district, PSLM 2019–20")
fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.115, wspace=0.02)
footer(fig)
save(fig, "fig3_two_classifications")

# ---- Figures 1 and 2: the same two maps as standalone panels --------------
for name, bins, labels, ttl in [
    ("fig1_quantile_map", q5.bins, labels_q,
     "Food insecurity by district, PSLM 2019–20 — quantile breaks (5 classes)"),
    ("fig2_fisher_jenks_map", fj5.bins, labels_fj,
     "Food insecurity by district, PSLM 2019–20 — Fisher–Jenks breaks (5 classes)")]:
    fig, ax = plt.subplots(figsize=(8.2, 8.9))
    draw_district_map(ax, mp, bins, labels, ttl)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.945, bottom=0.105)
    footer(fig, y=0.03)
    save(fig, name)

# ---- Figure 4: province map beside district map, one common colour scale --
prov_geo = mp[mp["wshare"].notna()].dissolve(by="pslm_prov", as_index=False,
                                             aggfunc={"wshare": "mean"})
# weighted province share (not the mean of district shares)
prov_geo = prov_geo.drop(columns=["wshare"]).merge(
    prov[["pslm_prov", "province", "wshare"]], on="pslm_prov", how="left")
prov_geo["pslm_prov"] = prov_geo["pslm_prov"].astype(float)

fig, axes = plt.subplots(1, 2, figsize=(15.5, 8.6))
draw_district_map(axes[0], mp, q5.bins, labels_q,
                  "A. Districts: food insecurity by district, PSLM 2019–20 (quantile breaks)")
ax = axes[1]
nd = mp[mp["wshare"].isna()]
nd.plot(ax=ax, color=GRAY, edgecolor="#9a9a9a", linewidth=0.4, zorder=1)
prov_geo["cls"] = pd.cut(prov_geo["wshare"], bins=[-np.inf] + list(q5.bins),
                         labels=False, right=True)
prov_geo.plot(ax=ax, color=[PALETTE[int(c)] for c in prov_geo["cls"]],
              edgecolor="white", linewidth=0.9, zorder=2)
# province labels with values
lab_pos = {"Khyber Pakhtunkhwa": (0.0, 0.0), "Punjab": (0.0, 0.0),
           "Sindh": (0.0, 0.0), "Balochistan": (0.0, 0.0)}
for _, r in prov_geo.iterrows():
    pt = r.geometry.representative_point()
    dx, dy = lab_pos[r["province"]]
    txt = f"{r['province']}\n{r.wshare:.1f}%"
    if r["province"] == "Punjab":
        txt = f"Punjab (incl. Islamabad)\n{r.wshare:.1f}%"
    ax.annotate(txt, xy=(pt.x, pt.y), xytext=(pt.x + dx, pt.y + dy),
                ha="center", va="center", fontsize=10.5, fontweight="bold",
                color="#1a1a1a",
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="none", alpha=0.72),
                zorder=6)
for name in ["Gilgit-Baltistan", "Chagai"]:
    row = nd[nd["district"] == name]
    if len(row):
        pt = row.geometry.representative_point().iloc[0]
        ax.text(pt.x, pt.y, "Not surveyed", ha="center", va="center", fontsize=8.5,
                color="#3a3a3a", style="italic", zorder=5)
ax.set_title("B. Provinces: weighted share by province, PSLM 2019–20 (same breaks and colours)",
             loc="left", fontsize=12.5, fontweight="bold", pad=6)
ax.set_axis_off()
x0, y0, x1, y1 = gdf.total_bounds
ax.set_xlim(x0 - 20000, x1 + 20000)
ax.set_ylim(y0 - 20000, y1 + 20000)
handles = [Patch(facecolor=PALETTE[i], edgecolor="white", label=labels_q[i]) for i in range(5)]
handles.append(Patch(facecolor=GRAY, edgecolor="#9a9a9a", label="Not surveyed (no data)"))
handles.append(Patch(facecolor="white", edgecolor="#1a1a1a", hatch="//////",
                     label=f"Fewer than 50 households (n = {n_small})"))
ax.legend(handles=handles, title="Share of food-insecure households (%)",
          loc="upper left", fontsize=8.6, title_fontsize=8.8, frameon=True,
          framealpha=0.95, edgecolor="#cccccc", borderpad=0.7, labelspacing=0.55,
          handlelength=1.6)
fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.115, wspace=0.02)
footer(fig, "Both panels use the same five quantile classes and colours. Province values are "
            "survey-weighted shares (Islamabad grouped with Punjab); provinces are unions of "
            "surveyed districts; unsurveyed units stay gray.\n" + FOOT_Q.split("\n")[0] + "\n"
            + "Source: PSLM 2019–20 household file, course repository (rafi-amiruddin/DVTE).  "
            + PROJ_NOTE + ".", y=0.028)
save(fig, "fig4_province_vs_district")

# ---- Figure 5: redesign - district shares with 95% CIs, sorted ------------
d5 = dist.merge(gdf[["dist_code", "district"]].dropna(subset=["dist_code"])
                .astype({"dist_code": int}), on="dist_code", how="left")
d5["province"] = d5["pslm_prov"].map(prov_names)
d5 = d5.sort_values("wshare", ascending=True).reset_index(drop=True)
nat = 100 * np.average(resp["fi"], weights=resp["hhweight"])
med_w = d5["ci_hi"].sub(d5["ci_lo"]).median()

fig, ax = plt.subplots(figsize=(9.6, 19.5))
y = np.arange(len(d5))
for i, r in d5.iterrows():
    col = PROV_COLORS[r["province"]]
    ax.plot([r.ci_lo, r.ci_hi], [i, i], color="#8c8c8c", lw=1.1, zorder=2,
            solid_capstyle="round")
    if r["n_hh"] < 50:
        ax.scatter(r.wshare, i, s=46, marker="D", facecolor="white",
                   edgecolor=col, linewidth=1.5, zorder=4)
    else:
        ax.scatter(r.wshare, i, s=36, color=col, zorder=4, edgecolor="white",
                   linewidth=0.5)
ax.axvline(nat, color="#333333", ls="--", lw=1.1, zorder=1)
ax.set_yticks(y)
ax.set_yticklabels([f"{r.district}  ({int(r.n_hh)})" for _, r in d5.iterrows()],
                   fontsize=7.0)
for tick, (_, r) in zip(ax.get_yticklabels(), d5.iterrows()):
    tick.set_color("#333333")
    if r["dist_code"] == focus_code:
        tick.set_fontweight("bold")
        tick.set_color("#b2182b")
ax.set_ylim(-0.9, len(d5) - 0.1)
ax.set_xlim(-1, 76)
ax.set_xlabel("Share of food-insecure households (%), survey-weighted, with 95% confidence interval",
              fontsize=9.8)
ax.grid(axis="x", color="#e6e6e6", lw=0.6, zorder=0)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
ax.tick_params(axis="x", labelsize=8.8)

# national average label (top, next to the dashed line)
ax.text(nat + 0.9, 1.2, f"National average {nat:.1f}%", fontsize=8.2,
        color="#333333", va="center")

# highlight the focus district (Hangu)
fy = int(d5.index[d5["dist_code"] == focus_code][0])
ax.annotate(f"Your focus district — {focus_name.title()}: {fr.wshare:.1f}%\n"
            f"95% CI {fr.ci_lo:.1f}–{fr.ci_hi:.1f}%, n = {int(fr.n_hh)} households",
            xy=(fr.ci_hi + 0.5, fy), xytext=(21, fy + 7.5), fontsize=8.6,
            color="#b2182b", fontweight="bold", va="center",
            arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.2,
                            connectionstyle="arc3,rad=-0.2"))
# annotate Awaran (top)
aw = d5.iloc[-1]
ax.annotate(f"Awaran: {aw.wshare:.1f}% on {int(aw.n_resp)} responding households\n"
            f"(95% CI {aw.ci_lo:.1f}–{aw.ci_hi:.1f})",
            xy=(aw.wshare + 1.5, len(d5) - 1), xytext=(43, len(d5) - 13), fontsize=8.6,
            color="#333333", va="center",
            arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0,
                            connectionstyle="arc3,rad=0.25"))
# note on precision in the empty right-hand space
ax.text(44, 64, "Median 95% CI width://n" + f"{med_w:.1f} percentage points",
        fontsize=8.6, color="#555555", va="center",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7f7f7", ec="#dddddd"))

handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=c,
                  markeredgecolor="white", markersize=7, label=p)
           for p, c in PROV_COLORS.items()]
handles.append(Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
                      markeredgecolor="#555555", markersize=6.5,
                      label="Fewer than 50 households"))
handles.append(Line2D([0], [0], color="#8c8c8c", lw=1.4, label="95% confidence interval"))
ax.legend(handles=handles, loc="center right", bbox_to_anchor=(0.995, 0.30),
          fontsize=8.2, frameon=True, framealpha=0.97, edgecolor="#cccccc",
          title="Colour = province", title_fontsize=8.6)
ax.set_title("District food-insecurity shares with 95% confidence intervals, PSLM 2019–20\n"
             "126 surveyed districts sorted by weighted share; households in brackets",
             loc="left", fontsize=12.0, fontweight="bold")
fig.text(0.01, 0.004,
         "Dots: survey-weighted share (hhweight). Whiskers: 95% CI from linearised standard errors, "
         "PSUs clustered within province × urban/rural strata.\n"
         "Source: PSLM 2019–20 household file, course repository (rafi-amiruddin/DVTE). "
         "Redesign of the quantile map (Question 2) for Question 5.",
         fontsize=7.6, color="#444444", ha="left", va="bottom", linespacing=1.4)
fig.subplots_adjust(left=0.29, right=0.985, top=0.965, bottom=0.042)
save(fig, "fig5_redesign_ci_dotplot")

# --------------------------------------------------------------------------
# 8. Console summary for the written answers
# --------------------------------------------------------------------------
print("\n--- summary ---")
print("district share range: %.2f (min) to %.2f (max)" % (v.min(), v.max()))
print("national weighted share: %.2f" % (100 * np.average(resp["fi"], weights=resp["hhweight"])))
print("quantile counts:", q5.counts, "FJ counts:", fj5.counts)
print("province table:")
print(prov[["pslm_prov", "province", "wshare", "n_hh"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
print("focus:", focus_name, focus_code, "rank", int(fr["rank"]), "share %.2f" % fr.wshare,
      "n", int(fr.n_hh), "resp", int(fr.n_resp), "insecure", int(fr.n_insecure),
      "cls_q", int(fr.cls_q), "cls_fj", int(fr.cls_fj),
      "CI %.1f-%.1f" % (fr.ci_lo, fr.ci_hi))
print("median CI width:", round(dist.ci_width.median(), 1))
print("districts whose CI includes national average:",
      int(((dist.ci_lo <= nat) & (dist.ci_hi >= nat)).sum()))
print("top 10:"); print(d5.sort_values("wshare", ascending=False).head(10)[["pslm_name", "district", "n_hh", "wshare", "ci_lo", "ci_hi", "cls_q", "cls_fj"]].to_string(index=False, float_format=lambda x: f"{x:.1f}"))
print("bottom 5:"); print(d5.sort_values("wshare").head(5)[["pslm_name", "n_hh", "wshare", "ci_lo", "ci_hi"]].to_string(index=False, float_format=lambda x: f"{x:.1f}"))
