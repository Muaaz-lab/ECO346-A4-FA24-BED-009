# ECO346 Assignment 4 — Food insecurity across Pakistan's districts (Fall 2026)

**Course:** ECO346 Data Visualization Techniques for Economists (Section A)
**Student:** Ahmad Muaaz — FA24-BED-009
**Focus district:** k = ((9 − 1) mod 126) + 1 = **9 → Hangu** (`dist_code` 109, Khyber Pakhtunkhwa)
**Language:** Python (pandas, geopandas, mapclassify, matplotlib)
**Due:** Tuesday 22 December 2026, 11:30 am

---

## Repository layout

```
ECO346-A4-FA24-BED-009/
├── code/
│   ├── a4_analysis.py          # full reproducible pipeline (reads data from the course repo)
│   └── outputs/
│       ├── district_shares.csv # 126 districts: share, n, class under both schemes, 95% CI
│       ├── class_breaks.csv    # break values of the two classifications
│       └── province_shares.csv # four provincial weighted shares
├── figures/                    # all SVG
│   ├── fig1_quantile_map.svg
│   ├── fig2_fisher_jenks_map.svg
│   ├── fig3_two_classifications.svg
│   ├── fig4_province_vs_district.svg
│   └── fig5_redesign_ci_dotplot.svg
└── README.md                   # this file — written answers
```

## Reproducing

```
pip install pandas numpy geopandas pyogrio shapely pyproj mapclassify matplotlib
python code/a4_analysis.py
```

The script reads every file directly from the course repository (no local copies):

- `https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/pslm_hh_subset.csv`
- `https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/geo/pslm2019_district_codes.csv`
- `https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/geo/pak_districts_pslm2019.gpkg`

**Definitions used throughout.** A household is food insecure if `fies_raw >= 4` (4 or more of the 8 FIES items). Households with a missing `fies_raw` are excluded from every share. District shares are survey-weighted with `hhweight`: share = 100 × Σ`hhweight`(food insecure) / Σ`hhweight`(non-missing). The household file has 19,556 rows, 18,939 with a non-missing `fies_raw` (617 excluded); the national weighted share is 12.9%.

**Map design (every map).** Projection: Albers Equal-Area Conic for Pakistan, WGS84, standard parallels 25°N and 37°N, central meridian 69°E. Same five-class sequential palette (ColorBrewer YlOrRd) in every map. Areas with no data are gray and labelled "not surveyed". Districts with fewer than 50 households are hatched. Each map has a title naming the variable, year and source, a legend with units, and the projection in the footer.

---

## 1. District shares and the join [8]

- For each of the **126 PSLM districts**: survey-weighted share of food-insecure households (`hhweight`) and number of households in the file (`n_hh`). Full table: `code/outputs/district_shares.csv`.
- Joined to the district map on `dist_code` (the map has **133** units: 126 surveyed districts + 7 units without a `dist_code`).
- **Map units that receive a value: 126** (out of 133).
- **Districts with fewer than 50 households: 7** — Awaran (46), Duki (37), Gwadar (49), Kohlu (44), Lasbela (43), Shaheed Sikandar Abad (37), Sherani (26).
- The 7 units without data (shown in gray, "not surveyed"): Panjgur, Jhal Magsi, Chagai, Zhob, Musakhel (Balochistan), Azad Jammu and Kashmir, Gilgit-Baltistan.

District shares range from 0.66% (Khyber) to 58.78% (Awaran). The 7 small-sample districts:

| District | Households | Responding | Food insecure (unweighted) | Weighted share |
|---|---:|---:|---:|---:|
| Awaran | 46 | 45 | 24 | 58.78% |
| Duki | 37 | 37 | 7 | 18.95% |
| Gwadar | 49 | 47 | 2 | 2.15% |
| Kohlu | 44 | 41 | 1 | 2.34% |
| Lasbela | 43 | 43 | 3 | 5.47% |
| Shaheed Sikandar Abad | 37 | 37 | 5 | 13.49% |
| Sherani | 26 | 26 | 1 | 1.87% |

## 2. Two classifications, two stories [14]

**Figure:** `figures/fig3_two_classifications.svg` (also `fig1_quantile_map.svg`, `fig2_fisher_jenks_map.svg`).

**Break values (upper limits of each class, % of households):**

| Class | Quantile (5 classes) | n districts | Fisher–Jenks (5 classes) | n districts |
|---|---:|---:|---:|---:|
| 1 | 0.66 – 6.37 | 26 | 0.66 – 7.49 | 34 |
| 2 | 6.37 – 9.72 | 25 | 7.49 – 14.80 | 44 |
| 3 | 9.72 – 14.33 | 25 | 14.80 – 23.03 | 31 |
| 4 | 14.33 – 21.06 | 25 | 23.03 – 31.97 | 12 |
| 5 | 21.06 – 58.78 | 25 | 31.97 – 58.78 | 5 |

Quantile breaks: **6.37, 9.72, 14.33, 21.06, 58.78**. Fisher–Jenks breaks: **7.49, 14.80, 23.03, 31.97, 58.78**.

**Why the maps look so different, and which one I would publish (70 words):**

> Quantile classes each hold 25–26 districts, so the cut-offs follow rank order: the top class starts at 21.1% and stretches to 58.8%, while the bottom class covers only 5.7 points. Fisher–Jenks instead follows the data, producing a small, genuinely extreme top group of five districts (32.0–58.8%) and a large middle class. I would publish Fisher–Jenks: it preserves real gaps and separates the severe districts instead of manufacturing five equal-sized groups.

## 3. Province against district [10]

**Figure:** `figures/fig4_province_vs_district.svg` — district map (quantile breaks) beside the province map on one common colour scale (same five quantile classes and colours; unsurveyed units stay gray).

**Weighted provincial shares (districts combined with `pslm_prov`; Islamabad grouped with Punjab), one decimal place:**

| Province (`pslm_prov`) | Weighted share | Households |
|---|---:|---:|
| Khyber Pakhtunkhwa (1) | **9.0%** | 3,558 |
| Punjab incl. Islamabad (2) | **12.7%** | 9,597 |
| Sindh (3) | **13.8%** | 4,478 |
| Balochistan (4) | **20.9%** | 1,923 |

**What the province map hides (60 words):**

> The province map averages away the district geography that matters. Balochistan looks uniformly high at 20.9%, yet Awaran (58.8%) is the country's worst district while Gwadar (2.1%) and Lasbela (5.5%) are low. Punjab's 12.7% hides Layyah (41.0%) beside Gujrat (2.0%). Khyber Pakhtunkhwa's 9.0% conceals Hangu's 2.2% and Tank's 28.8%. Only Balochistan's colour hints at severity, and even that understates Awaran.

## 4. My focus district: Hangu [8]

`k = 9` → 9th district in `pslm2019_district_codes.csv` → **Hangu** (`dist_code` 109, Khyber Pakhtunkhwa). See `figures/fig5_redesign_ci_dotplot.svg` (highlighted in red).

| Item | Value |
|---|---|
| Weighted share | **2.24%** (2.2%) |
| Households in the file | **87** (85 with a non-missing `fies_raw`; 2 food-insecure households) |
| Class, quantile scheme | **1** (lowest; class 1 = 0.66–6.37%) |
| Class, Fisher–Jenks scheme | **1** (lowest; class 1 = 0.66–7.49%) |
| 95% confidence interval (design-based) | 0.0% – 5.3% (SE 1.56 points) |

**Is the estimate reliable enough to be coloured like every other district? (69 words)**

> Hangu's 2.2% rests on 87 households, 85 with FIES data, of which only two are food insecure. Its 95% confidence interval, 0.0–5.3%, is wide enough that the exact value should not be read closely, but the whole interval lies in the lowest class and far below the 12.9% national average, so the class-1 colour is safe. Readers should be told the estimate is based on just two food-insecure households.

## 5. Critique and redesign [10]

**Figure:** `figures/fig5_redesign_ci_dotplot.svg` — all 126 district shares with 95% confidence intervals, sorted, coloured by province; small-sample districts (n < 50) drawn as diamonds.

**Three weaknesses of the quantile map (Chapter 7 checklist):**

1. **Classification** — quantile breaks put 25–26 districts in every colour, so equal colour steps represent unequal data steps (0.7–6.4 versus 21.1–58.8); the legend implies a gradient the data do not have.
2. **Sample size** — seven districts have fewer than 50 households (26–49) yet are coloured like all others; Awaran's 58.8% comes from 45 responding households and becomes the map's headline.
3. **Estimates presented as exact** — no uncertainty is shown; the median 95% confidence interval is 13.5 percentage points wide, so most neighbouring colours are statistically indistinguishable.

**Redesign explanation (140 words):**

> Three weaknesses (Chapter 7 checklist). First, classification: quantile breaks force 25–26 districts into each colour, so equal colour steps stand for unequal data steps (0.7–6.4 versus 21.1–58.8); the legend implies a gradient the data lack. Second, sample size: seven districts have fewer than 50 households yet are coloured like everyone else; Awaran's 58.8% comes from 45 responding households and becomes the map's headline. Third, estimates look exact: the median 95% confidence interval is 13.5 points wide, so most neighbouring colours are indistinguishable.
>
> The redesign plots all 126 shares with 95% confidence intervals, sorted and coloured by province. It shows how few districts sit clearly above the 12.9% national average, that Awaran's interval (47.7–69.9%) still stands apart, and that Hangu's 2.2% is imprecise. It gives up geography: contiguity and regional clustering disappear, and 126 rows need more room than a map.

*Confidence intervals in the redesign and in Q4 are design-based: linearised standard errors for the weighted share, with PSUs clustered within province × urban/rural strata. They are an addition for the critique, not part of the required Q1–Q3 calculations.*

---

### Notes on the figures

| Figure | What it shows |
|---|---|
| `fig1_quantile_map.svg` | District shares, quantile breaks (5 classes), gray "not surveyed", hatched n < 50 |
| `fig2_fisher_jenks_map.svg` | Same, Fisher–Jenks breaks (5 classes) |
| `fig3_two_classifications.svg` | The two maps side by side, same palette |
| `fig4_province_vs_district.svg` | District quantile map beside province map, one common colour scale |
| `fig5_redesign_ci_dotplot.svg` | Redesign: 126 district shares with 95% CIs, sorted, coloured by province |
