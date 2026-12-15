"""
Figures for the IBM capstone presentation template, slides 35 to 41.

  Slide 35  Folium map 1   all launch sites on a global map
  Slide 36  Folium map 2   launches colour-coded by outcome (green = success, red = failure)
  Slide 37  Folium map 3   one launch site and its proximities (coastline, highway, railway, city) with distances
  Slide 39  Dashboard 1    pie chart of successful launches for all sites
  Slide 40  Dashboard 2    pie chart for the launch site with the highest success ratio
  Slide 41  Dashboard 3    payload vs launch outcome scatter, for different payload ranges

Usage (works from any folder; by default it reads ../data and writes ../figures_slides_35_41)
    python src/make_capstone_figures.py                   # everything
    python src/make_capstone_figures.py --summary-only    # only the numbers behind the figures (no folium/plotly needed)
    python src/make_capstone_figures.py --data-dir data --out figures_slides_35_41 --no-png

Needs: pandas, folium, plotly (plus kaleido for PNG export of the plotly figures).
Optional: selenium + geckodriver for automatic PNG export of the folium maps; without them the
maps are saved as .html and you take the screenshot in a browser (that is what the slides ask for).

Inputs (looked up in --data-dir, default: the repository's data/ folder):
    spacex_launch_dash.csv or 07-spacex_launch_dash.csv   (the file used by the Dash app)
    spacex_launch_geo.csv                                  (IBM file with Lat/Long; downloaded if missing,
                                                            rebuilt from the dash file as a last resort)
"""
import argparse
import math
from pathlib import Path

import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_DIR / "data"
DEFAULT_OUT_DIR = REPO_DIR / "figures_slides_35_41"

GEO_URL = ("https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
           "IBM-DS0321EN-SkillsNetwork/datasets/spacex_launch_geo.csv")

# Launch-site coordinates (as printed by notebook 06)
SITE_COORDS = {
    "CCAFS LC-40":  (28.562302, -80.577356),
    "CCAFS SLC-40": (28.563197, -80.576820),
    "KSC LC-39A":   (28.573255, -80.646895),
    "VAFB SLC-4E":  (34.632834, -120.610746),
}

# Proximity points picked by hand with the MousePosition plugin in notebook 06 (site: CCAFS LC-40).
# Re-check them on the map before taking the screenshot; edit here if a point is off.
SELECTED_SITE = "CCAFS LC-40"
PROXIMITIES = {
    "Coastline":      (28.56146, -80.56746),
    "Highway":        (28.5627,  -80.58703),
    "Railway":        (28.57197, -80.58524),
    "City (Orlando)": (28.523,   -81.3826),
}
# Only the first three fit on the close-up map; the city (about 80 km away) is reported in the table.
MAP3_NEAR = ["Coastline", "Highway", "Railway"]

PAYLOAD_RANGES = [(0, 5000), (5000, 10000), (0, 10000)]   # slider positions shown on slide 41
GREEN, RED, BLUE, ORANGE = "#2ca02c", "#d62728", "#1a6cf0", "#d35400"


# --------------------------------------------------------------------------- data
def find_file(data_dir: Path, names):
    for n in names:
        p = data_dir / n
        if p.exists():
            return p
    return None


def load_dash(data_dir: Path) -> pd.DataFrame:
    p = find_file(data_dir, ["spacex_launch_dash.csv", "07-spacex_launch_dash.csv"])
    if p is None:
        raise FileNotFoundError("spacex_launch_dash.csv (or 07-spacex_launch_dash.csv) not found in " + str(data_dir))
    df = pd.read_csv(p)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def load_geo(data_dir: Path, dash: pd.DataFrame) -> pd.DataFrame:
    """Launch Site, Lat, Long, class: local file, then IBM's URL, then rebuilt from the dash file."""
    p = find_file(data_dir, ["spacex_launch_geo.csv"])
    for src in ([p] if p else []) + [GEO_URL]:
        try:
            return pd.read_csv(src)[["Launch Site", "Lat", "Long", "class"]]
        except Exception:
            pass
    print("note: spacex_launch_geo.csv unavailable; rebuilding coordinates from the dash file")
    g = dash[["Launch Site", "class"]].copy()
    g["Lat"] = g["Launch Site"].map(lambda s: SITE_COORDS[s][0])
    g["Long"] = g["Launch Site"].map(lambda s: SITE_COORDS[s][1])
    return g[["Launch Site", "Lat", "Long", "class"]]


def haversine_km(lat1, lon1, lat2, lon2, radius=6373.0):
    """Same formula and earth radius as notebook 06 (so the distances match your notebook)."""
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return radius * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# --------------------------------------------------------------------------- numbers behind the figures
def site_success(dash: pd.DataFrame) -> pd.DataFrame:
    t = dash.groupby("Launch Site")["class"].agg(successes="sum", launches="count")
    t["success_rate"] = (t["successes"] / t["launches"]).round(3)
    t["share_of_all_successes"] = (t["successes"] / t["successes"].sum()).round(3)
    return t.sort_values("success_rate", ascending=False)


def payload_band_success(dash: pd.DataFrame) -> pd.DataFrame:
    bands = pd.cut(dash["Payload Mass (kg)"], [-1, 2000, 4000, 6000, 10000],
                   labels=["0-2000", "2000-4000", "4000-6000", "6000-10000"])
    t = dash.groupby(bands, observed=True)["class"].agg(launches="count", success_rate="mean").round(3)
    return t


def payload_range_summary(dash: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lo, hi in PAYLOAD_RANGES:
        sub = dash[dash["Payload Mass (kg)"].between(lo, hi)]
        by = sub.groupby("Booster Version Category")["class"].agg(["mean", "count"])
        by = by[by["count"] >= 3]                      # ignore categories with fewer than 3 launches
        rows.append({"payload_range_kg": f"{lo}-{hi}", "launches": len(sub),
                     "success_rate": round(sub["class"].mean(), 3) if len(sub) else None,
                     "best_booster_category": by["mean"].idxmax() if len(by) else None})
    return pd.DataFrame(rows)


def booster_success(dash: pd.DataFrame) -> pd.DataFrame:
    return (dash.groupby("Booster Version Category")["class"].agg(launches="count", success_rate="mean")
            .round(3).sort_values("success_rate", ascending=False))


def proximity_distances() -> pd.DataFrame:
    lat, lon = SITE_COORDS[SELECTED_SITE]
    return pd.DataFrame([{"site": SELECTED_SITE, "to": k, "lat": v[0], "long": v[1],
                          "distance_km": round(haversine_km(lat, lon, v[0], v[1]), 2)} for k, v in PROXIMITIES.items()])


def print_and_save_summary(dash: pd.DataFrame, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "site_success": site_success(dash),
        "booster_success": booster_success(dash),
        "payload_band_success": payload_band_success(dash),
        "payload_range_summary": payload_range_summary(dash).set_index("payload_range_kg"),
        "proximity_distances": proximity_distances().set_index("to"),
    }
    for name, t in tables.items():
        print(f"\n== {name}\n{t.to_string()}")
        t.to_csv(out / f"{name}.csv")
    print(f"\noverall: {int(dash['class'].sum())} successes in {len(dash)} launches ({dash['class'].mean():.1%})")


# --------------------------------------------------------------------------- slides 35 to 37: folium maps
def save_map(m, name: str, out: Path, png: bool):
    m.save(str(out / f"{name}.html"))
    msg = f"{name}.html"
    if png:
        try:
            (out / f"{name}.png").write_bytes(m._to_png(delay=4))     # needs selenium + geckodriver
            msg += " + .png"
        except Exception as e:
            msg += f" (no PNG: {type(e).__name__}; open the .html and take a screenshot)"
    print("saved", msg)


def label_icon(text, color, size=(160, 24)):
    from folium.features import DivIcon
    return DivIcon(icon_size=size, icon_anchor=(0, 0),
                   html=f'<div style="font-size:13px;color:{color};white-space:nowrap;"><b>{text}</b></div>')


def make_map1_all_sites(geo: pd.DataFrame, out: Path, png: bool):
    """Slide 35: all launch sites on one map."""
    import folium
    sites = geo.groupby("Launch Site", as_index=False)[["Lat", "Long"]].first()
    m = folium.Map(location=[sites["Lat"].mean(), sites["Long"].mean()], zoom_start=4, tiles="OpenStreetMap")
    m.fit_bounds([[sites["Lat"].min() - 2, sites["Long"].min() - 3], [sites["Lat"].max() + 2, sites["Long"].max() + 3]])
    for site, lat, lon in sites[["Launch Site", "Lat", "Long"]].itertuples(index=False):
        folium.Circle([lat, lon], radius=15000, color=BLUE, fill=True, fill_opacity=0.5, popup=site).add_to(m)
        folium.Marker([lat, lon], icon=label_icon(site, BLUE)).add_to(m)
    save_map(m, "slide35_map1_all_launch_sites", out, png)


def make_map2_outcomes(geo: pd.DataFrame, out: Path, png: bool):
    """Slide 36: launches colour-coded by outcome inside marker clusters (overview plus a Florida close-up)."""
    import folium
    from folium.plugins import MarkerCluster
    geo = geo.copy()
    geo["color"] = geo["class"].map({1: "green", 0: "red"})

    def build(center, zoom, bounds=None):
        m = folium.Map(location=center, zoom_start=zoom)
        if bounds:
            m.fit_bounds(bounds)
        cluster = MarkerCluster().add_to(m)
        for site, lat, lon, cls, color in geo[["Launch Site", "Lat", "Long", "class", "color"]].itertuples(index=False):
            outcome = "Success" if cls == 1 else "Failure"
            folium.Marker([lat, lon], icon=folium.Icon(color="white", icon_color=color),
                          popup=f"{site}: {outcome}").add_to(cluster)
        return m

    bounds = [[geo["Lat"].min() - 2, geo["Long"].min() - 3], [geo["Lat"].max() + 2, geo["Long"].max() + 3]]
    save_map(build([geo["Lat"].mean(), geo["Long"].mean()], 4, bounds), "slide36_map2_outcomes_overview", out, png)
    fl = geo[geo["Launch Site"] != "VAFB SLC-4E"]
    save_map(build([fl["Lat"].mean(), fl["Long"].mean()], 12), "slide36_map2_outcomes_florida", out, png)


def make_map3_proximities(out: Path, png: bool):
    """Slide 37: the selected site, its nearest coastline / highway / railway, with distances on the lines."""
    import folium
    lat, lon = SITE_COORDS[SELECTED_SITE]
    m = folium.Map(location=[lat, lon], zoom_start=14)
    folium.Circle([lat, lon], radius=120, color=BLUE, fill=True, popup=SELECTED_SITE).add_to(m)
    folium.Marker([lat, lon], icon=label_icon(SELECTED_SITE, BLUE)).add_to(m)
    for name in MAP3_NEAR:
        plat, plon = PROXIMITIES[name]
        km = haversine_km(lat, lon, plat, plon)
        folium.Circle([plat, plon], radius=60, color=ORANGE, fill=True, popup=name).add_to(m)
        folium.PolyLine([[lat, lon], [plat, plon]], weight=3, color="purple").add_to(m)
        folium.Marker([plat, plon], icon=label_icon(f"{name}: {km:.2f} km", ORANGE, (200, 24))).add_to(m)
    save_map(m, "slide37_map3_proximities", out, png)


# --------------------------------------------------------------------------- slides 39 to 41: dashboard figures
def save_fig(fig, name: str, out: Path, png: bool):
    fig.write_html(str(out / f"{name}.html"))
    msg = f"{name}.html"
    if png:
        try:
            fig.write_image(str(out / f"{name}.png"), width=1000, height=600, scale=2)   # needs kaleido
            msg += " + .png"
        except Exception as e:
            msg += f" (no PNG: {type(e).__name__}; pip install kaleido)"
    print("saved", msg)


def make_dashboard_figures(dash: pd.DataFrame, out: Path, png: bool):
    import plotly.express as px

    # Slide 39: pie of successful launches for all sites (same call as the Dash app)
    fig = px.pie(dash, values="class", names="Launch Site", title="Total successful launches by site")
    fig.update_traces(textinfo="label+percent+value")
    save_fig(fig, "slide39_dashboard1_success_by_site_pie", out, png)

    # Slide 40: pie for the site with the highest success ratio
    best = site_success(dash).index[0]
    s = dash[dash["Launch Site"] == best].copy()
    s["Outcome"] = s["class"].map({1: "Success", 0: "Failure"})
    counts = s["Outcome"].value_counts().reset_index()
    counts.columns = ["Outcome", "Launches"]
    rate = s["class"].mean()
    fig = px.pie(counts, values="Launches", names="Outcome", color="Outcome",
                 color_discrete_map={"Success": GREEN, "Failure": RED},
                 title=f"{best}: success ratio {rate:.1%} ({int(s['class'].sum())} of {len(s)} launches)")
    fig.update_traces(textinfo="label+percent+value")
    save_fig(fig, "slide40_dashboard2_best_site_pie", out, png)

    # Slide 41: payload vs outcome for all sites, for three slider positions
    for lo, hi in PAYLOAD_RANGES:
        sub = dash[dash["Payload Mass (kg)"].between(lo, hi)]
        fig = px.scatter(sub, x="Payload Mass (kg)", y="class", color="Booster Version Category", opacity=0.8,
                         range_x=[-200, 10200],
                         title=f"Payload vs outcome, all sites, payload {lo} to {hi} kg ({len(sub)} launches, "
                               f"success rate {sub['class'].mean():.0%})")
        fig.update_yaxes(tickvals=[0, 1], ticktext=["Failure (0)", "Success (1)"], range=[-0.25, 1.25])
        save_fig(fig, f"slide41_dashboard3_scatter_payload_{lo}_{hi}", out, png)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="folder with the CSV files (default: %(default)s)")
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="output folder (default: %(default)s)")
    ap.add_argument("--summary-only", action="store_true", help="only print and save the numbers (no folium/plotly)")
    ap.add_argument("--no-png", action="store_true", help="save .html only")
    a = ap.parse_args()

    data_dir, out = Path(a.data_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dash = load_dash(data_dir)
    print_and_save_summary(dash, out)
    if a.summary_only:
        return
    geo = load_geo(data_dir, dash)
    png = not a.no_png
    make_map1_all_sites(geo, out, png)
    make_map2_outcomes(geo, out, png)
    make_map3_proximities(out, png)
    make_dashboard_figures(dash, out, png)
    print(f"\nDone. Files are in {out.resolve()}")


if __name__ == "__main__":
    main()
