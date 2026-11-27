"""
Smart Ambulance Route Planner
Mini Project - Essentials of AI

Part A (CO2): Search strategies - BFS, DFS, Uniform Cost, Greedy, A*
Part B (CO3): Data collection, pre-processing, ML model, performance metrics
Part C (CO2 + CO3): Traffic-aware routing - ML predictions feed into A* search
Part D (CO4 + CO5): Fairness audit - bias detection, fairness metrics, mitigation
Part E (CO3): Model trained on REAL data (see Train_Traffic_Model_Colab.ipynb, real_model.py)

Run:  python ambulance_ai.py
All graphs are saved in the "outputs" folder.
"""

import heapq
import math
import os
import time
from collections import deque

import matplotlib
matplotlib.use("Agg")  # save graphs to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
rng = np.random.default_rng(42)

START, GOAL = "Accident Site", "City Hospital"
LEVELS = ["Low", "Medium", "High"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)
    print(f"   saved graph: {OUT}/{name}")


# =====================================================================
# PART A - PROBLEM FORMULATION AND SEARCH (CO2)
# =====================================================================
# State space : locations in the city
# Initial     : Accident Site      Goal : City Hospital
# Actions     : drive along a road to a neighbouring location
# Path cost   : road distance in km (Part A) or travel time in minutes (Part C)

NODES = {  # (x, y) position in km
    "Accident Site": (0, 0), "Bus Stand": (2, 1), "Market": (1, 3),
    "School": (4, 0.5), "Park": (3, 3.5), "Railway Station": (2, 6),
    "Mall": (5, 3), "Temple": (4.5, 6), "Stadium": (7, 1),
    "College": (6.5, 5), "IT Park": (8, 3), "Old Town": (5, 8.5),
    "Lake View": (7.5, 7), "Fire Station": (9.5, 1.5),
    "Ring Road Jn": (9.5, 5), "City Hospital": (10, 8),
}

# (from, to, road type, bend factor) - roads are longer than straight lines
ROADS = [
    ("Accident Site", "Bus Stand", "main", 1.10),
    ("Accident Site", "Market", "street", 1.20),
    ("Bus Stand", "School", "main", 1.10),
    ("Bus Stand", "Park", "street", 1.20),
    ("Market", "Park", "street", 1.10),
    ("Market", "Railway Station", "main", 1.15),
    ("School", "Mall", "street", 1.20),
    ("School", "Stadium", "highway", 1.05),
    ("Park", "Mall", "main", 1.10),
    ("Park", "Temple", "street", 1.25),
    ("Railway Station", "Temple", "main", 1.10),
    ("Railway Station", "Old Town", "street", 1.30),
    ("Mall", "College", "main", 1.10),
    ("Mall", "IT Park", "highway", 1.05),
    ("Stadium", "IT Park", "main", 1.10),
    ("Stadium", "Fire Station", "highway", 1.05),
    ("Temple", "College", "street", 1.15),
    ("Temple", "Old Town", "street", 1.20),
    ("College", "Lake View", "main", 1.10),
    ("College", "Ring Road Jn", "main", 1.15),
    ("IT Park", "Ring Road Jn", "highway", 1.05),
    ("Fire Station", "Ring Road Jn", "highway", 1.05),
    ("Old Town", "Lake View", "street", 1.15),
    ("Lake View", "City Hospital", "main", 1.10),
    ("Ring Road Jn", "City Hospital", "highway", 1.05),
]


def straight_line(a, b):
    (x1, y1), (x2, y2) = NODES[a], NODES[b]
    return math.hypot(x2 - x1, y2 - y1)


ROAD_KM = {}
ROAD_TYPE = {}
for a, b, rtype, bend in ROADS:
    km = round(straight_line(a, b) * bend, 2)
    ROAD_KM[(a, b)] = ROAD_KM[(b, a)] = km
    ROAD_TYPE[(a, b)] = ROAD_TYPE[(b, a)] = rtype


def build_graph(cost):
    """Adjacency list: node -> sorted list of (neighbour, edge cost)."""
    graph = {n: [] for n in NODES}
    for (a, b), c in cost.items():
        graph[a].append((b, c))
    for n in graph:
        graph[n].sort()
    return graph


def path_cost(path, cost):
    return sum(cost[(path[i], path[i + 1])] for i in range(len(path) - 1))


# ---------- Uninformed search ----------
def bfs(graph, start, goal, h=None):
    frontier, visited, expanded = deque([[start]]), {start}, 0
    while frontier:
        path = frontier.popleft()
        expanded += 1
        if path[-1] == goal:
            return path, expanded
        for nb, _ in graph[path[-1]]:
            if nb not in visited:
                visited.add(nb)
                frontier.append(path + [nb])
    return None, expanded


def dfs(graph, start, goal, h=None):
    frontier, visited, expanded = [[start]], set(), 0
    while frontier:
        path = frontier.pop()
        node = path[-1]
        if node in visited:
            continue
        visited.add(node)
        expanded += 1
        if node == goal:
            return path, expanded
        for nb, _ in reversed(graph[node]):
            if nb not in visited:
                frontier.append(path + [nb])
    return None, expanded


def ucs(graph, start, goal, h=None):
    frontier, best, expanded = [(0, [start])], {start: 0}, 0
    while frontier:
        g, path = heapq.heappop(frontier)
        node = path[-1]
        if g > best.get(node, float("inf")):
            continue
        expanded += 1
        if node == goal:
            return path, expanded
        for nb, c in graph[node]:
            if g + c < best.get(nb, float("inf")):
                best[nb] = g + c
                heapq.heappush(frontier, (g + c, path + [nb]))
    return None, expanded


# ---------- Informed (heuristic) search ----------
def greedy(graph, start, goal, h):
    frontier, visited, expanded = [(h(start), [start])], set(), 0
    while frontier:
        _, path = heapq.heappop(frontier)
        node = path[-1]
        if node in visited:
            continue
        visited.add(node)
        expanded += 1
        if node == goal:
            return path, expanded
        for nb, _ in graph[node]:
            if nb not in visited:
                heapq.heappush(frontier, (h(nb), path + [nb]))
    return None, expanded


def astar(graph, start, goal, h):
    frontier, best, expanded = [(h(start), 0, [start])], {start: 0}, 0
    while frontier:
        _, g, path = heapq.heappop(frontier)
        node = path[-1]
        if g > best.get(node, float("inf")):
            continue
        expanded += 1
        if node == goal:
            return path, expanded
        for nb, c in graph[node]:
            if g + c < best.get(nb, float("inf")):
                best[nb] = g + c
                heapq.heappush(frontier, (g + c + h(nb), g + c, path + [nb]))
    return None, expanded


ALGORITHMS = {"BFS": bfs, "DFS": dfs, "Uniform Cost": ucs,
              "Greedy Best-First": greedy, "A*": astar}


def draw_map(ax, path=None, title="", colour="crimson", edge_labels=None):
    for a, b, rtype, _ in ROADS:
        (x1, y1), (x2, y2) = NODES[a], NODES[b]
        style = {"highway": ("#555", 3), "main": ("#888", 2), "street": ("#bbb", 1.2)}[rtype]
        ax.plot([x1, x2], [y1, y2], color=style[0], lw=style[1], zorder=1)
        if edge_labels is not None:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2, edge_labels[(a, b)],
                    fontsize=6.5, color="#333", ha="center", va="center",
                    bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.5))
    if path:
        xs, ys = zip(*[NODES[n] for n in path])
        ax.plot(xs, ys, color=colour, lw=4.5, alpha=0.85, zorder=2)
    for n, (x, y) in NODES.items():
        c = "green" if n == START else "red" if n == GOAL else "steelblue"
        ax.scatter(x, y, s=140 if c != "steelblue" else 60, color=c, zorder=3,
                   edgecolor="black")
        ax.text(x, y + 0.3, n, fontsize=7, ha="center", zorder=4)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")


def part_a():
    print("\n=== PART A: Search strategies (CO2) ===")
    graph = build_graph(ROAD_KM)
    h = lambda n: straight_line(n, GOAL)  # admissible: never more than road distance

    fig, ax = plt.subplots(figsize=(8, 7))
    draw_map(ax, title="City road network (km on each road)\n"
             "green = accident site, red = hospital, thick = highway",
             edge_labels={k: f"{v}" for k, v in ROAD_KM.items()})
    save(fig, "01_city_map.png")

    rows = []
    for name, fn in ALGORITHMS.items():
        path, expanded = fn(graph, START, GOAL, h)
        t0 = time.perf_counter()
        for _ in range(500):
            fn(graph, START, GOAL, h)
        ms = (time.perf_counter() - t0) / 500 * 1000
        rows.append({"Algorithm": name, "Path": " -> ".join(path),
                     "Stops": len(path) - 1, "Distance (km)": round(path_cost(path, ROAD_KM), 2),
                     "Nodes expanded": expanded, "Time (ms)": round(ms, 4),
                     "Optimal?": "", "_path": path})
    best = min(r["Distance (km)"] for r in rows)
    for r in rows:
        r["Optimal?"] = "Yes" if r["Distance (km)"] == best else "No"
    df = pd.DataFrame(rows)
    print(df.drop(columns=["_path", "Path"]).to_string(index=False))
    df.drop(columns=["_path"]).to_csv(os.path.join(OUT, "search_results.csv"), index=False)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    colours = ["#e67e22", "#8e44ad", "#2980b9", "#16a085", "#c0392b"]
    for ax, r, c in zip(axes.flat, rows, colours):
        draw_map(ax, r["_path"], f"{r['Algorithm']}: {r['Distance (km)']} km, "
                 f"{r['Nodes expanded']} nodes expanded", c)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.05, 0.5, "\n".join(f"{r['Algorithm']}:\n  {r['Path']}\n"
                                           for r in rows), fontsize=7.5, va="center")
    save(fig, "02_search_routes.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    names = df["Algorithm"]
    for ax, col, title in zip(axes, ["Distance (km)", "Nodes expanded", "Time (ms)"],
                              ["Route length (lower is better)",
                               "Nodes expanded (search effort)",
                               "Run time per search"]):
        bars = ax.bar(names, df[col], color=colours)
        ax.bar_label(bars, fmt="%g", fontsize=8)
        ax.set_title(title); ax.set_ylabel(col)
        ax.tick_params(axis="x", rotation=25)
    save(fig, "03_search_comparison.png")
    return df


# =====================================================================
# PART B - DATA COLLECTION, PRE-PROCESSING AND ML (CO3)
# =====================================================================
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
CAPACITY_FACTOR_B = 0.75   # Zone B roads are narrower (used in Part D)
SENSOR_FACTOR_B = 0.65     # Zone B's old sensors miss about 35% of vehicles (Part D)
RUSH = {8: 0.8, 9: 1.0, 10: 0.6, 17: 0.7, 18: 1.0, 19: 0.8, 20: 0.4}
ROAD_BASE = {"highway": 900, "main": 600, "street": 300}


def expected_vehicles(hour, day, road, holiday):
    """Average vehicles per hour on a road (used to simulate sensor data)."""
    night = 0.15 if hour < 6 or hour >= 23 else 1.0
    weekend = 0.7 if day in ("Sat", "Sun") or holiday else 1.0
    return ROAD_BASE[road] * night * weekend * (1 + 1.2 * RUSH.get(hour, 0))


def congestion_score(hour, day, weather, road, holiday, vehicles, zone_b=False):
    capacity = {"highway": 1700, "main": 1500, "street": 1300}[road]
    if zone_b:
        capacity *= CAPACITY_FACTOR_B  # older, narrower roads carry fewer vehicles
    weather_eff = {"Clear": 1.0, "Rain": 1.35, "Fog": 1.25}[weather]
    return vehicles / capacity * weather_eff


def collect_data(n=2500):
    """Simulates traffic data collected from road sensors, with typical real-world
    problems: missing values, inconsistent labels, duplicates and sensor errors."""
    rows = []
    for _ in range(n):
        hour = int(rng.integers(0, 24))
        day = str(rng.choice(DAYS))
        weather = str(rng.choice(["Clear", "Rain", "Fog"], p=[0.65, 0.25, 0.10]))
        road = str(rng.choice(list(ROAD_BASE), p=[0.3, 0.4, 0.3]))
        holiday = int(rng.random() < 0.08)
        vehicles = max(0, expected_vehicles(hour, day, road, holiday) * rng.normal(1, 0.18))
        score = congestion_score(hour, day, weather, road, holiday, vehicles) * rng.normal(1, 0.08)
        label = "Low" if score < 0.45 else "Medium" if score < 0.8 else "High"
        rows.append([hour, day, weather, road, holiday, round(vehicles), label])
    df = pd.DataFrame(rows, columns=["hour", "day", "weather", "road_type",
                                     "is_holiday", "vehicle_count", "congestion"])
    # --- inject real-world data problems ---
    idx = rng.choice(n, 120, replace=False); df.loc[idx, "weather"] = np.nan
    idx = rng.choice(n, 100, replace=False); df.loc[idx, "vehicle_count"] = np.nan
    idx = rng.choice(n, 60, replace=False)
    df.loc[idx, "weather"] = df.loc[idx, "weather"].map(
        lambda w: w if pd.isna(w) else str(rng.choice([w.lower(), w.upper() + " ", " " + w])))
    idx = rng.choice(n, 15, replace=False); df.loc[idx, "vehicle_count"] = 99999  # sensor error
    df = pd.concat([df, df.sample(40, random_state=1)], ignore_index=True)       # duplicates
    return df


def preprocess(raw):
    log = []
    df = raw.copy()
    n0 = len(df)
    df = df.drop_duplicates()
    log.append(f"Removed {n0 - len(df)} duplicate rows")
    df["weather"] = df["weather"].str.strip().str.capitalize()
    log.append("Fixed inconsistent weather labels (e.g. 'RAIN ', 'rain' -> 'Rain')")
    q1, q3 = df["vehicle_count"].quantile([0.25, 0.75])
    upper = q3 + 3 * (q3 - q1)
    n_out = int((df["vehicle_count"] > upper).sum())
    df.loc[df["vehicle_count"] > upper, "vehicle_count"] = np.nan
    log.append(f"Marked {n_out} sensor-error outliers (> {upper:.0f} vehicles) as missing")
    n_w, n_v = int(df["weather"].isna().sum()), int(df["vehicle_count"].isna().sum())
    df["weather"] = df["weather"].fillna(df["weather"].mode()[0])
    df["vehicle_count"] = df.groupby(["road_type", "hour"])["vehicle_count"] \
        .transform(lambda s: s.fillna(s.median()))
    df["vehicle_count"] = df["vehicle_count"].fillna(df["vehicle_count"].median())
    log.append(f"Filled {n_w} missing weather values with the most common value")
    log.append(f"Filled {n_v} missing vehicle counts with the median for that road type and hour")
    df["is_rush_hour"] = df["hour"].isin(RUSH).astype(int)
    df["is_weekend"] = df["day"].isin(["Sat", "Sun"]).astype(int)
    log.append("Feature engineering: added is_rush_hour and is_weekend")
    return df, log


def to_features(df, columns=None):
    X = pd.get_dummies(df[["hour", "weather", "road_type", "is_holiday", "vehicle_count",
                           "is_rush_hour", "is_weekend"]], columns=["weather", "road_type"])
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X.astype(float)


def part_b():
    print("\n=== PART B: Data collection, pre-processing and ML (CO3) ===")
    raw = collect_data()
    raw.to_csv(os.path.join(OUT, "traffic_raw.csv"), index=False)
    print(f"Collected {len(raw)} raw records")
    clean, log = preprocess(raw)
    clean.to_csv(os.path.join(OUT, "traffic_clean.csv"), index=False)
    for line in log:
        print("  -", line)

    # Graph 4: data quality before vs after
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    miss_before = raw.isna().sum()[lambda s: s > 0]
    miss_after = clean[miss_before.index].isna().sum()
    x = np.arange(len(miss_before))
    axes[0].bar(x - 0.2, miss_before, 0.4, label="Before", color="#e74c3c")
    axes[0].bar(x + 0.2, miss_after, 0.4, label="After", color="#27ae60")
    axes[0].set_xticks(x, miss_before.index); axes[0].legend()
    axes[0].set_title("Missing values before / after cleaning")
    raw["weather"].fillna("MISSING").value_counts().plot.bar(ax=axes[1], color="#e67e22")
    axes[1].set_title("Raw weather labels (inconsistent)")
    axes[1].tick_params(axis="x", rotation=40)
    axes[2].boxplot([raw["vehicle_count"].dropna(), clean["vehicle_count"]],
                    tick_labels=["Before", "After"])
    axes[2].set_yscale("log"); axes[2].set_title("Vehicle count: outliers removed (log scale)")
    save(fig, "04_data_cleaning.png")

    # Graph 5: exploring the data
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for road, c in zip(["highway", "main", "street"], ["#2c3e50", "#2980b9", "#95a5a6"]):
        s = clean[clean.road_type == road].groupby("hour")["vehicle_count"].mean()
        axes[0].plot(s.index, s.values, marker="o", ms=3, label=road, color=c)
    axes[0].set_title("Average traffic by hour of day"); axes[0].set_xlabel("Hour")
    axes[0].set_ylabel("Vehicles per hour"); axes[0].legend(); axes[0].set_xticks(range(0, 24, 2))
    ct = pd.crosstab(clean["weather"], clean["congestion"], normalize="index")[LEVELS] * 100
    ct.plot.bar(stacked=True, ax=axes[1], color=["#27ae60", "#f39c12", "#c0392b"])
    axes[1].set_title("Congestion level by weather (%)"); axes[1].set_ylabel("% of records")
    axes[1].tick_params(axis="x", rotation=0)
    save(fig, "05_data_exploration.png")

    # Train / test split
    X = to_features(clean)
    y = clean["congestion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    print(f"Training on {len(X_tr)} rows, testing on {len(X_te)} rows, {X.shape[1]} features")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "KNN (k=7)": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }
    results, fitted = [], {}
    for name, m in models.items():
        m.fit(scaler.transform(X_tr), y_tr)
        p = m.predict(scaler.transform(X_te))
        fitted[name] = m
        results.append({"Model": name,
                        "Accuracy": accuracy_score(y_te, p),
                        "Precision": precision_score(y_te, p, average="macro"),
                        "Recall": recall_score(y_te, p, average="macro"),
                        "F1-score": f1_score(y_te, p, average="macro")})
    res = pd.DataFrame(results).round(3)
    print(res.to_string(index=False))
    res.to_csv(os.path.join(OUT, "model_results.csv"), index=False)
    best_name = res.loc[res["F1-score"].idxmax(), "Model"]
    print(f"Best model: {best_name}")

    # Graph 6: model comparison
    fig, ax = plt.subplots(figsize=(11, 5))
    metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
    x = np.arange(len(res))
    for i, (mt, c) in enumerate(zip(metrics, ["#3498db", "#9b59b6", "#1abc9c", "#e67e22"])):
        bars = ax.bar(x + (i - 1.5) * 0.2, res[mt], 0.2, label=mt, color=c)
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks(x, res["Model"]); ax.set_ylim(0, 1.08); ax.legend(loc="lower right")
    ax.set_title("ML model performance on test data (higher is better)")
    save(fig, "06_model_comparison.png")

    # Graph 7: confusion matrix of best model
    best = fitted[best_name]
    p = best.predict(scaler.transform(X_te))
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay(confusion_matrix(y_te, p, labels=LEVELS), display_labels=LEVELS) \
        .plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix - {best_name}"); ax.grid(False)
    save(fig, "07_confusion_matrix.png")

    # Graph 8: feature importance (Random Forest)
    rf = fitted["Random Forest"]
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot.barh(ax=ax, color="#16a085")
    ax.set_title("Which features matter most? (Random Forest)")
    ax.set_xlabel("Importance")
    save(fig, "08_feature_importance.png")

    return best, scaler, X.columns, res, best_name, clean


# =====================================================================
# PART C - TRAFFIC-AWARE ROUTING: ML + A* TOGETHER
# =====================================================================
SPEED = {"highway": 60, "main": 40, "street": 25}            # km/h on a free road
SLOWDOWN = {"Low": 1.0, "Medium": 0.6, "High": 0.25}          # speed multiplier


def predict_road_traffic(model, scaler, columns, hour, day, weather):
    """Uses the trained ML model to predict congestion on every road."""
    roads = sorted({(a, b) for a, b, _, _ in ROADS})
    rows = []
    for a, b in roads:
        rtype = ROAD_TYPE[(a, b)]
        rows.append({"hour": hour, "day": day, "weather": weather, "road_type": rtype,
                     "is_holiday": 0,
                     "vehicle_count": expected_vehicles(hour, day, rtype, 0),
                     "is_rush_hour": int(hour in RUSH),
                     "is_weekend": int(day in ("Sat", "Sun"))})
    X = to_features(pd.DataFrame(rows), columns)
    pred = model.predict(scaler.transform(X))
    out = {}
    for (a, b), level in zip(roads, pred):
        out[(a, b)] = out[(b, a)] = level
    return out


def travel_minutes(traffic):
    return {k: round(ROAD_KM[k] / (SPEED[ROAD_TYPE[k]] * SLOWDOWN[traffic[k]]) * 60, 1)
            for k in ROAD_KM}


def part_c(model, scaler, columns):
    print("\n=== PART C: Traffic-aware ambulance routing (ML + A*) ===")
    # heuristic: straight-line distance at top speed (60 km/h = 1 km/min) - admissible
    h = lambda n: straight_line(n, GOAL)
    scenarios = [("3 AM, Tuesday, clear", 3, "Tue", "Clear"),
                 ("1 PM, Wednesday, clear", 13, "Wed", "Clear"),
                 ("6 PM, Friday, rain (rush hour)", 18, "Fri", "Rain")]
    level_colour = {"Low": "#27ae60", "Medium": "#f39c12", "High": "#c0392b"}
    fig, axes = plt.subplots(1, 3, figsize=(23, 8))
    summary = []
    for ax, (label, hour, day, weather) in zip(axes, scenarios):
        traffic = predict_road_traffic(model, scaler, columns, hour, day, weather)
        minutes = travel_minutes(traffic)
        path, expanded = astar(build_graph(minutes), START, GOAL, h)
        shortest, _ = astar(build_graph(ROAD_KM), START, GOAL, h)
        t_ai = path_cost(path, minutes)
        t_short = path_cost(shortest, minutes)
        summary.append((label, path, t_ai, shortest, t_short))
        print(f"\n{label}")
        print("  AI route      :", " -> ".join(path), f"= {t_ai:.1f} min")
        print("  Shortest-km   :", " -> ".join(shortest), f"= {t_short:.1f} min")

        for a, b, rtype, _ in ROADS:
            (x1, y1), (x2, y2) = NODES[a], NODES[b]
            ax.plot([x1, x2], [y1, y2], color=level_colour[traffic[(a, b)]],
                    lw={"highway": 4, "main": 3, "street": 2}[rtype], zorder=1)
        xs, ys = zip(*[NODES[n] for n in shortest])
        ax.plot(xs, ys, color="black", lw=2, ls="--", zorder=2, label=f"Shortest by km: {t_short:.1f} min")
        xs, ys = zip(*[NODES[n] for n in path])
        ax.plot(xs, ys, color="#2c3e50", lw=7, alpha=0.35, zorder=2, label=f"AI route (A* on predicted time): {t_ai:.1f} min")
        for n, (x, y) in NODES.items():
            c = "green" if n == START else "red" if n == GOAL else "steelblue"
            ax.scatter(x, y, s=140 if c != "steelblue" else 60, color=c, zorder=3, edgecolor="black")
            ax.text(x, y + 0.3, n, fontsize=7, ha="center", zorder=4)
        for lvl, c in level_colour.items():
            ax.plot([], [], color=c, lw=4, label=f"Predicted traffic: {lvl}")
        ax.legend(loc="lower right", fontsize=7.5)
        ax.set_title(label, fontsize=11); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    fig.suptitle("ML-predicted traffic changes the best ambulance route", fontsize=13)
    save(fig, "09_traffic_aware_routes.png")

    # Graph 10: time saved
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(summary))
    b1 = ax.bar(x - 0.2, [s[4] for s in summary], 0.4, label="Shortest-distance route", color="#95a5a6")
    b2 = ax.bar(x + 0.2, [s[2] for s in summary], 0.4, label="AI traffic-aware route", color="#2980b9")
    ax.bar_label(b1, fmt="%.1f min"); ax.bar_label(b2, fmt="%.1f min")
    ax.set_xticks(x, [s[0] for s in summary]); ax.set_ylabel("Travel time (minutes)")
    ax.set_title("Ambulance travel time: does the AI route help?"); ax.legend()
    save(fig, "10_time_saved.png")
    return summary


# =====================================================================
# PART D - FAIRNESS AUDIT: IS THE AI EQUALLY GOOD FOR EVERY AREA?
# =====================================================================
# Zone A (east: IT Park, Ring Road) has many new sensors.
# Zone B (west: Market, Old Town, Railway Station) is an older, poorer area:
#   - few sensors, so little training data comes from there
#   - old sensors undercount vehicles, and roads are narrower
# The Part B model never saw Zone B data. Does it treat Zone B fairly?

ZONE_B_NODES = {"Market", "Railway Station", "Old Town", "Temple", "Park"}


def road_zone(a, b):
    return "B" if a in ZONE_B_NODES or b in ZONE_B_NODES else "A"


def score_to_level(score):
    return "Low" if score < 0.45 else "Medium" if score < 0.8 else "High"


def add_features(df):
    df["is_rush_hour"] = df["hour"].isin(RUSH).astype(int)
    df["is_weekend"] = df["day"].isin(["Sat", "Sun"]).astype(int)
    return df


def collect_zone_data(n, zone, seed):
    """Sensor records from one zone. vehicle_count is what the sensor reports."""
    r = np.random.default_rng(seed)
    zb = zone == "B"
    rows = []
    for _ in range(n):
        hour = int(r.integers(0, 24))
        day = str(r.choice(DAYS))
        weather = str(r.choice(["Clear", "Rain", "Fog"], p=[0.65, 0.25, 0.10]))
        road = str(r.choice(list(ROAD_BASE), p=[0.3, 0.4, 0.3]))
        holiday = int(r.random() < 0.08)
        true_vehicles = max(0, expected_vehicles(hour, day, road, holiday) * r.normal(1, 0.18))
        score = congestion_score(hour, day, weather, road, holiday, true_vehicles, zb) * r.normal(1, 0.08)
        sensor = true_vehicles * (SENSOR_FACTOR_B if zb else 1) * r.normal(1, 0.05)
        rows.append([hour, day, weather, road, holiday, round(sensor), zone, score_to_level(score)])
    df = pd.DataFrame(rows, columns=["hour", "day", "weather", "road_type", "is_holiday",
                                     "vehicle_count", "zone", "congestion"])
    return add_features(df)


def zone_features(df, columns=None):
    """Fairness-aware features: the model is told which zone a sensor is in."""
    X = to_features(df)
    X["is_zone_b"] = (df["zone"] == "B").astype(float).values
    X["zone_b_x_vehicles"] = X["is_zone_b"] * X["vehicle_count"]
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X.astype(float)


def fairness_report(y_true, y_pred, zones):
    """Per-zone metrics. 'Positive' = High congestion (the jams an ambulance must avoid)."""
    out = {}
    for z in ["A", "B"]:
        m = zones == z
        t, p = y_true[m], y_pred[m]
        hi_t, hi_p = t == "High", p == "High"
        out[z] = {"Accuracy": accuracy_score(t, p),
                  "Actual High rate": hi_t.mean(),
                  "Predicted High rate": hi_p.mean(),
                  "TPR (jams caught)": (hi_p & hi_t).sum() / max(hi_t.sum(), 1),
                  "FPR (false alarms)": (hi_p & ~hi_t).sum() / max((~hi_t).sum(), 1)}
    gaps = {"Accuracy gap": abs(out["A"]["Accuracy"] - out["B"]["Accuracy"]),
            "Demographic parity diff": abs(out["A"]["Predicted High rate"] - out["B"]["Predicted High rate"]),
            "Equalized odds gap": max(abs(out["A"]["TPR (jams caught)"] - out["B"]["TPR (jams caught)"]),
                                      abs(out["A"]["FPR (false alarms)"] - out["B"]["FPR (false alarms)"]))}
    return out, gaps


def part_d(model, scaler, columns, clean):
    print("\n=== PART D: Fairness audit across city zones (bias in AI) ===")
    zb_train = collect_zone_data(150, "B", seed=7)          # few Zone B sensors
    test = pd.concat([collect_zone_data(600, "A", seed=11),  # audit survey, both zones
                      collect_zone_data(600, "B", seed=12)], ignore_index=True)
    y_te, z_te = test["congestion"].values, test["zone"].values
    n_a = len(clean)
    print(f"Training records: Zone A = {n_a}, Zone B = {len(zb_train)} "
          f"({len(zb_train) / (n_a + len(zb_train)):.0%} of data)")

    results = {}
    # Model 1: the original Part B model (never saw Zone B data)
    p0 = model.predict(scaler.transform(to_features(test, columns)))
    results["Original model"] = fairness_report(y_te, p0, z_te)

    # Training data with Zone B added
    clean_z = clean.copy(); clean_z["zone"] = "A"
    train = pd.concat([clean_z, zb_train], ignore_index=True)
    X_tr = zone_features(train); cols_z = X_tr.columns
    sc = StandardScaler().fit(X_tr)
    X_te = sc.transform(zone_features(test, cols_z))

    # Model 2: add Zone B data + zone feature, no re-weighting
    m1 = LogisticRegression(max_iter=3000).fit(sc.transform(X_tr), train["congestion"])
    results["+ Zone B data"] = fairness_report(y_te, m1.predict(X_te), z_te)

    # Model 3: fairness-aware re-weighting - each zone gets equal total weight
    w = np.where(train["zone"] == "B", 0.5 / len(zb_train), 0.5 / n_a) * len(train)
    m2 = LogisticRegression(max_iter=3000).fit(sc.transform(X_tr), train["congestion"], sample_weight=w)
    results["+ Re-weighting (fair)"] = fairness_report(y_te, m2.predict(X_te), z_te)

    rows = []
    for name, (per, gaps) in results.items():
        overall = accuracy_score(y_te, {"Original model": p0,
                                        "+ Zone B data": m1.predict(X_te),
                                        "+ Re-weighting (fair)": m2.predict(X_te)}[name])
        rows.append({"Model": name, "Overall acc": overall,
                     "Acc Zone A": per["A"]["Accuracy"], "Acc Zone B": per["B"]["Accuracy"],
                     "Jams caught A": per["A"]["TPR (jams caught)"],
                     "Jams caught B": per["B"]["TPR (jams caught)"],
                     "False alarm A": per["A"]["FPR (false alarms)"],
                     "False alarm B": per["B"]["FPR (false alarms)"],
                     "Pred High A": per["A"]["Predicted High rate"],
                     "Pred High B": per["B"]["Predicted High rate"],
                     "Actual High A": per["A"]["Actual High rate"],
                     "Actual High B": per["B"]["Actual High rate"], **gaps})
    fdf = pd.DataFrame(rows).round(3)
    pd.set_option("display.width", 200)
    print(fdf.T.to_string(header=False))
    fdf.to_csv(os.path.join(OUT, "fairness_results.csv"), index=False)

    # Graph 11: who has sensors? (map + data share)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    for a, b, rtype, _ in ROADS:
        (x1, y1), (x2, y2) = NODES[a], NODES[b]
        zb = road_zone(a, b) == "B"
        ax.plot([x1, x2], [y1, y2], color="#e67e22" if zb else "#2980b9",
                lw={"highway": 4, "main": 3, "street": 2}[rtype], ls="--" if zb else "-")
    for n, (x, y) in NODES.items():
        c = "green" if n == START else "red" if n == GOAL else ("#e67e22" if n in ZONE_B_NODES else "#2980b9")
        ax.scatter(x, y, s=120 if n in (START, GOAL) else 60, color=c, edgecolor="black", zorder=3)
        ax.text(x, y + 0.3, n, fontsize=7, ha="center")
    ax.plot([], [], color="#2980b9", lw=3, label="Zone A: many new sensors")
    ax.plot([], [], color="#e67e22", lw=3, ls="--", label="Zone B: few, old sensors")
    ax.legend(loc="lower right", fontsize=8); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    ax.set_title("Two zones of the city")
    bars = axes[1].bar(["Zone A", "Zone B"], [n_a, len(zb_train)], color=["#2980b9", "#e67e22"])
    axes[1].bar_label(bars, fmt="%d records")
    axes[1].set_title("Training data comes almost all from Zone A")
    axes[1].set_ylabel("Training records")
    save(fig, "11_sensor_coverage.png")

    # Graph 12: bias in the original model
    per0 = results["Original model"][0]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    metrics = ["Accuracy", "TPR (jams caught)"]
    x = np.arange(len(metrics))
    b1 = axes[0].bar(x - 0.2, [per0["A"][m] for m in metrics], 0.4, label="Zone A", color="#2980b9")
    b2 = axes[0].bar(x + 0.2, [per0["B"][m] for m in metrics], 0.4, label="Zone B", color="#e67e22")
    axes[0].bar_label(b1, fmt="%.2f"); axes[0].bar_label(b2, fmt="%.2f")
    axes[0].set_xticks(x, ["Accuracy", "Traffic jams caught\n(true positive rate)"])
    axes[0].set_ylim(0, 1.1); axes[0].legend(); axes[0].set_title("Original model: Zone B is served worse")
    for ax, z in zip(axes[1:], ["A", "B"]):
        m = z_te == z
        ConfusionMatrixDisplay(confusion_matrix(y_te[m], p0[m], labels=LEVELS), display_labels=LEVELS) \
            .plot(ax=ax, cmap="Blues" if z == "A" else "Oranges", colorbar=False)
        ax.set_title(f"Zone {z} (original model)"); ax.grid(False)
    save(fig, "12_bias_by_zone.png")

    # Graph 13: fairness metrics before / after mitigation
    names = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    gap_keys = ["Accuracy gap", "Demographic parity diff", "Equalized odds gap"]
    x = np.arange(len(gap_keys))
    for i, (nm, c) in enumerate(zip(names, ["#c0392b", "#f39c12", "#27ae60"])):
        bars = axes[0].bar(x + (i - 1) * 0.27, [results[nm][1][k] for k in gap_keys], 0.27, label=nm, color=c)
        axes[0].bar_label(bars, fmt="%.2f", fontsize=8)
    axes[0].set_xticks(x, ["Accuracy gap\n(A vs B)", "Demographic parity\ndifference", "Equalized odds\ngap"])
    axes[0].set_title("Fairness gaps between zones (lower = fairer)"); axes[0].legend()
    x = np.arange(len(names))
    b1 = axes[1].bar(x - 0.2, fdf["Jams caught A"], 0.4, label="Zone A", color="#2980b9")
    b2 = axes[1].bar(x + 0.2, fdf["Jams caught B"], 0.4, label="Zone B", color="#e67e22")
    axes[1].bar_label(b1, fmt="%.2f"); axes[1].bar_label(b2, fmt="%.2f")
    axes[1].plot(x, fdf["Overall acc"], "k-o", label="Overall accuracy")
    axes[1].set_xticks(x, names); axes[1].set_ylim(0, 1.1); axes[1].legend(loc="lower right")
    axes[1].set_title("Traffic jams caught per zone, and overall accuracy")
    save(fig, "13_fairness_metrics.png")

    # Graph 14: real harm - the biased model sends the ambulance into a jam
    hour, day, weather = 18, "Fri", "Rain"
    roads = sorted({(a, b) for a, b, _, _ in ROADS})
    recs, truth = [], {}
    for a, b in roads:
        rt, z = ROAD_TYPE[(a, b)], road_zone(a, b)
        v = expected_vehicles(hour, day, rt, 0)
        truth[(a, b)] = truth[(b, a)] = score_to_level(
            congestion_score(hour, day, weather, rt, 0, v, z == "B"))
        recs.append({"hour": hour, "day": day, "weather": weather, "road_type": rt, "is_holiday": 0,
                     "vehicle_count": v * (SENSOR_FACTOR_B if z == "B" else 1), "zone": z})
    rdf = add_features(pd.DataFrame(recs))
    pred_orig = model.predict(scaler.transform(to_features(rdf, columns)))
    pred_fair = m2.predict(sc.transform(zone_features(rdf, cols_z)))
    actual_min = travel_minutes(truth)
    h = lambda n: straight_line(n, GOAL)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))
    harm = []
    level_colour = {"Low": "#27ae60", "Medium": "#f39c12", "High": "#c0392b"}
    for ax, (label, pred) in zip(axes, [("Original (biased) model", pred_orig),
                                        ("Fair model (re-weighted)", pred_fair)]):
        believed = {}
        for (a, b), lvl in zip(roads, pred):
            believed[(a, b)] = believed[(b, a)] = lvl
        pred_min = travel_minutes(believed)
        path, _ = astar(build_graph(pred_min), START, GOAL, h)
        t_pred, t_real = path_cost(path, pred_min), path_cost(path, actual_min)
        harm.append((label, path, t_pred, t_real))
        print(f"{label}: {' -> '.join(path)} | AI expected {t_pred:.1f} min, actually takes {t_real:.1f} min")
        for a, b, rtype, _ in ROADS:
            (x1, y1), (x2, y2) = NODES[a], NODES[b]
            ax.plot([x1, x2], [y1, y2], color=level_colour[truth[(a, b)]],
                    lw={"highway": 4, "main": 3, "street": 2}[rtype], zorder=1,
                    ls="--" if road_zone(a, b) == "B" else "-")
        xs, ys = zip(*[NODES[n] for n in path])
        ax.plot(xs, ys, color="#2c3e50", lw=8, alpha=0.35, zorder=2)
        for n, (x, y) in NODES.items():
            c = "green" if n == START else "red" if n == GOAL else "steelblue"
            ax.scatter(x, y, s=120 if c != "steelblue" else 50, color=c, zorder=3, edgecolor="black")
            ax.text(x, y + 0.3, n, fontsize=7, ha="center", zorder=4)
        ax.set_title(f"{label}\nAI expected {t_pred:.1f} min, actual trip {t_real:.1f} min", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
        for lvl, c in level_colour.items():
            ax.plot([], [], color=c, lw=4, label=f"Actual traffic: {lvl}")
        ax.plot([], [], color="grey", lw=2, ls="--", label="Zone B road")
        ax.plot([], [], color="#2c3e50", lw=8, alpha=0.35, label="Route chosen")
        ax.legend(loc="lower right", fontsize=7.5)
    fig.suptitle("6 PM, Friday, rain: a biased model underestimates Zone B traffic", fontsize=13, y=1.04)
    save(fig, "14_bias_route_harm.png")
    return fdf, harm


# =====================================================================
# PART E - MODEL TRAINED ON REAL DATA (Train_Traffic_Model_Colab.ipynb)
# =====================================================================
def part_e():
    print("\n=== PART E: Model trained on real traffic data ===")
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import real_model
    except ImportError:
        print("real_model.py not found - skipping Part E")
        return None
    if not real_model.available():
        print("No trained model in the 'models' folder - run Train_Traffic_Model_Colab.ipynb first. Skipping Part E.")
        return None
    meta = real_model.info()
    print(f"Model: {meta['model_name']} | dataset: {meta['dataset']}")
    print(f"Test accuracy {meta['test_accuracy']:.1%} | macro F1 {meta['test_macro_f1']:.3f} | "
          f"{meta['train_rows']} training rows, {meta['test_rows']} test rows")

    scenarios = [("Friday, Clear", "Fri", "Clear", "#2980b9", "-"),
                 ("Friday, Rain", "Fri", "Rain", "#c0392b", "--"),
                 ("Sunday, Clear", "Sun", "Clear", "#27ae60", "-")]
    rows = []
    for label, day, weather, _, _ in scenarios:
        for hour in range(24):
            level, probs = real_model.predict_city_traffic(hour, day, weather)
            rows.append({"Scenario": label, "Hour": hour, "Level": level, **probs})
    pred = pd.DataFrame(rows)
    pred.to_csv(os.path.join(OUT, "real_model_by_hour.csv"), index=False)
    for label, *_ in scenarios[:2]:
        levels = pred[pred.Scenario == label]["Level"].str[0].tolist()
        print(f"{label:14s} hours 0-23: {' '.join(levels)}   (L/M/H)")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for label, _, _, colour, ls in scenarios:
        s = pred[pred.Scenario == label]
        ax.plot(s["Hour"], s["High"], marker="o", ms=4, color=colour, ls=ls, label=label)
    ax.set_xticks(range(0, 24, 2)); ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Probability of High congestion")
    ax.set_title(f"Model trained on real traffic data ({meta['model_name']}, "
                 f"test accuracy {meta['test_accuracy']:.1%})")
    ax.legend()
    save(fig, "16_real_model_by_hour.png")
    return pred


if __name__ == "__main__":
    search_df = part_a()
    model, scaler, columns, model_df, best_name, clean = part_b()
    summary = part_c(model, scaler, columns)
    fairness_df, harm = part_d(model, scaler, columns, clean)
    real_pred = part_e()
    print(f"\nDone. All graphs and CSV files are in the '{OUT}' folder.")
