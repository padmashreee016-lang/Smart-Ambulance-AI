"""
Smart Ambulance Route Planner - LIVE DEMO (runs in your browser, no internet needed)

Type a request in plain English, e.g. "fastest route at 6 pm friday in rain".
The AI predicts traffic on every road, searches for a route (animated) and
explains its decision in words.

Run:  python live_demo.py   (or double-click Run_Live_Demo.bat)
Keep the black window open while you use the demo. Close it to stop.
"""

import json
import os
import re
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import ambulance_ai as A
import real_model

ROADS_U = sorted({(a, b) for a, b, _, _ in A.ROADS})
ALGO_FN = {"A*": A.astar, "Uniform Cost": A.ucs, "Greedy Best-First": A.greedy,
           "BFS": A.bfs, "DFS": A.dfs}
WEATHERS = ["Clear", "Rain", "Fog"]
REAL = "Real data (trained by me)"
HAS_REAL = real_model.available()
MODEL_NAMES = ([REAL] if HAS_REAL else []) + ["Fair (re-weighted)", "Original (biased)"]
DEFAULTS = {"hour": 18, "day": "Fri", "weather": "Rain", "algo": "A*", "cost": "time",
            "model": MODEL_NAMES[0]}
ROAD_FACTOR = {"highway": 1.0, "main": 0.8, "street": 0.6}  # highways carry the most traffic


# ---------------------------------------------------------------- AI models
def train_models():
    """Same training as ambulance_ai.py (Part B original model, Part D fair model)."""
    raw = A.collect_data()
    clean, _ = A.preprocess(raw)
    X, y = A.to_features(clean), clean["congestion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    sc = StandardScaler().fit(X_tr)
    orig = LogisticRegression(max_iter=2000).fit(sc.transform(X_tr), y_tr)
    acc = accuracy_score(y_te, orig.predict(sc.transform(X_te)))

    zb = A.collect_zone_data(150, "B", seed=7)
    cz = clean.copy(); cz["zone"] = "A"
    train = pd.concat([cz, zb], ignore_index=True)
    Xz = A.zone_features(train)
    scz = StandardScaler().fit(Xz)
    w = np.where(train["zone"] == "B", 0.5 / len(zb), 0.5 / len(cz)) * len(train)
    fair = LogisticRegression(max_iter=3000).fit(scz.transform(Xz), train["congestion"], sample_weight=w)
    return {"Original (biased)": (orig, sc, X.columns, A.to_features),
            "Fair (re-weighted)": (fair, scz, Xz.columns, A.zone_features), "acc": acc}


def road_traffic(models, model_name, hour, day, weather):
    """Returns (predicted level per road, real level per road)."""
    recs, truth = [], {}
    for a, b in ROADS_U:
        rt, z = A.ROAD_TYPE[(a, b)], A.road_zone(a, b)
        v = A.expected_vehicles(hour, day, rt, 0)
        truth[(a, b)] = truth[(b, a)] = A.score_to_level(
            A.congestion_score(hour, day, weather, rt, 0, v, z == "B"))
        recs.append({"hour": hour, "day": day, "weather": weather, "road_type": rt,
                     "is_holiday": 0, "zone": z,
                     "vehicle_count": v * (A.SENSOR_FACTOR_B if z == "B" else 1)})
    pred = {}
    if model_name == REAL:
        # The real-data model predicts one congestion level for the whole city.
        # Each road gets a share of it according to its type.
        _, probs = real_model.predict_city_traffic(hour, day, weather)
        s = real_model.city_score(probs)
        for a, b in ROADS_U:
            r = s * ROAD_FACTOR[A.ROAD_TYPE[(a, b)]]
            pred[(a, b)] = pred[(b, a)] = "High" if r >= 0.6 else "Medium" if r >= 0.3 else "Low"
        return pred, truth
    df = A.add_features(pd.DataFrame(recs))
    model, scaler, cols, feat = models[model_name]
    for (a, b), lvl in zip(ROADS_U, model.predict(scaler.transform(feat(df, cols)))):
        pred[(a, b)] = pred[(b, a)] = str(lvl)
    return pred, truth


# ---------------------------------------------------------------- language
def parse_request(text):
    """Understands a plain-English request and returns the settings it mentions."""
    t = " " + text.lower() + " "
    out = {}
    m = re.search(r"(\d{1,2})(?::\d{2})?\s*(am|pm)", t)
    if m and 1 <= int(m.group(1)) <= 12:
        out["hour"] = int(m.group(1)) % 12 + (12 if m.group(2) == "pm" else 0)
    else:
        m = re.search(r"\b(\d{1,2}):\d{2}\b", t)
        if m and int(m.group(1)) < 24:
            out["hour"] = int(m.group(1))
        else:
            for word, h in [("midnight", 0), ("night", 23), ("morning", 9), ("afternoon", 14),
                            ("noon", 12), ("evening", 18), ("rush", 18)]:
                if word in t:
                    out["hour"] = h
                    break
    for full, short in [("monday", "Mon"), ("tuesday", "Tue"), ("wednesday", "Wed"), ("thursday", "Thu"),
                        ("friday", "Fri"), ("saturday", "Sat"), ("sunday", "Sun")]:
        if full in t or re.search(rf"\b{short.lower()}\b", t):
            out["day"] = short
    if "weekend" in t:
        out["day"] = "Sat"
    for word, w in [("rain", "Rain"), ("fog", "Fog"), ("clear", "Clear"), ("sunny", "Clear")]:
        if word in t:
            out["weather"] = w
    for word, a in [("a*", "A*"), ("a star", "A*"), ("astar", "A*"), ("uniform", "Uniform Cost"),
                    ("ucs", "Uniform Cost"), ("greedy", "Greedy Best-First"), ("bfs", "BFS"),
                    ("breadth", "BFS"), ("dfs", "DFS"), ("depth", "DFS")]:
        if word in t:
            out["algo"] = a
    if "shortest" in t or "distance" in t:
        out["cost"] = "km"
    if "fastest" in t or "quick" in t or "traffic" in t:
        out["cost"] = "time"
    if HAS_REAL and any(w in t for w in ("real", "trained", "colab", "my model", "random forest")):
        out["model"] = REAL
    elif "biased" in t or "original" in t or "unfair" in t:
        out["model"] = "Original (biased)"
    elif "fair" in t:
        out["model"] = "Fair (re-weighted)"
    return out


LABELS = {"hour": "time", "day": "day", "weather": "weather", "algo": "algorithm",
          "cost": "goal", "model": "traffic model"}


def describe(req):
    parts = []
    for k, v in req.items():
        if k == "hour":
            v = f"{v:02d}:00"
        elif k == "cost":
            v = "shortest distance" if v == "km" else "fastest time"
        parts.append(f"{LABELS[k]} = {v}")
    return ", ".join(parts)


class Tracer(dict):
    """A graph that remembers the order in which the search expands locations."""
    def __init__(self, graph):
        super().__init__(graph)
        self.order = []

    def __getitem__(self, key):
        self.order.append(key)
        return dict.__getitem__(self, key)


# ---------------------------------------------------------------- planning
def plan(models, s, question=""):
    """Runs the whole AI pipeline for the given settings and returns everything to show."""
    understood = ""
    if question.strip():
        req = parse_request(question)
        s = {**s, **req}
        understood = ("I understood: " + describe(req) + "." if req else
                      "I could not find a time, day, weather, algorithm or model in that, "
                      "so I kept the current settings.")
    hour, day, weather = s["hour"], s["day"], s["weather"]
    algo, cost_mode, model_name = s["algo"], s["cost"], s["model"]

    pred, truth = road_traffic(models, model_name, hour, day, weather)
    pred_min, real_min = A.travel_minutes(pred), A.travel_minutes(truth)
    cost = A.ROAD_KM if cost_mode == "km" else pred_min
    h = lambda n: A.straight_line(n, A.GOAL)
    graph = Tracer(A.build_graph(cost))
    path, expanded = ALGO_FN[algo](graph, A.START, A.GOAL, h)
    best, _ = A.astar(A.build_graph(real_min), A.START, A.GOAL, h)
    shortest, _ = A.astar(A.build_graph(A.ROAD_KM), A.START, A.GOAL, h)
    optimal, _ = A.astar(A.build_graph(cost), A.START, A.GOAL, h)

    t_exp, t_real, t_best = (A.path_cost(path, pred_min), A.path_cost(path, real_min),
                             A.path_cost(best, real_min))

    # The AI explains its decision in words
    counts = {l: sum(1 for r in ROADS_U if pred[r] == l) for l in A.LEVELS}
    story = [f"For {hour:02d}:00 on {day} in {weather.lower()} weather, I predicted traffic on all 25 roads: "
             f"{counts['High']} High, {counts['Medium']} Medium, {counts['Low']} Low."]
    on_path = set(zip(path, path[1:])) | set(zip(path[1:], path))
    if cost_mode == "km":
        story.append("You asked for the shortest distance, so I ignored traffic.")
    else:
        avoided = [f"{a} to {b}" for a, b in zip(shortest, shortest[1:])
                   if (a, b) not in on_path and pred[(a, b)] == "High"]
        if avoided:
            story.append("I left the shortest road to avoid High traffic on: " + ", ".join(avoided) + ".")
        elif path == shortest:
            story.append("The shortest road is also the fastest right now.")
        else:
            story.append("I chose faster roads (highways and main roads) over the shortest road.")
        saved = A.path_cost(shortest, pred_min) - t_exp
        if saved > 0.5:
            story.append(f"By my prediction this saves {saved:.1f} minutes.")
    story.append(f"I used {algo} search and explored {expanded} locations.")
    if A.path_cost(path, cost) > A.path_cost(optimal, cost) + 0.05:
        story.append(f"Note: {algo} does not guarantee the best route. A* would find a better one.")

    is_real = model_name == REAL
    if is_real:
        level, probs = real_model.predict_city_traffic(hour, day, weather)
        meta = real_model.info()
        n_rows = meta["train_rows"] + meta["test_rows"]
        story.insert(1, f"My {meta['model_name']}, trained on {n_rows:,} real hourly traffic records, rates this time as "
                        f"{level} congestion ({probs.get('High', 0):.0%} chance of High).")
        warn, warn_kind = (f"This prediction comes from the model I trained on real traffic data "
                           f"(UCI Metro Interstate Traffic Volume). Test accuracy: "
                           f"{real_model.model_accuracy():.1%}."), "good"
    elif t_real - t_exp > 5:
        warn, warn_kind = (f"Reality check: the trip actually takes {t_real:.1f} min, {t_real - t_exp:.1f} min "
                           "more than I expected. Zone B's old sensors undercount vehicles, so this model "
                           "underestimates traffic there. This is bias. Try the fair model."), "bad"
    elif t_real - t_best > 1:
        warn, warn_kind = (f"Reality check: this route is {t_real - t_best:.1f} min slower than the best "
                           "possible route."), "warn"
    else:
        warn, warn_kind = "Reality check: this is the fastest possible route in real traffic.", "good"

    return {
        "settings": s,
        "acc": round((real_model.model_accuracy() if is_real else models["acc"]) * 100, 1),
        "acc_label": "real data, Random Forest" if is_real else "simulated data",
        "nodes": {n: list(xy) for n, xy in A.NODES.items()},
        "start": A.START, "goal": A.GOAL,
        "roads": [{"a": a, "b": b, "type": A.ROAD_TYPE[(a, b)], "zone": A.road_zone(a, b),
                   "pred": pred[(a, b)], "km": A.ROAD_KM[(a, b)]} for a, b in ROADS_U],
        "explored": graph.order, "path": path,
        "stats": {"km": round(A.path_cost(path, A.ROAD_KM), 2), "expanded": expanded,
                  "expected": round(t_exp, 1),
                  # the simulated "real traffic" only applies to the simulated models
                  "actual": None if is_real else round(t_real, 1),
                  "best": None if is_real else round(t_best, 1)},
        "understood": understood, "story": " ".join(story), "warn": warn, "warn_kind": warn_kind,
    }


def clean_settings(qs):
    """Reads the settings sent by the page, falling back to defaults for anything invalid."""
    s = dict(DEFAULTS)
    get = lambda k: qs.get(k, [""])[0]
    if get("hour").isdigit() and 0 <= int(get("hour")) <= 23:
        s["hour"] = int(get("hour"))
    if get("day") in A.DAYS: s["day"] = get("day")
    if get("weather") in WEATHERS: s["weather"] = get("weather")
    if get("algo") in ALGO_FN: s["algo"] = get("algo")
    if get("cost") in ("km", "time"): s["cost"] = get("cost")
    if get("model") in MODEL_NAMES: s["model"] = get("model")
    return s


# ---------------------------------------------------------------- web page
PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ambulance Route AI - Live Demo</title>
<style>
  :root { --navy:#1b2a41; --navy2:#24364f; --red:#d7263d; --ice:#e8eef5; --grey:#5b6775; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: Calibri, "Segoe UI", Arial, sans-serif; background: var(--ice); color: var(--navy); }
  .app { display:grid; grid-template-columns: 400px 1fr; height:100vh; }
  aside { background: var(--navy); color:white; display:flex; flex-direction:column; padding:16px; min-height:0; }
  h1 { font-family: Cambria, Georgia, serif; font-size:24px; margin:0; }
  .sub { color:#9fb3c8; font-size:13px; margin:2px 0 10px; }
  #chat { flex:1; overflow-y:auto; display:flex; flex-direction:column; gap:8px; padding:4px 2px; min-height:120px; }
  .msg { padding:9px 12px; border-radius:12px; font-size:14.5px; line-height:1.4; max-width:94%; }
  .user { align-self:flex-end; background: var(--red); }
  .ai { align-self:flex-start; background: var(--navy2); }
  .ai b { color:#ffd166; }
  .note { margin-top:6px; padding:6px 8px; border-radius:8px; font-size:13.5px; }
  .note.bad { background:#5c1f29; color:#ffd9de; } .note.warn { background:#5a4513; color:#ffe9b0; }
  .note.good { background:#17503a; color:#c9f5e0; }
  form { display:flex; gap:6px; margin-top:10px; }
  #q { flex:1; padding:10px; border-radius:8px; border:none; font-size:15px; font-family:inherit; }
  button { cursor:pointer; font-family:inherit; }
  .send { background: var(--red); color:white; border:none; border-radius:8px; padding:0 16px; font-weight:bold; font-size:15px; }
  .chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
  .chip { background:transparent; color:#cfe0f1; border:1px solid #4a6282; border-radius:14px; padding:4px 10px; font-size:13px; }
  .chip:hover { background: var(--navy2); }
  details { margin-top:10px; border-top:1px solid #3a4f6c; padding-top:8px; font-size:14px; }
  summary { cursor:pointer; color:#cfe0f1; }
  .grid { display:grid; grid-template-columns: 1fr 1fr; gap:6px 8px; margin-top:8px; }
  .grid label { font-size:12px; color:#9fb3c8; display:block; }
  select { width:100%; padding:5px; border-radius:6px; border:none; font-family:inherit; font-size:14px; }
  .go { grid-column: 1 / -1; background:#ffffff; color:var(--navy); border:none; border-radius:8px; padding:8px; font-weight:bold; }
  main { padding:14px 18px; display:flex; flex-direction:column; min-width:0; min-height:0; }
  #title { font-size:16px; font-weight:bold; margin-bottom:8px; }
  .card { background:white; border-radius:12px; flex:1; min-height:0; display:flex; }
  svg { width:100%; height:100%; }
  .stats { display:grid; grid-template-columns: repeat(5, 1fr); gap:10px; margin-top:10px; }
  .tile { background:white; border-radius:10px; padding:8px 12px; }
  .tile .v { font-family: Cambria, Georgia, serif; font-size:24px; font-weight:bold; }
  .tile .l { font-size:12.5px; color: var(--grey); }
  .legend { display:flex; flex-wrap:wrap; gap:14px; font-size:12.5px; color:var(--grey); margin-top:8px; }
  .sw { display:inline-block; width:22px; height:5px; vertical-align:middle; margin-right:5px; border-radius:2px; }
  .dot { display:inline-block; width:11px; height:11px; border-radius:50%; vertical-align:middle; margin-right:5px; border:1px solid #333; }
  @media (max-width: 900px) { .app { grid-template-columns: 1fr; height:auto; } .stats { grid-template-columns: repeat(2, 1fr); } .card { min-height:420px; } }
</style></head>
<body><div class="app">
<aside>
  <h1>Ambulance Route AI</h1>
  <div class="sub" id="acc">Loading the AI models...</div>
  <div id="chat"></div>
  <form id="ask"><input id="q" autocomplete="off" placeholder="Ask: fastest route at 6 pm friday in rain"><button class="send">Ask</button></form>
  <div class="chips">
    <button class="chip">Fastest route at 6 pm Friday in rain</button>
    __REAL_CHIP__
    <button class="chip">Now use the biased model</button>
    <button class="chip">Use the fair model</button>
    <button class="chip">Shortest route at 3 am Tuesday, clear</button>
    <button class="chip">Try BFS</button>
    <button class="chip">Try greedy search</button>
    <button class="chip">Use A*, fastest, 9 am Monday in fog</button>
  </div>
  <details>
    <summary>Manual controls</summary>
    <div class="grid">
      <div><label>Time</label><select id="hour"></select></div>
      <div><label>Day</label><select id="day"></select></div>
      <div><label>Weather</label><select id="weather"><option>Clear<option>Rain<option>Fog</select></div>
      <div><label>Algorithm</label><select id="algo"><option>A*<option>Uniform Cost<option>Greedy Best-First<option>BFS<option>DFS</select></div>
      <div><label>Goal</label><select id="cost"><option value="time">Fastest time<option value="km">Shortest distance</select></div>
      <div><label>Traffic model</label><select id="model">__MODEL_OPTIONS__</select></div>
      <div style="grid-column:1/-1"><label><input type="checkbox" id="animate" checked> Animate the search</label></div>
      <button class="go" id="go">Find route</button>
    </div>
  </details>
</aside>
<main>
  <div id="title">Smart Ambulance Route Planner</div>
  <div class="card"><svg id="map" viewBox="0 0 1000 800" preserveAspectRatio="xMidYMid meet"></svg></div>
  <div class="stats">
    <div class="tile"><div class="v" id="s-km">-</div><div class="l">Distance (km)</div></div>
    <div class="tile"><div class="v" id="s-exp">-</div><div class="l">Locations explored</div></div>
    <div class="tile"><div class="v" id="s-expected">-</div><div class="l">AI expected time (min)</div></div>
    <div class="tile"><div class="v" id="s-actual">-</div><div class="l">Actual time in real traffic (min)</div></div>
    <div class="tile"><div class="v" id="s-best">-</div><div class="l">Best possible (min)</div></div>
  </div>
  <div class="legend">
    <span><span class="sw" style="background:#27ae60"></span>Predicted Low</span>
    <span><span class="sw" style="background:#f39c12"></span>Predicted Medium</span>
    <span><span class="sw" style="background:#c0392b"></span>Predicted High</span>
    <span><span class="sw" style="background:repeating-linear-gradient(90deg,#888 0 6px,transparent 6px 10px)"></span>Zone B road (few, old sensors)</span>
    <span><span class="dot" style="background:#f1c40f"></span>Explored by search (numbered)</span>
    <span><span class="sw" style="background:#1b2a41;height:8px;opacity:.5"></span>Route chosen</span>
  </div>
</main>
</div>
<script>
const $ = id => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const COL = {Low:"#27ae60", Medium:"#f39c12", High:"#c0392b"};
const DAYS = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"];
for (let h = 0; h < 24; h++) $("hour").add(new Option(String(h).padStart(2,"0") + ":00", h));
DAYS.forEach(d => $("day").add(new Option(d, d)));
let runId = 0;

const px = ([x, y]) => [70 + x * 86, 740 - y * 80];
function el(tag, attrs, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  return e;
}
function bubble(cls, text) {
  const d = document.createElement("div"); d.className = "msg " + cls; d.textContent = text;
  $("chat").appendChild(d); $("chat").scrollTop = $("chat").scrollHeight; return d;
}
function draw(d, shown, withPath) {
  const svg = $("map"); svg.replaceChildren();
  const useTraffic = d.settings.cost === "time";
  for (const r of d.roads) {
    const [x1, y1] = px(d.nodes[r.a]), [x2, y2] = px(d.nodes[r.b]);
    svg.appendChild(el("line", {x1, y1, x2, y2, stroke: useTraffic ? COL[r.pred] : "#9aa5b1",
      "stroke-width": {highway:7, main:5, street:3}[r.type], "stroke-linecap":"round",
      "stroke-dasharray": r.zone === "B" ? "10 7" : ""}));
  }
  if (withPath) {
    svg.appendChild(el("polyline", {points: d.path.map(n => px(d.nodes[n]).join(",")).join(" "),
      fill:"none", stroke:"#1b2a41", "stroke-width":18, "stroke-opacity":0.42,
      "stroke-linecap":"round", "stroke-linejoin":"round"}));
  }
  const order = {}; shown.forEach((n, i) => { if (!(n in order)) order[n] = i + 1; });
  const current = withPath ? null : shown[shown.length - 1];
  for (const n in d.nodes) {
    const [x, y] = px(d.nodes[n]);
    const special = n === d.start || n === d.goal;
    const fill = n === d.start ? "#2ecc71" : n === d.goal ? "#e74c3c" : (n in order ? "#f1c40f" : "#5b8db8");
    svg.appendChild(el("circle", {cx:x, cy:y, r: special ? 13 : (n in order ? 11 : 8), fill,
      stroke:"#111", "stroke-width": n === current ? 4 : 1.2}));
    svg.appendChild(el("text", {x, y: y - 18, "text-anchor":"middle", "font-size":15, fill:"#1b2a41",
      "font-weight": special ? "bold" : "normal", "paint-order":"stroke", stroke:"white", "stroke-width":4}, n));
    if (n in order) svg.appendChild(el("text", {x: x + 16, y: y + 22, "font-size":13, fill:"#7d5a00",
      "font-weight":"bold", "paint-order":"stroke", stroke:"white", "stroke-width":3}, order[n]));
  }
}
function setStats(s) {
  $("s-km").textContent = s ? s.km : "-"; $("s-exp").textContent = s ? s.expanded : "-";
  $("s-expected").textContent = s ? s.expected : "-";
  $("s-actual").textContent = s && s.actual !== null ? s.actual : "-";
  $("s-best").textContent = s && s.best !== null ? s.best : "-";
}
async function go(question) {
  const id = ++runId;
  const p = new URLSearchParams({hour:$("hour").value, day:$("day").value, weather:$("weather").value,
    algo:$("algo").value, cost:$("cost").value, model:$("model").value, q: question || ""});
  if (question) bubble("user", question);
  const b = bubble("ai", "Predicting traffic and searching...");
  let d;
  try {
    const r = await fetch("/api/route?" + p); d = await r.json();
    if (d.error) throw new Error(d.error);
  } catch (e) { b.textContent = "Something went wrong: " + e.message; return; }
  for (const k of ["hour","day","weather","algo","cost","model"]) $(k).value = d.settings[k];
  $("acc").textContent = "Traffic model accuracy: " + d.acc + "% (" + d.acc_label + ") | runs on this laptop";
  const hh = String(d.settings.hour).padStart(2,"0") + ":00";
  const head = `${hh} ${d.settings.day}, ${d.settings.weather} | ${d.settings.algo} by ` +
    (d.settings.cost === "km" ? "distance" : "predicted time") + ` | ${d.settings.model} model`;
  setStats(null);
  if ($("animate").checked) {
    for (let i = 1; i <= d.explored.length; i++) {
      if (id !== runId) return;
      $("title").textContent = `${d.settings.algo} is searching... step ${i} of ${d.explored.length}: ${d.explored[i-1]}`;
      draw(d, d.explored.slice(0, i), false);
      await new Promise(r => setTimeout(r, 420));
    }
  }
  if (id !== runId) return;
  $("title").textContent = head;
  draw(d, d.explored, true); setStats(d.stats);
  b.textContent = "";
  if (d.understood) { const u = document.createElement("b"); u.textContent = d.understood + " "; b.appendChild(u); }
  b.appendChild(document.createTextNode(d.story + " Route: " + d.path.join(" > ") + "."));
  const n = document.createElement("div"); n.className = "note " + d.warn_kind; n.textContent = d.warn; b.appendChild(n);
  $("chat").scrollTop = $("chat").scrollHeight;
}
$("ask").addEventListener("submit", e => { e.preventDefault(); const q = $("q").value.trim(); if (q) { $("q").value = ""; go(q); } });
document.querySelectorAll(".chip").forEach(c => c.addEventListener("click", () => go(c.textContent)));
$("go").addEventListener("click", () => go(""));
bubble("ai", "Hello! I am the ambulance route AI. Tell me the time, day and weather, and I will predict the traffic and find the fastest route from the Accident Site to City Hospital. You can also ask me to use a different search algorithm or traffic model.");
$("hour").value = 18; $("day").value = "Fri"; $("weather").value = "Rain";
go("");
</script></body></html>
"""


def make_handler(models):
    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, ctype):
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                page = PAGE.replace("__MODEL_OPTIONS__", "".join(f"<option>{m}" for m in MODEL_NAMES))
                page = page.replace("__REAL_CHIP__", '<button class="chip">Use my real-data model</button>'
                                    if HAS_REAL else "")
                self.send(200, page, "text/html")
            elif u.path == "/api/route":
                qs = parse_qs(u.query)
                try:
                    result = plan(models, clean_settings(qs), qs.get("q", [""])[0][:300])
                    self.send(200, json.dumps(result), "application/json")
                except Exception as e:  # show the problem on the page instead of a blank screen
                    self.send(500, json.dumps({"error": str(e)}), "application/json")
            else:
                self.send(404, "Not found", "text/plain")

        def log_message(self, *args):
            pass
    return Handler


if __name__ == "__main__":
    print("Training the AI traffic models, please wait a few seconds...")
    models = train_models()

    if "--selftest" in sys.argv:  # checks the AI answers without opening the browser
        s = dict(DEFAULTS)
        for q in sys.argv[sys.argv.index("--selftest") + 1:]:
            r = plan(models, s, q)
            s = r["settings"]
            print(f"\nQ: {q}\n{r['understood']} {r['story']}\nRoute: {' > '.join(r['path'])}\n{r['stats']}\n{r['warn']}")
        sys.exit()

    server = None
    for port in range(8765, 8776):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(models))
            break
        except OSError:
            continue
    if server is None:
        sys.exit("Could not start the demo: ports 8765-8775 are all in use.")
    url = f"http://localhost:{port}"
    print(f"\nLive demo is running at {url}\nKeep this window open. Close it (or press Ctrl+C) to stop the demo.")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Demo stopped.")
