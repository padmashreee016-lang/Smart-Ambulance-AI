"""Builds Smart_Ambulance_AI.pptx from the graphs in the outputs folder.
Run ambulance_ai.py first, then:  python make_ppt.py"""

import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

OUT = "outputs"
NAVY = RGBColor(0x1B, 0x2A, 0x41)
RED = RGBColor(0xD7, 0x26, 0x3D)
ICE = RGBColor(0xE8, 0xEE, 0xF5)
GREY = RGBColor(0x5B, 0x67, 0x75)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x1E, 0x8E, 0x5A)
ORANGE = RGBColor(0xE6, 0x7E, 0x22)
BLUE = RGBColor(0x29, 0x80, 0xB9)
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SW = 13.333
count = [0]


def bg(slide, colour):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = colour


def text(slide, x, y, w, h, content, size=16, colour=NAVY, bold=False, font=BODY,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, bullets=False, italic=False,
         space_after=6, name=None):
    """content: a string or a list of strings (one paragraph each).
    A paragraph can be (text, {'bold':..,'colour':..,'size':..}) for custom style."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    items = content if isinstance(content, list) else [content]
    for i, item in enumerate(items):
        txt, opt = (item if isinstance(item, tuple) else (item, {}))
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = txt
        f = r.font
        f.name = opt.get("font", font)
        f.size = Pt(opt.get("size", size))
        f.bold = opt.get("bold", bold)
        f.italic = opt.get("italic", italic)
        f.color.rgb = opt.get("colour", colour)
        if bullets and opt.get("bullet", True):
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.28)))
            pPr.set("indent", str(-Inches(0.24)))
            bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
            pPr.append(bu)
    return box


def rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    else:
        s.line.fill.background()
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    s.shadow.inherit = False
    return s


def image(slide, path, x, y, w, h):
    """Fit an image inside the box, keeping its shape, centred."""
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    pic = slide.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2),
                                   Inches(pw), Inches(ph))
    return pic


def new_slide(title=None, dark=False, notes=""):
    s = prs.slides.add_slide(BLANK)
    count[0] += 1
    bg(s, NAVY if dark else WHITE)
    if title:
        text(s, 0.6, 0.35, 12.1, 0.9, title, size=34, bold=True, font=HEAD,
             colour=WHITE if dark else NAVY, anchor=MSO_ANCHOR.MIDDLE, name="Title")
    if count[0] > 1:
        text(s, SW - 1.4, 7.0, 0.9, 0.35, str(count[0]), size=10,
             colour=ICE if dark else GREY, align=PP_ALIGN.RIGHT)
        text(s, 0.6, 7.0, 6, 0.35, "Smart Ambulance Route Planner  |  Essentials of AI",
             size=10, colour=ICE if dark else GREY)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def stat(slide, x, y, w, number, label, colour=RED, dark=False):
    text(slide, x, y, w, 0.9, number, size=44, bold=True, font=HEAD, colour=colour)
    text(slide, x, y + 0.9, w, 0.7, label, size=14, colour=ICE if dark else GREY)


def g(name):
    return os.path.join(OUT, name)


# 1. Title -------------------------------------------------------------
s = new_slide(dark=True, notes="Introduce the project: an AI system that finds the fastest "
              "ambulance route by combining search algorithms with machine learning.")
circle = rect(s, 0.8, 1.2, 1.0, 1.0, RED, shape=MSO_SHAPE.OVAL)
text(s, 0.8, 1.2, 1.0, 1.0, "+", size=48, bold=True, colour=WHITE, align=PP_ALIGN.CENTER,
     anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.8, 2.5, 11.5, 1.2, "Smart Ambulance Route Planner", size=48, bold=True,
     font=HEAD, colour=WHITE)
text(s, 0.8, 3.7, 11.5, 0.8, "Finding the fastest route to hospital with search algorithms "
     "and machine learning", size=22, colour=ICE, italic=True)
text(s, 0.8, 5.2, 11.5, 1.2, ["Mini Project  |  Essentials of Artificial Intelligence",
                              "Presented by: Padmashree  |  Roll No: 20241CIT0120",
                              "Presidency University, Bengaluru"],
     size=16, colour=ICE)

# 2. Problem -----------------------------------------------------------
s = new_slide("The shortest road is not always the fastest",
              notes="In emergencies every minute matters. Drivers usually take the shortest or "
              "most familiar route, but traffic changes with time of day and weather.")
text(s, 0.6, 1.6, 6.2, 4.8, [
    ("In a heart attack, stroke or accident, every minute of delay lowers the chance of survival.",
     {}),
    ("Ambulance drivers usually take the shortest or most familiar route.", {}),
    ("But traffic changes with the hour, the day and the weather, so the shortest route can be the slowest.", {}),
    ("Problem statement", {"bold": True, "colour": RED, "bullet": False, "size": 18}),
    ("Design an AI system that finds the fastest route from an accident site to a hospital, "
     "using predicted traffic.", {"bullet": False}),
], size=17, bullets=True, space_after=12)
rect(s, 7.3, 1.6, 5.4, 4.8, ICE)
stat(s, 7.7, 1.9, 2.4, "16", "locations on the city map")
stat(s, 10.2, 1.9, 2.4, "25", "roads (highway, main, street)")
stat(s, 7.7, 4.0, 2.4, "5", "search algorithms compared")
stat(s, 10.2, 4.0, 2.4, "4", "ML models trained")

# 3. Objectives mapped to COs -------------------------------------------
s = new_slide("Objectives mapped to course outcomes",
              notes="Each part of the project covers one course outcome from the course plan.")
cos = [("CO1", "AI fundamentals", "What AI is and how it evolved, from the Turing Test to ChatGPT"),
       ("CO2", "Search strategies", "Model routing as a search problem; compare BFS, DFS, UCS, Greedy, A*"),
       ("CO3", "Data & metrics", "Clean simulated and real traffic data; train ML models; evaluate with accuracy, F1"),
       ("CO4", "Fairness & impact", "Bias audit across city zones; fairness metrics; ethics"),
       ("CO5", "Case studies", "Google Maps, 108 ambulance service, smart traffic signals")]
cw, gap = 2.3, 0.15
for i, (co, head, body) in enumerate(cos):
    x = 0.6 + i * (cw + gap)
    rect(s, x, 1.7, cw, 4.6, ICE)
    c = rect(s, x + 0.25, 1.95, 0.9, 0.9, RED if i in (1, 2, 3) else NAVY, shape=MSO_SHAPE.OVAL)
    text(s, x + 0.25, 1.95, 0.9, 0.9, co, size=15, bold=True, colour=WHITE,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.2, 3.05, cw - 0.4, 0.9, head, size=18, bold=True, font=HEAD)
    text(s, x + 0.2, 4.0, cw - 0.4, 2.2, body, size=14, colour=GREY)
text(s, 0.6, 6.45, 12, 0.4, "Red = parts implemented in code; navy = covered in the report and discussion",
     size=12, colour=GREY, italic=True)

# 4. Evolution timeline -------------------------------------------------
s = new_slide("How AI evolved (CO1)",
              notes="AI started with search and rules, and moved to learning from data. "
              "This project uses both: A* search from 1968 and machine learning.")
events = [("1950", "Turing Test"), ("1956", "Dartmouth: term \"AI\" coined"),
          ("1968", "A* search published"), ("1980s", "Expert systems"),
          ("1997", "Deep Blue beats Kasparov"), ("2012", "Deep learning (AlexNet)"),
          ("2016", "AlphaGo beats Lee Sedol"), ("2022", "ChatGPT")]
line = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0.9), Inches(3.6), Inches(12.4), Inches(3.6))
line.line.color.rgb = NAVY
line.line.width = Pt(3)
step = 11.5 / (len(events) - 1)
for i, (yr, ev) in enumerate(events):
    cx = 0.9 + i * step
    hl = yr == "1968"
    rect(s, cx - 0.22, 3.38, 0.44, 0.44, RED if hl else NAVY, shape=MSO_SHAPE.OVAL)
    top = i % 2 == 0
    text(s, cx - 0.8, 2.2 if top else 4.0, 1.6, 0.5, yr, size=22, bold=True, font=HEAD,
         colour=RED if hl else NAVY, align=PP_ALIGN.CENTER)
    text(s, cx - 0.8, 2.7 if top else 4.5, 1.6, 0.8, ev, size=14, colour=GREY,
         align=PP_ALIGN.CENTER)
text(s, 0.6, 5.9, 12, 0.8, "Early AI = search and rules.  Modern AI = learning from data.  "
     "This project combines both.", size=18, italic=True, colour=NAVY, align=PP_ALIGN.CENTER)

# 5. System architecture ------------------------------------------------
s = new_slide("How the system works",
              notes="Walk through the pipeline: data is collected and cleaned, the ML model predicts "
              "traffic, predictions become travel times, and A* finds the fastest route.")
steps = [("1", "Collect data", "2,540 traffic sensor records"),
         ("2", "Pre-process", "Clean, fill, encode, scale"),
         ("3", "Train ML model", "Predict Low / Medium / High"),
         ("4", "Travel times", "Length / (speed x slowdown)"),
         ("5", "A* search", "Fastest route to hospital")]
bw, bgap = 2.15, 0.36
for i, (n, head, body) in enumerate(steps):
    x = 0.6 + i * (bw + bgap)
    rect(s, x, 2.2, bw, 2.6, NAVY if i < 3 else RED)
    text(s, x + 0.2, 2.35, bw - 0.4, 0.6, n, size=28, bold=True, font=HEAD, colour=WHITE)
    text(s, x + 0.2, 3.0, bw - 0.4, 0.6, head, size=18, bold=True, colour=WHITE)
    text(s, x + 0.2, 3.6, bw - 0.4, 1.1, body, size=14, colour=ICE)
    if i < len(steps) - 1:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + bw + 0.05), Inches(3.35),
                               Inches(0.26), Inches(0.3))
        a.fill.solid(); a.fill.fore_color.rgb = GREY; a.line.fill.background()
text(s, 0.6, 5.3, 6, 0.5, "Machine learning (CO3)", size=16, bold=True, colour=NAVY)
text(s, 0.6, 5.75, 6, 0.8, "Steps 1–3: learn traffic patterns from data", size=14, colour=GREY)
text(s, 7.0, 5.3, 6, 0.5, "Search (CO2)", size=16, bold=True, colour=RED)
text(s, 7.0, 5.75, 5.7, 0.8, "Steps 4–5: turn predictions into costs and search for the best route",
     size=14, colour=GREY)

# 6. Problem formulation ------------------------------------------------
s = new_slide("Routing as a search problem (CO2)",
              notes="Define the search problem formally. The heuristic is admissible because roads "
              "are never shorter than the straight line, so A* is guaranteed optimal.")
rows = [("State space", "16 locations in the city"),
        ("Initial state", "Accident Site"),
        ("Goal test", "Current location = City Hospital"),
        ("Actions", "Drive along a road to a neighbour"),
        ("Path cost", "Road length (km) or travel time (min)"),
        ("Heuristic h(n)", "Straight-line distance to the hospital")]
tbl = s.shapes.add_table(len(rows) + 1, 2, Inches(0.6), Inches(1.6), Inches(6.6), Inches(4.6)).table
tbl.columns[0].width = Inches(2.2); tbl.columns[1].width = Inches(4.4)
for r, (a, b) in enumerate([("Component", "In this project")] + rows):
    for c, val in enumerate((a, b)):
        cell = tbl.cell(r, c)
        cell.text = val
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY if r == 0 else (ICE if r % 2 else WHITE)
        p = cell.text_frame.paragraphs[0]
        p.runs[0].font.size = Pt(15)
        p.runs[0].font.name = BODY
        p.runs[0].font.bold = r == 0 or c == 0
        p.runs[0].font.color.rgb = WHITE if r == 0 else NAVY
image(s, g("01_city_map.png"), 7.5, 1.4, 5.3, 5.4)

# 7. Search routes ------------------------------------------------------
s = new_slide("A* finds the shortest route with less effort",
              notes="BFS and Greedy return an 18.82 km route. UCS and A* both find the optimal 16.13 km "
              "route, but A* expands only 14 nodes. DFS was optimal here by luck.")
image(s, g("02_search_routes.png"), 0.4, 1.35, 8.4, 5.55)
rect(s, 9.0, 1.5, 3.8, 5.2, ICE)
stat(s, 9.3, 1.7, 3.3, "16.13 km", "optimal route (A*, UCS)", colour=GREEN)
stat(s, 9.3, 3.3, 3.3, "18.82 km", "BFS and Greedy routes", colour=RED)
text(s, 9.3, 4.9, 3.3, 1.7, ["A*: f(n) = g(n) + h(n)",
                             "Optimal because h(n) never overestimates"],
     size=14, colour=NAVY, bullets=True)

# 8. Search comparison --------------------------------------------------
s = new_slide("Comparing the five search strategies",
              notes="Informed searches use the heuristic to explore fewer nodes. Only UCS and A* "
              "guarantee the best route; A* does it with less work.")
image(s, g("03_search_comparison.png"), 0.5, 1.4, 12.3, 3.7)
cards = [("BFS", "Fewest stops, not fewest km", RED),
         ("DFS", "Optimal here by chance; unreliable", GREY),
         ("Uniform Cost", "Optimal but explores 16 nodes", NAVY),
         ("Greedy", "Fastest search (6 nodes), wrong route", RED),
         ("A*", "Optimal with 14 nodes: best balance", GREEN)]
cw = 2.3
for i, (h_, b_, c_) in enumerate(cards):
    x = 0.6 + i * (cw + 0.15)
    rect(s, x, 5.3, cw, 1.5, ICE)
    text(s, x + 0.15, 5.38, cw - 0.3, 0.45, h_, size=16, bold=True, colour=c_)
    text(s, x + 0.15, 5.83, cw - 0.3, 0.9, b_, size=13, colour=NAVY)

# 9. Data cleaning ------------------------------------------------------
s = new_slide("Cleaning messy real-world data (CO3)",
              notes="The raw data had duplicates, inconsistent labels, sensor errors and missing values, "
              "just like real sensor data. Each problem was fixed with a standard technique.")
image(s, g("04_data_cleaning.png"), 0.4, 1.35, 12.5, 3.3)
steps = [("62", "duplicates removed"), ("58", "labels fixed (\"RAIN \" → \"Rain\")"),
         ("15", "sensor errors (IQR rule)"), ("234", "missing values filled"),
         ("2,478", "clean records ready")]
for i, (n_, l_) in enumerate(steps):
    x = 0.6 + i * 2.45
    text(s, x, 4.9, 2.3, 0.8, n_, size=36, bold=True, font=HEAD, colour=GREEN if i == 4 else RED)
    text(s, x, 5.7, 2.3, 0.9, l_, size=14, colour=GREY)
text(s, 0.6, 6.45, 12, 0.45, "Then: one-hot encoding, standard scaling, 75% / 25% train-test split",
     size=14, italic=True, colour=NAVY)

# 10. Data exploration --------------------------------------------------
s = new_slide("What the data shows",
              notes="Traffic peaks at 9 AM and 6 PM. Rain and fog raise the share of high congestion.")
image(s, g("05_data_exploration.png"), 0.4, 1.4, 8.9, 4.5)
text(s, 9.6, 1.7, 3.2, 4.8, [("Rush-hour peaks", {"bold": True, "bullet": False, "size": 17}),
                             ("9 AM and 6 PM on every road type", {}),
                             ("Highways busiest", {"bold": True, "bullet": False, "size": 17}),
                             ("Most vehicles per hour", {}),
                             ("Weather matters", {"bold": True, "bullet": False, "size": 17}),
                             ("Rain and fog raise High congestion", {})],
     size=15, colour=NAVY, bullets=True, space_after=8)

# 11. Model results -----------------------------------------------------
s = new_slide("Logistic Regression predicts traffic best",
              notes="Four models were compared on 620 unseen test records. Logistic Regression scored "
              "highest on every metric: 92.1% accuracy, macro F1 0.887.")
image(s, g("06_model_comparison.png"), 0.4, 1.4, 8.6, 4.4)
rect(s, 9.3, 1.5, 3.5, 5.2, NAVY)
stat(s, 9.6, 1.8, 3.0, "92.1%", "accuracy on 620 test records", colour=WHITE, dark=True)
stat(s, 9.6, 3.5, 3.0, "0.887", "macro F1-score", colour=WHITE, dark=True)
text(s, 9.6, 5.1, 3.0, 1.4, "Lesson: the most complex model is not always the best",
     size=14, italic=True, colour=ICE)
text(s, 0.6, 6.0, 8.4, 0.8, "Metrics: Accuracy, Precision, Recall and F1-score "
     "(macro average, so the small High class counts equally)", size=13, colour=GREY)

# 12. Confusion matrix + features ----------------------------------------
s = new_slide("Where the model is right and wrong",
              notes="The model never confuses Low with High. High congestion is the hardest class at "
              "77% recall because it has the fewest examples. Vehicle count is the strongest feature.")
image(s, g("07_confusion_matrix.png"), 0.5, 1.4, 4.6, 4.6)
image(s, g("08_feature_importance.png"), 5.4, 1.4, 7.4, 4.6)
text(s, 0.6, 6.15, 4.6, 0.8, "571 of 620 correct; never confuses Low with High",
     size=14, colour=NAVY, bold=True)
text(s, 5.6, 6.15, 7.2, 0.8, "Vehicle count matters most (0.63), then rush hour and hour",
     size=14, colour=NAVY, bold=True)

# Real-data model (trained in Train_Traffic_Model_Colab.ipynb) -----------
MODELS = "models"
if os.path.exists(os.path.join(MODELS, "fig2_exploration.png")):
    s = new_slide("Training on real traffic data",
                  notes="To check the method outside simulation, I trained a model on a real public dataset: "
                        "48,204 hourly traffic counts from a US highway. The real data had its own errors: "
                        "duplicate hours, impossible temperatures and an impossible rainfall reading.")
    rect(s, 0.6, 1.5, 4.2, 5.2, ICE)
    text(s, 0.9, 1.65, 3.7, 0.5, "The dataset", size=18, bold=True, font=HEAD, colour=RED)
    text(s, 0.9, 2.2, 3.7, 1.6, ["UCI Metro Interstate Traffic Volume",
                                 "48,204 hourly counts, 2012–2018",
                                 "Hour, day, holiday, weather"], size=14, bullets=True)
    text(s, 0.9, 3.85, 3.7, 0.5, "Errors fixed", size=18, bold=True, font=HEAD, colour=RED)
    text(s, 0.9, 4.4, 3.7, 2.2, ["7,629 duplicate hours",
                                 "10 temperatures of 0 Kelvin",
                                 "1 rainfall of 9,831 mm",
                                 "Holidays spread to whole day",
                                 "11 weather types → 5"], size=14, bullets=True)
    image(s, os.path.join(MODELS, "fig2_exploration.png"), 5.0, 1.5, 7.8, 4.4)
    text(s, 5.1, 6.05, 7.6, 0.7, "40,564 clean records. Low < 2,275, Medium 2,275–4,597, High ≥ 4,598 "
         "vehicles per hour", size=14, italic=True, colour=GREY)

    s = new_slide("Random Forest: 88.8% on real data",
                  notes="On real data the best model changed. Logistic Regression dropped to 67.8% because real "
                        "traffic has two daily peaks, which a linear model cannot follow. The Random Forest "
                        "reached 88.8%. The hour of day matters most; weather hardly matters on this highway.")
    image(s, os.path.join(MODELS, "fig3_evaluation.png"), 0.4, 1.4, 8.8, 4.6)
    rect(s, 9.4, 1.5, 3.4, 5.2, NAVY)
    stat(s, 9.7, 1.7, 3.0, "88.8%", "Random Forest accuracy on 10,141 real test records", colour=WHITE, dark=True)
    stat(s, 9.7, 3.5, 3.0, "67.8%", "Logistic Regression: best on simulated data, last on real", colour=ORANGE, dark=True)
    text(s, 9.7, 5.3, 3.0, 1.3, "Hour of day carries ~78% of the importance", size=14, italic=True, colour=ICE)
    text(s, 0.6, 6.15, 8.6, 0.7, "Only 27 of 10,141 test records were confused between Low and High",
         size=14, bold=True, colour=NAVY)

    if os.path.exists(g("16_real_model_by_hour.png")):
        s = new_slide("My model now drives the route planner",
                      notes="The trained model is saved and loaded by real_model.py. It is the default model in "
                            "the live demo. It predicts one level for the city; each road gets a share by type.")
        image(s, g("16_real_model_by_hour.png"), 0.4, 1.4, 8.6, 3.7)
        rect(s, 9.2, 1.5, 3.6, 5.2, ICE)
        text(s, 9.5, 1.65, 3.1, 0.5, "How it is used", size=18, bold=True, font=HEAD, colour=RED)
        text(s, 9.5, 2.2, 3.1, 4.3, ["Saved model loaded by real_model.py",
                                     "Default model in the live demo",
                                     "City score split by road type: highway 1.0, main 0.8, street 0.6",
                                     "Road factors are an assumption"], size=14, bullets=True, space_after=10)
        text(s, 0.6, 5.3, 8.4, 1.4, "Weekdays: High from 6 AM to 6 PM. Sunday: mostly Low. Rain changes "
             "little on this highway.", size=15, colour=NAVY)

# 13. Traffic-aware routes ----------------------------------------------
s = new_slide("ML + A*: the route adapts to traffic",
              notes="The ML model predicts traffic on all 25 roads. A* then searches on travel time. "
              "At night it uses highways; at rainy rush hour it switches to quieter streets.")
image(s, g("09_traffic_aware_routes.png"), 0.4, 1.4, 12.5, 4.6)
text(s, 0.6, 6.15, 12, 0.7, "Green = Low, orange = Medium, red = High predicted traffic.  "
     "Grey band = AI route, dashed = shortest-distance route.", size=14, colour=GREY)

# 14. Time saved --------------------------------------------------------
s = new_slide("16.6 minutes saved in rainy rush hour",
              notes="Compared with simply taking the shortest road, the AI route saves 7.3 minutes at "
              "night and 16.6 minutes in rainy rush hour. In emergencies this can save lives.")
image(s, g("10_time_saved.png"), 0.4, 1.5, 7.6, 4.5)
stat(s, 8.5, 1.6, 4.2, "7.3 min", "saved at 3 AM (27% faster)", colour=GREEN)
stat(s, 8.5, 3.2, 4.2, "1.3 min", "saved at 1 PM (5% faster)", colour=NAVY)
stat(s, 8.5, 4.8, 4.2, "16.6 min", "saved at 6 PM in rain (18% faster)", colour=RED)
text(s, 0.6, 6.15, 7.4, 0.7, "Times use the model's own traffic predictions. The fairness audit (next slides) "
     "tests whether those predictions hold in every zone.", size=13, italic=True, colour=GREY)

ORANGE = RGBColor(0xE6, 0x7E, 0x22)
BLUE = RGBColor(0x29, 0x80, 0xB9)

# 15. Fairness: where bias comes from -----------------------------------
s = new_slide("Is the AI fair to every part of the city?",
              notes="Week 15 topic: bias in AI. Richer areas get more sensors. Zone B is an older area "
                    "with few, old sensors that undercount vehicles. 94% of training data comes from Zone A, "
                    "just as Amazon's hiring tool learned mostly from men's CVs.")
image(s, g("11_sensor_coverage.png"), 0.4, 1.4, 8.4, 4.6)
rect(s, 9.0, 1.5, 3.8, 5.2, ICE)
text(s, 9.3, 1.7, 3.3, 0.5, "Zone A (east)", size=18, bold=True, font=HEAD, colour=BLUE)
text(s, 9.3, 2.2, 3.3, 1.0, ["Many new sensors", "2,478 records (94%)"], size=14, bullets=True)
text(s, 9.3, 3.4, 3.3, 0.5, "Zone B (west)", size=18, bold=True, font=HEAD, colour=ORANGE)
text(s, 9.3, 3.9, 3.3, 1.6, ["Few, old sensors", "150 records (6%)", "Sensors miss ~35% of vehicles",
                             "Narrower roads"], size=14, bullets=True)
text(s, 0.6, 6.15, 8.2, 0.7, "Source of bias: unbalanced, mis-measured data (like the Amazon hiring tool)",
     size=14, italic=True, colour=GREY)

# 16. Bias detected ------------------------------------------------------
s = new_slide("The original model fails the poorer zone",
              notes="Tested on 600 records per zone. In Zone B accuracy drops to 50.5% and only 9.6% of "
                    "real traffic jams are caught: 142 of 157 jams were predicted as Low or Medium.")
image(s, g("12_bias_by_zone.png"), 0.4, 1.4, 12.5, 3.85)
stat(s, 0.8, 5.25, 3.0, "88%", "jams caught in Zone A", colour=BLUE)
stat(s, 4.0, 5.25, 3.0, "10%", "jams caught in Zone B", colour=ORANGE)
text(s, 7.3, 5.4, 5.4, 1.3, "142 of 157 real Zone B jams were predicted as Low or Medium: "
     "dangerously optimistic for an ambulance", size=15, colour=NAVY, bold=True)

# 17. Fairness metrics + mitigation --------------------------------------
s = new_slide("Measuring and fixing the bias",
              notes="Demographic parity: equal rate of High predictions. Equalized odds: equal jams caught "
                    "and equal false alarms. Adding Zone B data plus a zone feature fixed most of the bias; "
                    "re-weighting made accuracy exactly equal. Demographic parity got worse because Zone B "
                    "really has more jams, so equalized odds is the right goal here, as in the COMPAS debate.")
image(s, g("13_fairness_metrics.png"), 0.4, 1.35, 12.5, 4.1)
cards = [("Demographic parity", "Both zones get \"High\" predictions at the same rate", NAVY),
         ("Equalized odds", "Both zones get jams caught and false alarms at the same rate", NAVY),
         ("Fix: data + re-weighting", "Equalized odds gap 0.78 → 0.02; overall accuracy 72% → 93%", GREEN),
         ("Definitions conflict", "Zone B truly has more jams, so equal rates would hide them", RED)]
cw = 2.95
for i, (h_, b_, c_) in enumerate(cards):
    x = 0.6 + i * (cw + 0.13)
    rect(s, x, 5.5, cw, 1.4, ICE)
    text(s, x + 0.15, 5.55, cw - 0.3, 0.45, h_, size=15, bold=True, colour=c_)
    text(s, x + 0.15, 5.98, cw - 0.3, 0.9, b_, size=13, colour=NAVY)

# 18. Real harm ------------------------------------------------------------
s = new_slide("Bias has a real cost: 30.5 minutes",
              notes="At 6 PM in rain the biased model thinks Zone B streets are clear and sends the ambulance "
                    "into a jam: promised 65.9 minutes, actually 107.7. The fair model's estimate was exact "
                    "and its route was 30.5 minutes faster. Patients in poorer areas would suffer most.")
image(s, g("14_bias_route_harm.png"), 0.4, 1.4, 8.8, 5.0)
rect(s, 9.4, 1.5, 3.4, 5.2, NAVY)
stat(s, 9.7, 1.7, 3.0, "107.7 min", "biased route (promised 65.9)", colour=ORANGE, dark=True)
stat(s, 9.7, 3.3, 3.0, "77.2 min", "fair route (estimate exact)", colour=WHITE, dark=True)
text(s, 9.7, 5.0, 3.0, 1.5, "Unfair AI in healthcare means slower help for poorer areas",
     size=14, italic=True, colour=ICE)

# 19. Bias case studies + regulation -------------------------------------
s = new_slide("Bias in real AI systems",
              notes="Four well-known cases from the Week 15 lessons, and how medical AI is regulated: "
                    "FDA in the USA, CE marking and the EU AI Act in Europe, CDSCO in India.")
cases = [("Amazon hiring tool", "Down-ranked CVs with \"women's\"; trained mostly on men's CVs"),
         ("COMPAS", "Black non-reoffenders wrongly flagged high-risk nearly 2x as often (45% vs 23%)"),
         ("Hospital risk algorithm", "Used past spending as a proxy for need, under-rating Black patients"),
         ("Gender Shades", "Face analysis errors up to 34.7% for darker-skinned women vs 0.8% for lighter-skinned men")]
cw = 2.95
for i, (h_, b_) in enumerate(cases):
    x = 0.6 + i * (cw + 0.13)
    rect(s, x, 1.6, cw, 3.3, ICE)
    rect(s, x + 0.2, 1.8, 0.6, 0.6, RED, shape=MSO_SHAPE.OVAL)
    text(s, x + 0.2, 1.8, 0.6, 0.6, str(i + 1), size=16, bold=True, colour=WHITE,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.2, 2.55, cw - 0.4, 0.5, h_, size=16, bold=True, font=HEAD)
    text(s, x + 0.2, 3.1, cw - 0.4, 1.7, b_, size=13, colour=NAVY)
rect(s, 0.6, 5.15, 12.15, 1.6, NAVY)
text(s, 0.9, 5.25, 11.6, 0.5, "Regulating AI in healthcare", size=17, bold=True, font=HEAD, colour=WHITE)
text(s, 0.9, 5.75, 11.6, 0.9, "USA: FDA reviews AI as a medical device   |   Europe: CE marking + EU AI Act "
     "(\"high-risk\")   |   India: CDSCO, Medical Devices Rules 2017", size=14, colour=ICE)

# 15. Ethics ------------------------------------------------------------
s = new_slide("Social, ethical and economic impact (CO4)",
              notes="AI routing saves lives and money, but must be fair across areas, protect privacy, "
              "be explainable, and keep humans accountable.")
items = [("Bias", "Fewer sensors in poor areas means worse predictions there"),
         ("Privacy", "GPS data reveals where people live; anonymise it"),
         ("Accountability", "Who is responsible for a bad route? Keep a human in control"),
         ("Transparency", "Explain the choice: \"Avoiding High traffic on highway\"")]
for i, (h_, b_) in enumerate(items):
    x = 0.6 + (i % 2) * 3.65
    y = 1.6 + (i // 2) * 2.55
    rect(s, x, y, 3.45, 2.35, ICE)
    text(s, x + 0.25, y + 0.2, 3.0, 0.5, h_, size=18, bold=True, font=HEAD, colour=RED)
    text(s, x + 0.25, y + 0.8, 3.0, 1.4, b_, size=14, colour=NAVY)
rect(s, 8.2, 1.6, 4.55, 4.9, NAVY)
text(s, 8.5, 1.8, 4.0, 0.6, "Economic and social", size=20, bold=True, font=HEAD, colour=WHITE)
text(s, 8.5, 2.5, 4.0, 3.9, ["Faster response saves lives",
                             "Less fuel; more calls per ambulance",
                             "Jobs change: dispatchers supervise AI",
                             "New jobs in data and sensors",
                             "High setup cost for small cities"],
     size=15, colour=ICE, bullets=True, space_after=10)

# 16. Case studies ------------------------------------------------------
s = new_slide("Real-world case studies (CO5)",
              notes="Real systems use the same ideas at much larger scale. Google Maps uses graph neural "
              "networks for traffic; India's 108 service uses GPS dispatch; green corridors clear signals.")
cases = [("Google Maps", "Graph Neural Networks predict traffic on the road graph; reported up to 50% better "
          "arrival-time accuracy (2020)", "Same idea, worldwide scale"),
         ("108 Ambulance (India)", "GPS-tracked ambulances and a control room that sends the nearest vehicle",
          "AI routing could cut response times further"),
         ("Smart signals & green corridors", "Signals turn green as an ambulance approaches; adaptive timing from "
          "vehicle counts", "Would lower slowdown on the AI route")]
for i, (h_, b_, l_) in enumerate(cases):
    x = 0.6 + i * 4.1
    rect(s, x, 1.6, 3.9, 4.9, ICE)
    c = rect(s, x + 0.3, 1.85, 0.7, 0.7, RED, shape=MSO_SHAPE.OVAL)
    text(s, x + 0.3, 1.85, 0.7, 0.7, str(i + 1), size=20, bold=True, colour=WHITE,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.3, 2.75, 3.3, 0.8, h_, size=19, bold=True, font=HEAD)
    text(s, x + 0.3, 3.55, 3.3, 1.9, b_, size=14, colour=NAVY)
    text(s, x + 0.3, 5.5, 3.3, 0.9, "Link: " + l_, size=13, italic=True, colour=GREY)

# Live demo ---------------------------------------------------------------
if os.path.exists(g("15_live_demo.png")):
    s = new_slide("Live demo: ask the AI in plain English",
                  notes="Switch to the browser and run the demo live. Type: fastest route at 6 pm Friday in rain. "
                        "Then: now use the biased model. Then: try BFS. The typed request is understood by keyword "
                        "matching; the AI parts are the traffic prediction model and the search algorithms.")
    image(s, g("15_live_demo.png"), 0.5, 1.45, 8.3, 4.9)
    rect(s, 9.0, 1.5, 3.8, 5.2, ICE)
    text(s, 9.3, 1.65, 3.3, 0.5, "Try these", size=18, bold=True, font=HEAD, colour=RED)
    text(s, 9.3, 2.2, 3.3, 2.6, ["\"Fastest route at 6 pm Friday in rain\"",
                                 "\"Now use the biased model\"",
                                 "\"Try BFS\""], size=14, italic=True, space_after=10)
    text(s, 9.3, 4.2, 3.3, 0.5, "What you see", size=18, bold=True, font=HEAD, colour=RED)
    text(s, 9.3, 4.75, 3.3, 1.9, ["Search animated step by step",
                                  "AI explains its route in words",
                                  "Reality check flags bias"], size=14, bullets=True)
    text(s, 0.6, 6.4, 8.2, 0.5, "Runs offline in the browser: double-click Run_Live_Demo.bat",
         size=13, italic=True, colour=GREY)

# 17. Conclusion --------------------------------------------------------
s = new_slide("Conclusion and future scope", dark=True,
              notes="Summarise results and limitations, then suggest future work.")
text(s, 0.6, 1.6, 6.0, 0.5, "What we achieved", size=20, bold=True, font=HEAD, colour=RED)
text(s, 0.6, 2.2, 6.0, 4.3, ["A* found the optimal 16.13 km route with less search than UCS",
                             "Cleaned 2,540 messy records into 2,478 usable ones",
                             "Trained a Random Forest on 40,564 real records: 88.8%",
                             "Saved up to 16.6 minutes by combining ML with A*",
                             "Fairness audit: jams caught in the poorer zone rose from 10% to 91%",
                             "Built a live demo that explains its decisions"],
     size=16, colour=WHITE, bullets=True, space_after=12)
text(s, 7.0, 1.6, 5.8, 0.5, "Limitations and next steps", size=20, bold=True, font=HEAD, colour=RED)
text(s, 7.0, 2.2, 5.8, 4.3, ["Real data is from one US highway: use Indian city data",
                             "Small map: load real city maps (OpenStreetMap)",
                             "Re-plan the route live during the trip",
                             "Choose the best hospital, not just the route"],
     size=16, colour=ICE, bullets=True, space_after=12)

# 18. Thank you ---------------------------------------------------------
s = new_slide(dark=True, notes="Invite questions.")
text(s, 0.6, 2.5, 12.1, 1.3, "Thank you", size=60, bold=True, font=HEAD, colour=WHITE,
     align=PP_ALIGN.CENTER)
text(s, 0.6, 3.9, 12.1, 0.8, "Questions?", size=28, italic=True, colour=ICE, align=PP_ALIGN.CENTER)

prs.save("Smart_Ambulance_AI.pptx")
print("Saved Smart_Ambulance_AI.pptx with", len(prs.slides), "slides")
