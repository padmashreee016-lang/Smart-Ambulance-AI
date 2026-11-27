"""
Loads the traffic model trained on REAL data (UCI Metro Interstate Traffic Volume)
by Train_Traffic_Model_Colab.ipynb, and makes predictions for the route planner.

The model files must be in the "models" folder next to this file:
    models/traffic_model.joblib
    models/model_info.json
"""

import json
import os

import joblib
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "models", "traffic_model.joblib")
INFO_PATH = os.path.join(HERE, "models", "model_info.json")

DAY_NUMBER = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}
WEATHER_GROUP = {"Clear": "Clear", "Clouds": "Clouds", "Rain": "Rain", "Fog": "Fog", "Snow": "Snow"}

_model, _info = None, None


def available():
    """True if the trained model files are in the models folder."""
    return os.path.exists(MODEL_PATH) and os.path.exists(INFO_PATH)


def _load():
    global _model, _info
    if _model is None:
        if not available():
            raise FileNotFoundError(
                "Trained model not found. Run Train_Traffic_Model_Colab.ipynb and put "
                "traffic_model.joblib and model_info.json in the 'models' folder.")
        _model = joblib.load(MODEL_PATH)
        with open(INFO_PATH) as f:
            _info = json.load(f)
    return _model, _info


def info():
    return _load()[1]


def model_accuracy():
    return info()["test_accuracy"]


def predict_city_traffic(hour, day, weather, is_holiday=0):
    """Predicted congestion for the given time and weather.

    hour: 0-23, day: "Mon".."Sun", weather: "Clear", "Rain", "Fog", "Clouds" or "Snow".
    Returns (level, probabilities) e.g. ("High", {"High": 0.85, "Low": 0.0, "Medium": 0.15}).
    """
    model, meta = _load()
    day_num = DAY_NUMBER[day]
    row = pd.DataFrame([{
        "hour": int(hour),
        "day_of_week": day_num,
        "is_weekend": int(day_num >= 5),
        "is_rush_hour": int(int(hour) in meta["rush_hours"]),
        "is_holiday": int(is_holiday),
        "weather_group": WEATHER_GROUP.get(weather, "Clear"),
    }])[meta["features"]]
    probs = {str(c): float(p) for c, p in zip(model.classes_, model.predict_proba(row)[0])}
    return str(model.predict(row)[0]), probs


def city_score(probs):
    """0 = certainly Low, 0.5 = certainly Medium, 1 = certainly High."""
    return 0.5 * probs.get("Medium", 0) + 1.0 * probs.get("High", 0)


if __name__ == "__main__":
    print(f"Model: {info()['model_name']} | test accuracy {model_accuracy():.1%}")
    for label, h, d, w in [("3 AM Tuesday, clear", 3, "Tue", "Clear"),
                           ("1 PM Wednesday, clear", 13, "Wed", "Clear"),
                           ("6 PM Friday, rain", 18, "Fri", "Rain")]:
        level, probs = predict_city_traffic(h, d, w)
        print(f"{label:24s} -> {level:6s} " + ", ".join(f"{k} {v:.2f}" for k, v in probs.items()))
