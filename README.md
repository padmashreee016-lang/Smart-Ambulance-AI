# Smart Ambulance Route Planner: AI for Faster and Fairer Emergency Response

Mini project for **CSS2264 Essentials of AI**, Department of AI & Robotics, Presidency University, Bengaluru.

**Presented by:** Padmashree (Roll No: 20241CIT0120)

An AI system that predicts traffic and finds the fastest route from an accident site to a hospital. It also checks whether the AI treats every part of the city fairly.

## What it does

| Part | Topic | Result |
|---|---|---|
| A | Search algorithms (BFS, DFS, UCS, Greedy, A*) on a 16-location, 25-road city map | A* finds the shortest route (16.13 km) while exploring fewer locations |
| B | Data preprocessing and machine learning (Logistic Regression, KNN, Decision Tree, Random Forest) | Traffic predicted as Low / Medium / High |
| C | Traffic-aware routing (ML predictions + A*) | Saves 16.6 minutes in rainy rush hour |
| D | Fairness audit (demographic parity, equalized odds) | Jams caught in the under-sensored zone rise from 10% to 91% after re-weighting |
| E | Model trained on real data (UCI Metro Interstate Traffic Volume, 48,204 records) | Random Forest, 88.8% test accuracy |

There is also a **live demo** where you type a request in plain English, such as `fastest route at 6 pm friday in rain`, and the AI predicts traffic, runs the search and explains its decision.

## How to run

Requires Python 3.10 or later.

```
pip install -r requirements.txt
python ambulance_ai.py
```

This runs Parts A to E and saves all graphs to the `outputs` folder.

To start the live demo, double-click `Run_Live_Demo.bat`, or run:

```
python live_demo.py
```

The demo opens in your browser.

## Files

| File | What it is |
|---|---|
| `ambulance_ai.py` | Main project: Parts A to E |
| `live_demo.py` | Browser-based live demo with chat |
| `real_model.py` | Loads the model trained on real data |
| `Train_Traffic_Model_Colab.ipynb` | Notebook that collects, cleans and trains on the real dataset (runs in Google Colab) |
| `Train_Traffic_Model_Colab_with_results.ipynb` | The same notebook with its outputs |
| `make_ppt.py` | Builds the slides |
| `models/` | Trained model, dataset and training graphs |
| `outputs/` | All project graphs and result tables |
| `Smart_Ambulance_AI_Report.docx` | Project report |
| `Smart_Ambulance_AI.pptx` | Presentation |
| `Survey_Paper_AI_Emergency_Vehicle_Routing.docx` | Survey paper |

## Dataset

Hogue, J. (2019). *Metro Interstate Traffic Volume* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B. Licensed under CC BY 4.0.

## Limitations

- The traffic data is from a single US highway (Minneapolis), not an Indian city. It is scaled to other road types with fixed factors.
- The fairness audit (Part D) uses simulated city zones, because the real dataset has no zone information.
