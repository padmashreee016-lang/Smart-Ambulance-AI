# Train your own model and add it to the project

> **Status (20 Nov 2026):** Parts 1 and 2 are already done. The model was trained on the laptop
> (results in `Train_Traffic_Model_Colab_with_results.ipynb`, files in `models/`) and connected to the
> project by Claude (`real_model.py`, the live demo, and Part E of `ambulance_ai.py`). You only need
> Part 1 if you want to re-run the training in Colab yourself, for example for screenshots.

**Topic:** Smart Ambulance Route Planner, now with a traffic model **you train yourself on real data**.

| | Before | After |
|---|---|---|
| Traffic data | Simulated by the code | Real: 48,204 hourly traffic counts (UCI Metro Interstate Traffic Volume, Minneapolis, 2012 to 2018) |
| Who trains the model | The project script | **You**, in Google Colab |
| Model | Logistic Regression, 92.1% on simulated data | Random Forest, about 88.8% on real data |

---

## Part 1: Train the model in Google Colab (about 15 minutes)

### Step 1. Open the notebook in Colab
1. Go to **https://colab.research.google.com** and sign in with your Google account.
2. Click **File > Upload notebook**.
3. Choose **Train_Traffic_Model_Colab.ipynb** from your `AI MINI PRO` folder.

### Step 2. Run it, one cell at a time
Click inside the first code cell and press **Shift + Enter**. Repeat for every cell, top to bottom. Read the text above each cell as you go.

| Notebook step | What happens | Write down for your report |
|---|---|---|
| 1. Collect | Downloads the real dataset from UCI | Number of rows (48,204) |
| 2. Explore | Shows statistics and 3 graphs | Strange values you can see (temperature 0, huge rainfall) |
| 3. Clean | Fixes 5 data problems | The 5 printed counts |
| 4. Features | Creates inputs and the Low/Medium/High label | The vehicle-count boundaries |
| 5. Split | 75% train, 25% test | Train and test sizes |
| 6. Train | Trains and compares 4 models | The results table |
| 7. Evaluate | Confusion matrix and feature importance | Both graphs |
| 8. Try it | Predicts 4 example situations | Whether the answers make sense |
| 9. Save | Downloads `trained_traffic_model.zip` | |

If Step 1 gives an error, follow the instruction in that cell (download the file by hand and upload it).

### Step 3. Put the trained model in your project
1. Find `trained_traffic_model.zip` in your **Downloads** folder.
2. Right-click it > **Extract All**.
3. Inside `AI MINI PRO`, create a new folder named exactly **models**.
4. Copy everything from the extracted folder into `AI MINI PRO\models`.

You should now have `AI MINI PRO\models\traffic_model.joblib` and `AI MINI PRO\models\model_info.json`, plus the graphs and CSV files.

---

## Part 2: Add the model to the project with Antigravity

### Step 4. Open the project
1. Open **Antigravity**.
2. **File > Open Folder** > choose `Desktop\AI MINI PRO`.
3. Open the **Agent** panel (the chat on the side).

### Step 5. Paste the prompts below, one at a time
Wait for each one to finish. Read what the agent changed and **Accept** it before pasting the next prompt. If something goes wrong, use Prompt 6.

---

### Prompt 1: Understand the project (changes nothing)

```
Read ambulance_ai.py, live_demo.py and models/model_info.json in this folder. Do not change any files yet.

Explain back to me in simple words:
1. How live_demo.py predicts traffic for each road (the road_traffic function and the MODEL_NAMES list).
2. What inputs the model in models/traffic_model.joblib expects, according to model_info.json.
3. Which scikit-learn version the model was trained with, and which version is installed here (run: python -c "import sklearn; print(sklearn.__version__)").
```

### Prompt 2: Load the trained model

```
Create a new file real_model.py in this folder. It must:

1. Load models/traffic_model.joblib with joblib, and models/model_info.json, once when first used.
2. Provide a function predict_city_traffic(hour, day, weather) where:
   - hour is 0 to 23
   - day is one of "Mon","Tue","Wed","Thu","Fri","Sat","Sun"; convert it to day_of_week 0 to 6 (Mon = 0)
   - weather is a weather word; map "Clear"->"Clear", "Rain"->"Rain", "Fog"->"Fog", "Clouds"->"Clouds", "Snow"->"Snow"
   - build a one-row pandas DataFrame with exactly the columns listed in model_info["features"]: is_weekend = 1 for Sat/Sun, is_rush_hour = 1 if hour is in model_info["rush_hours"], is_holiday = 0
   - return the predicted level ("Low", "Medium" or "High") and a dict of class probabilities
3. Provide model_accuracy() that returns model_info["test_accuracy"].
4. If the model file is missing, raise a clear error telling the user to run the Colab notebook and put the files in the models folder.

At the bottom, add a test under if __name__ == "__main__": that prints predictions for 3 AM Tuesday Clear, 1 PM Wednesday Clear and 6 PM Friday Rain. Then run python real_model.py and show me the output.
```

### Prompt 3: Use it in the live demo

```
Update live_demo.py so the trained real-data model can be chosen in the demo. Keep everything that already works.

1. Add a third traffic model named "Real data (trained in Colab)" to MODEL_NAMES, and make it the default in DEFAULTS.
2. In road_traffic(), when this model is selected:
   - call real_model.predict_city_traffic(hour, day, weather) once to get the probabilities
   - compute a city score: s = 0 * P(Low) + 0.5 * P(Medium) + 1.0 * P(High)
   - for each road, multiply s by a road factor: highway 1.0, main 0.8, street 0.6
   - road level = "High" if the result is 0.6 or more, "Medium" if 0.3 or more, otherwise "Low"
   - keep the existing "truth" calculation unchanged
3. In plan(), when this model is selected, replace the reality-check note with: "This model was trained by me in Google Colab on 48,204 real traffic records; test accuracy X%." using real_model.model_accuracy(). Use warn_kind "good".
4. In the HTML page: add the new option to the Traffic model dropdown and make it selected by default, and change the accuracy line at the top to show the real model's accuracy.
5. In parse_request(): the words "real", "trained" or "colab" select the new model.
6. Do not change the Original (biased) and Fair (re-weighted) models.

Then run python live_demo.py --selftest "fastest route at 6 pm friday in rain" "use the real model" "shortest route at 3 am tuesday" and show me the output.
```

### Prompt 4: Add the real model to the main project script

```
In ambulance_ai.py, add a new section "PART E: Model trained on real data" after Part D, without changing Parts A to D.

Part E must:
1. Load the model through real_model.py and read models/model_info.json.
2. Print the model name, test accuracy, macro F1-score and the number of training and test rows.
3. Print the predicted congestion level for every hour from 0 to 23 on a Friday with Clear weather and with Rain weather.
4. Save a line graph outputs/16_real_model_by_hour.png showing, for each hour, P(High) for Friday Clear and Friday Rain.
5. Call it from the __main__ block after part_d.

Then run python ambulance_ai.py and confirm all graphs are saved without errors.
```

### Prompt 5: Test everything

```
Run python live_demo.py and open it in the browser. Test these requests in the chat box:
- "fastest route at 6 pm friday in rain"
- "use the real model at 8 am monday in fog"
- "now use the biased model"
- "try bfs"
Check that each one draws a route, shows the explanation, and the browser console has no errors. Report anything that does not work and fix it.
```

### Prompt 6: If you get an error (use whenever needed)

```
I got this error: <paste the full error message here>

Explain in simple words what caused it and fix it. If it is about scikit-learn versions (for example "InconsistentVersionWarning", "No module named sklearn" or "AttributeError" while loading the model), make the installed scikit-learn version match "sklearn_version" in models/model_info.json by running: pip install scikit-learn==<that version>
```

---

## Part 3: Update the report and slides

When the demo works with your model, tell Claude: **"I've added my trained model, update the report and PPT"**, and paste the results table and the 5 cleaning counts from your Colab notebook. Claude can add a "Model trained on real data" section with your graphs.

## Things to know
- **The data is from a US highway**, not an Indian city. Say so in your report and list it as a limitation; finding Indian traffic data is a good "future scope" point.
- **One road's data is used for the whole city.** The dataset measures a single highway, so the project scales it to other road types with fixed factors (Prompt 3). Say this honestly if asked.
- **The fairness section stays simulated.** The real dataset has no information about different city zones.
- **Dataset credit:** "Metro Interstate Traffic Volume", UCI Machine Learning Repository, CC BY 4.0. Cite it in the report.
