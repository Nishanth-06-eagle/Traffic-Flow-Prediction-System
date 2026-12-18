# Traffic Flow Prediction System Using Machine Learning

A polished Flask-based web application (not Streamlit) demonstrating traffic-flow regression, congestion classification and Markov-chain state-transition prediction.

## Features
- Dashboard with dataset indicators and ML pipeline overview
- Linear Regression: estimate traffic flow (vehicles/hour)
- SVM (RBF): classify congestion as Low, Medium or High
- Markov Chain: estimate next congestion state from observed consecutive labels
- Interactive scenario prediction form and JSON API (`POST /api/predict`)
- Plotly analytics: hourly flow, congestion distribution, weather and road-type comparisons
- Model evaluation: MAE, RMSE, R², accuracy, weighted precision/recall/F1 and confusion matrix data
- CSV dataset preview and upload with automatic model retraining
- Responsive dark dashboard interface

## Run on Windows (PowerShell)
1. Install Python 3.10 or newer.
2. Extract this ZIP.
3. Open PowerShell in the extracted `Traffic-Flow-Prediction-Flask` folder (the folder containing `app.py` and `requirements.txt`).
4. Create and activate a virtual environment:
   ```powershell
   py -m venv venv
   .\\venv\\Scripts\\Activate.ps1
   ```
   If activation is blocked:
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\\venv\\Scripts\\Activate.ps1
   ```
5. Install packages:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. Start the website:
   ```powershell
   python app.py
   ```
7. Open **http://127.0.0.1:5000** in your browser. Keep the terminal open while using the site. Press Ctrl+C to stop.

## Dataset and scientific honesty
The included `data/traffic_history.csv` is a reproducible synthetic demonstration dataset, generated with traffic-like patterns and noise. It is not collected from real roads, sensors, CCTV or government records. Model scores shown by the app are computed from an 80/20 held-out split of this data. They are useful for demonstrating the pipeline and evaluation process, but must not be claimed as real-world performance.

For a research-grade result, replace it with a real, documented traffic dataset and test on a chronological holdout from a different time period or location. Do not randomly split time-series observations for a final deployment claim.

## CSV schema
Required columns:
- `vehicle_count` (numeric)
- `avg_speed_kmph` (numeric)
- `weather` (category)
- `road_type` (category)
- `time_of_day` (category)
- `traffic_flow_vehicles_per_hour` (numeric target)
- `congestion_level` (`Low`, `Medium`, or `High`)

Optional `timestamp` should be chronological for meaningful Markov transitions. Upload via Dataset Studio.

## Project workflow
Data → validation/imputation → categorical encoding and numerical scaling → 80/20 train/test split → Linear Regression + SVM → evaluation; chronological labels → Markov transition matrix → next-state estimate.

## Limitations / future work
This prototype does not ingest live IoT sensors, CCTV, GPS or traffic signals. Future development can add real-time feeds, temporal deep-learning models, GPS route guidance and validated adaptive signal-control integration.

## GitHub
```powershell
git init
git add .
git commit -m "Build Flask traffic flow prediction system"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```
Do not upload `venv/`, secrets, private credentials or personally identifying data.

## Team
- N Nishanth Reddy
- R Naveen
- M Sushanth
- P Deekshith
