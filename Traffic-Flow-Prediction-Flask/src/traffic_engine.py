from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVC
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.base import clone

REQUIRED_COLUMNS = ["vehicle_count", "avg_speed_kmph", "weather", "road_type", "time_of_day",
                    "traffic_flow_vehicles_per_hour", "congestion_level"]
NUMERIC = ["vehicle_count", "avg_speed_kmph"]
CATEGORICAL = ["weather", "road_type", "time_of_day"]
CLASSES = ["Low", "Medium", "High"]

def generate_demo_data(n=2600, seed=42):
    """Create reproducible demonstration data. It is synthetic, not measured road-sensor data."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n, freq="15min")
    hour = dates.hour.to_numpy()
    tod = np.where((hour >= 6) & (hour < 11), "Morning Peak",
          np.where((hour >= 16) & (hour < 21), "Evening Peak",
          np.where((hour >= 11) & (hour < 16), "Midday", "Night")))
    weather = rng.choice(["Clear", "Cloudy", "Rain", "Fog"], n, p=[.48,.27,.19,.06])
    road = rng.choice(["Highway", "Arterial", "Collector", "Residential"], n, p=[.32,.35,.2,.13])
    road_cap = pd.Series(road).map({"Highway":1.35,"Arterial":1.0,"Collector":.72,"Residential":.48}).to_numpy()
    peak = np.isin(tod, ["Morning Peak","Evening Peak"]).astype(float)
    base = rng.normal(420, 115, n) + peak*220 + (road=="Highway")*170
    vehicle_count = np.clip(base, 35, 1100).round().astype(int)
    weather_penalty = pd.Series(weather).map({"Clear":0,"Cloudy":3,"Rain":12,"Fog":17}).to_numpy()
    speed = 76 - vehicle_count/24 - peak*5 - weather_penalty + rng.normal(0,5,n)
    speed += pd.Series(road).map({"Highway":12,"Arterial":0,"Collector":-7,"Residential":-15}).to_numpy()
    speed = np.clip(speed, 5, 110).round(1)
    capacity = 900*road_cap
    flow = vehicle_count*0.78 + speed*2.0 + peak*55 + rng.normal(0,24,n)
    flow = np.clip(flow, 40, capacity*1.35).round(1)
    ratio = vehicle_count/capacity
    congestion = np.where((ratio > .78) | (speed < 24), "High",
                 np.where((ratio > .48) | (speed < 43), "Medium", "Low"))
    # Mild stochastic label noise avoids a perfectly deterministic classroom example.
    noise_idx = rng.choice(n, size=max(1,n//40), replace=False)
    for i in noise_idx:
        congestion[i] = rng.choice(CLASSES)
    return pd.DataFrame({
        "timestamp": dates.astype(str), "vehicle_count": vehicle_count,
        "avg_speed_kmph": speed, "weather": weather, "road_type": road,
        "time_of_day": tod, "traffic_flow_vehicles_per_hour": flow,
        "congestion_level": congestion
    })

class TrafficEngine:
    def __init__(self):
        self.data = None
        self.regressor = None
        self.classifier = None
        self.evaluation = {}
        self._markov = {}

    def _validate(self, df):
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError("Missing required columns: " + ", ".join(missing))
        if len(df) < 30:
            raise ValueError("Please provide at least 30 data rows for a train/test split.")
        out = df.copy()
        for c in NUMERIC + ["traffic_flow_vehicles_per_hour"]:
            out[c] = pd.to_numeric(out[c], errors="coerce")
        out["congestion_level"] = out["congestion_level"].astype(str).str.title()
        out = out.dropna(subset=["traffic_flow_vehicles_per_hour", "congestion_level"])
        out = out[out["congestion_level"].isin(CLASSES)]
        if len(out) < 30:
            raise ValueError("Need at least 30 valid rows with Low/Medium/High congestion labels.")
        for c in CATEGORICAL:
            out[c] = out[c].fillna("Unknown").astype(str)
        return out.reset_index(drop=True)

    def _preprocessor(self):
        numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                ("onehot", OneHotEncoder(handle_unknown="ignore"))])
        return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])

    def fit(self, df):
        self.data = self._validate(df)
        X = self.data[NUMERIC + CATEGORICAL]
        y_reg = self.data["traffic_flow_vehicles_per_hour"]
        y_cls = self.data["congestion_level"]
        X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
            X, y_reg, y_cls, test_size=.2, random_state=42, stratify=y_cls if y_cls.nunique() > 1 else None)
        prep = self._preprocessor()
        self.regressor = Pipeline([("prep", clone(prep)), ("model", LinearRegression())])
        self.classifier = Pipeline([("prep", clone(prep)), ("model", SVC(C=3, kernel="rbf", class_weight="balanced"))])
        self.regressor.fit(X_train, yr_train)
        self.classifier.fit(X_train, yc_train)
        pred_reg = self.regressor.predict(X_test)
        pred_cls = self.classifier.predict(X_test)
        self.evaluation = {
            "rows": int(len(self.data)), "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
            "mae": round(float(mean_absolute_error(yr_test, pred_reg)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(yr_test, pred_reg))), 2),
            "r2": round(float(r2_score(yr_test, pred_reg)), 3),
            "accuracy": round(float(accuracy_score(yc_test, pred_cls))*100, 2),
            "precision": round(float(precision_score(yc_test, pred_cls, average="weighted", zero_division=0))*100, 2),
            "recall": round(float(recall_score(yc_test, pred_cls, average="weighted", zero_division=0))*100, 2),
            "f1": round(float(f1_score(yc_test, pred_cls, average="weighted", zero_division=0))*100, 2),
            "labels": CLASSES,
            "confusion": confusion_matrix(yc_test, pred_cls, labels=CLASSES).tolist(),
            "report": classification_report(yc_test, pred_cls, labels=CLASSES, output_dict=True, zero_division=0)
        }
        self._build_markov()
        return self

    def _build_markov(self):
        states = self.data["congestion_level"].tolist()
        counts = {s:{t:0 for t in CLASSES} for s in CLASSES}
        for a,b in zip(states[:-1], states[1:]):
            counts[a][b] += 1
        self._markov = {}
        for s in CLASSES:
            total = sum(counts[s].values())
            self._markov[s] = {t: (counts[s][t]+1)/(total+len(CLASSES)) for t in CLASSES}

    def predict_one(self, payload):
        row = pd.DataFrame([{k: payload[k] for k in NUMERIC + CATEGORICAL}])
        flow = float(self.regressor.predict(row)[0])
        state = str(self.classifier.predict(row)[0])
        probs = self._markov.get(state, {s:1/3 for s in CLASSES})
        next_state = max(probs, key=probs.get)
        return {"predicted_flow": round(max(0, flow), 1), "congestion": state,
                "next_state": next_state, "transition_probabilities": {k:round(v*100,1) for k,v in probs.items()},
                "advice": {"Low":"Traffic is moving smoothly. Maintain normal monitoring.",
                           "Medium":"Traffic is building. Consider alternate routes and signal coordination.",
                           "High":"Heavy congestion likely. Consider diversion, incident checks and adaptive signal timing."}[state]}

    def dashboard_metrics(self):
        if self.data is None: return {}
        return {"rows":len(self.data), "avg_flow":round(self.data.traffic_flow_vehicles_per_hour.mean()),
                "avg_speed":round(self.data.avg_speed_kmph.mean(),1),
                "high_pct":round((self.data.congestion_level=="High").mean()*100,1),
                "accuracy":self.evaluation.get("accuracy",0)}

    def chart_data(self):
        d=self.data.copy()
        if "timestamp" in d:
            try:
                d["hour"]=pd.to_datetime(d.timestamp).dt.hour
                hourly=d.groupby("hour").agg(flow=("traffic_flow_vehicles_per_hour","mean"),
                    vehicles=("vehicle_count","mean"),speed=("avg_speed_kmph","mean")).reset_index()
            except Exception:
                hourly=d.groupby("time_of_day").agg(flow=("traffic_flow_vehicles_per_hour","mean")).reset_index()
        else:
            hourly=d.groupby("time_of_day").agg(flow=("traffic_flow_vehicles_per_hour","mean")).reset_index()
        congestion=d.congestion_level.value_counts().reindex(CLASSES,fill_value=0)
        weather=d.groupby("weather").traffic_flow_vehicles_per_hour.mean().sort_values(ascending=False)
        road=d.groupby("road_type").avg_speed_kmph.mean().sort_values(ascending=False)
        return {"hourly":hourly.to_dict(orient="records"),"congestion":congestion.to_dict(),
                "weather":weather.round(1).to_dict(),"road":road.round(1).to_dict()}

    def markov_summary(self):
        return self._markov
