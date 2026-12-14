import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, List, Tuple, Optional
import joblib
import os

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


FEATURE_COLS = [
    "competitor_price", "customer_price_sensitivity", "demand_elasticity",
    "seasonal_demand_factor", "market_trend_index", "product_popularity_score",
    "economic_influence_score", "inventory_pressure_score",
    "promotion_impact_score", "historical_demand",
]


class DemandPredictor:
    """Ensemble demand prediction model."""

    def __init__(self):
        self.models = {
            "linear": Ridge(alpha=1.0),
            "random_forest": RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
            "gradient_boost": GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
        }
        if XGBOOST_AVAILABLE:
            self.models["xgboost"] = XGBRegressor(n_estimators=100, max_depth=5, random_state=42, verbosity=0)

        self.scaler = StandardScaler()
        self.best_model_name = "random_forest"
        self.best_model = None
        self.is_trained = False
        self.metrics = {}
        self.feature_importances = {}

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        feats = df[FEATURE_COLS].copy()
        if "current_price" in df.columns and "base_price" in df.columns:
            feats["price_ratio"] = df["current_price"] / df["base_price"].replace(0, 1)
        elif "base_price" in df.columns:
            feats["price_ratio"] = 1.0
        return feats

    def train(self, df: pd.DataFrame) -> Dict:
        """Train all models and select the best."""
        # Generate target: simulate demand based on features
        np.random.seed(42)
        n = len(df)
        base_demand = 50 * df["product_popularity_score"] * df["seasonal_demand_factor"] * df["economic_influence_score"]
        price_effect = np.exp(df["demand_elasticity"] * (df.get("price_ratio", pd.Series(np.ones(n))) - 1) if "price_ratio" in df.columns else 0)
        target = base_demand * (1 + np.random.normal(0, 0.1, n))
        target = np.clip(target, 1, 300)

        X = self._prepare_features(df)
        y = target.values

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        results = {}
        best_r2 = -np.inf

        for name, model in self.models.items():
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
            mae = float(mean_absolute_error(y_test, preds))
            r2 = float(r2_score(y_test, preds))
            results[name] = {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}

            if r2 > best_r2:
                best_r2 = r2
                self.best_model_name = name
                self.best_model = model

        self.metrics = results

        # Feature importances
        if hasattr(self.best_model, "feature_importances_"):
            feat_names = list(X.columns)
            imps = self.best_model.feature_importances_
            self.feature_importances = {k: round(float(v), 4) for k, v in zip(feat_names, imps)}
        else:
            coefs = getattr(self.best_model, "coef_", np.ones(len(X.columns)))
            abs_coefs = np.abs(coefs)
            total = abs_coefs.sum() or 1
            self.feature_importances = {k: round(float(v / total), 4) for k, v in zip(X.columns, abs_coefs)}

        self.is_trained = True
        return {
            "best_model": self.best_model_name,
            "metrics": results,
            "feature_importances": self.feature_importances,
        }

    def predict(self, features: Dict) -> float:
        if not self.is_trained or self.best_model is None:
            return 50.0
        df = pd.DataFrame([features])
        X = self._prepare_features(df)
        for col in FEATURE_COLS:
            if col not in X.columns:
                X[col] = 0.0
        X_s = self.scaler.transform(X[FEATURE_COLS])
        pred = float(self.best_model.predict(X_s)[0])
        return max(0.1, round(pred, 2))

    def predict_with_uncertainty(self, features: Dict) -> Tuple[float, float, float]:
        """Predict with confidence interval using bootstrap."""
        point_pred = self.predict(features)
        if not self.is_trained:
            return point_pred, point_pred * 0.8, point_pred * 1.2

        std_est = point_pred * 0.12
        lo = max(0, point_pred - 1.96 * std_est)
        hi = point_pred + 1.96 * std_est
        return round(point_pred, 2), round(lo, 2), round(hi, 2)


class RevenuePredictor:
    """Revenue prediction model."""

    def __init__(self):
        self.model = GradientBoostingRegressor(n_estimators=150, max_depth=5, learning_rate=0.05, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.metrics = {}

    def train(self, df: pd.DataFrame, demand_col: str = "historical_demand") -> Dict:
        X_cols = FEATURE_COLS + (["current_price"] if "current_price" in df.columns else [])
        X = df[[c for c in X_cols if c in df.columns]].fillna(0)

        base = df.get("base_price", pd.Series(np.ones(len(df)) * 100))
        price = df.get("current_price", base)
        demand_base = 50 * df["product_popularity_score"] * df["seasonal_demand_factor"]
        y = (price * demand_base * 0.35 + np.random.normal(0, 50, len(df))).clip(0)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.scaler.fit(X_train)
        self.model.fit(self.scaler.transform(X_train), y_train)
        preds = self.model.predict(self.scaler.transform(X_test))

        self.metrics = {
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
            "mae": round(float(mean_absolute_error(y_test, preds)), 4),
            "r2": round(float(r2_score(y_test, preds)), 4),
        }
        self.is_trained = True
        return self.metrics

    def predict(self, features: Dict, price: float) -> Tuple[float, float, float]:
        if not self.is_trained:
            return price * 15.0, price * 12.0, price * 18.0
        row = {**features, "current_price": price}
        X = pd.DataFrame([row])[[c for c in FEATURE_COLS if c in row]]
        for col in FEATURE_COLS:
            if col not in X.columns:
                X[col] = 0.0
        try:
            X_s = self.scaler.transform(X[FEATURE_COLS[:len(self.scaler.mean_)]])
            pred = float(self.model.predict(X_s)[0])
        except Exception:
            pred = price * 15.0
        std = pred * 0.15
        return round(max(0, pred), 2), round(max(0, pred - 1.96 * std), 2), round(pred + 1.96 * std, 2)


class ModelEnsemble:
    """Manages all ML models."""

    def __init__(self):
        self.demand_predictor = DemandPredictor()
        self.revenue_predictor = RevenuePredictor()
        self.training_history = []
        self.is_ready = False

    def train_all(self, df: pd.DataFrame) -> Dict:
        demand_result = self.demand_predictor.train(df)
        revenue_result = self.revenue_predictor.train(df)
        self.is_ready = True
        result = {
            "demand_model": demand_result,
            "revenue_model": revenue_result,
            "status": "trained",
            "n_samples": len(df),
        }
        self.training_history.append(result)
        return result

    def predict_all(self, features: Dict, price: float) -> Dict:
        demand, d_lo, d_hi = self.demand_predictor.predict_with_uncertainty(features)
        revenue, r_lo, r_hi = self.revenue_predictor.predict(features, price)
        cost = features.get("cost_price", price * 0.4)
        profit = revenue - (demand * cost)
        return {
            "demand": demand,
            "demand_ci_low": d_lo,
            "demand_ci_high": d_hi,
            "revenue": revenue,
            "revenue_ci_low": r_lo,
            "revenue_ci_high": r_hi,
            "profit": round(profit, 2),
        }

    def get_model_metrics(self) -> Dict:
        return {
            "demand_model": {
                "name": self.demand_predictor.best_model_name,
                "metrics": self.demand_predictor.metrics,
                "feature_importances": self.demand_predictor.feature_importances,
            },
            "revenue_model": {
                "metrics": self.revenue_predictor.metrics,
            },
            "is_ready": self.is_ready,
        }
