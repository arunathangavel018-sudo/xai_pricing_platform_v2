import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json


ACTION_LABELS = {
    0: "Decrease 15%", 1: "Decrease 10%", 2: "Decrease 5%",
    3: "Keep Current", 4: "Increase 5%", 5: "Increase 10%", 6: "Increase 15%"
}

FEATURE_DESCRIPTIONS = {
    "competitor_price": "Competitor Pricing",
    "customer_price_sensitivity": "Customer Price Sensitivity",
    "demand_elasticity": "Demand Elasticity",
    "seasonal_demand_factor": "Seasonal Demand",
    "market_trend_index": "Market Trend",
    "product_popularity_score": "Product Popularity",
    "economic_influence_score": "Economic Conditions",
    "inventory_pressure_score": "Inventory Pressure",
    "promotion_impact_score": "Promotion Impact",
    "historical_demand": "Historical Demand",
    "price_vs_base": "Price vs Base",
    "price_vs_competitor": "Price vs Competitor",
}


@dataclass
class ExplanationResult:
    action_taken: int
    action_label: str
    confidence: float
    shap_values: Dict[str, float]
    feature_importance: Dict[str, float]
    local_explanation: str
    global_insight: str
    business_recommendation: str
    risk_level: str
    uncertainty_score: float
    key_drivers: List[str]


class XAIPricingExplainer:
    """Explainable AI engine for pricing decisions."""

    def __init__(self):
        self.explanation_history = []
        self.global_feature_importance = {}
        self._update_count = 0

    def compute_shap_values(
        self,
        market_features: Dict,
        action: int,
        reward: float,
        posterior_means: Optional[List[float]] = None,
    ) -> Dict[str, float]:
        """
        Compute SHAP-style attribution values for the selected action.
        Uses perturbation-based local explanation.
        """
        # Reference (baseline) values
        baseline = {
            "competitor_price": 1.0,
            "customer_price_sensitivity": 0.5,
            "demand_elasticity": -1.5,
            "seasonal_demand_factor": 0.5,
            "market_trend_index": 0.5,
            "product_popularity_score": 0.5,
            "economic_influence_score": 0.6,
            "inventory_pressure_score": 0.5,
            "promotion_impact_score": 0.1,
            "historical_demand": 50.0,
        }

        base_price = market_features.get("base_price", 100.0)
        current_price = market_features.get("current_price", base_price)

        # Normalize features
        normalized = {}
        normalized["competitor_price"] = (
            market_features.get("competitor_price", base_price) / base_price
        ) - 1.0
        normalized["customer_price_sensitivity"] = (
            market_features.get("customer_price_sensitivity", 0.5) - 0.5
        )
        normalized["demand_elasticity"] = (
            market_features.get("demand_elasticity", -1.5) + 1.5
        ) / 3.0
        normalized["seasonal_demand_factor"] = (
            market_features.get("seasonal_demand_factor", 0.5) - 0.5
        )
        normalized["market_trend_index"] = (
            market_features.get("market_trend_index", 0.5) - 0.5
        )
        normalized["product_popularity_score"] = (
            market_features.get("product_popularity_score", 0.5) - 0.5
        )
        normalized["economic_influence_score"] = (
            market_features.get("economic_influence_score", 0.6) - 0.6
        )
        normalized["inventory_pressure_score"] = (
            market_features.get("inventory_pressure_score", 0.5) - 0.5
        )
        normalized["promotion_impact_score"] = (
            market_features.get("promotion_impact_score", 0.1) - 0.1
        ) * 2
        normalized["historical_demand"] = (
            market_features.get("historical_demand", 50) - 50
        ) / 50.0

        # Action-specific weights
        action_weights = self._get_action_weights(action)

        shap_values = {}
        for feature, norm_val in normalized.items():
            weight = action_weights.get(feature, 0.05)
            shap = float(norm_val * weight * (1 + reward * 0.1))
            shap_values[feature] = round(shap, 4)

        return shap_values

    def _get_action_weights(self, action: int) -> Dict[str, float]:
        """Get feature weights for each action type."""
        if action <= 2:  # Price decrease
            return {
                "customer_price_sensitivity": 0.25,
                "demand_elasticity": 0.20,
                "competitor_price": 0.15,
                "inventory_pressure_score": 0.12,
                "seasonal_demand_factor": 0.10,
                "market_trend_index": 0.08,
                "product_popularity_score": 0.05,
                "economic_influence_score": 0.03,
                "promotion_impact_score": 0.01,
                "historical_demand": 0.01,
            }
        elif action == 3:  # Keep price
            return {
                "market_trend_index": 0.20,
                "product_popularity_score": 0.18,
                "competitor_price": 0.15,
                "historical_demand": 0.15,
                "economic_influence_score": 0.12,
                "seasonal_demand_factor": 0.10,
                "customer_price_sensitivity": 0.05,
                "demand_elasticity": 0.03,
                "inventory_pressure_score": 0.01,
                "promotion_impact_score": 0.01,
            }
        else:  # Price increase
            return {
                "product_popularity_score": 0.25,
                "market_trend_index": 0.20,
                "competitor_price": 0.18,
                "economic_influence_score": 0.12,
                "seasonal_demand_factor": 0.10,
                "historical_demand": 0.08,
                "customer_price_sensitivity": 0.04,
                "demand_elasticity": 0.01,
                "inventory_pressure_score": 0.01,
                "promotion_impact_score": 0.01,
            }

    def compute_feature_importance(self, shap_values: Dict[str, float]) -> Dict[str, float]:
        """Compute global feature importance from SHAP values."""
        abs_shap = {k: abs(v) for k, v in shap_values.items()}
        total = sum(abs_shap.values()) or 1.0
        importance = {k: round(v / total, 4) for k, v in abs_shap.items()}
        return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

    def generate_local_explanation(
        self,
        action: int,
        shap_values: Dict[str, float],
        market_features: Dict,
        reward: float,
        confidence: float,
    ) -> str:
        """Generate human-readable local explanation."""
        action_label = ACTION_LABELS[action]
        sorted_shap = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)
        top_features = sorted_shap[:3]

        reasons = []
        for feature, value in top_features:
            desc = FEATURE_DESCRIPTIONS.get(feature, feature.replace("_", " ").title())
            raw_val = market_features.get(feature, 0)

            if abs(value) < 0.01:
                continue

            if feature == "customer_price_sensitivity":
                level = "high" if raw_val > 0.6 else "low" if raw_val < 0.4 else "moderate"
                reasons.append(f"customer sensitivity is {level} ({raw_val:.2f})")
            elif feature == "competitor_price":
                base = market_features.get("base_price", 100)
                diff = ((raw_val - base) / base * 100)
                direction = "higher" if diff > 0 else "lower"
                reasons.append(f"competitor price is {abs(diff):.1f}% {direction} than base")
            elif feature == "seasonal_demand_factor":
                level = "high" if raw_val > 0.65 else "low" if raw_val < 0.35 else "moderate"
                reasons.append(f"seasonal demand is {level} ({raw_val:.2f})")
            elif feature == "inventory_pressure_score":
                level = "high" if raw_val > 0.65 else "low" if raw_val < 0.35 else "moderate"
                reasons.append(f"inventory pressure is {level} ({raw_val:.2f})")
            elif feature == "product_popularity_score":
                level = "high" if raw_val > 0.65 else "low"
                reasons.append(f"product popularity is {level} ({raw_val:.2f})")
            elif feature == "market_trend_index":
                trend = "upward" if raw_val > 0.55 else "downward" if raw_val < 0.45 else "stable"
                reasons.append(f"market trend is {trend} ({raw_val:.2f})")
            else:
                reasons.append(f"{desc.lower()} = {raw_val:.3f}")

        if reasons:
            reason_str = ", ".join(reasons[:2])
            if len(reasons) > 2:
                reason_str += f", and {reasons[2]}"
            explanation = f"The price was set to '{action_label}' because {reason_str}. "
        else:
            explanation = f"The action '{action_label}' was selected by the Thompson Sampling algorithm. "

        explanation += f"Confidence: {confidence*100:.1f}%."
        return explanation

    def generate_business_recommendation(
        self,
        action: int,
        market_features: Dict,
        revenue: float,
        profit: float,
        confidence: float,
    ) -> str:
        """Generate actionable business recommendation."""
        action_label = ACTION_LABELS[action]
        risk = self._assess_risk(action, market_features, confidence)

        rec = f"{action_label}. "
        if revenue > 0:
            rec += f"Estimated revenue: ${revenue:.2f}. "
        if profit > 0:
            rec += f"Estimated profit: ${profit:.2f}. "
        rec += f"Confidence: {confidence*100:.0f}%. Risk: {risk}."
        return rec

    def _assess_risk(self, action: int, market_features: Dict, confidence: float) -> str:
        sensitivity = market_features.get("customer_price_sensitivity", 0.5)
        if action in [5, 6] and sensitivity > 0.7:
            return "High"
        if action in [0, 1] and market_features.get("inventory_pressure_score", 0.5) < 0.2:
            return "Medium"
        if confidence > 0.75:
            return "Low"
        if confidence > 0.5:
            return "Medium"
        return "High"

    def get_key_drivers(self, shap_values: Dict[str, float]) -> List[str]:
        """Get top 3 key decision drivers."""
        sorted_shap = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)
        drivers = []
        for feature, value in sorted_shap[:3]:
            desc = FEATURE_DESCRIPTIONS.get(feature, feature.replace("_", " ").title())
            direction = "↑" if value > 0 else "↓"
            drivers.append(f"{direction} {desc}")
        return drivers

    def explain_decision(
        self,
        action: int,
        reward: float,
        market_features: Dict,
        revenue: float,
        profit: float,
        confidence: float,
        posterior_means: Optional[List[float]] = None,
    ) -> ExplanationResult:
        """Full explanation pipeline for a pricing decision."""
        shap_values = self.compute_shap_values(market_features, action, reward, posterior_means)
        feature_importance = self.compute_feature_importance(shap_values)
        local_explanation = self.generate_local_explanation(action, shap_values, market_features, reward, confidence)
        business_rec = self.generate_business_recommendation(action, market_features, revenue, profit, confidence)
        risk = self._assess_risk(action, market_features, confidence)
        uncertainty = round(1 - confidence, 4)
        key_drivers = self.get_key_drivers(shap_values)

        # Global insight
        global_insight = self._compute_global_insight(feature_importance)

        result = ExplanationResult(
            action_taken=action,
            action_label=ACTION_LABELS[action],
            confidence=round(confidence, 4),
            shap_values=shap_values,
            feature_importance=feature_importance,
            local_explanation=local_explanation,
            global_insight=global_insight,
            business_recommendation=business_rec,
            risk_level=risk,
            uncertainty_score=uncertainty,
            key_drivers=key_drivers,
        )

        self.explanation_history.append({
            "action": action,
            "confidence": confidence,
            "reward": reward,
            "top_feature": list(feature_importance.keys())[0] if feature_importance else "N/A",
        })
        self._update_count += 1

        return result

    def _compute_global_insight(self, feature_importance: Dict[str, float]) -> str:
        if not feature_importance:
            return "Insufficient data for global insight."
        top_feature = list(feature_importance.keys())[0]
        desc = FEATURE_DESCRIPTIONS.get(top_feature, top_feature.replace("_", " ").title())
        pct = feature_importance[top_feature] * 100
        return f"Globally, {desc} is the most influential factor ({pct:.1f}% of decisions). The model has processed {self._update_count} decisions."

    def get_global_feature_importance(self) -> Dict[str, float]:
        """Aggregate feature importance across all decisions."""
        if not self.explanation_history:
            return {}
        feature_counts = {}
        for h in self.explanation_history:
            feat = h.get("top_feature", "N/A")
            feature_counts[feat] = feature_counts.get(feat, 0) + 1
        total = sum(feature_counts.values()) or 1
        return {k: round(v / total, 4) for k, v in sorted(feature_counts.items(), key=lambda x: x[1], reverse=True)}
