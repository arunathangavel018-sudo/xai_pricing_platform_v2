import numpy as np
from typing import Dict, Tuple
import math


PRICE_ACTIONS = {
    0: -0.15,
    1: -0.10,
    2: -0.05,
    3: 0.00,
    4: 0.05,
    5: 0.10,
    6: 0.15,
}

ACTION_LABELS = {
    0: "Decrease 15%",
    1: "Decrease 10%",
    2: "Decrease 5%",
    3: "Keep Current",
    4: "Increase 5%",
    5: "Increase 10%",
    6: "Increase 15%",
}


class DemandSimulator:
    """Realistic demand simulation engine."""

    def __init__(self, base_demand: float = 50.0):
        self.base_demand = base_demand

    def calculate_demand(
        self,
        current_price: float,
        base_price: float,
        competitor_price: float,
        customer_sensitivity: float,
        demand_elasticity: float,
        seasonal_factor: float,
        popularity_score: float,
        historical_demand: float,
        promotion_impact: float,
        economic_score: float,
    ) -> float:
        """
        Calculate demand using a realistic multi-factor model.
        """
        # Price ratio effect
        price_ratio = current_price / base_price
        price_effect = math.exp(demand_elasticity * (price_ratio - 1))

        # Competitive position effect
        if competitor_price > 0:
            comp_ratio = competitor_price / current_price
            competitive_effect = 1 + 0.3 * (comp_ratio - 1) * customer_sensitivity
            competitive_effect = np.clip(competitive_effect, 0.3, 2.0)
        else:
            competitive_effect = 1.0

        # Sensitivity adjustment
        sensitivity_modifier = 1 - (customer_sensitivity * 0.3 * max(0, price_ratio - 1))

        # Combined demand calculation
        demand = (
            historical_demand
            * price_effect
            * competitive_effect
            * sensitivity_modifier
            * seasonal_factor
            * (0.7 + 0.3 * popularity_score)
            * economic_score
            * (1 + 0.2 * promotion_impact)
        )

        # Add stochastic noise
        noise = np.random.normal(1.0, 0.08)
        demand *= noise

        return max(0.1, round(demand, 2))

    def calculate_conversion_rate(
        self,
        current_price: float,
        base_price: float,
        customer_sensitivity: float,
        demand: float,
        historical_demand: float,
    ) -> float:
        """Calculate conversion probability."""
        price_ratio = current_price / base_price
        base_conversion = 0.35

        # Price effect on conversion
        price_penalty = max(0, (price_ratio - 1) * customer_sensitivity * 0.4)
        price_bonus = max(0, (1 - price_ratio) * 0.3)

        conversion = base_conversion - price_penalty + price_bonus
        demand_ratio = min(demand / max(historical_demand, 1), 2.0)
        conversion *= (0.7 + 0.3 * demand_ratio)

        return float(np.clip(conversion + np.random.normal(0, 0.02), 0.02, 0.95))


class PricingEnvironment:
    """Full pricing environment for bandit learning."""

    def __init__(self, product_data: Dict, reward_weights: Dict = None):
        self.product_data = product_data
        self.demand_sim = DemandSimulator(base_demand=50.0)
        self.current_price = product_data.get("base_price", 100.0)
        self.step_count = 0
        self.history = []

        self.reward_weights = reward_weights or {
            "revenue": 0.35,
            "profit": 0.35,
            "conversion": 0.20,
            "churn_penalty": 0.05,
            "overpricing_penalty": 0.05,
        }

    def get_state(self, market_features: Dict) -> Dict:
        """Get current environment state."""
        return {
            "current_price": self.current_price,
            "base_price": self.product_data["base_price"],
            "cost_price": self.product_data["cost_price"],
            **market_features,
            "step": self.step_count,
        }

    def step(self, action: int, market_features: Dict) -> Tuple[float, Dict]:
        """Execute action and return reward + info."""
        price_change = PRICE_ACTIONS[action]
        new_price = self.current_price * (1 + price_change)
        base_price = self.product_data["base_price"]
        cost_price = self.product_data["cost_price"]

        # Clip price to reasonable bounds
        new_price = float(np.clip(new_price, cost_price * 1.05, base_price * 2.0))

        # Simulate demand
        demand = self.demand_sim.calculate_demand(
            current_price=new_price,
            base_price=base_price,
            competitor_price=market_features.get("competitor_price", base_price),
            customer_sensitivity=market_features.get("customer_price_sensitivity", 0.5),
            demand_elasticity=market_features.get("demand_elasticity", -1.5),
            seasonal_factor=market_features.get("seasonal_demand_factor", 0.7),
            popularity_score=market_features.get("product_popularity_score", 0.6),
            historical_demand=market_features.get("historical_demand", 50.0),
            promotion_impact=market_features.get("promotion_impact_score", 0.1),
            economic_score=market_features.get("economic_influence_score", 0.7),
        )

        conversion_rate = self.demand_sim.calculate_conversion_rate(
            current_price=new_price,
            base_price=base_price,
            customer_sensitivity=market_features.get("customer_price_sensitivity", 0.5),
            demand=demand,
            historical_demand=market_features.get("historical_demand", 50.0),
        )

        units_sold = demand * conversion_rate
        revenue = units_sold * new_price
        profit = units_sold * (new_price - cost_price)

        # Compute reward components
        max_revenue = base_price * 50 * 0.8
        max_profit = (base_price - cost_price) * 50 * 0.8

        revenue_score = min(revenue / max(max_revenue, 1), 1.5)
        profit_score = min(profit / max(max_profit, 1), 1.5)
        conversion_score = conversion_rate

        # Penalties
        price_ratio = new_price / base_price
        churn_penalty = max(0, (price_ratio - 1.2) * 0.5) if price_ratio > 1.2 else 0
        overpricing_penalty = max(0, (price_ratio - 1.3) * 0.8) if price_ratio > 1.3 else 0

        # Weighted reward
        reward = (
            self.reward_weights["revenue"] * revenue_score
            + self.reward_weights["profit"] * profit_score
            + self.reward_weights["conversion"] * conversion_score
            - self.reward_weights["churn_penalty"] * churn_penalty
            - self.reward_weights["overpricing_penalty"] * overpricing_penalty
        )

        reward = float(np.clip(reward, -1.0, 2.0))

        self.current_price = new_price
        self.step_count += 1

        info = {
            "step": self.step_count,
            "new_price": round(new_price, 2),
            "action": action,
            "action_label": ACTION_LABELS[action],
            "demand": round(demand, 2),
            "units_sold": round(units_sold, 2),
            "conversion_rate": round(conversion_rate, 4),
            "revenue": round(revenue, 2),
            "profit": round(profit, 2),
            "revenue_score": round(revenue_score, 4),
            "profit_score": round(profit_score, 4),
            "conversion_score": round(conversion_score, 4),
            "churn_penalty": round(churn_penalty, 4),
            "overpricing_penalty": round(overpricing_penalty, 4),
            "reward": round(reward, 4),
            "price_change_pct": round(price_change * 100, 1),
        }

        self.history.append(info)
        return reward, info

    def reset(self):
        self.current_price = self.product_data["base_price"]
        self.step_count = 0
        self.history = []
