import numpy as np
import pandas as pd
from scipy import stats
import json
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)


PRODUCT_CATALOG = [
    {"id": "P001", "name": "Wireless Headphones", "category": "Electronics", "base_price": 89.99, "cost": 35.0},
    {"id": "P002", "name": "Smart Watch", "category": "Electronics", "base_price": 199.99, "cost": 75.0},
    {"id": "P003", "name": "Running Shoes", "category": "Sports", "base_price": 129.99, "cost": 45.0},
    {"id": "P004", "name": "Coffee Maker", "category": "Home", "base_price": 59.99, "cost": 22.0},
    {"id": "P005", "name": "Yoga Mat", "category": "Sports", "base_price": 39.99, "cost": 12.0},
    {"id": "P006", "name": "Laptop Stand", "category": "Electronics", "base_price": 49.99, "cost": 18.0},
    {"id": "P007", "name": "Backpack", "category": "Fashion", "base_price": 79.99, "cost": 28.0},
    {"id": "P008", "name": "Water Bottle", "category": "Sports", "base_price": 24.99, "cost": 7.0},
    {"id": "P009", "name": "Desk Lamp", "category": "Home", "base_price": 44.99, "cost": 16.0},
    {"id": "P010", "name": "Phone Case", "category": "Electronics", "base_price": 19.99, "cost": 5.0},
]


def generate_market_features(n_steps: int = 1000, product_id: str = "P001") -> pd.DataFrame:
    """Generate realistic synthetic market features."""
    product = next((p for p in PRODUCT_CATALOG if p["id"] == product_id), PRODUCT_CATALOG[0])

    dates = [datetime(2023, 1, 1) + timedelta(hours=i * 6) for i in range(n_steps)]

    # Seasonal demand factor - follows annual cycle
    t = np.linspace(0, 4 * np.pi, n_steps)
    seasonal_demand = 0.5 + 0.4 * np.sin(t) + 0.1 * np.sin(2 * t) + np.random.normal(0, 0.05, n_steps)
    seasonal_demand = np.clip(seasonal_demand, 0.1, 1.0)

    # Competitor price - correlated with base price with drift
    comp_drift = np.cumsum(np.random.normal(0, 0.002, n_steps))
    competitor_price = product["base_price"] * (0.95 + 0.1 * np.sin(t / 2) + comp_drift + np.random.normal(0, 0.03, n_steps))
    competitor_price = np.clip(competitor_price, product["base_price"] * 0.6, product["base_price"] * 1.5)

    # Customer price sensitivity (0 = insensitive, 1 = very sensitive)
    sensitivity_base = np.random.beta(2, 3, n_steps)
    sensitivity_smooth = pd.Series(sensitivity_base).rolling(20, min_periods=1).mean().values
    customer_sensitivity = np.clip(sensitivity_smooth + np.random.normal(0, 0.05, n_steps), 0.1, 0.95)

    # Demand elasticity - price elasticity of demand
    demand_elasticity = -1.5 * customer_sensitivity - 0.5 + np.random.normal(0, 0.2, n_steps)
    demand_elasticity = np.clip(demand_elasticity, -3.0, -0.1)

    # Market trend index (0-1)
    market_trend = 0.5 + 0.3 * np.tanh(comp_drift * 10) + np.random.normal(0, 0.05, n_steps)
    market_trend = np.clip(market_trend, 0.0, 1.0)

    # Product popularity score
    popularity_base = np.random.beta(3, 2, n_steps)
    popularity = pd.Series(popularity_base).ewm(span=30).mean().values
    popularity = np.clip(popularity, 0.1, 1.0)

    # Economic influence score
    economic_score = 0.6 + 0.2 * np.sin(t / 3) + np.random.normal(0, 0.08, n_steps)
    economic_score = np.clip(economic_score, 0.1, 1.0)

    # Inventory pressure (high = need to sell, low = no rush)
    inventory_pressure = np.random.beta(2, 2, n_steps)
    inventory_smooth = pd.Series(inventory_pressure).rolling(15, min_periods=1).mean().values

    # Promotion impact score
    promo_events = np.zeros(n_steps)
    for i in range(0, n_steps, 60):
        if i + 10 < n_steps:
            promo_events[i:i+10] = np.random.uniform(0.4, 0.8)
    promotion_impact = promo_events + np.random.normal(0, 0.05, n_steps)
    promotion_impact = np.clip(promotion_impact, 0.0, 1.0)

    # Competitor discount rate
    competitor_discount = np.random.beta(1.5, 5, n_steps) * 0.3
    competitor_discount = pd.Series(competitor_discount).rolling(10, min_periods=1).mean().values

    # Historical demand (units sold in past period)
    base_demand = 50 * popularity * seasonal_demand * economic_score
    historical_demand = base_demand + np.random.normal(0, 5, n_steps)
    historical_demand = np.clip(historical_demand, 1, 200)

    df = pd.DataFrame({
        "timestamp": dates,
        "product_id": product_id,
        "product_name": product["name"],
        "category": product["category"],
        "base_price": product["base_price"],
        "cost_price": product["cost"],
        "competitor_price": np.round(competitor_price, 2),
        "competitor_discount_rate": np.round(competitor_discount, 3),
        "customer_price_sensitivity": np.round(customer_sensitivity, 3),
        "demand_elasticity": np.round(demand_elasticity, 3),
        "seasonal_demand_factor": np.round(seasonal_demand, 3),
        "market_trend_index": np.round(market_trend, 3),
        "product_popularity_score": np.round(popularity, 3),
        "economic_influence_score": np.round(economic_score, 3),
        "inventory_pressure_score": np.round(inventory_smooth, 3),
        "promotion_impact_score": np.round(promotion_impact, 3),
        "historical_demand": np.round(historical_demand, 1),
        "step": np.arange(n_steps),
    })

    return df


def generate_full_dataset(n_steps: int = 500) -> dict:
    """Generate complete dataset for all products."""
    all_dfs = []
    for product in PRODUCT_CATALOG:
        df = generate_market_features(n_steps, product["id"])
        all_dfs.append(df)
    full_df = pd.concat(all_dfs, ignore_index=True)
    return full_df


def get_product_catalog():
    return PRODUCT_CATALOG


def get_product_by_id(product_id: str):
    return next((p for p in PRODUCT_CATALOG if p["id"] == product_id), None)
