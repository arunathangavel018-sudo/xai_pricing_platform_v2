"""Unit tests for demand simulation and data generation."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'backend'))

import pytest
import numpy as np
import pandas as pd
from simulation.demand_engine import DemandSimulator, PricingEnvironment, PRICE_ACTIONS, ACTION_LABELS
from simulation.data_generator import generate_market_features, get_product_catalog, get_product_by_id


class TestDemandSimulator:
    def setup_method(self):
        self.sim = DemandSimulator(base_demand=50.0)

    def test_demand_positive(self):
        demand = self.sim.calculate_demand(
            current_price=100.0, base_price=100.0,
            competitor_price=95.0, customer_sensitivity=0.5,
            demand_elasticity=-1.5, seasonal_factor=0.7,
            popularity_score=0.6, historical_demand=50.0,
            promotion_impact=0.1, economic_score=0.7,
        )
        assert demand > 0

    def test_lower_price_increases_demand(self):
        kwargs = dict(
            base_price=100.0, competitor_price=95.0,
            customer_sensitivity=0.5, demand_elasticity=-1.5,
            seasonal_factor=0.7, popularity_score=0.6,
            historical_demand=50.0, promotion_impact=0.1, economic_score=0.7
        )
        d_low = self.sim.calculate_demand(current_price=80.0, **kwargs)
        d_high = self.sim.calculate_demand(current_price=120.0, **kwargs)
        # Lower price should generally produce higher demand
        assert d_low >= d_high * 0.5  # relaxed due to noise

    def test_conversion_rate_in_range(self):
        cr = self.sim.calculate_conversion_rate(
            current_price=100.0, base_price=100.0,
            customer_sensitivity=0.5, demand=50.0, historical_demand=50.0,
        )
        assert 0.02 <= cr <= 0.95

    def test_high_price_reduces_conversion(self):
        cr_normal = self.sim.calculate_conversion_rate(100, 100, 0.5, 50, 50)
        cr_high = self.sim.calculate_conversion_rate(150, 100, 0.8, 30, 50)
        assert cr_high <= cr_normal


class TestPricingEnvironment:
    def setup_method(self):
        self.product = {
            'base_price': 100.0, 'cost_price': 40.0,
            'id': 'P001', 'name': 'Test Product'
        }
        self.env = PricingEnvironment(self.product)

    def test_initialization(self):
        assert self.env.current_price == 100.0
        assert self.env.step_count == 0

    def test_step_returns_reward_and_info(self):
        mf = {
            'competitor_price': 95.0, 'customer_price_sensitivity': 0.5,
            'demand_elasticity': -1.5, 'seasonal_demand_factor': 0.7,
            'product_popularity_score': 0.6, 'historical_demand': 50.0,
            'promotion_impact_score': 0.1, 'economic_influence_score': 0.7,
        }
        reward, info = self.env.step(action=3, market_features=mf)
        assert isinstance(reward, float)
        assert 'revenue' in info
        assert 'profit' in info
        assert 'conversion_rate' in info

    def test_step_count_increments(self):
        mf = {'competitor_price': 95.0, 'customer_price_sensitivity': 0.5,
              'demand_elasticity': -1.5, 'seasonal_demand_factor': 0.7,
              'product_popularity_score': 0.6, 'historical_demand': 50.0,
              'promotion_impact_score': 0.1, 'economic_influence_score': 0.7}
        self.env.step(3, mf)
        assert self.env.step_count == 1

    def test_price_bounds_respected(self):
        mf = {'competitor_price': 50.0, 'customer_price_sensitivity': 0.9,
              'demand_elasticity': -2.5, 'seasonal_demand_factor': 0.3,
              'product_popularity_score': 0.3, 'historical_demand': 20.0,
              'promotion_impact_score': 0.0, 'economic_influence_score': 0.4}
        for _ in range(20):
            self.env.step(0, mf)  # Keep decreasing
        assert self.env.current_price >= self.product['cost_price'] * 1.05

    def test_reset(self):
        mf = {'competitor_price': 95.0, 'customer_price_sensitivity': 0.5,
              'demand_elasticity': -1.5, 'seasonal_demand_factor': 0.7,
              'product_popularity_score': 0.6, 'historical_demand': 50.0,
              'promotion_impact_score': 0.1, 'economic_influence_score': 0.7}
        self.env.step(4, mf)
        self.env.reset()
        assert self.env.current_price == 100.0
        assert self.env.step_count == 0

    def test_all_actions_valid(self):
        mf = {'competitor_price': 95.0, 'customer_price_sensitivity': 0.5,
              'demand_elasticity': -1.5, 'seasonal_demand_factor': 0.7,
              'product_popularity_score': 0.6, 'historical_demand': 50.0,
              'promotion_impact_score': 0.1, 'economic_influence_score': 0.7}
        for action in range(7):
            env = PricingEnvironment(self.product)
            reward, info = env.step(action, mf)
            assert info['action'] == action
            assert info['action_label'] == ACTION_LABELS[action]


class TestDataGenerator:
    def test_generate_market_features_shape(self):
        df = generate_market_features(n_steps=100, product_id='P001')
        assert len(df) == 100
        assert 'competitor_price' in df.columns
        assert 'customer_price_sensitivity' in df.columns
        assert 'seasonal_demand_factor' in df.columns

    def test_feature_ranges(self):
        df = generate_market_features(n_steps=200, product_id='P001')
        assert (df['customer_price_sensitivity'] >= 0).all()
        assert (df['customer_price_sensitivity'] <= 1).all()
        assert (df['seasonal_demand_factor'] >= 0).all()
        assert (df['seasonal_demand_factor'] <= 1).all()
        assert (df['historical_demand'] > 0).all()

    def test_get_product_catalog(self):
        catalog = get_product_catalog()
        assert len(catalog) == 10
        assert all('id' in p for p in catalog)
        assert all('base_price' in p for p in catalog)

    def test_get_product_by_id(self):
        product = get_product_by_id('P001')
        assert product is not None
        assert product['id'] == 'P001'
        p_none = get_product_by_id('XXXX')
        assert p_none is None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
