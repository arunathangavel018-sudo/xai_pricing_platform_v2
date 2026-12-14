"""Unit tests for XAI Explainability module."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'backend'))

import pytest
from models.explainability import XAIPricingExplainer, ExplanationResult


SAMPLE_FEATURES = {
    'base_price': 100.0,
    'current_price': 105.0,
    'competitor_price': 98.0,
    'customer_price_sensitivity': 0.6,
    'demand_elasticity': -1.5,
    'seasonal_demand_factor': 0.7,
    'market_trend_index': 0.6,
    'product_popularity_score': 0.65,
    'economic_influence_score': 0.7,
    'inventory_pressure_score': 0.3,
    'promotion_impact_score': 0.1,
    'historical_demand': 50.0,
}


class TestXAIExplainer:
    def setup_method(self):
        self.explainer = XAIPricingExplainer()

    def test_compute_shap_values(self):
        shap = self.explainer.compute_shap_values(SAMPLE_FEATURES, action=4, reward=0.7)
        assert isinstance(shap, dict)
        assert len(shap) > 0
        for v in shap.values():
            assert isinstance(v, float)

    def test_shap_different_per_action(self):
        shap_decrease = self.explainer.compute_shap_values(SAMPLE_FEATURES, action=0, reward=0.5)
        shap_increase = self.explainer.compute_shap_values(SAMPLE_FEATURES, action=6, reward=0.5)
        # Values should differ for different actions
        assert shap_decrease != shap_increase

    def test_feature_importance_sums_to_one(self):
        shap = self.explainer.compute_shap_values(SAMPLE_FEATURES, action=3, reward=0.5)
        fi = self.explainer.compute_feature_importance(shap)
        total = sum(fi.values())
        assert abs(total - 1.0) < 0.01

    def test_generate_local_explanation_string(self):
        shap = self.explainer.compute_shap_values(SAMPLE_FEATURES, action=4, reward=0.7)
        explanation = self.explainer.generate_local_explanation(
            action=4, shap_values=shap, market_features=SAMPLE_FEATURES,
            reward=0.7, confidence=0.82
        )
        assert isinstance(explanation, str)
        assert len(explanation) > 20
        assert 'Confidence' in explanation or 'because' in explanation or 'selected' in explanation

    def test_generate_business_recommendation(self):
        rec = self.explainer.generate_business_recommendation(
            action=4, market_features=SAMPLE_FEATURES,
            revenue=1500.0, profit=600.0, confidence=0.82
        )
        assert isinstance(rec, str)
        assert len(rec) > 10

    def test_full_explain_decision(self):
        result = self.explainer.explain_decision(
            action=4, reward=0.7, market_features=SAMPLE_FEATURES,
            revenue=1500.0, profit=600.0, confidence=0.82
        )
        assert isinstance(result, ExplanationResult)
        assert result.action_taken == 4
        assert result.action_label == 'Increase 5%'
        assert isinstance(result.shap_values, dict)
        assert isinstance(result.feature_importance, dict)
        assert isinstance(result.local_explanation, str)
        assert isinstance(result.business_recommendation, str)
        assert result.risk_level in ['Low', 'Medium', 'High']
        assert 0 <= result.confidence <= 1
        assert isinstance(result.key_drivers, list)

    def test_risk_assessment_high_price_high_sensitivity(self):
        risk = self.explainer._assess_risk(
            action=6,  # +15%
            market_features={**SAMPLE_FEATURES, 'customer_price_sensitivity': 0.85},
            confidence=0.7
        )
        assert risk == 'High'

    def test_risk_assessment_low_risk(self):
        risk = self.explainer._assess_risk(
            action=3,  # keep
            market_features=SAMPLE_FEATURES,
            confidence=0.9
        )
        assert risk == 'Low'

    def test_get_key_drivers_returns_list(self):
        shap = self.explainer.compute_shap_values(SAMPLE_FEATURES, action=4, reward=0.7)
        drivers = self.explainer.get_key_drivers(shap)
        assert isinstance(drivers, list)
        assert len(drivers) <= 3

    def test_global_feature_importance_accumulates(self):
        for action in range(7):
            self.explainer.explain_decision(
                action=action, reward=0.5, market_features=SAMPLE_FEATURES,
                revenue=1000.0, profit=400.0, confidence=0.7
            )
        gfi = self.explainer.get_global_feature_importance()
        assert isinstance(gfi, dict)
        assert len(gfi) > 0

    def test_explanation_history_grows(self):
        initial_len = len(self.explainer.explanation_history)
        self.explainer.explain_decision(
            action=3, reward=0.5, market_features=SAMPLE_FEATURES,
            revenue=1000.0, profit=400.0, confidence=0.7
        )
        assert len(self.explainer.explanation_history) == initial_len + 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
