import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from models.bandit_algorithms import (
    ThompsonSampling,
    UCBBandit,
    EpsilonGreedy,
    BanditComparison,
)
from models.explainability import XAIPricingExplainer
from models.ml_models import ModelEnsemble
from simulation.demand_engine import (
    PricingEnvironment,
    ACTION_LABELS,
    PRICE_ACTIONS,
)
from simulation.data_generator import (
    generate_market_features,
    get_product_catalog,
    get_product_by_id,
)
from utils.serializer import to_python


class PricingService:
    """Central service orchestrating pricing intelligence, bandits and XAI."""

    def __init__(self):
        self.bandit_comparison = BanditComparison()

        self.primary_bandit = self.bandit_comparison.thompson

        self.explainer = XAIPricingExplainer()
        self.ml_ensemble = ModelEnsemble()

        self.environments: Dict[str, PricingEnvironment] = {}
        self.market_data: Dict[str, pd.DataFrame] = {}

        self.simulation_results: List[Dict] = []

        self.is_initialized = False
        self.current_step = 0

        self.total_revenue = 0.0
        self.total_profit = 0.0
        self.total_conversions = 0

        self.reward_weights = {
            "revenue": 0.35,
            "profit": 0.35,
            "conversion": 0.20,
            "churn_penalty": 0.05,
            "overpricing_penalty": 0.05,
        }

        self._shadow_ucb = UCBBandit(n_actions=7)
        self._shadow_eg = EpsilonGreedy(n_actions=7)

        self._cumulative_rewards = []
        self._cumulative_revenues = []
        self._cumulative_profits = []

        self._initialize()

    def _initialize(self):
        catalog = get_product_catalog()

        for product in catalog:
            df = generate_market_features(300, product["id"])

            self.market_data[product["id"]] = df

            env = PricingEnvironment(
                product_data={
                    "base_price": product["base_price"],
                    "cost_price": product["cost"],
                    "id": product["id"],
                    "name": product["name"],
                },
                reward_weights=self.reward_weights,
            )

            self.environments[product["id"]] = env

        first_pid = catalog[0]["id"]

        self.ml_ensemble.train_all(
            self.market_data[first_pid]
        )

        self.is_initialized = True

    def _get_market_features_at_step(
        self,
        product_id: str,
        step: int
    ) -> Dict:

        df = self.market_data.get(product_id)

        if df is None or len(df) == 0:
            return {}

        idx = step % len(df)

        row = df.iloc[idx]

        return to_python(row.to_dict())

    def _get_bandit(self, algorithm: str):

        mapping = {
            "thompson_sampling": self.primary_bandit,
            "ucb": self._shadow_ucb,
            "epsilon_greedy": self._shadow_eg,
        }

        return mapping.get(
            algorithm,
            self.primary_bandit
        )

    def run_step(
        self,
        product_id: str = "P001",
        algorithm: str = "thompson_sampling"
    ) -> Dict:

        if product_id not in self.environments:
            product_id = "P001"

        env = self.environments[product_id]

        step = self.current_step

        market_features = self._get_market_features_at_step(
            product_id,
            step
        )

        bandit = self._get_bandit(algorithm)

        action, confidence = bandit.select_action()

        if isinstance(confidence, bool):

            is_exploration = confidence

            epsilon = getattr(
                bandit,
                "epsilon",
                0.1
            )

            confidence = float(
                1.0 - epsilon
            )

        else:

            is_exploration = False

            confidence = float(
                confidence
            )

        state = env.get_state(
            market_features
        )

        reward, info = env.step(
            action,
            market_features
        )

        bandit.update(
            action,
            reward
        )

        if algorithm == "thompson_sampling":

            shadow_action_ucb, _ = self._shadow_ucb.select_action()

            shadow_reward_ucb = reward

            self._shadow_ucb.update(
                shadow_action_ucb,
                shadow_reward_ucb
            )

            shadow_action_eg, _ = self._shadow_eg.select_action()

            shadow_reward_eg = reward

            self._shadow_eg.update(
                shadow_action_eg,
                shadow_reward_eg
            )

        optimal_reward = self._calculate_optimal_reward()

        self.bandit_comparison.set_optimal_reward(
            optimal_reward
        )

        self.bandit_comparison.update_regret(
            algorithm,
            reward
        )

        explanation = self.explainer.explain_decision(
            action=action,
            reward=reward,
            market_features={
                **market_features,
                "current_price": env.current_price
            },
            revenue=float(
                info["revenue"]
            ),
            profit=float(
                info["profit"]
            ),
            confidence=confidence,
            posterior_means=self.primary_bandit
            .get_posterior_means()
            .tolist(),
        )

        revenue = float(
            info["revenue"]
        )

        profit = float(
            info["profit"]
        )

        conversion_rate = float(
            info["conversion_rate"]
        )

        reward = float(
            reward
        )

        self.total_revenue += revenue

        self.total_profit += profit

        if conversion_rate > 0.3:
            self.total_conversions += 1

        self.current_step += 1

        previous_reward = (
            self._cumulative_rewards[-1]
            if self._cumulative_rewards
            else 0.0
        )

        cumulative_reward = (
            previous_reward + reward
        )

        self._cumulative_rewards.append(
            cumulative_reward
        )

        previous_revenue = (
            self._cumulative_revenues[-1]
            if self._cumulative_revenues
            else 0.0
        )

        cumulative_revenue = (
            previous_revenue + revenue
        )

        self._cumulative_revenues.append(
            cumulative_revenue
        )

        previous_profit = (
            self._cumulative_profits[-1]
            if self._cumulative_profits
            else 0.0
        )

        cumulative_profit = (
            previous_profit + profit
        )

        self._cumulative_profits.append(
            cumulative_profit
        )

        ts_stats = to_python(
            self.primary_bandit.get_stats()
        )

        current_uncertainty = float(
            getattr(
                explanation,
                "uncertainty_score",
                0.0
            )
        )

        result = to_python({

            "step": step,

            "product_id": product_id,

            "product_name": market_features.get(
                "product_name",
                "Product"
            ),

            "algorithm": algorithm,

            "action": int(action),

            "action_label": ACTION_LABELS[action],

            "current_price": round(
                float(env.current_price),
                2
            ),

            "base_price": float(
                market_features.get(
                    "base_price",
                    100.0
                )
            ),

            "reward": round(
                reward,
                4
            ),

            "cumulative_reward": round(
                cumulative_reward,
                4
            ),

            "revenue": round(
                revenue,
                2
            ),

            "profit": round(
                profit,
                2
            ),

            "units_sold": round(
                float(info["units_sold"]),
                2
            ),

            "conversion_rate": round(
                conversion_rate,
                4
            ),

            "confidence": round(
                confidence,
                4
            ),

            "uncertainty_score": round(
                current_uncertainty,
                4
            ),

            "exploration_rate": round(
                float(
                    ts_stats.get(
                        "exploration_rate",
                        0.0
                    )
                ),
                4
            ),

            "is_exploration": bool(
                is_exploration
            ),

            "explanation":
                explanation.local_explanation,

            "business_recommendation":
                explanation.business_recommendation,

            "risk_level":
                explanation.risk_level,

            "shap_values": {
                k: round(
                    float(v),
                    4
                )
                for k, v in explanation.shap_values.items()
            },

            "feature_importance": {
                k: round(
                    float(v),
                    4
                )
                for k, v in explanation.feature_importance.items()
            },

            "key_drivers":
                explanation.key_drivers,

            "market_features": {
                k: to_python(v)
                for k, v in market_features.items()
                if k not in [
                    "timestamp",
                    "product_id",
                    "product_name",
                    "category",
                    "step"
                ]
            },

            "cumulative_revenue": round(
                cumulative_revenue,
                2
            ),

            "cumulative_profit": round(
                cumulative_profit,
                2
            ),
        })

        self.simulation_results.append(
            result
        )

        return result

    def _calculate_optimal_reward(self):

        total_counts = sum(
            self.primary_bandit.action_counts
        )

        if total_counts <= 0:
            return 0.0

        action_rewards = (
            self.primary_bandit.action_rewards
        )

        action_counts = (
            self.primary_bandit.action_counts
        )

        means = []

        for reward_sum, count in zip(
            action_rewards,
            action_counts
        ):

            if count > 0:
                means.append(
                    reward_sum / count
                )

        if not means:
            return 0.0

        return float(
            max(means)
        )

    def run_simulation(
        self,
        n_steps: int = 100,
        product_id: str = "P001",
        algorithm: str = "thompson_sampling"
    ) -> Dict:

        results = []

        for _ in range(n_steps):

            result = self.run_step(
                product_id,
                algorithm
            )

            results.append(
                result
            )

        summary = self._compute_summary(
            results,
            algorithm
        )

        return {
            "steps": results,
            "summary": summary,
            "n_steps": n_steps
        }

    def run_comparison_simulation(
        self,
        n_steps: int = 100,
        product_id: str = "P001"
    ) -> Dict:

        all_results = {}

        algorithms = [
            "thompson_sampling",
            "ucb",
            "epsilon_greedy"
        ]

        product = get_product_by_id(
            product_id
        )

        if not product:
            product = get_product_catalog()[0]

        for algorithm in algorithms:

            if algorithm == "thompson_sampling":

                bandit = ThompsonSampling(
                    n_actions=7
                )

            elif algorithm == "ucb":

                bandit = UCBBandit(
                    n_actions=7
                )

            else:

                bandit = EpsilonGreedy(
                    n_actions=7
                )

            env = PricingEnvironment(
                product_data={
                    "base_price":
                        product["base_price"],

                    "cost_price":
                        product["cost"],

                    "id":
                        product["id"],

                    "name":
                        product["name"],
                },
                reward_weights=self.reward_weights,
            )

            results = []

            cumulative_reward = 0.0
            cumulative_revenue = 0.0
            cumulative_profit = 0.0

            for step in range(n_steps):

                market_features = (
                    self._get_market_features_at_step(
                        product_id,
                        step
                    )
                )

                action, confidence = (
                    bandit.select_action()
                )

                reward, info = env.step(
                    action,
                    market_features
                )

                bandit.update(
                    action,
                    reward
                )

                reward = float(
                    reward
                )

                revenue = float(
                    info["revenue"]
                )

                profit = float(
                    info["profit"]
                )

                cumulative_reward += reward
                cumulative_revenue += revenue
                cumulative_profit += profit

                results.append({

                    "step": step,

                    "reward": round(
                        reward,
                        4
                    ),

                    "cumulative_reward": round(
                        cumulative_reward,
                        4
                    ),

                    "revenue": round(
                        revenue,
                        2
                    ),

                    "profit": round(
                        profit,
                        2
                    ),

                    "cumulative_revenue": round(
                        cumulative_revenue,
                        2
                    ),

                    "cumulative_profit": round(
                        cumulative_profit,
                        2
                    ),

                    "action": int(action),

                    "price": round(
                        float(
                            env.current_price
                        ),
                        2
                    ),
                })

            all_results[algorithm] = {

                "results":
                    results,

                "stats":
                    to_python(
                        bandit.get_stats()
                    ),

                "total_reward":
                    round(
                        cumulative_reward,
                        4
                    ),

                "total_revenue":
                    round(
                        cumulative_revenue,
                        2
                    ),

                "total_profit":
                    round(
                        cumulative_profit,
                        2
                    ),
            }

        return all_results

    def _compute_summary(
        self,
        results: List[Dict],
        algorithm: str
    ) -> Dict:

        if not results:
            return {}

        rewards = [
            r["reward"]
            for r in results
        ]

        revenues = [
            r["revenue"]
            for r in results
        ]

        profits = [
            r["profit"]
            for r in results
        ]

        conversions = [
            r["conversion_rate"]
            for r in results
        ]

        return to_python({

            "total_steps":
                len(results),

            "total_revenue":
                round(
                    sum(revenues),
                    2
                ),

            "total_profit":
                round(
                    sum(profits),
                    2
                ),

            "avg_reward":
                round(
                    float(
                        np.mean(rewards)
                    ),
                    4
                ),

            "max_reward":
                round(
                    float(
                        np.max(rewards)
                    ),
                    4
                ),

            "cumulative_reward":
                round(
                    float(
                        np.sum(rewards)
                    ),
                    4
                ),

            "avg_conversion":
                round(
                    float(
                        np.mean(conversions)
                    ),
                    4
                ),

            "algorithm":
                algorithm,

            "exploration_steps":
                sum(
                    1
                    for r in results
                    if r.get(
                        "is_exploration"
                    )
                ),

            "exploitation_steps":
                sum(
                    1
                    for r in results
                    if not r.get(
                        "is_exploration"
                    )
                ),
        })

    def get_dashboard_data(self) -> Dict:

        recent = (
            self.simulation_results[-100:]
            if self.simulation_results
            else []
        )

        ts_stats = to_python(
            self.primary_bandit.get_stats()
        )

        shadow_ucb_stats = to_python(
            self._shadow_ucb.get_stats()
        )

        shadow_eg_stats = to_python(
            self._shadow_eg.get_stats()
        )

        shadow_ucb_stats["confidence"] = round(
            max(
                0.0,
                1.0 -
                float(
                    shadow_ucb_stats.get(
                        "exploration_rate",
                        0.0
                    )
                )
            ),
            4
        )

        shadow_eg_stats["confidence"] = round(
            max(
                0.0,
                1.0 -
                float(
                    shadow_eg_stats.get(
                        "exploration_rate",
                        0.0
                    )
                )
            ),
            4
        )

        comparison = {

            "thompson_sampling": {
                **ts_stats,

                "regret_history":
                    [
                        float(x)
                        for x in
                        self.bandit_comparison
                        .regret_history[
                            "thompson_sampling"
                        ]
                    ],
            },

            "ucb": {
                **shadow_ucb_stats,

                "regret_history":
                    [
                        float(x)
                        for x in
                        self.bandit_comparison
                        .regret_history[
                            "ucb"
                        ]
                    ],
            },

            "epsilon_greedy": {
                **shadow_eg_stats,

                "regret_history":
                    [
                        float(x)
                        for x in
                        self.bandit_comparison
                        .regret_history[
                            "epsilon_greedy"
                        ]
                    ],
            },
        }

        global_fi = (
            self.explainer
            .get_global_feature_importance()
        )

        ml_metrics = to_python(
            self.ml_ensemble
            .get_model_metrics()
        )

        catalog = get_product_catalog()

        reward_history = []

        for result in self.simulation_results:

            reward_history.append({

                "step":
                    result["step"],

                "reward":
                    result["reward"],

                "cumulative_reward":
                    result["cumulative_reward"],

                "confidence":
                    result.get(
                        "confidence",
                        0
                    ),

                "uncertainty":
                    result.get(
                        "uncertainty_score",
                        0
                    ),

                "exploration_rate":
                    result.get(
                        "exploration_rate",
                        0
                    ),
            })

        revenue_trend = []

        for result in self.simulation_results:

            revenue_trend.append({

                "step":
                    result["step"],

                "revenue":
                    result["revenue"],

                "profit":
                    result["profit"],

                "reward":
                    result["reward"],

                "cumulative_reward":
                    result["cumulative_reward"],

                "cumulative_revenue":
                    result["cumulative_revenue"],

                "cumulative_profit":
                    result["cumulative_profit"],
            })

        from collections import Counter

        action_distribution = Counter(
            r["action"]
            for r in self.simulation_results
        )

        action_dist_labeled = {
            ACTION_LABELS[k]: v
            for k, v in action_distribution.items()
        }

        confidence = float(
            ts_stats.get(
                "confidence",
                0
            )
        )

        total_steps = self.current_step

        progress = min(
            100.0,
            round(
                confidence * 100 *
                min(
                    1.0,
                    total_steps / 50
                ),
                1
            )
        )

        regret_history = {

            algorithm: [
                float(value)
                for value in values
            ]

            for algorithm, values
            in self.bandit_comparison
            .regret_history.items()
        }

        return to_python({

            "executive": {

                "total_revenue":
                    round(
                        self.total_revenue,
                        2
                    ),

                "total_profit":
                    round(
                        self.total_profit,
                        2
                    ),

                "total_steps":
                    self.current_step,

                "avg_conversion":
                    round(
                        float(
                            np.mean([
                                r[
                                    "conversion_rate"
                                ]
                                for r in recent
                            ])
                        )
                        if recent
                        else 0,
                        4
                    ),

                "learning_progress":
                    progress,

                "best_action":
                    ACTION_LABELS.get(
                        ts_stats.get(
                            "best_action",
                            3
                        ),
                        "Keep Current"
                    ),

                "exploration_rate":
                    round(
                        float(
                            ts_stats.get(
                                "exploration_rate",
                                1.0
                            )
                        ),
                        4
                    ),

                "exploitation_rate":
                    round(
                        float(
                            ts_stats.get(
                                "exploitation_rate",
                                0.0
                            )
                        ),
                        4
                    ),

                "confidence":
                    round(
                        confidence,
                        4
                    ),

                "avg_reward":
                    round(
                        float(
                            ts_stats.get(
                                "avg_reward",
                                0
                            )
                        ),
                        4
                    ),
            },

            "bandit_stats":
                ts_stats,

            "comparison":
                comparison,

            "recent_results":
                [
                    to_python(r)
                    for r in recent
                ],

            "reward_history":
                reward_history,

            "revenue_trend":
                revenue_trend,

            "action_distribution":
                action_dist_labeled,

            "global_feature_importance":
                global_fi,

            "ml_metrics":
                ml_metrics,

            "product_catalog":
                catalog,

            "reward_weights":
                self.reward_weights,

            "regret":
                regret_history,

            "uncertainty_history":
                [
                    {
                        "step":
                            r["step"],

                        "confidence":
                            r.get(
                                "confidence",
                                0
                            ),

                        "uncertainty":
                            r.get(
                                "uncertainty_score",
                                0
                            ),

                        "exploration_rate":
                            r.get(
                                "exploration_rate",
                                0
                            ),
                    }

                    for r
                    in self.simulation_results
                ],
        })

    def get_product_dashboard(
        self,
        product_id: str
    ) -> Dict:

        product_results = [
            r
            for r in self.simulation_results
            if r.get(
                "product_id"
            ) == product_id
        ]

        product = get_product_by_id(
            product_id
        )

        env = self.environments.get(
            product_id
        )

        if not product or not env:
            return {}

        return to_python({

            "product":
                product,

            "current_price":
                round(
                    float(
                        env.current_price
                    ),
                    2
                ),

            "results":
                [
                    to_python(r)
                    for r
                    in product_results[-30:]
                ],

            "step_count":
                env.step_count,
        })

    def update_reward_weights(
        self,
        weights: Dict
    ) -> Dict:

        self.reward_weights.update(
            weights
        )

        for env in self.environments.values():

            env.reward_weights = (
                self.reward_weights
            )

        return self.reward_weights

    def reset_simulation(
        self,
        product_id: Optional[str] = None
    ):

        if product_id:

            if product_id in self.environments:

                self.environments[
                    product_id
                ].reset()

        else:

            for env in self.environments.values():

                env.reset()

            self.bandit_comparison = (
                BanditComparison()
            )

            self.primary_bandit = (
                self.bandit_comparison.thompson
            )

            self._shadow_ucb = (
                UCBBandit(
                    n_actions=7
                )
            )

            self._shadow_eg = (
                EpsilonGreedy(
                    n_actions=7
                )
            )

            self.simulation_results = []

            self.current_step = 0

            self.total_revenue = 0.0

            self.total_profit = 0.0

            self.total_conversions = 0

            self._cumulative_rewards = []

            self._cumulative_revenues = []

            self._cumulative_profits = []

            self.explainer = (
                XAIPricingExplainer()
            )


_service_instance = None


def get_pricing_service() -> PricingService:

    global _service_instance

    if _service_instance is None:

        _service_instance = (
            PricingService()
        )

    return _service_instance