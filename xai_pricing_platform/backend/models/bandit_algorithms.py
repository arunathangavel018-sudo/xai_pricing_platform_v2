import numpy as np
from typing import List, Tuple, Dict


N_ACTIONS = 7


class EpsilonGreedy:
    """Epsilon-Greedy Multi-Armed Bandit."""

    def __init__(
        self,
        n_actions: int = N_ACTIONS,
        epsilon: float = 0.15,
        epsilon_decay: float = 0.995,
        min_epsilon: float = 0.01
    ):
        self.n_actions = n_actions
        self.initial_epsilon = epsilon
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        self.action_counts = np.zeros(n_actions)
        self.action_rewards = np.zeros(n_actions)
        self.q_values = np.zeros(n_actions)

        self.total_steps = 0
        self.cumulative_reward = 0.0

        self.reward_history = []
        self.exploration_history = []
        self.exploitation_history = []

        self.name = "Epsilon-Greedy"

    def select_action(self) -> Tuple[int, bool]:
        self.total_steps += 1

        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions), True

        return int(np.argmax(self.q_values)), False

    def update(self, action: int, reward: float):
        self.action_counts[action] += 1
        self.action_rewards[action] += reward

        n = self.action_counts[action]

        self.q_values[action] += (
            reward - self.q_values[action]
        ) / n

        self.cumulative_reward += reward

        self.reward_history.append(
            float(self.cumulative_reward)
        )

        self.exploration_history.append(
            float(self.epsilon)
        )

        self.exploitation_history.append(
            float(1.0 - self.epsilon)
        )

        self.epsilon = max(
            self.min_epsilon,
            self.epsilon * self.epsilon_decay
        )

    def get_stats(self) -> Dict:
        total = self.action_counts.sum()

        exploration_rate = self.epsilon
        exploitation_rate = 1.0 - self.epsilon

        return {
            "name": self.name,
            "epsilon": round(float(self.epsilon), 4),
            "exploration_rate": round(float(exploration_rate), 4),
            "exploitation_rate": round(float(exploitation_rate), 4),

            "q_values": self.q_values.tolist(),
            "action_counts": self.action_counts.tolist(),

            "cumulative_reward": round(
                float(self.cumulative_reward), 4
            ),

            "avg_reward": round(
                float(
                    self.cumulative_reward
                    / max(self.total_steps, 1)
                ),
                4
            ),

            "total_steps": self.total_steps,

            "best_action": int(
                np.argmax(self.q_values)
            ),

            "reward_history": [
                round(float(x), 4)
                for x in self.reward_history
            ],

            "exploration_history": [
                round(float(x), 4)
                for x in self.exploration_history
            ],

            "exploitation_history": [
                round(float(x), 4)
                for x in self.exploitation_history
            ],
        }

    def reset(self):
        self.__init__(
            self.n_actions,
            self.initial_epsilon,
            self.epsilon_decay,
            self.min_epsilon
        )


class UCBBandit:
    """Upper Confidence Bound Multi-Armed Bandit."""

    def __init__(
        self,
        n_actions: int = N_ACTIONS,
        c: float = 2.0
    ):
        self.n_actions = n_actions
        self.c = c

        self.action_counts = np.zeros(n_actions)
        self.action_rewards = np.zeros(n_actions)
        self.q_values = np.zeros(n_actions)

        self.total_steps = 0
        self.cumulative_reward = 0.0

        self.reward_history = []
        self.exploration_history = []
        self.exploitation_history = []
        self.ucb_history = []

        self.name = "UCB"

    def select_action(self) -> Tuple[int, bool]:
        self.total_steps += 1

        for action in range(self.n_actions):
            if self.action_counts[action] == 0:
                return action, True

        ucb_values = (
            self.q_values
            + self.c
            * np.sqrt(
                np.log(max(self.total_steps, 1))
                / (self.action_counts + 1e-10)
            )
        )

        self.ucb_history.append(
            ucb_values.tolist()
        )

        return int(np.argmax(ucb_values)), False

    def update(self, action: int, reward: float):
        self.action_counts[action] += 1
        self.action_rewards[action] += reward

        n = self.action_counts[action]

        self.q_values[action] += (
            reward - self.q_values[action]
        ) / n

        self.cumulative_reward += reward

        self.reward_history.append(
            float(self.cumulative_reward)
        )

        exploration_rate = self.get_exploration_rate()

        self.exploration_history.append(
            float(exploration_rate)
        )

        self.exploitation_history.append(
            float(1.0 - exploration_rate)
        )

    def get_exploration_rate(self) -> float:
        if self.total_steps == 0:
            return 1.0

        unexplored_or_low_count = np.sum(
            self.action_counts <= 2
        )

        return float(
            np.clip(
                unexplored_or_low_count
                / self.n_actions,
                0.0,
                1.0
            )
        )

    def get_stats(self) -> Dict:
        exploration_rate = self.get_exploration_rate()

        return {
            "name": self.name,
            "c_parameter": self.c,

            "exploration_rate": round(
                float(exploration_rate), 4
            ),

            "exploitation_rate": round(
                float(1.0 - exploration_rate), 4
            ),

            "q_values": self.q_values.tolist(),

            "action_counts": self.action_counts.tolist(),

            "cumulative_reward": round(
                float(self.cumulative_reward), 4
            ),

            "avg_reward": round(
                float(
                    self.cumulative_reward
                    / max(self.total_steps, 1)
                ),
                4
            ),

            "total_steps": self.total_steps,

            "best_action": int(
                np.argmax(self.q_values)
            ),

            "reward_history": [
                round(float(x), 4)
                for x in self.reward_history
            ],

            "exploration_history": [
                round(float(x), 4)
                for x in self.exploration_history
            ],

            "exploitation_history": [
                round(float(x), 4)
                for x in self.exploitation_history
            ],

            "ucb_history": self.ucb_history,
        }

    def reset(self):
        self.__init__(
            self.n_actions,
            self.c
        )


class ThompsonSampling:
    """Thompson Sampling - Bayesian Multi-Armed Bandit."""

    def __init__(
        self,
        n_actions: int = N_ACTIONS,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0
    ):
        self.n_actions = n_actions

        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta

        self.alpha = (
            np.ones(n_actions)
            * prior_alpha
        )

        self.beta = (
            np.ones(n_actions)
            * prior_beta
        )

        self.action_counts = np.zeros(n_actions)
        self.action_rewards = np.zeros(n_actions)

        self.total_steps = 0
        self.cumulative_reward = 0.0

        self.reward_history = []
        self.confidence_history = []
        self.exploration_history = []
        self.exploitation_history = []
        self.uncertainty_history = []

        self.sampled_values_history = []

        self.name = "Thompson Sampling"
        self.is_primary = True

    def select_action(self) -> Tuple[int, float]:
        """Sample from Beta posterior and select the best action."""

        self.total_steps += 1

        sampled_values = np.random.beta(
            self.alpha,
            self.beta
        )

        self.sampled_values_history.append(
            sampled_values.tolist()
        )

        action = int(
            np.argmax(sampled_values)
        )

        confidence = self._get_confidence()

        return action, confidence

    def update(
        self,
        action: int,
        reward: float
    ):
        """Update the Beta posterior using normalized reward."""

        self.action_counts[action] += 1

        self.action_rewards[action] += reward

        self.cumulative_reward += reward

        normalized_reward = (
            (reward + 1.0) / 3.0
        )

        normalized_reward = float(
            np.clip(
                normalized_reward,
                0.01,
                0.99
            )
        )

        self.alpha[action] += (
            normalized_reward
        )

        self.beta[action] += (
            1.0 - normalized_reward
        )

        confidence = self._get_confidence()

        uncertainty = float(
            np.mean(
                self.get_posterior_stds()
            )
        )

        exploration = self.get_exploration_rate()

        self.reward_history.append(
            float(self.cumulative_reward)
        )

        self.confidence_history.append(
            float(confidence)
        )

        self.uncertainty_history.append(
            float(uncertainty)
        )

        self.exploration_history.append(
            float(exploration)
        )

        self.exploitation_history.append(
            float(1.0 - exploration)
        )

    def _get_confidence(self) -> float:
        """Calculate posterior confidence."""

        total_observations = (
            self.alpha
            + self.beta
            - 2 * self.prior_alpha
        )

        concentrations = (
            total_observations
            / (total_observations + 10.0)
        )

        return float(
            np.clip(
                np.mean(concentrations),
                0.0,
                1.0
            )
        )

    def get_posterior_means(self) -> np.ndarray:
        return (
            self.alpha
            / (self.alpha + self.beta)
        )

    def get_posterior_stds(self) -> np.ndarray:
        a = self.alpha
        b = self.beta

        return np.sqrt(
            (
                a * b
            )
            /
            (
                (a + b) ** 2
                * (a + b + 1)
            )
        )

    def get_confidence_interval(
        self,
        action: int,
        ci: float = 0.95
    ) -> Tuple[float, float]:

        from scipy import stats as scipy_stats

        a = self.alpha[action]
        b = self.beta[action]

        lower = scipy_stats.beta.ppf(
            (1.0 - ci) / 2.0,
            a,
            b
        )

        upper = scipy_stats.beta.ppf(
            1.0 - (1.0 - ci) / 2.0,
            a,
            b
        )

        return (
            float(lower),
            float(upper)
        )

    def get_uncertainty_scores(self) -> List[float]:
        stds = self.get_posterior_stds()

        return [
            round(
                float(
                    np.clip(
                        s * 4.0,
                        0.0,
                        1.0
                    )
                ),
                4
            )
            for s in stds
        ]

    def get_exploration_rate(self) -> float:
        stds = self.get_posterior_stds()

        average_uncertainty = float(
            np.mean(stds)
        )

        return float(
            np.clip(
                average_uncertainty * 8.0,
                0.01,
                1.0
            )
        )

    def get_stats(self) -> Dict:
        means = self.get_posterior_means()
        stds = self.get_posterior_stds()

        exploration = (
            self.get_exploration_rate()
        )

        return {
            "name": self.name,

            "is_primary": True,

            "alpha": [
                round(float(x), 4)
                for x in self.alpha
            ],

            "beta": [
                round(float(x), 4)
                for x in self.beta
            ],

            "posterior_means": [
                round(float(x), 4)
                for x in means
            ],

            "posterior_stds": [
                round(float(x), 4)
                for x in stds
            ],

            "uncertainty_scores":
                self.get_uncertainty_scores(),

            "exploration_rate": round(
                float(exploration),
                4
            ),

            "exploitation_rate": round(
                float(1.0 - exploration),
                4
            ),

            "action_counts": [
                int(x)
                for x in self.action_counts
            ],

            "cumulative_reward": round(
                float(self.cumulative_reward),
                4
            ),

            "avg_reward": round(
                float(
                    self.cumulative_reward
                    / max(self.total_steps, 1)
                ),
                4
            ),

            "total_steps":
                int(self.total_steps),

            "best_action": int(
                np.argmax(means)
            ),

            "confidence": round(
                float(self._get_confidence()),
                4
            ),

            "reward_history": [
                round(float(x), 4)
                for x in self.reward_history
            ],

            "confidence_history": [
                round(float(x), 4)
                for x in self.confidence_history
            ],

            "exploration_history": [
                round(float(x), 4)
                for x in self.exploration_history
            ],

            "exploitation_history": [
                round(float(x), 4)
                for x in self.exploitation_history
            ],

            "uncertainty_history": [
                round(float(x), 6)
                for x in self.uncertainty_history
            ],

            "sampled_values_history":
                self.sampled_values_history,
        }

    def reset(self):
        self.__init__(
            self.n_actions,
            self.prior_alpha,
            self.prior_beta
        )


class BanditComparison:
    """Framework for comparing all three bandit algorithms."""

    def __init__(self):
        self.thompson = ThompsonSampling()
        self.ucb = UCBBandit()
        self.epsilon_greedy = EpsilonGreedy()

        self.algorithms = {
            "thompson_sampling": self.thompson,
            "ucb": self.ucb,
            "epsilon_greedy": self.epsilon_greedy,
        }

        self.regret_history = {
            name: []
            for name in self.algorithms
        }

        self.optimal_reward = 0.0

    def set_optimal_reward(
        self,
        optimal: float
    ):
        self.optimal_reward = float(
            optimal
        )

    def update_regret(
        self,
        algo_name: str,
        reward: float
    ):
        if algo_name not in self.regret_history:
            return

        previous_regret = (
            self.regret_history[algo_name][-1]
            if self.regret_history[algo_name]
            else 0.0
        )

        instantaneous_regret = max(
            0.0,
            self.optimal_reward - reward
        )

        cumulative_regret = (
            previous_regret
            + instantaneous_regret
        )

        self.regret_history[algo_name].append(
            round(
                float(cumulative_regret),
                4
            )
        )

    def get_comparison_stats(self) -> Dict:
        stats = {}

        for name, algorithm in self.algorithms.items():

            algorithm_stats = (
                algorithm.get_stats()
            )

            algorithm_stats[
                "regret_history"
            ] = [
                round(float(x), 4)
                for x in self.regret_history[name]
            ]

            stats[name] = algorithm_stats

        return stats

    def reset(self):
        self.thompson.reset()
        self.ucb.reset()
        self.epsilon_greedy.reset()

        self.regret_history = {
            name: []
            for name in self.algorithms
        }

        self.optimal_reward = 0.0
