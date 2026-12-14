"""Unit tests for Multi-Armed Bandit algorithms."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'backend'))

import pytest
import numpy as np
from models.bandit_algorithms import ThompsonSampling, UCBBandit, EpsilonGreedy, BanditComparison


class TestThompsonSampling:
    def setup_method(self):
        self.ts = ThompsonSampling(n_actions=7)

    def test_initialization(self):
        assert len(self.ts.alpha) == 7
        assert len(self.ts.beta) == 7
        assert all(a == 1.0 for a in self.ts.alpha)
        assert all(b == 1.0 for b in self.ts.beta)
        assert self.ts.is_primary is True

    def test_select_action_returns_valid(self):
        action, confidence = self.ts.select_action()
        assert 0 <= action < 7
        assert 0 <= confidence <= 1

    def test_update_changes_parameters(self):
        action, _ = self.ts.select_action()
        old_alpha = self.ts.alpha[action]
        self.ts.update(action, reward=0.8)
        assert self.ts.alpha[action] > old_alpha

    def test_cumulative_reward_increases(self):
        for _ in range(20):
            action, _ = self.ts.select_action()
            self.ts.update(action, reward=0.5)
        assert self.ts.cumulative_reward > 0

    def test_posterior_means_valid(self):
        for _ in range(30):
            a, _ = self.ts.select_action()
            self.ts.update(a, 0.6)
        means = self.ts.get_posterior_means()
        assert len(means) == 7
        assert all(0 <= m <= 1 for m in means)

    def test_get_stats(self):
        stats = self.ts.get_stats()
        assert 'posterior_means' in stats
        assert 'confidence' in stats
        assert 'best_action' in stats
        assert stats['name'] == 'Thompson Sampling'

    def test_reset(self):
        for _ in range(10):
            a, _ = self.ts.select_action()
            self.ts.update(a, 0.5)
        self.ts.reset()
        assert self.ts.cumulative_reward == 0
        assert self.ts.total_steps == 0

    def test_confidence_interval(self):
        for _ in range(20):
            a, _ = self.ts.select_action()
            self.ts.update(a, 0.5)
        lo, hi = self.ts.get_confidence_interval(0)
        assert lo < hi
        assert 0 <= lo <= 1
        assert 0 <= hi <= 1


class TestUCBBandit:
    def setup_method(self):
        self.ucb = UCBBandit(n_actions=7, c=2.0)

    def test_initialization(self):
        assert len(self.ucb.action_counts) == 7
        assert all(c == 0 for c in self.ucb.action_counts)

    def test_explores_each_action_first(self):
        seen = set()
        for _ in range(14):
            action, _ = self.ucb.select_action()
            self.ucb.update(action, 0.5)
            seen.add(action)
        assert len(seen) == 7

    def test_select_action_valid(self):
        action, _ = self.ucb.select_action()
        assert 0 <= action < 7

    def test_get_stats(self):
        for _ in range(10):
            a, _ = self.ucb.select_action()
            self.ucb.update(a, 0.4)
        stats = self.ucb.get_stats()
        assert stats['name'] == 'UCB'
        assert 'q_values' in stats


class TestEpsilonGreedy:
    def setup_method(self):
        self.eg = EpsilonGreedy(n_actions=7, epsilon=0.3)

    def test_initialization(self):
        assert self.eg.epsilon == 0.3
        assert len(self.eg.q_values) == 7

    def test_epsilon_decays(self):
        initial_eps = self.eg.epsilon
        for _ in range(50):
            a, _ = self.eg.select_action()
            self.eg.update(a, 0.5)
        assert self.eg.epsilon < initial_eps

    def test_exploitation_chooses_best(self):
        # Force a clear best action
        self.eg.q_values[3] = 1.0
        self.eg.epsilon = 0.0  # Pure exploitation
        action, _ = self.eg.select_action()
        assert action == 3


class TestBanditComparison:
    def setup_method(self):
        self.comp = BanditComparison()

    def test_has_all_algorithms(self):
        assert 'thompson_sampling' in self.comp.algorithms
        assert 'ucb' in self.comp.algorithms
        assert 'epsilon_greedy' in self.comp.algorithms

    def test_get_comparison_stats(self):
        stats = self.comp.get_comparison_stats()
        assert len(stats) == 3
        for key in ['thompson_sampling', 'ucb', 'epsilon_greedy']:
            assert key in stats

    def test_regret_updates(self):
        self.comp.set_optimal_reward(1.0)
        self.comp.update_regret('thompson_sampling', 0.5)
        assert len(self.comp.regret_history['thompson_sampling']) == 1
        assert self.comp.regret_history['thompson_sampling'][0] == 0.5


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
