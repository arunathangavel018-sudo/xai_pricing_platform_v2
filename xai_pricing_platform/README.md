# XAI Dynamic Pricing Intelligence Platform

**Explainable AI-Based Dynamic Decision Intelligence System for Adaptive Pricing Optimization Using Multi-Armed Bandit Learning**

> MSc Applied Data Science Project | Thompson Sampling · XAI · Bayesian Uncertainty · RL

---

## 🚀 Quick Start (VS Code — 2 Terminals)

### Prerequisites
- Python 3.9+ 
- Node.js 18+
- npm or yarn

---

### Terminal 1 — Backend (FastAPI)

```bash
cd backend
pip install -r requirements.txt
python main.py
```

Backend runs at: **http://localhost:8000**  
API docs: **http://localhost:8000/docs**

---

### Terminal 2 — Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

Dashboard runs at: **http://localhost:5173**

---

## 📁 Project Structure

```
xai_pricing_platform/
├── backend/
│   ├── main.py                   # FastAPI application
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── .env
│   ├── models/
│   │   ├── bandit_algorithms.py  # Thompson Sampling, UCB, ε-Greedy
│   │   ├── explainability.py     # SHAP, Feature Importance, XAI
│   │   └── ml_models.py          # RF, GBM, XGBoost, Ridge
│   ├── services/
│   │   └── pricing_service.py    # Core orchestration service
│   ├── simulation/
│   │   ├── demand_engine.py      # Demand simulation, pricing env
│   │   └── data_generator.py     # Synthetic market features
│   ├── database/
│   │   └── db.py                 # SQLAlchemy models + SQLite
│   └── analytics/
├── frontend/
│   ├── src/
│   │   ├── App.jsx               # Router, sidebar, header
│   │   ├── pages/
│   │   │   ├── ExecutivePage.jsx # KPIs, revenue trends
│   │   │   ├── PricingPage.jsx   # Price history, Thompson posterior
│   │   │   ├── RLPage.jsx        # Learning curves, regret, comparison
│   │   │   ├── ExplainabilityPage.jsx  # SHAP, XAI cards
│   │   │   ├── UncertaintyPage.jsx     # CI, confidence gauges
│   │   │   ├── MarketPage.jsx    # Competitor, seasonal, trends
│   │   │   └── SettingsPage.jsx  # Reward weights, model metrics
│   │   ├── components/
│   │   │   └── Charts.jsx        # Recharts components
│   │   ├── utils/
│   │   │   └── api.js            # Axios API client
│   │   └── styles/
│   │       └── globals.css       # Glassmorphism dark theme
│   └── package.json
├── tests/
│   ├── unit/
│   │   ├── test_bandits.py
│   │   ├── test_demand.py
│   │   └── test_explainability.py
│   └── integration/
├── deployment/
│   └── docker-compose.yml
├── docs/
│   └── dissertation.md
└── README.md
```

---

## 🎯 Platform Features

### 1. Multi-Armed Bandit Algorithms
| Algorithm | Type | Status |
|-----------|------|--------|
| **Thompson Sampling** | Bayesian MAB | ✅ Primary |
| Upper Confidence Bound | Frequentist | ✅ Available |
| Epsilon-Greedy | Heuristic | ✅ Available |

### 2. 7 Pricing Actions
| Action | Change |
|--------|--------|
| 0 | Decrease 15% |
| 1 | Decrease 10% |
| 2 | Decrease 5% |
| 3 | Keep Current |
| 4 | Increase 5% |
| 5 | Increase 10% |
| 6 | Increase 15% |

### 3. Explainable AI
- **Local Explanations**: SHAP-style perturbation values per decision
- **Global Explanations**: Aggregated feature importance
- **Business Language**: Natural language recommendations
- **Risk Assessment**: Low / Medium / High per action

### 4. Uncertainty Estimation
- Beta posterior distributions per action
- 95% Confidence intervals
- Exploration vs exploitation tracking
- Real-time confidence gauges

### 5. Synthetic Market Features
| Feature | Description |
|---------|-------------|
| Competitor Price | Market competitor pricing with drift |
| Customer Sensitivity | Beta-distributed price sensitivity |
| Demand Elasticity | Price elasticity of demand |
| Seasonal Factor | Annual harmonic demand cycles |
| Market Trend Index | Bull/bear market indicator |
| Popularity Score | Exponentially smoothed popularity |
| Economic Score | Macroeconomic conditions |
| Inventory Pressure | Liquidation urgency index |
| Promotion Impact | Campaign multiplier |
| Historical Demand | Rolling average demand |

---

## 🧪 Running Tests

```bash
cd backend
pip install pytest pytest-asyncio
pytest ../tests/unit/ -v
```

---

## 🐳 Docker Deployment

```bash
cd deployment
docker-compose up --build
```

---

## 📊 Dashboard Modules

| Module | URL | Description |
|--------|-----|-------------|
| Executive | `/` | KPIs, revenue, action distribution |
| Pricing Intel | `/pricing` | Price history, Thompson posterior |
| RL Dashboard | `/rl` | Learning curves, regret, comparison |
| Explainability | `/explainability` | SHAP values, XAI cards |
| Uncertainty | `/uncertainty` | CI, confidence gauges, radar |
| Market Intel | `/market` | Competitor, seasonal, demand trends |
| Settings | `/settings` | Reward weights, model metrics |

---

## 🔬 Reward Function

```
R = w₁·Revenue_Score + w₂·Profit_Score + w₃·Conversion_Score
    - w₄·Churn_Penalty - w₅·Overpricing_Penalty

Default weights: w₁=0.35, w₂=0.35, w₃=0.20, w₄=0.05, w₅=0.05
```

Adjustable in real-time via the Settings dashboard.

---

## 📚 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | System health |
| POST | `/api/simulation/step` | Run single step |
| POST | `/api/simulation/run` | Run N steps |
| POST | `/api/simulation/compare` | Compare all 3 algorithms |
| GET | `/api/dashboard` | Full dashboard data |
| GET | `/api/dashboard/explainability` | XAI data |
| GET | `/api/dashboard/uncertainty` | Uncertainty metrics |
| GET | `/api/bandits/thompson/posterior` | Beta posteriors |
| PUT | `/api/settings/reward-weights` | Update weights |

Full interactive docs: **http://localhost:8000/docs**

---

## 📖 Academic Context

**Research Question**: Can Multi-Armed Bandit algorithms with Bayesian Thompson Sampling learn optimal pricing strategies while providing explainable, trustworthy decisions?

**Novelty**:
1. First integration of Thompson Sampling + SHAP-based XAI for pricing
2. Real-time Bayesian uncertainty quantification per pricing action
3. Business-oriented natural language decision explanations
4. Dynamic reward function with configurable business objectives

**Keywords**: Reinforcement Learning, Multi-Armed Bandit, Thompson Sampling, Explainable AI, SHAP, Dynamic Pricing, Decision Intelligence, Bayesian Optimization

---

## 📝 Citation

```bibtex
@mastersthesis{xai_pricing_2024,
  title={Explainable AI-Based Dynamic Pricing Using Multi-Armed Bandit Learning},
  author={[Author Name]},
  year={2024},
  school={[University]},
  type={MSc Applied Data Science Dissertation}
}
```
