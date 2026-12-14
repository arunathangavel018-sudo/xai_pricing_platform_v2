import React, { useState, useEffect } from 'react'
import { Settings, RefreshCw, Save, CheckCircle, AlertTriangle } from 'lucide-react'
import { SectionHeader, LoadingSpinner, ErrorCard } from '../components/Charts'
import { apiService } from '../utils/api'

function safeNum(v, d = 4) { const n = parseFloat(v); return isNaN(n) ? 0 : parseFloat(n.toFixed(d)) }

export default function SettingsPage() {
  const [weights, setWeights] = useState({
    revenue: 0.35, profit: 0.35, conversion: 0.20,
    churn_penalty: 0.05, overpricing_penalty: 0.05
  })
  const [modelMetrics, setModelMetrics] = useState(null)
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [saved, setSaved] = useState(false)
  const [error, setError] = useState(null)

  useEffect(() => { load() }, [])

  const load = async () => {
    setLoading(true)
    try {
      const [w, m] = await Promise.all([
        apiService.getRewardWeights(),
        apiService.getModelMetrics(),
      ])
      if (w && typeof w === 'object') {
        setWeights({
          revenue: safeNum(w.revenue, 2),
          profit: safeNum(w.profit, 2),
          conversion: safeNum(w.conversion, 2),
          churn_penalty: safeNum(w.churn_penalty, 2),
          overpricing_penalty: safeNum(w.overpricing_penalty, 2),
        })
      }
      setModelMetrics(m)
      setError(null)
    } catch (e) {
      setError('Failed to load settings.')
    } finally { setLoading(false) }
  }

  const handleSave = async () => {
    setSaving(true)
    try {
      await apiService.updateRewardWeights(weights)
      setSaved(true)
      setTimeout(() => setSaved(false), 3000)
    } catch (e) {
      console.error(e)
    } finally { setSaving(false) }
  }

  const handleReset = async () => {
    if (!window.confirm('Reset ALL simulation data? This clears all learned parameters.')) return
    try {
      await apiService.resetSimulation()
      alert('Simulation reset successfully. Go to Executive page and run steps.')
    } catch (e) {
      alert('Reset failed. Check backend connection.')
    }
  }

  const WEIGHT_CONFIG = [
    { key: 'revenue', label: 'Revenue Weight', color: '#00d4ff', desc: 'Optimize for total revenue generation' },
    { key: 'profit', label: 'Profit Weight', color: '#00ff88', desc: 'Optimize for profit margins' },
    { key: 'conversion', label: 'Conversion Weight', color: '#7c3aed', desc: 'Optimize for customer conversion rate' },
    { key: 'churn_penalty', label: 'Churn Penalty', color: '#ff006e', desc: 'Penalty for prices that cause churn (>20% above base)' },
    { key: 'overpricing_penalty', label: 'Overpricing Penalty', color: '#ffa500', desc: 'Penalty for excessive price increases (>30% above base)' },
  ]

  const positiveSum = safeNum((weights.revenue || 0) + (weights.profit || 0) + (weights.conversion || 0), 2)
  const sumWarning = positiveSum > 1.05 || positiveSum < 0.85

  if (loading) return <LoadingSpinner text="Loading settings..." />
  if (error) return <ErrorCard message={error} />

  return (
    <div className="space-y-6">
      <SectionHeader title="Platform Settings" subtitle="Configure reward function weights and inspect ML model metrics" icon={Settings} color="#64748b" />

      {/* Reward Function */}
      <div className="glass-card p-5">
        <div className="flex items-center justify-between mb-2">
          <div>
            <div className="text-sm font-semibold text-gray-300">Reward Function Weights</div>
            <div className="text-xs text-gray-500 mt-1 font-mono">
              R = w₁·Revenue + w₂·Profit + w₃·Conversion − w₄·Churn − w₅·Overpricing
            </div>
          </div>
          {saved && (
            <div className="flex items-center gap-2 text-green-400 text-sm">
              <CheckCircle size={16} /> Applied!
            </div>
          )}
        </div>

        <div className="space-y-5 mt-5">
          {WEIGHT_CONFIG.map(({ key, label, color, desc }) => (
            <div key={key}>
              <div className="flex justify-between text-xs mb-2">
                <div>
                  <span className="font-semibold" style={{ color }}>{label}</span>
                  <span className="text-gray-600 ml-2">— {desc}</span>
                </div>
                <span className="font-bold text-sm" style={{ color }}>{safeNum(weights[key] || 0, 2)}</span>
              </div>
              <input
                type="range" min="0" max="0.7" step="0.01"
                value={weights[key] || 0}
                onChange={e => setWeights(prev => ({ ...prev, [key]: safeNum(parseFloat(e.target.value), 2) }))}
                className="w-full h-2 rounded-full appearance-none cursor-pointer"
                style={{
                  background: `linear-gradient(90deg, ${color} 0%, ${color} ${((weights[key] || 0) / 0.7) * 100}%, rgba(255,255,255,0.08) ${((weights[key] || 0) / 0.7) * 100}%)`
                }}
              />
            </div>
          ))}
        </div>

        <div className="flex items-center justify-between mt-6 pt-4 border-t border-white/5">
          <div className="text-xs">
            <span className="text-gray-500">Positive weights sum: </span>
            <span className={sumWarning ? 'text-yellow-400 font-bold' : 'text-green-400 font-bold'}>{positiveSum}</span>
            {sumWarning && (
              <span className="text-yellow-400 ml-2 flex items-center gap-1 inline-flex">
                <AlertTriangle size={12} /> Recommended total ~1.0
              </span>
            )}
          </div>
          <button onClick={handleSave} disabled={saving} className="btn-primary flex items-center gap-2">
            <Save size={14} />{saving ? 'Applying...' : 'Apply Weights'}
          </button>
        </div>
      </div>

      {/* ML Model Metrics */}
      {modelMetrics && (
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">ML Model Performance Metrics</div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {/* Demand Model */}
            <div className="p-4 rounded-lg" style={{ background: 'rgba(0,212,255,0.05)', border: '1px solid rgba(0,212,255,0.15)' }}>
              <div className="text-cyan-400 font-semibold text-sm mb-3 flex items-center justify-between">
                <span>Demand Prediction Model</span>
                <span className="text-xs px-2 py-0.5 rounded" style={{ background: 'rgba(0,212,255,0.1)', color: '#00d4ff' }}>
                  Best: {modelMetrics.demand_model?.name || 'random_forest'}
                </span>
              </div>

              {/* Model comparison */}
              <div className="grid grid-cols-2 gap-2 mb-4">
                {Object.entries(modelMetrics.demand_model?.metrics || {}).map(([algo, m]) => {
                  const labels = { linear: 'Ridge', random_forest: 'Random Forest', gradient_boost: 'GBM', xgboost: 'XGBoost' }
                  const r2 = safeNum(m?.r2, 3)
                  const rmse = safeNum(m?.rmse, 2)
                  const isBest = algo === modelMetrics.demand_model?.name
                  return (
                    <div key={algo} className="p-2 rounded text-center"
                      style={{ background: isBest ? 'rgba(0,255,136,0.08)' : 'rgba(255,255,255,0.03)',
                               border: `1px solid ${isBest ? 'rgba(0,255,136,0.3)' : 'rgba(255,255,255,0.06)'}` }}>
                      <div className="text-xs font-medium" style={{ color: isBest ? '#00ff88' : '#64748b' }}>{labels[algo] || algo}</div>
                      <div className="text-xs text-cyan-400 mt-1">R²={r2}</div>
                      <div className="text-xs text-gray-600">RMSE={rmse}</div>
                      {isBest && <div className="text-xs text-green-400">★ Best</div>}
                    </div>
                  )
                })}
              </div>

              {/* Feature importance */}
              {modelMetrics.demand_model?.feature_importances && (
                <div>
                  <div className="text-xs text-gray-500 mb-2">Feature Importances (Best Model)</div>
                  {Object.entries(modelMetrics.demand_model.feature_importances)
                    .sort((a, b) => b[1] - a[1]).slice(0, 6)
                    .map(([feat, imp], i) => (
                      <div key={i} className="mb-1.5">
                        <div className="flex justify-between text-xs mb-0.5">
                          <span className="text-gray-500">{feat.replace(/_/g, ' ')}</span>
                          <span className="text-cyan-400">{safeNum(imp * 100, 1)}%</span>
                        </div>
                        <div className="h-1 rounded" style={{ background: 'rgba(255,255,255,0.05)' }}>
                          <div className="h-full rounded" style={{ width: `${safeNum(imp * 100, 1)}%`, background: '#00d4ff', transition: 'width 0.7s ease' }} />
                        </div>
                      </div>
                    ))}
                </div>
              )}
            </div>

            {/* Revenue Model */}
            <div className="p-4 rounded-lg" style={{ background: 'rgba(0,255,136,0.05)', border: '1px solid rgba(0,255,136,0.15)' }}>
              <div className="text-green-400 font-semibold text-sm mb-3">Revenue Prediction Model</div>
              <div className="text-xs text-gray-500 mb-3">Gradient Boosting Regressor (n=150 estimators, depth=5)</div>
              {Object.entries(modelMetrics.revenue_model?.metrics || {}).length > 0 ? (
                <div className="space-y-3">
                  {Object.entries(modelMetrics.revenue_model.metrics).map(([k, v]) => {
                    const val = safeNum(v, 4)
                    const pct = k === 'r2' ? Math.max(0, val * 100) : Math.min(100, Math.max(0, (1 - val / 200) * 100))
                    return (
                      <div key={k}>
                        <div className="flex justify-between text-xs mb-1">
                          <span className="text-gray-500">{k.toUpperCase()}</span>
                          <span className="text-green-400 font-bold">{val}</span>
                        </div>
                        <div className="h-1.5 rounded" style={{ background: 'rgba(255,255,255,0.05)' }}>
                          <div className="h-full rounded transition-all duration-700" style={{ width: `${pct}%`, background: '#00ff88' }} />
                        </div>
                      </div>
                    )
                  })}
                </div>
              ) : (
                <div className="text-gray-500 text-xs">Training metrics unavailable</div>
              )}
              <div className="mt-4 text-xs text-gray-600">
                Status: {modelMetrics.is_ready ? '✅ Models trained and ready' : '⏳ Training pending'}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* System Config */}
      <div className="glass-card p-5">
        <div className="text-sm font-semibold text-gray-300 mb-4">System Configuration</div>
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 text-xs">
          {[
            { title: 'RL Algorithms', color: '#7c3aed', items: [
              'Thompson Sampling (Primary — Bayesian MAB)',
              'Upper Confidence Bound (UCB, c=2.0)',
              'Epsilon-Greedy (ε=0.15, decay=0.995)',
              '7 Price Actions: −15% to +15%',
              'Reward: Revenue + Profit + Conversion − Penalties',
            ]},
            { title: 'ML Stack', color: '#00d4ff', items: [
              'Demand Model: Ridge / RF / GBM / XGBoost',
              'Revenue Model: Gradient Boosting',
              'XAI: Perturbation-based SHAP values',
              'Uncertainty: Beta posterior 95% CI',
              'Auto-selects best model by R²',
            ]},
            { title: 'Platform Stack', color: '#00ff88', items: [
              'Backend: Python 3.9+ FastAPI + Uvicorn',
              'Frontend: React 18 + Vite + Tailwind CSS',
              'Charts: Recharts (Glassmorphism theme)',
              'DB: SQLite (dev) / PostgreSQL (prod)',
              'Deploy: Docker Compose',
            ]},
          ].map(({ title, color, items }, i) => (
            <div key={i} className="p-3 rounded-lg" style={{ background: `${color}06`, border: `1px solid ${color}18` }}>
              <div className="font-semibold mb-2" style={{ color }}>{title}</div>
              <ul className="space-y-1">
                {items.map((item, j) => (
                  <li key={j} className="text-gray-500 flex gap-2">
                    <span style={{ color }}>·</span>{item}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </div>

      {/* Danger Zone */}
      <div className="glass-card p-5" style={{ borderColor: 'rgba(255,0,110,0.2)' }}>
        <div className="text-sm font-semibold text-gray-300 mb-3">⚠️ Danger Zone</div>
        <div className="flex items-center justify-between">
          <div>
            <div className="text-sm text-gray-400">Reset All Simulation Data</div>
            <div className="text-xs text-gray-600 mt-1">
              Clears all learned parameters, price history, bandit posteriors, and resets prices to base values.
              The ML models are retrained automatically on restart.
            </div>
          </div>
          <button onClick={handleReset} className="btn-danger flex items-center gap-2">
            <AlertTriangle size={14} />Reset All
          </button>
        </div>
      </div>
    </div>
  )
}
