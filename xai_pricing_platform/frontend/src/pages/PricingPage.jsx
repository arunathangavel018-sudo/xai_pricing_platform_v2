import React, { useState, useEffect } from 'react'
import { TrendingUp, DollarSign, Target, RefreshCw, Zap } from 'lucide-react'
import {
  LineChart, Line, AreaChart, Area, BarChart, Bar,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, Cell, ReferenceLine
} from 'recharts'
import { MetricCard, SectionHeader, LoadingSpinner, ErrorCard, CyberTooltip, FeatureImportanceBar, AlgoBadge } from '../components/Charts'
import { apiService } from '../utils/api'

function safeNum(v, d = 2) { const n = parseFloat(v); return isNaN(n) ? 0 : parseFloat(n.toFixed(d)) }

const ACTION_COLORS_LIST = ['#ff006e','#ff4488','#ff88aa','#64748b','#88ffcc','#00ff88','#00cc66']
const ACTION_LABELS_SHORT = ['−15%','−10%','−5%','0%','+5%','+10%','+15%']
const ALGO_OPTIONS = [
  { value: 'thompson_sampling', label: 'Thompson Sampling (Primary)' },
  { value: 'ucb', label: 'UCB' },
  { value: 'epsilon_greedy', label: 'Epsilon-Greedy' },
]

export default function PricingPage() {
  const [products, setProducts] = useState([])
  const [selectedProduct, setSelectedProduct] = useState('P001')
  const [selectedAlgo, setSelectedAlgo] = useState('thompson_sampling')
  const [priceHistory, setPriceHistory] = useState(null)
  const [posterior, setPosterior] = useState(null)
  const [running, setRunning] = useState(false)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => { loadAll() }, [selectedProduct])

  const loadAll = async () => {
    setLoading(true)
    try {
      const [prods, hist, post] = await Promise.all([
        apiService.getProducts(),
        apiService.getPriceHistory(selectedProduct, 80),
        apiService.getThompsonPosterior(),
      ])
      setProducts(Array.isArray(prods) ? prods : [])
      setPriceHistory(hist)
      setPosterior(post)
      setError(null)
    } catch (e) {
      setError('Failed to load pricing data. Is the backend running?')
    } finally { setLoading(false) }
  }

  const handleRunSteps = async (n = 20) => {
    setRunning(true)
    try {
      await apiService.runSimulation(n, selectedProduct, selectedAlgo)
      await loadAll()
    } finally { setRunning(false) }
  }

  if (loading) return <LoadingSpinner text="Loading pricing intelligence..." />
  if (error) return <ErrorCard message={error} />

  const currentProduct = products.find(p => p.id === selectedProduct) || {}

  // Price history chart
  const steps = priceHistory?.steps || []
  const prices = priceHistory?.prices || []
  const rewards = priceHistory?.rewards || []
  const revenues = priceHistory?.revenues || []
  const cumRewards = priceHistory?.cumulative_rewards || []

  const priceChartData = steps.map((s, i) => ({
    step: s,
    price: safeNum(prices[i] || 0),
    reward: safeNum(rewards[i] || 0, 4),
    revenue: safeNum(revenues[i] || 0),
    cumulative_reward: safeNum(cumRewards[i] || 0, 4),
  }))

  // Posterior chart
  const posteriorMeans = posterior?.posterior_means || []
  const posteriorStds = posterior?.posterior_stds || []
  const bestAction = posterior?.best_action ?? -1

  const posteriorChartData = ACTION_LABELS_SHORT.map((label, i) => ({
    action: label,
    mean: safeNum((posteriorMeans[i] || 0) * 100, 3),
    upper: safeNum(((posteriorMeans[i] || 0) + (posteriorStds[i] || 0)) * 100, 3),
    lower: safeNum(((posteriorMeans[i] || 0) - (posteriorStds[i] || 0)) * 100, 3),
    alpha: safeNum(posterior?.alpha?.[i] || 1, 2),
    beta_: safeNum(posterior?.beta?.[i] || 1, 2),
    count: safeNum(posterior?.action_counts?.[i] || 0, 0),
    isBest: i === bestAction,
  }))

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between flex-wrap gap-3">
        <SectionHeader title="Pricing Intelligence" subtitle="Dynamic price optimization with real-time Bayesian learning" icon={TrendingUp} color="#00ff88" />
        <div className="flex gap-2 flex-wrap">
          <select value={selectedProduct} onChange={e => setSelectedProduct(e.target.value)}
            className="text-xs px-3 py-2 rounded-lg text-gray-300 border border-white/10"
            style={{ background: 'rgba(15,23,41,0.9)' }}>
            {products.map(p => <option key={p.id} value={p.id}>{p.name} ({p.id})</option>)}
          </select>
          <select value={selectedAlgo} onChange={e => setSelectedAlgo(e.target.value)}
            className="text-xs px-3 py-2 rounded-lg text-gray-300 border border-white/10"
            style={{ background: 'rgba(15,23,41,0.9)' }}>
            {ALGO_OPTIONS.map(a => <option key={a.value} value={a.value}>{a.label}</option>)}
          </select>
          <button onClick={() => handleRunSteps(20)} disabled={running} className="btn-cyber text-xs flex items-center gap-1">
            <Zap size={12} />{running ? 'Running...' : 'Run 20'}
          </button>
          <button onClick={() => handleRunSteps(50)} disabled={running} className="btn-primary text-xs">Run 50</button>
          <button onClick={loadAll} className="btn-cyber text-xs"><RefreshCw size={12} /></button>
        </div>
      </div>

      {/* Product KPIs */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard title="Product" value={currentProduct.name || selectedProduct} icon={Target} color="#00d4ff" />
        <MetricCard title="Base Price" value={safeNum(currentProduct.base_price || 0)} prefix="$" icon={DollarSign} color="#00ff88" />
        <MetricCard title="Current Price" value={safeNum(currentProduct.current_price || 0)} prefix="$" icon={TrendingUp} color="#7c3aed" />
        <MetricCard title="Margin" value={safeNum(currentProduct.margin || 0, 1)} suffix="%" icon={Target} color="#ffa500"
          subtitle={`Cost: $${safeNum(currentProduct.cost || 0)}`} />
      </div>

      {/* Price History Chart */}
      <div className="glass-card p-5">
        <div className="flex items-center justify-between mb-4">
          <div className="text-sm font-semibold text-gray-300">Price History & Optimization</div>
          <AlgoBadge algo={selectedAlgo} />
        </div>
        {priceChartData.length > 0 ? (
          <ResponsiveContainer width="100%" height={280}>
            <AreaChart data={priceChartData}>
              <defs>
                <linearGradient id="priceGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#00d4ff" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#00d4ff" stopOpacity={0} />
                </linearGradient>
                <linearGradient id="revGrad2" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#00ff88" stopOpacity={0.2} />
                  <stop offset="95%" stopColor="#00ff88" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
              <XAxis dataKey="step" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
              <YAxis yAxisId="left" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
              <YAxis yAxisId="right" orientation="right" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
              <Tooltip content={<CyberTooltip />} />
              <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
              {currentProduct.base_price > 0 && (
                <ReferenceLine yAxisId="left" y={currentProduct.base_price} stroke="#ffa50055" strokeDasharray="6 3"
                  label={{ value: 'Base', fill: '#ffa500', fontSize: 10 }} />
              )}
              {currentProduct.cost > 0 && (
                <ReferenceLine yAxisId="left" y={currentProduct.cost} stroke="#ff006e55" strokeDasharray="6 3"
                  label={{ value: 'Cost', fill: '#ff006e', fontSize: 10 }} />
              )}
              <Area yAxisId="left" type="monotone" dataKey="price" stroke="#00d4ff" fill="url(#priceGrad)" strokeWidth={2} dot={false} name="Price ($)" />
              <Area yAxisId="right" type="monotone" dataKey="revenue" stroke="#00ff88" fill="url(#revGrad2)" strokeWidth={1.5} dot={false} name="Revenue ($)" />
            </AreaChart>
          </ResponsiveContainer>
        ) : (
          <div className="flex items-center justify-center h-40 text-gray-500 text-sm">
            Run steps to see price history
          </div>
        )}
      </div>

      {/* Cumulative Reward for this product */}
      {priceChartData.length > 0 && (
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">Cumulative Reward — {currentProduct.name}</div>
          <ResponsiveContainer width="100%" height={180}>
            <LineChart data={priceChartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
              <XAxis dataKey="step" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
              <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
              <Tooltip content={<CyberTooltip />} />
              <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
              <Line type="monotone" dataKey="cumulative_reward" stroke="#7c3aed" strokeWidth={2.5} dot={false} name="Cum. Reward" />
              <Line type="monotone" dataKey="reward" stroke="#00d4ff" strokeWidth={1} dot={false} name="Step Reward" strokeDasharray="4 2" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Thompson Posterior */}
      <div className="glass-card p-5">
        <div className="flex items-center justify-between mb-4">
          <div>
            <div className="text-sm font-semibold text-gray-300">Thompson Sampling — Posterior Beliefs</div>
            <div className="text-xs text-gray-500 mt-0.5">Beta distribution means per action (higher = preferred)</div>
          </div>
          {posterior?.best_action_label && (
            <span className="badge-success text-xs">★ Best: {posterior.best_action_label}</span>
          )}
        </div>

        {posteriorChartData.some(d => d.mean > 0) ? (
          <>
            {/* Action cards */}
            <div className="grid grid-cols-7 gap-2 mb-4">
              {posteriorChartData.map((d, i) => (
                <div key={i} className="text-center p-2 rounded-lg transition-all"
                  style={{
                    background: d.isBest ? 'rgba(0,255,136,0.12)' : 'rgba(255,255,255,0.03)',
                    border: `1px solid ${d.isBest ? 'rgba(0,255,136,0.5)' : 'rgba(255,255,255,0.06)'}`,
                  }}>
                  <div className="text-xs text-gray-500 mb-1">{d.action}</div>
                  <div className="text-sm font-bold" style={{ color: ACTION_COLORS_LIST[i] }}>{d.mean.toFixed(2)}%</div>
                  <div className="text-xs text-gray-600 mt-0.5">n={d.count}</div>
                  {d.isBest && <div className="text-xs text-green-400 mt-1 font-bold">★</div>}
                </div>
              ))}
            </div>

            {/* Posterior bar chart */}
            <ResponsiveContainer width="100%" height={160}>
              <BarChart data={posteriorChartData} margin={{ top: 5, right: 10, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
                <XAxis dataKey="action" stroke="#334155" tick={{ fill: '#64748b', fontSize: 10 }} />
                <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} unit="%" />
                <Tooltip content={<CyberTooltip />} />
                <Bar dataKey="mean" name="Posterior Mean %" radius={[4,4,0,0]}>
                  {posteriorChartData.map((d, i) => (
                    <Cell key={i} fill={d.isBest ? '#00ff88' : '#7c3aed'} opacity={d.isBest ? 1 : 0.7} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>

            {/* Alpha/Beta table */}
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-white/5">
                    {['Action','α (Alpha)','β (Beta)','Mean %','Std Dev','Count'].map(h => (
                      <th key={h} className="text-left py-1.5 px-3 text-gray-500">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {posteriorChartData.map((d, i) => (
                    <tr key={i} className={`border-b border-white/3 ${d.isBest ? 'bg-green-500/5' : 'hover:bg-white/2'}`}>
                      <td className="py-1.5 px-3" style={{ color: d.isBest ? '#00ff88' : '#94a3b8' }}>{d.action} {d.isBest && '★'}</td>
                      <td className="py-1.5 px-3 text-purple-400">{d.alpha}</td>
                      <td className="py-1.5 px-3 text-cyan-400">{d.beta_}</td>
                      <td className="py-1.5 px-3 text-yellow-400">{d.mean}%</td>
                      <td className="py-1.5 px-3 text-gray-400">{safeNum((posteriorStds[i] || 0), 4)}</td>
                      <td className="py-1.5 px-3 text-gray-300">{d.count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <div className="text-center text-gray-500 text-sm py-8">Run simulation steps to build posterior beliefs</div>
        )}
      </div>

      {/* Product Portfolio Table */}
      <div className="glass-card p-5">
        <div className="text-sm font-semibold text-gray-300 mb-4">Product Portfolio — Click to Select</div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-white/5">
                {['ID','Name','Category','Base Price','Current Price','Cost','Margin'].map(h => (
                  <th key={h} className="text-left py-2 px-3 text-gray-500 font-medium">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {products.map((p, i) => (
                <tr key={i} onClick={() => setSelectedProduct(p.id)}
                  className={`border-b border-white/3 cursor-pointer transition-colors ${selectedProduct === p.id ? 'bg-cyan-500/5' : 'hover:bg-white/2'}`}>
                  <td className="py-2 px-3 text-cyan-400 font-mono">{p.id}</td>
                  <td className="py-2 px-3 text-gray-200">{p.name}</td>
                  <td className="py-2 px-3">
                    <span className="px-2 py-0.5 rounded text-xs" style={{ background: 'rgba(124,58,237,0.15)', color: '#a78bfa' }}>{p.category}</span>
                  </td>
                  <td className="py-2 px-3 text-gray-300">${safeNum(p.base_price)}</td>
                  <td className="py-2 px-3 text-green-400">${safeNum(p.current_price)}</td>
                  <td className="py-2 px-3 text-gray-500">${safeNum(p.cost)}</td>
                  <td className="py-2 px-3 text-yellow-400">{safeNum(p.margin, 1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
