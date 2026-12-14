import React, { useState, useEffect } from 'react'
import { Brain, Zap, RefreshCw, BarChart3 } from 'lucide-react'
import {
  LineChart, Line, AreaChart, Area, BarChart, Bar,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, Cell
} from 'recharts'
import { MetricCard, SectionHeader, LoadingSpinner, ErrorCard, CyberTooltip, PosteriorChart, AlgoBadge } from '../components/Charts'
import { apiService } from '../utils/api'

function safeNum(v, d = 4) {
  const n = parseFloat(v); return isNaN(n) ? 0 : parseFloat(n.toFixed(d))
}

const ALGO_COLORS = { thompson_sampling: '#7c3aed', ucb: '#00d4ff', epsilon_greedy: '#00ff88' }
const ALGO_NAMES = { thompson_sampling: 'Thompson', ucb: 'UCB', epsilon_greedy: 'ε-Greedy' }
const ACTION_LABELS_SHORT = ['−15%','−10%','−5%','0%','+5%','+10%','+15%']

export default function RLPage() {
  const [rlData, setRlData] = useState(null)
  const [comparison, setComparison] = useState(null)
  const [posterior, setPosterior] = useState(null)
  const [loading, setLoading] = useState(true)
  const [comparing, setComparing] = useState(false)
  const [error, setError] = useState(null)

  useEffect(() => { loadAll() }, [])

  const loadAll = async () => {
    setLoading(true)
    try {
      const [rl, post] = await Promise.all([
        apiService.getRLMetrics(),
        apiService.getThompsonPosterior(),
      ])
      setRlData(rl)
      setPosterior(post)
      setError(null)
    } catch (e) {
      setError('Failed to load RL metrics. Is the backend running?')
    } finally { setLoading(false) }
  }

  const handleRunComparison = async () => {
    setComparing(true)
    try {
      const result = await apiService.runComparison(150, 'P001')
      setComparison(result)
      await loadAll()
    } catch (e) { console.error(e) }
    finally { setComparing(false) }
  }

  if (loading) return <LoadingSpinner text="Loading RL metrics..." />
  if (error) return <ErrorCard message={error} />

  const ts = rlData?.bandit_stats || {}
  const banditComp = rlData?.comparison || {}
  const recentResults = rlData?.recent_results || []
  const regret = rlData?.regret || {}

  // Build reward curve from recent_results (has cumulative_reward)
  const rewardData = recentResults.map((r, i) => ({
    step: r.step || i,
    reward: safeNum(r.reward),
    cumulative_reward: safeNum(r.cumulative_reward),
  }))

  // Algorithm bar comparison
  const algoBarData = Object.entries(banditComp).map(([name, stats]) => ({
    name: ALGO_NAMES[name] || name,
    algo: name,
    avg_reward: safeNum(stats.avg_reward),
    confidence: safeNum(stats.confidence ?? (1 - (stats.exploration_rate || 0))),
    exploration: safeNum(stats.exploration_rate),
    steps: stats.total_steps || 0,
    cum_reward: safeNum(stats.cumulative_reward),
  }))

  // Regret curves - build unified step array
  const maxRegretLen = Math.max(...Object.values(regret).map(v => v.length), 0)
  const regretData = maxRegretLen > 0
    ? Array.from({ length: maxRegretLen }, (_, i) => {
        const row = { step: i }
        Object.entries(regret).forEach(([algo, vals]) => {
          row[ALGO_NAMES[algo] || algo] = safeNum(vals[i] ?? vals[vals.length - 1] ?? 0)
        })
        return row
      })
    : []

  // Action counts from Thompson
  const actionCountData = ACTION_LABELS_SHORT.map((label, i) => ({
    action: label,
    count: safeNum(ts.action_counts?.[i] || 0, 0),
    mean: safeNum((ts.posterior_means?.[i] || 0) * 100, 3),
  }))

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <SectionHeader
          title="Reinforcement Learning Dashboard"
          subtitle="Multi-Armed Bandit algorithms — Thompson Sampling (Primary), UCB, ε-Greedy"
          icon={Brain} color="#7c3aed"
        />
        <div className="flex gap-2 flex-wrap">
          <button onClick={handleRunComparison} disabled={comparing} className="btn-primary text-xs flex items-center gap-1">
            <BarChart3 size={12} />{comparing ? 'Running...' : 'Run Comparison (150 steps)'}
          </button>
          <button onClick={loadAll} className="btn-cyber text-xs"><RefreshCw size={12} /></button>
        </div>
      </div>

      {/* Thompson KPIs */}
      <div>
        <div className="flex items-center gap-2 mb-3">
          <AlgoBadge algo="thompson_sampling" />
          <span className="text-xs text-gray-500">— Primary Model (Bayesian MAB)</span>
        </div>
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <MetricCard title="Avg Reward" value={safeNum(ts.avg_reward)} icon={Zap} color="#7c3aed" />
          <MetricCard title="Cumulative Reward" value={safeNum(ts.cumulative_reward, 2)} icon={Brain} color="#00d4ff" />
          <MetricCard title="Exploration Rate" value={safeNum((ts.exploration_rate || 0) * 100, 1)} suffix="%" icon={Zap} color="#ffa500" />
          <MetricCard title="Confidence" value={safeNum((ts.confidence || 0) * 100, 1)} suffix="%" icon={Zap} color="#00ff88" />
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Learning Curve */}
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">Learning Curve — Cumulative Reward</div>
          {rewardData.length > 0 ? (
            <ResponsiveContainer width="100%" height={220}>
              <AreaChart data={rewardData}>
                <defs>
                  <linearGradient id="cumGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#7c3aed" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#7c3aed" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
                <XAxis dataKey="step" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
                <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
                <Tooltip content={<CyberTooltip />} />
                <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
                <Area type="monotone" dataKey="cumulative_reward" stroke="#7c3aed" fill="url(#cumGrad)" strokeWidth={2.5} dot={false} name="Cum. Reward" />
                <Line type="monotone" dataKey="reward" stroke="#00d4ff" strokeWidth={1} dot={false} name="Step Reward" strokeDasharray="4 2" />
              </AreaChart>
            </ResponsiveContainer>
          ) : (
            <div className="text-center text-gray-500 text-sm py-12">Run simulation steps to see learning curve</div>
          )}
        </div>

        {/* Posterior Beliefs */}
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">Posterior Beliefs per Action (Beta Mean × 100)</div>
          {posterior?.posterior_means?.length > 0 ? (
            <PosteriorChart
              posteriorMeans={posterior.posterior_means}
              posteriorStds={posterior.posterior_stds}
              actionLabels={posterior.action_labels || ACTION_LABELS_SHORT}
              height={220}
            />
          ) : (
            <div className="text-center text-gray-500 text-sm py-12">Run steps to build posterior</div>
          )}
        </div>
      </div>

      {/* Algorithm Stats Cards */}
      <div className="glass-card p-5">
        <div className="text-sm font-semibold text-gray-300 mb-4">Live Algorithm Performance (Shadow Tracking)</div>
        <div className="grid grid-cols-3 gap-4">
          {algoBarData.map((d, i) => {
            const color = ALGO_COLORS[d.algo] || '#64748b'
            return (
              <div key={i} className="p-4 rounded-lg" style={{ background: `${color}08`, border: `1px solid ${color}30` }}>
                <AlgoBadge algo={d.algo} />
                <div className="mt-3 space-y-2 text-xs">
                  <div className="flex justify-between">
                    <span className="text-gray-500">Avg Reward</span>
                    <span className="font-bold" style={{ color }}>{d.avg_reward}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-500">Cum. Reward</span>
                    <span style={{ color }}>{safeNum(d.cum_reward, 2)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-500">Confidence</span>
                    <span className="text-green-400">{safeNum(d.confidence * 100, 1)}%</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-500">Exploration</span>
                    <span className="text-yellow-400">{safeNum(d.exploration * 100, 1)}%</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-500">Steps</span>
                    <span className="text-gray-300">{d.steps}</span>
                  </div>
                </div>
              </div>
            )
          })}
        </div>

        {/* Bar comparison */}
        {algoBarData.some(d => d.avg_reward > 0) && (
          <div className="mt-4">
            <ResponsiveContainer width="100%" height={180}>
              <BarChart data={algoBarData} margin={{ top: 5, right: 10, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
                <XAxis dataKey="name" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
                <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
                <Tooltip content={<CyberTooltip />} />
                <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
                <Bar dataKey="avg_reward" name="Avg Reward" radius={[4,4,0,0]}>
                  {algoBarData.map((d, i) => <Cell key={i} fill={ALGO_COLORS[d.algo]} />)}
                </Bar>
                <Bar dataKey="confidence" name="Confidence" radius={[4,4,0,0]} opacity={0.6}>
                  {algoBarData.map((d, i) => <Cell key={i} fill={ALGO_COLORS[d.algo]} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {/* Regret Curves */}
      <div className="glass-card p-5">
        <div className="text-sm font-semibold text-gray-300 mb-2">Cumulative Regret Curves</div>
        <div className="text-xs text-gray-600 mb-4">Lower regret = better algorithm. Regret = sum of (optimal − actual) rewards.</div>
        {regretData.length > 0 ? (
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={regretData}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
              <XAxis dataKey="step" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
              <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
              <Tooltip content={<CyberTooltip />} />
              <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
              <Line type="monotone" dataKey="Thompson" stroke="#7c3aed" strokeWidth={2.5} dot={false} />
              <Line type="monotone" dataKey="UCB" stroke="#00d4ff" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="ε-Greedy" stroke="#00ff88" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        ) : (
          <div className="text-center text-gray-500 text-sm py-8">Run steps to populate regret curves</div>
        )}
      </div>

      {/* Comparison Simulation Results */}
      {comparison && (
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">Independent Comparison (150 fresh steps each)</div>
          <div className="grid grid-cols-3 gap-4 mb-5">
            {Object.entries(comparison).map(([algo, data], i) => {
              const color = ALGO_COLORS[algo] || '#64748b'
              return (
                <div key={i} className="p-3 rounded-lg" style={{ background: `${color}08`, border: `1px solid ${color}25` }}>
                  <AlgoBadge algo={algo} />
                  <div className="mt-3 space-y-1 text-xs">
                    <div className="flex justify-between"><span className="text-gray-500">Total Reward</span><span style={{ color }}>{safeNum(data.total_reward, 3)}</span></div>
                    <div className="flex justify-between"><span className="text-gray-500">Revenue</span><span className="text-green-400">${safeNum(data.total_revenue, 2)}</span></div>
                    <div className="flex justify-between"><span className="text-gray-500">Profit</span><span className="text-green-300">${safeNum(data.total_profit, 2)}</span></div>
                    <div className="flex justify-between"><span className="text-gray-500">Avg/step</span><span style={{ color }}>{safeNum(data.stats?.avg_reward || data.total_reward/150, 4)}</span></div>
                  </div>
                </div>
              )
            })}
          </div>

          {/* Comparison convergence chart */}
          <ResponsiveContainer width="100%" height={220}>
            <LineChart margin={{ top: 5, right: 10, left: 0, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
              <XAxis type="number" dataKey="step" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} allowDuplicatedCategory={false} />
              <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
              <Tooltip content={<CyberTooltip />} />
              <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
              {Object.entries(comparison).map(([algo, data], i) => (
                <Line
                  key={algo}
                  data={data.results}
                  type="monotone"
                  dataKey="cumulative_reward"
                  stroke={ALGO_COLORS[algo]}
                  strokeWidth={2}
                  dot={false}
                  name={ALGO_NAMES[algo]}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Action counts & Beta params table */}
      <div className="glass-card p-5">
        <div className="text-sm font-semibold text-gray-300 mb-4">Thompson Sampling — Beta Parameters & Action Counts</div>
        {posterior?.alpha?.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-white/5">
                  {['Action','α','β','Mean E[θ]','Std Dev','Count','Best?'].map(h => (
                    <th key={h} className="text-left py-2 px-3 text-gray-500">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {ACTION_LABELS_SHORT.map((label, i) => {
                  const alpha = safeNum(posterior.alpha?.[i] || 1, 3)
                  const beta_ = safeNum(posterior.beta?.[i] || 1, 3)
                  const mean = safeNum(posterior.posterior_means?.[i] || 0, 4)
                  const std = safeNum(posterior.posterior_stds?.[i] || 0, 4)
                  const count = safeNum(posterior.action_counts?.[i] || ts.action_counts?.[i] || 0, 0)
                  const isB = i === (posterior.best_action ?? 3)
                  return (
                    <tr key={i} className={`border-b border-white/3 ${isB ? 'bg-green-500/5' : 'hover:bg-white/2'}`}>
                      <td className="py-2 px-3 font-medium" style={{ color: isB ? '#00ff88' : '#94a3b8' }}>{label}</td>
                      <td className="py-2 px-3 text-purple-400">{alpha}</td>
                      <td className="py-2 px-3 text-cyan-400">{beta_}</td>
                      <td className="py-2 px-3 text-yellow-400">{mean}</td>
                      <td className="py-2 px-3 text-gray-400">{std}</td>
                      <td className="py-2 px-3 text-gray-300">{count}</td>
                      <td className="py-2 px-3">{isB && <span className="text-green-400 font-bold">★ Best</span>}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="text-center text-gray-500 text-sm py-8">Run steps to see parameters</div>
        )}
      </div>
    </div>
  )
}
