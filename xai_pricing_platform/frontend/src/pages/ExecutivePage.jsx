import React, { useState, useEffect, useCallback } from 'react'
import { DollarSign, TrendingUp, Users, Cpu, Zap, Target, RefreshCw, Play, Brain, LayoutDashboard } from 'lucide-react'
import {
  AreaChart, Area, BarChart, Bar, LineChart, Line,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, Cell
} from 'recharts'
import { MetricCard, SectionHeader, LoadingSpinner, ErrorCard, CyberTooltip } from '../components/Charts'
import { apiService } from '../utils/api'

const ACTION_COLORS = {
  'Decrease 15%': '#ff006e','Decrease 10%': '#ff4488','Decrease 5%': '#ff88aa',
  'Keep Current': '#64748b','Increase 5%': '#88ffcc','Increase 10%': '#00ff88','Increase 15%': '#00cc66'
}

function safeNum(v, decimals = 2) {
  const n = parseFloat(v)
  return isNaN(n) ? 0 : parseFloat(n.toFixed(decimals))
}

export default function ExecutivePage() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [running, setRunning] = useState(false)
  const [autoRun, setAutoRun] = useState(false)

  const load = useCallback(async () => {
    try {
      const d = await apiService.getDashboard()
      setData(d)
      setError(null)
    } catch (e) {
      setError('Backend not reachable. Start the FastAPI server: cd backend && python main.py')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])

  useEffect(() => {
    if (!autoRun) return
    const interval = setInterval(async () => {
      try {
        await apiService.runStep('P001', 'thompson_sampling')
        load()
      } catch {}
    }, 1200)
    return () => clearInterval(interval)
  }, [autoRun, load])

  const handleRunBatch = async (n) => {
    setRunning(true)
    try {
      await apiService.runSimulation(n, 'P001', 'thompson_sampling')
      await load()
    } finally { setRunning(false) }
  }

  const handleReset = async () => {
    await apiService.resetSimulation()
    setData(null)
    setLoading(true)
    setTimeout(load, 500)
  }

  if (loading) return <LoadingSpinner text="Initializing XAI Platform..." />
  if (error) return (
    <div className="space-y-4">
      <ErrorCard message={error} />
      <div className="glass-card p-4 text-sm text-gray-400">
        <div className="font-semibold text-cyan-400 mb-2">Setup Instructions:</div>
        <div className="space-y-1">
          <div>1. Open terminal → <code className="text-purple-400">cd backend</code></div>
          <div>2. <code className="text-green-400">pip install -r requirements.txt</code></div>
          <div>3. <code className="text-green-400">python main.py</code></div>
          <div>4. Refresh this page</div>
        </div>
      </div>
    </div>
  )

  const exec = data?.executive || {}
  const recentResults = data?.recent_results || []
  const revTrend = (data?.revenue_trend || []).map(r => ({
    step: r.step,
    revenue: safeNum(r.revenue),
    profit: safeNum(r.profit),
    reward: safeNum(r.reward, 4),
    cumulative_reward: safeNum(r.cumulative_reward, 4),
  }))

  const actionDist = data?.action_distribution || {}
  const actionDistData = Object.entries(actionDist)
    .sort((a,b) => b[1]-a[1])
    .map(([name, count]) => ({
      name: name.replace('Decrease ','−').replace('Increase ','+').replace('Keep Current','Keep'),
      count,
      color: ACTION_COLORS[name] || '#64748b',
    }))

  const compareData = Object.entries(data?.comparison || {}).map(([name, stats]) => ({
    name: name === 'thompson_sampling' ? 'Thompson' : name === 'ucb' ? 'UCB' : 'ε-Greedy',
    avg_reward: safeNum(stats.avg_reward, 4),
    confidence: safeNum(stats.confidence, 4),
    exploration: safeNum(stats.exploration_rate, 4),
  }))

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between flex-wrap gap-3">
        <SectionHeader
          title="Executive Overview"
          subtitle="Real-time pricing intelligence powered by Thompson Sampling (Bayesian MAB)"
          icon={LayoutDashboard}
          color="#00d4ff"
        />
        <div className="flex gap-2 flex-wrap">
          <button onClick={() => handleRunBatch(20)} disabled={running} className="btn-cyber text-xs flex items-center gap-1">
            <Play size={12} />{running ? 'Running...' : 'Run 20'}
          </button>
          <button onClick={() => handleRunBatch(100)} disabled={running} className="btn-cyber text-xs">Run 100</button>
          <button onClick={() => handleRunBatch(200)} disabled={running} className="btn-primary text-xs">Run 200</button>
          <button
            onClick={() => setAutoRun(v => !v)}
            className={`text-xs px-3 py-1.5 rounded-lg border ${autoRun ? 'border-green-500/40 text-green-400 bg-green-500/10' : 'btn-cyber'}`}
          >
            {autoRun ? '⏹ Stop' : '▶ Auto'}
          </button>
          <button onClick={handleReset} className="btn-danger text-xs flex items-center gap-1">
            <RefreshCw size={12} />Reset
          </button>
          <button onClick={load} className="btn-cyber text-xs"><RefreshCw size={12} /></button>
        </div>
      </div>

      {/* KPI Row 1 */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard title="Total Revenue" value={safeNum(exec.total_revenue)} prefix="$" icon={DollarSign} color="#00d4ff" />
        <MetricCard title="Total Profit" value={safeNum(exec.total_profit)} prefix="$" icon={TrendingUp} color="#00ff88" />
        <MetricCard title="Avg Conversion" value={safeNum(exec.avg_conversion * 100, 1)} suffix="%" icon={Users} color="#7c3aed" />
        <MetricCard
          title="Learning Progress"
          value={safeNum(exec.learning_progress, 1)}
          suffix="%"
          icon={Cpu}
          color="#ffa500"
          subtitle={`Confidence: ${safeNum(exec.confidence * 100, 1)}%`}
        />
      </div>

      {/* KPI Row 2 */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard title="Total Steps" value={exec.total_steps || 0} icon={Zap} color="#ff006e" />
        <MetricCard title="Best Action" value={exec.best_action || 'Keep Current'} icon={Target} color="#00ff88" />
        <MetricCard
          title="Exploration Rate"
          value={safeNum((exec.exploration_rate || 0) * 100, 1)}
          suffix="%"
          icon={Brain}
          color="#ffa500"
          subtitle="Thompson Sampling"
        />
        <MetricCard
          title="Avg Reward"
          value={safeNum(exec.avg_reward, 4)}
          icon={Zap}
          color="#7c3aed"
          subtitle="Per step"
        />
      </div>

      {/* Revenue & Profit Trend */}
      <div className="glass-card p-5">
        <div className="text-sm font-semibold text-gray-300 mb-4">Revenue & Profit Trend (per step)</div>
        {revTrend.length > 0 ? (
          <ResponsiveContainer width="100%" height={260}>
            <AreaChart data={revTrend} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
              <defs>
                <linearGradient id="revGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#00d4ff" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#00d4ff" stopOpacity={0} />
                </linearGradient>
                <linearGradient id="profGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#00ff88" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#00ff88" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
              <XAxis dataKey="step" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
              <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
              <Tooltip content={<CyberTooltip />} />
              <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
              <Area type="monotone" dataKey="revenue" stroke="#00d4ff" fill="url(#revGrad)" strokeWidth={2} dot={false} name="Revenue ($)" />
              <Area type="monotone" dataKey="profit" stroke="#00ff88" fill="url(#profGrad)" strokeWidth={2} dot={false} name="Profit ($)" />
            </AreaChart>
          </ResponsiveContainer>
        ) : (
          <div className="flex items-center justify-center h-40 text-gray-500 text-sm">Click "Run 20" to start</div>
        )}
      </div>

      {/* Cumulative Reward Chart */}
      {revTrend.length > 0 && (
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">Cumulative Reward (Learning Curve)</div>
          <ResponsiveContainer width="100%" height={180}>
            <LineChart data={revTrend}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
              <XAxis dataKey="step" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
              <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
              <Tooltip content={<CyberTooltip />} />
              <Line type="monotone" dataKey="cumulative_reward" stroke="#7c3aed" strokeWidth={2} dot={false} name="Cumulative Reward" />
              <Line type="monotone" dataKey="reward" stroke="#00d4ff" strokeWidth={1} dot={false} name="Step Reward" strokeDasharray="4 2" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Algorithm Comparison */}
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">Algorithm Comparison</div>
          {compareData.length > 0 && compareData.some(d => d.avg_reward > 0) ? (
            <ResponsiveContainer width="100%" height={200}>
              <BarChart data={compareData} margin={{ top: 5, right: 10, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
                <XAxis dataKey="name" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
                <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
                <Tooltip content={<CyberTooltip />} />
                <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
                <Bar dataKey="avg_reward" name="Avg Reward" fill="#7c3aed" radius={[4,4,0,0]} />
                <Bar dataKey="confidence" name="Confidence" fill="#00d4ff" radius={[4,4,0,0]} />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <div className="text-center text-gray-500 text-sm py-12">Run more steps to see comparison</div>
          )}
        </div>

        {/* Action Distribution */}
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">Action Distribution ({actionDistData.reduce((s,d)=>s+d.count,0)} total)</div>
          {actionDistData.length > 0 ? (
            <div className="space-y-2">
              {actionDistData.map(({ name, count, color }, i) => {
                const total = actionDistData.reduce((s, d) => s + d.count, 0)
                const pct = total ? (count / total * 100).toFixed(1) : 0
                return (
                  <div key={i}>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-gray-400">{name}</span>
                      <span style={{ color }}>{count} ({pct}%)</span>
                    </div>
                    <div className="h-1.5 rounded-full" style={{ background: 'rgba(255,255,255,0.05)' }}>
                      <div className="h-full rounded-full transition-all duration-700"
                        style={{ width: `${pct}%`, background: color }} />
                    </div>
                  </div>
                )
              })}
            </div>
          ) : (
            <div className="text-center text-gray-500 text-sm py-12">Run steps to see distribution</div>
          )}
        </div>
      </div>

      {/* Recent Activity Table */}
      {recentResults.length > 0 && (
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">Recent Pricing Decisions</div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-white/5">
                  {['Step','Action','Price','Revenue','Profit','Reward','Confidence','Risk'].map(h => (
                    <th key={h} className="text-left py-2 px-2 text-gray-500 font-medium">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[...recentResults].reverse().slice(0,12).map((r, i) => (
                  <tr key={i} className="border-b border-white/3 hover:bg-white/2">
                    <td className="py-2 px-2 text-gray-500">#{r.step}</td>
                    <td className="py-2 px-2">
                      <span className="px-2 py-0.5 rounded text-xs"
                        style={{ background: `${ACTION_COLORS[r.action_label]||'#64748b'}20`, color: ACTION_COLORS[r.action_label]||'#64748b' }}>
                        {r.action_label}
                      </span>
                    </td>
                    <td className="py-2 px-2 text-cyan-400">${safeNum(r.current_price)}</td>
                    <td className="py-2 px-2 text-green-400">${safeNum(r.revenue)}</td>
                    <td className="py-2 px-2 text-green-300">${safeNum(r.profit)}</td>
                    <td className="py-2 px-2 text-purple-400">{safeNum(r.reward, 4)}</td>
                    <td className="py-2 px-2 text-yellow-400">{safeNum(r.confidence * 100, 0)}%</td>
                    <td className="py-2 px-2">
                      <span className={`badge-${r.risk_level === 'Low' ? 'success' : r.risk_level === 'High' ? 'danger' : 'warning'}`}
                        style={{ fontSize: '10px', padding: '1px 6px' }}>{r.risk_level}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
