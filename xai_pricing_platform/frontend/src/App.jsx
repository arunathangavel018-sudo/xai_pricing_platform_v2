import React, { useState, useEffect } from 'react'
import { BrowserRouter, Routes, Route, NavLink } from 'react-router-dom'
import {
  LayoutDashboard, TrendingUp, Brain, Lightbulb,
  AlertCircle, BarChart3, Settings, Cpu, ChevronRight,
  Activity, Zap, Shield
} from 'lucide-react'
import ExecutivePage from './pages/ExecutivePage'
import PricingPage from './pages/PricingPage'
import RLPage from './pages/RLPage'
import ExplainabilityPage from './pages/ExplainabilityPage'
import UncertaintyPage from './pages/UncertaintyPage'
import MarketPage from './pages/MarketPage'
import SettingsPage from './pages/SettingsPage'
import { apiService } from './utils/api'

const NAV_ITEMS = [
  { path: '/', label: 'Executive', icon: LayoutDashboard, color: '#00d4ff' },
  { path: '/pricing', label: 'Pricing Intel', icon: TrendingUp, color: '#00ff88' },
  { path: '/rl', label: 'RL Dashboard', icon: Brain, color: '#7c3aed' },
  { path: '/explainability', label: 'Explainability', icon: Lightbulb, color: '#ffa500' },
  { path: '/uncertainty', label: 'Uncertainty', icon: AlertCircle, color: '#ff006e' },
  { path: '/market', label: 'Market Intel', icon: BarChart3, color: '#00d4ff' },
  { path: '/settings', label: 'Settings', icon: Settings, color: '#64748b' },
]

function Sidebar({ isOpen, health }) {
  return (
    <aside className={`sidebar fixed left-0 top-0 h-full z-40 flex flex-col transition-all duration-300 ${isOpen ? 'w-56' : 'w-16'}`}>
      {/* Logo */}
      <div className="p-4 border-b border-cyber-border">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg flex items-center justify-center" style={{ background: 'linear-gradient(135deg, #00d4ff, #7c3aed)' }}>
            <Cpu size={18} color="white" />
          </div>
          {isOpen && (
            <div>
              <div className="text-xs font-bold gradient-text leading-none">XAI PRICING</div>
              <div className="text-xs text-gray-500">Intelligence Platform</div>
            </div>
          )}
        </div>
      </div>

      {/* Status */}
      {isOpen && (
        <div className="px-4 py-2 border-b border-cyber-border">
          <div className="flex items-center gap-2">
            <div className={`w-2 h-2 rounded-full ${health ? 'bg-green-400' : 'bg-red-400'}`} style={{ boxShadow: health ? '0 0 6px #00ff88' : '0 0 6px #ff006e' }} />
            <span className="text-xs text-gray-400">{health ? 'System Online' : 'Offline'}</span>
          </div>
          {health && (
            <div className="text-xs text-gray-600 mt-1">Steps: {health.total_steps || 0}</div>
          )}
        </div>
      )}

      {/* Navigation */}
      <nav className="flex-1 py-4 overflow-y-auto">
        {NAV_ITEMS.map(({ path, label, icon: Icon, color }) => (
          <NavLink
            key={path}
            to={path}
            end={path === '/'}
            className={({ isActive }) =>
              `flex items-center gap-3 px-4 py-3 mx-2 rounded-lg mb-1 transition-all duration-200 group
              ${isActive
                ? 'bg-white/5 border border-white/10'
                : 'hover:bg-white/5 border border-transparent'}`
            }
          >
            {({ isActive }) => (
              <>
                <Icon size={18} color={isActive ? color : '#64748b'} style={isActive ? { filter: `drop-shadow(0 0 6px ${color})` } : {}} />
                {isOpen && (
                  <span className={`text-sm font-medium transition-colors ${isActive ? 'text-white' : 'text-gray-500 group-hover:text-gray-300'}`}>
                    {label}
                  </span>
                )}
                {isOpen && isActive && <ChevronRight size={14} color={color} className="ml-auto" />}
              </>
            )}
          </NavLink>
        ))}
      </nav>

      {/* Bottom info */}
      {isOpen && (
        <div className="p-4 border-t border-cyber-border">
          <div className="text-xs text-gray-600 text-center">
            <div className="gradient-text font-semibold">Thompson Sampling</div>
            <div>Primary Algorithm</div>
          </div>
        </div>
      )}
    </aside>
  )
}

function Header({ onToggleSidebar, sidebarOpen, onRunStep, isRunning }) {
  return (
    <header className="fixed top-0 right-0 z-30 h-14 flex items-center px-4 gap-4"
      style={{ left: sidebarOpen ? '224px' : '64px', background: 'rgba(10,10,26,0.9)', backdropFilter: 'blur(12px)', borderBottom: '1px solid rgba(0,212,255,0.1)', transition: 'left 0.3s' }}>
      <button onClick={onToggleSidebar} className="p-2 rounded-lg hover:bg-white/5 transition-colors">
        <div className="w-4 h-0.5 bg-gray-400 mb-1 rounded" />
        <div className="w-4 h-0.5 bg-gray-400 mb-1 rounded" />
        <div className="w-4 h-0.5 bg-gray-400 rounded" />
      </button>

      <div className="flex items-center gap-2">
        <Activity size={16} color="#00d4ff" />
        <span className="text-sm font-semibold gradient-text hidden sm:block">XAI Dynamic Pricing Intelligence</span>
      </div>

      <div className="ml-auto flex items-center gap-3">
        <button
          onClick={onRunStep}
          disabled={isRunning}
          className="btn-primary flex items-center gap-2 text-sm"
          style={{ padding: '6px 16px' }}
        >
          <Zap size={14} />
          {isRunning ? 'Running...' : 'Run Step'}
        </button>

        <div className="flex items-center gap-2 px-3 py-1.5 rounded-lg" style={{ background: 'rgba(0,255,136,0.05)', border: '1px solid rgba(0,255,136,0.2)' }}>
          <Shield size={14} color="#00ff88" />
          <span className="text-xs text-green-400 font-medium">LIVE</span>
        </div>
      </div>
    </header>
  )
}

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [health, setHealth] = useState(null)
  const [isRunning, setIsRunning] = useState(false)
  const [lastStep, setLastStep] = useState(null)

  useEffect(() => {
    const checkHealth = async () => {
      try {
        const h = await apiService.health()
        setHealth(h)
      } catch (e) {
        setHealth(null)
      }
    }
    checkHealth()
    const interval = setInterval(checkHealth, 10000)
    return () => clearInterval(interval)
  }, [])

  const handleRunStep = async () => {
    setIsRunning(true)
    try {
      const result = await apiService.runStep('P001', 'thompson_sampling')
      setLastStep(result)
      // Refresh health
      const h = await apiService.health()
      setHealth(h)
    } catch (e) {
      console.error('Step error:', e)
    } finally {
      setIsRunning(false)
    }
  }

  return (
    <BrowserRouter>
      <div className="min-h-screen">
        <Sidebar isOpen={sidebarOpen} health={health} />
        <Header
          onToggleSidebar={() => setSidebarOpen(v => !v)}
          sidebarOpen={sidebarOpen}
          onRunStep={handleRunStep}
          isRunning={isRunning}
        />

        {/* Main content */}
        <main
          className="min-h-screen pt-14 transition-all duration-300"
          style={{ marginLeft: sidebarOpen ? '224px' : '64px' }}
        >
          <div className="p-6">
            {lastStep && (
              <div className="mb-4 glass-card p-3 flex items-center gap-4 fade-in">
                <Zap size={16} color="#00d4ff" />
                <span className="text-sm text-gray-300">
                  Last: <span className="text-cyan-400 font-medium">{lastStep.action_label}</span> →
                  Revenue: <span className="text-green-400">${lastStep.revenue?.toFixed(2)}</span>  |
                  Reward: <span className="text-purple-400">{lastStep.reward?.toFixed(3)}</span>  |
                  <span className="text-gray-400 ml-1">{lastStep.explanation?.substring(0, 80)}...</span>
                </span>
              </div>
            )}

            <Routes>
              <Route path="/" element={<ExecutivePage />} />
              <Route path="/pricing" element={<PricingPage />} />
              <Route path="/rl" element={<RLPage />} />
              <Route path="/explainability" element={<ExplainabilityPage />} />
              <Route path="/uncertainty" element={<UncertaintyPage />} />
              <Route path="/market" element={<MarketPage />} />
              <Route path="/settings" element={<SettingsPage />} />
            </Routes>
          </div>
        </main>
      </div>
    </BrowserRouter>
  )
}
