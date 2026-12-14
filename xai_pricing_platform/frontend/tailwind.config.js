/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        cyber: {
          blue: '#00d4ff',
          purple: '#7c3aed',
          green: '#00ff88',
          pink: '#ff006e',
          dark: '#0a0a1a',
          card: '#0f1729',
          border: '#1e3a5f',
        }
      },
      backgroundImage: {
        'gradient-cyber': 'linear-gradient(135deg, #0a0a1a 0%, #0f1729 50%, #0a0a2a 100%)',
      }
    },
  },
  plugins: [],
}
