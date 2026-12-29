/** @type {import('tailwindcss').Config} */
// Paleta extraída de moonlabsai.com (variables CSS de la propia página).
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        primary: { DEFAULT: '#00e0a7', 600: '#00c493', 700: '#00a37b' }, // verde menta de marca
        ink: '#0f172a',      // texto principal (slate-900)
        muted: '#64748b',    // texto secundario (slate-500)
        bg: '#f8fafc',       // fondo (off-white)
        surface: '#ffffff',  // tarjetas
        soft: '#f1f5f9',     // fondos suaves (slate-100)
        line: '#e2e8f0',     // bordes (slate-200)
      },
      fontFamily: {
        sans: ['ui-sans-serif', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
      },
      boxShadow: {
        card: '0 1px 3px rgba(15,23,42,0.06), 0 8px 24px rgba(15,23,42,0.04)',
      },
    },
  },
  plugins: [],
}
