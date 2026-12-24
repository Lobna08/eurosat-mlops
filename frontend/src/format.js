// Formatage des nombres a la francaise (virgule decimale, espace des milliers).
const NBSP = '\u00a0'

const decimals = (digits) =>
  new Intl.NumberFormat('fr-FR', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })

const PCT = decimals(2)
const MS = decimals(1)
const INT = new Intl.NumberFormat('fr-FR')

// Probabilite (0-1) en pourcentage a 2 decimales. L'arrondi ne doit pas faire
// croire a une certitude : une valeur non nulle qui s'arrondirait a 0,00
// s'affiche « < 0,01 % », une valeur < 1 qui s'arrondirait a 100,00 s'affiche
// « > 99,99 % ».
export function formatPercent(p) {
  const value = p * 100
  if (value > 0 && value < 0.005) return `<${NBSP}${PCT.format(0.01)}${NBSP}%`
  if (value < 100 && value >= 99.995) return `>${NBSP}${PCT.format(99.99)}${NBSP}%`
  return `${PCT.format(value)}${NBSP}%`
}

export const formatMs = (ms) => `${MS.format(ms)}${NBSP}ms`

export const formatKo = (bytes) => `${MS.format(bytes / 1024)}${NBSP}Ko`

export const formatInt = (n) => INT.format(n)
