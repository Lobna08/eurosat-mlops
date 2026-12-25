import { labelFr } from '../classLabels.js'
import { formatPercent } from '../format.js'

// Barres des 10 probabilites, triees par ordre decroissant. L'animation est
// purement CSS (keyframes grow-x) : le composant est remonte a chaque resultat.
export default function ProbabilityBars({ probabilities, predictedClass }) {
  const rows = Object.entries(probabilities).sort((a, b) => b[1] - a[1])
  return (
    <ul className="space-y-2" aria-label="Probabilités par classe">
      {rows.map(([name, p]) => {
        const top = name === predictedClass
        return (
          <li key={name} className="text-sm">
            <div className="mb-0.5 flex justify-between">
              <span className={top ? 'font-semibold text-slate-900' : 'text-slate-600'}>
                {labelFr(name)} <span className="text-xs text-slate-400">({name})</span>
              </span>
              <span className="tabular-nums text-slate-700">{formatPercent(p)}</span>
            </div>
            <div className="h-2.5 overflow-hidden rounded-full bg-slate-100">
              <div
                className={`animate-grow-x h-full origin-left rounded-full motion-reduce:animate-none ${
                  top ? 'bg-sky-600' : 'bg-slate-400'
                }`}
                style={{ width: `${p * 100}%` }}
              />
            </div>
          </li>
        )
      })}
    </ul>
  )
}
