import { useEffect, useState } from 'react'
import { formatArchitecture, formatInt, formatModelFormat, formatPercent } from '../format.js'
import { getHealth, getMetadata } from '../services/api.js'

// hint : precision affichee au survol de la ligne (attribut title).
function Row({ label, hint, children }) {
  return (
    <div
      title={hint}
      className={`flex justify-between gap-4 py-2.5 ${hint ? 'cursor-help' : ''}`}
    >
      <dt className="text-slate-500">{label}</dt>
      <dd className="text-right font-medium">{children}</dd>
    </div>
  )
}

// Etat du service (/health) et fiche du modele servi (/model/metadata).
export default function ModelInfo() {
  const [state, setState] = useState({ status: 'loading' })
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let cancelled = false
    Promise.all([getHealth(), getMetadata()])
      .then(([, metadata]) => {
        if (!cancelled) setState({ status: 'ok', metadata })
      })
      .catch((error) => {
        if (!cancelled) setState({ status: 'error', error })
      })
    return () => {
      cancelled = true
    }
  }, [attempt])

  const retry = () => {
    setState({ status: 'loading' })
    setAttempt((n) => n + 1)
  }

  // Scores du mode servi par l'API (batch 1), avec le nombre d'images mesurees
  const scores = state.metadata?.served_metrics
  const scoreHint = scores && `Mesuré sur ${formatInt(scores.test_images)} images de test`

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-lg font-semibold">Modèle</h2>
        {state.status === 'ok' && (
          <span className="rounded-full bg-emerald-100 px-2.5 py-0.5 text-xs font-medium text-emerald-800">
            En ligne
          </span>
        )}
        {state.status === 'error' && (
          <span className="rounded-full bg-red-100 px-2.5 py-0.5 text-xs font-medium text-red-800">
            Indisponible
          </span>
        )}
      </div>

      {state.status === 'loading' && (
        <p className="animate-pulse text-sm text-slate-500">Connexion à l&apos;API…</p>
      )}

      {state.status === 'error' && (
        <div className="space-y-3 text-sm">
          <p className="text-red-700">{state.error.message}</p>
          <button
            type="button"
            onClick={retry}
            className="rounded-md bg-slate-800 px-3 py-1.5 text-white hover:bg-slate-700"
          >
            Réessayer
          </button>
        </div>
      )}

      {state.status === 'ok' && (
        <dl className="divide-y divide-slate-100 text-sm">
          <Row label="Architecture">{formatArchitecture(state.metadata.architecture)}</Row>
          <Row label="Format">{formatModelFormat(state.metadata.model_format)}</Row>
          <Row label="F1-score" hint={scoreHint}>
            {formatPercent(scores.test_f1_macro)}
          </Row>
          <Row label="Accuracy" hint={scoreHint}>
            {formatPercent(scores.test_accuracy)}
          </Row>
        </dl>
      )}
    </section>
  )
}
