import { useEffect, useState } from 'react'
import { formatInt, formatPercent } from '../format.js'
import { getHealth, getMetadata } from '../services/api.js'

function Row({ label, children }) {
  return (
    <div className="flex justify-between gap-4 py-1.5">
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
      .then(([health, metadata]) => {
        if (!cancelled) setState({ status: 'ok', health, metadata })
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

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-lg font-semibold">Modèle servi</h2>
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
          <Row label="Modèle">
            {state.metadata.model_name} v{state.metadata.registry_version} (
            {state.metadata.registry_stage})
          </Row>
          <Row label="Architecture">{state.metadata.architecture}</Row>
          <Row label="Format">
            {state.metadata.model_format} · {state.health.providers.join(', ')}
          </Row>
          <Row label="F1 test (mode servi)">
            {formatPercent(state.metadata.served_metrics.test_f1_macro)}
          </Row>
          <Row label="Accuracy test (mode servi)">
            {formatPercent(state.metadata.served_metrics.test_accuracy)}
          </Row>
          <Row label="Images de test">{formatInt(state.metadata.served_metrics.test_images)}</Row>
          <Row label="Intégrité (MD5)">
            {state.health.md5_verified ? 'vérifiée' : 'non vérifiée'}
          </Row>
          <Row label="GPU côté serveur">
            {state.health.gpu_available ? 'oui' : 'non (inférence CPU)'}
          </Row>
        </dl>
      )}
    </section>
  )
}
