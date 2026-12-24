import { useEffect, useRef, useState } from 'react'
import { labelFr } from '../classLabels.js'
import { formatKo, formatPercent } from '../format.js'
import { predict } from '../services/api.js'
import DropZone from './DropZone.jsx'
import LatencyBadge from './LatencyBadge.jsx'
import ProbabilityBars from './ProbabilityBars.jsx'

const IDLE = { status: 'idle', result: null, error: null }

function Spinner() {
  return (
    <span
      aria-hidden="true"
      className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white"
    />
  )
}

// Parcours complet : choix de l'image -> apercu -> classification -> resultat.
export default function Classifier() {
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [run, setRun] = useState(IDLE)
  // Identifiant de la requete en cours : une reponse dont l'identifiant n'est
  // plus le courant (image changee entre-temps) est ignoree.
  const requestId = useRef(0)

  // Libere l'URL d'apercu precedente quand elle change, et au demontage.
  useEffect(() => {
    if (!previewUrl) return undefined
    return () => URL.revokeObjectURL(previewUrl)
  }, [previewUrl])

  const selectFile = (newFile) => {
    requestId.current += 1
    setFile(newFile)
    setPreviewUrl(newFile ? URL.createObjectURL(newFile) : null)
    setRun(IDLE)
  }

  const reject = (message) => {
    requestId.current += 1
    setRun({ status: 'error', result: null, error: message })
  }

  const classify = async () => {
    const id = ++requestId.current
    setRun({ status: 'loading', result: null, error: null })
    try {
      const result = await predict(file)
      if (id === requestId.current) setRun({ status: 'done', result, error: null })
    } catch (error) {
      if (id === requestId.current) {
        setRun({ status: 'error', result: null, error: error.message })
      }
    }
  }

  const loading = run.status === 'loading'
  const result = run.result

  return (
    <section className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <h2 className="text-lg font-semibold">Image à classer</h2>

      {!file && <DropZone onFileSelected={selectFile} onRejected={reject} />}

      {file && (
        <div className="flex flex-col gap-4 sm:flex-row sm:items-start">
          <img
            src={previewUrl}
            alt={`Aperçu de ${file.name}`}
            className="h-48 w-48 rounded-lg border border-slate-200 object-cover [image-rendering:pixelated]"
          />
          <div className="space-y-3 text-sm">
            <p className="break-all text-slate-600">
              {file.name} · {formatKo(file.size)}
            </p>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={classify}
                disabled={loading}
                className="inline-flex items-center gap-2 rounded-md bg-sky-600 px-4 py-2 font-medium text-white hover:bg-sky-700 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {loading && <Spinner />}
                {loading ? 'Classification en cours…' : 'Lancer la classification'}
              </button>
              <button
                type="button"
                onClick={() => selectFile(null)}
                className="rounded-md border border-slate-300 px-4 py-2 font-medium text-slate-700 hover:bg-slate-50"
              >
                Changer d&apos;image
              </button>
            </div>
          </div>
        </div>
      )}

      {run.status === 'error' && (
        <p role="alert" className="rounded-lg bg-red-50 px-4 py-3 text-sm text-red-800">
          {run.error}
        </p>
      )}

      {run.status === 'done' && (
        <div className="space-y-4 border-t border-slate-100 pt-4" aria-live="polite">
          <div>
            <p className="text-sm text-slate-500">Classe prédite</p>
            <p className="text-3xl font-bold text-sky-700">{labelFr(result.predicted_class)}</p>
            <p className="text-sm text-slate-500">
              {result.predicted_class} · confiance {formatPercent(result.confidence)}
            </p>
          </div>
          <ProbabilityBars
            probabilities={result.probabilities}
            predictedClass={result.predicted_class}
          />
          <LatencyBadge
            clientMs={result.client_latency_ms}
            serverMs={result.server_latency_ms}
            inferenceMs={result.inference_ms}
          />
        </div>
      )}
    </section>
  )
}
