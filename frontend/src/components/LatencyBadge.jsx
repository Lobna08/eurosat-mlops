import { formatMs } from '../format.js'

// L'explication de chaque mesure s'affiche au survol (attribut title).
function Item({ label, value, hint }) {
  return (
    <div className="cursor-help rounded-lg bg-slate-50 px-3 py-3 sm:px-4" title={hint}>
      <dt className="text-xs text-slate-500">{label}</dt>
      <dd className="mt-0.5 text-lg font-semibold tabular-nums">{formatMs(value)}</dd>
    </div>
  )
}

// Trois mesures distinctes, de la plus large a la plus etroite.
export default function LatencyBadge({ clientMs, serverMs, inferenceMs }) {
  return (
    <dl className="grid grid-cols-3 gap-3">
      <Item
        label="Latence client"
        value={clientMs}
        hint="Navigateur : envoi + traitement serveur + réception"
      />
      <Item
        label="Latence serveur"
        value={serverMs}
        hint="API : décodage + prétraitement + inférence"
      />
      <Item label="Temps d'inférence" value={inferenceMs} hint="ONNX Runtime (CPU) seul" />
    </dl>
  )
}
