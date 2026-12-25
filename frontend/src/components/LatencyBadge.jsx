import { formatMs } from '../format.js'

function Item({ label, value, hint }) {
  return (
    <div className="rounded-lg bg-slate-50 px-3 py-2" title={hint}>
      <div className="text-xs text-slate-500">{label}</div>
      <div className="text-lg font-semibold tabular-nums">{formatMs(value)}</div>
      <div className="text-[11px] leading-tight text-slate-400">{hint}</div>
    </div>
  )
}

// Trois mesures distinctes, de la plus large a la plus etroite.
export default function LatencyBadge({ clientMs, serverMs, inferenceMs }) {
  return (
    <div className="grid grid-cols-3 gap-2">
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
    </div>
  )
}
