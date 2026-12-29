import { useEffect, useState } from 'react'
import { visualize } from '../services/api.js'

const FRAME = 'w-full rounded-lg border border-slate-200'

// Image originale et carte d'attention (PNG renvoye par l'API) cote a cote.
// Monte apres la prediction : une erreur ici ne masque pas le resultat.
export default function AttentionMap({ file, originalUrl }) {
  const [mapUrl, setMapUrl] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    let active = true
    let url = null
    visualize(file)
      .then((blob) => {
        if (!active) return
        url = URL.createObjectURL(blob)
        setMapUrl(url)
      })
      .catch((err) => {
        if (active) setError(err.message)
      })
    return () => {
      active = false
      if (url) URL.revokeObjectURL(url)
    }
  }, [file])

  return (
    <figure className="space-y-2">
      <h3 className="text-sm font-medium text-slate-700">Carte d&apos;attention</h3>
      <div className="grid grid-cols-2 items-start gap-3">
        <div className="space-y-1">
          <img
            src={originalUrl}
            alt="Image originale"
            className={`${FRAME} [image-rendering:pixelated]`}
          />
          <p className="text-center text-xs text-slate-500">Image originale</p>
        </div>
        <div className="space-y-1">
          {mapUrl && (
            <img
              src={mapUrl}
              alt="Carte d'attention superposée à l'image"
              className={FRAME}
            />
          )}
          {error && (
            <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-800">
              Carte indisponible : {error}
            </p>
          )}
          {!mapUrl && !error && (
            <div
              role="status"
              className="flex aspect-square w-full animate-pulse items-center justify-center rounded-lg bg-slate-100 text-sm text-slate-500 motion-reduce:animate-none"
            >
              Calcul de la carte…
            </div>
          )}
          <p className="text-center text-xs text-slate-500">
            Sombre : faible · jaune : fort (relatif à l&apos;image)
          </p>
        </div>
      </div>
      <figcaption className="text-sm text-slate-600">
        Zones regardées par le modèle, pas une preuve de son raisonnement
      </figcaption>
    </figure>
  )
}
