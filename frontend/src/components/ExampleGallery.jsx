import examples from '../examples.json'
import { labelFr } from '../classLabels.js'

// Galerie d'exemples : 1 image par classe tiree du split TEST (seed 42, voir
// src/data/make_gallery.py). Un clic transforme la vignette en File et la
// passe au meme chemin de code que l'upload.
export default function ExampleGallery({ onPick, disabled }) {
  const pick = async (example) => {
    const response = await fetch(`/${example.file}`)
    const blob = await response.blob()
    const name = example.file.split('/').pop()
    onPick(new File([blob], name, { type: blob.type || 'image/jpeg' }), example.label)
  }

  return (
    <div className="space-y-3">
      <h3 className="text-sm font-medium text-slate-700">
        Ou essayez une image du jeu de test
      </h3>
      <ul className="grid grid-cols-3 gap-3 sm:grid-cols-5">
        {examples.map((example) => (
          <li key={example.file}>
            <button
              type="button"
              disabled={disabled}
              onClick={() => pick(example)}
              title={`${labelFr(example.label)} — classer cette image`}
              className="group flex h-full w-full flex-col overflow-hidden rounded-lg border border-slate-200 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <img
                src={`/${example.file}`}
                alt={`Image satellite du jeu de test, classe réelle : ${labelFr(example.label)}`}
                className="aspect-square w-full object-cover transition-transform [image-rendering:pixelated] group-hover:scale-105"
              />
              <span className="flex min-h-9 w-full grow items-center justify-center px-1 py-0.5 text-center text-[11px] leading-tight text-slate-600 [overflow-wrap:anywhere]">
                {labelFr(example.label)}
              </span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  )
}
