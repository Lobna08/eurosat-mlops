import { useRef, useState } from 'react'

// Selection d'une image par glisser-deposer ou via le bouton (clavier : Tab
// puis Entree/Espace). Seul le type MIME est filtre ici : la validation reelle
// (image lisible, taille max) reste du ressort de l'API (400 / 413).
export default function DropZone({ onFileSelected, onRejected }) {
  const inputRef = useRef(null)
  const [dragOver, setDragOver] = useState(false)

  const handleFile = (file) => {
    if (!file) return
    if (!file.type.startsWith('image/')) {
      onRejected(`« ${file.name} » n'est pas une image.`)
      return
    }
    onFileSelected(file)
  }

  const onDrop = (event) => {
    event.preventDefault()
    setDragOver(false)
    handleFile(event.dataTransfer.files[0])
  }

  return (
    <div
      onDragOver={(event) => {
        event.preventDefault()
        setDragOver(true)
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={onDrop}
      className={`flex flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed p-10 text-center transition-colors ${
        dragOver ? 'border-sky-500 bg-sky-50' : 'border-slate-300 bg-white'
      }`}
    >
      <p className="text-slate-700">Glissez-déposez une image satellite ici</p>
      <p className="text-sm text-slate-400">ou</p>
      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        className="rounded-md bg-sky-600 px-4 py-2 font-medium text-white hover:bg-sky-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
      >
        Choisir une image
      </button>
      <p className="text-xs text-slate-500">Image satellite Sentinel-2 (RGB) · JPEG, PNG · 10 Mo maximum</p>
      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(event) => {
          handleFile(event.target.files[0])
          event.target.value = '' // permet de re-choisir le meme fichier
        }}
      />
    </div>
  )
}
