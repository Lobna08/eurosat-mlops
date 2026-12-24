// Message permanent : rappelle le domaine de validite du modele.
export default function InputNotice() {
  return (
    <div
      role="note"
      className="rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900"
    >
      Le modèle attend une image satellite de type <strong>Sentinel-2 (RGB)</strong> et
      répondra toujours l&apos;une des <strong>10 classes EuroSAT</strong>, même pour une
      image hors domaine.
    </div>
  )
}
