import InputNotice from './components/InputNotice.jsx'
import ModelInfo from './components/ModelInfo.jsx'

export default function App() {
  return (
    <div className="mx-auto max-w-5xl space-y-6 px-4 py-8">
      <header>
        <h1 className="text-2xl font-bold">Classification d&apos;images satellite EuroSAT</h1>
        <p className="text-slate-600">
          Classification d&apos;une image en 10 classes d&apos;occupation du sol. Le modèle
          servi et ses métriques sont décrits par l&apos;API (encadré « Modèle servi »).
        </p>
      </header>
      <InputNotice />
      <div className="grid gap-6 md:grid-cols-[2fr_1fr]">
        <section className="rounded-xl border border-dashed border-slate-300 bg-white p-5 text-sm text-slate-500">
          Zone d&apos;import et galerie d&apos;exemples : étapes 2 et 3.
        </section>
        <ModelInfo />
      </div>
    </div>
  )
}
