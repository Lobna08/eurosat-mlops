import Classifier from './components/Classifier.jsx'
import ModelInfo from './components/ModelInfo.jsx'

// Icone decorative de l'en-tete : tuile satellite decoupee en patches.
function Logo() {
  return (
    <span
      aria-hidden="true"
      className="grid h-11 w-11 shrink-0 grid-cols-2 gap-1 rounded-xl bg-sky-700 p-2.5"
    >
      <span className="rounded-xs bg-white" />
      <span className="rounded-xs bg-sky-300" />
      <span className="rounded-xs bg-emerald-300" />
      <span className="rounded-xs bg-white/70" />
    </span>
  )
}

export default function App() {
  return (
    <>
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl items-center gap-4 px-6 py-5">
          <Logo />
          <div>
            <h1 className="text-xl font-semibold tracking-tight text-slate-900 sm:text-2xl">
              Classification d&apos;images satellite EuroSAT
            </h1>
            <p className="mt-0.5 text-sm text-slate-600 sm:text-base">
              Identifiez le type d&apos;occupation du sol d&apos;une image satellite grâce à un
              Vision Transformer.
            </p>
          </div>
        </div>
      </header>
      <main className="mx-auto grid max-w-6xl items-start gap-6 px-6 py-8 lg:grid-cols-[minmax(0,1fr)_22rem]">
        <Classifier />
        <ModelInfo />
      </main>
    </>
  )
}
