// Client HTTP de l'API EuroSAT. Toutes les requetes passent par l'URL
// relative /api : proxy Vite en dev, proxy nginx en Docker. Aucune URL
// d'API n'est codee en dur ni injectee au build.
const API_BASE = '/api'

export class ApiError extends Error {
  constructor(message, status) {
    super(message)
    this.name = 'ApiError'
    this.status = status // null si l'API est injoignable
  }
}

// Reponse HTTP en succes, ou ApiError avec un message affichable.
async function send(path, options) {
  let response
  try {
    response = await fetch(`${API_BASE}${path}`, options)
  } catch {
    throw new ApiError("API injoignable : vérifiez que le backend est démarré.", null)
  }
  if (!response.ok) {
    let body = null
    try {
      body = await response.json()
    } catch {
      // Corps non JSON (ex. page d'erreur du proxy) : traite ci-dessous
    }
    const detail = typeof body?.detail === 'string' ? body.detail : null
    if (response.status === 503) {
      throw new ApiError(detail ?? 'Modèle non chargé côté serveur (503).', 503)
    }
    if (response.status === 413) {
      // detail de l'API, ou page HTML du proxy si la limite du proxy est depassee
      throw new ApiError(detail ?? 'Fichier trop volumineux (max 10 Mo).', 413)
    }
    if (response.status >= 500 && body === null) {
      // 502/504 du proxy : le backend ne repond pas
      throw new ApiError("API injoignable : vérifiez que le backend est démarré.", null)
    }
    throw new ApiError(detail ?? `Erreur HTTP ${response.status}`, response.status)
  }
  return response
}

async function request(path, options = {}) {
  const response = await send(path, options)
  try {
    return await response.json()
  } catch {
    return null
  }
}

export const getHealth = () => request('/health')

export const getMetadata = () => request('/model/metadata')

// predict est utilise a l'etape 2 (DropZone). La latence client est mesuree
// autour de l'appel complet (envoi + inference + reception).
export async function predict(file) {
  const form = new FormData()
  form.append('file', file)
  const start = performance.now()
  const result = await request('/predict', { method: 'POST', body: form })
  return { ...result, client_latency_ms: performance.now() - start }
}

// Image annotee (PNG) calculee par le backend : le frontend ne fait que l'afficher.
export async function visualize(file) {
  const form = new FormData()
  form.append('file', file)
  const response = await send('/predict/visualize', { method: 'POST', body: form })
  return response.blob()
}
