// Cliente de la API FastAPI del backend RAG.

export interface AskResponse {
  answer: string
  sources: string[]
  unsupported: string[]
  elapsed: number
}

export interface Health {
  status: string
  ready: boolean
  model: string
  document: string
  doc_file: string
}

export interface StreamDone {
  sources: string[]
  unsupported: string[]
  elapsed: number
}

const JSON_HEADERS = { 'Content-Type': 'application/json' }

export async function getHealth(): Promise<Health> {
  const r = await fetch('/api/health')
  if (!r.ok) throw new Error('health check failed')
  return r.json()
}

export async function ask(question: string): Promise<AskResponse> {
  const r = await fetch('/api/ask', {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify({ question }),
  })
  if (!r.ok) throw new Error('Error en la consulta')
  return r.json()
}

// Consulta con STREAMING (SSE): onDelta por cada fragmento de texto; onDone al final
// con las fuentes recuperadas y el resultado del guardrail.
export async function askStream(
  question: string,
  onDelta: (text: string) => void,
  onDone: (done: StreamDone) => void,
): Promise<void> {
  const r = await fetch('/api/ask/stream', {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify({ question }),
  })
  if (!r.ok || !r.body) throw new Error('Error en la consulta')

  const reader = r.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const events = buffer.split('\n\n')
    buffer = events.pop() || '' // resto incompleto
    for (const ev of events) {
      const line = ev.trim()
      if (!line.startsWith('data:')) continue
      let payload: any
      try {
        payload = JSON.parse(line.slice(5).trim())
      } catch {
        continue
      }
      if (payload.type === 'delta') onDelta(payload.text)
      else if (payload.type === 'done') onDone(payload)
      else if (payload.type === 'error') throw new Error(payload.message || 'Error del servidor')
    }
  }
}

// ---- Ingesta de documentos (portal de carga) ----

export interface DocInfo {
  nombre: string
  parents: number
  children: number
}

export interface JobStatus {
  job_id: string
  filename: string
  fase: string
  label: string
  progress: number
  doc: DocInfo | null
  error: string | null
  elapsed: number
}

export async function getDocuments(): Promise<{ count: number; documents: DocInfo[] }> {
  const r = await fetch('/api/documents')
  if (!r.ok) throw new Error('no se pudo listar documentos')
  return r.json()
}

export async function ingestFile(file: File): Promise<{ job_id?: string; error?: string }> {
  const fd = new FormData()
  fd.append('file', file)
  const r = await fetch('/api/ingest', { method: 'POST', body: fd })
  if (!r.ok) throw new Error('error al subir el documento')
  return r.json()
}

export async function ingestPath(path: string): Promise<{ job_id?: string; error?: string }> {
  const r = await fetch('/api/ingest/path', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path }),
  })
  if (!r.ok) throw new Error('error al ingestar por ruta')
  return r.json()
}

export async function getJob(jobId: string): Promise<JobStatus> {
  const r = await fetch(`/api/ingest/${jobId}`)
  if (!r.ok) throw new Error('job no encontrado')
  return r.json()
}
