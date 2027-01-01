import { useEffect, useRef, useState } from 'react'
import { getDocuments, ingestFile, ingestPath, getJob, type DocInfo, type JobStatus } from '../api'

const FASES = [
  { key: 'recibido', label: 'Recibido' },
  { key: 'ocr', label: 'OCR (MinerU)' },
  { key: 'chunking', label: 'Chunking' },
  { key: 'embeddings', label: 'Embeddings' },
  { key: 'indexado', label: 'Indexado' },
]
const LEY_PATH = import.meta.env.VITE_DEMO_PDF_PATH || 'data/docs/completos/2300373-1.pdf'

export function Carga({ ready }: { ready: boolean }) {
  const [docs, setDocs] = useState<DocInfo[]>([])
  const [count, setCount] = useState(0)
  const [job, setJob] = useState<JobStatus | null>(null)
  const [err, setErr] = useState('')
  const fileRef = useRef<HTMLInputElement>(null)

  async function refreshDocs() {
    try {
      const d = await getDocuments()
      setDocs(d.documents)
      setCount(d.count)
    } catch {
      /* backend no listo */
    }
  }

  useEffect(() => {
    refreshDocs()
  }, [])

  // Polling del job en curso
  useEffect(() => {
    if (!job || job.fase === 'indexado' || job.fase === 'error') return
    const id = setInterval(async () => {
      try {
        const s = await getJob(job.job_id)
        setJob(s)
        if (s.fase === 'indexado') refreshDocs()
      } catch {
        /* reintenta */
      }
    }, 1500)
    return () => clearInterval(id)
  }, [job?.job_id, job?.fase])

  async function start(p: Promise<{ job_id?: string; error?: string }>) {
    setErr('')
    try {
      const r = await p
      if (r.error) return setErr(r.error)
      if (r.job_id)
        setJob({ job_id: r.job_id, filename: '', fase: 'recibido', label: 'Documento recibido', progress: 0.2, doc: null, error: null, elapsed: 0 })
    } catch (e: any) {
      setErr(e.message || 'Error')
    }
  }

  const activo = !!job && job.fase !== 'indexado' && job.fase !== 'error'
  const faseIdx = job ? FASES.findIndex((f) => f.key === job.fase) : -1

  return (
    <div className="max-w-3xl mx-auto px-5 py-6 space-y-5">
      {/* Conteo */}
      <div className="flex items-end justify-between">
        <div>
          <h2 className="text-xl font-bold text-ink">Portal de carga</h2>
          <p className="text-sm text-muted">Sube documentos nuevos al índice del RAG.</p>
        </div>
        <div className="text-right">
          <div className="text-3xl font-bold text-primary-700 leading-none">{count}</div>
          <div className="text-xs text-muted">documento(s) procesado(s)</div>
        </div>
      </div>

      {/* Zona de carga */}
      <div className="bg-surface rounded-2xl shadow-card border border-line p-5">
        <input
          ref={fileRef}
          type="file"
          accept="application/pdf"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0]
            if (f) start(ingestFile(f))
            e.target.value = ''
          }}
        />
        <div className="flex flex-col sm:flex-row gap-3">
          <button
            onClick={() => fileRef.current?.click()}
            disabled={!ready || activo}
            className="flex-1 border-2 border-dashed border-line hover:border-primary/50 rounded-xl px-4 py-6 text-muted hover:text-primary-700 transition-colors disabled:opacity-40"
          >
            <div className="text-2xl mb-1">⬆️</div>
            <div className="font-medium">Seleccionar PDF para subir</div>
            <div className="text-xs">se procesa: OCR → chunking → embeddings → índice</div>
          </button>
        </div>
        <div className="mt-3 flex items-center gap-2">
          <button
            onClick={() => start(ingestPath(LEY_PATH))}
            disabled={!ready || activo}
            className="text-xs text-muted hover:text-primary-700 border border-line hover:border-primary/50 rounded-full px-3 py-1 transition-colors disabled:opacity-40"
          >
            Ingestar Ley 32069 (2300373-1.pdf)
          </button>
          <span className="text-xs text-muted">atajo de demostración (PDF ya en disco)</span>
        </div>
      </div>

      {err && (
        <div className="bg-red-50 border border-red-200 text-red-700 rounded-xl px-4 py-3 text-sm">{err}</div>
      )}

      {/* Estado de la ingesta en curso / finalizada */}
      {job && (
        <div className="bg-surface rounded-2xl shadow-card border border-line p-5">
          <div className="flex items-center justify-between mb-4">
            <span className="text-sm font-medium text-ink">
              {job.filename || 'Procesando documento'}
            </span>
            <span className="text-xs text-muted">⏱️ {job.elapsed}s</span>
          </div>

          {/* Stepper de fases */}
          <div className="flex items-center">
            {FASES.map((f, i) => {
              const done = job.fase === 'error' ? i < faseIdx : i < faseIdx || job.fase === 'indexado'
              const current = i === faseIdx && job.fase !== 'indexado' && job.fase !== 'error'
              return (
                <div key={f.key} className="flex items-center flex-1 last:flex-none">
                  <div className="flex flex-col items-center">
                    <div
                      className={`w-8 h-8 rounded-full flex items-center justify-center text-sm font-semibold ${
                        done || job.fase === 'indexado'
                          ? 'bg-primary text-ink'
                          : current
                            ? 'bg-primary/20 text-primary-700 ring-2 ring-primary animate-pulse'
                            : 'bg-soft text-muted'
                      }`}
                    >
                      {done || (job.fase === 'indexado' && i <= faseIdx) ? '✓' : i + 1}
                    </div>
                    <span className={`mt-1 text-[0.65rem] ${current ? 'text-ink font-medium' : 'text-muted'}`}>
                      {f.label}
                    </span>
                  </div>
                  {i < FASES.length - 1 && (
                    <div className={`flex-1 h-0.5 mx-1 mb-4 ${i < faseIdx || job.fase === 'indexado' ? 'bg-primary' : 'bg-line'}`} />
                  )}
                </div>
              )
            })}
          </div>

          {/* Mensaje de fase actual */}
          <div className="mt-4 text-sm">
            {job.fase === 'error' ? (
              <span className="text-red-600">✗ {job.error}</span>
            ) : job.fase === 'indexado' ? (
              <span className="text-primary-700">
                ✓ {job.label} — {job.doc?.parents} artículos · {job.doc?.children} fragmentos añadidos al índice.
              </span>
            ) : (
              <span className="text-muted flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-primary animate-pulse" /> {job.label}
              </span>
            )}
          </div>
        </div>
      )}

      {/* Documentos procesados */}
      <div className="bg-surface rounded-2xl shadow-card border border-line p-5">
        <h3 className="text-sm font-semibold text-ink mb-3">Documentos en el índice</h3>
        {docs.length === 0 ? (
          <p className="text-sm text-muted">Aún no hay documentos.</p>
        ) : (
          <ul className="divide-y divide-line">
            {docs.map((d, i) => (
              <li key={i} className="py-2 flex items-center justify-between text-sm">
                <span className="text-ink truncate">📄 {d.nombre}</span>
                <span className="text-xs text-muted shrink-0 ml-3">
                  {d.parents} artículos · {d.children} fragmentos
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  )
}
