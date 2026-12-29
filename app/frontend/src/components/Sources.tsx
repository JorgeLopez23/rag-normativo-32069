import { useState } from 'react'

interface Props {
  sources: string[]
  unsupported: string[]
  elapsed?: number
}

// Panel colapsable con los artículos del Reglamento recuperados + aviso del guardrail de citas.
export function Sources({ sources, unsupported, elapsed }: Props) {
  const [open, setOpen] = useState(false)
  if (!sources?.length) return null
  return (
    <div className="mt-4 border-t border-line pt-3">
      <div className="flex items-center justify-between">
        <button
          onClick={() => setOpen(!open)}
          className="text-sm font-medium text-muted hover:text-ink flex items-center gap-1.5 transition-colors"
        >
          <span className="text-primary-700">{open ? '▾' : '▸'}</span>
          {sources.length} artículo(s) recuperado(s) del Reglamento
        </button>
        {typeof elapsed === 'number' && (
          <span className="text-xs text-muted">⏱️ {elapsed}s</span>
        )}
      </div>

      {unsupported?.length > 0 ? (
        <div className="mt-2 text-xs rounded-md bg-amber-50 text-amber-700 border border-amber-200 px-3 py-2">
          ⚠️ Guardrail: citas sin respaldo en el contexto → {unsupported.join(', ')}
        </div>
      ) : (
        <div className="mt-2 text-xs rounded-md bg-primary/10 text-primary-700 border border-primary/30 px-3 py-2">
          ✓ Guardrail: todas las citas están respaldadas por los artículos recuperados
        </div>
      )}

      {open && (
        <div className="mt-2 space-y-2">
          {sources.map((s, i) => (
            <pre
              key={i}
              className="text-xs bg-soft border border-line rounded-md p-3 whitespace-pre-wrap text-muted max-h-52 overflow-auto"
            >
              {s}
            </pre>
          ))}
        </div>
      )}
    </div>
  )
}
