import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { Sources } from './Sources'
import type { Conversation, Message } from '../store'

const EJEMPLOS = [
  '¿Un comprador con certificación de nivel básico puede integrar un comité de selección?',
  '¿Cuál es el monto máximo total por penalidades en un contrato vigente de S/ 100,000?',
  '¿La garantía de fiel cumplimiento es indispensable para perfeccionar el contrato?',
]

interface Props {
  conversation?: Conversation
  ready: boolean
  loading: boolean
  onSend: (text: string) => void
}

export function Chat({ conversation, ready, loading, onSend }: Props) {
  const [input, setInput] = useState('')
  const endRef = useRef<HTMLDivElement>(null)
  const messages = conversation?.messages ?? []

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages.length, loading])

  function submit() {
    const t = input.trim()
    if (!t || loading || !ready) return
    onSend(t)
    setInput('')
  }

  return (
    <div className="flex flex-col h-full">
      {/* Historial del chat */}
      <div className="flex-1 overflow-y-auto px-5 py-6">
        <div className="max-w-3xl mx-auto space-y-4">
          {messages.length === 0 && !loading && <Empty />}
          {messages.map((m, i) => (
            <Bubble key={i} m={m} />
          ))}
          <div ref={endRef} />
        </div>
      </div>

      {/* Caja de entrada */}
      <div className="border-t border-line bg-surface">
        <div className="max-w-3xl mx-auto px-5 py-3">
          <div className="flex flex-wrap gap-2 mb-2">
            <span className="text-xs text-muted self-center mr-1">Ejemplos:</span>
            {EJEMPLOS.map((ej, i) => (
              <button
                key={i}
                onClick={() => setInput(ej)}
                disabled={loading}
                title={ej}
                className="text-xs text-muted hover:text-primary-700 border border-line hover:border-primary/50 rounded-full px-3 py-1 transition-colors disabled:opacity-40"
              >
                Ejemplo {i + 1}
              </button>
            ))}
          </div>
          <div className="flex items-end gap-2">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  submit()
                }
              }}
              rows={2}
              placeholder="Escribe tu consulta jurídica…  (Enter envía · Shift+Enter = salto de línea)"
              className="flex-1 resize-none rounded-xl border border-line bg-bg px-4 py-3 text-ink placeholder:text-muted/70 focus:outline-none focus:ring-2 focus:ring-primary/40 focus:border-primary"
            />
            <button
              onClick={submit}
              disabled={!ready || loading || !input.trim()}
              className="shrink-0 bg-primary hover:bg-primary-600 text-ink font-semibold rounded-xl px-5 py-3 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
            >
              {loading ? '…' : 'Consultar'}
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}

function Bubble({ m }: { m: Message }) {
  if (m.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="bg-ink text-white rounded-2xl rounded-br-md px-4 py-2.5 max-w-[80%] text-[0.95rem] whitespace-pre-wrap">
          {m.content}
        </div>
      </div>
    )
  }
  return (
    <div className="flex justify-start">
      <div
        className={`bg-surface border shadow-card rounded-2xl rounded-bl-md px-4 py-3 max-w-[85%] ${
          m.error ? 'border-red-200' : 'border-line'
        }`}
      >
        {m.error ? (
          <p className="text-red-600 text-sm">{m.content}</p>
        ) : m.streaming && !m.content ? (
          <Thinking />
        ) : (
          <>
            <div className="prose-rag text-ink text-[0.95rem]">
              <ReactMarkdown>{m.content}</ReactMarkdown>
              {m.streaming && (
                <span className="inline-block w-[3px] h-4 bg-primary align-[-2px] ml-0.5 animate-pulse" />
              )}
            </div>
            {m.sources && <Sources sources={m.sources} unsupported={m.unsupported || []} elapsed={m.elapsed} />}
          </>
        )}
      </div>
    </div>
  )
}

function Empty() {
  return (
    <div className="text-center py-20">
      <span className="inline-block w-3 h-3 rounded-full bg-primary shadow-[0_0_16px_#00e0a7] mb-4" />
      <h2 className="text-xl font-bold text-ink">Consulta jurídica</h2>
      <p className="text-muted mt-1 text-sm max-w-md mx-auto">
        Pregunta sobre el Reglamento de la Ley N° 32069. Cada respuesta razona el caso y cita los
        artículos aplicables, con verificación de citas.
      </p>
    </div>
  )
}

function Thinking() {
  return (
    <div className="flex justify-start">
      <div className="bg-surface border border-line shadow-card rounded-2xl rounded-bl-md px-4 py-3">
        <span className="inline-flex gap-1">
          <span className="w-2 h-2 bg-primary rounded-full animate-bounce" />
          <span className="w-2 h-2 bg-primary rounded-full animate-bounce [animation-delay:0.15s]" />
          <span className="w-2 h-2 bg-primary rounded-full animate-bounce [animation-delay:0.3s]" />
        </span>
      </div>
    </div>
  )
}
