import { useEffect, useState } from 'react'
import { getHealth, askStream, type Health } from './api'
import { Chat } from './components/Chat'
import { Carga } from './components/Carga'
import { useConversations, type Conversation } from './store'

export default function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [loading, setLoading] = useState(false)
  const [view, setView] = useState<'consulta' | 'documentos'>('consulta')
  const {
    conversations,
    activeId,
    setActiveId,
    newConversation,
    deleteConversation,
    addMessage,
    appendToLast,
    patchLast,
  } = useConversations()

  useEffect(() => {
    let stop = false
    const poll = async () => {
      try {
        const h = await getHealth()
        if (!stop) setHealth(h)
      } catch {
        /* backend aún no responde */
      }
    }
    poll()
    const id = setInterval(poll, 4000)
    return () => {
      stop = true
      clearInterval(id)
    }
  }, [])

  const ready = health?.ready ?? false
  const active = conversations.find((c) => c.id === activeId)

  async function handleSend(text: string) {
    let id = activeId
    if (!id) id = newConversation()
    addMessage(id, { role: 'user', content: text })
    addMessage(id, { role: 'assistant', content: '', streaming: true }) // se irá llenando
    setLoading(true)
    try {
      await askStream(
        text,
        (delta) => appendToLast(id, delta),
        (done) =>
          patchLast(id, {
            sources: done.sources,
            unsupported: done.unsupported,
            elapsed: done.elapsed,
            streaming: false,
          }),
      )
    } catch (e: any) {
      patchLast(id, {
        content: e.message || 'Error de conexión con el servidor.',
        error: true,
        streaming: false,
      })
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="h-full flex flex-col">
      {/* Header */}
      <header className="border-b border-line bg-surface">
        <div className="px-5 py-3 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <span className="inline-block w-2.5 h-2.5 rounded-full bg-primary shadow-[0_0_12px_#00e0a7]" />
            <div>
              <h1 className="text-lg font-bold tracking-tight leading-none">
                rag-normativo-32069 <span className="text-muted font-medium">· Asistente Normativo</span>
              </h1>
              <p className="text-[0.7rem] text-muted mt-0.5">RAG sobre la Ley N° 32069 y su Reglamento</p>
            </div>
          </div>
          <div className="flex items-center gap-2 text-xs">
            <span className={`inline-block w-2 h-2 rounded-full ${ready ? 'bg-primary' : 'bg-amber-400 animate-pulse'}`} />
            <span className="text-muted hidden sm:inline">{ready ? health?.model || 'en línea' : 'cargando modelo…'}</span>
          </div>
        </div>
        <div className="px-5 flex gap-1">
          <TabButton label="Consulta jurídica" active={view === 'consulta'} onClick={() => setView('consulta')} />
          <TabButton label="Documentos" active={view === 'documentos'} onClick={() => setView('documentos')} />
        </div>
      </header>

      {/* Cuerpo */}
      {view === 'consulta' ? (
        <div className="flex-1 flex min-h-0">
          <aside className="w-64 border-r border-line bg-surface hidden md:flex flex-col">
            <div className="p-3">
              <button
                onClick={() => newConversation()}
                className="w-full bg-primary hover:bg-primary-600 text-ink font-semibold rounded-xl px-4 py-2.5 text-sm transition-colors"
              >
                + Nueva consulta
              </button>
            </div>
            <div className="px-3 pb-1 text-[0.7rem] uppercase tracking-wide text-muted">Historial</div>
            <div className="flex-1 overflow-y-auto px-2 pb-3 space-y-1">
              {conversations.length === 0 && (
                <p className="text-xs text-muted px-3 py-4">Aún no hay conversaciones.</p>
              )}
              {conversations.map((c) => (
                <ConvItem
                  key={c.id}
                  conv={c}
                  active={c.id === activeId}
                  onSelect={() => setActiveId(c.id)}
                  onDelete={() => deleteConversation(c.id)}
                />
              ))}
            </div>
          </aside>

          <main className="flex-1 min-w-0 bg-bg">
            <Chat conversation={active} ready={ready} loading={loading} onSend={handleSend} />
          </main>
        </div>
      ) : (
        <main className="flex-1 min-w-0 bg-bg overflow-y-auto">
          <Carga ready={ready} />
        </main>
      )}
    </div>
  )
}

function TabButton({ label, active, onClick }: { label: string; active: boolean; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      className={`px-4 py-2.5 text-sm font-medium border-b-2 -mb-px transition-colors ${
        active ? 'border-primary text-ink' : 'border-transparent text-muted hover:text-ink'
      }`}
    >
      {label}
    </button>
  )
}

function ConvItem({
  conv,
  active,
  onSelect,
  onDelete,
}: {
  conv: Conversation
  active: boolean
  onSelect: () => void
  onDelete: () => void
}) {
  return (
    <div
      className={`group flex items-center gap-1 rounded-lg px-3 py-2 cursor-pointer transition-colors ${
        active ? 'bg-primary/10 text-ink' : 'hover:bg-soft text-muted'
      }`}
      onClick={onSelect}
    >
      <span className="flex-1 truncate text-sm">{conv.title || 'Nueva consulta'}</span>
      <button
        onClick={(e) => {
          e.stopPropagation()
          onDelete()
        }}
        className="opacity-0 group-hover:opacity-100 text-muted hover:text-red-500 text-xs px-1 transition-opacity"
        title="Eliminar"
      >
        ✕
      </button>
    </div>
  )
}
