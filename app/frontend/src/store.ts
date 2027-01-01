import { useEffect, useState } from 'react'

export interface Message {
  role: 'user' | 'assistant'
  content: string
  sources?: string[]
  unsupported?: string[]
  elapsed?: number
  error?: boolean
  streaming?: boolean
}

export interface Conversation {
  id: string
  title: string
  messages: Message[]
  createdAt: number
}

const KEY = 'rag_normativo_32069_conversations'

function load(): Conversation[] {
  try {
    return JSON.parse(localStorage.getItem(KEY) || '[]')
  } catch {
    return []
  }
}

// Hook que mantiene el historial de conversaciones persistido en localStorage.
export function useConversations() {
  const [conversations, setConversations] = useState<Conversation[]>(load)
  const [activeId, setActiveId] = useState<string>(() => load()[0]?.id || '')

  useEffect(() => {
    localStorage.setItem(KEY, JSON.stringify(conversations))
  }, [conversations])

  function newConversation(): string {
    const id = crypto.randomUUID()
    const conv: Conversation = { id, title: 'Nueva consulta', messages: [], createdAt: Date.now() }
    setConversations((prev) => [conv, ...prev])
    setActiveId(id)
    return id
  }

  function deleteConversation(id: string) {
    setConversations((prev) => {
      const next = prev.filter((c) => c.id !== id)
      if (id === activeId) setActiveId(next[0]?.id || '')
      return next
    })
  }

  function addMessage(id: string, msg: Message) {
    setConversations((prev) =>
      prev.map((c) => {
        if (c.id !== id) return c
        const isFirstUser = c.messages.length === 0 && msg.role === 'user'
        return {
          ...c,
          title: isFirstUser ? msg.content.slice(0, 48) : c.title,
          messages: [...c.messages, msg],
        }
      }),
    )
  }

  // Añade texto al último mensaje (para el streaming token a token).
  function appendToLast(id: string, text: string) {
    setConversations((prev) =>
      prev.map((c) => {
        if (c.id !== id || c.messages.length === 0) return c
        const messages = [...c.messages]
        const last = messages[messages.length - 1]
        messages[messages.length - 1] = { ...last, content: last.content + text }
        return { ...c, messages }
      }),
    )
  }

  // Aplica un parche al último mensaje (p.ej. fuentes/guardrail al terminar el stream).
  function patchLast(id: string, patch: Partial<Message>) {
    setConversations((prev) =>
      prev.map((c) => {
        if (c.id !== id || c.messages.length === 0) return c
        const messages = [...c.messages]
        messages[messages.length - 1] = { ...messages[messages.length - 1], ...patch }
        return { ...c, messages }
      }),
    )
  }

  return {
    conversations,
    activeId,
    setActiveId,
    newConversation,
    deleteConversation,
    addMessage,
    appendToLast,
    patchLast,
  }
}
