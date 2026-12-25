const API_URL = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')

export async function sendChat(message, history) {
  const res = await fetch(`${API_URL}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      message,
      history: history.map(({ role, content }) => ({ role, content })),
    }),
  })

  if (!res.ok) {
    let detail = 'Request failed'
    try {
      const data = await res.json()
      detail = data.detail || detail
    } catch {
      /* ignore */
    }
    throw new Error(typeof detail === 'string' ? detail : 'Request failed')
  }

  return res.json()
}

export async function sendChatStream(message, history, { onToken, onSources, onRoutes, onReplace } = {}) {
  const res = await fetch(`${API_URL}/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      message,
      history: history.map(({ role, content }) => ({ role, content })),
    }),
  })

  if (!res.ok) {
    let detail = 'Request failed'
    if (res.status === 429) {
      detail = 'Too many questions. Please wait a bit and try again.'
    }
    try {
      const data = await res.json()
      if (typeof data.detail === 'string') detail = data.detail
    } catch {
      /* ignore */
    }
    throw new Error(detail)
  }
  if (!res.body) {
    throw new Error('Request failed')
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const parts = buffer.split('\n\n')
    buffer = parts.pop() || ''

    for (const part of parts) {
      const line = part
        .split('\n')
        .find((l) => l.startsWith('data: '))
      if (!line) continue
      const data = JSON.parse(line.slice(6))
      if (data.event === 'token' && data.token) onToken?.(data.token)
      if (data.event === 'replace' && data.token) onReplace?.(data.token)
      if (data.event === 'sources') {
        if (data.sources) onSources?.(data.sources)
        if (data.routes) onRoutes?.(data.routes)
      }
      if (data.event === 'error') throw new Error(data.error || 'Stream failed')
    }
  }
}

export async function fetchChatHistory(limit = 20) {
  const res = await fetch(`${API_URL}/chat/history?limit=${limit}`)

  if (!res.ok) {
    let detail = 'Could not load chat history'
    try {
      const data = await res.json()
      if (typeof data.detail === 'string') detail = data.detail
    } catch {
      /* ignore */
    }
    throw new Error(detail)
  }

  return res.json()
}

export async function sendFeedback({ rating, question, answer, sources, routes }) {
  const res = await fetch(`${API_URL}/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      rating,
      question,
      answer,
      sources: sources || [],
      routes: routes || [],
    }),
  })

  if (!res.ok) {
    let detail = 'Could not save feedback'
    try {
      const data = await res.json()
      if (typeof data.detail === 'string') detail = data.detail
    } catch {
      /* ignore */
    }
    throw new Error(detail)
  }

  return res.json()
}
