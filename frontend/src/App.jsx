import { useEffect, useRef, useState } from 'react'
import { fetchChatHistory, sendChatStream, sendFeedback } from './api'
import './App.css'

const SUGGESTIONS = [
  'What are your core AI skills?',
  'Tell me about your Infosys work',
  'Which certifications do you have?',
  'Describe your RAG / LangGraph experience',
]

const WELCOME =
  "Hi — I'm Pranay. Ask me about my AI engineering experience, skills, projects, or education."

export default function App() {
  const [messages, setMessages] = useState([
    { role: 'assistant', content: WELCOME },
  ])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [view, setView] = useState('chat')
  const [historyItems, setHistoryItems] = useState([])
  const [historyLoading, setHistoryLoading] = useState(false)
  const [historyError, setHistoryError] = useState('')
  const [openHistoryId, setOpenHistoryId] = useState(null)
  const bottomRef = useRef(null)
  const textareaRef = useRef(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  async function ask(text) {
    const trimmed = text.trim()
    if (!trimmed || loading) return

    setError('')
    setInput('')
    const nextHistory = [
      ...messages,
      { role: 'user', content: trimmed },
      { role: 'assistant', content: '', sources: [], routes: [], question: trimmed },
    ]
    setMessages(nextHistory)
    setLoading(true)

    try {
      const historyForApi = messages
        .filter((m) => m.role === 'user' || m.role === 'assistant')
        .filter((m) => m.content && m.content !== WELCOME)

      await sendChatStream(trimmed, historyForApi, {
        onToken: (token) => {
          setMessages((prev) => {
            const copy = [...prev]
            const last = copy[copy.length - 1]
            copy[copy.length - 1] = { ...last, content: (last.content || '') + token }
            return copy
          })
        },
        onReplace: (text) => {
          setMessages((prev) => {
            const copy = [...prev]
            const last = copy[copy.length - 1]
            copy[copy.length - 1] = { ...last, content: text }
            return copy
          })
        },
        onSources: (sources) => {
          setMessages((prev) => {
            const copy = [...prev]
            const last = copy[copy.length - 1]
            copy[copy.length - 1] = { ...last, sources }
            return copy
          })
        },
        onRoutes: (routes) => {
          setMessages((prev) => {
            const copy = [...prev]
            const last = copy[copy.length - 1]
            copy[copy.length - 1] = { ...last, routes }
            return copy
          })
        },
      })
    } catch (err) {
      setError(err.message || 'Failed to reach the API')
      setMessages((prev) => [
        ...prev,
        {
          role: 'system',
          content: 'Sorry — I could not answer that just now. Please try again.',
        },
      ])
    } finally {
      setLoading(false)
      textareaRef.current?.focus()
    }
  }

  async function rate(index, rating) {
    const message = messages[index]
    const stillStreaming = loading && index === messages.length - 1
    if (!message?.content || !message.question || stillStreaming || message.rating) return
    if (message.content === WELCOME) return

    try {
      await sendFeedback({
        rating,
        question: message.question,
        answer: message.content,
        sources: message.sources || [],
        routes: message.routes || [],
      })
      setMessages((prev) =>
        prev.map((item, i) => (i === index ? { ...item, rating } : item)),
      )
    } catch (err) {
      setError(err.message || 'Could not save feedback')
    }
  }

  async function openHistory() {
    setView('history')
    setHistoryError('')
    setHistoryLoading(true)
    try {
      const items = await fetchChatHistory(20)
      setHistoryItems(Array.isArray(items) ? items : [])
    } catch (err) {
      setHistoryError(err.message || 'Could not load chat history')
    } finally {
      setHistoryLoading(false)
    }
  }

  function formatWhen(value) {
    if (!value) return ''
    const date = new Date(value)
    if (Number.isNaN(date.getTime())) return value
    return date.toLocaleString()
  }

  function onSubmit(e) {
    e.preventDefault()
    ask(input)
  }

  function onKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      ask(input)
    }
  }

  return (
    <div className="app">
      <header className="hero">
        <h1 className="brand">
          Pranay <span>Chandra</span>
        </h1>
        <p className="tagline">
          AI Engineer — Generative AI, Agentic systems, and production LLM platforms.
          Chat with my resume assistant.
        </p>
        <div className="meta">
          <span>Hyderabad</span>
          <a
            href="https://www.linkedin.com/in/pranaychandra-kunche-54877b219"
            target="_blank"
            rel="noreferrer"
          >
            LinkedIn
          </a>
          <a href="mailto:pranaychandrakunche@gmail.com">Email</a>
        </div>
      </header>

      <section className="chat-shell" aria-label="Resume chat">
        <div className="chat-tabs" role="tablist" aria-label="Chat views">
          <button
            type="button"
            role="tab"
            aria-selected={view === 'chat'}
            className={view === 'chat' ? 'active' : ''}
            onClick={() => setView('chat')}
          >
            Chat
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={view === 'history'}
            className={view === 'history' ? 'active' : ''}
            onClick={openHistory}
          >
            History
          </button>
        </div>

        {view === 'history' ? (
          <div className="history-panel" aria-label="Past conversations">
            {historyLoading && <p className="history-status">Loading past conversations…</p>}
            {historyError && <div className="error">{historyError}</div>}
            {!historyLoading && !historyError && historyItems.length === 0 && (
              <p className="history-status">No past conversations yet.</p>
            )}
            {historyItems.map((item) => {
              const expanded = openHistoryId === item.id
              return (
                <div key={item.id} className="history-entry">
                  <button
                    type="button"
                    className="history-item"
                    aria-expanded={expanded}
                    onClick={() => setOpenHistoryId(expanded ? null : item.id)}
                  >
                    <span className="history-question">{item.question}</span>
                    <time dateTime={item.created_at}>{formatWhen(item.created_at)}</time>
                  </button>
                  {expanded && (
                    <div className="history-detail">
                      <p>
                        <strong>Question</strong>
                        {item.question}
                      </p>
                      <p>
                        <strong>Routes</strong>
                        {(item.routes || []).join(', ') || 'none'}
                      </p>
                      <p>
                        <strong>Answer</strong>
                        {item.final_answer}
                      </p>
                      <p>
                        <strong>Sources</strong>
                        {(item.sources || []).join(', ') || 'none'}
                      </p>
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        ) : (
          <>
        <div className="messages" role="log" aria-live="polite">
          {messages.map((m, i) => {
            const isWelcome = m.role === 'assistant' && m.content === WELCOME
            const stillStreaming = loading && i === messages.length - 1
            const showThumbs = m.role === 'assistant' && !isWelcome && (m.content || stillStreaming)
            const thumbsDisabled = stillStreaming || !m.content || Boolean(m.rating)
            return (
              <div key={`${m.role}-${i}`} className={`bubble-wrap ${m.role}`}>
                {m.content ? (
                  <div className={`bubble ${m.role}`}>{m.content}</div>
                ) : stillStreaming ? (
                  <div className={`bubble ${m.role}`}>
                    <span className="typing" aria-label="Thinking">
                      <i />
                      <i />
                      <i />
                    </span>
                  </div>
                ) : null}
                {showThumbs && (
                  <div className="feedback">
                    <button
                      type="button"
                      aria-label="Helpful"
                      aria-pressed={m.rating === 'up'}
                      disabled={thumbsDisabled}
                      onClick={() => rate(i, 'up')}
                    >
                      👍
                    </button>
                    <button
                      type="button"
                      aria-label="Not helpful"
                      aria-pressed={m.rating === 'down'}
                      disabled={thumbsDisabled}
                      onClick={() => rate(i, 'down')}
                    >
                      👎
                    </button>
                  </div>
                )}
              </div>
            )
          })}
          <div ref={bottomRef} />
        </div>

        {messages.length <= 1 && (
          <div className="suggestions">
            {SUGGESTIONS.map((s) => (
              <button key={s} type="button" disabled={loading} onClick={() => ask(s)}>
                {s}
              </button>
            ))}
          </div>
        )}

        {error && <div className="error">{error}</div>}

        <form className="composer" onSubmit={onSubmit}>
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder="Ask about skills, experience, projects…"
            rows={2}
            disabled={loading}
            aria-label="Your question"
          />
          <button type="submit" disabled={loading || !input.trim()}>
            Send
          </button>
        </form>
          </>
        )}
      </section>
    </div>
  )
}
