// COACH SETUP (#96): which local server the coach's model runs on. Ollama, or any server with
// an OpenAI-compatible API (LM Studio, llama.cpp, Jan, vLLM), or no coach at all.
import { useEffect, useState } from 'react'

type Kind = 'ollama' | 'openai'
type Settings = { on: boolean; kind: Kind; url: string; model: string }
type Server = { name: string; kind: Kind; url: string; models: string[] }
type Setup = { settings: Settings; servers: Server[]; memory_gb: number | null; advice: string }
type Test = { ok: boolean; says?: string; why?: string; seconds?: number; pictures?: boolean }

const OTHER = 'other'
const NONE = 'none'
const idOf = (s: { kind: Kind; url: string }) => `${s.kind} ${s.url}` // a server: one address can speak both

const fetchSetup = async (): Promise<Setup> => (await fetch('/api/coach/setup')).json()

export function CoachSetup({ onClose }: { onClose: () => void }) {
  const [setup, setSetup] = useState<Setup | null>(null)
  const [error, setError] = useState('')
  const [pick, setPick] = useState('') // a server's id (idOf), OTHER or NONE
  const [kind, setKind] = useState<Kind>('openai')
  const [url, setUrl] = useState('')
  const [model, setModel] = useState('')
  const [test, setTest] = useState<Test | null>(null)
  const [busy, setBusy] = useState<'' | 'finding' | 'testing' | 'saving'>('finding')
  const [saved, setSaved] = useState(false)

  const apply = (s: Setup) => {
    setSetup(s)
    const now = s.servers.find((v) => idOf(v) === idOf(s.settings))
    setPick(!s.settings.on ? NONE : now ? idOf(now) : OTHER)
    setKind(s.settings.kind)
    setUrl(s.settings.url)
    setModel(s.settings.model)
  }
  const failed = () => setError('THE ENGINE DIDN’T ANSWER.')

  useEffect(() => {
    fetchSetup()
      .then(apply)
      .catch(failed)
      .finally(() => setBusy(''))
  }, [])

  const find = () => {
    setBusy('finding')
    setError('')
    fetchSetup()
      .then(apply)
      .catch(failed)
      .finally(() => setBusy(''))
  }

  const server = setup?.servers.find((v) => idOf(v) === pick)
  const chosen: Settings =
    pick === NONE
      ? { on: false, kind, url: url || 'http://localhost:11434', model }
      : server
        ? { on: true, kind: server.kind, url: server.url, model }
        : { on: true, kind, url, model }

  const choose = (p: string) => {
    setPick(p)
    setTest(null)
    setSaved(false)
    const s = setup?.servers.find((v) => idOf(v) === p)
    if (s && !s.models.includes(model)) setModel(s.models[0] ?? '')
  }

  const post = async (path: string) => {
    const r = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(chosen),
    })
    if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `HTTP ${r.status}`)
    return r.json()
  }
  const runTest = async () => {
    setBusy('testing')
    setTest(null)
    try {
      setTest(await post('/api/coach/test'))
    } catch (e) {
      setTest({ ok: false, why: String((e as Error).message) })
    }
    setBusy('')
  }
  const save = async () => {
    setBusy('saving')
    try {
      await post('/api/coach/setup')
      setSaved(true)
    } catch (e) {
      setError(String((e as Error).message).toUpperCase())
    }
    setBusy('')
  }

  return (
    <div className="coach-setup">
      <p className="setup-title">
        WHERE THE COACH’S MODEL RUNS <span>· ON THIS COMPUTER</span>
      </p>
      {busy === 'finding' && <p className="note">&gt; LOOKING FOR LOCAL MODEL SERVERS…</p>}
      {error && <p className="warn">&gt; {error}</p>}
      {setup && (
        <>
          <fieldset>
            <legend>SERVER</legend>
            {setup.servers.map((s) => (
              <label key={idOf(s)}>
                <input type="radio" name="coach-server" checked={pick === idOf(s)} onChange={() => choose(idOf(s))} />
                {s.name}
                {s.name === 'Your address' && (s.kind === 'openai' ? ' (OPENAI-COMPATIBLE)' : ' (OLLAMA)')}{' '}
                <span className="dim">
                  · {s.url.replace('http://', '')} · {s.models.length} {s.models.length === 1 ? 'MODEL' : 'MODELS'}
                </span>
              </label>
            ))}
            {!setup.servers.length && (
              <p className="dim">
                NONE FOUND ON THE USUAL PORTS (OLLAMA 11434, LM STUDIO 1234, LLAMA.CPP 8080, JAN 1337, VLLM 8000).
              </p>
            )}
            <label>
              <input type="radio" name="coach-server" checked={pick === OTHER} onChange={() => choose(OTHER)} />
              ANOTHER ADDRESS
            </label>
            {pick === OTHER && (
              <div className="setup-row">
                <select value={kind} onChange={(e) => setKind(e.target.value as Kind)} aria-label="Kind of server">
                  <option value="openai">OPENAI-COMPATIBLE</option>
                  <option value="ollama">OLLAMA</option>
                </select>
                <input
                  value={url}
                  onChange={(e) => setUrl(e.target.value)}
                  placeholder="http://localhost:1234"
                  aria-label="Address"
                />
              </div>
            )}
            <label>
              <input type="radio" name="coach-server" checked={pick === NONE} onChange={() => choose(NONE)} />
              NO COACH <span className="dim">· THE AI STILL LEARNS</span>
            </label>
          </fieldset>
          {pick !== NONE && (
            <fieldset>
              <legend>MODEL</legend>
              {server ? (
                <select value={model} onChange={(e) => setModel(e.target.value)} aria-label="Model">
                  {!server.models.includes(model) && <option value={model}>{model || 'PICK ONE'}</option>}
                  {server.models.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              ) : (
                <input value={model} onChange={(e) => setModel(e.target.value)} placeholder="the model's name" aria-label="Model" />
              )}
              <p className="dim">&gt; {setup.advice}</p>
            </fieldset>
          )}
          <div className="setup-buttons">
            <button onClick={find} disabled={!!busy}>
              FIND AGAIN
            </button>
            <button onClick={() => void runTest()} disabled={!!busy || (pick !== NONE && !model)}>
              {busy === 'testing' ? 'TESTING…' : 'TEST'}
            </button>
            <button className="save" onClick={() => void save()} disabled={!!busy || (pick !== NONE && !model)}>
              SAVE
            </button>
            <button onClick={onClose}>CLOSE</button>
          </div>
          {busy === 'testing' && <p className="note">&gt; ASKING IT ONE QUESTION… (A BIG MODEL CAN TAKE A MINUTE TO LOAD)</p>}
          {test &&
            (test.ok ? (
              <p className="done">
                ✓ IT ANSWERED IN {test.seconds}S: “{test.says}”
                {test.pictures === false && ' · IT CAN’T READ PICTURES: IT WILL COACH FROM THE NUMBERS ALONE.'}
              </p>
            ) : (
              <p className="warn">✗ {test.why}</p>
            ))}
          {saved && <p className="done">✓ SAVED. THE NEXT LOOK AT TRAINING USES IT.</p>}
        </>
      )}
    </div>
  )
}
