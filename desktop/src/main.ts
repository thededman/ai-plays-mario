// AI Plays Mario for fans (#73): the viewer in a window, the engine running behind it.
//
// First start: a setup window downloads the engine's parts once (Python, PyTorch, the emulator,
// with uv), takes the fan's own ROM file (never shipped with the app), fetches David's trained
// network as a head start, and checks for Ollama (the Qwen coach, optional). Every start: the
// engine runs on a free local port with the fan's data folder, and the window shows its viewer.
import { app, BrowserWindow, dialog, ipcMain, shell } from 'electron'
import { spawn, type ChildProcess } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import { copyFileSync, createWriteStream, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:net'
import { basename, join } from 'node:path'

const HEAD_START_URL = 'https://github.com/thededman/ai-plays-mario/releases/latest/download/head-start.pt'
const OLLAMA = 'http://127.0.0.1:11434'
const WIN = process.platform === 'win32'

// --- where things are -----------------------------------------------------------------------

const packaged = app.isPackaged
const repo = join(__dirname, '..', '..') // in development: the repo this app sits in
const res = (...p: string[]) => (packaged ? join(process.resourcesPath, ...p) : join(repo, ...p))
const engineDir = res('engine') // the engine's source and lock file
const webDist = packaged ? res('web-dist') : join(repo, 'web', 'dist')
const uvBin = packaged ? res('uv', WIN ? 'uv.exe' : 'uv') : 'uv'

const user = app.getPath('userData')
const dataDir = join(user, 'data') // MARIO_DATA_DIR: the ROM, start points, runs
const envDir = join(user, 'engine-env') // the engine's Python and packages
const python = WIN ? join(envDir, 'Scripts', 'python.exe') : join(envDir, 'bin', 'python')
const readyFile = join(envDir, `.ready-${app.getVersion()}`)
const headStart = join(dataDir, 'runs', 'Level1-1', 'latest.pt')

function engineEnv(extra: Record<string, string> = {}): NodeJS.ProcessEnv {
  return {
    ...process.env,
    UV_PROJECT_ENVIRONMENT: envDir,
    UV_PYTHON_INSTALL_DIR: join(user, 'python'),
    UV_CACHE_DIR: join(user, 'uv-cache'),
    PYTHONPATH: join(engineDir, 'src'),
    PYTHONUNBUFFERED: '1',
    MARIO_DATA_DIR: dataDir,
    MARIO_WEB_DIST: webDist,
    MARIO_OWNER: 'the player', // the coach writes for the fan, not for David
    ...extra,
  }
}

// --- the setup window's steps ---------------------------------------------------------------

let setupWin: BrowserWindow | null = null
const log = (step: string, line: string) => setupWin?.webContents.send('log', step, line)

function run(step: string, cmd: string, args: string[], env: NodeJS.ProcessEnv): Promise<number> {
  return new Promise((resolve) => {
    const p = spawn(cmd, args, { env, cwd: engineDir })
    const out = (b: Buffer) => b.toString().split(/\r?\n/).filter(Boolean).forEach((l) => log(step, l))
    p.stdout.on('data', out)
    p.stderr.on('data', out)
    p.on('error', (e) => {
      log(step, String(e))
      resolve(1)
    })
    p.on('close', (code) => resolve(code ?? 1))
  })
}

async function installEngine(): Promise<boolean> {
  if (existsSync(readyFile)) return true
  // The project itself isn't installed (its folder is read-only inside the app): PYTHONPATH points at it.
  const code = await run('engine', uvBin, ['sync', '--frozen', '--no-dev', '--no-install-project', '--project', engineDir], engineEnv())
  if (code !== 0) return false
  writeFileSync(readyFile, new Date().toISOString())
  return true
}

async function checkCartridge(): Promise<{ ok: boolean; message: string }> {
  const lines: string[] = []
  const code = await new Promise<number>((resolve) => {
    const p = spawn(python, ['-m', 'mario.romcheck'], { env: engineEnv(), cwd: engineDir })
    const out = (b: Buffer) => b.toString().split(/\r?\n/).filter(Boolean).forEach((l) => (lines.push(l), log('rom', l)))
    p.stdout.on('data', out)
    p.stderr.on('data', out)
    p.on('error', () => resolve(1))
    p.on('close', (c) => resolve(c ?? 1))
  })
  return { ok: code === 0, message: lines.find((l) => l.startsWith('Cartridge in')) ?? lines.at(-1) ?? '' }
}

async function pickRom(): Promise<{ ok: boolean; message: string }> {
  const pick = await dialog.showOpenDialog(setupWin!, {
    title: 'Your Super Mario Bros cartridge (ROM)',
    properties: ['openFile'],
    filters: [{ name: 'NES ROM', extensions: ['nes'] }],
  })
  if (pick.canceled || !pick.filePaths[0]) return { ok: false, message: 'No file picked.' }
  mkdirSync(join(dataDir, 'roms'), { recursive: true })
  copyFileSync(pick.filePaths[0], join(dataDir, 'roms', basename(pick.filePaths[0])))
  return checkCartridge()
}

async function fetchHeadStart(): Promise<{ ok: boolean; message: string }> {
  if (existsSync(headStart)) return { ok: true, message: 'Already there: your AI keeps its own progress.' }
  const r = await fetch(HEAD_START_URL)
  if (!r.ok || !r.body) return { ok: false, message: `Couldn't download it (${r.status}). It will start from scratch.` }
  mkdirSync(join(dataDir, 'runs', 'Level1-1'), { recursive: true })
  const tmp = `${headStart}.part`
  const file = createWriteStream(tmp)
  const reader = r.body.getReader()
  let got = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    file.write(value)
    got += value.length
    log('head', `${(got / 1e6).toFixed(1)} MB`)
  }
  await new Promise((ok) => file.end(ok))
  renameSync(tmp, headStart)
  return { ok: true, message: `Done (${(got / 1e6).toFixed(0)} MB).` }
}

async function checkOllama(): Promise<{ ok: boolean; message: string }> {
  try {
    const r = await fetch(`${OLLAMA}/api/tags`, { signal: AbortSignal.timeout(2000) })
    const tags = (await r.json()) as { models?: { name: string }[] }
    const qwen = tags.models?.some((m) => m.name.startsWith('qwen3.6'))
    return qwen
      ? { ok: true, message: 'Ollama is running with Qwen 3.6: the coach is on.' }
      : { ok: false, message: 'Ollama is running, but without Qwen 3.6. Run: ollama pull qwen3.6:35b-a3b' }
  } catch {
    return { ok: false, message: 'Ollama is not running. The coach is optional; the AI learns without it.' }
  }
}

function setupDone(): boolean {
  return existsSync(readyFile) && existsSync(join(dataDir, 'roms')) && settings().setupDone === true
}

function settings(): { setupDone?: boolean } {
  try {
    return JSON.parse(readFileSync(join(user, 'settings.json'), 'utf8'))
  } catch {
    return {}
  }
}

function saveSettings(s: { setupDone?: boolean }) {
  writeFileSync(join(user, 'settings.json'), JSON.stringify({ ...settings(), ...s }, null, 1))
}

ipcMain.handle('setup:engine', () => installEngine())
ipcMain.handle('setup:rom', () => pickRom())
ipcMain.handle('setup:rom-check', () => checkCartridge())
ipcMain.handle('setup:head', () => fetchHeadStart().catch((e) => ({ ok: false, message: String(e) })))
ipcMain.handle('setup:ollama', () => checkOllama())
ipcMain.handle('setup:open', (_e, url: string) => {
  if (url === 'https://ollama.com/download') void shell.openExternal(url)
})
ipcMain.handle('setup:finish', async () => {
  saveSettings({ setupDone: true })
  setupWin?.close()
  setupWin = null
  await startEngineAndShow()
})

function openSetup() {
  setupWin = new BrowserWindow({
    width: 900,
    height: 760,
    title: 'AI Plays Mario: setup',
    backgroundColor: '#0b0a0f',
    webPreferences: { preload: join(__dirname, 'preload.js'), contextIsolation: true, sandbox: true },
  })
  void setupWin.loadFile(packaged ? res('setup', 'index.html') : join(repo, 'desktop', 'setup', 'index.html'))
}

// --- the engine -----------------------------------------------------------------------------

let engine: ChildProcess | null = null
let port = 0
const token = randomBytes(16).toString('hex')

function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const s = createServer()
    s.unref()
    s.on('error', reject)
    s.listen(0, '127.0.0.1', () => {
      const p = (s.address() as { port: number }).port
      s.close(() => resolve(p))
    })
  })
}

async function startEngineAndShow() {
  port = await freePort()
  mkdirSync(dataDir, { recursive: true })
  const logFile = createWriteStream(join(user, 'engine.log'), { flags: 'a' })
  engine = spawn(python, ['-m', 'mario.server'], {
    env: engineEnv({ MARIO_PORT: String(port), MARIO_SHUTDOWN_TOKEN: token }),
    cwd: engineDir,
  })
  engine.stdout?.pipe(logFile)
  engine.stderr?.pipe(logFile)
  engine.on('exit', () => (engine = null))

  const win = new BrowserWindow({
    width: 1600,
    height: 950,
    title: 'AI Plays Mario',
    backgroundColor: '#0b0a0f',
    autoHideMenuBar: true,
  })
  void win.loadFile(packaged ? res('setup', 'starting.html') : join(repo, 'desktop', 'setup', 'starting.html'))
  const url = `http://127.0.0.1:${port}/`
  for (let i = 0; i < 240 && engine; i++) {
    try {
      if ((await fetch(`${url}api/status`)).ok) return void win.loadURL(url)
    } catch {
      /* not up yet */
    }
    await new Promise((r) => setTimeout(r, 500))
  }
  dialog.showErrorBox('The engine did not start', `See ${join(user, 'engine.log')} for what went wrong.`)
}

async function stopEngine() {
  if (!engine) return
  try {
    await fetch(`http://127.0.0.1:${port}/api/shutdown`, { method: 'POST', headers: { 'X-Shutdown-Token': token } })
  } catch {
    /* already gone */
  }
  // Training saves on the way out; give it time, then stop it.
  for (let i = 0; i < 60 && engine; i++) await new Promise((r) => setTimeout(r, 250))
  engine?.kill()
}

// --- the app --------------------------------------------------------------------------------

let quitting = false
app.on('before-quit', (e) => {
  if (quitting || !engine) return
  e.preventDefault()
  quitting = true
  void stopEngine().then(() => app.quit())
})
app.on('window-all-closed', () => app.quit())

void app.whenReady().then(() => {
  if (setupDone()) void startEngineAndShow()
  else openSetup()
})
