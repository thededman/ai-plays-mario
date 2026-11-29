// The first-start steps (see src/main.ts). window.setup comes from the preload script.
const $ = (id) => document.getElementById(id)
const setup = window.setup

const logs = { engine: $('log-engine'), rom: $('rom-result'), head: $('head-result') }
setup.onLog((step, line) => {
  const el = logs[step]
  if (!el) return
  if (step === 'engine') {
    el.textContent = (el.textContent + line + '\n').split('\n').slice(-12).join('\n')
  } else if (step === 'head') {
    el.textContent = 'Downloading… ' + line
  }
})

function result(el, r) {
  el.textContent = r.message
  el.className = 'result ' + (r.ok ? 'ok' : 'bad')
}

function open(stepId) {
  $(stepId).classList.remove('later')
}

let romOk = false

$('engine').addEventListener('click', async () => {
  $('engine').disabled = true
  $('engine').textContent = 'DOWNLOADING…'
  const ok = await setup.engine()
  $('engine').textContent = ok ? '✓ ENGINE READY' : 'TRY AGAIN'
  $('engine').disabled = ok
  $('step-engine').classList.toggle('done', ok)
  if (!ok) return
  open('step-rom')
  $('rom').disabled = false
  const again = await setup.romCheck() // a ROM added before (a reinstall)
  if (again.ok) cartridgeIn(again)
})

function cartridgeIn(r) {
  result($('rom-result'), r)
  romOk = r.ok
  $('step-rom').classList.toggle('done', r.ok)
  if (!r.ok) return
  open('step-head')
  open('step-coach')
  $('ollama').disabled = false
  $('finish').disabled = false
}

$('rom').addEventListener('click', async () => {
  $('rom').disabled = true
  cartridgeIn(await setup.rom())
  $('rom').disabled = false
})

$('ollama').addEventListener('click', async () => result($('ollama-result'), await setup.ollama()))
$('ollama-link').addEventListener('click', (e) => {
  e.preventDefault()
  setup.open('https://ollama.com/download')
})

$('finish').addEventListener('click', async () => {
  if (!romOk) return
  $('finish').disabled = true
  if ($('head-on').checked) {
    $('finish').textContent = 'GETTING THE HEAD START…'
    result($('head-result'), await setup.head())
  }
  $('finish').textContent = 'STARTING…'
  await setup.finish()
})
