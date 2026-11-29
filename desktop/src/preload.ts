// What the setup page may ask the app to do: only these steps.
import { contextBridge, ipcRenderer } from 'electron'

contextBridge.exposeInMainWorld('setup', {
  engine: () => ipcRenderer.invoke('setup:engine'),
  rom: () => ipcRenderer.invoke('setup:rom'),
  romCheck: () => ipcRenderer.invoke('setup:rom-check'),
  head: () => ipcRenderer.invoke('setup:head'),
  ollama: () => ipcRenderer.invoke('setup:ollama'),
  open: (url: string) => ipcRenderer.invoke('setup:open', url),
  finish: () => ipcRenderer.invoke('setup:finish'),
  onLog: (cb: (step: string, line: string) => void) => ipcRenderer.on('log', (_e, step, line) => cb(step, line)),
})
