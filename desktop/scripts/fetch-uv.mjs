// Put the uv binary for this system into resources/uv, for the installer (#73). uv sets up the
// engine's Python and packages on a fan's first start. Pinned, and checked against its sha256.
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { chmodSync, copyFileSync, mkdirSync, mkdtempSync, readdirSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const VERSION = process.env.UV_VERSION || '0.11.23'
const target = {
  'darwin-arm64': 'aarch64-apple-darwin.tar.gz',
  'linux-x64': 'x86_64-unknown-linux-gnu.tar.gz',
  'win32-x64': 'x86_64-pc-windows-msvc.zip',
}[`${process.platform}-${process.arch}`]
if (!target) throw new Error(`No uv build for ${process.platform}-${process.arch}`)

const name = `uv-${target}`
const base = `https://github.com/astral-sh/uv/releases/download/${VERSION}`
const get = async (url) => {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${url}: ${r.status}`)
  return Buffer.from(await r.arrayBuffer())
}
const archive = await get(`${base}/${name}`)
const want = (await get(`${base}/${name}.sha256`)).toString().split(/\s+/)[0]
const got = createHash('sha256').update(archive).digest('hex')
if (got !== want) throw new Error(`uv checksum mismatch: ${got} != ${want}`)

const tmp = mkdtempSync(join(tmpdir(), 'uv-'))
const file = join(tmp, name)
writeFileSync(file, archive)
execFileSync('tar', ['-xf', file, '-C', tmp]) // (Windows 10+ tar reads zip files too)
const out = join('resources', 'uv')
mkdirSync(out, { recursive: true })
const find = (dir) =>
  readdirSync(dir, { withFileTypes: true }).flatMap((d) => (d.isDirectory() ? find(join(dir, d.name)) : [join(dir, d.name)]))
const bin = find(tmp).find((f) => /[\\/]uv(\.exe)?$/.test(f))
const dest = join(out, bin.endsWith('.exe') ? 'uv.exe' : 'uv')
copyFileSync(bin, dest) // (a copy: the temp folder can be on another drive)
chmodSync(dest, 0o755)
console.log(`uv ${VERSION} -> ${out}`)
