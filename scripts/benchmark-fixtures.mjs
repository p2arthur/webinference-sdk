import { createHash } from 'node:crypto'
import { createWriteStream } from 'node:fs'
import { mkdir, rename, rm, stat } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { Transform } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import catalog from '../src/model-catalog.json' with { type: 'json' }
import { hubAsset } from '../src/model-registry.js'
import { turboTokenizer } from '../src/cache-store.js'

export const benchmarkModels = {
  chat: catalog.find(({ repo }) => repo === 'HuggingFaceTB/SmolLM2-135M-Instruct'),
  classification: catalog.find(({ adapter }) => adapter === 'laya-choice'),
  image: catalog.find(({ adapter }) => adapter === 'sd-turbo'),
}

async function download(folder, repo, revision, { path, size, sha256 }, relativePath = path) {
  const target = join(folder, relativePath)
  const existing = await stat(target).catch((error) => { if (error.code !== 'ENOENT') throw error })
  if (existing?.size && (size === undefined || existing.size === size)) return

  await mkdir(dirname(target), { recursive: true })
  const temp = `${target}.${process.pid}.partial`
  console.error(`Downloading benchmark fixture ${repo}/${path}`)
  try {
    const response = await fetch(hubAsset(repo, revision, path), { signal: AbortSignal.timeout(600_000) })
    if (!response.ok || !response.body) throw new Error(`${repo}/${path} returned HTTP ${response.status}`)
    const hash = sha256 && createHash('sha256')
    let bytes = 0
    await pipeline(response.body, new Transform({
      transform(chunk, encoding, done) {
        bytes += chunk.length
        hash?.update(chunk)
        done(null, chunk)
      },
    }), createWriteStream(temp))
    if ((size !== undefined && bytes !== size) || (hash && hash.digest('hex') !== sha256)) {
      throw new Error(`Fixture failed verification: ${repo}/${path}`)
    }
    await rename(temp, target)
  } finally {
    await rm(temp, { force: true })
  }
}

export async function prepareFixture(root, task) {
  const model = benchmarkModels[task]
  if (!model) throw new Error(`Unknown benchmark task: ${task}`)
  const folder = join(root, task)
  await Promise.all(model.files.map((file) => download(folder, model.repo, model.revision, file)))
  if (task === 'image') {
    await Promise.all(turboTokenizer.files.map((file) => (
      download(folder, turboTokenizer.repo, turboTokenizer.revision, file, `tokenizer/${file.path}`)
    )))
  }
  return folder
}
