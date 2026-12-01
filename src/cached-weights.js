import { sha256 } from '@noble/hashes/sha2.js'
import { bytesToHex } from '@noble/hashes/utils.js'
import { modelAssetEntries, liteCacheName } from './cache-store.js'
import { ModelError, checkAbort } from './errors.js'
import { isRegistration } from './model-registry.js'

export async function cachedFiles(model, cache, operation, signal) {
  const files = new Map()
  const missing = []
  for (const asset of modelAssetEntries(model)) {
    checkAbort(signal, operation, model.repo)
    let file
    let state = 'missing'
    try {
      if (cache !== 'memory-only') {
        if (asset.store === 'opfs') {
          const root = await navigator.storage.getDirectory()
          file = await (await root.getFileHandle(liteCacheName(asset.sha256))).getFile()
        } else {
          const response = await caches.match(asset.url, { cacheName: asset.store })
          if (response?.ok) file = await response.blob()
        }
      } else state = 'bypassed'
    } catch (error) {
      if (error.name !== 'NotFoundError') state = 'unknown'
    }
    if (file?.size === asset.size) files.set(asset.path, file)
    else missing.push({ path: asset.path, size: asset.size, availableBytes: file?.size ?? 0, state })
  }
  checkAbort(signal, operation, model.repo)
  if (missing.length) {
    const error = new ModelError('WEIGHTS_UNAVAILABLE', 'Model files unavailable: ' + missing.map(f => f.path).join(', '), { operation, repo: model.repo })
    error.missingFiles = missing
    throw error
  }
  return files
}

/** Return a file-backed Blob suitable for a download URL. Verify incrementally. */
export async function getCachedModelFile(model, { signal } = {}) {
  const operation = 'getCachedModelFile'
  if (!isRegistration(model) || model.source === 'local' || model.adapter !== 'litert-chat') {
    throw new ModelError('UNSUPPORTED_MODEL', 'Choose a pinned, single-file LiteRT model.', { operation })
  }
  const { path, sha256: digest } = model.files[0]
  const file = (await cachedFiles(model, 'prefer', operation, signal)).get(path)
  if (await fileDigest(file, () => checkAbort(signal, operation, model.repo)) !== digest) {
    throw new ModelError('LOAD_FAILED', 'Cached checksum mismatch for ' + path, { operation, repo: model.repo,
      details: { kind: 'integrity', stage: 'verify', file: path, retryable: false } })
  }
  return file
}

export async function fileDigest(file, check = () => {}) {
  const hash = sha256.create()
  const reader = file.stream().getReader()
  try {
    for (;;) {
      check()
      const { done, value } = await reader.read()
      if (done) break
      hash.update(value)
    }
    check()
    return bytesToHex(hash.digest())
  } finally {
    await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}
