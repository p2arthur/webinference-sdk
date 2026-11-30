import { sha256 } from '@noble/hashes/sha2.js'
import { bytesToHex } from '@noble/hashes/utils.js'
import { modelAssetEntries, onnxCache, transformersCache } from './cache-store.js'
import { assetError } from './errors.js'

// Transformers.js resolves selected files through a virtual path inside this worker.
export function useLocalTransformersFiles(env, repo, files, folder = '') {
  const root = '/__webinference_local__/'
  const prefix = `${root}${repo}/`
  env.allowLocalModels = true
  env.allowRemoteModels = false
  env.useBrowserCache = false
  env.localModelPath = root
  env.fetch = async (input, options) => {
    const url = String(input)
    const runtime = env.backends.onnx.wasm.wasmPaths
    if (url === runtime?.wasm || url === runtime?.mjs) return fetch(input, options)
    const file = url.startsWith(prefix) && files.get(`${folder}${url.slice(prefix.length)}`)
    return file
      ? new Response(file, { headers: { 'Content-Length': String(file.size) } })
      : new Response(null, { status: 404 })
  }
}

const modelPath = /^https:\/\/huggingface\.co\/[^/]+\/[^/]+\/resolve\/[a-f0-9]{40}\/(.+)$/

export function useRemoteTransformersFiles(env, registration, cache) {
  const entries = modelAssetEntries(registration)
  const assets = new Map(entries.map((entry) => [entry.url, entry]))
  const getPath = (url) => assets.get(url)?.path ?? modelPath.exec(url)?.[1]
  const originalFetch = env.fetch
  env.useBrowserCache = false
  if (cache.policy !== 'memory-only') {
    env.useCustomCache = true
    env.customCache = {
      async match(url) {
        const file = getPath(url)
        if (!file) return undefined
        const response = await cache.match(transformersCache, url, file)
        const size = response?.headers.get('Content-Length')
        if (response && (!size || !assets.has(url) || Number(size) === assets.get(url).size)) {
          cache.hit()
          return response
        }
      },
      async put(url, response) {
        const file = getPath(url)
        if (file) await cache.put(transformersCache, url, response, file)
      },
    }
  }
  env.fetch = async (input, options) => {
    const url = String(input)
    const asset = assets.get(url)
    if (getPath(url)) cache.assertAvailable()
    if (asset && !new Headers(options?.headers).has('Range')) {
      if (cache.policy === 'memory-only') cache.skip()
      return checkedModelResponse(asset, undefined, options)
    }
    if (getPath(url)) {
      const response = await fetch(input, { ...options, credentials: 'omit', cache: 'no-store' })
      if (response.ok && cache.policy === 'memory-only' && !new Headers(options?.headers).has('Range')) cache.skip()
      return response
    }
    return originalFetch(input, options)
  }
}

export function selectedModelFile(files, asset) {
  const file = files?.get(asset.path)
  if (!file || file.size !== asset.size) {
    throw assetError('local-file', 'read', `The selected file ${asset.path} is missing or has changed. Select the folder again.`, { file: asset.path })
  }
  return file
}

export async function checkedModelResponse({ url, path, size, sha256: digest }, onProgress, init) {
  let response
  try {
    response = await fetch(url, { ...init, credentials: 'omit', cache: 'no-store' })
  } catch (cause) {
    throw assetError('download-interrupted', 'download', `Could not download ${path}. Try again.`,
      { file: path, cause, retryable: true })
  }
  if (!response.ok || !response.body) {
    const httpStatus = response.status
    throw assetError('download-http', 'download', `Could not download ${path} (HTTP ${httpStatus}).`, {
      file: path, httpStatus, retryable: httpStatus === 408 || httpStatus === 429 || httpStatus >= 500,
    })
  }
  const reader = response.body.getReader()
  const hash = digest && sha256.create()
  let bytes = 0
  let lastUpdate = -Infinity
  const body = new ReadableStream({
    async pull(controller) {
      try {
        const { done, value } = await reader.read()
        if (done) {
          if (bytes !== size) {
            throw assetError('download-interrupted', 'download', `The download for ${path} was incomplete. Try again.`,
              { file: path, retryable: true })
          }
          if (hash && bytesToHex(hash.digest()) !== digest) {
            throw assetError('integrity', 'verify', `The checksum for ${path} does not match the pinned model.`, { file: path })
          }
          onProgress?.(size)
          controller.close()
          return
        }
        bytes += value.byteLength
        if (bytes > size) throw assetError('integrity', 'verify', `The download for ${path} exceeded its expected size.`, { file: path })
        hash?.update(value)
        const now = performance.now()
        if (now - lastUpdate >= 150) {
          onProgress?.(bytes)
          lastUpdate = now
        }
        controller.enqueue(value)
      } catch (cause) {
        const error = cause?.details ? cause : assetError('download-interrupted', 'download', `The transfer of ${path} was interrupted. Try again.`,
          { file: path, cause, retryable: true })
        controller.error(error)
        await reader.cancel(error).catch(() => {})
      }
    },
    cancel(reason) { return reader.cancel(reason) },
  })
  return new Response(body, { headers: { 'Content-Length': String(size) } })
}

export async function modelAssetBytes({ asset, url, onProgress, localFiles, cache }) {
  const { path, size } = asset
  let blob
  if (localFiles) {
    blob = selectedModelFile(localFiles, asset)
  } else {
    cache.assertAvailable()
    const cached = await cache.match(onnxCache, url, path)
    if (cached) {
      try {
        blob = await cached.blob()
      } catch (cause) {
        cache.unavailable('cache-read', path, cause)
      }
      if (blob?.size === size) cache.hit()
      else blob = undefined
    }
    if (!blob) {
      // Finish validation before persisting so a storage failure cannot obscure a transfer failure.
      blob = await (await checkedModelResponse({ ...asset, url }, onProgress)).blob()
      await cache.put(onnxCache, url, new Response(blob, { headers: { 'Content-Length': String(size) } }), path)
    }
  }
  try {
    const bytes = new Uint8Array(await blob.arrayBuffer())
    onProgress(size)
    return bytes
  } catch (cause) {
    throw assetError(localFiles ? 'local-file' : 'initialize', 'read', `Could not read ${path}. Choose a smaller model or select the file again.`,
      { file: path, cause })
  }
}
