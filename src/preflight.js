import { liteCacheName, modelAssetEntries } from './cache-store.js'
import { getDeviceInfo } from './device.js'
import { checkAbort, ModelError } from './errors.js'
import { localModelSource } from './local-models.js'
import { describeModel } from './model-discovery.js'
import { isRegistration } from './model-registry.js'

export function validateCache(policy, operation) {
  if (!['prefer', 'require', 'memory-only'].includes(policy)) {
    throw new ModelError('INVALID_ARGUMENT', 'Cache must be prefer, require, or memory-only.', { operation })
  }
}

export async function modelDevice(model, cache) {
  const browser = globalThis.navigator
  const device = await getDeviceInfo()
  const requirements = {
    secureContext: true,
    webgpu: true,
    webassembly: true,
    worker: true,
    shaderFp16: model.requiresFp16,
    offscreenCanvas: model.task === 'image',
    persistentCache: model.source !== 'local' && cache === 'require',
  }
  const blockers = []
  function check(available, code, message) {
    if (!available) blockers.push({ code, message })
  }
  check(globalThis.isSecureContext, 'SECURE_CONTEXT', 'Use HTTPS or localhost.')
  check(typeof Worker === 'function', 'WORKERS', 'This browser does not support dedicated workers.')
  check(typeof WebAssembly !== 'undefined', 'WASM', 'This browser does not support WebAssembly.')
  check(device.webgpu, 'WEBGPU', 'This browser does not have an available WebGPU adapter.')
  if (requirements.shaderFp16) check(device.shaderFp16, 'FP16', 'This export requires WebGPU FP16 shaders.')
  if (requirements.offscreenCanvas) check(typeof OffscreenCanvas !== 'undefined', 'OFFSCREEN_CANVAS', 'Image generation needs OffscreenCanvas.')
  if (requirements.persistentCache) {
    const available = model.adapter === 'litert-chat'
      ? browser?.storage?.getDirectory && browser?.locks
      : typeof globalThis.caches !== 'undefined'
    check(available, 'CACHE_UNAVAILABLE', 'Required model cache storage is unavailable. Try cache: prefer or memory-only.')
  }
  return { device, requirements, blockers }
}

async function cacheState(asset) {
  try {
    if (asset.store === 'opfs') {
      const root = await navigator.storage.getDirectory()
      const handle = await root.getFileHandle(liteCacheName(asset.sha256))
      return (await handle.getFile()).size === asset.size ? 'cached' : 'missing'
    }
    if (!await caches.has(asset.store)) return 'missing'
    const response = await caches.match(asset.url, { cacheName: asset.store })
    if (!response) return 'missing'
    const size = response.headers.get('Content-Length')
    return size === null ? 'unknown' : Number(size) === asset.size ? 'cached' : 'missing'
  } catch (error) {
    return error.name === 'NotFoundError' ? 'missing' : 'unknown'
  }
}

export async function preflightModel(input, { cache = 'prefer', signal } = {}) {
  const operation = 'preflightModel'
  validateCache(cache, operation)
  checkAbort(signal, operation)
  const local = localModelSource(input)
  if (!local && (input?.source === 'local' || !isRegistration(input))) {
    throw new ModelError('INVALID_MODEL', 'Pass a descriptor from listModels, inspectModel, or scanLocalModels.', { operation })
  }
  const model = local ? input : describeModel(input)
  const [checks, files] = await Promise.all([
    modelDevice(model, cache),
    Promise.all(modelAssetEntries(model).map(async ({ path, size, ...asset }) => ({
      path, size,
      state: local ? 'local' : cache === 'memory-only' ? 'bypassed' : await cacheState({ ...asset, size }),
    }))),
  ])
  checkAbort(signal, operation, model.repo)
  const knownDownloadBytes = files.reduce((sum, file) => (
    sum + (file.state === 'missing' || file.state === 'bypassed' ? file.size : 0)
  ), 0)
  return {
    ...checks, files,
    totalBytes: files.reduce((sum, file) => sum + file.size, 0),
    downloadBytes: files.some(({ state }) => state === 'unknown') ? null : knownDownloadBytes,
    knownDownloadBytes,
  }
}
