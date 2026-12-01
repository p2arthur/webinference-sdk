import { cachedFiles } from './cached-weights.js'
import { getDeviceInfo } from './device.js'
import { ModelError, checkAbort } from './errors.js'
import { localModelSource } from './local-models.js'
import { describeModel, inspectModel } from './model-discovery.js'
import { isRegistration } from './model-registry.js'
import { createModelSession } from './model-session.js'
import { modelDevice, validateCache } from './preflight.js'
import { workerFactories } from './worker-factories.js'
import { createWorkerTransport } from './worker-transport.js'

export { getDeviceInfo, ModelError, inspectModel }
export { HUGGING_FACE_BROWSE_URL, listModels } from './model-discovery.js'
export { rememberModelFile, reconnectModelFile, forgetModelFile } from './model-file-handle.js'
export { createConversation } from './conversation.js'
export { getCachedModelFile } from './cached-weights.js'
export { scanLocalModels } from './local-models.js'
export { preflightModel } from './preflight.js'

async function resolveModel(input, task, signal) {
  const operation = 'openModel'
  if (typeof input === 'string') {
    const report = await inspectModel(input, { signal, findRelated: false })
    const model = report.models.find((candidate) => !task || candidate.task === task)
    if (model) return model
    const code = report.status === 'access-required' ? 'ACCESS_REQUIRED' : 'UNSUPPORTED_MODEL'
    const suggestion = task ? `Choose a compatible ${task} export.` : 'Call inspectModel to find related browser exports.'
    throw new ModelError(code, [report.issues[0], suggestion].filter(Boolean).join(' '), { operation, repo: report.repo })
  }
  if (input?.source === 'local') {
    throw new ModelError('INVALID_MODEL', 'Pass the local model descriptor returned by scanLocalModels. Scan the folder again if the descriptor was copied or saved separately.', { operation })
  }
  if (!isRegistration(input)) {
    throw new ModelError('INVALID_MODEL', 'Pass a model descriptor from listModels, inspectModel, or scanLocalModels, or a Hugging Face URL.', { operation })
  }
  return describeModel(input)
}

export async function openModel(input, { task, signal, onProgress, cache = 'prefer', allowWeightDownload = true, maxOutputTokens } = {}) {
  const operation = 'openModel'
  validateCache(cache, operation)
  checkAbort(signal, operation)
  const local = localModelSource(input)
  if (typeof allowWeightDownload !== 'boolean' || (!allowWeightDownload && typeof input === 'string')) {
    throw new ModelError('INVALID_ARGUMENT', 'Use a model descriptor for a cache-only load and a boolean allowWeightDownload option.', { operation })
  }
  const model = local ? input : await resolveModel(input, task, signal)
  if (task && model.task !== task) {
    throw new ModelError('UNSUPPORTED_MODEL', `This export supports ${model.task}. Choose a ${task} export.`, { operation, repo: model.repo })
  }
  if (maxOutputTokens !== undefined &&
      (model.task !== 'chat' || !Number.isSafeInteger(maxOutputTokens) || maxOutputTokens <= 0)) {
    throw new ModelError('INVALID_ARGUMENT', 'maxOutputTokens must be a positive integer for a chat model.', { operation, repo: model.repo })
  }
  const snapshot = !local && !allowWeightDownload ? await cachedFiles(model, cache, operation, signal) : undefined
  const { blockers } = await modelDevice(model, cache)
  checkAbort(signal, operation, model.repo)
  if (blockers.length) {
    const { code, message } = blockers[0]
    throw new ModelError('DEVICE_UNSUPPORTED', message, {
      operation, repo: model.repo,
      details: { kind: code === 'CACHE_UNAVAILABLE' ? 'cache' : 'device', stage: 'preflight', retryable: false },
    })
  }

  let worker
  try {
    const { default: WorkerFactory } = await workerFactories[model.adapter]()
    checkAbort(signal, operation, model.repo)
    worker = new WorkerFactory({ name: model.adapter })
  } catch (cause) {
    checkAbort(signal, operation, model.repo)
    throw new ModelError('WORKER_FAILED', 'Could not start the model worker. Check that this site allows blob workers.', { operation, repo: model.repo, cause })
  }

  const transport = createWorkerTransport(worker, model.repo, model.adapter)
  let loadedBytes = 0
  try {
    const request = { type: 'load', registration: local?.registration ?? model, localFiles: local?.files ?? snapshot, cache, maxOutputTokens }
    const result = await transport.run(operation, request, signal, (data, resolve) => {
      if (data.type === 'load-progress' || data.type === 'progress') {
        if (Number.isFinite(data.loaded)) loadedBytes = Math.max(loadedBytes, Math.min(data.loaded, model.bytes))
        onProgress?.({ stage: local || snapshot ? 'read' : 'download', loadedBytes, totalBytes: model.bytes })
      }
      if (data.type === 'initializing' || data.type === 'preparing') {
        onProgress?.({ stage: 'initialize', loadedBytes: model.bytes, totalBytes: model.bytes })
      }
      if (data.type === 'ready') {
        onProgress?.({ stage: 'ready', loadedBytes: model.bytes, totalBytes: model.bytes })
        resolve({ cache: snapshot ? { policy: cache, status: 'cached', hits: snapshot.size, writes: 0, bypassed: 0 } : data.cache, chatSettings: data.chatSettings })
      }
    })
    return createModelSession(model, transport, result)
  } catch (error) {
    transport.dispose()
    throw error
  }
}
