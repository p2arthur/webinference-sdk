import { getDeviceInfo } from './device.js'
import { ModelError, checkAbort } from './errors.js'
import { describeModel, inspectModel } from './model-discovery.js'
import { isRegistration } from './model-registry.js'
import { createModelSession } from './model-session.js'
import { workerFactories } from './worker-factories.js'
import { createWorkerTransport } from './worker-transport.js'

export { getDeviceInfo, ModelError, inspectModel }
export { HUGGING_FACE_BROWSE_URL, listModels } from './model-discovery.js'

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
  if (!isRegistration(input)) {
    throw new ModelError('INVALID_MODEL', 'Pass a model descriptor from listModels or inspectModel, or a Hugging Face URL.', { operation })
  }
  const model = describeModel(input)
  if (task && model.task !== task) {
    throw new ModelError('UNSUPPORTED_MODEL', `This export supports ${model.task}. Choose a ${task} export.`, { operation, repo: model.repo })
  }
  return model
}

async function checkDevice(model) {
  const browser = globalThis.navigator
  const device = await getDeviceInfo()
  const context = { operation: 'openModel', repo: model.repo }
  if (!device.webgpu || typeof Worker !== 'function' || typeof WebAssembly === 'undefined' || !globalThis.isSecureContext) {
    throw new ModelError('DEVICE_UNSUPPORTED', 'Use a browser with WebGPU, WebAssembly, and workers over HTTPS or localhost.', context)
  }
  if (model.requiresFp16 && !device.shaderFp16) {
    throw new ModelError('DEVICE_UNSUPPORTED', 'This export requires WebGPU FP16 shaders. Try a device with shader-f16 support.', context)
  }
  if (model.adapter === 'litert-chat' && (!browser.storage?.getDirectory || !browser.locks)) {
    throw new ModelError('DEVICE_UNSUPPORTED', 'LiteRT-LM needs the browser’s private file system and Web Locks APIs.', context)
  }
  if (model.task === 'image' && typeof OffscreenCanvas === 'undefined') {
    throw new ModelError('DEVICE_UNSUPPORTED', 'Image generation needs OffscreenCanvas.', context)
  }
}

export async function openModel(input, { task, signal, onProgress } = {}) {
  const operation = 'openModel'
  checkAbort(signal, operation)
  const model = await resolveModel(input, task, signal)
  await checkDevice(model)
  checkAbort(signal, operation, model.repo)

  let worker
  try {
    const { default: WorkerFactory } = await workerFactories[model.adapter]()
    checkAbort(signal, operation, model.repo)
    worker = new WorkerFactory({ name: model.adapter })
  } catch (cause) {
    checkAbort(signal, operation, model.repo)
    throw new ModelError('WORKER_FAILED', 'Could not start the model worker. Check that this site allows blob workers.', { operation, repo: model.repo, cause })
  }

  const transport = createWorkerTransport(worker, model.repo)
  let loadedBytes = 0
  try {
    await transport.run(operation, { type: 'load', registration: model }, signal, (data, resolve) => {
      if (data.type === 'load-progress' || data.type === 'progress') {
        if (Number.isFinite(data.loaded)) loadedBytes = Math.max(loadedBytes, Math.min(data.loaded, model.bytes))
        onProgress?.({ stage: 'download', loadedBytes, totalBytes: model.bytes })
      }
      if (data.type === 'initializing' || data.type === 'preparing') {
        onProgress?.({ stage: 'initialize', loadedBytes: model.bytes, totalBytes: model.bytes })
      }
      if (data.type === 'ready') {
        onProgress?.({ stage: 'ready', loadedBytes: model.bytes, totalBytes: model.bytes })
        resolve()
      }
    })
    return createModelSession(model, transport)
  } catch (error) {
    transport.dispose()
    throw error
  }
}
