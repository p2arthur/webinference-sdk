import { Backend, Engine, LiteRtLm, loadLiteRtLm } from '@litert-lm/core'
import { fileDigest } from './cached-weights.js'
import { listModels } from './model-discovery.js'
import { chatPreface, liteRtModel, OUTPUT_TOKENS } from './chat-model.js'
import { liteCacheName } from './cache-store.js'
import { workerError } from './errors.js'
import { createLoadCache } from './load-cache.js'
import { checkedModelResponse, selectedModelFile } from './model-assets.js'

let engine
let conversation
let activeReader
let generation
let disableThinking = true
let contextLimit
let settings

function send(type, data = {}) {
  self.postMessage({ type, ...data })
}

async function getModel(model, cache) {
  async function download() {
    return (await checkedModelResponse(model, (loaded) => send('progress', { loaded }))).blob()
  }
  if (cache.policy === 'memory-only') {
    cache.skip()
    return download()
  }

  let root
  try {
    if (!navigator.locks) throw new Error('Web Locks is unavailable.')
    root = await navigator.storage.getDirectory()
  } catch (cause) {
    cache.unavailable('cache-read', model.path, cause)
    cache.skip()
    return download()
  }

  const filename = liteCacheName(model.sha256)
  let entered = false
  try {
    return await navigator.locks.request(filename, async () => {
      entered = true
      try {
        const handle = await root.getFileHandle(filename)
        const file = await handle.getFile()
        if (file.size === model.size) {
          cache.hit()
          return file
        }
      } catch (cause) {
        if (cause.name !== 'NotFoundError') cache.unavailable('cache-read', model.path, cause)
      }

      const blob = await download()
      try {
        const handle = await root.getFileHandle(filename, { create: true })
        await blob.stream().pipeTo(await handle.createWritable())
        const file = await handle.getFile()
        if (file.size !== model.size) throw new Error('The persisted checkpoint has the wrong size.')
        cache.stored()
        return file
      } catch (cause) {
        cache.unavailable('cache-write', model.path, cause)
        cache.skip()
        return blob
      }
    })
  } catch (cause) {
    if (entered) throw cause
    cache.unavailable('cache-read', model.path, cause)
    cache.skip()
    return download()
  }
}

function createConversation(options = {}) {
  return engine.createConversation({
    preface: {
      messages: chatPreface(options),
      ...(disableThinking ? { extra_context: { enable_thinking: false } } : {}),
    },
    sessionConfig: { maxOutputTokens: settings.effectiveMaxOutputTokens },
  })
}

async function load({ registration, localFiles, cache: policy, maxOutputTokens }) {
  let model = liteRtModel(registration)
  if (registration.source === 'local') {
    const file = selectedModelFile(localFiles, registration.files[0])
    const candidates = (await listModels({ task: 'chat' })).filter(m => m.adapter === 'litert-chat' && m.bytes === file.size)
    if (candidates.length) {
      const digest = await fileDigest(file)
      const known = candidates.find(m => m.files[0].sha256 === digest)
      if (known) model = liteRtModel(known)
    }
  }
  const cache = createLoadCache(policy, Boolean(localFiles))
  contextLimit = model.contextTokens
  settings = {
    requestedMaxOutputTokens: maxOutputTokens ?? OUTPUT_TOKENS,
    effectiveMaxOutputTokens: Math.min(maxOutputTokens ?? OUTPUT_TOKENS, model.contextTokens - 1),
  }
  const weights = localFiles
    ? selectedModelFile(localFiles, registration.files[0])
    : await getModel(model, cache)
  disableThinking = model.disableThinking || (registration.source === 'local' && /gemma-4/i.test(weights.name))
  send('initializing')

  const wasmPath = LiteRtLm.DEFAULT_WASM_PATH
  // Emscripten otherwise resolves the binary against the classic worker URL.
  self.Module = { locateFile: (name) => new URL(name, `${wasmPath}/`).href }
  const runtime = await loadLiteRtLm(wasmPath)
  await runtime.setupDefaultWebGpuDevice()
  runtime.liteRtLmWasm.preinitializedWebGPUDevice.lost.then(() => {
    send('error', { fatal: true, message: 'The WebGPU device was lost. Open the model again to reconnect.' })
  })

  engine = await Engine.create({
    model: weights,
    backend: Backend.GPU,
    mainExecutorSettings: { maxNumTokens: model.contextTokens },
  })
  conversation = await createConversation()
  send('ready', { cache: cache.snapshot(), chatSettings: settings })
}

async function generate(prompt) {
  const reader = conversation.sendMessageStreaming(prompt).getReader()
  activeReader = reader
  let finishReason = 'unknown'

  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      const reason = value.finish_reason ?? value.finishReason
      if (reason === 'length' || reason === 'max_tokens') finishReason = 'length'
      else if (reason === 'eos') finishReason = 'stop'
      const text = typeof value.content === 'string' ? value.content :
        value.content?.filter((part) => part.type === 'text').map((part) => part.text).join('')
      if (text) send('delta', { text })
    }

    // Wait for the native executor to release before accepting another turn.
    await conversation.getTokenCount()
    send('done', { finishReason })
  } catch (error) {
    send('generation-error', workerError(error))
  } finally {
    activeReader = undefined
    reader.releaseLock()
  }
}

async function handleMessage({ data }) {
  switch (data.type) {
    case 'load':
      await load(data)
      break
    case 'budget':
      // LiteRT exposes the existing conversation count but no prompt tokenizer.
      send('budget', { budget: { contextLimit, historyTokens: await conversation.getTokenCount(), inputTokens: null, availableReplyTokens: null } })
      break
    case 'generate':
      generation = generate(data.prompt)
      await generation
      break
    case 'cancel':
      // Stream cancellation interrupts native decoding. Deletion waits on the
      // executor mutex before replacing only the conversation on the same GPU engine.
      try {
        await activeReader?.cancel()
        await generation
        await conversation.delete()
        conversation = await createConversation()
        send('canceled')
      } catch (error) { send('error', { ...workerError(error), fatal: true }) }
      break
    case 'reset': {
      const next = await createConversation(data)
      const previous = conversation
      conversation = next
      await previous.delete()
      send('reset')
      break
    }
  }
}

self.addEventListener('message', (event) => {
  handleMessage(event).catch((error) => send('error', workerError(error, event.data.type === 'load')))
})
