import { Backend, Engine, LiteRtLm, loadLiteRtLm } from '@litert-lm/core'
import { sha256 } from '@noble/hashes/sha2.js'
import { bytesToHex } from '@noble/hashes/utils.js'
import { liteRtModel, OUTPUT_TOKENS } from './chat-model.js'

let engine
let conversation
let disableThinking = true

function send(type, data = {}) {
  self.postMessage({ type, ...data })
}

function errorMessage(error) {
  if (error?.name === 'QuotaExceededError') {
    return 'Browser storage is full. Free up space and try again.'
  }
  return error instanceof Error ? error.message : String(error)
}

function cacheFile(model) {
  return `browser-model-sdk-${model.sha256}.litertlm`
}

async function readCachedModel(root, model) {
  try {
    const handle = await root.getFileHandle(cacheFile(model))
    const file = await handle.getFile()
    return file.size === model.size ? file : undefined
  } catch (error) {
    if (error.name !== 'NotFoundError') throw error
  }
}

function verifyWeights(model) {
  const hash = sha256.create()
  const blockSize = 4 * 1024 ** 2
  let block = new Uint8Array(blockSize)
  let buffered = 0
  let loaded = 0
  let lastUpdate = 0
  send('progress', { loaded })
  return new TransformStream({
    transform(chunk, controller) {
      loaded += chunk.byteLength
      if (loaded > model.size) throw new Error('The model file exceeded its expected size.')
      hash.update(chunk)
      const now = performance.now()
      if (now - lastUpdate >= 125 || loaded === model.size) {
        send('progress', { loaded })
        lastUpdate = now
      }
      // Write in blocks to avoid an OPFS write for every network chunk.
      for (let offset = 0; offset < chunk.length;) {
        const count = Math.min(blockSize - buffered, chunk.length - offset)
        block.set(chunk.subarray(offset, offset + count), buffered)
        offset += count
        buffered += count
        if (buffered === blockSize) {
          controller.enqueue(block)
          block = new Uint8Array(blockSize)
          buffered = 0
        }
      }
    },
    flush(controller) {
      if (loaded !== model.size || bytesToHex(hash.digest()) !== model.sha256) {
        throw new Error('The model file failed its integrity check. Use a fresh copy of the selected model.')
      }
      if (buffered) controller.enqueue(block.subarray(0, buffered))
    },
  })
}

async function getModel(model) {
  const root = await navigator.storage.getDirectory()
  const filename = cacheFile(model)
  return navigator.locks.request(filename, async () => {
    const cached = await readCachedModel(root, model)
    if (cached) return cached

    const verify = verifyWeights(model)
    const response = await fetch(model.url, { credentials: 'omit', cache: 'no-store' })
    if (!response.ok || !response.body) {
      throw new Error(`Couldn't download the model from Hugging Face (HTTP ${response.status}).`)
    }

    const handle = await root.getFileHandle(filename, { create: true })
    const file = await handle.createWritable()

    // Closing the writer commits the file. A failed stream leaves no usable cached copy.
    await response.body.pipeThrough(verify).pipeTo(file)
    return handle.getFile()
  })
}

function createConversation() {
  return engine.createConversation({
    ...(disableThinking ? { preface: { extra_context: { enable_thinking: false } } } : {}),
    sessionConfig: { maxOutputTokens: OUTPUT_TOKENS },
  })
}

async function load(registration) {
  const model = liteRtModel(registration)
  disableThinking = model.disableThinking
  const weights = await getModel(model)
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
  send('ready')
}

async function generate(prompt) {
  const reader = conversation.sendMessageStreaming(prompt).getReader()

  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      const text = value.content?.filter((part) => part.type === 'text').map((part) => part.text).join('')
      if (text) send('delta', { text })
    }

    // Wait for the native executor to release before accepting another turn.
    await conversation.getTokenCount()
    send('done')
  } catch (error) {
    send('generation-error', { message: errorMessage(error) })
  } finally {
    reader.releaseLock()
  }
}

async function handleMessage({ data }) {
  switch (data.type) {
    case 'load':
      await load(data.registration)
      break
    case 'generate':
      await generate(data.prompt)
      break
    case 'reset':
      await conversation.delete()
      conversation = await createConversation()
      send('reset')
      break
  }
}

self.addEventListener('message', (event) => {
  handleMessage(event).catch((error) => send('error', { message: errorMessage(error) }))
})
