import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import test from 'node:test'
import { inspectModel, listModels } from '../src/model-discovery.js'
import { localModelSource, scanLocalModels } from '../src/local-models.js'
import { modelAssetBytes, useLocalTransformersFiles } from '../src/model-assets.js'
import { createLoadCache } from '../src/load-cache.js'
import { preflightModel } from '../src/preflight.js'
import { hubAsset } from '../src/model-registry.js'
import { isRegistration, janusFiles, layaFiles, turboFiles, turboTokenizerFiles } from '../src/model-registry.js'
import { createModelSession } from '../src/model-session.js'
import { createWorkerTransport } from '../src/worker-transport.js'

class TestWorker extends EventTarget {
  messages = []
  terminations = 0

  postMessage(data) {
    this.messages.push(data)
  }

  terminate() {
    this.terminations++
  }

  reply(data) {
    this.dispatchEvent(new MessageEvent('message', { data }))
  }
}

const repo = 'example/model'

function setup(task, adapter) {
  const worker = new TestWorker()
  const session = createModelSession({ task, adapter, repo }, createWorkerTransport(worker, repo))
  return { session, worker }
}

test('the catalog has 100 distinct, valid pinned registrations', async () => {
  const catalog = JSON.parse(await readFile(new URL('../src/model-catalog.json', import.meta.url), 'utf8'))
  assert.equal(catalog.length, 100)
  assert.equal(new Set(catalog.map(({ repo }) => repo.toLowerCase())).size, 100)
  assert.ok(catalog.every(isRegistration))

  const models = await listModels()
  assert.deepEqual(models.map(({ repo, revision }) => [repo, revision]), catalog.map(({ repo, revision }) => [repo, revision]))
  assert.ok(models.every(isRegistration))
})

test('bad model links produce an actionable inspection error', async () => {
  await assert.rejects(inspectModel('https://example.com/owner/model'), {
    code: 'INVALID_MODEL',
    operation: 'inspectModel',
  })
})

test('local scanning keeps nested model exports and external weight shards together', async () => {
  function file(path, content = '{}') {
    const item = new File([content], path.split('/').at(-1))
    Object.defineProperty(item, 'webkitRelativePath', { value: path })
    return item
  }
  const config = JSON.stringify({ model_type: 'llama', 'transformers.js_config': { use_external_data_format: true } })
  const files = [
    file('Models/My Chat/config.json', config),
    file('Models/My Chat/tokenizer.json'),
    file('Models/My Chat/tokenizer_config.json'),
    file('Models/My Chat/onnx/model_q4.onnx'),
    file('Models/My Chat/onnx/model_q4.onnx_data'),
    file('Models/My Chat/onnx/model_fp16.onnx'),
    file('Models/Gemma/gemma-4-web.litertlm', 'LITERTLM'),
    file('Models/Ollama/model.gguf'),
  ]

  const { models, issues } = await scanLocalModels(files, { task: 'chat' })
  assert.deepEqual(models.map(({ source, adapter, folder }) => [source, adapter, folder]), [
    ['local', 'litert-chat', 'Models/Gemma'],
    ['local', 'onnx-chat', 'Models/My Chat'],
  ])
  assert.ok(issues.some((issue) => issue.includes('model_fp16.onnx is missing external ONNX weights')))
  assert.ok(issues.some((issue) => issue.includes('gguf')))
  assert.equal(localModelSource(models[1]).files.get('onnx/model_q4.onnx_data'), files[4])
  assert.equal(localModelSource({ ...models[1] }), undefined)
})

test('local scanning accepts a granted directory handle and reports canceled or unreadable folders', async () => {
  const checkpoint = new File(['LITERTLM'], 'gemma-web.litertlm')
  const folder = {
    kind: 'directory', name: 'Models',
    async *values() {
      yield {
        kind: 'directory', name: 'Gemma',
        async *values() {
          yield { kind: 'file', name: checkpoint.name, getFile: async () => checkpoint }
        },
      }
    },
  }
  const result = await scanLocalModels(folder)
  assert.equal(result.models[0].folder, 'Models/Gemma')
  assert.equal(localModelSource(result.models[0]).files.get('model.litertlm'), checkpoint)
  await assert.rejects(scanLocalModels(folder, { signal: AbortSignal.abort() }), { code: 'ABORTED' })
  await assert.rejects(scanLocalModels({ ...folder, values() { throw new Error('Permission denied') } }), { code: 'LOCAL_READ_FAILED' })
})

test('local discovery supports the image and classification layouts', async () => {
  function exportFiles(folder, paths, config = {}) {
    return paths.map((path) => {
      const file = new File([JSON.stringify(path === 'config.json' ? config : {})], path.split('/').at(-1))
      Object.defineProperty(file, 'webkitRelativePath', { value: `Models/${folder}/${path}` })
      return file
    })
  }
  const files = [
    ...exportFiles('Janus', janusFiles, {
      model_type: 'multi_modality', architectures: ['MultiModalityCausalLM'],
    }),
    ...exportFiles('Laya', layaFiles, {
      model_type: 'modernbert', laya: {
        split_words: false, qtypes: { choice: 0 }, max_len: 1024, max_option_tokens: 80,
        temperature_by_options: { 'choice:3-5': 1 },
      },
    }),
    ...exportFiles('Turbo', [...turboFiles, ...turboTokenizerFiles]),
    ...exportFiles('Incomplete Turbo', turboFiles),
  ]
  const { models, issues } = await scanLocalModels(files)
  assert.deepEqual(models.map(({ adapter }) => adapter), ['janus-image', 'laya-choice', 'sd-turbo'])
  assert.equal(issues.length, 1)
  assert.match(issues[0], /Incomplete Turbo is missing tokenizer\/tokenizer.json/)
  const image = await scanLocalModels(files, { task: 'image' })
  assert.deepEqual(image.models.map(({ adapter }) => adapter), ['janus-image', 'sd-turbo'])
})

test('local assets bypass the browser cache and reject missing model files', async () => {
  const file = new File(['model config'], 'config.json')
  const files = new Map([['config.json', file]])
  const env = { backends: { onnx: { wasm: {} } } }
  useLocalTransformersFiles(env, 'local/model', files)
  const response = await env.fetch('/__webinference_local__/local/model/config.json')
  assert.equal(await response.text(), 'model config')
  assert.equal((await env.fetch('https://huggingface.co/local/model/resolve/main/config.json')).status, 404)
  assert.equal((await env.fetch('/__webinference_local__/local/model/missing.json')).status, 404)
  assert.equal(env.allowRemoteModels, false)
  assert.equal(env.useBrowserCache, false)

  const options = { asset: { path: 'config.json', size: file.size }, localFiles: files, onProgress() {} }
  assert.equal(new TextDecoder().decode(await modelAssetBytes(options)), 'model config')
  await assert.rejects(modelAssetBytes({ ...options, asset: { path: 'missing.json', size: file.size } }), /missing or has changed/)
})

test('preferred cache survives a quota failure without downloading an asset twice', async () => {
  const originalFetch = globalThis.fetch
  const originalCaches = globalThis.caches
  let downloads = 0
  let storageOpens = 0
  const quota = new DOMException('Test site quota exhausted', 'QuotaExceededError')
  globalThis.fetch = async () => { downloads++; return new Response('weights') }
  globalThis.caches = {
    async open() {
      storageOpens++
      return { async match() {}, async put() { throw quota } }
    },
  }
  const options = { asset: { path: 'onnx/x.onnx', size: 7 }, url: 'https://example.test/weights', onProgress() {} }
  try {
    const preferred = createLoadCache('prefer')
    assert.equal(new TextDecoder().decode(await modelAssetBytes({ ...options, cache: preferred })), 'weights')
    assert.equal(downloads, 1)
    assert.equal(preferred.snapshot().status, 'memory')
    assert.equal(preferred.snapshot().warning.kind, 'quota')
    assert.equal(preferred.snapshot().warning.file, 'onnx/x.onnx')

    await assert.rejects(modelAssetBytes({ ...options, cache: createLoadCache('require') }), (error) => (
      error.details.kind === 'quota' && error.details.stage === 'cache-write' && error.cause === quota
    ))
    const noCache = createLoadCache('memory-only')
    await modelAssetBytes({ ...options, cache: noCache })
    assert.equal(storageOpens, 2)
    assert.equal(noCache.snapshot().bypassed, 1)
    await assert.rejects(modelAssetBytes({
      ...options, asset: { ...options.asset, size: 8 }, cache: createLoadCache('prefer'),
    }), (error) => error.details.kind === 'download-interrupted' && error.details.retryable)
    await assert.rejects(modelAssetBytes({
      ...options, asset: { ...options.asset, sha256: 'a'.repeat(64) }, cache: createLoadCache('prefer'),
    }), (error) => error.details.kind === 'integrity' && !error.details.retryable)
  } finally {
    globalThis.fetch = originalFetch
    if (originalCaches) globalThis.caches = originalCaches
    else delete globalThis.caches
  }
})

test('preflight combines existing sizes and missing assets without opening a cache', async () => {
  const original = globalThis.caches
  const [descriptor] = await listModels({ task: 'chat' })
  const [file] = descriptor.files
  const url = hubAsset(descriptor.repo, descriptor.revision, file.path)
  globalThis.caches = {
    has: async () => true,
    match: async (key) => key === url ? new Response(null, { headers: { 'Content-Length': String(file.size) } }) : undefined,
    open() { assert.fail('preflight should never create a cache') },
  }
  try {
    const report = await preflightModel(descriptor)
    assert.equal(report.files[0].state, 'cached')
    assert.equal(report.downloadBytes, descriptor.bytes - file.size)
    assert.equal((await preflightModel(descriptor, { cache: 'memory-only' })).downloadBytes, descriptor.bytes)
  } finally {
    if (original) globalThis.caches = original
    else delete globalThis.caches
  }
})

test('a busy model keeps its original request and merges streamed chunks', async () => {
  const { session, worker } = setup('chat', 'onnx-chat')
  const chunks = []
  const reply = session.chat('Hello', { onToken: (chunk) => chunks.push(chunk) })
  await assert.rejects(session.chat('Second request'), { code: 'BUSY' })
  assert.equal(worker.messages.length, 1)
  worker.reply({ type: 'delta', text: 'Hello' })
  worker.reply({ type: 'delta', text: ' there.' })
  worker.reply({ type: 'done' })
  assert.equal(await reply, 'Hello there.')
  assert.deepEqual(chunks, ['Hello', ' there.'])
  const reset = session.reset()
  worker.reply({ type: 'reset' })
  await reset
  session.dispose()
  assert.equal(worker.terminations, 1)
})

test('chat returns text with an opt-in finish event and resets with caller context', async () => {
  const { session, worker } = setup('chat', 'onnx-chat')
  const events = []
  const reply = session.chat('Hello', {
    onToken: (chunk) => events.push(chunk),
    onFinish: (result) => events.push(result),
  })
  worker.reply({ type: 'delta', text: 'Answer' })
  worker.reply({ type: 'done', finishReason: 'length', settings: {
    requestedMaxOutputTokens: 20, effectiveMaxOutputTokens: 10,
  } })
  assert.equal(await reply, 'Answer')
  assert.deepEqual(events, ['Answer', { finishReason: 'length', requestedMaxOutputTokens: 20, effectiveMaxOutputTokens: 10 }])
  const history = [{ role: 'user', content: 'Hi' }, { role: 'assistant', content: 'Hello' }]
  const reset = session.reset({ instructions: 'Be concise', history })
  assert.deepEqual(worker.messages.at(-1), { type: 'reset', instructions: 'Be concise', history })
  worker.reply({ type: 'reset' })
  await reset
  assert.equal(worker.terminations, 0)
  await assert.rejects(session.reset({ history: history.slice(0, 1) }), { code: 'INVALID_ARGUMENT' })
})

test('canceling before a request keeps the session usable and mid-request abort closes it', async () => {
  const { session, worker } = setup('chat', 'onnx-chat')
  await assert.rejects(session.chat('Canceled', { signal: AbortSignal.abort() }), { code: 'ABORTED' })
  assert.equal(worker.messages.length, 0)
  const controller = new AbortController()
  const reply = session.chat('In flight', { signal: controller.signal })
  controller.abort()
  await assert.rejects(reply, { code: 'ABORTED', operation: 'chat', repo })
  await assert.rejects(session.reset(), { code: 'DISPOSED' })
  session.dispose()
  assert.equal(worker.terminations, 1)
})

test('Laya maps scores back to caller choices and reports completed texts', async () => {
  const { session, worker } = setup('classification', 'laya-choice')
  const progress = []
  const choices = [{ label: 'Billing', description: 'Invoices or refunds.' }, 'Support', 'Sales']
  const texts = ['First', 'Second']
  const result = session.classify(texts, choices, { onProgress: (value) => progress.push(value) })
  texts.push('Added after the request began')
  assert.deepEqual(worker.messages[0].messages, ['First', 'Second'])
  assert.deepEqual(worker.messages[0].choices, ['Billing: Invoices or refunds.', 'Support', 'Sales'])
  worker.reply({ type: 'batch', records: [
    { route: 2, probabilities: [.1, .1, .8], truncated: false },
    { route: 0, probabilities: [.9, .1, 0], truncated: true },
  ] })
  worker.reply({ type: 'done' })
  assert.deepEqual((await result).map(({ label, truncated }) => [label, truncated]), [
    ['Sales', false], ['Billing', true],
  ])
  assert.deepEqual(progress, [{ completed: 2, total: 2 }])
  await assert.rejects(session.classify(['Hello'], ['One', 'Two']), { code: 'INVALID_ARGUMENT' })
})
