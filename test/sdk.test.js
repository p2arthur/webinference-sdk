import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import test from 'node:test'
import { inspectModel } from '../src/model-discovery.js'
import { isRegistration } from '../src/model-registry.js'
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
})

test('bad model links produce an actionable inspection error', async () => {
  await assert.rejects(inspectModel('https://example.com/owner/model'), {
    code: 'INVALID_MODEL',
    operation: 'inspectModel',
  })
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
