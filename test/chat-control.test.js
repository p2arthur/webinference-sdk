import test from 'node:test'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { getCachedModelFile, cachedFiles } from '../src/cached-weights.js'
import { openModel } from '../src/index.js'
import { createTestChatAdapter } from '../src/testing.js'
import { createConversation } from '../src/conversation.js'
import { listModels } from '../src/model-discovery.js'

const model = (await listModels()).find(m => m.repo.includes('gemma-4-E2B'))
const bytes = new File(['test weights'], 'cache-entry')
const asset = { path: 'gemma.litertlm', size: bytes.size, sha256: createHash('sha256').update('test weights').digest('hex') }
const descriptor = { ...model, files: [asset] }

test('export streams a file-backed snapshot and verifies size and digest without fetch', async t => {
  t.mock.method(globalThis, 'fetch', () => { throw new Error('Unexpected network access') })
  let file = bytes
  Object.defineProperty(navigator, 'storage', { configurable: true, value: {
    getDirectory: async () => ({ getFileHandle: async () => ({ getFile: async () => file }) }),
  } })
  t.after(() => { delete navigator.storage })
  assert.equal(await getCachedModelFile(descriptor), file)
  file = new File(['xxxx weights'], 'cache-entry')
  await assert.rejects(getCachedModelFile(descriptor), { details: { kind: 'integrity', stage: 'verify', file: asset.path, retryable: false } })
  file = new File(['part'], 'cache-entry')
  await assert.rejects(openModel(descriptor, { allowWeightDownload: false }), e => {
    assert.equal(e.code, 'WEIGHTS_UNAVAILABLE')
    assert.deepEqual(e.missingFiles, [{ path: asset.path, size: asset.size, availableBytes: 4, state: 'missing' }])
    return true
  })
  assert.equal(fetch.mock.callCount(), 0)
})

test('cache-only gathers all missing assets without starting a worker or a transfer', async t => {
  const [onnx] = (await listModels()).filter(m => m.adapter === 'onnx-chat')
  const fetch = t.mock.method(globalThis, 'fetch', () => { throw new Error('Unexpected fetch') })
  await assert.rejects(cachedFiles(onnx, 'memory-only', 'openModel'), e => {
    assert.deepEqual(e.missingFiles.map(f => f.path), onnx.files.map(f => f.path))
    return true
  })
  assert.equal(fetch.mock.callCount(), 0)
})

test('cancel a streamed LiteRT reply, send again on the same session, then observe a lost worker', async () => {
  const fake = createTestChatAdapter({ turns: [
    ({ token }) => { token('partial'); token('late') },
    ({ token }) => token('four'),
    ({ loseDevice }) => loseDevice(),
  ] })
  const session = await fake.openModel(model)
  const controller = new AbortController()
  const chunks = []
  await assert.rejects(session.chat('first', { signal: controller.signal, onToken(text) { chunks.push(text); controller.abort() } }),
    { code: 'ABORTED', recovery: { worker: 'usable', conversation: 'reset', outputEmitted: true } })
  assert.deepEqual(chunks, ['partial'])
  assert.equal(await session.chat('second'), 'four')
  assert.equal(fake.openCount, 1)
  await assert.rejects(session.chat('third'), { recovery: { worker: 'closed', conversation: 'lost', outputEmitted: false } })
})

test('conversation handles serialize resets and retain only their own completed turns', async () => {
  let active, busy = false
  const session = {
    async reset({ history }) { assert.equal(busy, false); active = history.map(m => m.content).join('/') },
    async chat(prompt) {
      busy = true
      await Promise.resolve()
      busy = false
      if (prompt === 'fail') throw new Error('inference error')
      return active || prompt
    },
  }
  const a = createConversation(session), b = createConversation(session)
  assert.deepEqual(await Promise.all([a.chat('red'), b.chat('blue')]), ['red', 'blue'])
  await assert.rejects(a.chat('fail'))
  assert.equal(await a.chat('again'), 'red/red')
  assert.equal(await b.chat('again'), 'blue/blue')
})
