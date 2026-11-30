import { AutoConfig, AutoTokenizer, env as transformersEnv } from '@huggingface/transformers'
import { env, InferenceSession, Tensor } from 'onnxruntime-web/webgpu'
import { workerError } from './errors.js'
import { createLoadCache } from './load-cache.js'
import { modelAssetBytes, useLocalTransformersFiles, useRemoteTransformersFiles } from './model-assets.js'
import { hubAsset, isRegistration, layaConfigSupported } from './model-registry.js'

const graphPath = 'onnx/model_fp16.onnx'
const weightsPath = 'onnx/model_fp16.onnx_data'
const maxStateCharacters = 8192
const batchSize = 16

env.wasm.numThreads = 1
env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/'
env.webgpu.powerPreference = 'high-performance'
transformersEnv.allowLocalModels = false

let engine
let busy = false

const send = (type, data = {}) => self.postMessage({ type, ...data })

function readAsset(repo, revision, asset, offset, localFiles, cache) {
  return modelAssetBytes({
    url: localFiles ? undefined : hubAsset(repo, revision, asset.path),
    localFiles, cache, asset,
    onProgress: (loaded) => send('load-progress', { loaded: offset + loaded }),
  })
}

async function load({ registration, localFiles, cache: policy }) {
  if (!isRegistration(registration) || registration.adapter !== 'laya-choice') throw new Error('Choose a compatible Laya model.')
  const { repo, revision, files } = registration
  const cache = createLoadCache(policy, Boolean(localFiles))
  if (localFiles) useLocalTransformersFiles(transformersEnv, repo, localFiles)
  else useRemoteTransformersFiles(transformersEnv, registration, cache)
  const graph = files.find(({ path }) => path === graphPath)
  const weights = files.find(({ path }) => path === weightsPath)
  const config = await AutoConfig.from_pretrained(repo, { revision })
  if (!layaConfigSupported(config)) throw new Error('This Laya export uses a different choice or tokenizer configuration.')
  const tokenizer = await AutoTokenizer.from_pretrained(repo, { revision })
  const graphData = await readAsset(repo, revision, graph, 0, localFiles, cache)
  const externalData = await readAsset(repo, revision, weights, graph.size, localFiles, cache)
  const storage = cache.snapshot()
  send('preparing')
  const session = await InferenceSession.create(graphData, {
    executionProviders: ['webgpu'],
    externalData: [{ path: weightsPath.split('/').at(-1), data: externalData }],
    enableMemPattern: false,
    enableCpuMemArena: false,
    extra: { session: { use_device_allocator_for_initializers: '1', disable_prepacking: '1' } },
  })
  const encode = (text) => tokenizer.encode(text, { add_special_tokens: false })
  const [start] = encode('[CLS]')
  const [end] = encode('[SEP]')
  const [marker] = encode('[MASK]')
  const [pad] = encode('[PAD]')
  engine = {
    session, encode, start, end, marker, pad,
    contextLimit: Math.min(config.laya.max_len, 1024),
    optionLimit: config.laya.max_option_tokens,
    temperature: config.laya.temperature_by_options['choice:3-5'],
  }
  send('ready', { cache: storage })
}

async function predictBatch(messages, { header, markers, tokenLimit }) {
  const { session, encode, end, pad, temperature } = engine
  const tokenized = messages.map((text) => encode(text.slice(0, maxStateCharacters).replaceAll('[MASK]', ' ')))
  const sequences = tokenized.map((tokens) => [...header, ...tokens.slice(0, tokenLimit), end])
  const count = sequences.length
  const length = Math.max(...sequences.map((sequence) => sequence.length))
  const choices = markers.length
  const ids = new BigInt64Array(count * length).fill(BigInt(pad))
  const attention = new BigInt64Array(count * length)
  const positions = new BigInt64Array(count * choices)
  const markerIds = markers.map(BigInt)
  for (let row = 0; row < count; row++) {
    ids.set(sequences[row].map(BigInt), row * length)
    attention.fill(1n, row * length, row * length + sequences[row].length)
    positions.set(markerIds, row * choices)
  }
  const feeds = {
    input_ids: new Tensor('int64', ids, [count, length]),
    attention_mask: new Tensor('int64', attention, [count, length]),
    marker_pos: new Tensor('int64', positions, [count, choices]),
    marker_mask: new Tensor('bool', new Uint8Array(count * choices).fill(1), [count, choices]),
    qtype: new Tensor('int64', new BigInt64Array(count), [count]),
  }
  let output
  try {
    output = await session.run(feeds, ['logits'])
    const scores = output.logits.data
    return tokenized.map((tokens, row) => {
      const logits = Array.from(scores.subarray(row * choices, (row + 1) * choices), (value) => value / temperature)
      const peak = Math.max(...logits)
      const best = logits.indexOf(peak)
      if (best < 0 || !Number.isFinite(peak)) throw new Error('Laya returned invalid scores.')
      const exponentials = logits.map((value) => Math.exp(value - peak))
      const sum = exponentials.reduce((total, value) => total + value, 0)
      return {
        route: best,
        probabilities: exponentials.map((value) => value / sum),
        truncated: tokens.length > tokenLimit || messages[row].length > maxStateCharacters,
      }
    })
  } finally {
    for (const tensor of Object.values(feeds)) tensor.dispose()
    output?.logits.dispose()
  }
}

async function run(messages, choices, question) {
  const { start, encode, end, marker, optionLimit, contextLimit } = engine
  const header = [start, ...encode(`choice question: ${question.replaceAll('[MASK]', ' ')}`), end]
  const markers = []
  for (const choice of choices) {
    markers.push(header.length)
    header.push(marker, ...encode(` ${choice.replaceAll('[MASK]', ' ')}`).slice(0, optionLimit))
  }
  header.push(end)
  const tokenLimit = contextLimit - header.length - 1
  if (tokenLimit < 1) throw new Error('Shorten the classification question or choices.')
  for (let index = 0; index < messages.length; index += batchSize) {
    const records = await predictBatch(messages.slice(index, index + batchSize), { header, markers, tokenLimit })
    send('batch', { records })
  }
  send('done')
}

self.addEventListener('message', async ({ data }) => {
  if (busy) return
  busy = true
  try {
    if (data.type === 'load') await load(data)
    if (data.type === 'run' && engine) await run(data.messages, data.choices, data.question)
  } catch (error) {
    send('error', workerError(error, data.type === 'load'))
  } finally {
    busy = false
  }
})
