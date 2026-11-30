import { env as ortEnv, InferenceSession, Tensor } from 'onnxruntime-web/webgpu'
import { AutoProcessor, AutoTokenizer, BaseStreamer, env as hfEnv, MultiModalityCausalLM } from '@huggingface/transformers'
import { turboTokenizer } from './cache-store.js'
import { workerError } from './errors.js'
import { createLoadCache } from './load-cache.js'
import { modelAssetBytes, useLocalTransformersFiles, useRemoteTransformersFiles } from './model-assets.js'
import { hubAsset, isRegistration } from './model-registry.js'

const turboFiles = [
  { key: 'encoder', path: 'text_encoder/model.onnx', dimensions: { batch_size: 1 } },
  { key: 'unet', path: 'unet/model.onnx', dimensions: { batch_size: 1, num_channels: 4, height: 64, width: 64, sequence_length: 77 } },
  { key: 'decoder', path: 'vae_decoder/model.onnx', dimensions: { batch_size: 1, num_channels_latent: 4, height_latent: 64, width_latent: 64 } },
]

let model
let busy = false

function send(type, data = {}) {
  self.postMessage({ type, ...data })
}

hfEnv.allowLocalModels = false
hfEnv.backends.onnx.wasm.numThreads = 1
ortEnv.wasm.numThreads = 1
ortEnv.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/'
ortEnv.webgpu.powerPreference = 'high-performance'

async function loadTurbo(registration, localFiles, cache) {
  let tokenizer
  if (localFiles) {
    useLocalTransformersFiles(hfEnv, registration.repo, localFiles, 'tokenizer/')
    tokenizer = await AutoTokenizer.from_pretrained(registration.repo)
  } else {
    tokenizer = await AutoTokenizer.from_pretrained(turboTokenizer.repo, { revision: turboTokenizer.revision })
  }
  tokenizer.pad_token_id = 0

  const sessions = {}
  let loaded = 0
  for (const asset of turboFiles) {
    const weights = await modelAssetBytes({
      url: localFiles ? undefined : hubAsset(registration.repo, registration.revision, asset.path),
      localFiles, cache,
      asset: registration.files.find(({ path }) => path === asset.path),
      onProgress: (bytes) => send('load-progress', { loaded: loaded + bytes }),
    })
    loaded += weights.byteLength
    send('load-progress', { loaded, label: `Preparing ${asset.key}` })
    sessions[asset.key] = await InferenceSession.create(weights, {
      executionProviders: ['webgpu'],
      freeDimensionOverrides: asset.dimensions,
      enableMemPattern: false,
      enableCpuMemArena: false,
      extra: { session: {
        disable_prepacking: '1',
        use_device_allocator_for_initializers: '1',
        use_ort_model_bytes_directly: '1',
        use_ort_model_bytes_for_initializers: '1',
      } },
    })
  }
  return { tokenizer, sessions }
}

// Box–Muller transform with a seeded 32-bit PRNG for repeatable initial latents.
function noiseLatents(seed) {
  let state = seed >>> 0
  function random() {
    state = (state + 0x6d2b79f5) >>> 0
    let value = Math.imul(state ^ (state >>> 15), state | 1)
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61)
    return ((value ^ (value >>> 14)) >>> 0) / 2 ** 32
  }

  const values = new Float32Array(4 * 64 * 64)
  for (let i = 0; i < values.length; i++) {
    values[i] = Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random())
  }
  return values
}

async function generateTurbo(prompt, seed) {
  const { tokenizer, sessions } = model
  const shape = [1, 4, 64, 64]
  const tokens = tokenizer(prompt, { padding: 'max_length', truncation: true, max_length: 77, return_tensor: false })
  const tensors = []
  function keep(tensor) {
    tensors.push(tensor)
    return tensor
  }

  try {
    send('generate-progress', { label: 'Encoding prompt', fraction: 0.15 })
    const ids = keep(new Tensor('int32', Int32Array.from(tokens.input_ids, Number), [1, 77]))
    const encoded = await sessions.encoder.run({ input_ids: ids })
    for (const tensor of Object.values(encoded)) keep(tensor)

    send('generate-progress', { label: 'Denoising image', fraction: 0.35 })
    const sigma = 14.6146
    const noise = noiseLatents(seed)
    const scaled = noise.map((value) => value * sigma / Math.hypot(sigma, 1))
    const predicted = await sessions.unet.run({
      sample: keep(new Tensor('float32', scaled, shape)),
      timestep: keep(new Tensor('int64', BigInt64Array.of(999n), [1])),
      encoder_hidden_states: encoded.last_hidden_state,
    })
    const prediction = keep(predicted.out_sample).data
    const latent = noise.map((value, index) => (value - prediction[index]) * sigma / 0.18215)

    send('generate-progress', { label: 'Decoding pixels', fraction: 0.8 })
    const decoded = await sessions.decoder.run({ latent_sample: keep(new Tensor('float32', latent, shape)) })
    const pixels = keep(decoded.sample)
    const data = pixels.data
    const [, , height, width] = pixels.dims
    const plane = height * width
    const rgba = new Uint8ClampedArray(plane * 4)
    for (let i = 0; i < plane; i++) {
      for (let channel = 0; channel < 3; channel++) {
        rgba[i * 4 + channel] = (data[channel * plane + i] + 1) * 127.5
      }
      rgba[i * 4 + 3] = 255
    }
    const canvas = new OffscreenCanvas(width, height)
    canvas.getContext('2d').putImageData(new ImageData(rgba, width, height), 0, 0)
    return { blob: await canvas.convertToBlob({ type: 'image/png' }), width, height }
  } finally {
    for (const tensor of tensors) tensor.dispose()
  }
}

async function loadJanus(registration, localFiles) {
  if (localFiles) useLocalTransformersFiles(hfEnv, registration.repo, localFiles)
  const files = new Map()
  let lastUpdate = localFiles ? -Infinity : 0
  const options = {
    revision: registration.revision,
    progress_callback(event) {
      if (event.status !== 'progress') return
      files.set(event.file, event.loaded)
      const now = performance.now()
      if (now - lastUpdate < 150) return
      lastUpdate = now
      const loaded = [...files.values()].reduce((sum, value) => sum + value, 0)
      send('load-progress', { loaded })
    },
  }
  const { repo } = registration
  const processor = await AutoProcessor.from_pretrained(repo, options)
  const janus = await MultiModalityCausalLM.from_pretrained(repo, {
    ...options,
    device: {
      prepare_inputs_embeds: 'wasm', language_model: 'webgpu', lm_head: 'webgpu',
      gen_head: 'webgpu', gen_img_embeds: 'webgpu', image_decode: 'webgpu',
    },
    dtype: {
      prepare_inputs_embeds: 'q4', language_model: 'q4f16', lm_head: 'fp16',
      gen_head: 'fp16', gen_img_embeds: 'fp16', image_decode: 'fp32',
    },
  })
  return { processor, janus }
}

async function generateJanus(prompt) {
  const { processor, janus } = model
  const inputs = await processor([{ role: '<|User|>', content: prompt }], { chat_template: 'text_to_image' })
  const total = processor.num_image_tokens
  let count = -1
  class Progress extends BaseStreamer {
    put() {
      count++
      if (count > 0 && (count % 32 === 0 || count === total)) {
        send('generate-progress', { label: `Rendering image tokens · ${count} / ${total}`, fraction: count / total })
      }
    }
    end() {
      send('generate-progress', { label: 'Decoding pixels', fraction: 0.99 })
    }
  }
  const [image] = await janus.generate_images({
    ...inputs, do_sample: true, min_new_tokens: total, max_new_tokens: total, streamer: new Progress(),
  })
  return { blob: await image.toBlob(), width: image.width, height: image.height }
}

self.addEventListener('message', async ({ data }) => {
  if (busy) return
  busy = true
  try {
    if (data.type === 'load') {
      const { registration, localFiles, cache: policy } = data
      if (!isRegistration(registration) || !['sd-turbo', 'janus-image'].includes(registration.adapter)) {
        throw new Error('Choose a compatible image generation export.')
      }
      const engine = registration.adapter
      const cache = createLoadCache(policy, Boolean(localFiles))
      if (!localFiles) useRemoteTransformersFiles(hfEnv, registration, cache)
      const handles = engine === 'sd-turbo' ? await loadTurbo(registration, localFiles, cache) : await loadJanus(registration, localFiles)
      model = { engine, ...handles }
      send('ready', { cache: cache.snapshot() })
    } else if (data.type === 'generate' && model) {
      const result = model.engine === 'sd-turbo' ? await generateTurbo(data.prompt, data.seed) : await generateJanus(data.prompt)
      send('result', result)
    }
  } catch (error) {
    send('error', workerError(error, data.type === 'load'))
  } finally {
    busy = false
  }
})
