import {
  AutoModelForCausalLM, AutoTokenizer, env, TextStreamer,
} from '@huggingface/transformers'
import { isRegistration, onnxChatConfigSupported, onnxChatExternalFiles, onnxChatVariant } from './model-registry.js'
import { OUTPUT_TOKENS } from './chat-model.js'

env.allowLocalModels = false
env.backends.onnx.wasm.numThreads = 1

const send = (type, data = {}) => self.postMessage({ type, ...data })
let model
let tokenizer
let history = []
let busy = false
let contextLimit = 1024

async function load(registration) {
  if (!isRegistration(registration) || registration.adapter !== 'onnx-chat') throw new Error('Choose a Transformers.js ONNX chat export.')
  const graph = registration.files[0].path
  const { dtype, modelFile } = onnxChatVariant(graph)
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' })
  if (!adapter) throw new Error('This browser has no WebGPU adapter.')
  if (['fp16', 'q4f16'].includes(dtype) && !adapter.features.has('shader-f16')) {
    throw new Error('This export needs FP16 shaders. Choose a Q4 or FP32 variant for this adapter.')
  }

  const loadedFiles = new Map()
  let lastUpdate = 0
  const options = {
    revision: registration.revision,
    progress_callback(event) {
      if (event.status !== 'progress' || !Number.isFinite(event.loaded)) return
      loadedFiles.set(event.file, event.loaded)
      if (performance.now() - lastUpdate < 120) return
      lastUpdate = performance.now()
      send('progress', { loaded: [...loadedFiles.values()].reduce((sum, size) => sum + size, 0) })
    },
  }
  tokenizer = await AutoTokenizer.from_pretrained(registration.repo, options)
  const files = registration.files.map(({ path }) => path)
  model = await AutoModelForCausalLM.from_pretrained(registration.repo, {
    ...options,
    device: 'webgpu', dtype, model_file_name: modelFile,
    use_external_data_format: onnxChatExternalFiles(graph, files).length,
  })
  if (!onnxChatConfigSupported(model.config)) throw new Error('The loaded ONNX model does not expose a supported text decoder.')
  const supportedContext = model.config.max_position_embeddings
  contextLimit = Number.isInteger(supportedContext) && supportedContext > 0 ? Math.min(1024, supportedContext) : 1024
  send('ready')
}

function formatHistory(messages) {
  if (tokenizer.chat_template) return tokenizer.apply_chat_template(messages, { tokenize: false, add_generation_prompt: true })
  if (messages.length === 1) return messages[0].content
  return messages.map(({ role, content }) => `${role === 'user' ? 'User' : 'Assistant'}: ${content}`).join('\n') + '\nAssistant:'
}

async function generate(prompt) {
  const messages = [...history, { role: 'user', content: prompt }]
  const outputLimit = Math.min(OUTPUT_TOKENS, Math.max(1, Math.floor(contextLimit / 4)))
  const inputLimit = contextLimit - outputLimit
  let formatted = formatHistory(messages)
  let inputTokens = tokenizer.encode(formatted, { add_special_tokens: !tokenizer.chat_template })
  while (messages.length > 1 && inputTokens.length > inputLimit) {
    messages.splice(0, 2)
    formatted = formatHistory(messages)
    inputTokens = tokenizer.encode(formatted, { add_special_tokens: !tokenizer.chat_template })
  }
  if (inputTokens.length > inputLimit) throw new Error(`This message exceeds the ${inputLimit}-token input limit.`)
  const inputs = tokenizer(formatted, { add_special_tokens: !tokenizer.chat_template })
  let text = ''
  const streamer = new TextStreamer(tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function(fragment) {
      if (!fragment) return
      text += fragment
      send('delta', { text: fragment })
    },
  })
  const output = await model.generate({
    ...inputs, streamer, max_new_tokens: outputLimit, return_dict_in_generate: false,
  })
  output.dispose()
  if (text.trim()) history = [...messages, { role: 'assistant', content: text }]
  send('done')
}

self.addEventListener('message', async ({ data }) => {
  if (busy) return
  busy = true
  try {
    if (data.type === 'load') await load(data.registration)
    if (data.type === 'generate' && model) await generate(data.prompt)
    if (data.type === 'reset') {
      history = []
      send('reset')
    }
  } catch (error) {
    send(data.type === 'generate' ? 'generation-error' : 'error', { message: error?.message ?? String(error) })
  } finally {
    busy = false
  }
})
