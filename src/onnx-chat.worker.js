import {
  AutoModelForCausalLM, AutoTokenizer, env, TextStreamer,
} from '@huggingface/transformers'
import { isRegistration, onnxChatConfigSupported, onnxChatExternalFiles, onnxChatVariant } from './model-registry.js'
import { chatPreface, chatSettings } from './chat-model.js'
import { workerError } from './errors.js'
import { createLoadCache } from './load-cache.js'
import { useLocalTransformersFiles, useRemoteTransformersFiles } from './model-assets.js'

env.allowLocalModels = false
env.backends.onnx.wasm.numThreads = 1

const send = (type, data = {}) => self.postMessage({ type, ...data })
let model
let tokenizer
let history = []
let preface = []
let busy = false
let contextLimit = 1024
let settings
let customLimit

async function load({ registration, localFiles, cache: policy, maxOutputTokens }) {
  if (!isRegistration(registration) || registration.adapter !== 'onnx-chat') throw new Error('Choose a Transformers.js ONNX chat export.')
  const cache = createLoadCache(policy, Boolean(localFiles))
  if (localFiles) useLocalTransformersFiles(env, registration.repo, localFiles)
  else useRemoteTransformersFiles(env, registration, cache)
  const graph = registration.files[0].path
  const { dtype, modelFile } = onnxChatVariant(graph)
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' })
  if (!adapter) throw new Error('This browser has no WebGPU adapter.')
  if (['fp16', 'q4f16'].includes(dtype) && !adapter.features.has('shader-f16')) {
    throw new Error('This export needs FP16 shaders. Choose a Q4 or FP32 variant for this adapter.')
  }

  const loadedFiles = new Map()
  let lastUpdate = localFiles ? -Infinity : 0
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
  settings = chatSettings(contextLimit, maxOutputTokens)
  customLimit = maxOutputTokens !== undefined
  send('ready', { cache: cache.snapshot(), chatSettings: settings })
}

function formatHistory(messages) {
  if (tokenizer.chat_template) return tokenizer.apply_chat_template(messages, { tokenize: false, add_generation_prompt: true })
  if (messages.length === 1) return messages[0].content
  const labels = { system: 'System', user: 'User', assistant: 'Assistant' }
  return messages.map(({ role, content }) => `${labels[role]}: ${content}`).join('\n') + '\nAssistant:'
}

function preparePrompt(prompt) {
  const messages = [...history, { role: 'user', content: prompt }]
  const inputLimit = contextLimit - settings.effectiveMaxOutputTokens
  const format = () => formatHistory([...preface, ...messages])
  const tokenize = (text) => tokenizer.encode(text, { add_special_tokens: !tokenizer.chat_template })
  let formatted = format()
  let inputTokens = tokenize(formatted)
  // Keep history when an explicit large budget can use the available context instead.
  const allowedInput = customLimit ? contextLimit - 1 : inputLimit
  while (messages.length > 1 && inputTokens.length > allowedInput) {
    messages.splice(0, 2)
    formatted = format()
    inputTokens = tokenize(formatted)
  }
  return { messages, formatted, inputTokens: inputTokens.length, allowedInput }
}

async function generate(prompt) {
  const { messages, formatted, inputTokens, allowedInput } = preparePrompt(prompt)
  if (inputTokens > allowedInput) throw new Error(`This message exceeds the ${allowedInput}-token input limit.`)
  const outputLimit = Math.min(settings.effectiveMaxOutputTokens, contextLimit - inputTokens)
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
  let finishReason
  try {
    const generated = output.dims.at(-1) - inputs.input_ids.dims.at(-1)
    const eos = model.generation_config?.eos_token_id ?? model.config?.eos_token_id
    const eosIds = Array.isArray(eos) ? eos : eos == null ? [] : [eos]
    const reachedEos = generated > 0 && eosIds.some((id) => Number(id) === Number(output.data.at(-1)))
    // A forced EOS on the final budget token should still be reported as a length stop.
    const forcedEos = model.generation_config?.forced_eos_token_id ?? model.config?.forced_eos_token_id
    finishReason = reachedEos && (generated < outputLimit || forcedEos == null)
      ? 'stop' : generated >= outputLimit ? 'length' : 'unknown'
  } finally {
    output.dispose()
  }
  if (text.trim()) history = [...messages, { role: 'assistant', content: text }]
  send('done', { finishReason, settings: { ...settings, effectiveMaxOutputTokens: outputLimit } })
}

self.addEventListener('message', async ({ data }) => {
  if (busy) return
  busy = true
  try {
    if (data.type === 'load') await load(data)
    if (data.type === 'generate' && model) await generate(data.prompt)
    if (data.type === 'budget') {
      const { inputTokens, allowedInput } = preparePrompt(data.prompt)
      send('budget', { budget: { contextLimit, historyTokens: null, inputTokens,
        availableReplyTokens: inputTokens > allowedInput ? 0 : Math.min(settings.effectiveMaxOutputTokens, contextLimit - inputTokens) } })
    }
    if (data.type === 'reset') {
      const initial = chatPreface(data)
      if (initial.length) {
        // Validate the template before changing the active conversation.
        formatHistory([...initial, { role: 'user', content: 'Hello' }])
      }
      preface = initial.filter((message) => message.role === 'system')
      history = initial.filter((message) => message.role !== 'system')
      send('reset')
    }
  } catch (error) {
    send(data.type === 'generate' ? 'generation-error' : 'error', workerError(error, data.type === 'load'))
  } finally {
    busy = false
  }
})
