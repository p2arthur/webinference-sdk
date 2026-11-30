const hub = 'https://huggingface.co'
const repoPattern = /^[\w.-]+\/[\w.-]+$/
const commitPattern = /^[a-f0-9]{40}$/
const shaPattern = /^[a-f0-9]{64}$/
const entryPath = /^(?!.*(?:^|\/)\.{1,2}(?:\/|$))[\w.@-]+(?:\/[\w.@-]+)*$/

export const adapters = {
  'litert-chat': { task: 'chat' },
  'onnx-chat': { task: 'chat' },
  'laya-choice': { task: 'classification' },
  'janus-image': { task: 'image' },
  'sd-turbo': { task: 'image' },
}

export const layaFiles = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'onnx/model_fp16.onnx', 'onnx/model_fp16.onnx_data']
export const janusFiles = [
  'config.json', 'tokenizer.json', 'tokenizer_config.json', 'processor_config.json', 'preprocessor_config.json',
  'onnx/prepare_inputs_embeds_q4.onnx', 'onnx/language_model_q4f16.onnx', 'onnx/lm_head_fp16.onnx',
  'onnx/gen_head_fp16.onnx', 'onnx/gen_img_embeds_fp16.onnx', 'onnx/image_decode.onnx',
]
export const turboRepo = 'schmuell/sd-turbo-ort-web'
export const turboFiles = ['text_encoder/model.onnx', 'unet/model.onnx', 'vae_decoder/model.onnx']
export const turboTokenizerFiles = ['tokenizer/tokenizer.json', 'tokenizer/tokenizer_config.json']
export const localRepo = 'local/model'

export const onnxChatFiles = ['config.json', 'tokenizer.json', 'tokenizer_config.json']
const causalModelTypes = new Set([
  'bloom', 'falcon', 'gemma', 'gemma2', 'gemma3_text', 'gpt2', 'gpt_bigcode', 'gpt_neox', 'gptj',
  'granite', 'llama', 'mistral', 'olmo', 'olmo2', 'opt', 'phi', 'phi3', 'qwen2', 'qwen3',
  'smollm3', 'stablelm', 'starcoder2',
])

export function onnxChatConfigSupported(config) {
  return causalModelTypes.has(config?.model_type) &&
    !config.is_encoder_decoder &&
    (!Array.isArray(config.architectures) || config.architectures.some((name) => /(?:CausalLM|LMHeadModel)$/.test(name)))
}

export function onnxChatVariant(path) {
  const match = /^onnx\/(model|decoder_model_merged)(?:_(q4f16|q4|quantized|fp16))?\.onnx$/.exec(path)
  if (!match) return undefined
  return { modelFile: match[1], dtype: match[2] === 'quantized' ? 'q8' : match[2] ?? 'fp32' }
}

export function onnxChatExternalFiles(path, files) {
  const prefix = `${path}_data`
  const data = files.filter((file) => file === prefix ||
    (file.startsWith(`${prefix}_`) && /^[1-9]\d*$/.test(file.slice(prefix.length + 1))))
  if (!data.length) return []
  const expected = data.map((_, index) => index === 0 ? prefix : `${prefix}_${index}`)
  return expected.every((file) => data.includes(file)) ? expected : undefined
}

export function expectedOnnxExternalFiles(config, path) {
  const settings = config['transformers.js_config']?.use_external_data_format
  const setting = typeof settings === 'object' && settings
    ? settings[path.split('/').at(-1)] ?? settings[onnxChatVariant(path).modelFile]
    : settings
  return setting === true ? 1 : Number(setting) || 0
}

export function validRepo(repo) {
  return typeof repo === 'string' && repoPattern.test(repo) && repo.split('/').every((part) => entryPath.test(part))
}

export function validAssetPath(path) {
  return typeof path === 'string' && entryPath.test(path)
}

export function hubAsset(repo, revision, path) {
  return `${hub}/${repo}/resolve/${revision}/${path.split('/').map(encodeURIComponent).join('/')}`
}

export function isRegistration(record) {
  const local = record?.source === 'local'
  if (!record || record.version !== 1 || !Object.hasOwn(adapters, record.adapter) ||
      (local ? record.repo !== localRepo || record.revision !== undefined :
        !validRepo(record.repo) || typeof record.revision !== 'string' || !commitPattern.test(record.revision)) ||
      !Array.isArray(record.files) || record.files.length === 0 || record.files.length > 24) return false
  if (!record.files.every((file) => (
    file && validAssetPath(file.path) && Number.isSafeInteger(file.size) && file.size > 0 &&
    (file.sha256 === undefined || (typeof file.sha256 === 'string' && shaPattern.test(file.sha256)))
  ))) return false
  const paths = new Set(record.files.map(({ path }) => path))
  if (paths.size !== record.files.length) return false
  switch (record.adapter) {
    case 'litert-chat':
      return record.files.length === 1 && /\.litertlm$/i.test(record.files[0].path) && (local || shaPattern.test(record.files[0].sha256))
    case 'onnx-chat': {
      const graph = record.files[0].path
      return Boolean(onnxChatVariant(graph) && onnxChatFiles.every((path) => paths.has(path)) &&
        onnxChatExternalFiles(graph, [...paths]))
    }
    case 'laya-choice':
      return layaFiles.every((path) => paths.has(path))
    case 'janus-image':
      return janusFiles.every((path) => paths.has(path))
    case 'sd-turbo':
      return turboFiles.every((path) => paths.has(path)) &&
        (local ? turboTokenizerFiles.every((path) => paths.has(path)) : record.repo.toLowerCase() === turboRepo)
  }
}

export function registrationId(record) {
  const artifact = ['litert-chat', 'onnx-chat'].includes(record.adapter) ? `/${record.files[0].path}` : ''
  return `hub:${record.adapter}:${record.repo}@${record.revision}${artifact}`
}

export function registrationName(record) {
  if (record.adapter === 'onnx-chat') return `${record.repo.split('/').at(-1)} · ${onnxChatVariant(record.files[0].path)?.dtype.toUpperCase()}`
  return record.adapter === 'litert-chat'
    ? record.files[0].path.split('/').at(-1).replace(/\.litertlm$/i, '')
    : record.repo
}

export function registrationSize(record) {
  return record.files.reduce((size, file) => size + file.size, 0)
}

export function layaConfigSupported(config) {
  const laya = config?.laya
  return Boolean(laya && config.model_type === 'modernbert' && laya.split_words === false &&
    laya.qtypes?.choice === 0 && Number.isInteger(laya.max_len) && laya.max_len >= 128 &&
    Number.isInteger(laya.max_option_tokens) && laya.max_option_tokens > 0 &&
    Number.isFinite(laya.temperature_by_options?.['choice:3-5']) && laya.temperature_by_options['choice:3-5'] > 0)
}

export function janusConfigSupported(config) {
  return config?.model_type === 'multi_modality' && Array.isArray(config.architectures) && config.architectures.includes('MultiModalityCausalLM')
}
