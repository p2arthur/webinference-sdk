import { hubAsset } from './model-registry.js'

export const onnxCache = 'browser-model-sdk-weights-v1'
export const transformersCache = 'transformers-cache'

export const turboTokenizer = {
  repo: 'Xenova/clip-vit-base-patch32',
  revision: '6b7c523703ae26e39be4b03774966f8571c7f523',
  files: [{ path: 'tokenizer.json', size: 2224119 }, { path: 'tokenizer_config.json', size: 775 }],
}

export function liteCacheName(sha256) {
  return `browser-model-sdk-${sha256}.litertlm`
}

export function modelAssetEntries(model) {
  if (model.source === 'local') return model.files
  const entries = model.files.map((file) => {
    const store = model.adapter === 'litert-chat' ? 'opfs' :
      model.adapter === 'sd-turbo' || (model.adapter === 'laya-choice' && file.path.startsWith('onnx/'))
        ? onnxCache : transformersCache
    return { ...file, store, url: hubAsset(model.repo, model.revision, file.path) }
  })
  if (model.adapter === 'sd-turbo') {
    for (const file of turboTokenizer.files) {
      entries.push({
        ...file, path: `tokenizer/${file.path}`, store: transformersCache,
        url: hubAsset(turboTokenizer.repo, turboTokenizer.revision, file.path),
      })
    }
  }
  return entries
}
