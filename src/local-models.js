import { checkAbort, ModelError } from './errors.js'
import { describeModel } from './model-discovery.js'
import {
  expectedOnnxExternalFiles, isRegistration, janusConfigSupported, janusFiles, layaConfigSupported,
  layaFiles, localRepo, onnxChatConfigSupported, onnxChatExternalFiles, onnxChatFiles, onnxChatVariant,
  turboFiles, turboTokenizerFiles,
} from './model-registry.js'

const operation = 'scanLocalModels'
const sources = new WeakMap()
const assetName = /(?:\.(?:json|jinja|litertlm|onnx|gguf|safetensors|bin)|\.onnx_data(?:_\d+)?|^sha256-[a-f0-9]{64})$/i
const componentPath = /(?:^|\/)((?:onnx|text_encoder|unet|vae_decoder|tokenizer)\/[^/]+)$/
const optionalFiles = ['generation_config.json', 'chat_template.jinja']

export function localModelSource(model) {
  return sources.get(model)
}

async function* directoryFiles(root, signal, issues) {
  const pending = [{ directory: root, prefix: root.name }]
  while (pending.length) {
    const { directory, prefix } = pending.pop()
    for await (const entry of directory.values()) {
      checkAbort(signal, operation)
      const path = `${prefix}/${entry.name}`
      if (entry.kind === 'directory') pending.push({ directory: entry, prefix: path })
      else if (assetName.test(entry.name)) {
        const file = await entry.getFile().catch(() => {
          issues.push(`Could not read ${path}.`)
        })
        if (file) yield [path, file]
      }
    }
  }
}

function* selectedFiles(files) {
  for (const file of files) {
    if (!(file instanceof Blob) || typeof file.name !== 'string') {
      throw new ModelError('INVALID_ARGUMENT', 'Pass a folder handle or an iterable of selected File objects.', { operation })
    }
    if (assetName.test(file.name)) yield [file.webkitRelativePath || file.name, file]
  }
}

export async function scanLocalModels(input, { signal, task } = {}) {
  checkAbort(signal, operation)
  const directory = input?.kind === 'directory' && typeof input.values === 'function'
  if (!directory && typeof input?.[Symbol.iterator] !== 'function') {
    throw new ModelError('INVALID_ARGUMENT', 'Pass a folder handle or an iterable of selected File objects.', { operation })
  }

  const groups = new Map()
  const models = []
  const issues = []
  const unsupported = new Set()

  function add(adapter, folder, entries, paths, name) {
    const files = new Map(paths.map((path) => [path, entries.get(path)]))
    const registration = {
      version: 1, source: 'local', adapter, repo: localRepo,
      files: [...files].map(([path, file]) => ({ path, size: file?.size })),
    }
    if (!isRegistration(registration)) {
      issues.push(`${folder || name || 'Selected files'} contains an empty or invalid ${adapter} model file.`)
      return
    }
    const model = describeModel(registration, {
      id: `local:${adapter}:${folder}/${name ?? paths[0]}`,
      name: name ?? (folder.split('/').at(-1) || adapter),
      folder,
    })
    if (task && model.task !== task) return
    sources.set(model, { registration, files })
    models.push(model)
  }

  function complete(folder, entries, required) {
    const missing = required.filter((path) => !entries.has(path))
    if (missing.length) issues.push(`${folder || 'Selected files'} is missing ${missing.join(', ')}.`)
    return !missing.length
  }

  try {
    const selected = directory ? directoryFiles(input, signal, issues) : selectedFiles(input)
    for await (const [path, file] of selected) {
      checkAbort(signal, operation)
      const name = file.name
      if (/\.litertlm$/i.test(name)) {
        if (task && task !== 'chat') continue
        const header = await file.slice(0, 8).text().catch(() => '')
        checkAbort(signal, operation)
        if (header !== 'LITERTLM' || /(?:^|[-_])npu(?:[-_.]|$)/i.test(name)) {
          issues.push(`${path} does not look like a WebGPU-compatible LiteRT-LM checkpoint.`)
        } else {
          const folder = path.slice(0, path.length - name.length).replace(/\/$/, '')
          add('litert-chat', folder, new Map([['model.litertlm', file]]), ['model.litertlm'], name)
        }
        continue
      }
      const raw = /\.(gguf|safetensors|bin)$/i.exec(name)?.[1]?.toLowerCase()
      if (raw || /^sha256-[a-f0-9]{64}$/i.test(name)) {
        unsupported.add(raw ?? 'Ollama-style blobs')
        continue
      }
      const relative = componentPath.exec(path)?.[1] ?? name
      const folder = path.slice(0, path.length - relative.length).replace(/\/$/, '')
      if (!groups.has(folder)) groups.set(folder, new Map())
      groups.get(folder).set(relative, file)
    }

    for (const [folder, entries] of groups) {
      checkAbort(signal, operation)
      const turbo = turboFiles.some((path) => entries.has(path))
      if (turbo && (!task || task === 'image')) {
        const required = [...turboFiles, ...turboTokenizerFiles]
        if (complete(folder, entries, required)) add('sd-turbo', folder, entries, required)
      }
      const paths = [...entries.keys()]
      if (!paths.some((path) => /^onnx\/.*\.onnx$/.test(path))) {
        if (paths.some((path) => path.endsWith('.onnx')) && !turbo) {
          issues.push(`${folder || 'Selected files'} has ONNX weights in an unsupported layout. Keep the export’s config, tokenizer, and graph folders together.`)
        }
        continue
      }

      const configFile = entries.get('config.json')
      if (!configFile || configFile.size > 256_000) {
        issues.push(`${folder || 'Selected files'} needs a readable config.json alongside its onnx folder.`)
        continue
      }
      const config = await configFile.text().then(JSON.parse).catch(() => null)
      checkAbort(signal, operation)
      const optional = optionalFiles.filter((path) => entries.has(path))
      if (layaConfigSupported(config)) {
        if ((!task || task === 'classification') && complete(folder, entries, layaFiles)) {
          add('laya-choice', folder, entries, layaFiles)
        }
      } else if (janusConfigSupported(config)) {
        if ((!task || task === 'image') && complete(folder, entries, janusFiles)) {
          add('janus-image', folder, entries, [...janusFiles, ...optional])
        }
      } else if (onnxChatConfigSupported(config) && paths.some(onnxChatVariant)) {
        if ((task && task !== 'chat') || !complete(folder, entries, onnxChatFiles)) continue
        for (const graph of paths.filter(onnxChatVariant)) {
          const external = onnxChatExternalFiles(graph, paths)
          if (!external || external.length < expectedOnnxExternalFiles(config, graph)) {
            issues.push(`${folder}/${graph} is missing external ONNX weights.`)
          } else {
            add('onnx-chat', folder, entries, [graph, ...onnxChatFiles, ...external, ...optional])
          }
        }
      } else {
        issues.push(`${folder || 'Selected files'} does not match a supported ONNX adapter.`)
      }
    }
  } catch (cause) {
    checkAbort(signal, operation)
    if (cause instanceof ModelError) throw cause
    throw new ModelError('LOCAL_READ_FAILED', 'Could not read the selected files. Check folder permissions and select the folder again.', { operation, cause })
  }

  if (unsupported.size) {
    issues.push(`Found ${[...unsupported].join(', ')} files. Choose an ONNX or LiteRT-LM browser export.`)
  }
  if (!models.length && !issues.length) {
    issues.push(`The selection contains no supported ${task ? `${task} ` : ''}model exports.`)
  }
  return { models, issues }
}
