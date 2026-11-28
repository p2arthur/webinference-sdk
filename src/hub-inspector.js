import {
  hubAsset, isRegistration, janusConfigSupported, janusFiles, layaConfigSupported, layaFiles,
  onnxChatConfigSupported, onnxChatExternalFiles, onnxChatFiles, onnxChatVariant,
  turboFiles, turboRepo, validAssetPath, validRepo,
} from './model-registry.js'

export function parseHubUrl(input) {
  let url
  try {
    url = new URL(input.trim())
  } catch {
    throw new Error('Paste a Hugging Face model URL, such as https://huggingface.co/owner/model.')
  }
  if (url.origin !== 'https://huggingface.co' || url.username || url.password) {
    throw new Error('Use a public model URL on huggingface.co.')
  }
  const parts = url.pathname.replace(/^\/|\/$/g, '').split('/').map(decodeURIComponent)
  const repo = parts.slice(0, 2).join('/')
  if (!validRepo(repo) || ['datasets', 'spaces', 'collections', 'api'].includes(parts[0])) {
    throw new Error('This link needs to point to a Hugging Face model repository or model file.')
  }
  if (parts.length === 2) return { repo }

  const [, , view, revision, ...segments] = parts
  if (!['tree', 'blob', 'resolve'].includes(view) || !revision || revision.length > 200 || /[?#\\]/.test(revision)) {
    throw new Error('Use a repository, revision, or model file link from Hugging Face.')
  }
  const path = segments.join('/')
  if ((path && !validAssetPath(path)) || (view !== 'tree' && !path)) throw new Error('This model file link is incomplete.')
  return view === 'tree' ? { repo, revision, folder: path } : { repo, revision, path }
}

function publicRequest(url, signal) {
  return fetch(url, { signal, credentials: 'omit', headers: { Accept: 'application/json' } })
}

async function inspectTarget(target, signal) {
  const base = `https://huggingface.co/api/models/${target.repo}`
  const url = target.revision ? `${base}/revision/${encodeURIComponent(target.revision)}` : base
  const response = await publicRequest(`${url}?blobs=true`, signal)
  if ([401, 403, 404].includes(response.status)) {
    throw new Error('Hugging Face could not open this public repository or revision. Check the link and its access settings.')
  }
  if (response.status === 429) throw new Error('Hugging Face rate-limited the request. Try again in a moment.')
  if (!response.ok) throw new Error(`Hugging Face returned HTTP ${response.status}. Try again.`)
  const meta = await response.json()
  const repo = validRepo(meta.id) ? meta.id : target.repo
  const revision = meta.sha
  if (!/^[a-f0-9]{40}$/.test(revision)) throw new Error('The Hub did not return a commit for this model.')
  const tags = Array.isArray(meta.tags) ? meta.tags : []
  const upstream = tags.find((tag) => typeof tag === 'string' && tag.startsWith('base_model:quantized:'))?.slice('base_model:quantized:'.length)
  const result = { repo, revision, task: meta.pipeline_tag, files: 0, candidates: [], issues: [], upstream }
  if (meta.gated || meta.private) {
    result.verdict = 'Access required'
    result.canFindRelated = true
    result.issues.push('This repository requires Hugging Face access. Use a public browser export. This demo imports without account credentials.')
    return result
  }

  const files = new Map((meta.siblings ?? []).map((file) => [file.rfilename, file]))
  result.files = files.size
  if (target.path && !files.has(target.path)) {
    result.verdict = 'File missing'
    result.issues.push(`This revision does not contain ${target.path}. Check the file path or use the repository URL.`)
    return result
  }

  function candidate(adapter, paths) {
    const record = {
      version: 1, adapter, repo, revision, files: paths.map((path) => {
        const file = files.get(path)
        return { path, size: file?.size, ...(file?.lfs?.sha256 ? { sha256: file.lfs.sha256 } : {}) }
      }),
    }
    if (isRegistration(record)) result.candidates.push(record)
    else result.issues.push(`Hugging Face did not provide the required size or checksum metadata for ${paths[0]}.`)
  }

  function findMissing(required) {
    const missing = required.filter((path) => !files.has(path))
    if (missing.length) result.verdict = 'Files missing'
    return missing
  }

  const paths = [...files.keys()]
  const selected = (path) => (!target.path || path === target.path) && (!target.folder || path.startsWith(`${target.folder}/`))
  const scope = paths.filter(selected)
  if (target.folder && !scope.length) {
    result.issues.push('This folder has no files at the selected revision. Try the repository URL.')
    return result
  }
  const chatFiles = paths.filter((path) => /-(web|gpu)\.litertlm$/i.test(path))
  if (chatFiles.length === 0 && scope.some((path) => /\.litertlm$/i.test(path))) {
    let browserBuild = tags.includes('webgpu') || tags.includes('browser')
    if (!browserBuild && repo.startsWith('litert-community/')) {
      const collection = await publicRequest('https://huggingface.co/api/collections/litert-community/web-llm-models', signal)
      if (collection.ok) {
        const manifest = await collection.json()
        browserBuild = manifest.items?.some((item) => item.repoType === 'model' && item.id === repo)
      }
    }
    if (browserBuild) {
      chatFiles.push(...scope.filter((path) => /\.litertlm$/i.test(path) && !/(?:^|[-_])npu(?:[-_.]|$)/i.test(path))
        .sort((a, b) => files.get(a).size - files.get(b).size))
    }
  }
  for (const path of chatFiles.filter(selected)
    .sort((a, b) => Number(!/-web\.litertlm$/i.test(a)) - Number(!/-web\.litertlm$/i.test(b)))) {
    candidate('litert-chat', [path])
  }

  // Check the small config file only when the repository looks like a known ONNX family.
  const dtypeRank = ['q4', 'q4f16', 'q8', 'fp16', 'fp32']
  const chatGraphs = paths.filter((path) => onnxChatVariant(path) &&
    (selected(path) || target.path?.startsWith(`${path}_data`)))
    .sort((a, b) => dtypeRank.indexOf(onnxChatVariant(a).dtype) - dtypeRank.indexOf(onnxChatVariant(b).dtype))
  const looksLaya = /laya/i.test(repo) || tags.includes('laya') ||
    files.has('onnx/model_fp16.onnx_data')
  const looksJanus = /janus/i.test(repo) || tags.includes('multi_modality') ||
    files.has('onnx/prepare_inputs_embeds_q4.onnx')
  const includesPipeline = !target.path || target.path.endsWith('.onnx') || target.path.endsWith('.onnx_data')
  const pipelineSelected = (required) => !target.folder || required.some(selected)
  if (includesPipeline && !files.has('config.json') && (looksLaya || looksJanus || chatGraphs.length)) {
    result.issues.push('The ONNX adapter needs a root config.json describing the model architecture.')
  }
  if (includesPipeline && (looksLaya || looksJanus || chatGraphs.length) && files.has('config.json')) {
    const size = files.get('config.json').size
    if (!Number.isSafeInteger(size) || size > 256_000) {
      result.issues.push('The Hub config is missing size metadata or exceeds the inspection limit.')
    } else {
      const configResponse = await publicRequest(hubAsset(repo, revision, 'config.json'), signal)
      const config = configResponse.ok ? await configResponse.json().catch(() => null) : null
      if (layaConfigSupported(config)) {
        const missing = findMissing(layaFiles)
        if (missing.length) result.issues.push(`The Laya adapter needs these files: ${missing.join(', ')}.`)
        else if ((!target.path || layaFiles.includes(target.path)) && pipelineSelected(layaFiles)) candidate('laya-choice', layaFiles)
      } else if (janusConfigSupported(config)) {
        const missing = findMissing(janusFiles)
        if (missing.length) result.issues.push(`The Janus adapter needs these files: ${missing.join(', ')}.`)
        else if ((!target.path || janusFiles.includes(target.path)) && pipelineSelected(janusFiles)) candidate('janus-image', janusFiles)
      } else if (chatGraphs.length && onnxChatConfigSupported(config)) {
        const missing = findMissing(onnxChatFiles)
        if (missing.length) result.issues.push(`The ONNX chat adapter needs these files: ${missing.join(', ')}.`)
        else for (const graph of chatGraphs) {
          const external = onnxChatExternalFiles(graph, paths)
          if (!external) {
            result.verdict = 'Files missing'
            result.issues.push(`The external weight files for ${graph} are incomplete.`)
            continue
          }
          const settings = config['transformers.js_config']?.use_external_data_format
          const file = graph.split('/').at(-1)
          const setting = typeof settings === 'object' && settings
            ? settings[file] ?? settings[onnxChatVariant(graph).modelFile]
            : settings
          const expected = setting === true ? 1 : Number(setting) || 0
          if (external.length < expected) {
            result.verdict = 'Files missing'
            result.issues.push(`${graph} expects ${expected} external weight files. The repository lists ${external.length}.`)
            continue
          }
          const optional = ['generation_config.json', 'chat_template.jinja'].filter((path) => files.has(path))
          candidate('onnx-chat', [graph, ...onnxChatFiles, ...external, ...optional])
        }
      } else if (looksLaya && (/laya/i.test(repo) || tags.includes('laya'))) {
        result.issues.push('The Laya adapter needs the English ModernBERT choice configuration and the matching FP16 ONNX export.')
      } else if (looksJanus) {
        result.issues.push('The Janus adapter needs a MultiModalityCausalLM configuration and its matching ONNX pipeline.')
      }
    }
  }
  if (includesPipeline && repo.toLowerCase() === turboRepo && (!target.path || turboFiles.includes(target.path)) && pipelineSelected(turboFiles)) {
    const missing = findMissing(turboFiles)
    if (missing.length) result.issues.push(`The SD-Turbo adapter needs these files: ${missing.join(', ')}.`)
    else candidate('sd-turbo', turboFiles)
  }

  if (!result.candidates.length && !result.issues.length) {
    if (scope.some((path) => /\.litertlm$/i.test(path))) {
      result.issues.push('A LiteRT-LM file was found. Link to a browser export, or tag the repository webgpu if its checkpoint was built for the browser.')
    } else if (scope.some((path) => /\.onnx$/i.test(path))) {
      result.issues.push('ONNX files were found, but the architecture or graph layout does not match a supported adapter.')
    } else if (scope.some((path) => /\.(safetensors|gguf|bin)$/i.test(path))) {
      const formats = ['SafeTensors', 'GGUF', 'BIN'].filter((format) => scope.some((path) => path.toLowerCase().endsWith(`.${format.toLowerCase()}`)))
      result.issues.push(`Found ${formats.join(' and ')} weights. This runtime needs a browser-compatible ONNX or LiteRT-LM export.`)
    } else {
      result.issues.push('No supported model files were found at this link. Try the model repository URL or a browser export.')
    }
  }
  result.canFindRelated = scope.some((path) => /\.(onnx|litertlm|safetensors|gguf|bin)$/i.test(path))
  return result
}

async function relatedExports(result, target, signal) {
  // A raw artifact link can have a runnable export elsewhere in the same repo.
  const sameRepo = target.path || target.folder ? await inspectTarget({ repo: target.repo, revision: target.revision }, signal) : null
  if (sameRepo?.candidates.length) return [sameRepo]

  const base = validRepo(result.upstream) ? result.upstream : result.repo
  const lists = await Promise.allSettled(['transformers.js', 'litert-lm'].map(async (library) => {
    const params = new URLSearchParams({ limit: '4', sort: 'downloads', direction: '-1' })
    params.append('filter', `base_model:quantized:${base}`)
    params.append('filter', library)
    const response = await publicRequest(`https://huggingface.co/api/models?${params}`, signal)
    if (!response.ok) return []
    const models = await response.json()
    return Array.isArray(models) ? models.filter((model) => validRepo(model.id) && !model.gated && !model.private &&
      model.id.toLowerCase() !== result.repo.toLowerCase() && model.tags?.includes(`base_model:quantized:${base}`)) : []
  }))
  const repos = [...new Set(lists.flatMap((list) => list.status === 'fulfilled' ? list.value.map((model) => model.id) : []))]
  const reports = await Promise.allSettled(repos.map((repo) => inspectTarget({ repo }, signal)))
  return reports.flatMap((entry) => entry.status === 'fulfilled' && entry.value.candidates.length ? [entry.value] : []).slice(0, 3)
}

export async function inspectHuggingFace(target, { signal, findRelated = true } = {}) {
  const result = await inspectTarget(target, signal)
  if (findRelated && !result.candidates.length && result.canFindRelated) {
    result.alternatives = await relatedExports(result, target, signal).catch((error) => {
      if (signal?.aborted) throw error
      return []
    })
  }
  return result
}
