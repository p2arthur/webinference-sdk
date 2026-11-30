import { ModelError, checkAbort } from './errors.js'
import { inspectHuggingFace, parseHubUrl } from './hub-inspector.js'
import { adapters, onnxChatVariant, registrationId, registrationName, registrationSize } from './model-registry.js'

export const HUGGING_FACE_BROWSE_URL = 'https://huggingface.co/models?library=transformers.js&pipeline_tag=text-generation&other=onnx&num_parameters=min:0,max:3B&sort=downloads'

export function describeModel({ version, adapter, repo, revision, files }, local) {
  const registration = { adapter, repo, revision, files: files.map(({ path, size, sha256 }) => (
    Object.freeze({ path, size, ...(sha256 ? { sha256 } : {}) })
  )) }
  const variant = adapter === 'onnx-chat' ? onnxChatVariant(files[0].path).dtype : undefined
  const task = adapters[adapter].task
  const identity = local ? {
    ...local,
    source: 'local',
    name: variant ? `${local.name} · ${variant.toUpperCase()}` : local.name,
  } : { repo, revision, id: registrationId(registration), name: registrationName(registration) }
  return Object.freeze({
    version,
    adapter,
    ...identity,
    files: Object.freeze(registration.files),
    bytes: registrationSize(registration),
    task,
    variant,
    requiresFp16: variant === 'q4f16' || variant === 'fp16' || task !== 'chat',
  })
}

export async function listModels({ task, search, maxDownloadBytes = Infinity } = {}) {
  const { default: catalog } = await import('./model-catalog.json', { with: { type: 'json' } })
  const query = search?.toLowerCase().trim()
  return catalog
    .filter((record) => (
      (!task || adapters[record.adapter].task === task) &&
      (!query || record.repo.toLowerCase().includes(query)) &&
      registrationSize(record) <= maxDownloadBytes
    ))
    .map((record) => describeModel(record))
}

function describeReport(report) {
  return {
    repo: report.repo,
    revision: report.revision,
    status: report.candidates.length ? 'ready' : report.verdict === 'Access required' ? 'access-required' : 'unsupported',
    models: report.candidates.map((record) => describeModel(record)),
    issues: report.issues.slice(),
    alternatives: (report.alternatives ?? []).map(describeReport),
  }
}

export async function inspectModel(url, { signal, findRelated = true } = {}) {
  const operation = 'inspectModel'
  checkAbort(signal, operation)
  let target
  try {
    target = typeof url === 'string' ? parseHubUrl(url) : undefined
    if (!target) throw new Error('Use a public Hugging Face model URL.')
  } catch (cause) {
    throw new ModelError('INVALID_MODEL', cause.message, { operation, cause })
  }

  try {
    return describeReport(await inspectHuggingFace(target, { signal, findRelated }))
  } catch (cause) {
    checkAbort(signal, operation, target.repo)
    const detail = cause instanceof TypeError ? 'Check your internet connection and retry.' : cause.message
    throw new ModelError('HUB_REQUEST_FAILED', `Could not inspect ${target.repo}. ${detail}`, { operation, repo: target.repo, cause })
  }
}
