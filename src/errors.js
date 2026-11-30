export class ModelError extends Error {
  constructor(code, message, { operation, repo, cause, details } = {}) {
    super(message, { cause })
    this.name = 'ModelError'
    this.code = code
    this.operation = operation
    this.repo = repo
    if (details) this.details = details
  }
}

export function assetError(kind, stage, message, { file, cause, retryable = false, httpStatus } = {}) {
  const error = new Error(message, { cause })
  error.details = { kind, stage, file, retryable, ...(httpStatus === undefined ? {} : { httpStatus }) }
  return error
}

export function workerError(error, loading = false) {
  const message = error?.message ?? String(error)
  const cause = error?.cause ?? error
  const details = error?.details ?? (loading ? {
    kind: error?.name === 'GPUOutOfMemoryError' ? 'gpu-allocation' : 'initialize',
    stage: 'initialize', retryable: false,
  } : undefined)
  return { message, details, cause: { name: cause?.name ?? 'Error', message: cause?.message ?? String(cause) } }
}

export function abortError(signal, operation, repo) {
  return new ModelError('ABORTED', 'The model operation was canceled.', { operation, repo, cause: signal.reason })
}

export function checkAbort(signal, operation, repo) {
  if (signal?.aborted) throw abortError(signal, operation, repo)
}
