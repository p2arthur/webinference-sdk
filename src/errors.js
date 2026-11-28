export class ModelError extends Error {
  constructor(code, message, { operation, repo, cause } = {}) {
    super(message, { cause })
    this.name = 'ModelError'
    this.code = code
    this.operation = operation
    this.repo = repo
  }
}

export function abortError(signal, operation, repo) {
  return new ModelError('ABORTED', 'The model operation was canceled.', { operation, repo, cause: signal.reason })
}

export function checkAbort(signal, operation, repo) {
  if (signal?.aborted) throw abortError(signal, operation, repo)
}
