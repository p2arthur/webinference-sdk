import { ModelError, abortError } from './errors.js'

export function createWorkerTransport(worker, repo, adapter) {
  let pending
  let closed

  function close(error) {
    if (closed) return
    closed = error
    worker.terminate()
    if (pending) {
      error.recovery = { worker: 'closed', conversation: 'lost', outputEmitted: pending.outputEmitted }
      pending.reject(error)
    }
  }

  function failWorker(message, cause) {
    close(new ModelError('WORKER_FAILED', message, { operation: pending?.operation, repo, cause }))
  }

  worker.addEventListener('error', (event) => {
    event.preventDefault()
    failWorker(event.message || 'The browser could not run the model worker. Check worker CSP permissions.', event.error)
  })
  worker.addEventListener('messageerror', () => failWorker('The model worker sent an unreadable response.'))
  worker.addEventListener('message', ({ data }) => {
    const request = pending
    if (data.type === 'error' && !request) {
      failWorker(data.message)
      return
    }
    if (!request) return
    if (request.cancelError && !data.fatal) {
      if (data.type === 'canceled') {
        request.cancelError.recovery = { worker: 'usable', conversation: 'reset', outputEmitted: request.outputEmitted }
        request.reject(request.cancelError)
      }
      return
    }
    if (data.type === 'error' || data.type === 'generation-error') {
      const code = request.operation === 'openModel' ? 'LOAD_FAILED' : 'INFERENCE_FAILED'
      const error = new ModelError(code, data.message, {
        operation: request.operation, repo, details: data.details, cause: data.cause,
      })
      if (request.operation === 'openModel' || data.fatal) close(error)
      else {
        error.recovery = { worker: 'unknown', conversation: 'unknown', outputEmitted: request.outputEmitted }
        request.reject(error)
      }
      return
    }
    try {
      if (data.type === 'delta' && data.text) request.outputEmitted = true
      request.receive(data, request.resolve)
    } catch (cause) {
      close(new ModelError('CALLBACK_FAILED', 'A model callback threw an error.', { operation: request.operation, repo, cause }))
    }
  })

  return {
    run(operation, message, signal, receive) {
      if (closed) {
        const error = new ModelError('DISPOSED', 'This model is closed. Call openModel again.', { operation, repo, cause: closed })
        error.recovery = { worker: 'closed', conversation: 'lost', outputEmitted: false }
        return Promise.reject(error)
      }
      if (signal?.aborted) return Promise.reject(abortError(signal, operation, repo))
      if (pending) return Promise.reject(new ModelError('BUSY', 'Wait for the current model operation to finish.', { operation, repo }))

      return new Promise((resolve, reject) => {
        let timer
        const abort = () => {
          const error = abortError(signal, operation, repo)
          if (operation !== 'chat' || adapter !== 'litert-chat') return close(error)
          request.cancelError = error
          try {
            timer = setTimeout(() => close(error), 30000)
            worker.postMessage({ type: 'cancel' })
          } catch { close(error) }
        }
        function settle(callback, value) {
          if (pending !== request) return
          clearTimeout(timer)
          signal?.removeEventListener('abort', abort)
          pending = undefined
          callback(value)
        }
        const request = {
          operation, receive, outputEmitted: false,
          resolve: (value) => settle(resolve, value),
          reject: (error) => settle(reject, error),
        }
        pending = request
        try {
          signal?.addEventListener('abort', abort, { once: true })
          worker.postMessage(message)
        } catch (cause) {
          close(new ModelError('WORKER_FAILED', 'Could not send a request to the model worker.', { operation, repo, cause }))
        }
      })
    },
    dispose() {
      close(new ModelError('DISPOSED', 'The model was disposed.', { operation: pending?.operation, repo }))
    },
  }
}
