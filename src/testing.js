import { createModelSession } from './model-session.js'
import { createWorkerTransport } from './worker-transport.js'
import { checkAbort } from './errors.js'

/** Script the adapter behind the real chat session and transport. */
export function createTestChatAdapter({ load, turns = [] } = {}) {
  let opens = 0
  const scripts = [...turns]
  return {
    get openCount() { return opens },
    async openModel(model, { signal, onProgress } = {}) {
      opens++
      checkAbort(signal, 'openModel', model.repo)
      await load?.({ signal, onProgress })
      checkAbort(signal, 'openModel', model.repo)
      const worker = new EventTarget()
      let active
      const reply = data => worker.dispatchEvent(new MessageEvent('message', { data }))
      worker.terminate = () => { active?.abort() }
      worker.postMessage = message => {
        if (message.type === 'cancel') { active?.abort(); queueMicrotask(() => reply({ type: 'canceled' })); return }
        if (message.type === 'reset') { queueMicrotask(() => reply({ type: 'reset' })); return }
        if (message.type === 'budget') { queueMicrotask(() => reply({ type: 'budget', budget: { contextLimit: 1024, historyTokens: null, inputTokens: null, availableReplyTokens: null } })); return }
        const controller = new AbortController()
        active = controller
        const emit = data => { if (!controller.signal.aborted) reply(data) }
        Promise.resolve().then(async () => {
          const script = scripts.shift()
          if (!script) throw new Error('No scripted reply remains.')
          await script({ prompt: message.prompt, signal: controller.signal, token: text => emit({ type: 'delta', text }),
            loseDevice: () => { emit({ type: 'error', fatal: true, message: 'The test GPU device was lost.' }) } })
          emit({ type: 'done', finishReason: 'stop' })
        }).catch(e => emit({ type: 'generation-error', message: e.message }))
      }
      return createModelSession(model, createWorkerTransport(worker, model.repo, model.adapter), {
        cache: { policy: 'prefer', status: 'memory', hits: 0, writes: 0, bypassed: 0 },
        chatSettings: { requestedMaxOutputTokens: 256, effectiveMaxOutputTokens: 256 },
      })
    },
  }
}
