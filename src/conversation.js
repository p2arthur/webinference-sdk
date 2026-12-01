import { checkAbort } from './errors.js'

const queues = new WeakMap()

/** App-owned sessions can host independent, serialized conversations. */
export function createConversation(session, { instructions } = {}) {
  const history = []
  return {
    chat(prompt, options = {}) {
      const run = (queues.get(session) ?? Promise.resolve()).then(async () => {
        checkAbort(options.signal, 'chat')
        await session.reset({ instructions, history, signal: options.signal })
        const answer = await session.chat(prompt, options)
        if (answer.trim()) history.push({ role: 'user', content: prompt }, { role: 'assistant', content: answer })
        return answer
      })
      queues.set(session, run.catch(() => {}))
      return run
    },
    getHistory() { return history.map(message => ({ ...message })) },
  }
}
