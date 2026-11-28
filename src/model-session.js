import { ModelError } from './errors.js'

function requireText(text, field, operation, repo) {
  if (typeof text !== 'string' || !text.trim()) {
    throw new ModelError('INVALID_ARGUMENT', `${field} must be a non-empty string.`, { operation, repo })
  }
  return text.trim()
}

export function createModelSession(model, transport) {
  const { task, repo, adapter } = model
  const session = { task, model, dispose: transport.dispose }

  if (task === 'chat') {
    return {
      ...session,
      async chat(prompt, { signal, onToken } = {}) {
        const text = requireText(prompt, 'Prompt', 'chat', repo)
        let reply = ''
        return transport.run('chat', { type: 'generate', prompt: text }, signal, (data, resolve) => {
          if (data.type === 'delta') {
            reply += data.text
            onToken?.(data.text)
          }
          if (data.type === 'done') resolve(reply)
        })
      },
      reset({ signal } = {}) {
        return transport.run('reset', { type: 'reset' }, signal, (data, resolve) => {
          if (data.type === 'reset') resolve()
        })
      },
    }
  }

  if (task === 'image') {
    return {
      ...session,
      async generateImage(prompt, { signal, seed, onProgress } = {}) {
        const text = requireText(prompt, 'Prompt', 'generateImage', repo)
        if (seed !== undefined && (adapter !== 'sd-turbo' || !Number.isInteger(seed) || seed < 0 || seed > 0xffff_ffff)) {
          throw new ModelError('INVALID_ARGUMENT', 'SD-Turbo accepts integer seeds from 0 to 4294967295. Janus chooses its own seed.', { operation: 'generateImage', repo })
        }
        const usedSeed = adapter === 'sd-turbo' ? seed ?? crypto.getRandomValues(new Uint32Array(1))[0] : undefined
        return transport.run('generateImage', { type: 'generate', prompt: text, seed: usedSeed }, signal, (data, resolve) => {
          if (data.type === 'generate-progress') onProgress?.({ fraction: data.fraction, label: data.label })
          if (data.type === 'result') {
            const { blob, width, height } = data
            resolve({ blob, width, height, ...(usedSeed === undefined ? {} : { seed: usedSeed }) })
          }
        })
      },
    }
  }

  return {
    ...session,
    async classify(texts, choices, { signal, question = 'Which category best matches this text?', onProgress } = {}) {
      const operation = 'classify'
      const messages = Array.isArray(texts) && Array.from(texts)
      if (!messages || !messages.every((text) => typeof text === 'string' && text.trim())) {
        throw new ModelError('INVALID_ARGUMENT', 'Texts must be an array of non-empty strings.', { operation, repo })
      }
      if (!Array.isArray(choices) || choices.length < 3 || choices.length > 5) {
        throw new ModelError('INVALID_ARGUMENT', 'Provide three to five classification choices.', { operation, repo })
      }
      const options = Array.from(choices, (choice) => {
        if (typeof choice === 'string') return { label: requireText(choice, 'Choice', operation, repo) }
        const label = requireText(choice?.label, 'Choice label', operation, repo)
        const description = choice.description === undefined ? undefined : requireText(choice.description, 'Choice description', operation, repo)
        return { label, description }
      })
      const labels = options.map(({ label }) => label)
      if (new Set(labels).size !== labels.length) {
        throw new ModelError('INVALID_ARGUMENT', 'Give each classification choice a distinct label.', { operation, repo })
      }
      const taskQuestion = requireText(question, 'Question', operation, repo)
      const results = []
      const choiceTexts = options.map(({ label, description }) => description ? `${label}: ${description}` : label)
      const request = { type: 'run', messages, choices: choiceTexts, question: taskQuestion }
      return transport.run(operation, request, signal, (data, resolve) => {
        if (data.type === 'batch') {
          for (const record of data.records) {
            results.push({ index: record.route, label: labels[record.route], scores: record.probabilities, truncated: record.truncated })
          }
          onProgress?.({ completed: results.length, total: messages.length })
        }
        if (data.type === 'done') resolve(results)
      })
    },
  }
}
