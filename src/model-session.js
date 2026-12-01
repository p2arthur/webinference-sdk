import { ModelError } from './errors.js'

function requireText(text, field, operation, repo) {
  if (typeof text !== 'string' || !text.trim()) {
    throw new ModelError('INVALID_ARGUMENT', `${field} must be a non-empty string.`, { operation, repo })
  }
  return text.trim()
}

export function createModelSession(model, transport, { cache, chatSettings } = {}) {
  const { task, repo, adapter } = model
  const session = { task, model, cache, dispose: transport.dispose }

  if (task === 'chat') {
    return {
      ...session,
      chatSettings,
      async chat(prompt, { signal, onToken, onFinish } = {}) {
        const text = requireText(prompt, 'Prompt', 'chat', repo)
        let reply = ''
        return transport.run('chat', { type: 'generate', prompt: text }, signal, (data, resolve) => {
          if (data.type === 'delta') {
            reply += data.text
            onToken?.(data.text)
          }
          if (data.type === 'done') {
            onFinish?.({ finishReason: data.finishReason ?? 'unknown', ...chatSettings, ...data.settings })
            resolve(reply)
          }
        })
      },
      async budget(prompt, { signal } = {}) {
        const text = requireText(prompt, 'Prompt', 'budget', repo)
        return transport.run('budget', { type: 'budget', prompt: text }, signal, (data, resolve) => {
          if (data.type === 'budget') resolve(data.budget)
        })
      },
      async reset({ signal, instructions, history = [] } = {}) {
        const operation = 'reset'
        const system = instructions === undefined ? undefined : requireText(instructions, 'Instructions', operation, repo)
        if (!Array.isArray(history) || history.length % 2 !== 0) {
          throw new ModelError('INVALID_ARGUMENT', 'History must contain complete user and assistant turns.', { operation, repo })
        }
        const messages = Array.from(history, (message, index) => {
          const role = index % 2 ? 'assistant' : 'user'
          if (message?.role !== role) {
            throw new ModelError('INVALID_ARGUMENT', 'History must alternate user and assistant messages.', { operation, repo })
          }
          return { role, content: requireText(message.content, 'Message content', operation, repo) }
        })
        return transport.run(operation, { type: 'reset', instructions: system, history: messages }, signal, (data, resolve) => {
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
