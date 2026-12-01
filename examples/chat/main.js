import { listModels, openModel } from '@p2arthur/webinference-sdk'
import { createTaskRunner, formatSize, reportLoad, setStatus } from '../shared.js'

const form = document.querySelector('form')
const status = document.querySelector('.status')
const run = createTaskRunner(form, status)
const modelPicker = document.querySelector('#model')
const promptInput = document.querySelector('#prompt')
const transcript = document.querySelector('.transcript')
const empty = document.querySelector('.empty')
const reset = document.querySelector('#reset')
const submit = form.querySelector('[type=submit]')
const choices = [
  ['HuggingFaceTB/SmolLM2-135M-Instruct', 'SmolLM2 135M Q4'],
  ['litert-community/gemma-4-E2B-it-litert-lm', 'Gemma 4 E2B'],
]
const models = new Map()
let session

function closeSession() {
  session?.dispose()
  session = undefined
}

function clearTranscript() {
  transcript.replaceChildren()
  empty.hidden = false
}

function appendMessage(label, content) {
  const row = document.createElement('li')
  const title = document.createElement('strong')
  const text = document.createElement('p')
  title.textContent = label
  text.textContent = content
  row.append(title, text)
  transcript.append(row)
  empty.hidden = true
  return text
}

async function loadChoices() {
  const catalog = await listModels({ task: 'chat' })
  for (const [repo, label] of choices) {
    const model = catalog.find((candidate) => candidate.repo === repo)
    if (!model) throw new Error(`${label} is missing from the SDK catalog.`)
    modelPicker.add(new Option(`${label} · ${formatSize(model.bytes)}`, model.id))
    models.set(model.id, model)
  }
  modelPicker.disabled = false
  reset.disabled = false
  submit.disabled = false
}

loadChoices().catch((error) => setStatus(status, error.message, true))

form.addEventListener('submit', (event) => {
  event.preventDefault()
  const prompt = promptInput.value.trim()
  if (!prompt || !models.has(modelPicker.value)) return
  void run(async (signal) => {
    let reply
    try {
      if (!session) {
        clearTranscript()
        setStatus(status, 'Opening model…')
        session = await openModel(models.get(modelPicker.value), {
          signal, onProgress: reportLoad(status),
        })
      }
      appendMessage('You', prompt)
      reply = appendMessage('Model', '')
      setStatus(status, 'Generating reply…')
      const response = await session.chat(prompt, {
        signal,
        onToken(chunk) { reply.textContent += chunk },
      })
      reply.textContent = response || 'The model returned an empty reply.'
      setStatus(status, 'Reply complete.')
    } catch (error) {
      if (reply && !reply.textContent) reply.textContent = signal.aborted ? 'Reply canceled.' : 'Reply unavailable.'
      if (error.recovery?.worker !== 'usable') closeSession()
      throw error
    }
  })
})

reset.addEventListener('click', () => {
  void run(async (signal) => {
    try {
      if (session) await session.reset({ signal })
    } catch (error) {
      closeSession()
      throw error
    }
    clearTranscript()
    setStatus(status, 'Conversation cleared.')
  })
})

modelPicker.addEventListener('change', () => {
  closeSession()
  clearTranscript()
  setStatus(status, '')
})
window.addEventListener('pagehide', closeSession)
