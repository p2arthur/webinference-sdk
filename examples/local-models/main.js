import { openModel, scanLocalModels } from '@p2arthur/webinference-sdk'
import { createTaskRunner, formatSize, reportLoad, setStatus } from '../shared.js'

const form = document.querySelector('form')
const status = document.querySelector('.status')
const run = createTaskRunner(form, status)
const folderInput = document.querySelector('#folder')
const checkpointInput = document.querySelector('#checkpoint')
const picker = document.querySelector('#models')
const submit = form.querySelector('[type=submit]')
const issues = document.querySelector('#issues')
const empty = document.querySelector('.empty')
const output = document.querySelector('#result')
const figure = document.querySelector('figure')
let models = []
let scan
let imageUrl

function clearOutput() {
  output.hidden = true
  output.textContent = ''
  figure.hidden = true
  empty.hidden = false
  if (imageUrl) {
    URL.revokeObjectURL(imageUrl)
    imageUrl = undefined
    figure.querySelector('img').removeAttribute('src')
  }
}

async function readSelection(event) {
  const input = event.currentTarget
  const files = Array.from(input.files)
  if (!files.length) return
  const other = input === folderInput ? checkpointInput : folderInput
  other.value = ''
  scan?.abort()
  const controller = new AbortController()
  scan = controller
  models = []
  submit.disabled = true
  picker.disabled = true
  picker.replaceChildren(new Option('Scanning selected files…', ''))
  issues.replaceChildren()
  clearOutput()
  setStatus(status, 'Scanning selected files…')
  try {
    const report = await scanLocalModels(files, { signal: controller.signal })
    if (controller.signal.aborted) return
    models = report.models
    picker.replaceChildren(...models.map((model, index) => (
      new Option(`${model.name} · ${model.task} · ${formatSize(model.bytes)}`, String(index))
    )))
    if (!models.length) picker.add(new Option('No compatible models found', ''))
    for (const issue of report.issues) {
      const item = document.createElement('li')
      item.textContent = issue
      issues.append(item)
    }
    picker.disabled = submit.disabled = models.length === 0
    setStatus(status, `Found ${models.length} compatible ${models.length === 1 ? 'model' : 'models'}.`)
  } catch (error) {
    if (controller.signal.aborted) return
    picker.replaceChildren(new Option('Select files to scan again', ''))
    setStatus(status, error.message, true)
  }
}

folderInput.addEventListener('change', readSelection)
checkpointInput.addEventListener('change', readSelection)

form.addEventListener('submit', (event) => {
  event.preventDefault()
  const model = models[Number(picker.value)]
  if (!model) return
  void run(async (signal) => {
    clearOutput()
    setStatus(status, 'Opening model from disk…')
    const session = await openModel(model, { signal, onProgress: reportLoad(status) })
    try {
      setStatus(status, 'Running sample…')
      empty.hidden = true
      if (session.task === 'chat') {
        output.hidden = false
        output.textContent = await session.chat('What color is the sky on a clear day?', {
          signal,
          onToken(chunk) { output.textContent += chunk },
        })
        if (!output.textContent) output.textContent = 'The model returned an empty reply.'
      } else if (session.task === 'classification') {
        const [route] = await session.classify(
          ['I was charged twice for the same renewal.'],
          ['Billing', 'Account access', 'Technical issue'],
          { question: 'Which team should handle this support message?', signal },
        )
        output.hidden = false
        output.textContent = `${route.label} · ${(route.scores[route.index] * 100).toFixed(1)}%`
      } else {
        const { blob, width, height } = await session.generateImage('A red lighthouse on a rocky Pacific cliff', { signal })
        const image = figure.querySelector('img')
        imageUrl = URL.createObjectURL(blob)
        image.src = imageUrl
        image.width = width
        image.height = height
        figure.hidden = false
      }
      setStatus(status, 'Sample complete.')
    } finally {
      session.dispose()
      if (output.hidden && figure.hidden) empty.hidden = false
    }
  })
})
window.addEventListener('pagehide', (event) => {
  scan?.abort()
  if (!event.persisted && imageUrl) URL.revokeObjectURL(imageUrl)
})
