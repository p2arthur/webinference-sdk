import { openModel } from '@p2arthur/webinference-sdk'
import { createTaskRunner, reportLoad, selectModel, setStatus } from '../shared.js'

const form = document.querySelector('form')
const status = document.querySelector('.status')
const run = createTaskRunner(form, status)
const output = document.querySelector('table')
const tbody = output.querySelector('tbody')
const empty = document.querySelector('.empty')
const choices = [
  { label: 'Billing', description: 'Charges, invoices, payments, or refunds.' },
  { label: 'Account access', description: 'Sign-in, password resets, or locked accounts.' },
  { label: 'Technical issue', description: 'A product feature crashes or behaves incorrectly.' },
]

function renderRoutes(messages, routes) {
  const rows = document.createDocumentFragment()
  routes.forEach((route, index) => {
    const row = document.createElement('tr')
    row.insertCell().textContent = messages[index]
    row.insertCell().textContent = route.truncated ? `${route.label} · Input shortened` : route.label
    row.insertCell().textContent = `${(route.scores[route.index] * 100).toFixed(1)}%`
    rows.append(row)
  })
  tbody.replaceChildren(rows)
  empty.hidden = true
  output.hidden = false
}

form.addEventListener('submit', (event) => {
  event.preventDefault()
  const messages = document.querySelector('#messages').value.split(/\r?\n/).map((line) => line.trim()).filter(Boolean)
  const files = document.querySelector('#folder').files
  if (!messages.length) {
    setStatus(status, 'Enter at least one message.', true)
    return
  }

  void run(async (signal) => {
    setStatus(status, 'Opening Laya…')
    const model = await selectModel({ files, task: 'classification', adapter: 'laya-choice', repo: 'onnx-community/laya-ONNX', signal })
    const session = await openModel(model, { signal, onProgress: reportLoad(status) })
    output.hidden = true
    empty.hidden = true
    try {
      const routes = await session.classify(messages, choices, {
        question: 'Which team should handle this support message?',
        signal,
        onProgress({ completed, total }) {
          setStatus(status, `Routed ${completed} of ${total} messages.`)
        },
      })
      renderRoutes(messages, routes)
    } finally {
      session.dispose()
      if (output.hidden) empty.hidden = false
    }
  })
})
