import { HUGGING_FACE_BROWSE_URL, inspectModel } from '@p2arthur/webinference-sdk'
import { createTaskRunner, formatSize, setStatus } from '../shared.js'

const form = document.querySelector('form')
const status = document.querySelector('.status')
const run = createTaskRunner(form, status)
const output = document.querySelector('#report')
const empty = document.querySelector('.empty')
document.querySelector('#browse').href = HUGGING_FACE_BROWSE_URL

function renderReport(report) {
  const repo = document.createElement('p')
  repo.textContent = report.revision ? `${report.repo} @ ${report.revision.slice(0, 12)}` : report.repo

  const items = [
    ...report.models.map((model) => `${model.name} · ${model.task} · ${model.adapter} · ${formatSize(model.bytes)}`),
    ...report.issues,
  ]
  const list = document.createElement('ul')
  for (const message of items) {
    const row = document.createElement('li')
    row.textContent = message
    list.append(row)
  }
  output.replaceChildren(repo, list)

  if (report.alternatives.length) {
    const heading = document.createElement('h3')
    heading.textContent = 'Related exports'
    const alternatives = document.createElement('ul')
    for (const related of report.alternatives) {
      const row = document.createElement('li')
      const url = document.createElement('a')
      url.href = `https://huggingface.co/${related.repo}`
      url.textContent = related.repo
      row.append(url, ` · ${related.models.length} compatible exports`)
      alternatives.append(row)
    }
    output.append(heading, alternatives)
  }
  output.hidden = false
  empty.hidden = true
}

form.addEventListener('submit', (event) => {
  event.preventDefault()
  const url = document.querySelector('#url').value.trim()
  void run(async (signal) => {
    setStatus(status, 'Reading repository metadata…')
    output.hidden = true
    empty.hidden = false
    const report = await inspectModel(url, { signal })
    renderReport(report)
    const states = {
      ready: 'Compatible export found.',
      'access-required': 'Access required.',
      unsupported: 'No compatible export found.',
    }
    setStatus(status, states[report.status])
  })
})
