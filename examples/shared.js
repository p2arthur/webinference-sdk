import { listModels, scanLocalModels } from '@p2arthur/webinference-sdk'

export function formatSize(bytes) {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(2)} GB` : `${(bytes / 1e6).toFixed(1)} MB`
}

export async function selectModel({ files, task, adapter, repo, signal }) {
  if (files.length) {
    const { models, issues } = await scanLocalModels(files, { task, signal })
    const model = models.find((candidate) => candidate.adapter === adapter)
    if (!model) throw new Error(issues.join(' ') || `Select a folder containing a compatible ${adapter} export.`)
    return model
  }
  const catalog = await listModels({ task, search: repo })
  const model = catalog.find((candidate) => candidate.repo === repo && candidate.adapter === adapter)
  if (!model) throw new Error(`${repo} is missing from the SDK catalog.`)
  return model
}

export function reportLoad(status) {
  return ({ stage, loadedBytes, totalBytes }) => {
    if (stage === 'read' || stage === 'download') {
      const percent = totalBytes ? ` ${Math.round(loadedBytes / totalBytes * 100)}%` : ''
      status.textContent = `${stage === 'read' ? 'Reading model files' : 'Downloading model files'}${percent}`
    } else {
      status.textContent = stage === 'ready' ? 'Model ready.' : 'Initializing the model…'
    }
  }
}

export function setStatus(status, message, error = false) {
  status.textContent = message
  status.classList.toggle('error', error)
}

export function createTaskRunner(form, status) {
  const cancel = form.querySelector('[data-cancel]')
  const controls = [...form.querySelectorAll('input, select, textarea, button')].filter((control) => control !== cancel)
  let active

  cancel.addEventListener('click', () => active?.abort())
  window.addEventListener('pagehide', () => active?.abort())

  return async (operation) => {
    if (active) return
    const controller = new AbortController()
    active = controller
    const disabled = controls.map((control) => control.disabled)
    controls.forEach((control) => { control.disabled = true })
    cancel.disabled = false
    setStatus(status, '')
    try {
      await operation(controller.signal)
    } catch (error) {
      const aborted = controller.signal.aborted
      setStatus(status, aborted ? 'Canceled.' : error.message, !aborted)
    } finally {
      controls.forEach((control, index) => { control.disabled = disabled[index] })
      cancel.disabled = true
      active = undefined
    }
  }
}
