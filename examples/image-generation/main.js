import { openModel } from '@p2arthur/webinference-sdk'
import { createTaskRunner, reportLoad, selectModel, setStatus } from '../shared.js'

const form = document.querySelector('form')
const status = document.querySelector('.status')
const run = createTaskRunner(form, status)
const figure = document.querySelector('figure')
const image = figure.querySelector('img')
const download = figure.querySelector('a')
const empty = document.querySelector('.empty')
let imageUrl

form.addEventListener('submit', (event) => {
  event.preventDefault()
  const prompt = document.querySelector('#prompt').value.trim()
  const seed = document.querySelector('#seed').valueAsNumber
  const files = document.querySelector('#folder').files
  if (!prompt) return

  void run(async (signal) => {
    setStatus(status, 'Opening SD-Turbo…')
    const model = await selectModel({ files, task: 'image', adapter: 'sd-turbo', repo: 'schmuell/sd-turbo-ort-web', signal })
    const session = await openModel(model, { signal, onProgress: reportLoad(status) })
    try {
      const result = await session.generateImage(prompt, {
        seed, signal,
        onProgress({ fraction, label }) {
          setStatus(status, `${label} · ${Math.round(fraction * 100)}%`)
        },
      })
      if (imageUrl) URL.revokeObjectURL(imageUrl)
      imageUrl = URL.createObjectURL(result.blob)
      image.src = imageUrl
      image.width = result.width
      image.height = result.height
      image.alt = `Generated image for the prompt "${prompt}"`
      download.href = imageUrl
      download.download = `sd-turbo-${result.seed}.png`
      empty.hidden = true
      figure.hidden = false
      setStatus(status, `${result.width} × ${result.height} PNG · Seed ${result.seed}`)
    } finally {
      session.dispose()
    }
  })
})
window.addEventListener('pagehide', (event) => {
  if (!event.persisted && imageUrl) URL.revokeObjectURL(imageUrl)
})
