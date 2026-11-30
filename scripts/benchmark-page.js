import { getDeviceInfo, openModel, scanLocalModels } from '/sdk/index.js'

let session

async function storageBytes() {
  return (await navigator.storage.estimate()).usage
}

async function timed(operation) {
  const start = performance.now()
  const result = await operation(start)
  return { durationMs: performance.now() - start, ...result }
}

window.benchmark = {
  device: getDeviceInfo,

  async load(registration) {
    const files = document.querySelector('input').files
    let scanMs = null
    if (files.length) {
      const scan = await timed(async () => scanLocalModels(files))
      if (scan.models.length !== 1) throw new Error(`Expected one local model. ${scan.issues.join(' ')}`)
      registration = scan.models[0]
      scanMs = scan.durationMs
    }

    const before = await storageBytes()
    const stages = new Set()
    const { durationMs } = await timed(async () => {
      session = await openModel(registration, {
        signal: AbortSignal.timeout(180_000),
        onProgress: ({ stage }) => stages.add(stage),
      })
    })
    return {
      durationMs, scanMs, stages: [...stages], weightBytes: session.model.bytes,
      siteStorageDeltaBytes: (await storageBytes()) - before,
    }
  },

  async chat(prompt) {
    await session.reset()
    return timed(async (start) => {
      let firstTextMs = null
      let firstText = ''
      const text = await session.chat(prompt, {
        signal: AbortSignal.timeout(120_000),
        onToken(fragment) {
          if (firstTextMs !== null) return
          firstText += fragment
          if (firstText.trim()) firstTextMs = performance.now() - start
        },
      })
      return { text, firstTextMs, firstText }
    })
  },

  async classify(texts, choices) {
    return timed(async (start) => {
      let firstBatchMs = null
      const results = await session.classify(texts, choices, {
        signal: AbortSignal.timeout(180_000),
        question: 'Which team should handle this support message?',
        onProgress() { firstBatchMs ??= performance.now() - start },
      })
      return { firstBatchMs, labels: results.map(({ label }) => label) }
    })
  },

  async image({ prompt, seed }) {
    const start = performance.now()
    const { blob, width, height } = await session.generateImage(prompt, {
      seed, signal: AbortSignal.timeout(180_000),
    })
    const durationMs = performance.now() - start
    const signature = new Uint8Array(await blob.slice(0, 8).arrayBuffer())
    const png = String(signature) === '137,80,78,71,13,10,26,10'
    return { durationMs, width, height, png, bytes: blob.size, seed }
  },

  dispose() {
    session?.dispose()
    session = undefined
  },
}
