import { writeFile } from 'node:fs/promises'
import { inspectHuggingFace, parseHubUrl } from '../src/hub-inspector.js'
import { registrationSize, validRepo } from '../src/model-registry.js'

const hub = 'https://huggingface.co'
const catalogSize = 100
const maxOnnxBytes = 4_000_000_000
const batchSize = 8
const featured = [
  'HuggingFaceTB/SmolLM2-135M-Instruct',
  'onnx-community/Qwen2.5-0.5B-Instruct',
  'litert-community/gemma-4-E2B-it-litert-lm',
  'litert-community/gemma-4-E4B-it-litert-lm',
  'litert-community/gemma-4-12B-it-litert-lm',
  'litert-community/Qwen2.5-Coder-1.5B-Instruct',
  'onnx-community/Janus-Pro-1B-ONNX',
  'schmuell/sd-turbo-ort-web',
  'onnx-community/laya-ONNX',
]

function inspect(repo) {
  return inspectHuggingFace(parseHubUrl(`${hub}/${repo}`), {
    findRelated: false,
    signal: AbortSignal.timeout(20_000),
  })
}

const catalog = await Promise.all(featured.map(async (repo) => {
  const report = await inspect(repo)
  const record = report.candidates[0]
  if (!record) throw new Error(`${repo}: ${report.issues.join(' ')}`)
  return record
}))
const seen = new Set(catalog.map((record) => record.repo.toLowerCase()))
const params = new URLSearchParams({
  pipeline_tag: 'text-generation', limit: '200', sort: 'downloads', direction: '-1',
})
params.append('filter', 'transformers.js')
params.append('filter', 'onnx')
let next = `${hub}/api/models?${params}`

while (next && catalog.length < catalogSize) {
  const response = await fetch(next, { signal: AbortSignal.timeout(20_000) })
  if (!response.ok) throw new Error(`Hugging Face discovery returned HTTP ${response.status}.`)
  const models = await response.json()
  const repos = models.filter(({ id, gated, private: isPrivate }) => (
    validRepo(id) && !gated && !isPrivate && !seen.has(id.toLowerCase())
  ))

  for (let start = 0; start < repos.length && catalog.length < catalogSize; start += batchSize) {
    const reports = await Promise.allSettled(repos.slice(start, start + batchSize).map(({ id }) => inspect(id)))
    for (const report of reports) {
      if (report.status === 'rejected') {
        console.warn(report.reason.message)
        continue
      }
      const record = report.value.candidates.find((candidate) => (
        candidate.adapter === 'onnx-chat' && registrationSize(candidate) <= maxOnnxBytes
      ))
      if (record && !seen.has(record.repo.toLowerCase()) && catalog.length < catalogSize) {
        catalog.push(record)
        seen.add(record.repo.toLowerCase())
      }
    }
  }
  console.log(`Checked ${catalog.length} of ${catalogSize} catalog entries.`)
  next = response.headers.get('link')?.match(/<([^>]+)>; rel="next"/)?.[1]
}

if (catalog.length !== catalogSize) throw new Error(`Found only ${catalog.length} of ${catalogSize} models.`)
await writeFile(new URL('../src/model-catalog.json', import.meta.url), `${JSON.stringify(catalog, null, 2)}\n`)
