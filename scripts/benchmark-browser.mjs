import { execFileSync } from 'node:child_process'
import { createServer } from 'node:http'
import { mkdir, readFile, readdir, writeFile } from 'node:fs/promises'
import { cpus, release, totalmem } from 'node:os'
import { dirname, resolve } from 'node:path'
import { parseArgs } from 'node:util'
import { gzipSync } from 'node:zlib'
import { AutoTokenizer } from '@huggingface/transformers'
import { chromium } from 'playwright-core'
import { chatChecks, chatWorkloads, choices, imagePrompts, supportCases } from './benchmark-cases.mjs'
import { benchmarkModels, prepareFixture } from './benchmark-fixtures.mjs'

const { values } = parseArgs({ options: {
  output: { type: 'string', default: 'benchmark-results.json' },
  fixtures: { type: 'string', default: 'node_modules/.cache/webinference-bench' },
  tasks: { type: 'string', default: 'chat,classification,image' },
  loads: { type: 'string', default: '3' },
  'hub-loads': { type: 'string', default: '3' },
  headed: { type: 'boolean', default: false },
} })

const tasks = [...new Set(values.tasks.split(','))]
const loads = Number(values.loads)
const hubLoads = Number(values['hub-loads'])
if (tasks.some((task) => !Object.hasOwn(benchmarkModels, task)) || !Number.isInteger(loads) || loads < 1 ||
    !Number.isInteger(hubLoads) || hubLoads < 0) {
  throw new Error('Use --tasks chat,classification,image, a positive --loads, and a nonnegative --hub-loads.')
}

const html = Buffer.from('<!doctype html><html lang="en"><title>WebInference benchmark</title><input type="file" webkitdirectory><script type="module" src="/benchmark.js"></script>')
const browserScript = await readFile(new URL('benchmark-page.js', import.meta.url))
const dist = new URL('../dist/', import.meta.url)
const files = (await readdir(dist)).filter((name) => name.endsWith('.js'))
const assets = new Map(await Promise.all(files.map(async (name) => {
  const data = await readFile(new URL(name, dist))
  return [`/sdk/${name}`, { rawBytes: data.length, compressed: gzipSync(data, { level: 9 }) }]
})))
const packageSize = JSON.parse(execFileSync('npm', ['pack', '--dry-run', '--ignore-scripts', '--json'], { encoding: 'utf8' }))[0]

const server = createServer((request, response) => {
  const asset = assets.get(request.url)
  if (asset) {
    response.writeHead(200, { 'Content-Type': 'text/javascript', 'Content-Encoding': 'gzip', 'Content-Length': asset.compressed.length })
    response.end(asset.compressed)
  } else if (request.url === '/' || request.url === '/benchmark.js') {
    const type = request.url === '/' ? 'text/html' : 'text/javascript'
    response.writeHead(200, { 'Content-Type': `${type}; charset=utf-8` })
    response.end(request.url === '/' ? html : browserScript)
  } else {
    response.writeHead(404).end()
  }
})

function stats(samples) {
  const sorted = samples.filter(Number.isFinite).sort((a, b) => a - b)
  if (!sorted.length) return null
  const middle = Math.floor(sorted.length / 2)
  const median = sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2
  return {
    n: sorted.length, median, min: sorted[0], max: sorted.at(-1),
    ...(sorted.length >= 10 ? { p95: sorted[Math.ceil(sorted.length * 0.95) - 1] } : {}),
  }
}

function isHub(url) {
  const host = new URL(url).hostname
  return /(^|\.)(huggingface\.co|hf\.co)$/.test(host)
}

async function createPage(context) {
  const page = await context.newPage()
  await page.goto(`http://127.0.0.1:${server.address().port}/`)
  await page.waitForFunction(() => Boolean(window.benchmark))
  return page
}

async function runChat(page, folder) {
  const tokenizer = await AutoTokenizer.from_pretrained(folder, { local_files_only: true })
  const encode = (text) => tokenizer.encode(text, { add_special_tokens: false }).length
  const check = async (prompt) => page.evaluate((value) => window.benchmark.chat(value), prompt)
  const first = await check(chatChecks[0][1])
  const quality = []
  for (const [name, prompt, expected] of chatChecks) {
    const item = await check(prompt)
    quality.push({ name, prompt, pass: expected.test(item.text.trim().replace(/[.!]$/, '')), ...item })
  }
  const speed = []
  for (let i = 0; i < 12; i++) {
    const prompt = chatWorkloads[i % chatWorkloads.length]
    const item = await check(prompt)
    const visibleTokens = encode(item.text)
    const visibleAfterFirstText = visibleTokens - encode(item.firstText)
    const visibleTokensPerSecond = item.firstTextMs !== null && visibleAfterFirstText >= 16
      ? visibleAfterFirstText / ((item.durationMs - item.firstTextMs) / 1000)
      : null
    speed.push({ prompt, ...item, visibleTokens, visibleTokensPerSecond })
  }
  return {
    first, quality, speed,
    summary: {
      quality: { passed: quality.filter(({ pass }) => pass).length, total: quality.length },
      firstTextMs: stats(speed.map((item) => item.firstTextMs)),
      durationMs: stats(speed.map((item) => item.durationMs)),
      visibleTokensPerSecond: stats(speed.map((item) => item.visibleTokensPerSecond)),
    },
  }
}

async function runClassification(page) {
  const texts = supportCases.map(([text]) => text)
  const classify = (texts) => page.evaluate(({ texts, choices }) => window.benchmark.classify(texts, choices), { texts, choices })
  const { labels, ...qualityRun } = await classify(texts)
  const quality = supportCases.map(([text, expected], index) => ({ text, expected, actual: labels[index] }))
  const batch = Array.from({ length: 1024 }, (_, i) => texts[i % texts.length])
  const speed = []
  for (let i = 0; i < 3; i++) {
    const { labels, ...result } = await classify(batch)
    if (labels.length !== batch.length) throw new Error(`Expected ${batch.length} classifications, received ${labels.length}`)
    speed.push({ ...result, messages: labels.length, messagesPerSecond: labels.length / (result.durationMs / 1000) })
  }
  return {
    quality, qualityRun, speed,
    summary: {
      quality: { passed: quality.filter(({ expected, actual }) => expected === actual).length, total: quality.length },
      durationMs: stats(speed.map((item) => item.durationMs)),
      firstBatchMs: stats(speed.map((item) => item.firstBatchMs)),
      messagesPerSecond: stats(speed.map((item) => item.messagesPerSecond)),
    },
  }
}

async function runImages(page) {
  const samples = []
  for (const [i, prompt] of imagePrompts.entries()) {
    const result = await page.evaluate((input) => window.benchmark.image(input), { prompt, seed: 42 + i })
    samples.push({ prompt, ...result })
  }
  return {
    samples,
    summary: {
      firstRenderMs: samples[0].durationMs,
      durationMs: stats(samples.slice(1).map((item) => item.durationMs)),
      validPngs: samples.filter(({ width, height, png }) => png && width === 512 && height === 512).length,
    },
  }
}

async function perform(browser, task, folder) {
  const result = { registration: benchmarkModels[task], local: [], failures: [] }
  if (task === 'chat' && hubLoads) result.hub = { cold: [], warm: [] }
  for (let i = 0; i < loads; i++) {
    const context = await browser.newContext()
    const hubRequests = []
    context.on('request', (request) => { if (isHub(request.url())) hubRequests.push(new URL(request.url()).hostname) })
    await context.route((url) => isHub(url.href), (route) => route.abort())
    try {
      const page = await createPage(context)
      await page.locator('input').setInputFiles(folder)
      console.error(`${task}: opening from disk (${i + 1}/${loads})`)
      const metrics = await page.evaluate(() => window.benchmark.load())
      result.local.push({ ...metrics, hubRequests })
      if (!result.inference) {
        const run = { chat: runChat, classification: runClassification, image: runImages }[task]
        console.error(`${task}: timing inference`)
        result.inference = await run(page, folder)
      }
      if (hubRequests.length) throw new Error(`Local model made ${hubRequests.length} Hub requests`)
    } catch (error) {
      result.failures.push({ source: 'local', attempt: i + 1, error: error.message })
      console.error(error.message)
    } finally {
      await context.close()
    }
  }
  for (let i = 0; i < (result.hub ? hubLoads : 0); i++) {
    const context = await browser.newContext()
    let source = 'cold'
    try {
      const first = await createPage(context)
      console.error(`${task}: opening from Hub (${i + 1}/${hubLoads})`)
      const argument = result.registration
      result.hub.cold.push(await first.evaluate((reg) => window.benchmark.load(reg), argument))
      await first.evaluate(() => window.benchmark.dispose())
      await first.close()
      source = 'warm'
      const revisit = await createPage(context)
      result.hub.warm.push(await revisit.evaluate((reg) => window.benchmark.load(reg), argument))
    } catch (error) {
      result.failures.push({ source, attempt: i + 1, error: error.message })
      console.error(error.message)
    } finally {
      await context.close()
    }
  }
  result.startup = { localMs: stats(result.local.map((run) => run.durationMs)) }
  if (result.hub) {
    result.startup.coldHubMs = stats(result.hub.cold.map((run) => run.durationMs))
    result.startup.warmHubMs = stats(result.hub.warm.map((run) => run.durationMs))
  }
  return result
}

const output = resolve(values.output)
const result = {
  dateUtc: new Date().toISOString(),
  sdk: { package: packageSize.name, version: packageSize.version, tarballBytes: packageSize.size, unpackedBytes: packageSize.unpackedSize },
  bundle: Object.fromEntries([...assets].map(([path, { rawBytes, compressed }]) => [path, { rawBytes, gzipBytes: compressed.length }])),
  system: { cpu: cpus()[0].model, memoryBytes: totalmem(), os: process.platform, kernel: release(), headless: !values.headed },
  options: { tasks, localLoads: loads, chatHubLoads: hubLoads },
  workloads: {},
}

async function save() {
  await mkdir(dirname(output), { recursive: true })
  await writeFile(output, `${JSON.stringify(result, null, 2)}\n`)
}

await new Promise((done) => server.listen(0, '127.0.0.1', done))
let browser
try {
  browser = await chromium.launch({ channel: 'chrome', headless: !values.headed, args: ['--enable-unsafe-webgpu'] })
  result.system.chrome = browser.version()
  const probe = await browser.newContext()
  const page = await createPage(probe)
  result.system.device = await page.evaluate(() => window.benchmark.device())
  await probe.close()
  if (!result.system.device.webgpu) throw new Error('Chrome has no WebGPU adapter.')
  for (const task of tasks) {
    const folder = await prepareFixture(resolve(values.fixtures), task)
    result.workloads[task] = await perform(browser, task, folder)
    await save()
    const { startup, inference, failures } = result.workloads[task]
    console.log(JSON.stringify({ task, startup, inference: inference?.summary, failures }, null, 2))
    if (failures.length || !inference) process.exitCode = 1
  }
  console.log(`Results saved to ${output}`)
} finally {
  await browser?.close()
  server.close()
}
