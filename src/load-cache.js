import { assetError } from './errors.js'

export function createLoadCache(policy, local = false) {
  let hits = 0
  let writes = 0
  let bypassed = 0
  let failure
  const stores = new Map()

  function unavailable(stage, file, cause) {
    const quota = cause?.name === 'QuotaExceededError'
    const message = quota ? 'Browser model storage is full.' : 'Browser model storage is unavailable.'
    const error = assetError(quota ? 'quota' : 'cache', stage,
      `${message} Try loading from a local folder or reopening with cache: 'memory-only'.`,
      { file, cause })
    failure ??= error
    if (policy === 'require') throw error
  }

  function store(name) {
    if (!stores.has(name)) {
      stores.set(name, Promise.resolve().then(() => globalThis.caches.open(name)))
    }
    return stores.get(name)
  }

  function assertAvailable() {
    // Some runtime cache hooks catch their own errors. Enforce require before continuing the load.
    if (policy === 'require' && failure) throw failure
  }

  return {
    policy,
    unavailable,
    hit() { hits++ },
    stored() { writes++ },
    skip() { bypassed++ },
    assertAvailable,
    async match(name, url, file) {
      if (policy === 'memory-only') return undefined
      try {
        return await (await store(name)).match(url)
      } catch (cause) {
        unavailable('cache-read', file, cause)
      }
    },
    async put(name, url, response, file) {
      if (policy === 'memory-only') {
        bypassed++
        return
      }
      try {
        await (await store(name)).put(url, response)
        writes++
      } catch (cause) {
        unavailable('cache-write', file, cause)
        bypassed++
      }
    },
    snapshot() {
      assertAvailable()
      return {
        policy, hits, writes, bypassed,
        status: local ? 'local' : (hits + writes ? (bypassed ? 'mixed' : 'cached') : 'memory'),
        ...(failure ? { warning: { ...failure.details, message: failure.message } } : {}),
      }
    },
  }
}
