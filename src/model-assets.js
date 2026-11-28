// Cache pinned public assets before materializing their bytes for ONNX Runtime.
export async function cachedModelAsset({ cacheName, url, size, name, onProgress }) {
  const cache = await caches.open(cacheName)
  let cached = await cache.match(url)
  if (!cached) {
    const download = await fetch(url, { credentials: 'omit' })
    if (!download.ok || !download.body) throw new Error(`Couldn't download ${name} (HTTP ${download.status}).`)
    let loaded = 0
    let lastUpdate = 0
    const tracked = download.body.pipeThrough(new TransformStream({
      transform(chunk, controller) {
        loaded += chunk.byteLength
        const now = performance.now()
        if (now - lastUpdate >= 150) {
          onProgress(loaded)
          lastUpdate = now
        }
        controller.enqueue(chunk)
      },
      flush() {
        if (loaded !== size) throw new Error(`The download for ${name} was incomplete.`)
      },
    }))
    await cache.put(url, new Response(tracked))
    cached = await cache.match(url)
    if (!cached) throw new Error('The downloaded weights could not be read from browser storage.')
  }
  const bytes = new Uint8Array(await cached.arrayBuffer())
  if (bytes.byteLength !== size) {
    await cache.delete(url)
    throw new Error(`The cached file for ${name} is incomplete. Try loading again.`)
  }
  onProgress(size)
  return bytes
}
