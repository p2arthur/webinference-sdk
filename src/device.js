export async function getDeviceInfo() {
  const browser = globalThis.navigator
  const [gpu, storage] = await Promise.allSettled([
    browser?.gpu?.requestAdapter({ powerPreference: 'high-performance' }),
    browser?.storage?.estimate?.(),
  ])
  const adapter = gpu.status === 'fulfilled' ? gpu.value : null
  const estimate = storage.status === 'fulfilled' ? storage.value : null
  return {
    webgpu: Boolean(adapter),
    shaderFp16: adapter?.features.has('shader-f16') ?? false,
    subgroups: adapter?.features.has('subgroups') ?? false,
    maxBufferBytes: adapter?.limits.maxBufferSize ?? null,
    deviceMemoryGiB: browser?.deviceMemory ?? null,
    storageAvailableBytes: estimate?.quota === undefined ? null : Math.max(0, estimate.quota - (estimate.usage ?? 0)),
  }
}
