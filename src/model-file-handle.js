import { scanLocalModels } from './local-models.js'

async function handleStore(mode, operation) {
  const db = await new Promise((resolve, reject) => {
    const open = indexedDB.open('webinference-local-file-handles', 1)
    open.onupgradeneeded = () => open.result.createObjectStore('handles')
    open.onsuccess = () => resolve(open.result)
    open.onerror = () => reject(open.error)
  })
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction('handles', mode)
      const request = operation(tx.objectStore('handles'))
      tx.oncomplete = () => resolve(request.result)
      tx.onabort = () => reject(tx.error ?? new Error('Model handle transaction failed.'))
    })
  } finally { db.close() }
}

export async function rememberModelFile(handle, key = 'default') {
  if (handle?.kind !== 'file' || typeof handle.getFile !== 'function') throw new TypeError('Select a model file handle.')
  await handleStore('readwrite', store => store.put(handle, key))
}

export async function forgetModelFile(key = 'default') {
  await handleStore('readwrite', store => store.delete(key))
}

export async function reconnectModelFile(key = 'default') {
  try {
    const handle = await handleStore('readonly', store => store.get(key))
    if (!handle) return { state: 'select-again' }
    const permission = await handle.queryPermission({ mode: 'read' })
    if (permission === 'prompt') return { state: 'needs-permission', handle }
    if (permission !== 'granted') return { state: 'select-again' }
    const { models } = await scanLocalModels([await handle.getFile()], { task: 'chat' })
    if (models.length === 1) return { state: 'ready', model: models[0], handle }
  } catch { /* The browser may have evicted the grant or the file may have moved. */ }
  return { state: 'select-again' }
}
