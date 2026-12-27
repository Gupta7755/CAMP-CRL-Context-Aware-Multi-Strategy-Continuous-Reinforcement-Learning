import { afterEach, describe, expect, it, vi } from 'vitest'

afterEach(() => { vi.unstubAllEnvs(); vi.unstubAllGlobals(); vi.resetModules() })

describe('backend address', () => {
  it('uses the same host by default', async () => {
    vi.stubEnv('VITE_API_BASE', '')
    const { apiUrl, wsUrl } = await import('../api')
    expect(apiUrl('/health')).toBe('/health')
    expect(wsUrl('/ws/telemetry')).toBe(`ws://${location.host}/ws/telemetry`)
  })
  it('uses VITE_API_BASE for REST and WebSocket', async () => {
    vi.stubEnv('VITE_API_BASE', 'https://api.example.com/')
    const fetchMock = vi.fn(async (_url: string) => new Response('{}'))
    vi.stubGlobal('fetch', fetchMock)
    const { api, wsUrl } = await import('../api')
    await api.get('/health')
    expect(fetchMock.mock.calls[0][0]).toBe('https://api.example.com/health')
    expect(wsUrl('/ws/telemetry')).toBe('wss://api.example.com/ws/telemetry')
  })
})
