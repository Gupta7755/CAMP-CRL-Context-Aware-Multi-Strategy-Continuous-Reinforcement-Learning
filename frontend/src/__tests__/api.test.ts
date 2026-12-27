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

describe('no backend behind the site', () => {
  const html = '<!doctype html><html></html>'
  it('reports a web page answer as an unreachable backend', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(html, { status: 200 })))
    const { api } = await import('../api')
    await expect(api.get('/api/scenarios')).rejects.toThrow(/Backend unreachable/)
  })
  it('still shows the Overview page', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(html, { status: 200 })))
    const { createElement } = await import('react')
    const { render, waitFor } = await import('@testing-library/react')
    const { MemoryRouter } = await import('react-router-dom')
    const { TelemetryContext } = await import('../telemetry')
    const Overview = (await import('../pages/Overview')).default
    const value = { connected: false, status: null, snapshot: null, history: [], lastMessageAt: null, stale: false, refresh: () => {} }
    const { container } = render(createElement(MemoryRouter, null, createElement(TelemetryContext.Provider, { value }, createElement(Overview))))
    await waitFor(() => expect(container.textContent).toMatch(/Backend unreachable/))
  })
})
