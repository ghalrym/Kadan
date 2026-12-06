import { lazy, StrictMode, Suspense, useLayoutEffect, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router'
import { settingsAddress } from './server/movedToSettings'
import { watchAppearance } from './kadan/appearance'
import '@fontsource-variable/inter'
import '@fontsource-variable/jetbrains-mono'

/** Kadan is the home page; the older management pages live under /server and reuse
 * Kadan's design system. Pages that moved into Settings redirect there. Each section
 * loads on first visit.
 */
const Kadan = lazy(() => import('./kadan'))
const Server = lazy(() => import('./server'))

type Section = 'kadan' | 'server'
const titles: Record<Section, string> = { kadan: 'Kadan', server: 'Kadan' }

function Page({ section, children }: { section: Section; children: ReactNode }) {
  useLayoutEffect(() => {
    // Kadan's stylesheet is scoped to html[data-app="kadan"]; the /server pages share it.
    const root = document.documentElement
    root.dataset.app = 'kadan'
    document.title = titles[section]
  }, [section])
  // Theme, text size and motion come from Settings › Appearance on this device.
  useLayoutEffect(() => watchAppearance(), [])
  return <Suspense fallback={null}>{children}</Suspense>
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <BrowserRouter>
      <Routes>
        <Route path="/server/*" element={<Page section="server"><Server /></Page>} />
        {/* The old Hikari and Tsuchi pages became AI models in Settings and the agent pages. */}
        <Route path="/hikari/*" element={<Navigate to={settingsAddress('ai-models')} replace />} />
        <Route path="/tsuchi/*" element={<Navigate to="/server/agent" replace />} />
        <Route path="*" element={<Page section="kadan"><Kadan /></Page>} />
      </Routes>
    </BrowserRouter>
  </StrictMode>,
)
