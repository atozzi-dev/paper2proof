import { useEffect } from 'react'
import { AboutPage } from './pages/About'
import { GalleryPage } from './pages/Gallery'
import { HomePage } from './pages/Home'
import { PrivacyPage } from './pages/Privacy'
import { RunPage } from './pages/Run'
import { href, useRoute, type Route } from './router'

const TITLES: Record<Route['page'], string> = {
  home: 'Paper2Proof',
  run: 'Run · Paper2Proof',
  gallery: 'Gallery · Paper2Proof',
  about: 'About · Paper2Proof',
  privacy: 'Privacy · Paper2Proof',
  not_found: 'Not found · Paper2Proof',
}

/** Brackets around a check mark: a claim, checked. */
function Logo() {
  return (
    <svg className="logo" width="34" height="34" viewBox="0 0 30 30" fill="none" aria-hidden="true">
      <path className="logo-brackets" d="M9 4H5v22h4M21 4h4v22h-4" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
      <path className="logo-check" d="M10 15.5l3.5 3.5L20.5 11" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

const REPOSITORY = 'https://github.com/atozzi-dev/paper2proof'

/** The GitHub mark, inline: no request to a third party until the link is followed. */
function GitHubMark() {
  return (
    <svg width="24" height="24" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
      <path d="M8 0c4.42 0 8 3.58 8 8a8.013 8.013 0 0 1-5.45 7.59c-.4.08-.55-.17-.55-.38 0-.27.01-1.13.01-2.2 0-.75-.25-1.23-.54-1.48 1.78-.2 3.65-.88 3.65-3.95 0-.88-.31-1.59-.82-2.15.08-.2.36-1.02-.08-2.12 0 0-.67-.22-2.2.82-.64-.18-1.32-.27-2-.27-.68 0-1.36.09-2 .27-1.53-1.03-2.2-.82-2.2-.82-.44 1.1-.16 1.92-.08 2.12-.51.56-.82 1.28-.82 2.15 0 3.06 1.86 3.75 3.64 3.95-.23.2-.44.55-.51 1.07-.46.21-1.61.55-2.33-.66-.15-.24-.6-.83-1.23-.82-.67.01-.27.38.01.53.34.19.73.9.82 1.13.16.45.68 1.31 2.69.94 0 .67.01 1.3.01 1.49 0 .21-.15.45-.55.38A7.995 7.995 0 0 1 0 8c0-4.42 3.58-8 8-8Z" />
    </svg>
  )
}

function App() {
  const route = useRoute()

  useEffect(() => {
    document.title = TITLES[route.page]
    window.scrollTo?.(0, 0)
  }, [route])

  const current = (page: Route['page']) => (route.page === page || (page === 'gallery' && route.page === 'run') ? 'page' : undefined)

  return (
    <>
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header className="site-header">
        <div className="container site-header-inner">
          <a className="brand" href={href.home} aria-label="Paper2Proof home">
            <Logo />
            <span className="brand-text">
              <span className="brand-name">Paper2Proof</span>
              <span className="brand-tagline">Reproducibility reports for ML papers</span>
            </span>
          </a>
          <nav aria-label="Main" className="site-nav">
            <a href={href.gallery} aria-current={current('gallery')}>
              Gallery
            </a>
            <a href={href.about} aria-current={current('about')}>
              About
            </a>
            <a
              className="site-nav-icon"
              href={REPOSITORY}
              target="_blank"
              rel="noreferrer"
              aria-label="Paper2Proof on GitHub (new tab)"
              title="Source code on GitHub"
            >
              <GitHubMark />
            </a>
          </nav>
        </div>
      </header>
      <main id="main" className="container site-main" tabIndex={-1}>
        {route.page === 'home' && <HomePage />}
        {route.page === 'run' && <RunPage id={route.id} replay={route.replay} />}
        {route.page === 'gallery' && <GalleryPage />}
        {route.page === 'about' && <AboutPage />}
        {route.page === 'privacy' && <PrivacyPage />}
        {route.page === 'not_found' && (
          <section>
            <h1>Page not found</h1>
            <p>
              <a href={href.home}>Go to the start page</a>
            </p>
          </section>
        )}
      </main>
      <footer className="site-footer">
        <div className="container site-footer-inner">
          <p>Runs on Nebius Token Factory and AI Cloud with NVIDIA Nemotron models · Apache-2.0</p>
          <p>
            &ldquo;Not reproduced&rdquo; always means not reproduced under our conditions, listed next to every
            verdict.
          </p>
          <p>
            <a href={href.privacy}>Privacy</a>
          </p>
        </div>
      </footer>
    </>
  )
}

export default App
