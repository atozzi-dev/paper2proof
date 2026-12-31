import { render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import App from '../src/App'

afterEach(() => {
  window.localStorage.clear()
  vi.restoreAllMocks()
})

describe('App', () => {
  it('names the product in the header and asks the question on the start page', () => {
    window.location.hash = '#/'
    render(<App />)
    expect(screen.getByRole('link', { name: 'Paper2Proof home' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Do the numbers in this paper hold up?')
  })

  it('shows the masthead: name, tagline and the two sections', () => {
    window.location.hash = '#/gallery'
    render(<App />)
    expect(screen.getByRole('link', { name: 'Paper2Proof home' })).toHaveTextContent(
      'Reproducibility reports for ML papers',
    )
    const nav = screen.getByRole('navigation', { name: 'Main' })
    expect(within(nav).getAllByRole('link').map((a) => a.textContent)).toEqual(['Gallery', 'About', ''])
    expect(within(nav).getByRole('link', { name: 'Gallery' })).toHaveAttribute('aria-current', 'page')
  })

  it('links to the public repository from the header', () => {
    window.location.hash = '#/'
    render(<App />)
    const link = within(screen.getByRole('banner')).getByRole('link', { name: 'Paper2Proof on GitHub (new tab)' })
    expect(link).toHaveAttribute('href', 'https://github.com/atozzi-dev/paper2proof')
    expect(link).toHaveAttribute('target', '_blank')
    expect(link).toHaveAttribute('rel', 'noreferrer')
  })

  it('keeps Gallery current on a run page', () => {
    window.location.hash = `#/runs/r_${'a'.repeat(26)}`
    vi.spyOn(globalThis, 'fetch').mockImplementation(() => new Promise(() => {}))
    render(<App />)
    const nav = screen.getByRole('navigation', { name: 'Main' })
    expect(within(nav).getByRole('link', { name: 'Gallery' })).toHaveAttribute('aria-current', 'page')
  })

  it('has a single light theme: no theme switch', () => {
    window.localStorage.setItem('p2p-theme', 'dark') // a choice saved by an earlier version
    window.location.hash = '#/'
    render(<App />)
    expect(screen.queryByRole('group', { name: 'Theme' })).toBeNull()
    expect(document.documentElement.dataset.theme).toBeUndefined()
  })
})

describe('Privacy notice', () => {
  it('is linked from the footer of every page', () => {
    window.location.hash = '#/gallery'
    render(<App />)
    const footer = screen.getByRole('contentinfo')
    expect(within(footer).getByRole('link', { name: 'Privacy' })).toHaveAttribute('href', '#/privacy')
  })

  it('names the controller contact, the only cookie and the absence of tracking', () => {
    window.location.hash = '#/privacy'
    render(<App />)
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Privacy notice')
    expect(document.title).toBe('Privacy · Paper2Proof')
    const contacts = screen.getAllByRole('link', { name: 'privacy@paper2proof.com' })
    expect(contacts[0]).toHaveAttribute('href', 'mailto:privacy@paper2proof.com')
    const main = screen.getByRole('main')
    expect(main).toHaveTextContent('__Host-p2p_session')
    expect(main).toHaveTextContent('No analytics')
    expect(main).toHaveTextContent('Garante per la protezione dei dati personali')
  })

  it('names Cloudflare, its transfer outside the EU and the proxy log with its retention', () => {
    window.location.hash = '#/privacy'
    render(<App />)
    const main = screen.getByRole('main')
    expect(main).toHaveTextContent('Cloudflare, Inc.')
    expect(main).toHaveTextContent('EU-US Data Privacy Framework')
    expect(main).toHaveTextContent('standard contractual clauses')
    expect(main).toHaveTextContent('at most 30 days')
    expect(main).not.toHaveTextContent('Everything stays in the EU')
    expect(main).not.toHaveTextContent('never written to disk')
  })

  it('says that runs started with an invite we handed out can be linked to its holder', () => {
    window.location.hash = '#/privacy'
    render(<App />)
    expect(screen.getByRole('main')).toHaveTextContent('we know whom we gave each invite code to')
  })

  it('does not describe a theme setting the site no longer has', () => {
    window.location.hash = '#/privacy'
    render(<App />)
    const main = screen.getByRole('main')
    expect(main).not.toHaveTextContent('p2p-theme')
    expect(main).toHaveTextContent('The site stores nothing in your browser’s local storage.')
  })
})
