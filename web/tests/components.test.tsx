import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { browser } from '../src/api/download'
import { BundleDownload } from '../src/components/BundleDownload'
import { CostReceiptView } from '../src/components/CostReceiptView'
import { GalleryList } from '../src/components/GalleryList'
import { JobsList } from '../src/components/JobsList'
import { LogPanel } from '../src/components/LogPanel'
import { SafeMarkdown } from '../src/components/SafeMarkdown'
import { SetupTable } from '../src/components/SetupTable'
import { StatusTimeline } from '../src/components/StatusTimeline'
import { VerdictCard } from '../src/components/VerdictCard'
import type { StepEntry } from '../src/run/state'
import type { Claim, Verdict } from '../src/types/api'
import { claimAbs, claimRel, notReproduced, plan, reproduced, runConditions } from './fixtures'

const conditions = {
  plan: { plan, est_cost_usd: 1, needs_approval: false, target: 'cpu' as const },
  warnings: [{ code: 'JOB_PREEMPTED', message: 'The GPU job was preempted: retried once on demand.' }],
  jobs: { 'p2p-exec-abc-1': { kind: 'exec' as const, name: 'p2p-exec-abc-1', state: 'SUCCEEDED' } },
}

describe('VerdictCard', () => {
  it('shows NOT_REPRODUCED as "Not reproduced under our conditions" with the conditions next to it', () => {
    render(<VerdictCard claim={claimAbs} verdict={notReproduced} explanationMd="" {...conditions} />)
    const card = screen.getByRole('article')
    expect(within(card).getByRole('heading', { name: 'Not reproduced under our conditions' })).toBeInTheDocument()
    expect(card).not.toHaveTextContent(/NOT_REPRODUCED/)
    const list = within(card).getByRole('list', { name: 'Conditions' })
    expect(list).toHaveTextContent('Full scale')
    expect(list).toHaveTextContent('3 seeds')
    expect(list).toHaveTextContent('p2p-exec-abc-1')
    expect(list).toHaveTextContent('Learning-rate schedule not specified in the paper: cosine used.')
    expect(list).toHaveTextContent('The GPU job was preempted')
  })

  it('shows a claimed gain with its own sign and the direction the rule needs', () => {
    // CatBoost (eval set B, 2026-10-30): a lower-is-better delta read "+-0.0065", "≥ -0.00325"
    const logloss: Claim = {
      ...claimRel,
      metric: 'logloss',
      higher_is_better: false,
      baseline_name: 'LightGBM',
      claimed_delta: -0.0065,
    }
    const v: Verdict = {
      ...reproduced,
      kind: 'INCONCLUSIVE',
      reason: 'HIGH_VARIANCE',
      mean: -0.0017,
      ci_low: -0.005,
      ci_high: 0.0016,
      tolerance: { rho: 0.5, delta: -0.0065 },
    }
    const { unmount } = render(<VerdictCard claim={logloss} verdict={v} explanationMd="" {...conditions} />)
    const card = screen.getByRole('article')
    expect(card).toHaveTextContent('-0.0065 vs LightGBM')
    expect(card).not.toHaveTextContent('+-')
    expect(card).toHaveTextContent('≤ -0.00325')
    unmount()
    render(<VerdictCard claim={claimRel} verdict={reproduced} explanationMd="" {...conditions} />)
    expect(screen.getByRole('article')).toHaveTextContent('+0.017 vs ResNet-18')
    expect(screen.getByRole('article')).toHaveTextContent('≥ 0.0085')
    // the baseline is a note under the number, not part of the big figure
    expect(screen.getByText('+0.017')).toHaveClass('mark')
  })

  it('says "better than" for a claim with no stated gain, never a gain of 0', () => {
    const vague: Claim = { ...claimRel, claimed_delta: null }
    render(<VerdictCard claim={vague} verdict={{ ...reproduced, tolerance: { rho: 0.5, delta: 0 } }} explanationMd="" {...conditions} />)
    expect(screen.getByRole('article')).toHaveTextContent('better than ResNet-18')
    expect(screen.getByRole('article')).not.toHaveTextContent('0 vs ResNet-18')
  })

  it('shows reduced-scale reproduction with its scale', () => {
    const v: Verdict = { ...reproduced, kind: 'REPRODUCED_AT_REDUCED_SCALE' }
    const reduced = { ...conditions, plan: { ...conditions.plan, plan: { ...plan, scale: 'REDUCED' as const } } }
    render(<VerdictCard claim={claimRel} verdict={v} explanationMd="" {...reduced} />)
    expect(screen.getByRole('heading', { name: 'Reproduced at reduced scale' })).toBeInTheDocument()
    expect(screen.getByRole('list', { name: 'Conditions' })).toHaveTextContent('Reduced scale')
  })

  it('shows the seeds that gave this claim a value, not every seed of the run', () => {
    const v: Verdict = { ...reproduced, n_seeds: 1 }
    render(<VerdictCard claim={claimRel} verdict={v} explanationMd="" {...conditions} conditions={runConditions} />)
    const list = screen.getByRole('list', { name: 'Conditions' })
    expect(list).toHaveTextContent('Seeds: 1 seeds (seeds 0 of the planned 0, 1, 2)')
  })

  it('names a Token Factory Sandbox as CPU only, never as a GPU', () => {
    const sandbox = {
      ...runConditions,
      hardware: { ...runConditions.hardware, platform: 'sandbox', preset: '4vcpu-4gb', preemptible: false, gpu: 'cpu' },
    }
    render(<VerdictCard claim={claimAbs} verdict={notReproduced} explanationMd="" {...conditions} conditions={sandbox} />)
    const list = screen.getByRole('list', { name: 'Conditions' })
    expect(list).toHaveTextContent('Hardware: Nebius Token Factory Sandboxes, preset 4vcpu-4gb (on demand) · CPU only, no GPU')
    expect(list).not.toHaveTextContent(/AI Cloud|GPU reported/)
  })

  it('says how the run stands against the conditions the paper states', () => {
    const epochs = {
      id: 's1',
      name: 'epochs',
      kind: 'NUMBER' as const,
      paper: '200',
      planned: '200',
      used: '20',
      where: 'workspace/train.py',
      matches_paper: false,
    }
    const trees = { ...epochs, id: 's2', name: 'trees', used: '200', matches_paper: true }
    const differing = { ...runConditions, setup: [epochs, trees] }
    const { unmount } = render(
      <VerdictCard claim={claimAbs} verdict={notReproduced} explanationMd="" {...conditions} conditions={differing} />,
    )
    expect(screen.getByRole('list', { name: 'Conditions' })).toHaveTextContent(
      "Paper's setup: 1 of 2 listed conditions differ from the paper: epochs (the paper uses 200, this run used 20)",
    )
    unmount()
    const matching = { ...runConditions, setup: [trees] }
    render(
      <VerdictCard claim={claimAbs} verdict={notReproduced} explanationMd="" {...conditions} conditions={matching} />,
    )
    expect(screen.getByRole('list', { name: 'Conditions' })).toHaveTextContent(
      "Paper's setup: the 1 listed condition matches the paper (1 number found in the code)",
    )
  })

  it('never says no deviation was recorded next to a setup difference', () => {
    const epochs = {
      id: 's1',
      name: 'epochs',
      kind: 'CHOICE' as const,
      paper: '200 epochs',
      planned: '200 epochs',
      used: '20 epochs',
      where: 'workspace/train.py',
      matches_paper: false,
    }
    const differing = { ...runConditions, deviations: [], setup: [epochs] }
    render(
      <VerdictCard
        claim={claimAbs}
        verdict={notReproduced}
        explanationMd=""
        {...conditions}
        warnings={[]}
        conditions={differing}
      />,
    )
    const list = screen.getByRole('list', { name: 'Conditions' })
    expect(list).not.toHaveTextContent('None recorded')
    expect(list).toHaveTextContent(`Deviations from the paper: see "Paper's setup"`)
  })

  it('has no setup line for a run that recorded none', () => {
    render(
      <VerdictCard claim={claimAbs} verdict={notReproduced} explanationMd="" {...conditions} conditions={runConditions} />,
    )
    expect(screen.getByRole('list', { name: 'Conditions' })).not.toHaveTextContent("Paper's setup")
  })

  it('lists the recorded conditions: scale factor, seeds used and the hardware', () => {
    render(
      <VerdictCard claim={claimAbs} verdict={notReproduced} explanationMd="" {...conditions} conditions={runConditions} />,
    )
    const card = screen.getByRole('article')
    expect(within(card).getByRole('heading', { name: 'Not reproduced under our conditions' })).toBeInTheDocument()
    const list = within(card).getByRole('list', { name: 'Conditions' })
    expect(list).toHaveTextContent("Scale: Reduced scale: 10% of the data, 5 of the paper's 200 epochs")
    expect(list).toHaveTextContent('Seeds: 3 seeds (seeds 0, 1 of the planned 0, 1, 2)')
    expect(list).toHaveTextContent(
      'Hardware: Nebius AI Cloud gpu-l40s-a, preset 1gpu-8vcpu-32gb (preemptible) · GPU reported by the job: NVIDIA L40S',
    )
    expect(list).toHaveTextContent('Code: Written from the paper')
    expect(list).toHaveTextContent('Smaller model than the paper.')
    expect(list).toHaveTextContent('The GPU job was preempted')
    expect(list).not.toHaveTextContent(/not reported/)
  })

  it('shows the scale factor next to a reduced-scale reproduction', () => {
    const v: Verdict = { ...reproduced, kind: 'REPRODUCED_AT_REDUCED_SCALE' }
    const onlyData = { ...runConditions, scale: { ...runConditions.scale, epochs: null, paper_epochs: null } }
    render(<VerdictCard claim={claimRel} verdict={v} explanationMd="" {...conditions} conditions={onlyData} />)
    expect(screen.getByRole('list', { name: 'Conditions' })).toHaveTextContent('Reduced scale: 10% of the data')
  })

  it('says when a reduced run recorded no scale factor and when no hardware was recorded', () => {
    const bare = {
      ...runConditions,
      scale: { scale: 'REDUCED' as const, fraction_of_data: null, epochs: null, paper_epochs: null },
      hardware: { platform: null, preset: null, preemptible: null, gpu: null },
    }
    render(
      <VerdictCard claim={claimAbs} verdict={notReproduced} explanationMd="" {...conditions} jobs={{}} conditions={bare} />,
    )
    const list = screen.getByRole('list', { name: 'Conditions' })
    expect(list).toHaveTextContent('the scale factor is not reported for this run')
    expect(list).toHaveTextContent('Hardware: Not reported for this run')
  })

  it('shows INCONCLUSIVE with a human-readable reason', () => {
    const v: Verdict = { ...notReproduced, kind: 'INCONCLUSIVE', reason: 'HIGH_VARIANCE' }
    render(<VerdictCard claim={claimAbs} verdict={v} explanationMd="" {...conditions} />)
    expect(screen.getByRole('heading', { name: 'Inconclusive' })).toBeInTheDocument()
    expect(screen.getByText(/confidence interval is too wide/i)).toBeInTheDocument()
  })

  it('explains an implausible gap as a likely broken experiment, not as evidence', () => {
    const v: Verdict = { ...notReproduced, kind: 'INCONCLUSIVE', reason: 'IMPLAUSIBLE_GAP' }
    render(<VerdictCard claim={claimAbs} verdict={v} explanationMd="" {...conditions} />)
    expect(screen.getByRole('heading', { name: 'Inconclusive' })).toBeInTheDocument()
    expect(screen.getByText(/several times off the paper's/i)).toHaveTextContent(
      'more likely a broken experiment or a unit mismatch than evidence about the claim',
    )
  })

  it('draws the confidence interval against the threshold the rule uses', () => {
    render(<VerdictCard claim={claimAbs} verdict={notReproduced} explanationMd="" {...conditions} />)
    const chart = screen.getByRole('img', { name: /95% CI/ })
    expect(chart.getAttribute('aria-label')).toMatch(/0\.907.*0\.917.*0\.9222/)
  })
})

describe('SafeMarkdown', () => {
  it('renders formatting but never raw HTML, images or live links', () => {
    const { container } = render(
      <SafeMarkdown
        text={'The **mean** is low.\n\n<img src=x onerror="alert(1)"><script>alert(1)</script>\n\n[click](javascript:alert(1)) ![p](https://evil.example/p.png)'}
      />,
    )
    expect(container.querySelector('strong')).toHaveTextContent('mean')
    expect(container.querySelector('img, script, a, iframe')).toBeNull()
    expect(container.innerHTML).not.toMatch(/onerror|javascript:/)
    expect(container).toHaveTextContent('click')
  })

  it('keeps the underscores of code names in model text', () => {
    const text = 'The Coder used _load_breast_cancer_, train_test_split and __init__; the score is *low*.'
    const { container } = render(<SafeMarkdown text={text} />)
    expect(container).toHaveTextContent('The Coder used _load_breast_cancer_, train_test_split and __init__; the score is low.')
    expect(container.querySelector('strong')).toBeNull()
    expect(container.querySelector('em')).toHaveTextContent('low') // emphasis with * still works
  })

  it('reads underscores the model already escaped as one underscore', () => {
    const { container } = render(<SafeMarkdown text={String.raw`dataset load\_breast\_cancer`} />)
    expect(container).toHaveTextContent(/^dataset load_breast_cancer$/)
  })

  it('leaves code spans and blocks exactly as written', () => {
    const { container } = render(<SafeMarkdown text={'Call `__init__` once.\n\n```\nx = load_breast_cancer()\n```'} />)
    expect(container.querySelector('p code')).toHaveTextContent(/^__init__$/)
    expect(container.querySelector('pre')).toHaveTextContent(/^x = load_breast_cancer\(\)$/)
  })
})

describe('LogPanel', () => {
  it('shows untrusted lines as plain text', () => {
    const lines = [{ key: 1, source: 'iter 0 · stdout', stderr: false, text: '<b>bold?</b><img src=x>' }]
    const { container } = render(<LogPanel title="Sandbox output" lines={lines} />)
    expect(container.querySelector('b, img')).toBeNull()
    expect(screen.getByText('<b>bold?</b><img src=x>')).toBeInTheDocument()
  })

  it('renders only a window of a long log', () => {
    const lines = Array.from({ length: 5000 }, (_, i) => ({ key: i, source: 'exec', stderr: false, text: `line ${i}` }))
    render(<LogPanel title="Job log" lines={lines} />)
    expect(screen.getAllByText(/^line \d+$/).length).toBeLessThan(200)
  })
})

describe('CostReceiptView', () => {
  it('lists each role and the totals', () => {
    render(
      <CostReceiptView
        calls={[
          { role: 'reader', model_id: 'm', tokens_in: 1000, tokens_out: 200, latency_ms: 1, cost_usd: 0.1 },
          { role: 'planner', model_id: 'm', tokens_in: 2000, tokens_out: 400, latency_ms: 1, cost_usd: 0.25 },
        ]}
        update={{ inference_usd: 0.35, cloud_usd: 1.5, total_usd: 1.85 }}
      />,
    )
    const table = screen.getByRole('table', { name: 'Cost receipt' })
    expect(within(table).getByRole('row', { name: /reader/ })).toHaveTextContent('$0.10')
    expect(within(table).getByRole('row', { name: /^Total/ })).toHaveTextContent('$1.85')
    expect(within(table).getByRole('row', { name: /^Cloud jobs/ })).toHaveTextContent('$1.50')
  })

  it('never shows $0.00 of cloud spend before the server reported any', () => {
    render(
      <CostReceiptView
        calls={[{ role: 'reader', model_id: 'm', tokens_in: 1, tokens_out: 1, latency_ms: 1, cost_usd: 0.1 }]}
        update={null}
      />,
    )
    const table = screen.getByRole('table', { name: 'Cost receipt' })
    expect(within(table).getByRole('row', { name: /^Cloud jobs/ })).toHaveTextContent('not reported yet')
    expect(within(table).getByRole('row', { name: /^Total/ })).toHaveTextContent('$0.10 + cloud not reported yet')
  })
})

describe('CostReceiptView models', () => {
  it('names the model behind each role, as the run used it', () => {
    render(
      <CostReceiptView
        calls={[
          { role: 'reader', model_id: 'nvidia/nemotron-3-super-120b-a12b', tokens_in: 1, tokens_out: 1, latency_ms: 1, cost_usd: 0.1 },
          { role: 'coder', model_id: 'nvidia/nemotron-3-super-120b-a12b', tokens_in: 1, tokens_out: 1, latency_ms: 1, cost_usd: 0.1 },
          { role: 'planner', model_id: 'nvidia/Nemotron-3-Ultra-550b-a55b', tokens_in: 1, tokens_out: 1, latency_ms: 1, cost_usd: 0.1 },
        ]}
        update={null}
      />,
    )
    const table = screen.getByRole('table', { name: 'Cost receipt' })
    expect(within(table).getByRole('columnheader', { name: 'Model' })).toBeInTheDocument()
    expect(within(table).getByRole('row', { name: /planner/ })).toHaveTextContent('nvidia/Nemotron-3-Ultra-550b-a55b')
    expect(within(table).getByRole('row', { name: /coder/ })).toHaveTextContent('nvidia/nemotron-3-super-120b-a12b')
  })
})

describe('VerdictCard without the full context', () => {
  it('never claims "no deviations" before the plan is known', () => {
    render(<VerdictCard claim={claimAbs} verdict={notReproduced} explanationMd="" plan={null} warnings={[]} jobs={{}} />)
    const list = screen.getByRole('list', { name: 'Conditions' })
    expect(list).toHaveTextContent('Scale: not reported yet')
    expect(list).toHaveTextContent('Deviations from the paper: not available yet')
    expect(list).not.toHaveTextContent('None recorded')
  })

  it('says that no GPU was available when the verdict is INCONCLUSIVE for capacity', () => {
    const noGpu: Verdict = {
      kind: 'INCONCLUSIVE',
      reason: 'CAPACITY',
      n_seeds: 0,
      mean: null,
      std: null,
      ci_low: null,
      ci_high: null,
      tolerance: {},
    }
    render(<VerdictCard claim={claimAbs} verdict={noGpu} explanationMd="" plan={null} warnings={[]} jobs={{}} />)
    const card = screen.getByRole('article')
    expect(within(card).getByRole('heading', { name: 'Inconclusive' })).toBeInTheDocument()
    expect(card).toHaveTextContent('No GPU was available on any platform we tried, so the claim could not be tested.')
    expect(card).not.toHaveTextContent('Not reproduced')
  })

  it('still shows a verdict whose claim is not loaded', () => {
    render(<VerdictCard claimId="c9" claim={null} verdict={notReproduced} explanationMd="" {...conditions} />)
    expect(screen.getByRole('heading', { name: 'Not reproduced under our conditions' })).toBeInTheDocument()
    expect(screen.getByRole('article')).toHaveTextContent('Claim c9')
  })
})

describe('BundleDownload', () => {
  const RUN = 'r_' + 'b'.repeat(26)

  function stubFetch(res: Response) {
    const fn = vi.fn((_input: RequestInfo | URL, _init?: RequestInit) => Promise.resolve(res))
    vi.stubGlobal('fetch', fn)
    return fn
  }

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it('follows a redirect to the presigned URL with a browser navigation', async () => {
    const fetchMock = stubFetch(new Response(null, { status: 302, headers: { Location: 'https://s3.example/b' } }))
    const navigate = vi.spyOn(browser, 'navigate').mockImplementation(() => undefined)
    const save = vi.spyOn(browser, 'save').mockImplementation(() => undefined)
    render(<BundleDownload runId={RUN} warnings={[]} />)
    fireEvent.click(screen.getByRole('link', { name: 'Download the Proof Bundle' }))
    await waitFor(() => expect(navigate).toHaveBeenCalledWith(`/api/runs/${RUN}/bundle`))
    expect(save).not.toHaveBeenCalled()
    expect(fetchMock.mock.calls[0][1]).toMatchObject({ redirect: 'manual', credentials: 'same-origin' })
  })

  it('saves the archive the API served itself under its own file name', async () => {
    stubFetch(
      new Response(new Blob(['gz']), {
        status: 200,
        headers: { 'Content-Type': 'application/gzip', 'Content-Disposition': 'attachment; filename="p2p-bundle-x.tar.gz"' },
      }),
    )
    const navigate = vi.spyOn(browser, 'navigate').mockImplementation(() => undefined)
    const save = vi.spyOn(browser, 'save').mockImplementation(() => undefined)
    render(<BundleDownload runId={RUN} warnings={[]} />)
    fireEvent.click(screen.getByRole('link', { name: 'Download the Proof Bundle' }))
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1))
    expect(save.mock.calls[0][1]).toBe('p2p-bundle-x.tar.gz')
    expect(navigate).not.toHaveBeenCalled()
  })

  it('never takes a path or odd characters from the served file name', async () => {
    stubFetch(
      new Response(new Blob(['gz']), {
        status: 200,
        headers: { 'Content-Disposition': 'attachment; filename="../../.bashrc"' },
      }),
    )
    const save = vi.spyOn(browser, 'save').mockImplementation(() => undefined)
    render(<BundleDownload runId={RUN} warnings={[]} />)
    fireEvent.click(screen.getByRole('link', { name: 'Download the Proof Bundle' }))
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1))
    expect(save.mock.calls[0][1]).toBe(`proof-bundle-${RUN}.tar.gz`)
  })

  it('says when the bundle is not available yet', async () => {
    stubFetch(new Response('{"error":"no bundle for this run yet"}', { status: 404 }))
    render(<BundleDownload runId={RUN} warnings={[]} />)
    fireEvent.click(screen.getByRole('link', { name: 'Download the Proof Bundle' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('The Proof Bundle is not available yet')
  })

  it('warns that an unsigned bundle cannot be checked against the published key', () => {
    render(<BundleDownload runId={RUN} warnings={[{ code: 'BUNDLE_UNSIGNED', message: 'not signed' }]} />)
    expect(screen.getByRole('link', { name: 'Download the Proof Bundle' })).toBeInTheDocument()
    expect(screen.getByRole('note')).toHaveTextContent('This Proof Bundle is not signed')
  })

  it('offers no download when the bundle could not be built, and says the verdict stands', () => {
    render(<BundleDownload runId={RUN} warnings={[{ code: 'BUNDLE_FAILED', message: 'failed' }]} />)
    expect(screen.queryByRole('link', { name: 'Download the Proof Bundle' })).toBeNull()
    expect(screen.getByRole('note')).toHaveTextContent('The Proof Bundle could not be built')
    expect(screen.getByRole('note')).toHaveTextContent('the verdict above stands')
  })
})

describe('GalleryList', () => {
  const card = {
    id: 'r_' + 'c'.repeat(26),
    arxiv_id: '2106.09685',
    status: 'COMPLETED' as const,
    created_at: '2026-10-16T12:00:00Z',
  }

  it('points a "not reproduced" card at the conditions it was reached under', () => {
    render(<GalleryList cards={[{ ...card, verdict_summary: '1 NOT_REPRODUCED' }]} />)
    const item = screen.getByRole('listitem')
    expect(item).toHaveTextContent('1 not reproduced under our conditions')
    expect(item).not.toHaveTextContent('NOT_REPRODUCED')
    expect(within(item).getByRole('link', { name: 'Conditions: scale, seeds and hardware' })).toHaveAttribute(
      'href',
      `#/runs/${card.id}`,
    )
  })

  it('adds no conditions link to a card that has no such verdict', () => {
    render(<GalleryList cards={[{ ...card, verdict_summary: '1 REPRODUCED' }]} />)
    expect(screen.queryByRole('link', { name: /Conditions/ })).toBeNull()
  })

  it('shows one pill per verdict, the most cautionary first, and the conditions link', () => {
    render(<GalleryList cards={[{ ...card, verdict_summary: '2 REPRODUCED · 1 NOT_REPRODUCED · +1 more' }]} />)
    const item = screen.getByRole('listitem')
    expect(item).toHaveTextContent(/1 not reproduced under our conditions.*2 reproduced.*\+1 more/)
    expect(within(item).getByRole('link', { name: /Conditions/ })).toBeInTheDocument()
  })

  it('keeps the conditions link when the server folded verdicts into "+n more"', () => {
    // app/verdict/summary.py folds the tail: a NOT_REPRODUCED may be hidden in it
    render(<GalleryList cards={[{ ...card, verdict_summary: '1 REPRODUCED · 1 REPRODUCED_AT_REDUCED_SCALE · +2 more' }]} />)
    const item = screen.getByRole('listitem')
    expect(within(item).getByRole('link', { name: /Conditions/ })).toBeInTheDocument()
    expect(within(item).getByText('+2 more')).toHaveClass('pill-more')
  })

  it("heads a card with the paper's title, the arXiv ID under it", () => {
    const title = 'Do Kernel Machines Need Feature Scaling? <b>Evidence</b>'
    render(<GalleryList cards={[{ ...card, verdict_summary: '1 REPRODUCED', title }]} />)
    const item = screen.getByRole('listitem')
    expect(within(item).getByRole('heading', { level: 3 })).toHaveTextContent(title) // as text, not markup
    expect(item.querySelector('b')).toBeNull()
    expect(item).toHaveTextContent('arXiv 2106.09685')
  })

  it('links to the report and to its replay, named after the paper', () => {
    render(<GalleryList cards={[{ ...card, verdict_summary: null }]} />)
    const item = screen.getByRole('listitem')
    expect(item).toHaveTextContent('No verdict recorded')
    expect(within(item).getByRole('link', { name: 'Read the report on arXiv 2106.09685' })).toHaveAttribute('href', `#/runs/${card.id}`)
    expect(within(item).getByRole('link', { name: 'Replay the run on arXiv 2106.09685' })).toHaveAttribute(
      'href',
      `#/runs/${card.id}?replay=1`,
    )
  })
})

describe('JobsList', () => {
  it('names every job kind, the fetch job included, apart from provisioning', () => {
    render(
      <JobsList
        jobs={{
          'p2p-prov-abc-1': { kind: 'prov', name: 'p2p-prov-abc-1', state: 'SUCCEEDED' },
          'p2p-fetch-abc-1': { kind: 'fetch', name: 'p2p-fetch-abc-1', state: 'RUNNING' },
          'p2p-exec-abc-1': { kind: 'exec', name: 'p2p-exec-abc-1', state: 'PENDING' },
        }}
      />,
    )
    const list = screen.getByRole('list', { name: 'Cloud jobs' })
    const items = within(list).getAllByRole('listitem')
    expect(items).toHaveLength(3)
    expect(items[0]).toHaveTextContent('Packages (provision job)')
    expect(items[1]).toHaveTextContent('Repository and datasets (fetch job)')
    expect(items[1]).toHaveTextContent('p2p-fetch-abc-1')
    expect(items[1]).toHaveTextContent('RUNNING')
    expect(items[2]).toHaveTextContent('Experiment (exec job)')
  })

  it('says when no job has started', () => {
    render(<JobsList jobs={{}} />)
    expect(screen.getByText('No cloud job yet.')).toBeInTheDocument()
  })
})

describe('StatusTimeline', () => {
  const done = (step: StepEntry['step']): StepEntry => ({ step, attempt: 1, state: 'ok', duration_ms: 1000 })
  const finished = [
    'INGESTING', 'EXTRACTING_CLAIMS', 'DISCOVERING', 'PLANNING', 'PROVISIONING',
    'SMOKE_TESTING', 'EXECUTING', 'ANALYZING', 'VERDICT',
  ].map((s) => done(s as StepEntry['step']))

  const row = (name: RegExp) => within(screen.getByRole('list')).getByText(name).closest('li') as HTMLElement

  it('never shows an approval that was not needed as pending', () => {
    render(<StatusTimeline steps={finished} status="COMPLETED" mode="closed" replay={false} />)
    expect(row(/Awaiting approval/)).toHaveTextContent('not needed (under the cost threshold)')
    expect(row(/Awaiting approval/)).not.toHaveTextContent('pending')
  })

  it('says not needed as soon as the run moved past the approval', () => {
    const steps = [...finished.slice(0, 4), { step: 'PROVISIONING' as const, attempt: 1, state: 'running' as const }]
    render(<StatusTimeline steps={steps} status="RUNNING" mode="live" replay={false} />)
    expect(row(/Awaiting approval/)).toHaveTextContent('not needed')
    expect(row(/Verdict/)).toHaveTextContent('pending') // still to come
  })

  it('marks the steps a finished run never reached as skipped', () => {
    const failed: StepEntry[] = [done('INGESTING'), { step: 'EXTRACTING_CLAIMS', attempt: 1, state: 'failed', error_code: 'NO_CLAIMS' }]
    render(<StatusTimeline steps={failed} status="FAILED" mode="closed" replay={false} />)
    expect(row(/Verdict/)).toHaveTextContent('skipped')
    expect(row(/Extracting claims/)).toHaveTextContent('failed')
  })
})

describe('SetupTable', () => {
  it('says the setup comes later while the run is going', () => {
    render(<SetupTable setup={[]} finished={false} />)
    expect(document.body).toHaveTextContent('The setup is recorded once the results are analyzed.')
  })

  it('does not promise a setup a finished run never recorded', () => {
    // Runs from before the setup check (30 Oct 2026) still said "recorded once the results are
    // analyzed" (browser review, 2026-12-29, A-63).
    render(<SetupTable setup={[]} finished />)
    expect(document.body).toHaveTextContent('This run did not record the paper’s setup.')
    expect(document.body).not.toHaveTextContent('once the results are analyzed')
  })
})
