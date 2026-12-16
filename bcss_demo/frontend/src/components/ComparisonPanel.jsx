import { useMemo, useState } from 'react'
import ImageStack from './ImageStack.jsx'
import { CLASS_META, fmtDeltaPct, fmtMs, fmtPct } from '../constants.js'
import { IconAlert, IconInfo, IconTrophy } from '../icons.jsx'

function CompareColumn({ res, mode, sideLabel }) {
  if (!res) {
    return (
      <div className="compare-col compare-col-skeleton">
        <div className="shimmer skeleton-img" />
      </div>
    )
  }
  const model = res.model
  const images = res.images
  const m = res.metrics
  const layers =
    mode === 'error'
      ? [{ src: images.error, opacity: 1, key: 'error' }]
      : [
          { src: images.pred, opacity: 0.55, key: 'pred' },
          { src: images.boundary, opacity: 0.85, key: 'boundary' },
        ]
  return (
    <div className="compare-col">
      <div className="compare-col-head">
        <div>
          <span className="compare-side">{sideLabel}</span>
          <div className="compare-model-name">{model.name}</div>
          <div className="compare-model-role">{model.role_detail}</div>
        </div>
        <div className="compare-mini-metrics">
          <div><b>{fmtPct(m.miou, 1)}</b><span>mIoU</span></div>
          <div><b>{fmtPct(m.mdice, 1)}</b><span>mDice</span></div>
          <div><b>{fmtMs(res.inference_ms)}</b><span>time</span></div>
        </div>
      </div>
      <ImageStack
        base={images.input}
        baseFilter={mode === 'error' ? 'grayscale(1) brightness(0.52) contrast(1.08)' : undefined}
        layers={layers}
        alt={`${sideLabel} ${model.name}`}
      />
      <div className="compare-col-foot">
        {mode === 'error'
          ? `Error map: ${fmtPct(m.error_rate, 1)} pixels differ from GT`
          : 'H&E + predicted mask (55%) + boundary'}
      </div>
    </div>
  )
}

function WinnerCell({ valueA, valueB, kind }) {
  const a = valueA
  const b = valueB
  if (a === null || a === undefined || b === null || b === undefined) return { a: '', b: '' }
  const diff = Math.abs(a - b)
  if (diff < 1e-9) return { a: '', b: '' }
  const aWins = kind === 'time' ? a < b : a > b
  return aWins ? { a: 'win', b: '' } : { a: '', b: 'win' }
}

export default function ComparisonPanel({
  meta,
  sample,
  a,
  b,
  setA,
  setB,
  data,
  loading,
  error,
}) {
  const [mode, setMode] = useState('pred')
  const modelMap = meta.model_map
  const tabs = meta.tabs
  const options = (tabId) => tabs[tabId].models

  const resA = data?.a
  const resB = data?.b
  const ma = resA?.metrics
  const mb = resB?.metrics

  const rows = useMemo(() => {
    if (!ma || !mb) return []
    return [
      { key: 'miou', label: 'Mean IoU', a: ma.miou, b: mb.miou, fmt: (v) => fmtPct(v, 2), delta: fmtDeltaPct(data.delta.miou), kind: 'higher' },
      { key: 'mdice', label: 'Mean Dice', a: ma.mdice, b: mb.mdice, fmt: (v) => fmtPct(v, 2), delta: fmtDeltaPct(data.delta.mdice), kind: 'higher' },
      { key: 'pix', label: 'Pixel Accuracy', a: ma.pixel_acc, b: mb.pixel_acc, fmt: (v) => fmtPct(v, 2), delta: fmtDeltaPct(data.delta.pixel_acc), kind: 'higher' },
      {
        key: 'time',
        label: 'Inference time',
        a: resA.inference_ms,
        b: resB.inference_ms,
        fmt: (v) => fmtMs(v),
        delta: `${data.delta.inference_ms > 0 ? '+' : ''}${Math.round(data.delta.inference_ms)} ms`,
        kind: 'time',
      },
    ]
  }, [ma, mb, resA, resB, data])

  return (
    <section className="card compare-card" id="compare-section">
      <div className="card-head">
        <div>
          <div className="eyebrow">Step 05 · Model comparison</div>
          <h2>Compare two models on the same image</h2>
          <p className="card-sub">
            Same sample, same ground truth, live inference for both models. Δ = Model B − Model A.
          </p>
        </div>
        <div className="seg-control" role="tablist" aria-label="Comparison mode">
          <button type="button" role="tab" aria-selected={mode === 'pred'} className={mode === 'pred' ? 'active' : ''} onClick={() => setMode('pred')}>
            Prediction
          </button>
          <button type="button" role="tab" aria-selected={mode === 'error'} className={mode === 'error' ? 'active' : ''} onClick={() => setMode('error')}>
            Error Map
          </button>
        </div>
      </div>

      <div className="preset-row">
        <span className="preset-label">Suggested comparisons:</span>
        {meta.presets.map((p) => {
          const active = a === p.a && b === p.b
          return (
            <button
              type="button"
              key={p.label}
              className={`preset-chip ${active ? 'active' : ''}`}
              onClick={() => { setA(p.a); setB(p.b) }}
            >
              {p.label}
            </button>
          )
        })}
      </div>

      <div className="compare-selectors">
        <div className="select-block">
          <label htmlFor="compare-a">Model A</label>
          <select id="compare-a" value={a} onChange={(e) => setA(e.target.value)}>
            <optgroup label="Workstream A · bcss_study">
              {options('A').map((mid) => (
                <option key={mid} value={mid}>{modelMap[mid].name} · {modelMap[mid].role_detail}</option>
              ))}
            </optgroup>
            <optgroup label="Workstream B · BCSS-256">
              {options('B').map((mid) => (
                <option key={mid} value={mid}>{modelMap[mid].name} · {modelMap[mid].role_detail}</option>
              ))}
            </optgroup>
          </select>
        </div>
        <div className="vs-badge">VS</div>
        <div className="select-block">
          <label htmlFor="compare-b">Model B</label>
          <select id="compare-b" value={b} onChange={(e) => setB(e.target.value)}>
            <optgroup label="Workstream A · bcss_study">
              {options('A').map((mid) => (
                <option key={mid} value={mid}>{modelMap[mid].name} · {modelMap[mid].role_detail}</option>
              ))}
            </optgroup>
            <optgroup label="Workstream B · BCSS-256">
              {options('B').map((mid) => (
                <option key={mid} value={mid}>{modelMap[mid].name} · {modelMap[mid].role_detail}</option>
              ))}
            </optgroup>
          </select>
        </div>
      </div>

      {error && !data && (
        <div className="error-box"><IconAlert size={16} /> {error}</div>
      )}

      <div className="compare-grid-wrap">
        <div className={`compare-grid ${loading ? 'is-loading' : ''}`}>
          <CompareColumn res={resA} mode={mode} sideLabel="Model A" />
          <CompareColumn res={resB} mode={mode} sideLabel="Model B" />
        </div>
        {loading && (
          <div className="compare-loading"><span className="spinner small" /> Running inference for both models...</div>
        )}
      </div>

      {ma && mb && (
        <>
          <div className="compare-table-grid">
            <div className="table-card">
              <div className="table-title">Overview · current image</div>
              <div className="table-scroll">
                <table className="data-table compare-table">
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th className="num">{resA.model.name} <span className="th-ws">WS-{resA.model.workstream}</span></th>
                      <th className="num">{resB.model.name} <span className="th-ws">WS-{resB.model.workstream}</span></th>
                      <th className="num">Δ (B - A)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r) => {
                      const win = WinnerCell({ valueA: r.a, valueB: r.b, kind: r.kind })
                      const deltaGood =
                        r.kind === 'time' ? data.delta.inference_ms < 0 : (r.key === 'miou' ? data.delta.miou > 0 : r.key === 'mdice' ? data.delta.mdice > 0 : data.delta.pixel_acc > 0)
                      const deltaBad =
                        r.kind === 'time' ? data.delta.inference_ms > 0 : (r.key === 'miou' ? data.delta.miou < 0 : r.key === 'mdice' ? data.delta.mdice < 0 : data.delta.pixel_acc < 0)
                      return (
                        <tr key={r.key}>
                          <td>{r.label}{r.kind === 'time' && <span className="th-note">lower is better</span>}</td>
                          <td className={`num strong ${win.a}`}>{r.fmt(r.a)}</td>
                          <td className={`num strong ${win.b}`}>{r.fmt(r.b)}</td>
                          <td className={`num delta ${deltaGood ? 'delta-good' : ''} ${deltaBad ? 'delta-bad' : ''}`}>{r.delta}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="table-card">
              <div className="table-title">Per-class IoU · current image</div>
              <div className="table-scroll">
                <table className="data-table compare-table">
                  <thead>
                    <tr>
                      <th>Class</th>
                      <th className="num">A</th>
                      <th className="num">B</th>
                      <th className="num">Δ</th>
                    </tr>
                  </thead>
                  <tbody>
                    {CLASS_META.map((c) => {
                      const ra = ma.per_class[c.key]
                      const rb = mb.per_class[c.key]
                      const both = ra?.present && rb?.present
                      const win = both ? WinnerCell({ valueA: ra.iou, valueB: rb.iou, kind: 'higher' }) : { a: '', b: '' }
                      const d = both ? rb.iou - ra.iou : null
                      return (
                        <tr key={c.key}>
                          <td>
                            <span className="class-cell">
                              <i className="class-dot" style={{ background: c.color }} />
                              <span>{c.label}</span>
                            </span>
                          </td>
                          <td className={`num ${win.a}`}>{ra?.present ? fmtPct(ra.iou, 1) : '-'}</td>
                          <td className={`num ${win.b}`}>{rb?.present ? fmtPct(rb.iou, 1) : '-'}</td>
                          <td className={`num delta ${d === null ? '' : d > 0 ? 'delta-good' : d < 0 ? 'delta-bad' : ''}`}>
                            {d === null ? '-' : fmtDeltaPct(d, 1)}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <div className="compare-note">
            <IconInfo size={15} />
            <span>
              The two models may differ in their native label space (Workstream A: 20 classes, Workstream B: 5 classes), but both are mapped to the same 5-class map for comparison.
              Inference time is measured for one run on this patch and excludes model loading time.
            </span>
          </div>
        </>
      )}

      {!ma && !mb && loading && (
        <div className="compare-empty-loading">
          <span className="spinner" />
          <span>Running both models on image {sample ? `#${sample.institute}` : ''}...</span>
        </div>
      )}
    </section>
  )
}
