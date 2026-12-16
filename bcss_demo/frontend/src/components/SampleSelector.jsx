import { CLASS_META, fmtPct, shortFilename } from '../constants.js'
import { IconAlert, IconChevron, IconSpark } from '../icons.jsx'

function TissueBar({ pcts }) {
  const segments = CLASS_META.map((c) => ({ ...c, value: pcts?.[c.key] || 0 })).filter((s) => s.value > 0.0005)
  if (!segments.length) return null
  return (
    <div className="tissue-bar" aria-label="Tissue share in ground truth">
      {segments.map((s) => (
        <div
          key={s.key}
          className="tissue-seg"
          style={{ width: `${Math.max(s.value * 100, 1.5)}%`, background: s.color }}
          title={`${s.label}: ${(s.value * 100).toFixed(1)}%`}
        />
      ))}
    </div>
  )
}

function Thumb({ sample, index, selected, onPick, tabIndex }) {
  const hard = sample.group === 'hard'
  return (
    <button
      type="button"
      data-idx={index}
      tabIndex={tabIndex}
      className={`thumb ${selected ? 'selected' : ''} ${hard ? 'hard' : ''}`}
      onClick={() => onPick(index)}
      aria-pressed={selected}
      aria-label={`${sample.label || `Sample ${index + 1}`}, ${sample.tissue_tag || ''}`}
      title={`${sample.label || ''}${sample.tissue_tag ? ' · ' + sample.tissue_tag : ''}`}
    >
      <img src={`/api/samples/${sample.id}/thumb`} alt="" loading="lazy" draggable="false" />
      <span className="thumb-num">{String(index + 1).padStart(2, '0')}</span>
    </button>
  )
}

export default function SampleSelector({ data, index, onChange }) {
  const samples = data?.samples || []
  const total = data?.total ?? samples.length
  const sample = samples[index] || null
  const isHard = sample?.group === 'hard'
  const parsed = shortFilename(sample?.filename)

  const go = (next) => {
    if (!total) return
    onChange(Math.max(0, Math.min(total - 1, next)))
  }

  // Arrow keys move through the grid (left/right by 1, up/down by one row).
  const onKeyDown = (e) => {
    const keys = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown']
    if (!keys.includes(e.key)) return
    e.preventDefault()
    const grid = e.currentTarget
    const first = grid.querySelector('.thumb')
    const cols = first
      ? Math.max(1, Math.round(grid.querySelector('.thumb-grid').clientWidth / first.getBoundingClientRect().width))
      : 1
    const delta = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols, ArrowDown: cols }[e.key]
    const next = Math.max(0, Math.min(total - 1, index + delta))
    onChange(next)
    requestAnimationFrame(() => grid.querySelector(`[data-idx="${next}"]`)?.focus())
  }

  const tissueSummary = sample?.gt_pcts
    ? CLASS_META.map((c) => ({ ...c, value: sample.gt_pcts[c.key] || 0 })).sort((a, b) => b.value - a.value)
    : []

  return (
    <section className="card selector-card" id="sample-section">
      <div className="card-head">
        <div>
          <div className="eyebrow">Stage 1 · Choose image</div>
          <h2>Choose an image from the official test set</h2>
        </div>
      </div>

      <div className="picker-layout">
        <div className="picker-left" onKeyDown={onKeyDown}>
          <p className="card-sub">
            {total} H&amp;E patches from 6 hospitals unseen during training. Click a thumbnail to preview it.
          </p>
          <div className="thumb-grid">
            {samples.map((s, i) => (
              <Thumb key={s.id} sample={s} index={i} selected={index === i} onPick={go} tabIndex={index === i ? 0 : -1} />
            ))}
          </div>
        </div>

        <aside className="picker-right" aria-live="polite">
          <div className="preview-frame">
            {sample && <img key={sample.id} src={`/api/samples/${sample.id}/image`} alt={`H&E patch ${sample.label}`} />}
          </div>

          <div className="preview-head">
            <span className={`badge ${isHard ? 'badge-hard' : 'badge-good'}`}>
              {isHard ? <IconAlert size={13} /> : <IconSpark size={13} />}
              {sample?.label || '-'}
            </span>
            {sample?.tissue_tag && <span className="chip chip-soft">{sample.tissue_tag}</span>}
            <span className="preview-nav">
              <button type="button" className="icon-btn sm" onClick={() => go(index - 1)} disabled={index <= 0} aria-label="Previous sample">
                <IconChevron dir="left" size={16} />
              </button>
              <span className="preview-count">{String(index + 1).padStart(2, '0')} / {total}</span>
              <button type="button" className="icon-btn sm" onClick={() => go(index + 1)} disabled={index >= total - 1} aria-label="Next sample">
                <IconChevron dir="right" size={16} />
              </button>
            </span>
          </div>

          <div className="info-grid">
            <div className="info-item">
              <span className="info-k">Hospital / site</span>
              <span className="info-v mono">{sample?.institute || '-'}</span>
            </div>
            <div className="info-item">
              <span className="info-k">Valid tissue area</span>
              <span className="info-v">{sample ? fmtPct(sample.valid_ratio, 1) : '-'}</span>
            </div>
            <div className="info-item">
              <span className="info-k">Patch</span>
              <span className="info-v mono">512 × 512</span>
            </div>
            <div className="info-item wide">
              <span className="info-k">Case / slide · position</span>
              <span className="info-v mono small" title={sample?.filename}>
                {parsed.slide || '-'}{parsed.coords ? ` · ${parsed.coords}` : ''}
              </span>
            </div>
          </div>

          <div className="tissue-block">
            <div className="tissue-head">
              <span className="info-k">Ground-truth composition</span>
              <span className="tissue-dominant">
                {tissueSummary[0] && tissueSummary[0].value > 0 ? `${tissueSummary[0].label} ${fmtPct(tissueSummary[0].value, 0)}` : ''}
              </span>
            </div>
            <TissueBar pcts={sample?.gt_pcts} />
            <div className="tissue-legend">
              {CLASS_META.map((c) => (
                <span key={c.key} className="tissue-legend-item">
                  <i style={{ background: c.color }} />
                  {c.label} {sample?.gt_pcts ? fmtPct(sample.gt_pcts[c.key] || 0, 0) : '-'}
                </span>
              ))}
            </div>
          </div>
          {sample?.reason && <p className="sample-reason">{sample.reason}</p>}
        </aside>
      </div>
    </section>
  )
}
