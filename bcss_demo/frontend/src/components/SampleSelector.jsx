import { useMemo } from 'react'
import { CLASS_META, fmtPct, shortFilename } from '../constants.js'
import { IconChevron, IconAlert, IconSpark } from '../icons.jsx'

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

export default function SampleSelector({ data, index, onChange }) {
  const samples = data?.samples || []
  const total = data?.total ?? samples.length
  const goodCount = data?.good_count ?? samples.filter((s) => s.group === 'good').length
  const hardCount = data?.hard_count ?? samples.filter((s) => s.group === 'hard').length
  const hardStartIndex = data?.hard_start_index ?? goodCount
  const sample = samples[index] || null
  const goodPct = total ? (goodCount / total) * 100 : 90
  const isHard = sample?.group === 'hard'
  const parsed = useMemo(() => shortFilename(sample?.filename), [sample?.filename])

  const go = (next) => {
    if (!total) return
    onChange(Math.max(0, Math.min(total - 1, next)))
  }

  const tissueSummary = useMemo(() => {
    if (!sample?.gt_pcts) return []
    return CLASS_META.map((c) => ({ ...c, value: sample.gt_pcts[c.key] || 0 }))
      .filter((c) => c.value > 0.005)
      .sort((a, b) => b.value - a.value)
  }, [sample])

  return (
    <section className="card selector-card" id="sample-section">
      <div className="card-head">
        <div>
          <div className="eyebrow">Stage 1 · Choose image</div>
          <h2>Choose an image from the official test set</h2>
          <p className="card-sub">
            {goodCount} good samples first (green), {hardCount} hard samples last (orange). Drag the slider to browse patches.
          </p>
        </div>
        <div className="sample-counter">
          <span className="counter-index">{total ? String(index + 1).padStart(2, '0') : '--'}</span>
          <span className="counter-total">/ {total || '--'}</span>
        </div>
      </div>

      <div className="selector-layout">
        <div className="slider-column">
          <div className="slider-topline">
            <span className={`badge ${isHard ? 'badge-hard' : 'badge-good'}`}>
              {isHard ? <IconAlert size={13} /> : <IconSpark size={13} />}
              {isHard
                ? `Hard case ${sample?.hard_index || ''} / ${hardCount}`
                : `Good example ${String((sample?.good_index || index + 1)).padStart(2, '0')}`}
            </span>
            {sample?.tissue_tag && <span className="chip chip-soft">{sample.tissue_tag}</span>}
            <span className="slider-hint">Official test · 6 hospitals unseen during training</span>
          </div>

          <div className="slider-row">
            <button type="button" className="icon-btn" onClick={() => go(index - 1)} disabled={index <= 0} aria-label="Previous sample">
              <IconChevron dir="left" />
            </button>
            <div className="range-wrap" style={{ '--good-pct': `${goodPct}%` }}>
              <div className="range-labels">
                <span className="range-good-label">Good samples · {goodCount}</span>
                <span className="range-hard-label">Hard · {hardCount}</span>
              </div>
              <input
                type="range"
                min="0"
                max={Math.max(total - 1, 0)}
                step="1"
                value={index}
                onChange={(e) => onChange(Number(e.target.value))}
                aria-label="Select test sample"
                className="range-input"
              />
            </div>
            <button type="button" className="icon-btn" onClick={() => go(index + 1)} disabled={index >= total - 1} aria-label="Next sample">
              <IconChevron dir="right" />
            </button>
          </div>

          <div className="slider-meta-row">
            <span className="mono filename" title={sample?.filename}>
              {typeof parsed === 'string' ? parsed : parsed.slide}
            </span>
            <span className="meta-sep">·</span>
            <span className="mono">{typeof parsed === 'string' ? '' : parsed.coords}</span>
          </div>

          <div className="slider-actions">
            <button type="button" className="link-btn" onClick={() => go(0)}>First good sample</button>
            <button type="button" className="link-btn hard-link" onClick={() => go(hardStartIndex)}>Jump to {hardCount} hard samples</button>
            {sample?.reason && <span className="sample-reason">{sample.reason}</span>}
          </div>
        </div>

        <div className="sample-info-panel">
          <div className="info-grid">
            <div className="info-item">
              <span className="info-k">Hospital / site</span>
              <span className="info-v mono">{sample?.institute || '-'}</span>
            </div>
            <div className="info-item">
              <span className="info-k">Case / slide</span>
              <span className="info-v mono small" title={sample?.slide_id}>{sample?.slide_id || '-'}</span>
            </div>
            <div className="info-item">
              <span className="info-k">Valid tissue area</span>
              <span className="info-v">{sample ? fmtPct(sample.valid_ratio, 1) : '-'}</span>
            </div>
            <div className="info-item">
              <span className="info-k">Patch</span>
              <span className="info-v mono">512 × 512</span>
            </div>
          </div>

          <div className="tissue-block">
            <div className="tissue-head">
              <span className="info-k">Ground-truth composition</span>
              <span className="tissue-dominant">
                {tissueSummary[0] ? `${tissueSummary[0].label} ${fmtPct(tissueSummary[0].value, 0)}` : ''}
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
        </div>
      </div>
    </section>
  )
}
