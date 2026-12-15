import { useState } from 'react'
import ImageStack from './ImageStack.jsx'
import { CLASS_META, VOID_META, fmtPct } from '../constants.js'
import { IconImage, IconMask, IconLayers, IconAlert, IconSpark } from '../icons.jsx'

function Toggle({ checked, onChange, label, disabled }) {
  return (
    <label className={`toggle ${disabled ? 'disabled' : ''}`}>
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} disabled={disabled} />
      <span className="toggle-track"><span className="toggle-thumb" /></span>
      <span className="toggle-label">{label}</span>
    </label>
  )
}

function Legend({ showVoid }) {
  return (
    <div className="legend">
      {CLASS_META.map((c) => (
        <span className="legend-item" key={c.key}>
          <i className="legend-dot" style={{ background: c.color }} />
          {c.label}
        </span>
      ))}
      {showVoid && (
        <span className="legend-item legend-void">
          <i className="legend-dot" style={{ background: VOID_META.color }} />
          {VOID_META.label}
        </span>
      )}
    </div>
  )
}

function SkeletonPanel({ label, icon }) {
  return (
    <div className="panel panel-skeleton">
      <div className="panel-head">
        <span className="panel-title">{icon}{label}</span>
      </div>
      <div className="img-frame skeleton-frame">
        <div className="shimmer" />
      </div>
    </div>
  )
}

export default function SegmentationViewer({ result, loading, model, sample }) {
  const [overlayOn, setOverlayOn] = useState(true)
  const [opacity, setOpacity] = useState(0.55)
  const [boundaryOn, setBoundaryOn] = useState(false)
  const [mode, setMode] = useState('overlay')

  const metrics = result?.metrics
  const images = result?.images
  const isWorkstreamA = model?.workstream === 'A'

  return (
    <section className="card viewer-card" id="viewer-section">
      <div className="card-head viewer-head">
        <div>
          <div className="eyebrow">Step 03 · Segmentation visualization</div>
          <h2>Ground Truth, Model Prediction &amp; Error Map</h2>
          <p className="card-sub">
            Bốn góc nhìn đồng bộ trên cùng một patch 512 × 512. Panel Overlay cho phép bật / tắt mask và đường biên để đối chiếu với mô học thật.
          </p>
        </div>
        <div className="viewer-head-right">
          {model && (
            <span className="pill pill-model">
              {model.name} <span className="pill-ws">WS-{model.workstream}</span>
            </span>
          )}
          <Legend showVoid={isWorkstreamA} />
        </div>
      </div>

      {loading && !result ? (
        <div className="viewer-grid">
          <SkeletonPanel label="Input Image" icon={<IconImage size={16} />} />
          <SkeletonPanel label="Ground Truth" icon={<IconMask size={16} />} />
          <SkeletonPanel label="Model Prediction" icon={<IconMask size={16} />} />
          <SkeletonPanel label="Overlay / Error Map" icon={<IconLayers size={16} />} />
        </div>
      ) : !result ? (
        <div className="empty-state">Chưa có kết quả inference.</div>
      ) : (
        <>
          <div className={`viewer-grid ${loading ? 'is-loading' : ''}`}>
            <div className="panel">
              <div className="panel-head">
                <span className="panel-title"><IconImage size={16} /> Input Image</span>
                <span className="panel-badge">H&amp;E gốc</span>
              </div>
              <ImageStack base={images.input} alt="Input H&E patch" />
              <div className="panel-foot">Ảnh mô học H&amp;E ban đầu từ BCSS_512 · {sample?.institute ? `site ${sample.institute}` : ''}</div>
            </div>

            <div className="panel">
              <div className="panel-head">
                <span className="panel-title"><IconMask size={16} /> Ground Truth</span>
                <span className="panel-badge">Annotation</span>
              </div>
              <ImageStack
                base={images.input}
                baseFilter="grayscale(0.45) brightness(0.95)"
                layers={[{ src: images.gt, opacity: 0.84, key: 'gt' }]}
                alt="Ground truth mask"
              />
              <div className="panel-foot">Màu annotation phủ trên H&amp;E; vùng ignore (code 0, 7, 15) để trong suốt.</div>
            </div>

            <div className="panel">
              <div className="panel-head">
                <span className="panel-title"><IconMask size={16} /> Model Prediction</span>
                <span className="panel-badge">{model?.name}</span>
              </div>
              <ImageStack
                base={images.input}
                baseFilter="grayscale(0.55) brightness(0.9)"
                layers={[{ src: images.pred, opacity: 0.82, key: 'pred' }]}
                alt="Predicted mask"
              />
              <div className="panel-foot">
                {isWorkstreamA
                  ? 'Mask dự đoán phủ trên H&E; màu xám = lớp “undetermined” (void), tính là FN khi chấm điểm.'
                  : 'Mask dự đoán (argmax 5 lớp) phủ trên H&E đã làm mờ để dễ đối chiếu.'}
              </div>
            </div>

            <div className="panel panel-interactive">
              <div className="panel-head">
                <span className="panel-title"><IconLayers size={16} /> Overlay / Error Map</span>
                <div className="seg-control" role="tablist" aria-label="Chế độ xem panel overlay">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={mode === 'overlay'}
                    className={mode === 'overlay' ? 'active' : ''}
                    onClick={() => setMode('overlay')}
                  >
                    Overlay
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={mode === 'error'}
                    className={mode === 'error' ? 'active' : ''}
                    onClick={() => setMode('error')}
                  >
                    Error Map
                  </button>
                </div>
              </div>

              {mode === 'overlay' ? (
                <>
                  <ImageStack
                    base={images.input}
                    alt="Overlay"
                    layers={[
                      { src: images.pred, opacity: overlayOn ? opacity : 0, visible: overlayOn, key: 'pred' },
                      { src: images.boundary, opacity: boundaryOn ? 0.92 : 0, visible: boundaryOn, key: 'boundary' },
                    ]}
                  />
                  <div className="overlay-controls">
                    <Toggle checked={overlayOn} onChange={setOverlayOn} label="Prediction overlay" />
                    <Toggle checked={boundaryOn} onChange={setBoundaryOn} label="Boundary" />
                    <div className={`opacity-control ${!overlayOn ? 'disabled' : ''}`}>
                      <span className="opacity-label">Độ mờ</span>
                      <input
                        type="range"
                        min="15"
                        max="95"
                        value={Math.round(opacity * 100)}
                        onChange={(e) => setOpacity(Number(e.target.value) / 100)}
                        disabled={!overlayOn}
                        aria-label="Độ mờ overlay"
                      />
                      <span className="opacity-val mono">{Math.round(opacity * 100)}%</span>
                    </div>
                  </div>
                  <div className="panel-foot overlay-foot">
                    {overlayOn
                      ? boundaryOn
                        ? 'Đang xem mask dự đoán + đường biên trên ảnh H&E thật.'
                        : 'Bật Boundary để kiểm tra đường biên dự đoán trên ảnh H&E.'
                      : boundaryOn
                        ? 'Mask đã tắt: chỉ còn đường biên dự đoán trên ảnh H&E gốc.'
                        : 'Mask đã tắt: đang xem ảnh H&E gốc. Bật Boundary để xem đường biên.'}
                  </div>
                </>
              ) : (
                <>
                  <ImageStack
                    base={images.input}
                    baseFilter="grayscale(1) brightness(0.52) contrast(1.08)"
                    alt="Error map"
                    layers={[{ src: images.error, opacity: 1, key: 'error' }]}
                  />
                  <div className="error-summary">
                    <span className="error-chip"><IconAlert size={14} /> {fmtPct(metrics?.error_rate, 1)} pixel khác GT</span>
                    <span className="error-legend"><i /> Vùng vàng: prediction ≠ ground truth</span>
                  </div>
                  <div className="panel-foot overlay-foot">
                    Error Map tô vàng các pixel ({isWorkstreamA ? 'kể cả dự đoán void' : 'trong vùng GT hợp lệ'}) bị dự đoán sai.
                  </div>
                </>
              )}
            </div>
          </div>
          {loading && (
            <div className="viewer-refreshing"><span className="spinner small" /> Đang chạy inference...</div>
          )}
        </>
      )}
    </section>
  )
}
