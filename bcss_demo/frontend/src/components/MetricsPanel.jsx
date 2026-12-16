import { CLASS_META, fmtMs, fmtPct } from '../constants.js'
import { IconChart, IconClock, IconInfo, IconSpark } from '../icons.jsx'

function StatCard({ label, value, sub, tone = 'teal', icon }) {
  return (
    <div className={`stat-card stat-${tone}`}>
      <div className="stat-top">
        <span className="stat-label">{label}</span>
        {icon}
      </div>
      <div className="stat-value">{value}</div>
      <div className="stat-sub">{sub}</div>
    </div>
  )
}

function ClassBars({ perClass }) {
  return (
    <div className="class-bars">
      <div className="bars-head">
        <span>Per-class · current image</span>
        <div className="bars-legend">
          <span><i style={{ background: '#0f766e' }} /> IoU</span>
          <span><i style={{ background: '#6366f1' }} /> Dice</span>
        </div>
      </div>
      {CLASS_META.map((c) => {
        const row = perClass?.[c.key]
        const iou = row?.present ? row.iou : null
        const dice = row?.present ? row.dice : null
        return (
          <div className="bar-row" key={c.key}>
            <div className="bar-label">
              <i className="class-dot" style={{ background: c.color }} />
              <span>{c.label}</span>
            </div>
            {row?.present ? (
              <div className="bar-tracks">
                <div className="bar-line">
                  <div className="bar-fill bar-iou" style={{ width: `${Math.max((iou || 0) * 100, 0)}%` }} />
                  <span className="bar-val">{fmtPct(iou, 1)}</span>
                </div>
                <div className="bar-line">
                  <div className="bar-fill bar-dice" style={{ width: `${Math.max((dice || 0) * 100, 0)}%` }} />
                  <span className="bar-val">{fmtPct(dice, 1)}</span>
                </div>
              </div>
            ) : (
              <div className="bar-absent">This class is not in the ground truth of this image</div>
            )}
          </div>
        )
      })}
    </div>
  )
}

function MetricsSkeleton() {
  return (
    <div className="metrics-skeleton">
      <div className="stat-grid">
        {[0, 1, 2, 3].map((i) => (
          <div className="stat-card skeleton-card" key={i}>
            <div className="shimmer-line w40" />
            <div className="shimmer-line w70 tall" />
            <div className="shimmer-line w50" />
          </div>
        ))}
      </div>
    </div>
  )
}

export default function MetricsPanel({ result, loading, model }) {
  const m = result?.metrics
  const pc = m?.per_class || {}
  const ref = model?.reference

  return (
    <section className="card metrics-card" id="metrics-section">
      <div className="card-head">
        <div>
          <div className="eyebrow">Step 04 · Performance metrics</div>
          <h2>Evaluation on the selected image</h2>
          <p className="card-sub">
            The metrics below are computed directly from this image's prediction. Macro average over the classes present in the patch's ground truth.
          </p>
        </div>
        {model && (
          <span className="pill pill-model">
            {model.name} <span className="pill-ws">WS-{model.workstream}</span>
          </span>
        )}
      </div>

      {!m && loading ? (
        <MetricsSkeleton />
      ) : !m ? (
        <div className="empty-state">No metrics yet.</div>
      ) : (
        <>
          <div className="stat-grid">
            <StatCard
              label="Mean IoU"
              value={fmtPct(m.miou, 2)}
              sub={`Macro over ${m.n_present_classes}/5 classes in image`}
              tone="teal"
              icon={<IconChart size={18} />}
            />
            <StatCard
              label="Mean Dice"
              value={fmtPct(m.mdice, 2)}
              sub="Mean Dice over classes"
              tone="indigo"
              icon={<IconSpark size={17} />}
            />
            <StatCard
              label="Pixel Accuracy"
              value={fmtPct(m.pixel_acc, 2)}
              sub={`${m.valid_px.toLocaleString('en-US')} valid pixels`}
              tone="emerald"
              icon={<IconChart size={18} />}
            />
            <StatCard
              label="Inference Time"
              value={fmtMs(result.inference_ms)}
              sub="Measured for this image · GPU"
              tone="amber"
              icon={<IconClock size={18} />}
            />
          </div>

          <div className="metrics-note">
            <IconInfo size={15} />
            <span>
              This is a per-image result, not the aggregate test-set score.
              {model?.workstream === 'A' && m.void_pct > 0.0001 && (
                <> Predictions of the “undetermined” class make up <b>{fmtPct(m.void_pct / 100, 2)}</b> of pixels and count as false negatives.</>
              )}
            </span>
          </div>

          <div className="metrics-grid">
            <div className="table-card">
              <div className="table-title">Per-class metrics · current image</div>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Class</th>
                      <th className="num">IoU</th>
                      <th className="num">Dice</th>
                      <th className="num">Precision</th>
                      <th className="num">Recall</th>
                      <th className="num">GT share</th>
                    </tr>
                  </thead>
                  <tbody>
                    {CLASS_META.map((c) => {
                      const row = pc[c.key]
                      const present = row?.present
                      return (
                        <tr key={c.key} className={!present ? 'row-absent' : ''}>
                          <td>
                            <span className="class-cell">
                              <i className="class-dot" style={{ background: c.color }} />
                              <span>{c.label}</span>
                            </span>
                          </td>
                          <td className="num strong">{present ? fmtPct(row.iou, 1) : '-'}</td>
                          <td className="num strong">{present ? fmtPct(row.dice, 1) : '-'}</td>
                          <td className="num">{present ? fmtPct(row.precision, 1) : '-'}</td>
                          <td className="num">{present ? fmtPct(row.recall, 1) : '-'}</td>
                          <td className="num">{present ? fmtPct(row.support_pct / 100, 1) : '0%'}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
              {m.n_present_classes < 5 && (
                <div className="table-foot">A class shown as “-” is absent from this patch's GT and is excluded from the macro average.</div>
              )}
            </div>

            <div className="chart-card">
              <ClassBars perClass={pc} />
            </div>
          </div>

          {m.top_confusions?.length > 0 && (
            <div className="confusion-strip">
              <div className="confusion-title"><IconInfo size={15} /> Top confusions on this image (% of valid pixels)</div>
              <div className="confusion-chips">
                {m.top_confusions.slice(0, 4).map((c, i) => (
                  <span className="confusion-chip" key={i}>
                    <b>{c.gt}</b> <span className="arrow">→</span> <b>{c.pred}</b>
                    <em>{c.pct.toFixed(1)}%</em>
                  </span>
                ))}
              </div>
            </div>
          )}
        </>
      )}

      {ref && (
        <div className="reference-box">
          <div className="reference-head">
            <span className="ref-tag">Reference · full test set</span>
            <span className="ref-scope">{ref.scope} · {ref.protocol}</span>
          </div>
          <div className="reference-main">
            <div className="ref-big">
              <b>{fmtPct(ref.miou, 2)}</b>
              <span>mIoU</span>
            </div>
            <div className="ref-big">
              <b>{fmtPct(ref.mdice, 2)}</b>
              <span>mDice</span>
            </div>
            <div className="ref-classes">
              {CLASS_META.map((c) => (
                <span key={c.key} className="ref-class-item">
                  <i className="class-dot" style={{ background: c.color }} />
                  {c.label} <b>{fmtPct(ref.per_class_iou[c.key], 1)}</b>
                </span>
              ))}
            </div>
          </div>
          <div className="reference-note">
            This block shows the model's published score on the full official test set. It is shown for reference and is not the result for the image being viewed.
          </div>
        </div>
      )}
    </section>
  )
}
