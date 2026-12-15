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
        <span>Per-class · ảnh hiện tại</span>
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
              <div className="bar-absent">Không có lớp này trong ground truth của ảnh</div>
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
          <h2>Đánh giá trên chính ảnh đang chọn</h2>
          <p className="card-sub">
            Các chỉ số dưới đây được tính trực tiếp từ prediction của ảnh này. Macro average trên các lớp có xuất hiện trong ground truth của patch.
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
        <div className="empty-state">Chưa có metrics.</div>
      ) : (
        <>
          <div className="stat-grid">
            <StatCard
              label="Mean IoU"
              value={fmtPct(m.miou, 2)}
              sub={`Macro trên ${m.n_present_classes}/5 lớp có trong ảnh`}
              tone="teal"
              icon={<IconChart size={18} />}
            />
            <StatCard
              label="Mean Dice"
              value={fmtPct(m.mdice, 2)}
              sub="Trung bình Dice theo lớp"
              tone="indigo"
              icon={<IconSpark size={17} />}
            />
            <StatCard
              label="Pixel Accuracy"
              value={fmtPct(m.pixel_acc, 2)}
              sub={`${m.valid_px.toLocaleString('vi-VN')} pixel hợp lệ`}
              tone="emerald"
              icon={<IconChart size={18} />}
            />
            <StatCard
              label="Inference Time"
              value={fmtMs(result.inference_ms)}
              sub="Đo thực tế cho ảnh này · GPU"
              tone="amber"
              icon={<IconClock size={18} />}
            />
          </div>

          <div className="metrics-note">
            <IconInfo size={15} />
            <span>
              Đây là kết quả per-image, không phải điểm tổng hợp của test set.
              {model?.workstream === 'A' && m.void_pct > 0.0001 && (
                <> Dự đoán lớp “undetermined” chiếm <b>{fmtPct(m.void_pct / 100, 2)}</b> pixel và được tính là false negative.</>
              )}
            </span>
          </div>

          <div className="metrics-grid">
            <div className="table-card">
              <div className="table-title">Per-class metrics · ảnh hiện tại</div>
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
                              <span className="class-vi">{c.vi}</span>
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
                <div className="table-foot">Lớp “-” không xuất hiện trong GT của patch này nên không được đưa vào macro average.</div>
              )}
            </div>

            <div className="chart-card">
              <ClassBars perClass={pc} />
            </div>
          </div>

          {m.top_confusions?.length > 0 && (
            <div className="confusion-strip">
              <div className="confusion-title"><IconInfo size={15} /> Nhầm lẫn nổi bật trên ảnh này (% tổng pixel hợp lệ)</div>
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
            <span className="ref-tag">Reference · toàn bộ test set</span>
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
            Khối này là số công bố của model trên toàn bộ official test set, đặt riêng để đối chiếu và không dùng làm kết quả của ảnh đang xem.
          </div>
        </div>
      )}
    </section>
  )
}
