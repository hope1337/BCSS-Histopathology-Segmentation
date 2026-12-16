import { fmtPct } from '../constants.js'
import { IconCheck, IconTrophy } from '../icons.jsx'

function roleTone(model) {
  const r = (model.role || '').toLowerCase()
  if (r.includes('best overall')) return 'gold'
  if (r.includes('best')) return 'teal'
  if (r.includes('foundation')) return 'violet'
  return 'slate'
}

const CHIPS = ['5-class native', '0% patient leakage', 'Official 6-hospital test']

export default function ModelPicker({ models, modelMap, selectedModel, onSelect }) {
  return (
    <section className="card picker-card" id="model-section">
      <div className="card-head">
        <div>
          <div className="eyebrow">Stage 2 · Choose model</div>
          <h2>Leak-free 5-class benchmark</h2>
          <p className="card-sub">
            Hospital-level split on BCSS_256 (Tumor, Stroma, Inflammatory, Necrosis, Other), with systematic
            ablation of loss, context, augmentation and ensembling.
          </p>
        </div>
        <div className="chip-row">
          {CHIPS.map((c) => (
            <span className="chip" key={c}>{c}</span>
          ))}
        </div>
      </div>

      <div className="model-grid">
        {models.map((mid) => {
          const m = modelMap[mid]
          if (!m) return null
          const active = selectedModel === mid
          const tone = roleTone(m)
          return (
            <button
              key={mid}
              type="button"
              className={`model-card ${active ? 'active' : ''} tone-${tone}`}
              onClick={() => onSelect(mid)}
              aria-pressed={active}
            >
              <div className="model-card-top">
                <span className={`role-badge tone-${tone}`}>
                  {tone === 'gold' || tone === 'teal' ? <IconTrophy size={13} /> : null}
                  {m.role_detail}
                </span>
                {active && (
                  <span className="selected-check" aria-label="Selected">
                    <IconCheck size={14} />
                  </span>
                )}
              </div>
              <div className="model-card-name">{m.name}</div>
              <div className="model-card-desc">{m.description}</div>
              <div className="model-card-foot">
                <div className="model-ref">
                  <div className="ref-metric">
                    <span className="ref-val">{fmtPct(m.reference.miou, 2)}</span>
                    <span className="ref-lab">mIoU · test</span>
                  </div>
                  <div className="ref-metric">
                    <span className="ref-val">{fmtPct(m.reference.mdice, 2)}</span>
                    <span className="ref-lab">mDice · test</span>
                  </div>
                </div>
                <div className="model-specs mono">
                  <span>{m.params_m} M</span>
                  <span>{m.context}</span>
                </div>
              </div>
            </button>
          )
        })}
      </div>
      <div className="picker-note">
        The mIoU / mDice on each card is the reference result on the full official test set. The metrics below are recomputed live for the selected image only.
      </div>
    </section>
  )
}
