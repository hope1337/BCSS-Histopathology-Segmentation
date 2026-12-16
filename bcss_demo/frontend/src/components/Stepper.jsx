import { IconCheck } from '../icons.jsx'

export const STAGES = [
  { id: 1, label: 'Choose image', hint: 'Pick a test patch' },
  { id: 2, label: 'Choose model', hint: 'Select a network' },
  { id: 3, label: 'Results', hint: 'Masks and metrics' },
  { id: 4, label: 'Compare', hint: 'Two models side by side' },
]

export default function Stepper({ stage, reached, onGo }) {
  return (
    <nav className="stepper" aria-label="Demo stages">
      {STAGES.map((s) => {
        const active = stage === s.id
        const done = s.id < stage
        const locked = s.id > reached
        return (
          <button
            key={s.id}
            type="button"
            className={`step ${active ? 'active' : ''} ${done ? 'done' : ''} ${locked ? 'locked' : ''}`}
            disabled={locked}
            aria-current={active ? 'step' : undefined}
            onClick={() => onGo(s.id)}
          >
            <span className="step-num">{done ? <IconCheck size={14} /> : s.id}</span>
            <span className="step-text">
              <span className="step-label">{s.label}</span>
              <span className="step-hint">{s.hint}</span>
            </span>
          </button>
        )
      })}
    </nav>
  )
}
