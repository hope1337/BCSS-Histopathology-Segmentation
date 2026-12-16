import { IconChevron } from '../icons.jsx'

export default function StageNav({ onBack, onNext, backLabel, nextLabel }) {
  return (
    <div className="stage-nav">
      {onBack ? (
        <button type="button" className="btn-secondary" onClick={onBack}>
          <IconChevron dir="left" size={16} /> {backLabel}
        </button>
      ) : <span />}
      {onNext ? (
        <button type="button" className="btn-primary" onClick={onNext}>
          {nextLabel} <IconChevron dir="right" size={16} />
        </button>
      ) : <span />}
    </div>
  )
}
