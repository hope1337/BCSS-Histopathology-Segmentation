import { IconChevron } from '../icons.jsx'
import { shortFilename } from '../constants.js'

// Compact summary of the current choices. On the Results stage it also lets the
// presenter flip between models and images without going back to stages 1-2.
export default function SelectionBar({ sample, sampleIndex, total, models, modelMap, selectedModel, onModel, onSample, onEditImage, onEditModel, quick, showModel = true }) {
  const parsed = shortFilename(sample?.filename)
  const go = (n) => onSample(Math.max(0, Math.min(total - 1, n)))
  return (
    <div className="selection-bar">
      <div className="sel-item">
        <span className="sel-label">Image</span>
        <span className="sel-value">
          #{String(sampleIndex + 1).padStart(2, '0')} <span className="sel-sub mono">{parsed.slide}</span>
        </span>
        {quick ? (
          <span className="sel-arrows">
            <button type="button" aria-label="Previous image" disabled={sampleIndex === 0} onClick={() => go(sampleIndex - 1)}>
              <IconChevron dir="left" size={15} />
            </button>
            <button type="button" aria-label="Next image" disabled={sampleIndex >= total - 1} onClick={() => go(sampleIndex + 1)}>
              <IconChevron dir="right" size={15} />
            </button>
          </span>
        ) : null}
        <button type="button" className="sel-change" onClick={onEditImage}>Change</button>
      </div>
      {showModel && (
      <div className="sel-item">
        <span className="sel-label">Model</span>
        {quick ? (
          <span className="sel-seg" role="group" aria-label="Switch model">
            {models.map((mid) => (
              <button
                key={mid}
                type="button"
                className={selectedModel === mid ? 'on' : ''}
                aria-pressed={selectedModel === mid}
                title={modelMap[mid]?.role_detail ? `${modelMap[mid].name} · ${modelMap[mid].role_detail}` : modelMap[mid]?.name}
                onClick={() => onModel(mid)}
              >
                {modelMap[mid]?.name}
              </button>
            ))}
          </span>
        ) : (
          <span className="sel-value">{modelMap[selectedModel]?.name}</span>
        )}
        {!quick && <button type="button" className="sel-change" onClick={onEditModel}>Change</button>}
      </div>
      )}
    </div>
  )
}
