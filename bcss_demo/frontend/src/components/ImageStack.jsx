export default function ImageStack({ base, baseFilter, layers = [], background = '#0b1220', alt = '', className = '' }) {
  return (
    <div className={`img-frame ${className}`} style={{ background }}>
      {base ? (
        <img
          src={base}
          alt={alt || 'input'}
          className="img-layer"
          style={baseFilter ? { filter: baseFilter } : undefined}
          draggable={false}
        />
      ) : (
        <div className="img-empty" />
      )}
      {layers
        .filter((l) => l && l.src && l.visible !== false)
        .map((l, i) => (
          <img
            key={`${l.key || i}-${l.src}`}
            src={l.src}
            alt={l.alt || ''}
            className={`img-layer img-overlay-layer ${l.className || ''}`}
            style={{ opacity: l.opacity ?? 1 }}
            draggable={false}
          />
        ))}
    </div>
  )
}
