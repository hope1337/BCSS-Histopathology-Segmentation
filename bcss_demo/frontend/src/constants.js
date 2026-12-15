export const CLASS_META = [
  { key: 'tumor', label: 'Tumor', vi: 'Ung thư', color: '#dc2626', soft: '#fee2e2' },
  { key: 'stroma', label: 'Stroma', vi: 'Mô đệm', color: '#10b981', soft: '#d1fae5' },
  { key: 'inflammatory', label: 'Inflammatory', vi: 'Viêm', color: '#2563eb', soft: '#dbeafe' },
  { key: 'necrosis', label: 'Necrosis', vi: 'Hoại tử', color: '#f59e0b', soft: '#fef3c7' },
  { key: 'other', label: 'Other', vi: 'Khác', color: '#ec4899', soft: '#fce7f3' },
]

export const VOID_META = { color: '#6b7280', label: 'Undetermined (void)' }

export const CLASS_COLOR = Object.fromEntries(CLASS_META.map((c) => [c.key, c.color]))

export function fmtPct(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(v)) return '-'
  return `${(v * 100).toFixed(digits)}%`
}

export function fmtDeltaPct(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(v)) return '-'
  const s = (v * 100).toFixed(digits)
  return `${v > 0 ? '+' : ''}${s}%`
}

export function fmtMs(ms) {
  if (ms === null || ms === undefined) return '-'
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`
  return `${Math.round(ms)} ms`
}

export function shortFilename(fn) {
  if (!fn) return ''
  const base = fn.replace(/\.png$/, '')
  const m = base.match(/^(TCGA-[A-Z0-9]+-[A-Z0-9]+-[^_]+)_xmin(\d+)_ymin(\d+)_MPP-([^_]+)_(\d+)_(\d+)_size512$/)
  if (!m) return base
  return {
    slide: m[1],
    coords: `x${m[2]} · y${m[3]} · (${m[5]}, ${m[6]})`,
    mpp: m[4].replace('_', '.'),
  }
}

export function workstreamLabel(ws) {
  return ws === 'A' ? 'Workstream A' : 'Workstream B'
}
