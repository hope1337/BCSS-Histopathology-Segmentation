import { useEffect, useMemo, useRef, useState } from 'react'
import SampleSelector from './components/SampleSelector.jsx'
import ModelPicker from './components/ModelPicker.jsx'
import SegmentationViewer from './components/SegmentationViewer.jsx'
import MetricsPanel from './components/MetricsPanel.jsx'
import ComparisonPanel from './components/ComparisonPanel.jsx'
import { IconAlert, IconCpu, IconFlask } from './icons.jsx'

async function getJSON(url, opts) {
  const res = await fetch(url, opts)
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const j = await res.json()
      if (j?.detail) detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch (_) {}
    throw new Error(detail)
  }
  return res.json()
}

function postJSON(url, body) {
  return getJSON(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
}

function BootScreen({ health, meta, samples, slow, bootError }) {
  const steps = [
    { label: 'Kết nối FastAPI backend', done: !!meta && !!samples, active: !meta || !samples },
    { label: 'Nạp checkpoint Workstream A + B', done: health.ready, active: !!meta && !!samples && !health.ready && health.status !== 'error' },
    { label: 'Warm-up CUDA & sẵn sàng inference', done: health.ready, active: false },
  ]
  const isError = health.status === 'error' || !!bootError
  return (
    <div className="boot-screen">
      <div className="boot-card">
        <div className="boot-logo"><IconFlask size={30} /></div>
        <div className="boot-eyebrow">BCSS Segmentation Studio</div>
        <h1>Đang chuẩn bị phòng demo</h1>
        <p className="boot-sub">
          Hệ thống đang nạp checkpoint thật của cả hai workstream và warm-up GPU. Lần khởi động đầu tiên mất khoảng 20 giây.
        </p>
        <div className="boot-steps">
          {steps.map((s, i) => (
            <div key={i} className={`boot-step ${s.done ? 'done' : ''} ${s.active ? 'active' : ''}`}>
              <span className="boot-step-icon">
                {s.done ? '✓' : s.active ? <span className="spinner small" /> : i + 1}
              </span>
              <span>{s.label}</span>
            </div>
          ))}
        </div>
        {isError && (
          <div className="boot-error">
            <IconAlert size={16} />
            <div>
              <b>Không khởi động được backend.</b>
              <div>{bootError || health.error || 'Kiểm tra cửa sổ chạy FastAPI.'}</div>
            </div>
          </div>
        )}
        {!isError && slow && (
          <div className="boot-slow">
            Đang mất nhiều thời gian hơn dự kiến. Hãy chắc chắn backend đang chạy bằng <code>start_demo.bat</code> hoặc
            <code> uvicorn app:app --port 8000</code>.
          </div>
        )}
      </div>
    </div>
  )
}

export default function App() {
  const [health, setHealth] = useState({ ready: false, status: 'loading', error: null })
  const [meta, setMeta] = useState(null)
  const [samples, setSamples] = useState(null)
  const [bootError, setBootError] = useState(null)
  const [slow, setSlow] = useState(false)

  const [tab, setTab] = useState('A')
  const [selectedByTab, setSelectedByTab] = useState({ A: 'segformer_b2', B: 'ensemble_c' })
  const [sampleIdx, setSampleIdx] = useState(0)

  const [single, setSingle] = useState({ status: 'idle', data: null, error: null })
  const [pair, setPair] = useState({ a: 'unet_r34_b', b: 'ensemble_c' })
  const [compare, setCompare] = useState({ status: 'idle', data: null, error: null })

  const singleSeq = useRef(0)
  const compareSeq = useRef(0)

  useEffect(() => {
    let alive = true
    Promise.all([getJSON('/api/models'), getJSON('/api/samples')])
      .then(([m, s]) => {
        if (!alive) return
        setMeta(m)
        setSamples(s)
      })
      .catch((e) => {
        if (alive) setBootError(`Không gọi được API: ${e.message}`)
      })
    return () => { alive = false }
  }, [])

  useEffect(() => {
    let stop = false
    let timer = null
    let first = true
    const poll = async () => {
      try {
        const h = await getJSON('/api/health')
        if (stop) return
        setHealth(h)
        if (h.ready) return
      } catch (e) {
        if (!stop && first) setBootError(`Không kết nối được backend: ${e.message}`)
      }
      first = false
      if (!stop) timer = setTimeout(poll, 700)
    }
    poll()
    const slowTimer = setTimeout(() => setSlow(true), 12000)
    return () => { stop = true; clearTimeout(timer); clearTimeout(slowTimer) }
  }, [])

  const sampleList = samples?.samples || []
  const sample = sampleList[sampleIdx] || null
  const selectedModel = selectedByTab[tab]
  const modelMap = meta?.model_map || {}

  useEffect(() => {
    if (!health.ready || !meta || !sample) return
    const seq = ++singleSeq.current
    setSingle((prev) => {
      const keep = prev.data && prev.data.sample_id === sample.id && prev.data.model_id === selectedModel ? prev.data : null
      return { status: 'loading', data: keep, error: null }
    })
    postJSON('/api/infer', { sample_id: sample.id, model_id: selectedModel })
      .then((d) => {
        if (seq === singleSeq.current) setSingle({ status: 'success', data: d, error: null })
      })
      .catch((e) => {
        if (seq === singleSeq.current) setSingle((prev) => ({ ...prev, status: 'error', error: e.message }))
      })
  }, [health.ready, meta, sample?.id, selectedModel])

  useEffect(() => {
    if (!health.ready || !meta || !sample) return
    const seq = ++compareSeq.current
    setCompare((prev) => {
      const keep =
        prev.data && prev.data.sample_id === sample.id && prev.data.a.model_id === pair.a && prev.data.b.model_id === pair.b
          ? prev.data
          : null
      return { status: 'loading', data: keep, error: null }
    })
    postJSON('/api/compare', { sample_id: sample.id, model_a: pair.a, model_b: pair.b })
      .then((d) => {
        if (seq === compareSeq.current) setCompare({ status: 'success', data: d, error: null })
      })
      .catch((e) => {
        if (seq === compareSeq.current) setCompare((prev) => ({ ...prev, status: 'error', error: e.message }))
      })
  }, [health.ready, meta, sample?.id, pair.a, pair.b])

  const freshSingle =
    single.data && sample && single.data.sample_id === sample.id && single.data.model_id === selectedModel ? single.data : null
  const freshCompare =
    compare.data && sample && compare.data.sample_id === sample.id && compare.data.a.model_id === pair.a && compare.data.b.model_id === pair.b
      ? compare.data
      : null

  const singleLoading = single.status === 'loading' || (!freshSingle && !single.error && !!sample && health.ready)
  const compareLoading = compare.status === 'loading' || (!freshCompare && !compare.error && !!sample && health.ready)

  const tabMeta = meta?.tabs?.[tab]
  const tabModelsText = useMemo(() => {
    if (!meta || !tabMeta) return ''
    return tabMeta.models.map((mid) => meta.model_map[mid].name).join(' · ')
  }, [meta, tabMeta])

  if (!health.ready || !meta || !samples) {
    return <BootScreen health={health} meta={meta} samples={samples} slow={slow} bootError={bootError} />
  }

  if (!sampleList.length) {
    return (
      <BootScreen
        health={health}
        meta={meta}
        samples={samples}
        slow={false}
        bootError={samples?.error || 'demo_samples.json chưa có dữ liệu. Hãy chạy prepare_samples.py.'}
      />
    )
  }

  return (
    <div className="app">
      <header className="hero">
        <div className="hero-bg" aria-hidden="true" />
        <div className="hero-inner">
          <div className="hero-top">
            <div className="brand">
              <span className="brand-logo"><IconFlask size={24} /></span>
              <div>
                <div className="brand-name">BCSS Segmentation Studio</div>
                <div className="brand-sub">Breast Cancer Semantic Segmentation · Interactive Model Demo</div>
              </div>
            </div>
            <div className="status-pill">
              <span className="status-dot" />
              Models ready <span className="status-sep">·</span> <IconCpu size={14} /> {health.device === 'cuda' ? 'CUDA GPU' : health.device}
              {health.load_seconds ? <span className="status-sep">·</span> : null}
              {health.load_seconds ? `load ${health.load_seconds}s` : null}
            </div>
          </div>

          <div className="hero-main">
            <div>
              <div className="hero-eyebrow">BCSS official test set · 45 cases · 6 unseen hospitals</div>
              <h1>Nhìn thấy model nhận diện mô ung thư như thế nào</h1>
              <p className="hero-lead">
                Chọn một patch H&amp;E từ official test set, chọn model của một trong hai workstream, rồi đối chiếu
                Input, Ground Truth, Prediction và Error Map cùng các metrics được tính trực tiếp trên ảnh đó.
              </p>
            </div>
            <div className="hero-stats">
              <div><b>2</b><span>workstreams</span></div>
              <div><b>6</b><span>model variants</span></div>
              <div><b>50</b><span>demo samples</span></div>
              <div><b>5</b><span>tissue classes</span></div>
            </div>
          </div>

          <div className="tab-row" role="tablist" aria-label="Chọn workstream">
            {['A', 'B'].map((id) => {
              const t = meta.tabs[id]
              const active = tab === id
              return (
                <button
                  key={id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  className={`tab-card ${active ? 'active' : ''}`}
                  onClick={() => setTab(id)}
                >
                  <div className="tab-card-top">
                    <span className="tab-id">Workstream {id}</span>
                    <span className="tab-repo mono">{t.repo}</span>
                  </div>
                  <div className="tab-title">{t.headline || t.name}</div>
                  <div className="tab-tagline">{t.tagline}</div>
                  <div className="tab-models">{t.models.map((mid) => meta.model_map[mid].name).join(' · ')}</div>
                </button>
              )
            })}
          </div>
        </div>
      </header>

      <main className="page">
        <SampleSelector data={samples} index={sampleIdx} onChange={setSampleIdx} />

        <ModelPicker
          tabMeta={tabMeta}
          modelMap={modelMap}
          selectedModel={selectedModel}
          onSelect={(mid) => setSelectedByTab((prev) => ({ ...prev, [tab]: mid }))}
        />

        {single.error && !freshSingle && (
          <div className="error-box"><IconAlert size={16} /> Inference lỗi: {single.error}</div>
        )}

        <SegmentationViewer
          result={freshSingle}
          loading={singleLoading}
          model={freshSingle?.model || modelMap[selectedModel]}
          sample={sample}
        />

        <MetricsPanel
          result={freshSingle}
          loading={singleLoading}
          model={freshSingle?.model || modelMap[selectedModel]}
        />

        <ComparisonPanel
          meta={meta}
          sample={sample}
          a={pair.a}
          b={pair.b}
          setA={(v) => setPair((p) => ({ ...p, a: v }))}
          setB={(v) => setPair((p) => ({ ...p, b: v }))}
          data={freshCompare}
          loading={compareLoading}
          error={compare.error}
        />
      </main>

      <footer className="footer">
        <div>
          <b>BCSS Segmentation Studio</b> · FastAPI backend + React/Vite frontend · inference thật trên checkpoint của cả hai workstream.
        </div>
        <div className="footer-sub">
          Tham chiếu số liệu: BCSS_Combined_Study_Report.md · Test set: BCSS_512/val_512 (2,280 patch hợp lệ, 45 case, 6 site E2, EW, GM, LL, OL, S3).
        </div>
      </footer>
    </div>
  )
}
