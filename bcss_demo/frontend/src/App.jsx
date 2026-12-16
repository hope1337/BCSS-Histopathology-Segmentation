import { useEffect, useRef, useState } from 'react'
import SampleSelector from './components/SampleSelector.jsx'
import ModelPicker from './components/ModelPicker.jsx'
import SegmentationViewer from './components/SegmentationViewer.jsx'
import MetricsPanel from './components/MetricsPanel.jsx'
import ComparisonPanel from './components/ComparisonPanel.jsx'
import Stepper from './components/Stepper.jsx'
import StageNav from './components/StageNav.jsx'
import SelectionBar from './components/SelectionBar.jsx'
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
    { label: 'Connect to FastAPI backend', done: !!meta && !!samples, active: !meta || !samples },
    { label: 'Load model checkpoints', done: health.ready, active: !!meta && !!samples && !health.ready && health.status !== 'error' },
    { label: 'Warm up CUDA and get ready for inference', done: health.ready, active: false },
  ]
  const isError = health.status === 'error' || !!bootError
  return (
    <div className="boot-screen">
      <div className="boot-card">
        <div className="boot-logo"><IconFlask size={30} /></div>
        <div className="boot-eyebrow">BCSS Segmentation Studio</div>
        <h1>Preparing the demo</h1>
        <p className="boot-sub">
          The system is loading the real model checkpoints and warming up the GPU. The first start takes about 20 seconds.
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
              <b>The backend could not start.</b>
              <div>{bootError || health.error || 'Check the window running FastAPI.'}</div>
            </div>
          </div>
        )}
        {!isError && slow && (
          <div className="boot-slow">
            This is taking longer than expected. Make sure the backend is running via <code>start_demo.bat</code> or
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

  const [selectedModel, setSelectedModel] = useState('ensemble_c')
  const [stage, setStage] = useState(1)
  const [reached, setReached] = useState(1)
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
        if (alive) setBootError(`Could not call the API: ${e.message}`)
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
        if (!stop && first) setBootError(`Could not connect to the backend: ${e.message}`)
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
  const modelMap = meta?.model_map || {}

  useEffect(() => {
    if (stage !== 3 || !health.ready || !meta || !sample) return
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
  }, [stage, health.ready, meta, sample?.id, selectedModel])

  useEffect(() => {
    if (stage !== 4 || !health.ready || !meta || !sample) return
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
  }, [stage, health.ready, meta, sample?.id, pair.a, pair.b])

  const freshSingle =
    single.data && sample && single.data.sample_id === sample.id && single.data.model_id === selectedModel ? single.data : null
  const freshCompare =
    compare.data && sample && compare.data.sample_id === sample.id && compare.data.a.model_id === pair.a && compare.data.b.model_id === pair.b
      ? compare.data
      : null

  const singleLoading = single.status === 'loading' || (!freshSingle && !single.error && !!sample && health.ready)
  const compareLoading = compare.status === 'loading' || (!freshCompare && !compare.error && !!sample && health.ready)

  const goStage = (n) => {
    setStage(n)
    setReached((r) => Math.max(r, n))
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }
  const modelIds = meta ? meta.models.map((m) => m.id) : []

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
        bootError={samples?.error || 'demo_samples.json has no data. Run prepare_samples.py.'}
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

          <Stepper stage={stage} reached={reached} onGo={goStage} />
        </div>
      </header>

      <main className="page">
        {stage > 1 && (
          <SelectionBar
            sample={sample}
            sampleIndex={sampleIdx}
            total={sampleList.length}
            models={modelIds}
            modelMap={modelMap}
            selectedModel={selectedModel}
            onModel={setSelectedModel}
            onSample={setSampleIdx}
            onEditImage={() => goStage(1)}
            onEditModel={() => goStage(2)}
            quick={stage === 3}
            showModel={stage !== 4}
          />
        )}

        {stage === 1 && (
          <>
            <SampleSelector data={samples} index={sampleIdx} onChange={setSampleIdx} />
            <StageNav onNext={() => goStage(2)} nextLabel="Next: choose model" />
          </>
        )}

        {stage === 2 && (
          <>
            <ModelPicker
              models={modelIds}
              modelMap={modelMap}
              selectedModel={selectedModel}
              onSelect={setSelectedModel}
            />
            <StageNav
              onBack={() => goStage(1)}
              backLabel="Back: choose image"
              onNext={() => goStage(3)}
              nextLabel="Run segmentation"
            />
          </>
        )}

        {stage === 3 && (
          <>
            {single.error && !freshSingle && (
              <div className="error-box"><IconAlert size={16} /> Inference error: {single.error}</div>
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
            <StageNav
              onBack={() => goStage(2)}
              backLabel="Back: choose model"
              onNext={() => goStage(4)}
              nextLabel="Next: compare models"
            />
          </>
        )}

        {stage === 4 && (
          <>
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
            <StageNav onBack={() => goStage(3)} backLabel="Back: results" />
          </>
        )}
      </main>

      <footer className="footer">
        <div>
          <b>BCSS Segmentation Studio</b> · FastAPI backend + React/Vite frontend · live inference on the demo checkpoints.
        </div>
        <div className="footer-sub">
          Reference figures: BCSS_Combined_Study_Report.md · Test set: BCSS_512/val_512 (2,280 valid patches, 45 cases, 6 sites E2, EW, GM, LL, OL, S3).
        </div>
      </footer>
    </div>
  )
}
