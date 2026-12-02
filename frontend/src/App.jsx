import { useEffect, useMemo, useState } from "react";

const STAGE1_EXAMPLE = {
  sex: "female", menopaus: 1, agegrp: 7, density: 3, race: 1, Hispanic: 0,
  bmi: 2, agefirst: 0, nrelbc: 1, brstproc: 0, lastmamm: 0, surgmeno: 0, hrt: 0,
};

const EXAMPLES = {
  malignant: {
    radius_mean: 17.99, texture_mean: 10.38, perimeter_mean: 122.8, area_mean: 1001.0,
    smoothness_mean: 0.1184, compactness_mean: 0.2776, concavity_mean: 0.3001,
    concave_points_mean: 0.1471, symmetry_mean: 0.2419, fractal_dimension_mean: 0.07871,
    radius_se: 1.095, texture_se: 0.9053, perimeter_se: 8.589, area_se: 153.4,
    smoothness_se: 0.006399, compactness_se: 0.04904, concavity_se: 0.05373,
    concave_points_se: 0.01587, symmetry_se: 0.03003, fractal_dimension_se: 0.006193,
    radius_worst: 25.38, texture_worst: 17.33, perimeter_worst: 184.6, area_worst: 2019.0,
    smoothness_worst: 0.1622, compactness_worst: 0.6656, concavity_worst: 0.7119,
    concave_points_worst: 0.2654, symmetry_worst: 0.4601, fractal_dimension_worst: 0.1189,
  },
  benign: {
    radius_mean: 13.54, texture_mean: 14.36, perimeter_mean: 87.46, area_mean: 566.3,
    smoothness_mean: 0.09779, compactness_mean: 0.08129, concavity_mean: 0.06664,
    concave_points_mean: 0.04781, symmetry_mean: 0.1885, fractal_dimension_mean: 0.05766,
    radius_se: 0.2699, texture_se: 0.7886, perimeter_se: 2.058, area_se: 23.56,
    smoothness_se: 0.008462, compactness_se: 0.0146, concavity_se: 0.02387,
    concave_points_se: 0.01315, symmetry_se: 0.0198, fractal_dimension_se: 0.0023,
    radius_worst: 15.11, texture_worst: 19.26, perimeter_worst: 99.7, area_worst: 711.2,
    smoothness_worst: 0.144, compactness_worst: 0.1773, concavity_worst: 0.239,
    concave_points_worst: 0.1288, symmetry_worst: 0.2977, fractal_dimension_worst: 0.07259,
  },
};

async function api(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw { detail: "Could not reach the API. Make sure the FastAPI server is running on port 8000." };
  }
  const data = await response.json().catch(() => ({ detail: `Unexpected server response (${response.status}).` }));
  if (!response.ok) throw data;
  return data;
}

function Icon({ name, size = 20 }) {
  const common = { width: size, height: size, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.7, strokeLinecap: "round", strokeLinejoin: "round", "aria-hidden": true };
  if (name === "flower") return <svg {...common}><path d="M12 12c-3-1-3-5 0-6 3 1 3 5 0 6Z"/><path d="M12 12c1-3 5-3 6 0-1 3-5 3-6 0Z"/><path d="M12 12c3 1 3 5 0 6-3-1-3-5 0-6Z"/><path d="M12 12c-1 3-5 3-6 0 1-3 5-3 6 0Z"/><circle cx="12" cy="12" r="1.3"/></svg>;
  if (name === "arrow") return <svg {...common}><path d="M5 12h14M13 6l6 6-6 6"/></svg>;
  if (name === "upload") return <svg {...common}><path d="M12 16V4m0 0L7 9m5-5 5 5"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg>;
  if (name === "check") return <svg {...common}><path d="m5 12 4 4L19 6"/></svg>;
  if (name === "shield") return <svg {...common}><path d="M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11Z"/><path d="m9 12 2 2 4-4"/></svg>;
  return <svg {...common}><circle cx="12" cy="12" r="9"/><path d="M12 8v4m0 4h.01"/></svg>;
}

function ErrorNotice({ error }) {
  if (!error) return null;
  const details = error.errors?.map((item) => `${item.field}: ${item.message}`) ?? [];
  return <div className="notice notice-error" role="alert"><Icon name="info" /><div><strong>{error.detail || "Something went wrong."}</strong>{details.length > 0 && <ul>{details.map((item) => <li key={item}>{item}</li>)}</ul>}</div></div>;
}

function ResultCard({ result }) {
  if (!result) return null;
  const percent = Math.max(0, Math.min(100, result.probability * 100));
  const band = result.confidence_band === "high" ? "Higher confidence" : result.confidence_band === "borderline" ? "Borderline" : "Review needed";
  return <section className="result-card" aria-live="polite">
    <div className="result-heading"><div><span className="eyebrow">Model output</span><h3>{result.flag.replaceAll("_", " ").toLowerCase()}</h3></div><span className={`confidence confidence-${result.confidence_band}`}>{band}</span></div>
    <div className="score-row"><div className="score-number">{percent.toFixed(1)}<small>%</small></div><div className="score-info"><div className="score-track"><span style={{ width: `${percent}%` }} /></div><p>Model score {percent.toFixed(2)}% <span>·</span> Cutoff {(result.threshold * 100).toFixed(2)}%</p><small>This score is not the patient’s chance of having cancer.</small></div></div>
    {result.warnings?.length > 0 && <div className="result-warnings"><strong>Review notes</strong><ul>{result.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul></div>}
    {result.top_drivers?.length > 0 && <details className="drivers"><summary>What influenced this result <span>{result.top_drivers.length} factors</span></summary><div className="driver-list">{result.top_drivers.map((driver, index) => <div className="driver-row" key={`${driver.feature}-${index}`}><span>{driver.question || driver.feature.replaceAll("_", " ")}</span><strong>{driver.answer ?? driver.value ?? "—"}</strong><small>{driver.direction}</small></div>)}</div></details>}
    <p className="result-disclaimer"><Icon name="shield" size={16} /> {result.model_version} · {result.disclaimer}</p>
  </section>;
}

function StepHeader({ number, eyebrow, title, subtitle, status }) {
  return <div className="step-header"><div className="step-number">{status === "done" ? <Icon name="check" size={18} /> : number}</div><div className="step-copy"><span className="eyebrow">{eyebrow}</span><h2>{title}</h2><p>{subtitle}</p></div></div>;
}

function App() {
  const [health, setHealth] = useState(null);
  const [options, setOptions] = useState(null);
  const [stage2Fields, setStage2Fields] = useState([]);
  const [pageError, setPageError] = useState("");
  const [stage1Values, setStage1Values] = useState({});
  const [stage2Values, setStage2Values] = useState({});
  const [image, setImage] = useState(null);
  const [stage1Result, setStage1Result] = useState(null);
  const [imageResult, setImageResult] = useState(null);
  const [stage2Result, setStage2Result] = useState(null);
  const [errors, setErrors] = useState({});
  const [busy, setBusy] = useState("");
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    let alive = true;
    Promise.allSettled([api("/api/health"), api("/api/meta/stage1-options"), api("/api/meta/stage2-fields")]).then((items) => {
      if (!alive) return;
      if (items[0].status === "fulfilled") setHealth(items[0].value);
      else setPageError(items[0].reason?.detail || "Could not check API health.");
      if (items[1].status === "fulfilled") {
        setOptions(items[1].value);
        setStage1Values(Object.fromEntries(Object.entries(items[1].value).flatMap(([key, value]) => [[key, key === "sex" ? "female" : ""]])));
      }
      if (items[2].status === "fulfilled") setStage2Fields(items[2].value.fields);
    });
    return () => { alive = false; };
  }, []);

  const imageUrl = useMemo(() => image ? URL.createObjectURL(image) : "", [image]);
  useEffect(() => () => { if (imageUrl) URL.revokeObjectURL(imageUrl); }, [imageUrl]);

  function updateStage1(key, value) {
    setStage1Values((current) => ({ ...current, [key]: value }));
    setErrors((current) => ({ ...current, stage1: null }));
  }

  async function submitStage1(event) {
    event.preventDefault(); setBusy("stage1"); setErrors((current) => ({ ...current, stage1: null })); setStage1Result(null);
    const payload = Object.fromEntries(Object.entries(stage1Values).map(([key, value]) => [key, key === "sex" ? value : Number(value)]));
    if (payload.menopaus !== 1) { payload.surgmeno = 9; payload.hrt = 9; }
    try { setStage1Result(await api("/api/predict_stage1", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) })); }
    catch (error) { setErrors((current) => ({ ...current, stage1: error })); }
    finally { setBusy(""); }
  }

  async function submitImage(event) {
    event.preventDefault(); if (!image) { setErrors((current) => ({ ...current, image: { detail: "Choose a mammogram image first." } })); return; }
    setBusy("image"); setErrors((current) => ({ ...current, image: null })); setImageResult(null);
    const body = new FormData(); body.append("file", image);
    try { setImageResult(await api("/api/predict_stage1_5", { method: "POST", body })); }
    catch (error) { setErrors((current) => ({ ...current, image: error })); }
    finally { setBusy(""); }
  }

  async function submitStage2(event) {
    event.preventDefault(); setBusy("stage2"); setErrors((current) => ({ ...current, stage2: null })); setStage2Result(null);
    const payload = Object.fromEntries(stage2Fields.map((field) => [field, Number(stage2Values[field])]));
    try { setStage2Result(await api("/api/predict_stage2", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) })); }
    catch (error) { setErrors((current) => ({ ...current, stage2: error })); }
    finally { setBusy(""); }
  }

  const serverReady = health?.ready ?? (health && Object.values(health.models_loaded || {}).every(Boolean));
  const measurementGroups = [
    ["_mean", "Mean values"], ["_se", "Standard error"], ["_worst", "Worst values"],
  ].map(([suffix, title]) => ({ title, fields: stage2Fields.filter((field) => field.endsWith(suffix)) }));

  return <div className="app-shell">
    <header className="topbar"><a className="brand" href="#top"><span className="brand-mark"><Icon name="flower" size={23} /></span><span>Bloom<small>BREAST HEALTH REVIEW</small></span></a><div className={`server-pill ${serverReady ? "is-ready" : health ? "is-degraded" : ""}`}><i />{serverReady ? "All models connected" : health ? "Some models unavailable" : "Connecting to API"}</div></header>
    <main id="top">
      <section className="hero"><div className="hero-copy"><span className="hero-kicker"><span className="kicker-dot" /> STUDENT RESEARCH · DECISION SUPPORT</span><h1>A thoughtful review,<br /><em>step by step.</em></h1><p>Bring risk factors, mammogram imaging and lab measurements together in one clear workspace.</p><a className="hero-link" href="#stage-one">Start a review <Icon name="arrow" size={17} /></a></div><div className="hero-art" aria-hidden="true"><div className="art-orbit orbit-one" /><div className="art-orbit orbit-two" /><div className="art-core"><Icon name="flower" size={57} /></div><div className="art-tag tag-top"><span>01</span> Risk factors</div><div className="art-tag tag-bottom"><span>02</span> Imaging review</div><div className="art-spark spark-one">✳</div><div className="art-spark spark-two">✦</div></div><div className="hero-foot"><span><Icon name="shield" size={16} /> Decision support only</span><span>Not a diagnosis</span></div></section>

      {pageError && <div className="notice notice-error page-notice"><Icon name="info" />{pageError}</div>}
      {health && !serverReady && <div className="notice notice-warning page-notice"><Icon name="info" /><span>One or more models did not load. Check <a href="/api/health" target="_blank" rel="noreferrer">API health details</a>; affected steps may return an error.</span></div>}

      <div className="workspace-heading"><div><span className="eyebrow">YOUR REVIEW</span><h2>Three steps, one workspace</h2></div><span className="workspace-note"><span className="live-dot" /> Progress stays in this browser session</span></div>
      <nav className="step-nav" aria-label="Review steps"><a href="#stage-one"><span>01</span><b>Risk factors</b><i /></a><a href="#stage-image"><span>02</span><b>Mammogram</b><i /></a><a href="#stage-two"><span>03</span><b>Lab measurements</b><i /></a></nav>

      <section className="workflow-card" id="stage-one"><StepHeader number="01" eyebrow="QUESTIONNAIRE" title="Risk factors" subtitle="Use the patient interview. Select “Unknown” whenever an answer is not available." status={stage1Result ? "done" : ""} />
        <form onSubmit={submitStage1}>
          <div className="form-grid">{options ? Object.entries(options).map(([key, item]) => {
            const menopauseOnly = ["surgmeno", "hrt"].includes(key);
            const hidden = menopauseOnly && stage1Values.menopaus !== "1";
            return <label className={`field ${hidden ? "field-hidden" : ""}`} key={key}><span>{item.label}</span><select required={!hidden} disabled={hidden} value={stage1Values[key] ?? ""} onChange={(event) => updateStage1(key, event.target.value)}><option value="" disabled>Select an answer</option>{item.options.map((option) => <option key={option.code} value={option.code}>{option.label}</option>)}</select></label>;
          }) : <div className="loading-inline">Loading questionnaire options…</div>}</div>
          <p className="field-hint">Surgical menopause and hormone therapy are set to “Unknown” when the patient is not postmenopausal, following BCSC coding.</p>
          <div className="form-actions"><button className="button-primary" disabled={busy === "stage1" || !options}>{busy === "stage1" ? "Reviewing…" : "Review risk factors"}<Icon name="arrow" size={17} /></button><button className="button-text" type="button" onClick={() => setStage1Values(Object.fromEntries(Object.entries(STAGE1_EXAMPLE).map(([k, v]) => [k, String(v)])))}>Fill an example</button></div>
        </form><ErrorNotice error={errors.stage1} /><ResultCard result={stage1Result} />
      </section>

      <section className="workflow-card" id="stage-image"><StepHeader number="02" eyebrow="IMAGE REVIEW" title="Mammogram" subtitle="Upload a full mammogram image. The model was trained on full images, not cropped lesions." status={imageResult ? "done" : ""} />
        <form onSubmit={submitImage}>
          <label className={`upload-box ${dragging ? "is-dragging" : ""} ${image ? "has-image" : ""}`} onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={(event) => { event.preventDefault(); setDragging(false); const file = event.dataTransfer.files?.[0]; if (file) setImage(file); }}>
            <input type="file" accept="image/png,image/jpeg" onChange={(event) => setImage(event.target.files?.[0] || null)} />
            {imageUrl ? <img src={imageUrl} alt="Selected mammogram preview" /> : <span className="upload-icon"><Icon name="upload" size={24} /></span>}
            <span className="upload-text"><strong>{image ? image.name : "Drop an image here, or browse"}</strong><small>PNG or JPEG · 8-bit · Up to 25 MB</small></span><span className="browse-button">Browse files</span>
          </label>
          <div className="image-note"><Icon name="info" size={16} /> Image data is sent to the local API for analysis.</div>
          <div className="form-actions"><button className="button-primary" disabled={busy === "image" || !health?.models_loaded?.stage1_5}>{busy === "image" ? "Analysing…" : "Analyse mammogram"}<Icon name="arrow" size={17} /></button>{image && <button className="button-text" type="button" onClick={() => { setImage(null); setImageResult(null); }}>Remove image</button>}</div>
        </form><ErrorNotice error={errors.image} /><ResultCard result={imageResult} />
      </section>

      <section className="workflow-card" id="stage-two"><StepHeader number="03" eyebrow="LAB MEASUREMENTS" title="Cell measurements" subtitle="Enter all 30 measurements from a fine-needle aspiration (FNA) report." status={stage2Result ? "done" : ""} />
        <div className="example-actions"><span>For a demo</span><button className="mini-button" type="button" onClick={() => setStage2Values(EXAMPLES.benign)}>Load example A</button><button className="mini-button" type="button" onClick={() => setStage2Values(EXAMPLES.malignant)}>Load example B</button><button className="mini-button mini-clear" type="button" onClick={() => setStage2Values({})}>Clear values</button></div>
        <form onSubmit={submitStage2}>{measurementGroups.map(({ title, fields }) => fields.length > 0 && <div className="measurement-group" key={title}><div className="group-heading"><h3>{title}</h3><span>{fields.length} fields</span></div><div className="form-grid">{fields.map((field) => <label className="field" key={field}><span>{field.replaceAll("_", " ")}</span><input type="number" step="any" required value={stage2Values[field] ?? ""} onChange={(event) => { setStage2Values((current) => ({ ...current, [field]: event.target.value })); setErrors((current) => ({ ...current, stage2: null })); }} placeholder="Enter measurement" /></label>)}</div></div>)}
          <p className="field-hint">The API calculates three engineered features from these 30 measurements.</p><div className="form-actions"><button className="button-primary" disabled={busy === "stage2" || stage2Fields.length === 0}>{busy === "stage2" ? "Reviewing…" : "Review measurements"}<Icon name="arrow" size={17} /></button></div>
        </form><ErrorNotice error={errors.stage2} /><ResultCard result={stage2Result} />
      </section>
      <footer className="footer"><div className="footer-brand"><span className="brand-mark"><Icon name="flower" size={18} /></span><span>Bloom</span></div><p>Student research project · Not a diagnostic device</p><p>Always seek guidance from a qualified clinician.</p></footer>
    </main>
  </div>;
}

export default App;
