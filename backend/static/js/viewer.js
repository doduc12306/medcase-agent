/* Minimal PACS film stage, CT windowing/slice controls, longitudinal Compare Prior, and Canvas overlay engine */
import { $, APP, esc, getCase, getRun } from './state.js';

const IMG_CACHE = new Map();

function loadCachedImage(url) {
  const hit = IMG_CACHE.get(url);
  if (hit && hit.complete && hit.naturalWidth > 0) return Promise.resolve(hit);
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => { IMG_CACHE.set(url, img); resolve(img); };
    img.onerror = reject;
    img.src = url;
  });
}

export function prefetchEvidenceImages(run) {
  if (!run || !run.evidence) return;
  for (const ev of run.evidence) {
    if (ev.asset_url) {
      const u = ev.modality === 'CT'
        ? `/api/assets/${run.case_id}/${ev.study_id}?slice_index=${ev.slice_index ?? 8}&window=${ev.ct_window || 'lung'}`
        : ev.asset_url;
      loadCachedImage(u).catch(() => {});
    }
    if (ev.heatmap_url) loadCachedImage(ev.heatmap_url).catch(() => {});
  }
}

export function renderFilmStage(c, run) {
  const stageEl = $('stage');
  const viewEl = $('view');
  if (!run || !run.evidence.length) {
    $('strip').style.display = 'none';
    $('thumbs').innerHTML = '';
    $('slider').innerHTML = '';
    stageEl.classList.remove('has-slider');
    viewEl.classList.add('empty-bg');
    $('tools').className = 'tools';
    $('tgl').innerHTML = '';
    $('viewerCaption').textContent = '';
    $('viewerCanvas').style.display = 'none';
    $('cmpWrap').style.display = 'none';
    $('labCard').style.display = 'none';
    $('filmEmpty').style.display = 'flex';
    const studyCount = c?.studies?.length || 0;
    $('filmEmpty').innerHTML = APP.running
      ? `<div class="empty-title">Analyzing ${esc(c.case_id)}…</div>
         <div class="empty-sub">Selectively retrieving relevant studies and running cross-modal verification.</div>
         <button type="button" data-act="cancel-run" class="empty-cta">Cancel analysis</button>`
      : `<div class="empty-ico" aria-hidden="true"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M9 10.5 11.5 13 15 9.5"/><path d="M7 16h10"/></svg></div>
         <div class="empty-title">Ready to analyze ${esc(c.case_id)}</div>
         <div class="empty-sub">${studyCount} indexed studies available. Selective retrieval opens only clinically necessary exams.</div>
         <button type="button" class="pri empty-cta" data-act="analyze">Analyze case</button>`;
    ['cnTL', 'cnTR', 'cnBL', 'cnBR'].forEach(id => { $(id).innerHTML = ''; });
    return;
  }

  $('strip').style.display = '';
  const activeEv = run.evidence.find(e => e.evidence_id === APP.activeEvId) || run.evidence[0];
  APP.activeEvId = activeEv.evidence_id;
  const paEv = run.evidence.find(e => e.modality === 'CXR' && !e.view.toLowerCase().includes('lateral'));
  const priorEv = run.evidence.find(e => e.modality === 'PRIOR_CXR');
  const canComparePrior = Boolean(paEv && priorEv && paEv.asset_url && priorEv.asset_url);
  if (!canComparePrior) APP.comparePrior = false;

  const skippedCount = run.skipped_study_ids.length;
  $('thumbs').innerHTML = run.evidence.map(ev =>
    `<button type="button" class="etab ${!APP.comparePrior && ev.evidence_id === activeEv.evidence_id ? 'on' : ''}" data-sel-ev="${ev.evidence_id}">${ev.evidence_id} · ${esc(ev.modality)} (${esc(ev.view.split('(')[0].trim())})</button>`
  ).join('') + (skippedCount ? `<span class="etab skip">${skippedCount} skipped</span>` : '');

  const study = c.studies.find(s => s.study_id === activeEv.study_id);
  const isCT = !APP.comparePrior && activeEv.modality === 'CT';
  stageEl.classList.toggle('has-slider', isCT);
  if (isCT) {
    const maxSlice = Math.max(0, (study?.num_slices || 16) - 1);
    $('slider').innerHTML = `<span class="cap">Apex</span><input type="range" id="ctSliceInput" min="0" max="${maxSlice}" value="${APP.ctSlice}" aria-label="CT slice"><span class="cap">Base</span><div class="mono">${APP.ctSlice + 1}/${maxSlice + 1}</div>`;
  } else {
    $('slider').innerHTML = '';
  }

  $('tools').className = 'tools' + (APP.showTools && !APP.comparePrior ? ' show' : '');
  const navTools = [['pan', '✥ Pan'], ['zoom', '⌕ Zoom'], ['wl', '◐ Levels']];
  const measTools = [['len', '↔ Length'], ['ell', '◯ Area']];
  $('tools').innerHTML =
    navTools.map(([k, l]) => `<button type="button" class="tb ${APP.tool === k ? 'on' : ''}" data-tool="${k}">${l}</button>`).join('') +
    `<span class="tb-sep" aria-hidden="true"></span>` +
    measTools.map(([k, l]) => `<button type="button" class="tb ${APP.tool === k ? 'on' : ''}" data-tool="${k}">${l}</button>`).join('') +
    `<span class="tb-sep" aria-hidden="true"></span>` +
    `<button type="button" class="tb ${APP.invert ? 'on' : ''}" data-act="inv">◑ Invert</button>` +
    `<button type="button" class="tb ${APP.origOnly ? 'on' : ''}" data-act="orig">Original</button>` +
    `<button type="button" class="tb" data-act="vreset">⟲ Reset</button>` +
    `<button type="button" class="tb" data-act="annclr">✕ Clear</button>`;

  const ctWinControls = isCT
    ? `<div class="ct-win-group" role="group" aria-label="CT window preset">${
        [['lung', 'Lung'], ['mediastinal', 'Mediastinal'], ['bone', 'Bone']].map(([k, l]) =>
          `<button type="button" class="${APP.ctWindow === k ? 'on' : ''}" data-ctwin="${k}">${l}</button>`
        ).join('')
      }</div>`
    : '';

  $('tgl').innerHTML = `
    ${ctWinControls}
    ${!APP.comparePrior ? `<button type="button" class="ob ${APP.roi ? 'on' : ''}" data-act="roitog"><span aria-hidden="true">◉</span> ROI &amp; contour</button>` : ''}
    ${canComparePrior ? `<button type="button" class="ob ${APP.comparePrior ? 'on' : ''}" data-act="cmp-prior"><span aria-hidden="true">⧉</span> Compare prior</button>` : ''}
    ${!APP.comparePrior && activeEv.heatmap_url ? `<label><input type="checkbox" data-toggle="heat" ${APP.heat ? 'checked' : ''}> Heatmap</label>` : ''}
    ${!APP.comparePrior ? `<label><input type="checkbox" data-toggle="tools" ${APP.showTools ? 'checked' : ''}> Measure tools</label>` : ''}`;

  if (APP.comparePrior && canComparePrior) {
    viewEl.classList.remove('empty-bg');
    $('viewerCanvas').style.display = 'none';
    $('labCard').style.display = 'none';
    $('filmEmpty').style.display = 'none';
    ['cnTL', 'cnTR', 'cnBL', 'cnBR'].forEach(id => { $(id).innerHTML = ''; });
    $('cmpWrap').style.display = 'grid';
    $('cmpWrap').innerHTML = `
      <div class="cmppane"><img src="${paEv.asset_url}" alt="Current PA chest radiograph" width="512" height="512"><div class="cmplbl">${paEv.evidence_id} · Current PA</div></div>
      <div class="cmppane"><img src="${priorEv.asset_url}" alt="Prior PA chest radiograph" width="512" height="512"><div class="cmplbl">${priorEv.evidence_id} · ${esc(priorEv.view)}</div></div>`;
    $('viewerCaption').textContent = `Longitudinal comparison: ${priorEv.finding_summary}`;
    return;
  }

  $('cmpWrap').style.display = 'none';
  viewEl.classList.toggle('empty-bg', !activeEv.asset_url);
  $('viewerCaption').textContent = `${activeEv.evidence_id}: ${activeEv.finding_summary}`;
  drawActiveEvidence(c, activeEv);
}

export function drawActiveEvidence(c, ev) {
  const token = ++APP.renderSeq;
  const cv = $('viewerCanvas');
  const labEl = $('labCard');
  const emptyEl = $('filmEmpty');

  if (!ev.asset_url) {
    cv.style.display = 'none';
    emptyEl.style.display = 'none';
    labEl.style.display = 'block';
    const vals = ev.raw_metrics?.values || {};
    labEl.innerHTML = `<h3 style="margin-bottom:10px">${esc(ev.evidence_id)} · ${esc(ev.view)}</h3>
      <p style="margin-bottom:12px">${esc(ev.finding_summary)}</p>
      <table class="wl"><thead><tr><th>Biomarker</th><th>Result</th></tr></thead><tbody>
      ${Object.entries(vals).map(([k, v]) => `<tr><td><b>${esc(k)}</b></td><td class="mono">${esc(v)}</td></tr>`).join('')}
      </tbody></table>`;
    ['cnTL', 'cnTR', 'cnBL', 'cnBR'].forEach(id => { $(id).innerHTML = ''; });
    return;
  }

  labEl.style.display = 'none';
  let url = ev.asset_url;
  if (ev.modality === 'CT') {
    url = `/api/assets/${c.case_id}/${ev.study_id}?slice_index=${APP.ctSlice}&window=${APP.ctWindow}`;
  }

  const finishDraw = img => {
    if (token !== APP.renderSeq) return;
    APP.currentImg = img;
    emptyEl.style.display = 'none';
    cv.style.display = 'block';
    if (APP.heat && ev.heatmap_url) {
      loadCachedImage(ev.heatmap_url).then(hm => {
        if (token !== APP.renderSeq) return;
        APP.currentHeatmap = hm;
        paintCanvas(c, ev);
      }).catch(() => {
        if (token !== APP.renderSeq) return;
        APP.currentHeatmap = null;
        paintCanvas(c, ev);
      });
    } else {
      APP.currentHeatmap = null;
      paintCanvas(c, ev);
    }
  };

  // Instant 0ms paint when image is already in browser memory (no flicker when toggling ROI / tools / switching films)
  const cached = IMG_CACHE.get(url);
  if (cached && cached.complete && cached.naturalWidth > 0) {
    finishDraw(cached);
    return;
  }

  cv.style.display = 'none';
  emptyEl.style.display = 'block';
  emptyEl.textContent = `Loading ${ev.evidence_id}…`;
  APP.currentImg = null;
  APP.currentHeatmap = null;

  loadCachedImage(url)
    .then(finishDraw)
    .catch(() => {
      if (token !== APP.renderSeq) return;
      emptyEl.textContent = `Unable to load image for ${ev.evidence_id}.`;
    });
}

export function paintCanvas(c, ev, tempAnn = null) {
  const img = APP.currentImg;
  if (!img) return;
  const cv = $('viewerCanvas');
  const ctx = cv.getContext('2d');
  const w = img.naturalWidth || 512;
  const h = img.naturalHeight || 512;
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }

  ctx.save();
  ctx.fillStyle = '#0b0f14';
  ctx.fillRect(0, 0, w, h);

  ctx.translate(w / 2 + APP.panX, h / 2 + APP.panY);
  ctx.scale(APP.zoom, APP.zoom);
  ctx.translate(-w / 2, -h / 2);

  ctx.filter = APP.origOnly
    ? 'none'
    : `brightness(${APP.brightness.toFixed(2)}) contrast(${APP.contrast.toFixed(2)})${APP.invert ? ' invert(1)' : ''}`;
  ctx.drawImage(img, 0, 0, w, h);
  ctx.filter = 'none';

  if (!APP.origOnly) {
    if (APP.heat && APP.currentHeatmap) ctx.drawImage(APP.currentHeatmap, 0, 0, w, h);
    const roiOnSlice = ev.modality !== 'CT' || ev.slice_index == null || Math.abs(APP.ctSlice - ev.slice_index) <= 1;
    if (APP.roi && ev.roi && roiOnSlice) {
      const r = ev.roi;
      const rx = r.xmin * w, ry = r.ymin * h, rw = (r.xmax - r.xmin) * w, rh = (r.ymax - r.ymin) * h;
      const cx = rx + rw / 2, cy = ry + rh / 2;
      const isConflict = Boolean(getRun(c.case_id)?.verification?.has_conflict_alert);
      const strokeCol = isConflict ? 'rgba(251, 191, 36, 0.90)' : 'rgba(96, 165, 250, 0.92)';
      const fillInner = isConflict ? 'rgba(245, 158, 11, 0.30)' : 'rgba(59, 130, 246, 0.30)';
      const fillOuter = isConflict ? 'rgba(245, 158, 11, 0.08)' : 'rgba(59, 130, 246, 0.08)';

      // Smooth translucent clinical highlight (closed quadratic Bezier spline, zero shaky edges)
      ctx.save();
      ctx.beginPath();
      if (r.contour && r.contour.length > 3) {
        const pts = r.contour.map(p => [p[0] * w, p[1] * h]);
        const n = pts.length;
        const firstMidX = (pts[n - 1][0] + pts[0][0]) / 2;
        const firstMidY = (pts[n - 1][1] + pts[0][1]) / 2;
        ctx.moveTo(firstMidX, firstMidY);
        for (let i = 0; i < n; i++) {
          const p0 = pts[i];
          const p1 = pts[(i + 1) % n];
          ctx.quadraticCurveTo(p0[0], p0[1], (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2);
        }
        ctx.closePath();
      } else {
        ctx.ellipse(cx, cy, Math.max(4, rw / 2), Math.max(4, rh / 2), 0, 0, Math.PI * 2);
      }
      const grad = ctx.createRadialGradient(cx, cy, Math.min(rw, rh) * 0.1, cx, cy, Math.max(rw, rh) * 0.6);
      grad.addColorStop(0, fillInner);
      grad.addColorStop(1, fillOuter);
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.strokeStyle = strokeCol;
      ctx.lineWidth = Math.max(1.6, w * 0.003) / APP.zoom;
      ctx.stroke();
      ctx.restore();

      // Compact rounded label pill clamped inside viewport
      const fs = Math.max(12, Math.round(w * 0.023));
      ctx.font = `600 ${fs}px "SF Mono", ui-monospace, Menlo, Consolas, monospace`;
      const tag = `${ev.evidence_id}: ${r.label}`;
      const padX = 7;
      const pillW = ctx.measureText(tag).width + padX * 2;
      const pillH = fs + 8;
      const lx = Math.max(6, Math.min(w - pillW - 6, cx - pillW / 2));
      const ly = Math.max(6, ry - pillH - 6);
      ctx.fillStyle = 'rgba(11, 15, 20, 0.82)';
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(lx, ly, pillW, pillH, 6);
      else ctx.rect(lx, ly, pillW, pillH);
      ctx.fill();
      ctx.fillStyle = isConflict ? '#fcd34d' : '#93c5fd';
      ctx.fillText(tag, lx + padX, ly + fs + 1);
    }

    const key = `${c.case_id}:${ev.study_id}`;
    const anns = [...(APP.annotations[key] || []), ...(tempAnn ? [tempAnn] : [])];
    for (const a of anns) {
      const [p1, p2] = a.p;
      ctx.strokeStyle = '#fde047';
      ctx.fillStyle = '#fde047';
      ctx.lineWidth = 2 / APP.zoom;
      const fs = Math.max(11, Math.round(w * 0.022));
      ctx.font = `600 ${fs}px Consolas, monospace`;
      if (a.t === 'len') {
        ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
        const mm = (Math.hypot(p2[0] - p1[0], p2[1] - p1[1]) * (340 / w)).toFixed(1);
        ctx.fillText(`~${mm} mm (est.)`, (p1[0] + p2[0]) / 2 + 6, (p1[1] + p2[1]) / 2 - 6);
      } else if (a.t === 'ell') {
        const cx = (p1[0] + p2[0]) / 2, cy = (p1[1] + p2[1]) / 2;
        const rx = Math.abs(p2[0] - p1[0]) / 2, ry = Math.abs(p2[1] - p1[1]) / 2;
        ctx.beginPath(); ctx.ellipse(cx, cy, Math.max(1, rx), Math.max(1, ry), 0, 0, Math.PI * 2); ctx.stroke();
        const cm2 = (Math.PI * rx * ry * Math.pow(340 / w, 2) / 100).toFixed(2);
        ctx.fillText(`~${cm2} cm² (est.)`, cx + rx + 6, cy);
      }
    }
  }
  ctx.restore();

  const ctStudy = ev.modality === 'CT' ? c.studies.find(s => s.study_id === ev.study_id) : null;
  const ctTotal = ctStudy?.num_slices || 16;
  const ctSliceNote = ev.modality === 'CT' && ev.roi && ev.slice_index != null
    ? (Math.abs(APP.ctSlice - ev.slice_index) <= 1 ? '<br>Lesion plane' : `<br>Lesion on slice ${ev.slice_index + 1}`)
    : '';
  const orientNote = ev.modality === 'CT'
    ? `${APP.ctWindow.charAt(0).toUpperCase() + APP.ctWindow.slice(1)} window`
    : ev.modality === 'PATHOLOGY'
      ? 'H&amp;E histology'
      : (ev.view || '').toLowerCase().includes('lateral')
        ? 'Ant ← → Post'
        : 'R ← → L';
  $('cnTL').innerHTML = `${esc(c.patient.anonymized_id)}<br>${c.patient.age}${c.patient.sex} · ${esc(c.case_id)}`;
  $('cnTR').innerHTML = `${esc(ev.modality)} · ${esc(ev.view.split('(')[0].trim())}<br>${orientNote}`;
  $('cnBL').innerHTML = ev.modality === 'CT' ? `Slice ${APP.ctSlice + 1}/${ctTotal}${ctSliceNote}` : `${ev.evidence_id} · ${Math.round(ev.confidence * 100)}%`;
  $('cnBR').innerHTML = `Zoom ${APP.zoom.toFixed(2)}×${APP.origOnly ? '<br>Original' : ''}`;
}

export function initCanvasInteraction(onSliceChange) {
  const cv = $('viewerCanvas');
  let drag = null;

  const imgPt = e => {
    const rect = cv.getBoundingClientRect();
    const sx = (e.clientX - rect.left) * (cv.width / rect.width);
    const sy = (e.clientY - rect.top) * (cv.height / rect.height);
    return [
      (sx - cv.width / 2 - APP.panX) / APP.zoom + cv.width / 2,
      (sy - cv.height / 2 - APP.panY) / APP.zoom + cv.height / 2,
    ];
  };

  cv.addEventListener('wheel', e => {
    const run = getRun();
    const ev = run?.evidence?.find(x => x.evidence_id === APP.activeEvId);
    if (!ev) return;
    e.preventDefault();
    if (ev.modality === 'CT' && !e.ctrlKey) {
      const st = getCase().studies.find(s => s.study_id === ev.study_id);
      const maxS = Math.max(0, (st?.num_slices || 16) - 1);
      APP.ctSlice = Math.max(0, Math.min(maxS, APP.ctSlice + (e.deltaY > 0 ? 1 : -1)));
      onSliceChange();
      return;
    }
    APP.zoom = Math.max(0.5, Math.min(5.0, APP.zoom * (e.deltaY > 0 ? 0.9 : 1.12)));
    paintCanvas(getCase(), ev);
  }, { passive: false });

  cv.addEventListener('pointerdown', e => {
    const run = getRun();
    const ev = run?.evidence?.find(x => x.evidence_id === APP.activeEvId);
    if (!ev || !APP.currentImg) return;
    cv.setPointerCapture(e.pointerId);
    drag = { tool: APP.tool, cx: e.clientX, cy: e.clientY, px: APP.panX, py: APP.panY, z: APP.zoom, b: APP.brightness, c: APP.contrast, p0: imgPt(e), ev };
  });

  cv.addEventListener('pointermove', e => {
    if (!drag) return;
    const dx = e.clientX - drag.cx, dy = e.clientY - drag.cy;
    if (drag.tool === 'pan') { APP.panX = drag.px + dx; APP.panY = drag.py + dy; paintCanvas(getCase(), drag.ev); }
    else if (drag.tool === 'zoom') { APP.zoom = Math.max(0.5, Math.min(5.0, drag.z * Math.exp(-dy * 0.008))); paintCanvas(getCase(), drag.ev); }
    else if (drag.tool === 'wl') { APP.contrast = Math.max(0.3, Math.min(3.0, drag.c + dx * 0.008)); APP.brightness = Math.max(0.3, Math.min(2.5, drag.b - dy * 0.008)); paintCanvas(getCase(), drag.ev); }
    else if (drag.tool === 'len' || drag.tool === 'ell') { paintCanvas(getCase(), drag.ev, { t: drag.tool, p: [drag.p0, imgPt(e)] }); }
  });

  const finish = e => {
    if (!drag) return;
    if (drag.tool === 'len' || drag.tool === 'ell') {
      const p1 = imgPt(e);
      if (Math.hypot(p1[0] - drag.p0[0], p1[1] - drag.p0[1]) > 5) {
        const key = `${APP.caseId}:${drag.ev.study_id}`;
        (APP.annotations[key] = APP.annotations[key] || []).push({ t: drag.tool, p: [drag.p0, p1] });
      }
      paintCanvas(getCase(), drag.ev);
    }
    drag = null;
  };
  cv.addEventListener('pointerup', finish);
  cv.addEventListener('pointercancel', finish);
}
