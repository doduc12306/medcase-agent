/* Gemini-style sidebar navigation pills, minimalist case list, and case-bound Evidence & Timeline views */
import {
  $, APP, capWord, caseDotMeta, esc, fmtAuditAction, fmtUtc,
  getCase, getRun, statusPill,
} from './state.js';

const ICONS = {
  worklist: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 6h13"/><path d="M8 12h13"/><path d="M8 18h13"/><circle cx="3.5" cy="6" r="1"/><circle cx="3.5" cy="12" r="1"/><circle cx="3.5" cy="18" r="1"/></svg>`,
  workstation: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M9 10.5 11.5 13 15 9.5"/><path d="M7 16h10"/></svg>`,
  evidence: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>`,
  timeline: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>`,
};

export const NAV_ITEMS = [
  ['worklist',    'Worklist'],
  ['workstation', 'Imaging'],
  ['evidence',    'Evidence'],
  ['timeline',    'Timeline'],
];

export function renderNav() {
  $('topnav').innerHTML = NAV_ITEMS.map(([k, label]) =>
    `<button type="button" class="${k === APP.page ? 'on' : ''}" data-go="${k}"${k === APP.page ? ' aria-current="page"' : ''}>${ICONS[k]}<span>${label}</span></button>`
  ).join('');
}

export function filteredCases() {
  const q = (APP.flt.q || '').toLowerCase();
  return APP.cases.filter(c => {
    if (q && !(c.case_id + ' ' + c.title + ' ' + c.chief_complaint + ' ' + c.scenario_tag).toLowerCase().includes(q)) return false;
    if (APP.flt.status === 'pending' && getRun(c.case_id)) return false;
    if (APP.flt.status === 'analyzed' && !getRun(c.case_id)) return false;
    if (APP.flt.status === 'conflict' && !getRun(c.case_id)?.verification?.has_conflict_alert) return false;
    return true;
  });
}

export function renderCaseRailList() {
  const list = filteredCases();
  const fBtn = $('btnFilterToggle');
  if (fBtn) {
    fBtn.classList.toggle('active', Boolean(APP.flt.status));
    fBtn.setAttribute('aria-expanded', String(APP.filterOpen));
  }
  const fWrap = $('railFilters');
  if (fWrap) {
    fWrap.hidden = !APP.filterOpen;
    fWrap.innerHTML = [
      ['', 'All'],
      ['analyzed', 'Analyzed'],
      ['conflict', 'Conflict'],
    ].map(([k, label]) =>
      `<button type="button" class="${APP.flt.status === k ? 'on' : ''}" data-rail-flt="${k}">${label}</button>`
    ).join('');
  }

  if (!list.length) {
    $('caseList').innerHTML = '<div class="mu sm empty-state" style="padding:18px 8px">No matching cases.</div>';
    return;
  }

  $('caseList').innerHTML = list.map(c => {
    const active = c.case_id === APP.caseId;
    const dot = caseDotMeta(c.case_id);
    const shortTitle = (c.title || c.case_id).replace(/\s*\([^)]*\)\s*/g, '').trim();
    return `<button type="button" role="listitem" class="case-item ${active ? 'on' : ''}" data-select-case="${c.case_id}" aria-current="${active ? 'true' : 'false'}" title="${esc(c.case_id + ' — ' + dot.title)}">
      <div class="ci-body">
        <div class="ci-title">${esc(shortTitle)}</div>
        <div class="ci-sub"><span class="mono">${esc(c.case_id)}</span> · ${c.age}${c.sex} · ${esc(c.scenario_tag)}</div>
      </div>
      <span class="ci-dot ${dot.cls}" aria-label="${esc(dot.title)}"></span>
    </button>`;
  }).join('');
}

const EXPAND_RAIL_BTN = `<button type="button" class="icon-btn rail-expand-btn" data-act="toggle-rail" title="Expand sidebar ([)" aria-label="Expand sidebar">
  <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <rect x="3" y="4" width="18" height="16" rx="3"/>
    <line x1="9" y1="4" x2="9" y2="20"/>
  </svg>
</button>`;

export function renderSubpage() {
  if (APP.page === 'worklist') {
    const list = filteredCases();
    const html = `
      <div class="ph">
        <div class="ph-left">
          ${EXPAND_RAIL_BTN}
          <div>
            <h1>Patient worklist</h1>
            <div class="mu sm">Select a de-identified thoracic case below to review clinical history and run selective imaging analysis.</div>
          </div>
        </div>
        <div class="row">
          <input id="wlSearch" type="search" value="${esc(APP.flt.q)}" placeholder="Filter by case ID or symptom…" aria-label="Filter cases" style="padding:6px 12px;border:1px solid var(--ln);border-radius:99px;background:#fff;font-size:13px;width:220px">
          <div class="seg" role="group" aria-label="Status filter">
            ${[['', 'All'], ['pending', 'Pending'], ['analyzed', 'Analyzed'], ['conflict', 'Conflict']].map(([k, l]) =>
              `<button type="button" class="${APP.flt.status === k ? 'on' : ''}" data-rail-flt="${k}">${l}</button>`
            ).join('')}
          </div>
        </div>
      </div>

      ${!list.length ? '<div class="card empty-state mu">No matching cases found.</div>' : `
      <table class="wl wl-cases">
        <thead>
          <tr>
            <th>Case</th>
            <th>Clinical presentation</th>
            <th>Indexed exams</th>
            <th>Status</th>
            <th style="text-align:right">Action</th>
          </tr>
        </thead>
        <tbody>
          ${list.map(c => {
            const detail = getCase(c.case_id);
            const run = getRun(c.case_id);
            const mods = detail ? [...new Set(detail.studies.map(s => s.modality))].join(', ') : '';
            const shortTitle = (c.title || c.case_id).replace(/\s*\([^)]*\)\s*/g, '').trim();
            return `<tr class="wl-row" data-open-case="${c.case_id}">
              <td style="white-space:nowrap">
                <b class="mono">${esc(c.case_id)}</b>
                <div class="sm mu mono">${esc(detail?.patient?.anonymized_id || '')} · ${c.age}${c.sex}</div>
              </td>
              <td>
                <div style="font-weight:600">${esc(shortTitle)}</div>
                <div class="sm mu">${esc(c.chief_complaint)}</div>
                <div class="sm" style="margin-top:4px"><span class="pill">${esc(c.scenario_tag)}</span></div>
              </td>
              <td style="white-space:nowrap">
                <b>${c.total_studies}</b> <span class="mu sm">studies</span>
                <div class="sm mu">${esc(mods)}</div>
                ${run ? `<div class="sm" style="color:var(--ok)">Opened ${run.telemetry.studies_fetched}/${run.telemetry.studies_total}</div>` : ''}
              </td>
              <td style="white-space:nowrap">${statusPill(c.case_id)}</td>
              <td style="text-align:right;white-space:nowrap">
                <button type="button" class="pri" data-open-case="${c.case_id}">${run ? 'Review case' : 'Open case'}</button>
              </td>
            </tr>`;
          }).join('')}
        </tbody>
      </table>`}`;
    $('list').innerHTML = `<div class="wrap">${html}</div>`;
    return;
  }

  const c = getCase(APP.caseId) || getCase(APP.cases[0]?.case_id);
  if (!c) {
    $('list').innerHTML = '<div class="wrap"><div class="card empty-state">Select a case from the worklist.</div></div>';
    return;
  }
  const run = getRun(c.case_id);
  let html = '';

  if (APP.page === 'evidence') {
    html = `
      <div class="ph">
        <div class="ph-left">
          ${EXPAND_RAIL_BTN}
          <div>
            <h1>Evidence · <span class="mono">${esc(c.case_id)}</span></h1>
            <div class="mu">${esc(c.patient.anonymized_id)} · ${c.patient.age}${c.patient.sex} · ${esc(c.title)}</div>
          </div>
        </div>
        ${statusPill(c.case_id)}
      </div>
      ${!run ? `<div class="card empty-state">
        <b>Case ${esc(c.case_id)} has not been analyzed yet.</b>
        <div class="mu sm" style="margin-top:4px">Run selective retrieval to inspect imaging evidence, BiomedCLIP margins, and lesion ROI boxes.</div>
        <div style="margin-top:12px"><button type="button" class="pri" data-act="analyze-here">Open imaging &amp; analyze</button></div>
      </div>` : `
        <div class="grid">${run.evidence.map(ev => {
          const sc = (run.verification.cross_modal_scores || []).find(s => s.evidence_id === ev.evidence_id);
          const rev = (APP.evReviews[c.case_id] || {})[ev.evidence_id];
          return `<div class="card">
            <div class="row"><span class="pill">${ev.evidence_id}</span><b>${esc(ev.modality)} · ${esc(ev.view)}</b><span class="sp"></span>${rev ? `<span class="pill ${rev === 'confirmed' ? 'ok' : 'bd'}">${rev === 'confirmed' ? 'Confirmed' : 'Excluded'}</span>` : `<span class="pill ${ev.finding_polarity === 'positive' ? 'wn' : 'ok'}">${capWord(ev.finding_polarity)}</span>`}</div>
            ${ev.asset_url ? `<img src="${ev.asset_url}" alt="${esc(ev.modality + ' ' + ev.view)}" width="320" height="190" loading="lazy" style="width:100%;height:190px;object-fit:contain;background:#000;border-radius:6px;margin:8px 0">` : ''}
            <p class="sm">${esc(ev.finding_summary)}</p>
            <dl class="kv sm">
              <dt>Confidence</dt><dd class="mono">${Math.round(ev.confidence * 100)}%</dd>
              <dt>BiomedCLIP</dt><dd class="mono">${sc ? `${sc.supports_hypothesis ? 'Supports' : 'Normal'} (${sc.relative_margin >= 0 ? '+' : ''}${sc.relative_margin.toFixed(4)})` : 'Structured data'}</dd>
              <dt>ROI box</dt><dd class="mono">${ev.roi ? `[${ev.roi.ymin}, ${ev.roi.xmin}, ${ev.roi.ymax}, ${ev.roi.xmax}]` : 'None'}</dd>
            </dl>
            <div style="margin-top:8px"><button type="button" class="pri" data-open-ev="${c.case_id}:${ev.evidence_id}">View on film</button></div>
          </div>`;
        }).join('')}</div>`}`;
  } else if (APP.page === 'timeline') {
    const audit = APP.audits[c.case_id]?.events || [];
    html = `
      <div class="ph">
        <div class="ph-left">
          ${EXPAND_RAIL_BTN}
          <div>
            <h1>Timeline · <span class="mono">${esc(c.case_id)}</span></h1>
            <div class="mu">${esc(c.patient.anonymized_id)} · ${c.patient.age}${c.patient.sex} · ${esc(c.scenario_tag)}</div>
          </div>
        </div>
        ${statusPill(c.case_id)}
      </div>
      <div class="card">
        <h3>Indexed studies (${c.studies?.length || 0})</h3>
        ${(c.studies || []).map(s => {
          const fetched = run?.fetched_study_ids?.includes(s.study_id);
          const skipped = run?.skipped_study_ids?.includes(s.study_id);
          return `<div class="step">
            <b>${esc(s.date)}</b> <span class="pill">${esc(s.modality)}</span> <b>${esc(s.view)}</b>
            ${fetched ? '<span class="pill ok">Opened</span>' : skipped ? '<span class="pill">Skipped</span>' : ''}
            <div class="sm mu">${esc(s.description)}</div>
          </div>`;
        }).join('')}
      </div>
      <div class="card">
        <h3>PDPO audit trail (${audit.length})</h3>
        ${audit.length ? audit.slice(-15).reverse().map(ev => `<div class="step"><span class="mono sm">${esc(fmtUtc(ev.timestamp_utc))}</span> <span class="pill ok">${esc(fmtAuditAction(ev.action))}</span><div class="sm mu">Actor: ${esc(ev.actor)}</div></div>`).join('') : '<div class="mu sm">No audit events yet. Run analysis or sign off this case to generate immutable audit records.</div>'}
      </div>`;
  }

  $('list').innerHTML = `<div class="wrap">${html}</div>`;
}
