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
    const detail = getCase(c.case_id);
    const run = getRun(c.case_id);
    const mods = detail ? detail.studies.map(s => s.modality).join(' ') : '';
    const dx = run ? (run.report?.primary_diagnosis || '') : '';
    if (q && !(c.case_id + ' ' + (detail?.patient?.anonymized_id || '') + ' ' + c.chief_complaint + ' ' + mods + ' ' + dx).toLowerCase().includes(q)) return false;
    if (APP.flt.status === 'pending' && run) return false;
    if (APP.flt.status === 'analyzed' && !run) return false;
    if (APP.flt.status === 'conflict' && !run?.verification?.has_conflict_alert) return false;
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
    return `<button type="button" role="listitem" class="case-item ${active ? 'on' : ''}" data-select-case="${c.case_id}" aria-current="${active ? 'true' : 'false'}" title="${esc(c.case_id + ' — ' + dot.title)}">
      <div class="ci-body">
        <div class="ci-title"><span class="mono">${esc(c.case_id)}</span><span class="ci-demo">${c.age}${c.sex}</span></div>
        <div class="ci-sub">${esc(c.chief_complaint)}</div>
      </div>
      <span class="ci-dot ${dot.cls}" aria-label="${esc(dot.title)}"></span>
    </button>`;
  }).join('');
}

const EXPAND_RAIL_BTN = `<button type="button" class="icon-btn rail-expand-btn" data-act="toggle-rail" title="Expand sidebar ([)" aria-label="Expand sidebar">
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <rect x="3" y="4" width="18" height="16" rx="3.5"/>
    <line x1="9" y1="4.5" x2="9" y2="19.5"/>
    <line x1="6" y1="9" x2="6" y2="11"/>
  </svg>
</button>`;

function greetingPrefix() {
  const h = new Date().getHours();
  if (h < 12) return 'Good morning';
  if (h < 18) return 'Good afternoon';
  return 'Good evening';
}

function buildHomeCaseRow(c) {
  const detail = getCase(c.case_id);
  const run = getRun(c.case_id);
  const studyCount = detail?.studies?.length ?? c.total_studies ?? 0;
  const summaryLine = run ? run.report.primary_diagnosis : c.chief_complaint;

  return `<button type="button" class="wl-item" data-open-case="${c.case_id}">
    <span class="wli-body">
      <span class="wli-top">
        <span class="wli-id mono">${esc(c.case_id)}</span>
        <span class="wli-title">${c.age}${c.sex}</span>
        ${studyCount ? `<span class="wli-mods">${studyCount} studies</span>` : ''}
      </span>
      <span class="wli-sub">${esc(summaryLine)}</span>
    </span>
    <span class="wli-right">
      ${statusPill(c.case_id)}
      <span class="wli-chev" aria-hidden="true"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"/></svg></span>
    </span>
  </button>`;
}

export function renderSubpage() {
  if (APP.page === 'worklist') {
    const list = filteredCases();
    const docName = ($('profName')?.textContent || 'Dr. A. Chan').trim();
    const pendingList = list.filter(c => !getRun(c.case_id));
    const reviewedList = list.filter(c => Boolean(getRun(c.case_id)));

    const renderGroup = (title, items) => items.length ? `
      <div class="home-sec">
        <div class="home-sec-head">
          <span>${title}</span>
          <span>${items.length}</span>
        </div>
        <div class="wl-sheet">${items.map(buildHomeCaseRow).join('')}</div>
      </div>` : '';

    const html = `
      <div class="list-dock">${EXPAND_RAIL_BTN}</div>
      <div class="home-shell">
        <div class="home-hero">
          <h1>${greetingPrefix()}, ${esc(docName)}</h1>
        </div>

        <div class="home-prompt">
          <span class="home-prompt-ico" aria-hidden="true"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg></span>
          <input id="wlSearch" name="worklist_search" type="search" autocomplete="off" value="${esc(APP.flt.q)}" placeholder="Search by case ID, symptom, or modality…" aria-label="Search cases">
          <button type="button" class="home-go" id="wlQuickOpen" aria-label="Open first matching case" title="Open first matching case" ${list.length ? '' : 'disabled'}>
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>
          </button>
        </div>

        <div class="home-chips" role="group" aria-label="Case status filter">
          ${[['', 'All'], ['pending', 'Pending'], ['analyzed', 'Analyzed'], ['conflict', 'Conflict']].map(([k, l]) =>
            `<button type="button" class="${APP.flt.status === k ? 'on' : ''}" data-rail-flt="${k}">${l}</button>`
          ).join('')}
        </div>

        ${!list.length
          ? '<div class="home-empty mu">No matching cases.</div>'
          : `${renderGroup('Pending review', pendingList)}${renderGroup('Analyzed', reviewedList)}`}
      </div>`;
    $('list').innerHTML = html;
    return;
  }

  const c = getCase(APP.caseId) || getCase(APP.cases[0]?.case_id);
  if (!c) {
    $('list').innerHTML = `<div class="list-dock">${EXPAND_RAIL_BTN}</div><div class="wrap"><div class="card empty-state">Select a case from the worklist.</div></div>`;
    return;
  }
  const run = getRun(c.case_id);
  let html = '';

  if (APP.page === 'evidence') {
    html = `
      <div class="ph">
        <div class="ph-left">
          <div>
            <h1>Evidence <span class="ph-id mono">${esc(c.case_id)}</span></h1>
            <div class="mu meta-row"><span>${esc(c.patient.anonymized_id)}</span><span>${c.patient.age}${c.patient.sex}</span></div>
          </div>
        </div>
        ${statusPill(c.case_id)}
      </div>
      ${!run ? `<div class="rec-empty">
        <div class="empty-title">${esc(c.case_id)}</div>
        <button type="button" class="pri empty-cta" data-act="analyze-here">Analyze case</button>
      </div>` : `
        <div class="grid">${run.evidence.map(ev => {
          const sc = (run.verification.cross_modal_scores || []).find(s => s.evidence_id === ev.evidence_id);
          const rev = (APP.evReviews[c.case_id] || {})[ev.evidence_id];
          const verText = sc
            ? (ev.modality === 'PRIOR_CXR' && sc.relative_margin <= 0.015
                ? 'Normal baseline'
                : sc.supports_hypothesis
                  ? 'Supports finding'
                  : sc.relative_margin > -0.015
                    ? 'Borderline'
                    : 'Normal / refutes')
            : 'Structured data';
          return `<div class="card">
            <div class="row"><span class="pill">${ev.evidence_id}</span><b>${esc(ev.modality)}</b><span class="mu sm">${esc(ev.view)}</span><span class="sp"></span>${rev ? `<span class="pill ${rev === 'confirmed' ? 'ok' : 'bd'}">${rev === 'confirmed' ? 'Confirmed' : 'Excluded'}</span>` : `<span class="pill ${ev.finding_polarity === 'positive' ? 'wn' : 'ok'}">${capWord(ev.finding_polarity)}</span>`}</div>
            ${ev.asset_url ? `<img src="${ev.asset_url}" alt="${esc(ev.modality + ' ' + ev.view)}" width="320" height="190" loading="lazy" style="width:100%;height:190px;object-fit:contain;background:#000;border-radius:6px;margin:8px 0">` : ''}
            <p class="sm">${esc(ev.finding_summary)}</p>
            <dl class="kv sm">
              <dt>Confidence</dt><dd class="mono">${Math.round(ev.confidence * 100)}%</dd>
              <dt>Verification</dt><dd>${verText}</dd>
            </dl>
            <div style="margin-top:10px"><button type="button" class="pri" data-open-ev="${c.case_id}:${ev.evidence_id}">View film</button></div>
          </div>`;
        }).join('')}</div>`}`;
  } else if (APP.page === 'timeline') {
    const audit = APP.audits[c.case_id]?.events || [];
    html = `
      <div class="ph">
        <div class="ph-left">
          <div>
            <h1>Timeline <span class="ph-id mono">${esc(c.case_id)}</span></h1>
            <div class="mu meta-row"><span>${esc(c.patient.anonymized_id)}</span><span>${c.patient.age}${c.patient.sex}</span></div>
          </div>
        </div>
        ${statusPill(c.case_id)}
      </div>
      <div class="card">
        <h3>Studies (${c.studies?.length || 0})</h3>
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
        <h3>Audit trail (${audit.length})</h3>
        ${audit.length ? audit.slice(-15).reverse().map(ev => `<div class="step"><span class="mono sm">${esc(fmtUtc(ev.timestamp_utc))}</span> <span class="pill ok">${esc(fmtAuditAction(ev.action))}</span><div class="sm mu">${esc(ev.actor)}</div></div>`).join('') : '<div class="mu sm">No audit events yet.</div>'}
      </div>`;
  }

  $('list').innerHTML = `<div class="list-dock">${EXPAND_RAIL_BTN}</div><div class="wrap">${html}</div>`;
}
