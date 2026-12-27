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

function greetingPrefix() {
  const h = new Date().getHours();
  if (h < 12) return 'Good morning';
  if (h < 18) return 'Good afternoon';
  return 'Good evening';
}

function caseCardIcon(c, run) {
  if (run?.verification?.has_conflict_alert) {
    return { cls: 'warn', svg: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>` };
  }
  if (run) {
    return { cls: 'ok', svg: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>` };
  }
  const tag = (c.scenario_tag || '').toLowerCase();
  if (tag.includes('conflict')) {
    return { cls: 'rose', svg: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>` };
  }
  if (tag.includes('ct') || tag.includes('pathology') || tag.includes('multi-modal')) {
    return { cls: 'violet', svg: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>` };
  }
  return { cls: 'sky', svg: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M9 10.5 11.5 13 15 9.5"/><path d="M7 16h10"/></svg>` };
}

function buildHomeCaseCard(c) {
  const detail = getCase(c.case_id);
  const run = getRun(c.case_id);
  const ico = caseCardIcon(c, run);
  const shortTitle = (c.title || c.case_id).replace(/\s*\([^)]*\)\s*/g, '').trim();
  const mods = detail ? [...new Set(detail.studies.map(s => s.modality))].slice(0, 4).join(' · ') : '';
  const metaLine = run
    ? `Opened ${run.telemetry.studies_fetched}/${run.telemetry.studies_total} studies · ${run.telemetry.estimated_token_savings_pct}% tokens saved`
    : `${c.total_studies} indexed studies (${mods})`;

  return `<button type="button" class="home-card" data-open-case="${c.case_id}">
    <span class="hc-ico ${ico.cls}">${ico.svg}</span>
    <span class="hc-body">
      <span class="hc-title">${esc(shortTitle)} <span class="mono hc-id">${esc(c.case_id)}</span></span>
      <span class="hc-desc">${esc(c.chief_complaint)}</span>
      <span class="hc-meta">${esc(detail?.patient?.anonymized_id || '')} · ${c.age}${c.sex} · ${esc(metaLine)}</span>
    </span>
    <span class="hc-right">
      ${statusPill(c.case_id)}
      <span class="hc-act">${run ? 'Review' : 'Open'}</span>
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
          <span class="mu sm">${items.length}</span>
        </div>
        <div class="home-stack">${items.map(buildHomeCaseCard).join('')}</div>
      </div>` : '';

    const html = `
      <div class="list-dock">${EXPAND_RAIL_BTN}</div>
      <div class="home-shell">
        <div class="home-top-ctrl">
          <div class="sp"></div>
          <div class="seg" role="group" aria-label="Case status filter">
            ${[['', 'All'], ['pending', 'Pending'], ['analyzed', 'Analyzed'], ['conflict', 'Conflict']].map(([k, l]) =>
              `<button type="button" class="${APP.flt.status === k ? 'on' : ''}" data-rail-flt="${k}">${l}</button>`
            ).join('')}
          </div>
        </div>

        <div class="home-hero">
          <h1>${greetingPrefix()}, ${esc(docName)}</h1>
          <p class="mu">Select a de-identified thoracic case below to inspect history and run selective imaging analysis.</p>
        </div>

        ${!list.length
          ? '<div class="home-empty mu">No matching cases found.</div>'
          : `${renderGroup('Ready for analysis', pendingList)}${renderGroup('Analyzed cases', reviewedList)}`}

        <div class="home-prompt">
          <input id="wlSearch" name="worklist_search" type="search" autocomplete="off" value="${esc(APP.flt.q)}" placeholder="Search cases by ID, symptom, or modality…" aria-label="Search cases">
          <button type="button" class="home-go" id="wlQuickOpen" aria-label="Open first matching case" title="Open first matching case" ${list.length ? '' : 'disabled'}>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>
          </button>
        </div>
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
            <h1>Evidence · <span class="mono">${esc(c.case_id)}</span></h1>
            <div class="mu">${esc(c.patient.anonymized_id)} · ${c.patient.age}${c.patient.sex} · ${esc(c.title)}</div>
          </div>
        </div>
        ${statusPill(c.case_id)}
      </div>
      ${!run ? `<div class="card empty-state">
        <b>Case ${esc(c.case_id)} has not been analyzed yet.</b>
        <div class="mu sm" style="margin-top:4px">Run selective retrieval to inspect imaging evidence, cross-modal verification scores, and lesion ROI highlights.</div>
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
              <dt>Cross-modal</dt><dd class="mono">${sc ? `${sc.supports_hypothesis ? 'Supports' : sc.relative_margin > -0.015 ? 'Borderline' : 'Normal'} (${sc.relative_margin >= 0 ? '+' : ''}${sc.relative_margin.toFixed(4)})` : 'Structured data'}</dd>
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

  $('list').innerHTML = `<div class="list-dock">${EXPAND_RAIL_BTN}</div><div class="wrap">${html}</div>`;
}
