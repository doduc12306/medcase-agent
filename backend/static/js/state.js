/* Shared application state, API helper, DOM utilities, and clinical formatters */

export const $ = id => document.getElementById(id);

export const esc = s => String(s ?? '').replace(/[&<>"]/g, m => ({
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
}[m]));

/* Safe minimal Markdown formatter (HTML-escaped first: supports **bold**, *italic*, bullets, inline [E1] links) */
export function renderMd(text) {
  const safe = esc(text);
  const inline = s => s
    .replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,;:]|$)/g, '$1<em>$2</em>')
    .replace(/`([^`\n]+)`/g, '<code class="mono">$1</code>')
    .replace(/\[(E\d+)\]/g, '<button type="button" class="ec" data-sel-ev="$1">$1</button>');

  const lines = safe.split(/\r?\n/);
  const out = [];
  let inList = false;
  for (const rawLine of lines) {
    const line = rawLine.trimEnd();
    const bullet = line.match(/^\s*[\*\-]\s+(.*)$/);
    if (bullet) {
      if (!inList) { out.push('<ul class="md-ul">'); inList = true; }
      out.push(`<li>${inline(bullet[1])}</li>`);
    } else {
      if (inList) { out.push('</ul>'); inList = false; }
      if (line.trim() === '') out.push('<div class="md-gap"></div>');
      else out.push(`<div>${inline(line)}</div>`);
    }
  }
  if (inList) out.push('</ul>');
  return out.join('');
}

export const APP = {
  health: null,
  cases: [],
  details: {},
  runs: {},
  audits: {},
  chats: {},
  overrides: {},
  proposals: {},
  pickedSec: {},
  evReviews: {},       // case_id -> { evidence_id: 'confirmed' | 'rejected' }
  liveSteps: {},
  page: 'worklist',    // worklist | workstation | evidence | timeline
  caseId: null,
  tab: 'exam',
  rtab: 'res',
  noleft: false,
  railCollapsed: false,
  searchOpen: false,
  filterOpen: false,
  editing: null,
  running: false,
  activeES: null,
  signing: false,
  chatting: false,
  signError: '',
  draftSign: {},
  dirtyAfterSign: {},
  flt: { q: '', status: '' },
  // PACS viewer state
  activeEvId: null,
  comparePrior: false,
  ctWindow: 'lung',
  ctSlice: 8,
  roi: true,
  heat: false,
  showTools: false,
  tool: 'pan',
  brightness: 1.0,
  contrast: 1.0,
  invert: false,
  origOnly: false,
  zoom: 1.0,
  panX: 0,
  panY: 0,
  annotations: {},
  renderSeq: 0,
  currentImg: null,
  currentHeatmap: null,
};

export function toast(msg) {
  const el = $('toast');
  el.textContent = msg;
  el.classList.add('on');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove('on'), 2800);
}

export async function apiJson(url, opts) {
  const r = await fetch(url, opts);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
  return data;
}

export function getDetail(cid = APP.caseId) { return APP.details[cid]; }
export function getCase(cid = APP.caseId) { return APP.details[cid]?.case; }
export function getRun(cid = APP.caseId) { return APP.runs[cid] || null; }

export function fmtStatus(s) {
  const m = {
    SUPPORTED: 'Supported',
    CONFLICTING: 'Conflict',
    INSUFFICIENT_EVIDENCE: 'Insufficient evidence',
  };
  return m[s] || (s ? s.charAt(0).toUpperCase() + s.slice(1).toLowerCase() : '');
}

const MODALITY_LABELS = {
  CXR: 'CXR',
  CT: 'CT',
  ECG: 'ECG',
  PRIOR_CXR: 'Prior CXR',
  PATHOLOGY: 'Pathology',
  LAB: 'Labs',
  FOOT_XR: 'Foot X-ray',
  KNEE_XR: 'Knee X-ray',
  ABD_US: 'Abdominal US',
  THYROID_US: 'Thyroid US',
  RENAL_US: 'Renal US',
};

export function fmtModality(m) {
  if (!m) return '';
  if (MODALITY_LABELS[m]) return MODALITY_LABELS[m];
  return String(m).replace(/_/g, ' ').toLowerCase().replace(/^./, c => c.toUpperCase());
}

export function fmtFilmTab(ev) {
  const mod = fmtModality(ev.modality);
  const rawView = (ev.view || '').split('(')[0].trim();
  if (!rawView || ev.modality === 'PRIOR_CXR' || ev.modality === 'PATHOLOGY' || ev.modality === 'LAB') {
    return `${ev.evidence_id} ${mod}`;
  }
  const shortView = rawView.replace(/^PA Frontal$/i, 'PA').replace(/^Axial Chest$/i, 'Chest');
  return `${ev.evidence_id} ${mod} ${shortView}`;
}

export function capWord(s) { return s ? s.charAt(0).toUpperCase() + s.slice(1) : ''; }

export function fmtUtc(ts) {
  if (!ts) return '';
  const m = String(ts).match(/^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})/);
  return m ? `${m[1]} ${m[2]} UTC` : String(ts);
}

export function fmtAuditAction(a) {
  const m = {
    PHYSICIAN_APPROVAL_SIGNED: 'Physician sign-off',
    PATIENT_PDF_EXPORTED: 'Patient PDF exported',
    PHYSICIAN_FOLLOWUP_QA: 'Physician follow-up Q&A',
    CASE_ANALYSIS_COMPLETED: 'Case analysis completed',
    PHI_CHECK_PASSED: 'De-identification verified',
  };
  return m[a] || String(a || '').replace(/_/g, ' ').toLowerCase().replace(/^./, c => c.toUpperCase());
}

export function statusPill(cid) {
  const run = getRun(cid);
  const appr = getDetail(cid)?.approval;
  if (appr?.approved && APP.dirtyAfterSign[cid]) return '<span class="pill wn">Re-sign needed</span>';
  if (appr?.approved) return '<span class="pill ok">Approved</span>';
  if (!run) return '<span class="pill">Pending</span>';
  if (run.verification.has_conflict_alert) return '<span class="pill bd">Conflict</span>';
  return `<span class="pill ok">${esc(fmtStatus(run.verification.status))}</span>`;
}

export function caseDotMeta(cid) {
  const run = getRun(cid);
  const appr = getDetail(cid)?.approval;
  if (appr?.approved && APP.dirtyAfterSign[cid]) return { cls: 'wn', title: 'Re-sign needed' };
  if (appr?.approved) return { cls: 'ok', title: 'Approved by physician' };
  if (!run) return { cls: '', title: 'Pending analysis' };
  if (run.verification.has_conflict_alert) return { cls: 'bd', title: 'Cross-modal conflict' };
  return { cls: 'ok', title: fmtStatus(run.verification.status) };
}

export function resetViewTransform() {
  APP.zoom = 1.0;
  APP.panX = 0;
  APP.panY = 0;
  APP.brightness = 1.0;
  APP.contrast = 1.0;
  APP.invert = false;
  APP.origOnly = false;
}

export function setProfileOpen(open) {
  const pop = $('profilePop');
  const btn = $('profileBtn');
  if (!pop || !btn) return;
  pop.hidden = !open;
  btn.setAttribute('aria-expanded', String(open));
}

export function syncProfileCard(name, lic) {
  const cleanName = (name || 'Dr. Adrian Chan').trim();
  const cleanLic = (lic || 'MCHK-88412').trim();
  const parts = cleanName.replace(/^Dr\.?\s*/i, '').split(/\s+/).filter(Boolean);
  const initials = parts.length >= 2
    ? (parts[0][0] + parts[parts.length - 1][0]).toUpperCase()
    : (parts[0]?.slice(0, 2) || 'AC').toUpperCase();
  $('avatarBadge').textContent = initials;
  $('avatarBadgeLg').textContent = initials;
  $('profName').textContent = cleanName;
  if ($('profNameBtn')) $('profNameBtn').textContent = cleanName;
  $('profLic').textContent = cleanLic;
}
