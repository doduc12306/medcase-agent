/* Medical record A4 paper view, physician edits, sign-off approval gate, and PDF export */
import {
  $, APP, apiJson, esc, fmtUtc, getCase, getDetail, getRun,
  statusPill, syncProfileCard, toast,
} from './state.js';

export function getRecordSections(c, run) {
  const ovr = APP.overrides[c.case_id] || {};
  const reviews = APP.evReviews[c.case_id] || {};
  const p = c.patient;

  const evLines = run
    ? run.evidence.map(e => {
        const rev = reviews[e.evidence_id];
        const tag = rev === 'confirmed' ? ' [Confirmed by physician]' : rev === 'rejected' ? ' [Excluded by physician]' : '';
        return `[${e.evidence_id}] ${e.modality} (${e.view}): ${e.finding_summary}${tag}`;
      }).join('\n')
    : 'Run analysis to retrieve grounded evidence.';

  const defaultInstructions = run?.verification?.has_conflict_alert
    ? 'Initial frontal X-ray shadow was not confirmed on follow-up imaging/labs. Follow physician guidance and seek care if symptoms worsen.'
    : 'Attend your scheduled follow-up appointment and seek urgent care for worsening shortness of breath, chest pain, high fever, or coughing up blood.';

  const base = [
    ['clinical', 'Clinical history & vitals',
      `${p.age}y ${p.sex} (${p.anonymized_id}). Chief complaint: ${p.chief_complaint}.\n${p.history_of_present_illness}\nVitals: ${Object.entries(p.vitals || {}).map(([k, v]) => `${k} ${v}`).join(', ')}.`],
    ['evidence', 'Retrieved multi-modal evidence', evLines],
    ['impression', 'Final impression (editable before sign-off)',
      run ? run.report.primary_diagnosis : 'Pending AI analysis.'],
    ['instructions', 'Patient follow-up instructions (included in patient PDF)',
      defaultInstructions],
  ];
  return base.map(([k, title, ai]) => ({ k, title, ai, text: ovr[k] ? ovr[k].text : ai, by: ovr[k]?.by || null }));
}

export function buildMedicalRecordHTML(c, run) {
  if (!run) {
    return `<div class="rec-empty">
      <div class="empty-ico" aria-hidden="true"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg></div>
      <div class="empty-title">${APP.running ? `Drafting record for ${esc(c.case_id)}…` : 'Medical record not drafted yet'}</div>
      <div class="empty-sub">${APP.running
        ? 'Selectively retrieving relevant studies and grounding clinical findings.'
        : `Run imaging analysis for ${esc(c.case_id)} to generate an evidence-grounded draft, physician sign-off gate, and bilingual patient PDF.`}</div>
      ${APP.running
        ? ''
        : '<button type="button" class="pri empty-cta" data-act="analyze">Analyze case</button>'}
    </div>`;
  }

  const detail = getDetail(c.case_id);
  const appr = detail?.approval;
  const conflict = run?.verification?.has_conflict_alert;
  const secs = getRecordSections(c, run);
  const picks = APP.pickedSec[c.case_id] || new Set();
  const props = APP.proposals[c.case_id] || {};
  const isApproved = Boolean(appr?.approved);
  const needsResign = isApproved && Boolean(APP.dirtyAfterSign[c.case_id]);
  const pdfReady = isApproved && !needsResign && Boolean(run);

  return `
    <div class="rbar noprint">
      <b>Case record</b>
      ${statusPill(c.case_id)}
      <span class="sp"></span>
      <select id="pdfLangSel" aria-label="Patient PDF language">
        <option value="bilingual">PDF: English + 廣東話 (HK)</option>
        <option value="en">PDF: English only</option>
        <option value="yue-hk">PDF: 廣東話 (HK)</option>
      </select>
      ${!pdfReady ? `<button type="button" data-act="jump-sign">${needsResign ? 'Re-sign ↓' : 'Sign off ↓'}</button>` : ''}
      <button type="button" class="pri" id="btnExportPdf" ${pdfReady ? '' : 'disabled'}>Download PDF + QR</button>
      <button type="button" id="btnPrintRecord">Print</button>
    </div>

    <div id="paper">
      ${pdfReady ? '' : '<div class="wm" aria-hidden="true">Draft</div>'}
      <div style="display:flex;justify-content:space-between;font-size:13px">
        <span>Thoracic imaging workstation</span>
        <span class="mono">${esc(c.case_id)} · ${esc(c.patient.anonymized_id)}</span>
      </div>
      <h1>Case-level diagnostic report</h1>
      <div style="text-align:center;font-size:12.5px;color:#555;margin-bottom:14px">${esc(c.scenario_tag)} · De-identified</div>

      ${conflict ? `<div class="note conflict"><b>Cross-modal conflict alert:</b> ${esc(run.report.conflict_banner_message)}</div>` : ''}

      ${secs.map(s => `
        <div class="sec ${picks.has(s.k) ? 'pick' : ''}">
          <h4>${esc(s.title)} ${s.by ? `<span class="tag">${esc(s.by)}</span>` : ''}
            <span class="act noprint">
              <button type="button" data-edit-sec="${s.k}">Edit</button>
              ${s.by ? `<button type="button" data-restore-sec="${s.k}">Restore AI draft</button>` : ''}
              <label><input type="checkbox" data-pick-sec="${s.k}" ${picks.has(s.k) ? 'checked' : ''}> Ask AI to revise</label>
            </span>
          </h4>
          ${APP.editing === s.k
            ? `<textarea id="secEditor" aria-label="Edit ${esc(s.title)}">${esc(s.text)}</textarea>
               <div class="noprint" style="margin-top:6px;display:flex;gap:6px">
                 <button type="button" class="pri" data-save-sec="${s.k}">Save edit</button>
                 <button type="button" data-act="cancel-edit">Cancel</button>
               </div>`
            : `<div class="txt">${esc(s.text)}</div>`}
          ${props[s.k] ? `<div class="prop noprint"><b>AI revision proposal:</b>\n${esc(props[s.k])}\n<div style="margin-top:6px"><button type="button" class="pri" data-apply-prop="${s.k}">Apply</button> <button type="button" data-drop-prop="${s.k}">Discard</button></div></div>` : ''}
        </div>`).join('')}

      <div class="signgate noprint" id="signgate">
        <h3 style="margin-bottom:10px">Physician verification &amp; sign-off</h3>
        <div class="row" style="margin-bottom:10px">
          <div style="flex:1;min-width:160px">
            <label for="docNameIn">Physician name</label>
            <input id="docNameIn" name="doctor_name" value="${esc(APP.draftSign[c.case_id]?.name ?? appr?.doctor_name ?? 'Dr. A. Chan')}" placeholder="e.g., Dr. A. Chan…">
          </div>
          <div style="width:160px">
            <label for="docLicIn">License ID</label>
            <input id="docLicIn" name="doctor_license_id" spellcheck="false" value="${esc(APP.draftSign[c.case_id]?.lic ?? appr?.doctor_license_id ?? 'HKMC-88412')}" placeholder="e.g., HKMC-88412…">
          </div>
        </div>
        ${conflict ? `
          <div style="margin-bottom:10px">
            <label for="conflictNoteIn" style="color:#b42318">Conflict resolution note (required to unlock PDF)</label>
            <textarea id="conflictNoteIn" placeholder="Document clinical adjudication (e.g., Lateral CXR, CT lung window &amp; normal CRP confirm superimposition artifact; no pneumonia)…">${esc(APP.draftSign[c.case_id]?.conflictNote ?? appr?.conflict_resolution_note ?? '')}</textarea>
          </div>` : ''}
        <div class="row">
          <button type="button" class="pri" id="btnSignApprove" ${!run || APP.signing ? 'disabled' : ''}>${APP.signing ? 'Signing…' : (needsResign ? 'Re-sign & update patient PDF' : 'Approve & unlock patient PDF')}</button>
          <span class="sm" style="color:${pdfReady ? '#0f7a5a' : needsResign ? '#9a6200' : '#5d6b80'}">${pdfReady ? `Signed by ${esc(appr.doctor_name)} (${esc(appr.doctor_license_id)})` : needsResign ? 'Draft edited after sign-off — re-sign to update PDF' : 'Patient PDF stays locked until physician sign-off'}</span>
        </div>
        ${APP.signError ? `<div class="field-err" role="alert">${esc(APP.signError)}</div>` : ''}
      </div>

      <div class="note" style="margin-top:14px">
        ${pdfReady
          ? `<b>Physician verified:</b> Reviewed and signed off by ${esc(appr.doctor_name)} (${esc(appr.doctor_license_id)}) at ${esc(fmtUtc(appr.approved_at_utc))}.`
          : '<b>Clinical safety notice:</b> AI-assisted draft. Must be verified and signed off by a licensed physician before clinical action or patient handover.'}
      </div>
    </div>`;
}

export async function signAndApprove({ onRenderCenter, onSigned }) {
  const cid = APP.caseId;
  const run = getRun(cid);
  if (!cid || !run || APP.signing) return;
  APP.signError = '';

  const name = $('docNameIn')?.value ?? 'Dr. A. Chan';
  const lic = $('docLicIn')?.value ?? 'HKMC-88412';
  const conflictNote = $('conflictNoteIn') ? $('conflictNoteIn').value : null;
  APP.draftSign[cid] = { name, lic, conflictNote: conflictNote ?? '' };

  const secs = getRecordSections(getCase(cid), run);
  const impSec = secs.find(s => s.k === 'impression');
  const instSec = secs.find(s => s.k === 'instructions');
  const overrideImp = impSec && impSec.text.trim() !== impSec.ai.trim() ? impSec.text.trim() : null;
  const overrideInst = instSec && instSec.text.trim() !== instSec.ai.trim() ? instSec.text.trim() : null;

  APP.signing = true;
  onRenderCenter();
  try {
    const rec = await apiJson(`/api/cases/${cid}/approve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        doctor_name: name || 'Dr. A. Chan',
        doctor_license_id: lic || 'HKMC-88412',
        clinical_override_impression: overrideImp,
        patient_instructions_override: overrideInst,
        conflict_resolution_note: conflictNote,
      }),
    });
    APP.details[cid].approval = rec;
    APP.runs[cid].is_approved = true;
    APP.runs[cid].approval_doctor = rec.doctor_name;
    APP.dirtyAfterSign[cid] = false;
    delete APP.draftSign[cid];
    syncProfileCard(rec.doctor_name, rec.doctor_license_id);
    APP.audits[cid] = await apiJson(`/api/cases/${cid}/audit`);
    toast('Signed off — patient PDF unlocked.');
    APP.signing = false;
    onSigned();
  } catch (err) {
    APP.signing = false;
    APP.signError = err.message;
    onRenderCenter();
    if ($('conflictNoteIn')) $('conflictNoteIn').focus();
  }
}
