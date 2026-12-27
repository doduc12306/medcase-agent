/* Streamlined 2-pane imaging workspace: unified bar, film/record center, and 3-tab right inspector */
import {
  $, APP, apiJson, esc, fmtStatus, getCase, getDetail, getRun, renderMd, statusPill, toast,
} from './state.js';
import { prefetchEvidenceImages, renderFilmStage } from './viewer.js';
import { buildMedicalRecordHTML, getRecordSections } from './record.js';

export function toggleFull(on = !document.body.classList.contains('fs')) {
  document.body.classList.toggle('fs', on);
  if (!on) document.body.classList.remove('fsimg');
  $('fsbtn').textContent = on ? '✕ Exit (Esc)' : '⛶ Full screen';
  $('fspanel').textContent = document.body.classList.contains('fsimg') ? 'Show inspector' : 'Films only';
  $('fspanel').style.display = on ? '' : 'none';
}

export function abortAnalysis(silent = false) {
  if (APP.activeES) {
    APP.activeES.close();
    APP.activeES = null;
  }
  if (APP.running) {
    APP.running = false;
    if (!silent) toast('Analysis canceled.');
  }
}

export function renderExamPage() {
  const c = getCase();
  if (!c) return;
  const run = getRun();

  $('barCase').innerHTML = `
    <button type="button" class="back-btn" data-act="home" title="Back to patient worklist">← Worklist</button>
    <b class="mono">${esc(c.case_id)}</b>
    <span class="mu sm">${esc(c.patient.anonymized_id)} · ${c.patient.age}${c.patient.sex}</span>
    ${statusPill(c.case_id)}`;

  $('mexam').className = APP.tab === 'exam' ? 'on' : '';
  $('mexam').setAttribute('aria-selected', String(APP.tab === 'exam'));
  $('mrep').className = APP.tab === 'rep' ? 'on' : '';
  $('mrep').setAttribute('aria-selected', String(APP.tab === 'rep'));

  // On empty Films stage, primary Analyze CTA lives centered inside the film frame (avoid duplicate corner button)
  const showBarAnalyze = APP.running || Boolean(run) || APP.tab !== 'exam';
  $('banalyze').style.display = showBarAnalyze ? '' : 'none';
  $('banalyze').className = run ? '' : 'pri';
  $('banalyze').disabled = APP.running;
  $('banalyze').textContent = APP.running ? 'Analyzing…' : (run ? 'Re-analyze' : 'Analyze case');
  $('bcancel').style.display = APP.running ? '' : 'none';

  renderCenterPanel(c, run);
  renderRightPanel(c, run);
}

export function renderCenterPanel(c, run) {
  const isExam = APP.tab === 'exam';
  $('img').style.display = isExam ? 'flex' : 'none';
  $('tab').style.display = isExam ? 'none' : 'block';

  if (!isExam) {
    $('tab').innerHTML = buildMedicalRecordHTML(c, run);
    return;
  }
  renderFilmStage(c, run);
}

function renderCaseInfoHTML(c, run) {
  const detail = getDetail(c.case_id);
  const phiOk = detail?.phi_check?.passed !== false;
  const p = c.patient;
  const steps = APP.liveSteps[c.case_id] || [];
  const vitals = Object.entries(p.vitals || {}).map(([k, v]) => `<span><b>${esc(k)}:</b> ${esc(v)}</span>`).join(' · ');

  return `
    <h2>${esc(c.title)}</h2>
    <div class="row" style="margin-top:6px">
      <span class="mu sm mono">${esc(p.anonymized_id)} · ${p.age}${p.sex}</span>
      <span class="pill ${phiOk ? 'ok' : 'bd'}">${phiOk ? 'De-identified' : 'PHI detected'}</span>
    </div>
    <p><b>Chief complaint:</b> ${esc(p.chief_complaint)}</p>
    <p><b>History:</b> ${esc(p.history_of_present_illness)}</p>
    ${vitals ? `<p class="sm">${vitals}</p>` : ''}
    ${(p.risk_factors || []).length ? `<details open><summary>Risk factors</summary><ul style="margin:6px 0 0 18px" class="sm">${p.risk_factors.map(r => `<li>${esc(r)}</li>`).join('')}</ul></details>` : ''}
    <details open>
      <summary>Study manifest (${c.studies.length})</summary>
      <div style="margin-top:6px">${c.studies.map(s => {
        const fetched = run?.fetched_study_ids?.includes(s.study_id);
        const skipped = run?.skipped_study_ids?.includes(s.study_id);
        return `<div class="cinfo-row">
          <span><b>${esc(s.modality)}</b> · ${esc(s.view)}</span>
          <span class="mono" style="color:${fetched ? 'var(--ok)' : skipped ? 'var(--mu)' : 'var(--ac)'}">${fetched ? 'Opened' : skipped ? 'Skipped' : 'Metadata'}</span>
        </div>`;
      }).join('')}</div>
    </details>
    ${steps.length ? `<details ${APP.running ? 'open' : ''}>
      <summary>Retrieval steps (${steps.length})</summary>
      <div style="margin-top:8px">${steps.map((st, i) => `<div class="step sm"><b>${i + 1}.</b> ${esc(st)}</div>`).join('')}</div>
    </details>` : ''}
    <details><summary>Data provenance</summary><p class="sm mu">${esc(c.provenance_disclosure)}</p></details>`;
}

function buildCaseChips(run, revPicks) {
  if (revPicks.length) return ['Make more concise', 'Clarify uncertainty and follow-up'];
  if (!run) return [];

  const mods = new Set((run.evidence || []).map(e => e.modality));
  const chips = [
    run.verification.has_conflict_alert
      ? 'Why did the system flag a conflict?'
      : 'Why did the system reach this verdict?',
  ];

  if (mods.has('PRIOR_CXR')) chips.push('Compare with the prior chest X-ray');
  if (mods.has('CT') && mods.has('PATHOLOGY')) chips.push('Check CT nodule & pathology concordance');
  else if (mods.has('CT') && mods.has('LAB')) chips.push('Check CT lung window & lab results');
  else if (mods.has('CT')) chips.push('Summarize chest CT findings');
  else if (mods.has('PATHOLOGY')) chips.push('Summarize pathology biopsy findings');
  else if (mods.has('LAB')) chips.push('Check inflammatory lab markers');

  chips.push(
    run.report.guideline_references?.length
      ? 'Which clinical guidelines apply?'
      : 'Summarize key clinical next steps'
  );
  return chips.slice(0, 3);
}

export function renderRightPanel(c, run) {
  $('rres').className = APP.rtab === 'res' ? 'on' : '';
  $('rres').setAttribute('aria-selected', String(APP.rtab === 'res'));
  $('rinfo').className = APP.rtab === 'info' ? 'on' : '';
  $('rinfo').setAttribute('aria-selected', String(APP.rtab === 'info'));
  $('rchat').className = APP.rtab === 'chat' ? 'on' : '';
  $('rchat').setAttribute('aria-selected', String(APP.rtab === 'chat'));

  $('res').style.display = APP.rtab === 'res' ? 'block' : 'none';
  $('cinfo').style.display = APP.rtab === 'info' ? 'block' : 'none';
  $('msgs').style.display = APP.rtab === 'chat' ? 'block' : 'none';
  $('askbar').style.display = APP.rtab === 'chat' ? 'block' : 'none';

  $('cinfo').innerHTML = renderCaseInfoHTML(c, run);

  let html = '';
  if (APP.running) {
    const st = APP.liveSteps[c.case_id] || [];
    html += `<div class="openbar"><span>Analyzing case…</span><span class="cnt">${st.length}</span></div>
      <div class="pad">${st.map((s, i) => `<div class="step sm"><b>${i + 1}.</b> ${esc(s)}</div>`).join('')}</div>`;
  } else if (!run) {
    html += `<div class="openbar"><span>Awaiting analysis</span><span class="cnt">0</span></div>
      <div class="pad"><div class="mu sm" style="margin-bottom:12px">No imaging retrieved yet. Review <b>Case info</b> or click <b>Analyze case</b> to start selective retrieval.</div>
      <button type="button" class="pri" data-act="analyze" style="width:100%">Analyze case</button></div>`;
  } else {
    const v = run.verification;
    const r = run.report;
    const reviews = APP.evReviews[c.case_id] || {};
    html += `<div class="openbar ${v.has_conflict_alert ? 'conflict' : ''}">
      <span>${v.has_conflict_alert ? '⚠ Cross-modal conflict' : '✓ ' + esc(fmtStatus(v.status))}</span>
      <span class="cnt">${(v.consistency_score * 100).toFixed(0)}%</span>
    </div>
    <div class="series">Opened ${run.telemetry.studies_fetched}/${run.telemetry.studies_total} studies · ${run.telemetry.studies_skipped} skipped · −${run.telemetry.estimated_token_savings_pct}% tokens · ${(run.telemetry.total_latency_ms / 1000).toFixed(1)} s</div>`;

    if (v.has_conflict_alert) {
      html += `<div class="alert"><b>Cross-modal conflict alert</b>${esc(r.conflict_banner_message)}</div>`;
    } else {
      html += `<div class="alert ok"><b>Primary assessment (AI draft)</b>${esc(r.primary_diagnosis)}</div>`;
    }

    html += `<div class="grp"><span>Evidence &amp; cross-modal check</span><span class="cnt">${run.evidence.length}</span></div>`;
    for (const ev of run.evidence) {
      const sc = (v.cross_modal_scores || []).find(s => s.evidence_id === ev.evidence_id);
      const st = reviews[ev.evidence_id];
      const barW = sc ? Math.min(100, Math.max(12, Math.abs(sc.relative_margin) * 500 + 25)) : Math.round(ev.confidence * 100);
      const isNeg = sc ? (sc.relative_margin <= -0.015) : ev.finding_polarity === 'negative';
      const scText = sc
        ? (ev.modality === 'PRIOR_CXR' && sc.relative_margin <= 0.015
            ? 'Normal baseline'
            : sc.supports_hypothesis
              ? 'Supports finding'
              : sc.relative_margin > -0.015
                ? 'Borderline / weak'
                : 'Normal / refutes') + ` (${sc.relative_margin >= 0 ? '+' : ''}${sc.relative_margin.toFixed(3)})`
        : esc(ev.view);
      html += `<div class="si ${st === 'rejected' ? 'rj' : ''}">
        <div>
          <button type="button" class="ec ${!APP.comparePrior && APP.activeEvId === ev.evidence_id ? 'sel' : ''}" data-sel-ev="${ev.evidence_id}">${ev.evidence_id}</button>
          <b>${esc(ev.modality)}</b> · ${esc(ev.key_pathology)}${st === 'confirmed' ? ' ✓' : ''}
          <div class="sm mu" style="margin-top:2px">${scText}</div>
        </div>
        <div class="mb ${isNeg ? 'neg' : ''}" title="Confidence ${Math.round(ev.confidence * 100)}%"><i style="width:${barW}%"></i></div>
        <div>
          <button type="button" class="mini ${st === 'confirmed' ? 'on' : ''}" data-ev-rev="confirmed:${ev.evidence_id}" aria-label="Confirm ${ev.evidence_id}" title="Confirm in record">✓</button>
          <button type="button" class="mini ${st === 'rejected' ? 'on' : ''}" data-ev-rev="rejected:${ev.evidence_id}" aria-label="Exclude ${ev.evidence_id}" title="Exclude in record">✕</button>
        </div>
      </div>`;
    }

    html += `<div class="grp"><span>Cited clinical findings</span><span class="cnt">${r.cited_statements.length}</span></div>`;
    for (const stmt of r.cited_statements) {
      const btns = stmt.evidence_ids.map(id => `<button type="button" class="ec" data-sel-ev="${id}">${id}</button>`).join('');
      html += `<div class="ev-stmt">${esc(stmt.sentence)} <div style="margin-top:4px">${btns}</div></div>`;
    }

    if (r.guideline_references?.length) {
      const cleanRefs = r.guideline_references.map(g => String(g).replace(/^[A-Z0-9-]+:\s*/, '').trim());
      html += `<div class="grp"><span>Clinical references</span><span class="cnt">${cleanRefs.length}</span></div>
        <div class="pad sm mu" style="padding-top:8px;padding-bottom:4px">
          <ul style="margin:0 0 0 16px;display:flex;flex-direction:column;gap:4px">${cleanRefs.map(g => `<li>${esc(g)}</li>`).join('')}</ul>
        </div>`;
    }
    html += `<div class="pad"><button type="button" class="pri" data-act="tab" data-t="rep" style="width:100%">Review record, sign off &amp; export PDF</button></div>`;
  }
  $('res').innerHTML = html;

  const chatList = APP.chats[c.case_id] || [];
  $('msgs').innerHTML = chatList.map(m => {
    const cites = (m.cites || []).map(id => `<button type="button" class="ec" data-sel-ev="${id}">${id}</button>`).join('');
    const body = m.r === 'a' ? renderMd(m.t) : esc(m.t);
    return `<div class="msg ${m.r}"><div class="msg-body">${body}</div>${cites ? `<div style="margin-top:6px">${cites}</div>` : ''}${m.src ? `<span class="src">${esc(m.src)}</span>` : ''}</div>`;
  }).join('');
  $('msgs').scrollTop = 1e9;

  const revPicks = APP.tab === 'rep' ? [...(APP.pickedSec[c.case_id] || [])] : [];
  $('ctx').innerHTML = revPicks.length
    ? `<span class="pill wn">Revising section(s): ${revPicks.join(', ')}</span>`
    : (APP.activeEvId ? `<span class="pill">Active film: ${APP.activeEvId}</span>` : '');

  const quickChips = buildCaseChips(run, revPicks);
  $('chips').innerHTML = quickChips.map(q => `<button type="button" data-chip="${esc(q)}">${esc(q)}</button>`).join('');
  $('chips').style.display = quickChips.length ? 'flex' : 'none';
  $('bsend').disabled = APP.chatting;
  $('bsend').textContent = APP.chatting ? 'Sending…' : 'Send';
}

export function startLiveAnalysis(onDone) {
  const cid = APP.caseId;
  if (!cid || APP.running) return;
  abortAnalysis(true);
  APP.running = true;
  APP.tab = 'exam';
  APP.rtab = 'res';
  APP.comparePrior = false;
  APP.liveSteps[cid] = [];
  renderExamPage();

  const es = new EventSource(`/api/cases/${cid}/run/stream`);
  APP.activeES = es;
  const onEv = ev => {
    if (APP.activeES !== es) return;
    const d = JSON.parse(ev.data);
    if (d.event_type === 'step' || d.event_type === 'tool_call' || d.event_type === 'evidence' || d.event_type === 'verification') {
      APP.liveSteps[cid].push(`[${d.node}] ${d.message}`);
      renderRightPanel(getCase(cid), getRun(cid));
    }
    if (d.event_type === 'done') {
      es.close();
      APP.activeES = null;
      APP.running = false;
      APP.runs[cid] = d.payload;
      prefetchEvidenceImages(d.payload);
      if (d.payload.evidence?.length) {
        APP.activeEvId = d.payload.evidence[0].evidence_id;
        const ctEv = d.payload.evidence.find(x => x.modality === 'CT');
        if (ctEv) { APP.ctSlice = ctEv.slice_index ?? 8; APP.ctWindow = ctEv.ct_window || 'lung'; }
      }
      apiJson(`/api/cases/${cid}/audit`).then(a => { APP.audits[cid] = a; onDone?.(); }).catch(() => {});
      toast(`Analysis complete: ${fmtStatus(d.payload.verification.status)}`);
      renderExamPage();
      onDone?.();
    } else if (d.event_type === 'error') {
      es.close();
      APP.activeES = null;
      APP.running = false;
      toast('Analysis error: ' + d.message);
      renderExamPage();
      onDone?.();
    }
  };
  ['step', 'tool_call', 'evidence', 'verification', 'report', 'done', 'error'].forEach(t => es.addEventListener(t, onEv));
  es.onerror = () => {
    if (APP.activeES !== es) return;
    es.close();
    APP.activeES = null;
    APP.running = false;
    toast('Connection interrupted during analysis. Please retry.');
    renderExamPage();
    onDone?.();
  };
}

export async function sendChat(text) {
  const cid = APP.caseId;
  const q = (text ?? $('cin').value ?? '').trim();
  if (!cid || !q || APP.chatting) return;
  $('cin').value = '';
  APP.rtab = 'chat';

  const run = getRun(cid);
  const chat = APP.chats[cid] || (APP.chats[cid] = []);
  chat.push({ r: 'u', t: q, cites: [], src: '' });

  if (!run) {
    chat.push({ r: 'a', t: 'Click “Analyze case” first so the agent retrieves grounded evidence [E1], [E2] before answering follow-up questions.', cites: [], src: 'Safety guard' });
    renderRightPanel(getCase(cid), run);
    return;
  }

  APP.chatting = true;
  const pending = { r: 'a', t: 'Replying…', cites: [], src: '' };
  chat.push(pending);
  renderRightPanel(getCase(cid), run);

  const picks = [...(APP.pickedSec[cid] || [])];
  try {
    if (APP.tab === 'rep' && picks.length) {
      const secs = getRecordSections(getCase(cid), run).filter(s => picks.includes(s.k));
      for (const s of secs) {
        const res = await apiJson(`/api/cases/${cid}/chat`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: `Revise the "${s.title}" section based on retrieved evidence. Current text: "${s.text}". Physician request: ${q}` }),
        });
        APP.proposals[cid][s.k] = res.answer;
      }
      pending.t = `Drafted revision proposal for ${picks.length} section(s). Review the box in the record and click Apply or Discard.`;
      pending.src = 'Grounded revision';
      APP.chatting = false;
      renderCenterPanel(getCase(cid), run);
      renderRightPanel(getCase(cid), run);
      return;
    }

    const res = await apiJson(`/api/cases/${cid}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q }),
    });
    pending.t = res.answer;
    pending.cites = res.cited_evidence_ids || [];
    const bk = res.backend || '';
    pending.src = bk && !bk.includes('mock') && !bk.includes('fallback')
      ? `${bk} · grounded in case evidence`
      : 'Grounded summary (LLM offline / preview mode)';
  } catch (err) {
    pending.t = 'Could not answer: ' + err.message;
    pending.src = 'Error';
  } finally {
    APP.chatting = false;
  }
  renderRightPanel(getCase(cid), run);
}
