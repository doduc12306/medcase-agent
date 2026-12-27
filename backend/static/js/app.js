/* Application entry point: Gemini-style sidebar routing, search/filter toggles, bootstrap, and events */
import {
  $, APP, apiJson, getCase, getDetail, getRun,
  resetViewTransform, setProfileOpen, toast,
} from './state.js';
import { filteredCases, renderCaseRailList, renderNav, renderSubpage } from './pages.js';
import { initCanvasInteraction, paintCanvas } from './viewer.js';
import { signAndApprove } from './record.js';
import {
  abortAnalysis, renderCenterPanel, renderExamPage,
  renderRightPanel, sendChat, startLiveAnalysis, toggleFull,
} from './workstation.js';

function setRailOpen(open) {
  APP.railCollapsed = !open;
  document.body.classList.toggle('rail-collapsed', APP.railCollapsed);
  $('btnToggleRail')?.setAttribute('aria-expanded', String(open));
}

function setSearchOpen(open) {
  APP.searchOpen = open;
  const wrap = $('railSearchWrap');
  const btn = $('btnSearchToggle');
  if (wrap) wrap.hidden = !open;
  if (btn) btn.setAttribute('aria-expanded', String(open));
  if (open) {
    $('railSearch')?.focus();
  } else if (APP.flt.q) {
    APP.flt.q = '';
    if ($('railSearch')) $('railSearch').value = '';
    renderCaseRailList();
  }
}

function ensureCaseChatSeed(cid) {
  const c = getCase(cid);
  if (c && (!APP.chats[cid] || !APP.chats[cid].length)) {
    APP.chats[cid] = [{
      r: 'a',
      t: `Loaded anonymized case ${c.case_id} (${c.patient.anonymized_id}, ${c.patient.age}${c.patient.sex}).\nChief complaint: ${c.patient.chief_complaint}.\n\nClick “Analyze case” to run on-demand selective retrieval and 2-tier cross-modal verification.`,
      cites: [],
      src: 'Clinical workstation',
    }];
  }
}

function renderActiveView() {
  document.body.dataset.page = APP.page;
  renderNav();
  renderCaseRailList();
  if (APP.page === 'workstation') {
    ensureCaseChatSeed(APP.caseId);
    renderExamPage();
  } else {
    renderSubpage();
  }
}

function selectCase(cid, { page = APP.page, tab = null } = {}) {
  if (!cid) return;
  if (APP.caseId !== cid) {
    abortAnalysis(true);
    APP.caseId = cid;
    APP.editing = null;
    APP.signError = '';
    APP.activeEvId = null;
    APP.comparePrior = false;
    resetViewTransform();
    const run = getRun(cid);
    APP.rtab = run ? 'res' : 'info';
    if (run && run.evidence.length) {
      APP.activeEvId = run.evidence[0].evidence_id;
      const ctEv = run.evidence.find(x => x.modality === 'CT');
      if (ctEv) { APP.ctSlice = ctEv.slice_index ?? 8; APP.ctWindow = ctEv.ct_window || 'lung'; }
    }
  }
  APP.page = page;
  if (tab) APP.tab = tab;
  if (page !== 'workstation') toggleFull(false);
  renderActiveView();
}

function goTab(page) {
  if (page !== 'workstation') toggleFull(false);
  if (page !== 'worklist' && !APP.caseId && APP.cases.length) {
    APP.caseId = APP.cases[0].case_id;
    APP.rtab = getRun(APP.caseId) ? 'res' : 'info';
  }
  APP.page = page;
  renderActiveView();
}

async function bootstrap() {
  try {
    APP.health = await apiJson('/api/health');
    const raw = (APP.health.app_name || '').trim();
    const name = raw && !['MedCase Agent', 'RadTrace'].includes(raw) ? raw : '<Name>';
    $('brandText').textContent = name;
    document.title = name;
  } catch (e) {
    toast('Could not reach backend server.');
  }

  try {
    const res = await apiJson('/api/cases');
    APP.cases = res.cases || [];
    await Promise.all(APP.cases.map(async c => {
      APP.details[c.case_id] = await apiJson(`/api/cases/${c.case_id}`);
      APP.audits[c.case_id] = await apiJson(`/api/cases/${c.case_id}/audit`);
      APP.chats[c.case_id] = [];
      APP.overrides[c.case_id] = {};
      APP.proposals[c.case_id] = {};
      APP.pickedSec[c.case_id] = new Set();
      APP.evReviews[c.case_id] = {};
      APP.liveSteps[c.case_id] = [];
    }));
    if (APP.cases.length) {
      APP.caseId = APP.cases[0].case_id;
      APP.rtab = getRun(APP.caseId) ? 'res' : 'info';
    }
    APP.page = 'worklist';
  } catch (e) {
    toast('Failed to load cases: ' + e.message);
  }
  renderActiveView();
}

function handleSignOff() {
  return signAndApprove({
    onRenderCenter: () => renderCenterPanel(getCase(), getRun()),
    onSigned: () => renderActiveView(),
  });
}

function onAnalysisUpdate() {
  renderCaseRailList();
  if (APP.page !== 'workstation') renderSubpage();
}

/* Delegated event listeners */
document.addEventListener('click', async e => {
  if (e.target.closest('#profileBtn')) {
    setProfileOpen($('profilePop').hidden);
    return;
  }
  if (!$('profilePop').hidden && !e.target.closest('.profile-wrap')) {
    setProfileOpen(false);
  }

  if (e.target.closest('#wlQuickOpen')) {
    const first = filteredCases()[0];
    if (first) selectCase(first.case_id, { page: 'workstation', tab: 'exam' });
    return;
  }

  const openCase = e.target.closest('[data-open-case]');
  if (openCase) {
    selectCase(openCase.dataset.openCase, { page: 'workstation', tab: 'exam' });
    return;
  }

  const pickCase = e.target.closest('[data-select-case]');
  if (pickCase) {
    const targetPage = APP.page === 'worklist' ? 'workstation' : APP.page;
    selectCase(pickCase.dataset.selectCase, { page: targetPage });
    return;
  }

  const railFlt = e.target.closest('[data-rail-flt]');
  if (railFlt) {
    APP.flt.status = railFlt.dataset.railFlt;
    renderCaseRailList();
    if (APP.page === 'worklist') renderSubpage();
    return;
  }

  const openEv = e.target.closest('[data-open-ev]');
  if (openEv) {
    const [cid, eid] = openEv.dataset.openEv.split(':');
    selectCase(cid, { page: 'workstation', tab: 'exam' });
    APP.activeEvId = eid;
    const ev = getRun(cid)?.evidence?.find(x => x.evidence_id === eid);
    if (ev && ev.modality === 'CT') { APP.ctSlice = ev.slice_index ?? 8; APP.ctWindow = ev.ct_window || 'lung'; }
    renderExamPage();
    return;
  }

  const goBtn = e.target.closest('[data-go]');
  if (goBtn) { goTab(goBtn.dataset.go); return; }

  const selEv = e.target.closest('[data-sel-ev]');
  if (selEv) {
    APP.comparePrior = false;
    APP.activeEvId = selEv.dataset.selEv;
    resetViewTransform();
    const run = getRun();
    const ev = run?.evidence?.find(x => x.evidence_id === APP.activeEvId);
    if (ev && ev.modality === 'CT') { APP.ctSlice = ev.slice_index ?? 8; APP.ctWindow = ev.ct_window || 'lung'; }
    APP.page = 'workstation';
    APP.tab = 'exam';
    renderActiveView();
    return;
  }

  const ctwin = e.target.closest('[data-ctwin]');
  if (ctwin) { APP.ctWindow = ctwin.dataset.ctwin; renderCenterPanel(getCase(), getRun()); return; }

  const toolBtn = e.target.closest('[data-tool]');
  if (toolBtn) { APP.tool = toolBtn.dataset.tool; renderCenterPanel(getCase(), getRun()); return; }

  const evRev = e.target.closest('[data-ev-rev]');
  if (evRev) {
    const [st, eid] = evRev.dataset.evRev.split(':');
    const map = APP.evReviews[APP.caseId];
    if (map[eid] === st) delete map[eid]; else map[eid] = st;
    renderRightPanel(getCase(), getRun());
    if (APP.tab === 'rep') renderCenterPanel(getCase(), getRun());
    toast(map[eid] ? `${eid} marked ${map[eid]} in record.` : `${eid} review cleared.`);
    return;
  }

  const chip = e.target.closest('[data-chip]');
  if (chip) { sendChat(chip.dataset.chip); return; }

  const editSec = e.target.closest('[data-edit-sec]');
  if (editSec) {
    APP.editing = editSec.dataset.editSec;
    renderCenterPanel(getCase(), getRun());
    $('secEditor')?.focus();
    return;
  }

  const saveSec = e.target.closest('[data-save-sec]');
  if (saveSec) {
    const k = saveSec.dataset.saveSec;
    APP.overrides[APP.caseId][k] = { text: $('secEditor').value, by: 'Edited by physician' };
    if (getDetail(APP.caseId)?.approval?.approved && (k === 'impression' || k === 'instructions')) {
      APP.dirtyAfterSign[APP.caseId] = true;
    }
    APP.editing = null;
    renderActiveView();
    toast(APP.dirtyAfterSign[APP.caseId] ? 'Draft updated — re-sign to update patient PDF.' : 'Draft edit saved.');
    return;
  }

  const restoreSec = e.target.closest('[data-restore-sec]');
  if (restoreSec) {
    const k = restoreSec.dataset.restoreSec;
    delete APP.overrides[APP.caseId][k];
    if (getDetail(APP.caseId)?.approval?.approved && (k === 'impression' || k === 'instructions')) {
      APP.dirtyAfterSign[APP.caseId] = true;
    }
    renderActiveView();
    toast('Restored original AI draft.');
    return;
  }

  const applyProp = e.target.closest('[data-apply-prop]');
  if (applyProp) {
    const k = applyProp.dataset.applyProp;
    APP.overrides[APP.caseId][k] = { text: APP.proposals[APP.caseId][k], by: 'AI revised · physician accepted' };
    if (getDetail(APP.caseId)?.approval?.approved && (k === 'impression' || k === 'instructions')) {
      APP.dirtyAfterSign[APP.caseId] = true;
    }
    delete APP.proposals[APP.caseId][k];
    APP.pickedSec[APP.caseId].delete(k);
    renderActiveView();
    return;
  }

  const dropProp = e.target.closest('[data-drop-prop]');
  if (dropProp) { delete APP.proposals[APP.caseId][dropProp.dataset.dropProp]; renderCenterPanel(getCase(), getRun()); return; }

  if (e.target.closest('#btnSignApprove')) { await handleSignOff(); return; }
  if (e.target.closest('#btnExportPdf')) {
    const lang = $('pdfLangSel')?.value || 'bilingual';
    window.open(`/api/cases/${APP.caseId}/patient-pdf?lang=${encodeURIComponent(lang)}`, '_blank');
    return;
  }
  if (e.target.closest('#btnPrintRecord')) { window.print(); return; }

  const act = e.target.closest('[data-act]')?.dataset.act;
  if (!act) return;
  if (act === 'home') { setRailOpen(true); goTab('worklist'); }
  else if (act === 'toggle-rail') setRailOpen(APP.railCollapsed);
  else if (act === 'toggle-search') setSearchOpen(!APP.searchOpen);
  else if (act === 'toggle-filter') { APP.filterOpen = !APP.filterOpen; renderCaseRailList(); }
  else if (act === 'analyze') startLiveAnalysis(onAnalysisUpdate);
  else if (act === 'analyze-here') {
    APP.page = 'workstation';
    APP.tab = 'exam';
    renderActiveView();
    startLiveAnalysis(onAnalysisUpdate);
  }
  else if (act === 'cancel-run') { abortAnalysis(false); renderActiveView(); }
  else if (act === 'jump-sign') {
    const sg = $('signgate');
    sg?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    ($('conflictNoteIn') || $('btnSignApprove'))?.focus();
  }
  else if (act === 'tab') { APP.tab = e.target.closest('[data-act]').dataset.t; APP.editing = null; APP.signError = ''; renderExamPage(); }
  else if (act === 'rtab') { APP.rtab = e.target.closest('[data-act]').dataset.t; renderRightPanel(getCase(), getRun()); }
  else if (act === 'send') sendChat();
  else if (act === 'roitog') { APP.roi = !APP.roi; renderCenterPanel(getCase(), getRun()); }
  else if (act === 'cmp-prior') { APP.comparePrior = !APP.comparePrior; renderCenterPanel(getCase(), getRun()); }
  else if (act === 'inv') { APP.invert = !APP.invert; renderCenterPanel(getCase(), getRun()); }
  else if (act === 'orig') { APP.origOnly = !APP.origOnly; renderCenterPanel(getCase(), getRun()); }
  else if (act === 'vreset') { resetViewTransform(); renderCenterPanel(getCase(), getRun()); }
  else if (act === 'annclr') {
    const ev = getRun()?.evidence?.find(x => x.evidence_id === APP.activeEvId);
    if (ev) { APP.annotations[`${APP.caseId}:${ev.study_id}`] = []; paintCanvas(getCase(), ev); }
  }
  else if (act === 'cancel-edit') { APP.editing = null; renderCenterPanel(getCase(), getRun()); }
});

document.addEventListener('change', e => {
  const t = e.target;
  if (t.dataset.toggle === 'heat') { APP.heat = t.checked; renderCenterPanel(getCase(), getRun()); }
  else if (t.dataset.toggle === 'tools') { APP.showTools = t.checked; renderCenterPanel(getCase(), getRun()); }
  else if (t.dataset.pickSec) {
    const s = APP.pickedSec[APP.caseId];
    if (t.checked) { s.add(t.dataset.pickSec); APP.rtab = 'chat'; } else s.delete(t.dataset.pickSec);
    renderExamPage();
    if (t.checked) $('cin')?.focus();
  }
});

document.addEventListener('input', e => {
  const t = e.target;
  if (t.id === 'railSearch' || t.id === 'wlSearch') {
    const pos = t.selectionStart ?? t.value.length;
    APP.flt.q = t.value;
    if (t.id === 'wlSearch' && $('railSearch')) $('railSearch').value = t.value;
    if (t.id === 'railSearch' && $('wlSearch')) $('wlSearch').value = t.value;
    renderCaseRailList();
    if (APP.page === 'worklist') {
      renderSubpage();
      if (t.id === 'wlSearch') {
        const el = $('wlSearch');
        if (el) { el.focus(); el.setSelectionRange(pos, pos); }
      }
    }
  }
  else if (t.id === 'ctSliceInput') { APP.ctSlice = +t.value; renderCenterPanel(getCase(), getRun()); }
  else if (t.id === 'docNameIn' || t.id === 'docLicIn' || t.id === 'conflictNoteIn') {
    const cid = APP.caseId;
    if (cid) {
      APP.draftSign[cid] = {
        name: $('docNameIn')?.value ?? '',
        lic: $('docLicIn')?.value ?? '',
        conflictNote: $('conflictNoteIn')?.value ?? '',
      };
    }
  }
});

window.addEventListener('beforeunload', e => {
  if (APP.editing) { e.preventDefault(); e.returnValue = ''; }
});

document.addEventListener('keydown', e => {
  if (e.target.id === 'railSearch' && e.key === 'Escape') { setSearchOpen(false); return; }
  if (e.target.id === 'wlSearch' && e.key === 'Enter') {
    const first = filteredCases()[0];
    if (first) selectCase(first.case_id, { page: 'workstation', tab: 'exam' });
    return;
  }
  if (e.target.id === 'cin' && e.key === 'Enter') { sendChat(); return; }
  if (e.target.id === 'secEditor' && (e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    document.querySelector('[data-save-sec]')?.click();
    return;
  }
  if (e.target.id === 'conflictNoteIn' && (e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    handleSignOff();
    return;
  }
  if (e.key === 'Escape' && !$('profilePop').hidden) { setProfileOpen(false); return; }
  if (/INPUT|TEXTAREA|SELECT/.test(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === '[') { setRailOpen(APP.railCollapsed); return; }
  if (APP.page !== 'workstation') return;
  if (e.key === '1') { APP.tab = 'exam'; renderExamPage(); }
  else if (e.key === '2') { APP.tab = 'rep'; renderExamPage(); }
  else if (e.key === '/') { e.preventDefault(); APP.rtab = 'chat'; renderRightPanel(getCase(), getRun()); $('cin').focus(); }
  else if (e.key === 'f' || e.key === 'F') toggleFull();
  else if (e.key === 'Escape' && document.body.classList.contains('fs')) toggleFull(false);
});

$('fsbtn').onclick = () => toggleFull();
$('fspanel').onclick = () => { document.body.classList.toggle('fsimg'); toggleFull(true); };

initCanvasInteraction(() => renderCenterPanel(getCase(), getRun()));
bootstrap();
