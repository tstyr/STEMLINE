'use strict';

let exportTimer;
let exportRun;
let exportVersion = 0;

function audioExportPath(job) {
  return '/jobs/'+job+'/audio-exports';
}

async function loadAudioExports() {
  const job=state.job?.id;
  if (!job || state.job.status!=='done') return;
  clearTimeout(exportTimer);
  const version=++exportVersion;
  const part=$('audioExportPart');
  const old=part.value;
  part.replaceChildren(option('','全パート'));
  for (const name of new Set(state.notes.map(note=>note.instrument))) part.append(option(name,label(name)));
  if ([...part.options].some(item=>item.value===old)) part.value=old;
  exportRun=null;
  renderAudioExport(job,null);
  try {
    const data=await api(audioExportPath(job));
    if (version!==exportVersion || state.job?.id!==job) return;
    for (const item of [...part.options].slice(1)) if (data.parts[item.value]) item.textContent+=' · '+data.parts[item.value];
    const latest=data.runs[0];
    if (latest) observeAudioExport(job,latest,version);
  } catch (error) {
    if (version===exportVersion && state.job?.id===job) $('audioExportStatus').textContent=error.message;
  }
}

function renderAudioExport(job, run) {
  const running=run?.status==='running';
  const part=$('audioExportPart');
  const vocals=$('audioExportVocals');
  vocals.disabled=part.value!=='';
  $('audioExportStart').disabled=running||(part.options.length===1&&!vocals.checked);
  $('audioExportCancel').hidden=!running;
  $('audioExportStatus').textContent=running
    ? run.phase==='vocals'
      ? (run.vocal_window?`ボーカルを分離中 · ${run.vocal_window}/${run.vocal_windows}`:'ボーカル分離を起動しています')
      : run.phase==='mix'
      ? 'ボーカルと伴奏をミックスしています'
      : run.current_track
      ? `${run.completed_tracks+1}/${run.total_tracks} · ${label(run.current_track)} · ${run.parts[run.current_track]}`
      : 'VSTを起動しています'
    : run?.error||({done:'書き出し完了',cancelled:'中止しました',interrupted:'中断しました',failed:'書き出しに失敗しました'}[run?.status]||'');
  const links=$('audioExportFiles');
  links.replaceChildren();
  if (run?.status!=='done') return;
  const base='/api'+audioExportPath(job)+'/'+run.id+'/download';
  for (const file of ['ZIP', ...run.result.files]) {
    const link=document.createElement('a');
    link.href=file==='ZIP'?base:base+'?file='+encodeURIComponent(file);
    link.className=file==='ZIP'?'primary':'secondary';
    const [part,extension]=file.split('.');
    link.textContent=file==='ZIP'?'まとめて取得（ZIP）':`${part==='mix'?'ミックス':part==='vocals'?'分離ボーカル':label(part)} · ${extension.toUpperCase()}`;
    links.append(link);
  }
}

function observeAudioExport(job, run, version) {
  exportRun=run;
  renderAudioExport(job,run);
  if (run.status!=='running') return;
  exportTimer=setTimeout(async()=>{
    const refresh=await api(audioExportPath(job)+'/'+run.id).catch(()=>run);
    if (version===exportVersion && state.job?.id===job) observeAudioExport(job,refresh,version);
  },1800);
}

$('audioExportStart').onclick=async()=>{
  const job=state.job.id;
  const version=++exportVersion;
  const format=$('audioExportFormat').value;
  const part=$('audioExportPart').value||null;
  const body={part, include_vocals:!part&&$('audioExportVocals').checked, match_dynamics:$('audioExportDynamics').checked,
    formats:format==='all'?['wav','flac','mp3']:[format]};
  $('audioExportStart').disabled=true;
  try {
    if (state.dirty) await save();
    if (version!==exportVersion || state.job?.id!==job) return;
    const run=await api(audioExportPath(job),json('POST',body));
    if (version===exportVersion && state.job?.id===job) observeAudioExport(job,run,version);
  } catch (error) {
    if (version===exportVersion && state.job?.id===job) {
      renderAudioExport(job,null);
      $('audioExportStatus').textContent=error.message;
    }
  }
};

$('audioExportPanel').ontoggle=()=>{if ($('audioExportPanel').open) loadAudioExports();};
for (const id of ['audioExportPart','audioExportVocals']) $(id).onchange=()=>{
  if (state.job?.status==='done') renderAudioExport(state.job.id,exportRun);
};

$('audioExportCancel').onclick=async()=>{
  const job=state.job.id;
  const version=++exportVersion;
  clearTimeout(exportTimer);
  try {
    const run=await api(audioExportPath(job)+'/'+exportRun.id+'/cancel',{method:'POST'});
    if (version===exportVersion && state.job?.id===job) observeAudioExport(job,run,version);
  } catch (error) {
    if (version===exportVersion && state.job?.id===job) {
      toast(error.message);
      observeAudioExport(job,exportRun,version);
    }
  }
};
