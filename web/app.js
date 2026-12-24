'use strict';
const $ = id => document.getElementById(id);
const state = {file:null, system:null, jobs:[], job:null, notes:[], selected:-1, dirty:false, lyrics:null, lyricsDirty:false, history:[], context:null, nodes:[], tracks:{}, poll:null, lastProgressChange:null};
const colors = ['#b5e2ce','#b8b0e7','#e4c38f','#83becf','#d8a3b7','#b8ca7d'];
let toastTimer;
function toast(message){$('toast').textContent=message;$('toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,5000);}
async function api(path, options={}) {
  const response = await fetch('/api'+path, options);
  if(response.status===401){if(!$('loginDialog').open)$('loginDialog').showModal();throw Error('アクセスキーで接続してください');}
  if(!response.ok){let data;try{data=await response.json();}catch{data={};}throw Error(typeof data.detail==='string'?data.detail:'入力内容または接続を確認してください');}
  return response.json();
}
function json(method, body){return {method,headers:{'Content-Type':'application/json'},body:JSON.stringify(body)};}
function label(instrument){return state.system?.instruments.find(i=>i.id===instrument)?.label||instrument;}
function option(value,text){const item=document.createElement('option');item.value=value;item.textContent=text;return item;}
function timeLabel(seconds){return Math.floor(seconds/60)+':'+String(Math.floor(seconds%60)).padStart(2,'0');}
function view(settings){
  window.Karaoke?.hide();
  $('workspaceView').hidden=settings;
  $('settingsView').hidden=!settings;
  $('workspaceTab').classList.toggle('active',!settings);
  $('settingsTab').classList.toggle('active',settings);
  $('breadcrumb').textContent=settings?'設定':state.job?'解析結果':'新しい解析';
  for(const id of ['analysisForm','projectImportPanel','workspaceFooter'])$(id).hidden=!!state.job;
}
$('workspaceTab').onclick=()=>view(false);$('settingsTab').onclick=()=>view(true);
$('loginDialog').addEventListener('cancel',e=>e.preventDefault());
$('loginForm').onsubmit=async e=>{e.preventDefault();try{await api('/session',json('POST',{key:$('accessKey').value}));$('accessKey').value='';$('loginDialog').close();$('loginError').textContent='';await initialize();}catch(error){$('loginError').textContent=error.message;}};
$('logout').onclick=async()=>{try{await api('/session',{method:'DELETE'});location.reload();}catch(e){toast(e.message);}};
async function initialize(){
  const [system]=await Promise.all([api('/system'),refreshJobs()]);
  state.system=system;
  window.Karaoke?.pitchSupport();
  if($('loginDialog').open)$('loginDialog').close();
  $('logout').hidden=!!state.system.local_access;
  $('instrumentOptions').replaceChildren();$('noteInstrument').replaceChildren();
  for(const i of state.system.instruments){
    const wrapper=document.createElement('label'),check=document.createElement('input');check.type='checkbox';check.value=i.id;
    wrapper.append(check,document.createTextNode(i.label));$('instrumentOptions').append(wrapper);
    $('noteInstrument').append(option(i.id,i.label));
  }
  renderSystem();await window.Workspace?.initialize();
  const requestedJob=new URLSearchParams(location.search).get('job');
  if(!state.job&&requestedJob&&/^[a-f0-9]{32}$/.test(requestedJob))await openJob(requestedJob);
  clearInterval(state.poll);state.poll=setInterval(poll,2500);
}
function renderSystem(){
  const engine=state.system.engine;
  const largeOption=$('model').querySelector('option[value="large"]');
  largeOption.textContent=state.system.local_large?'large（GPU）':'large（GPU・利用許可が必要）';
  $('serverStatus').textContent=engine.error?'診断に失敗':engine.gpu||'CPU / '+(engine.engine_ready?'エンジン導入済み':'エンジン未導入');
  $('engineBanner').hidden=engine.engine_ready;
  $('engineBanner').textContent=engine.error?'エンジンの診断に失敗しました。設定から再診断できます。':'採譜エンジンを導入してください。';
  const items=[['採譜エンジン',engine.engine_ready?'導入済み（推論は未検証）':'未導入'],['歌詞エンジン',engine.lyrics?'導入済み（歌唱精度は未検証）':'未導入'],['音源分離',engine.demucs?'導入済み':'未導入'],['処理デバイス',engine.gpu||'CPU'],['GPUランタイム',engine.runtime||'未検出'],['Hugging Face',engine.hf_login?'ログイン情報あり（モデル権限は未検証）':'未ログイン'],['現在の接続先',location.origin]];
  $('diagnostics').replaceChildren();for(const [key,value] of items){const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=key;dd.textContent=value;$('diagnostics').append(dt,dd);}
  const old=$('backend').value;$('backend').replaceChildren(option('local','自分の処理PC'));$('providerDiagnostics').replaceChildren();
  for(const provider of state.system.providers||[]){const item=option(provider.id,provider.name+(provider.configured?'':' · 未設定'));item.disabled=!provider.configured;$('backend').append(item);const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=provider.name;dd.textContent=provider.configured?'設定済み / '+provider.destination+'（実接続は未検証）':'未設定・送信しません';$('providerDiagnostics').append(dt,dd);}
  if([...$('backend').options].some(o=>o.value===old&&!o.disabled))$('backend').value=old;renderOptions();
}
function renderOptions(){const remote=$('backend').value!=='local';$('remoteNotice').hidden=!remote;$('budgetSummary').hidden=!remote;$('remoteDestination').textContent='送信先：'+(state.system?.providers.find(p=>p.id===$('backend').value)?.destination||'未設定')+'。利用するGPUサービスの料金が発生します。';$('lyricsSettings').hidden=$('task').value==='midi';$('lyricsTextLabel').hidden=$('lyricsMode').value!=='align';if($('lyricsMode').value==='align'&&$('lyricsLanguage').value==='auto')$('lyricsLanguage').value='ja';$('model').disabled=$('task').value==='lyrics';$('device').disabled=remote;renderRange();}
$('backend').onchange=()=>{$('remoteConsent').checked=false;/* The combined mode costs an extra pass: never preselect it on paid GPUs. */if($('backend').value!=='local'&&$('analysisMode').value==='compare')$('analysisMode').value='separated';renderOptions();};$('task').onchange=renderOptions;$('lyricsMode').onchange=renderOptions;
$('probe').onclick=async()=>{const button=$('probe');button.disabled=true;try{state.system.engine=await api('/system/probe',{method:'POST'});renderSystem();toast('診断を更新しました');}catch(e){toast(e.message);}finally{button.disabled=false;}};
async function refreshJobs(){state.jobs=await api('/jobs');renderJobs();}
function renderJobs(){
  $('jobList').replaceChildren();if(!state.jobs.length){const p=document.createElement('p');p.textContent='解析履歴はここに保存されます。';p.className='muted';$('jobList').append(p);}
  for(const job of state.jobs){const b=document.createElement('button');b.className='job-link'+(job.id===state.job?.id?' selected':'');const title=document.createElement('strong'),sub=document.createElement('small');title.textContent=job.name;sub.textContent=job.stage.split(' · ')[0]+(job.status==='running'?` · ${(job.progress*100).toFixed(1)}%`:'');b.append(title,sub);b.onclick=()=>openJob(job.id);$('jobList').append(b);}
}
async function poll(){try{await refreshJobs();const job=state.job;if(job&&['running','queued'].includes(job.status)){const item=await api('/jobs/'+job.id);if(state.job===job)renderJob(item);}}catch(e){if(!$('loginDialog').open)toast(e.message);}}
function leaveEdits(){return (!state.dirty&&!state.lyricsDirty)||confirm('未保存の編集があります。変更を破棄しますか？');}
$('newJob').onclick=()=>{if(!leaveEdits())return;stopMidi();window.Tones?.stop();$('audio').pause();state.job=null;state.dirty=false;state.lyricsDirty=false;$('jobPanel').hidden=true;renderJobs();view(false);};

let durationRead;
function rangeMode(){return document.querySelector('input[name=analysisRange]:checked').value;}
function fullLimit(){return $('backend').value==='local'?1200:300;}
function formatDuration(seconds){return seconds>0&&seconds<1?`${seconds.toFixed(2)} 秒`:timeLabel(seconds);}
function estimatedAnalysisDuration(){
  if(rangeMode()==='full')return Math.min(state.fileDuration||fullLimit(),fullLimit());
  const requested=Number($('clipDuration').value);
  return state.fileDuration?Math.min(requested,Math.max(0,state.fileDuration-Number($('clipStart').value))):requested;
}
function renderRange(){
  const full=rangeMode()==='full';
  $('previewFields').hidden=full;
  const duration=state.fileDuration;
  const start=Number($('clipStart').value), length=Number($('clipDuration').value);
  $('rangeStatus').textContent=full
    ? (duration>fullLimit()?`上限は${fullLimit()/60}分です。プレビューを選択してください。`:`上限 ${fullLimit()/60} 分`)
    : (duration && start>=duration?'開始位置が音源の範囲外です。':
       duration && length>0?`解析 ${formatDuration(start)} 〜 ${formatDuration(Math.min(start+length,duration))}`:'最大60秒');
}
$('analysisRange').addEventListener('input',renderRange);
renderRange();

function browserAudioDuration(file, signal){
  return new Promise(resolve=>{
    const audio=new Audio();
    const url=URL.createObjectURL(file);
    audio.preload='metadata';
    function finish(duration){
      clearTimeout(timer);
      signal.removeEventListener('abort',onError);
      audio.onloadedmetadata=null;
      audio.onerror=null;
      audio.removeAttribute('src');
      audio.load();
      URL.revokeObjectURL(url);
      resolve(Number.isFinite(duration)&&duration>0?duration:null);
    }
    const onError=()=>finish(null);
    const timer=setTimeout(onError,5000);
    audio.onloadedmetadata=()=>finish(audio.duration);
    audio.onerror=onError;
    signal.addEventListener('abort',onError,{once:true});
    audio.src=url;
  });
}

async function chooseFile(file){
  if(!file)return;
  durationRead?.abort();
  const controller=new AbortController();
  durationRead=controller;
  state.file=file.size<=250*1024*1024?file:null;
  state.fileDuration=null;
  $('fileName').textContent=file.name;
  $('submitError').hidden=true;
  $('clipStart').value=0;
  $('fileDuration').textContent=state.file?'長さを読み取り中…':'250 MB以内の音源を選択してください';
  renderRange();
  if(!state.file)return;
  let duration=await browserAudioDuration(file,controller.signal);
  if(controller.signal.aborted)return;
  if(duration===null){
    const form=new FormData();
    form.append('file',file);
    try{duration=(await api('/audio/metadata',{method:'POST',body:form,signal:controller.signal})).duration;}catch{ /* The server validates the audio when the job is submitted. */ }
  }
  if(controller.signal.aborted)return;
  state.fileDuration=duration;
  $('fileDuration').textContent=duration?`長さ ${formatDuration(duration)}`:'長さは解析時に読み取ります';
  renderRange();
}
$('file').onchange=e=>chooseFile(e.target.files[0]);
$('dropzone').onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();$('file').click();}};
for(const name of ['dragenter','dragover'])$('dropzone').addEventListener(name,e=>{e.preventDefault();$('dropzone').classList.add('dragover');});
for(const name of ['dragleave','drop'])$('dropzone').addEventListener(name,e=>{e.preventDefault();$('dropzone').classList.remove('dragover');if(name==='drop')chooseFile(e.dataTransfer.files[0]);});
$('run').onclick=async()=>{
  if(!state.file){toast('音源ファイルを選択してください');return;}
  if(!leaveEdits())return;
  const button=$('run');button.disabled=true;button.textContent='音源を読み込み中…';
  $('submitError').hidden=true;
  try{
    const range=rangeMode(), full=range==='full';
    const start=full?0:Number($('clipStart').value), duration=full?60:Number($('clipDuration').value);
    if(full&&state.fileDuration>fullLimit())throw Error(`全曲解析は${fullLimit()/60}分までです。プレビューを選択してください。`);
    if(!full&&(start<0||start>86400||duration<.1||duration>60||(state.fileDuration&&start>=state.fileDuration)))throw Error('開始位置は音源の範囲内、長さは0.1〜60秒で指定してください。');
    const opts={model:$('model').value,device:$('device').value,mode:$('analysisMode').value,instruments:[...$('instrumentOptions').querySelectorAll('input:checked')].map(i=>i.value),start,duration,backend:$('backend').value,remote_consent:$('remoteConsent').checked,task:$('task').value,lyrics_mode:$('lyricsMode').value,lyrics_text:$('lyricsText').value,lyrics_language:$('lyricsLanguage').value,lyrics_model:$('lyricsModel').value,lyrics_source:$('lyricsSource').value,...(window.Studio?.options()||{})};
    if(opts.backend!=='local'&&!opts.remote_consent)throw Error('外部への送信と料金を確認してください');
    const form=new FormData();form.append('file',state.file);form.append('options',JSON.stringify(opts));form.append('analysis_range',range);
    const result=await api('/jobs',{method:'POST',body:form});state.dirty=false;state.lyricsDirty=false;await openJob(result.id);await refreshJobs();
  }catch(e){$('submitError').textContent=e.message;$('submitError').hidden=false;}finally{button.disabled=false;button.textContent='解析を開始';}
};
$('demo').onclick=async()=>{if(!leaveEdits())return;try{const result=await api('/demo',{method:'POST'});state.dirty=false;state.lyricsDirty=false;await openJob(result.id);await refreshJobs();}catch(e){toast(e.message);}};
async function openJob(id){if(state.job?.id!==id&&!leaveEdits())return;try{const job=await api('/jobs/'+id);stopMidi();window.Tones?.stop();$('audio').pause();state.job=null;state.dirty=false;state.lyricsDirty=false;renderJob(job);renderJobs();if(job.status==='done'&&job.options.task==='karaoke'&&window.Karaoke){await window.Karaoke.open(id);return;}view(false);$('jobPanel').scrollIntoView({behavior:'smooth',block:'start'});}catch(e){toast(e.message);}}
function renderJobProgress(job, previous){
  const active=['running','queued'].includes(job.status);
  $('jobProgress').hidden=!active;
  if(!active)return;

  if(previous?.id!==job.id||previous.status!==job.status)state.lastProgressChange=null;
  else if(previous.stage!==job.stage||previous.progress!==job.progress)state.lastProgressChange=performance.now();

  const [stage,...details]=job.stage.split(' · ');
  $('stage').textContent=stage;
  $('progressDetail').textContent=details.join(' · ');
  $('progressDetail').hidden=!details.length;
  $('progress').value=job.progress;
  $('progressPercent').textContent=job.status==='running'?`工程の目安 ${(job.progress*100).toFixed(1)}%`:'';

  const started=job.status==='running'&&job.resources?.observations?.[0]?.time;
  const timing=[];
  if(started)timing.push(`経過 ${timeLabel(Math.max(0,Date.now()/1000-started))}`);
  if(state.lastProgressChange!==null)timing.push(`進捗更新から ${timeLabel((performance.now()-state.lastProgressChange)/1000)}`);
  $('progressTiming').textContent=timing.join(' · ');
  $('progressTiming').hidden=!timing.length;
}
function renderJob(job){
  const previous=state.job;
  const first=previous?.id!==job.id||previous.status!=='done';state.job=job;
  $('jobPanel').hidden=false;$('jobTitle').textContent=job.name;
  const provider=job.options.backend==='runpod'?'RunPod · ':job.options.backend==='http'?'GPU API · ':'';
  $('jobBadge').textContent=job.demo?'操作デモ':provider+({done:'完了',running:'処理中',queued:'解析待ち',failed:'失敗',cancelled:'中止',interrupted:'中断'}[job.status]||job.status);
  renderJobProgress(job,previous);
  $('editor').hidden=job.status!=='done';$('jobError').hidden=!job.error;$('jobError').textContent=job.error||'';
  $('lyricsFailure').textContent=job.result?.lyrics_error||'';
  $('lyricsFailure').hidden=!job.result?.lyrics_error;
  $('liveRollPanel').hidden=job.status!=='running'||!job.live_roll;
  drawLiveRoll();
  const modelAccess=job.status==='failed'&&job.model_access_error;
  $('modelAccessHelp').hidden=!modelAccess;
  $('retry').hidden=modelAccess||!['failed','cancelled','interrupted'].includes(job.status);
  $('memoryRetry').hidden=!(['failed','cancelled','interrupted'].includes(job.status)&&job.options.backend!=='runpod'&&job.options.backend!=='http'&&job.options.task!=='lyrics'&&job.recovery);
  const resources=job.resources||job.result?.resources,observations=resources?.observations||[],last=observations.at(-1);
  const mib=value=>value==null?'不明':(value/1024**2).toFixed(0)+' MiB';
  $('jobResources').textContent=[job.recovery?.message,...(job.result?.recovery_events||[]).filter(e=>e.kind==='expert_failed').map(e=>e.message)].filter(Boolean).join(' ');
  $('jobDiagnostics').parentElement.hidden=!last;
  $('jobDiagnostics').textContent=last?'RAM '+mib(last.peak_process_ram_bytes)+' / VRAM '+mib(last.gpu?.peak_allocated_bytes):'';
  if(job.status==='done'&&first)loadEditor();
}
$('cancel').onclick=async()=>{try{await api('/jobs/'+state.job.id+'/cancel',{method:'POST'});renderJob(await api('/jobs/'+state.job.id));}catch(e){toast(e.message);}};
$('retry').onclick=async()=>{try{await api('/jobs/'+state.job.id+'/retry',{method:'POST'});renderJob(await api('/jobs/'+state.job.id));}catch(e){toast(e.message);}};
$('retryMedium').onclick=async()=>{
  const button=$('retryMedium'), id=state.job.id;
  button.disabled=true;
  try{
    await api(`/jobs/${id}/retry`,json('POST',{model:'medium',chunk_seconds:null}));
    if(state.job?.id===id)renderJob(await api(`/jobs/${id}`));
    await refreshJobs();
  }catch(e){toast(e.message);}finally{button.disabled=false;}
};
$('memoryRetry').onclick=async()=>{try{await api('/jobs/'+state.job.id+'/retry',json('POST',{memory_safe:true,chunk_seconds:30,model:'small'}));renderJob(await api('/jobs/'+state.job.id));}catch(error){toast(error.message);}};
function loadEditor(){
  const job=state.job;state.history=[];state.selected=-1;state.tracks={};state.dirty=false;state.lyricsDirty=false;
  $('demoNotice').hidden=!job.demo;$('bpm').value=job.edited?.bpm||120;
  $('audioSource').replaceChildren(option('original','原曲（解析区間）'));
  const stems=job.result.stems||((job.options.mode==='compare'&&!job.result.remote)?['vocals','bass','drums','other']:[]);
  for(const [id,text] of [['vocals','ボーカル'],['bass','ベース'],['drums','ドラム'],['other','その他の伴奏'],['piano','追加分離：ピアノ'],['guitar','追加分離：ギター'],['accompaniment','追加分離：残りの伴奏']])if(stems.includes(id))$('audioSource').append(option(id,text));
  $('audio').src='/api/jobs/'+job.id+'/audio';$('audio').load();
  const candidates=job.result.candidates;
  const defaultSource=job.result.default_candidate||'direct';
  const instruments=[...new Set(Object.values(candidates).flatMap(c=>c.notes.map(n=>n.instrument)))];
  for(const instrument of new Set([...instruments,...(job.edited?.notes||[]).map(n=>n.instrument)])){
    if(![...$('noteInstrument').options].some(o=>o.value===instrument))$('noteInstrument').append(option(instrument,label(instrument)));
  }
  $('trackList').replaceChildren();
  for(const instrument of instruments){
    const chip=document.createElement('div');chip.className='track-chip';const check=document.createElement('input');check.type='checkbox';check.checked=true;check.setAttribute('aria-label',label(instrument)+'を含める');const name=document.createElement('span');name.textContent=label(instrument);const select=document.createElement('select');select.setAttribute('aria-label',label(instrument)+'の採譜候補');
    for(const [key,candidate] of Object.entries(candidates))if(candidate.notes.some(n=>n.instrument===instrument))select.append(option(key,candidate.label||key));
    if([...select.options].some(o=>o.value===defaultSource))select.value=defaultSource;
    check.checked=candidates[defaultSource].notes.some(n=>n.instrument===instrument);
    state.tracks[instrument]={source:select.value,enabled:check.checked};
    const change=()=>{if(!leaveEdits()){check.checked=state.tracks[instrument].enabled;select.value=state.tracks[instrument].source;return;}state.tracks[instrument]={source:select.value,enabled:check.checked};composeNotes();};
    check.onchange=change;select.onchange=change;chip.append(check,name,select);$('trackList').append(chip);
  }
  state.notes=structuredClone(job.edited?.notes||candidates[defaultSource].notes);updateTrackFilter();
  $('windowStart').value=0;$('durationLabel').textContent=timeLabel(job.duration);$('windowStart').max=Math.max(0,job.duration-Number($('zoom').value));$('noteInspector').disabled=true;
  $('saveState').textContent=job.edited?'保存済み':'未編集';loadLyrics();draw();window.Studio?.loadEditor();window.Workspace?.loadEditor();window.Tones?.loadEditor();
  if ($('audioExportPanel').open) loadAudioExports();
}
function snapshot(){state.history.push(structuredClone(state.notes));if(state.history.length>30)state.history.shift();}
function changed(){state.dirty=true;$('saveState').textContent='未保存の変更あり';draw();}
function composeNotes(){snapshot();state.notes=Object.entries(state.tracks).flatMap(([instrument,track])=>track.enabled?state.job.result.candidates[track.source].notes.filter(n=>n.instrument===instrument).map(n=>({...n})):[]);state.selected=-1;$('noteInspector').disabled=true;updateTrackFilter();changed();}
function updateTrackFilter(){const old=$('visibleTrack').value;$('visibleTrack').replaceChildren(option('all','すべての楽器'));for(const i of [...new Set(state.notes.map(n=>n.instrument))])$('visibleTrack').append(option(i,label(i)));$('visibleTrack').value=[...$('visibleTrack').options].some(o=>o.value===old)?old:'all';}
$('audioSource').onchange=()=>{const position=$('audio').currentTime;$('audio').src='/api/jobs/'+state.job.id+'/audio?stem='+$('audioSource').value;$('audio').currentTime=position;};
$('visibleTrack').onchange=draw;$('windowStart').oninput=draw;$('zoom').onchange=()=>{$('windowStart').max=Math.max(0,state.job.duration-Number($('zoom').value));draw();};
$('bpm').onchange=()=>{state.dirty=true;$('saveState').textContent='未保存の変更あり';};
let geometry;
function draw(){
  if(!state.job||$('editor').hidden)return;
  const start=Number($('windowStart').value),span=Number($('zoom').value),filter=$('visibleTrack').value;
  const rendered=drawPianoRoll($('roll'),state.notes,start,span,filter,state.selected);
  geometry=rendered.geometry;
  $('noteCount').textContent=state.notes.length+' notes · '+rendered.instruments.length+' parts';$('windowLabel').textContent=timeLabel(start);
  window.Studio?.afterDraw(rendered.ctx,geometry);
}
function drawLiveRoll(){
  if($('liveRollPanel').hidden)return;
  const {stage,notes,start,span}=state.job.live_roll;
  $('liveRollStage').textContent=stage;
  drawPianoRoll($('liveRoll'),notes,start,span);
}
function drawPianoRoll(canvas, notes, start, span, filter='all', selected=null){
  const {width:w,height:h}=canvas.getBoundingClientRect(),dpr=devicePixelRatio||1;
  canvas.width=Math.max(1,Math.floor(w*dpr));canvas.height=Math.max(1,Math.floor(h*dpr));
  const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);const left=42,top=25;
  const filtered=notes.filter(n=>filter==='all'||n.instrument===filter);const pitches=filtered.map(n=>n.pitch);
  const min=Math.max(0,pitches.reduce((a,p)=>Math.min(a,p),48)-3),max=Math.min(127,pitches.reduce((a,p)=>Math.max(a,p),72)+3),row=(h-top)/(max-min+1);
  const geometry={w,h,left,top,start,span,min,max,row,hits:[]};
  ctx.fillStyle='#111a18';ctx.fillRect(0,0,w,h);
  const names=['C','C♯','D','D♯','E','F','F♯','G','G♯','A','A♯','B'];
  for(let pitch=min;pitch<=max;pitch++){
    const y=top+(max-pitch)*row;ctx.fillStyle=[1,3,6,8,10].includes(pitch%12)?'#111a18':'#18221e';ctx.fillRect(left,y,w-left,row);ctx.fillStyle='#233229';ctx.fillRect(left,y,w-left,.5);
    if(pitch%12===0){ctx.font='9px system-ui';ctx.fillStyle='#7c9285';ctx.fillText(names[pitch%12]+(Math.floor(pitch/12)-1),5,y+row*.8);}
  }
  for(let sec=Math.ceil(start);sec<=start+span;sec++){
    const x=left+(sec-start)/span*(w-left);ctx.fillStyle=sec%5===0?'#39473e':'#253229';ctx.fillRect(x,top,1,h-top);
    if(sec%Math.max(1,Math.floor(span/10))===0){ctx.font='9px system-ui';ctx.fillStyle='#7c9285';ctx.fillText(timeLabel(sec),x+4,15);}
  }
  const instruments=[...new Set(notes.map(n=>n.instrument))];
  notes.forEach((n,i)=>{
    if((filter!=='all'&&n.instrument!==filter)||n.end<=start||n.start>=start+span)return;
    const x=left+(Math.max(start,n.start)-start)/span*(w-left),width=Math.max(3,(Math.min(start+span,n.end)-Math.max(start,n.start))/span*(w-left)),y=top+(max-n.pitch)*row+1,height=Math.max(2,row-2);
    ctx.fillStyle=colors[instruments.indexOf(n.instrument)%colors.length];ctx.globalAlpha=selected===i?1:.75;ctx.fillRect(x,y,width,height);ctx.globalAlpha=1;
    if(selected===i){ctx.strokeStyle='#fff';ctx.lineWidth=1.5;ctx.strokeRect(x-.5,y-.5,width+1,height+1);}
    if(n.articulation&&width>25&&height>8){ctx.fillStyle='#fff';ctx.font='10px sans-serif';ctx.fillText(ART_LABELS[n.articulation.kind]||'',x+2,y+Math.min(height-1,10));}
    if(selected!==null)geometry.hits.push({x,y,width,height,i});
  });
  return {ctx,geometry,instruments};
}
new ResizeObserver(draw).observe($('roll'));
new ResizeObserver(drawLiveRoll).observe($('liveRoll'));
const ART_LABELS={palm_mute:'P.M.',staccato:'stacc.',harmonic:'harm.',hammer_on:'H',pull_off:'P',slide:'slide',bend:'bend',vibrato:'vib.',slap:'slap',pop:'pop',dead_note:'dead'};
const STRING_PARTS=new Set(['acoustic_guitar','clean_electric_guitar','distorted_electric_guitar','acoustic_bass','electric_bass']);
function artControls(){
  const part=$('noteInstrument').value,strings=STRING_PARTS.has(part),bass=part.includes('bass');
  $('noteArticulation').disabled=!strings;
  for(const o of $('noteArticulation').options)o.disabled=['slap','pop'].includes(o.value)&&!bass;
  if(!strings||$('noteArticulation').selectedOptions[0]?.disabled)$('noteArticulation').value='';
  const kind=$('noteArticulation').value;
  $('artAmountLabel').hidden=!['bend','vibrato'].includes(kind);$('artTargetLabel').hidden=kind!=='slide';
  $('artTransitionLabel').hidden=!['bend','slide'].includes(kind);$('artRateLabel').hidden=kind!=='vibrato';
}
$('noteInstrument').onchange=artControls;
$('noteArticulation').onchange=()=>{if($('noteArticulation').value==='vibrato')$('artAmount').value=.25;else if($('noteArticulation').value==='bend')$('artAmount').value=2;artControls();};
function selectNote(i){state.selected=i;const n=state.notes[i];$('noteInspector').disabled=!n;if(n){$('noteInstrument').value=n.instrument;$('notePitch').value=n.pitch;$('noteStart').value=n.start.toFixed(3);$('noteEnd').value=n.end.toFixed(3);$('noteVelocity').value=n.velocity;const art=n.articulation;$('noteArticulation').value=art?.kind||'';$('artAmount').value=art?.semitones??(art?.kind === 'vibrato' ? .25 : 2);$('artTarget').value=art?.target_pitch??Math.min(127,n.pitch+2);$('artTransition').value=art?.transition_seconds??.12;$('artRate').value=art?.rate_hz??5;artControls();}draw();}
$('roll').onclick=e=>{const rect=$('roll').getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top;const hit=geometry?.hits.toReversed().find(n=>x>=n.x&&x<=n.x+n.width&&y>=n.y-2&&y<=n.y+n.height+2);selectNote(hit?.i??-1);};
function addNote(){if(!state.job)return;const start=Math.min(Number($('windowStart').value)+.5,state.job.duration-.1);snapshot();state.notes.push({instrument:$('visibleTrack').value==='all'?'acoustic_piano':$('visibleTrack').value,pitch:60,start:Math.max(0,start),end:Math.min(start+.4,state.job.duration),velocity:80});updateTrackFilter();selectNote(state.notes.length-1);changed();}
$('addNote').onclick=addNote;
$('applyNote').onclick=()=>{
  if(state.selected<0)return;const start=Number($('noteStart').value),end=Number($('noteEnd').value),pitch=Number($('notePitch').value);
  if(!Number.isInteger(pitch)||pitch<0||pitch>127||!Number.isFinite(start)||!Number.isFinite(end)||start<0||end<=start||end>state.job.duration){toast('音高は0〜127、時刻は音声の区間内で指定してください');return;}
  const velocity=Number($('noteVelocity').value),kind=$('noteArticulation').value;
  if(!Number.isInteger(velocity)||velocity<1||velocity>127){toast('強さは1〜127で指定してください');return;}
  let articulation;
  if(kind){
    articulation={kind};
    const old=state.notes[state.selected].articulation;if(old?.kind===kind&&old.offset_seconds)articulation.offset_seconds=old.offset_seconds;
    if(['bend','vibrato'].includes(kind)){const amount=Number($('artAmount').value);if(!Number.isFinite(amount)||amount===0||Math.abs(amount)>12){toast('音高変化は0以外の±12半音以内で指定してください');return;}articulation.semitones=amount;}
    if(kind==='slide'){const target=Number($('artTarget').value);if(!Number.isInteger(target)||target<0||target>127||target===pitch||Math.abs(target-pitch)>24){toast('スライドの到達音高は元の音から1〜24半音、MIDI 0〜127で指定してください');return;}articulation.target_pitch=target;}
    if(['slide','bend'].includes(kind)){const seconds=Number($('artTransition').value);if(!Number.isFinite(seconds)||seconds<.01||seconds>2){toast('音高変化の時間は0.01〜2秒で指定してください');return;}articulation.transition_seconds=seconds;}
    if(kind==='vibrato'){const rate=Number($('artRate').value);if(!Number.isFinite(rate)||rate<.1||rate>12){toast('ビブラート速度は0.1〜12Hzで指定してください');return;}articulation.rate_hz=rate;}
  }
  snapshot();const n=state.notes[state.selected];Object.assign(n,{instrument:$('noteInstrument').value,pitch,start,end,velocity});if(articulation)n.articulation=articulation;else delete n.articulation;updateTrackFilter();changed();
};
function deleteNote(){if(state.selected<0)return;snapshot();state.notes.splice(state.selected,1);selectNote(-1);updateTrackFilter();changed();}
$('deleteNote').onclick=deleteNote;$('roll').onkeydown=e=>{if(e.key==='Delete'||e.key==='Backspace'){e.preventDefault();deleteNote();}};
$('undo').onclick=()=>{if(!state.history.length){toast('戻せる変更はありません');return;}state.notes=state.history.pop();selectNote(-1);updateTrackFilter();changed();};
async function save(){
  const bpm=Number($('bpm').value);if(!Number.isFinite(bpm)||bpm<20||bpm>400)throw Error('BPMは20〜400で指定してください');
  const id=state.job.id,saved=JSON.stringify(state.notes);await api('/jobs/'+id+'/notes',json('PUT',{notes:state.notes,bpm}));if(state.job?.id===id&&JSON.stringify(state.notes)===saved&&Number($('bpm').value)===bpm){state.dirty=false;$('saveState').textContent='保存済み';}
}
$('save').onclick=async()=>{try{await save();toast('編集を保存しました');}catch(e){toast(e.message);}};
$('download').onclick=async()=>{try{await save();if(state.lyricsDirty)await saveLyrics();const a=document.createElement('a');a.href='/api/jobs/'+state.job.id+'/download?bundle=true';a.download='stemline-midi.zip';a.click();}catch(e){toast(e.message);}};
function stopMidi(){for(const node of state.nodes){try{node.stop();}catch{}}state.nodes=[];if(state.context){state.context.close();state.context=null;}}
$('stopMidi').onclick=()=>{stopMidi();$('audio').pause();};
$('playMidi').onclick=async()=>{
  stopMidi();if(!state.notes.length){toast('試聴するノートがありません');return;}
  const ctx=new AudioContext();state.context=ctx;await ctx.resume();
  const from=$('audio').currentTime||Number($('windowStart').value),until=Math.min(state.job.duration,from+30),startTime=ctx.currentTime+.08;
  const gain=ctx.createGain();gain.gain.value=.13;const compressor=ctx.createDynamicsCompressor();gain.connect(compressor);compressor.connect(ctx.destination);
  const notes=state.notes.filter(n=>n.end>from&&n.start<until);if(notes.length>5000){stopMidi();toast('ノート数が多いため、楽器数または解析区間を減らしてください');return;}
  for(const n of notes){const osc=ctx.createOscillator(),envelope=ctx.createGain(),on=startTime+Math.max(0,n.start-from),off=startTime+Math.min(until-from,n.end-from);
    osc.frequency.value=440*2**((n.pitch-69)/12);osc.type=n.instrument==='drums'?'triangle':'sine';envelope.gain.setValueAtTime(0,on);envelope.gain.linearRampToValueAtTime(.3,on+.005);envelope.gain.setTargetAtTime(.12,on+.02,.1);envelope.gain.setTargetAtTime(0,Math.max(on+.006,off),.015);osc.connect(envelope);envelope.connect(gain);osc.start(on);osc.stop(off+.1);state.nodes.push(osc);
  }toast('現在位置から最大30秒を簡易音源で試聴します');
};
function loadLyrics(){state.lyrics=structuredClone(state.job.lyrics_edited||state.job.result.lyrics||null);$('lyricsPanel').hidden=!state.lyrics;state.lyricsDirty=false;if(!state.lyrics)return;$('lyricsMethod').textContent=state.lyrics.mode==='demo'?'操作デモ':state.lyrics.mode==='align'?'入力歌詞の時刻付け':'自動抽出・時刻付け';renderLyrics();$('lyricsSaveState').textContent=state.lyrics.edited?'保存済み':'自動推定です。内容・時刻を確認してください。';}
function markLyricsDirty(){state.lyricsDirty=true;$('lyricsSaveState').textContent='未保存の歌詞の変更あり';}
function renderLyrics(){
  $('lyricsRows').replaceChildren();
  state.lyrics.segments.forEach((line,index)=>{
    const row=document.createElement('div');row.className='lyric-row';row.dataset.index=index;
    const seek=document.createElement('button');seek.className='text-button';seek.textContent='▷';seek.title='この行へ移動';seek.setAttribute('aria-label','歌詞の'+(index+1)+'行目へ移動');seek.onclick=()=>{$('audio').currentTime=line.start;syncLyrics();};
    const makeTime=(name)=>{const input=document.createElement('input');input.type='number';input.min=0;input.max=state.job.duration;input.step=.01;input.value=line[name].toFixed(3);input.setAttribute('aria-label',(index+1)+'行目の'+(name==='start'?'開始':'終了')+'秒');input.onchange=()=>{const value=Number(input.value);if(!Number.isFinite(value)||value<0||value>state.job.duration||(name==='start'&&value>=line.end)||(name==='end'&&value<=line.start)){input.value=line[name];toast('歌詞の時刻を音声の範囲内で指定してください');return;}line[name]=value;line.words=[];markLyricsDirty();syncLyrics();};return input;};
    const text=document.createElement('input');text.type='text';text.value=line.text;text.maxLength=2000;text.setAttribute('aria-label',(index+1)+'行目の歌詞');text.oninput=()=>{line.text=text.value;line.words=[];markLyricsDirty();syncLyrics();};
    const remove=document.createElement('button');remove.className='text-button danger';remove.textContent='削除';remove.onclick=()=>{state.lyrics.segments.splice(index,1);markLyricsDirty();renderLyrics();};
    row.append(seek,makeTime('start'),makeTime('end'),text,remove);$('lyricsRows').append(row);
  });syncLyrics();window.Studio?.attachWords();
}
function syncLyrics(){
  if(!state.lyrics||$('lyricsPanel').hidden)return;const time=$('audio').currentTime;
  const active=state.lyrics.segments.findIndex(line=>time>=line.start&&time<line.end);
  for(const row of $('lyricsRows').children)row.classList.toggle('playing',Number(row.dataset.index)===active);
  const target=$('currentLyric');target.replaceChildren();
  if(active<0){target.textContent='♪';return;}const line=state.lyrics.segments[active];
  if(!line.words?.length){target.textContent=line.text;return;}
  for(const word of line.words){const span=document.createElement('span');span.textContent=word.text;span.className=time>=word.start&&time<word.end?'active-word':'';target.append(span);}
}
$('audio').addEventListener('timeupdate',syncLyrics);$('audio').addEventListener('seeked',syncLyrics);
$('addLyric').onclick=()=>{if(!state.lyrics)return;const start=Math.max(0,Math.min($('audio').currentTime,state.job.duration-.1));state.lyrics.segments.push({start,end:Math.min(state.job.duration,start+2),text:'歌詞を入力',words:[]});markLyricsDirty();renderLyrics();};
async function saveLyrics(){if(!state.lyrics)return;if(state.lyrics.segments.some(l=>!l.text.trim()))throw Error('空の歌詞行を入力するか削除してください');const id=state.job.id,saved=JSON.stringify(state.lyrics);await api('/jobs/'+id+'/lyrics',json('PUT',state.lyrics));if(state.job?.id===id&&JSON.stringify(state.lyrics)===saved){state.lyricsDirty=false;state.lyrics.edited=true;$('lyricsSaveState').textContent='保存済み';}}
$('saveLyrics').onclick=async()=>{try{await saveLyrics();toast('歌詞を保存しました');}catch(e){toast(e.message);}};
$('downloadLyrics').onclick=async()=>{try{await saveLyrics();const a=document.createElement('a');a.href='/api/jobs/'+state.job.id+'/lyrics/download?format='+$('lyricsFormat').value+'&timeline='+$('lyricsTimeline').value;a.download='lyrics.'+$('lyricsFormat').value;a.click();}catch(e){toast(e.message);}};
window.addEventListener('beforeunload',event=>{if(state.dirty||state.lyricsDirty){event.preventDefault();event.returnValue='';}});
(async()=>{const fragment=new URLSearchParams(location.hash.slice(1)),key=fragment.get('key');if(key){history.replaceState(null,'',location.pathname+location.search);try{await api('/session',json('POST',{key}));}catch{}}
  try{await initialize();}catch(error){if(!$('loginDialog').open)toast(error.message);}
})();

