'use strict';

(() => {
  const view = $('karaokeView'), audio = $('kAudio'), background = $('kBackground');
  const canvas = $('kCanvas'), ctx = canvas.getContext('2d'), timeline = $('kTimeline');
  const lanes=document.createElement('canvas');
  const settingFields = [...view.querySelectorAll('[data-k-setting]')];
  const session = {id:null, data:null, settings:null, notes:[], lyrics:null, raw:[], image:null, run:null,
    generation:0, selected:-1, dirty:new Set(), uploading:null, roll:null, drawKey:'', busy:false,
    file:null, resume:null, guidePending:false, guideTimer:null};
  const clamp = value => Math.max(0, Math.min(1, value));
  const path = () => '/jobs/'+session.id+'/karaoke';
  const url = suffix => '/api'+path()+suffix;
  const status = value => { $('kStatus').textContent=value; };
  const fonts = {gothic:'"Meiryo", "Noto Sans CJK JP", sans-serif',
    rounded:'"BIZ UDGothic", "Meiryo", sans-serif', serif:'"MS Mincho", "Noto Serif CJK JP", serif'};

  function canLeave() {
    return !session.dirty.size || confirm('未保存のカラオケ編集があります。変更を破棄しますか？');
  }
  function sidebar(collapsed) {
    document.body.classList.toggle('karaoke-focus',collapsed);
    $('kToggleSidebar').textContent=collapsed?'履歴を表示':'履歴を隠す';
    $('kToggleSidebar').setAttribute('aria-expanded',!collapsed);
  }
  function pitchSupport() {
    const pitch=$('kPitchBackend').querySelector('[value="rmvpe"]');
    pitch.disabled=pitch.hidden=!state.system?.karaoke_rmvpe;
    if(pitch.disabled&&pitch.selected)$('kPitchBackend').value='yin';
  }
  function show() {
    $('workspaceView').hidden=true;
    $('settingsView').hidden=true;
    if(view.hidden&&matchMedia('(max-width:760px)').matches)sidebar(true);
    view.hidden=false;
    $('workspaceTab').classList.remove('active');
    $('settingsTab').classList.remove('active');
    $('karaokeTab').classList.add('active');
    $('audio').pause();
    stopMidi();
    window.Tones?.stop();
    $('breadcrumb').textContent='カラオケ制作';
    refreshChoices();
    pitchSupport();
    session.drawKey='';
  }
  function hide() {
    view.hidden=true;
    sidebar(false);
    audio.pause();
    background.pause();
    $('karaokeTab').classList.remove('active');
  }
  function refreshChoices() {
    const choices=state.jobs.filter(job=>job.status==='done');
    $('kJob').replaceChildren(option('','プロジェクトを選択'),
      ...choices.map(job=>option(job.id,job.name)));
    if (session.id && !choices.some(job=>job.id===session.id) && session.data)
      $('kJob').append(option(session.id,session.data.name));
    $('kJob').value=session.id||'';
    buttons();
  }
  function mark(part) {
    session.dirty.add(part);session.drawKey='';session.rollKey='';
    if(part!=='settings')lanes.width=0;
    if(session.run?.kind==='video'&&session.run.status==='done')$('kDownload').hidden=true;
    buttons();
  }
  function buttons() {
    const processing=Boolean(session.run?.status==='running'||session.busy||session.uploading);
    const blocked=!session.data||processing;
    $('kSave').disabled=blocked||!session.dirty.size;
    $('kExport').hidden=!session.data;
    $('kExport').disabled=blocked||!(session.data?.audio_key||session.data?.stems.includes('vocals')||
      session.settings?.backing==='vst');
    $('kGenerate').disabled=processing||!(session.file||session.data);
    $('kJob').disabled=processing||$('kJob').options.length<2;
    $('kFile').disabled=processing;
    $('kClearFile').disabled=processing;
    for(const button of view.querySelectorAll('[data-k-run]')) button.disabled=blocked;
  }
  function validateControls() {
    for (const input of settingFields) if (!input.checkValidity()) {
      input.reportValidity(); throw Error('設定値の範囲を確認してください');
    }
  }
  function hydrate(data) {
    session.data=data;
    session.settings={...data.settings};
    session.notes=structuredClone(data.melody.notes);
    session.lyrics=structuredClone(data.lyrics);
    session.selected=-1; session.roll=null;
    lanes.width=0;session.rollKey='';
    session.dirty.clear();
    $('kCurrentName').textContent=data.name;
    $('kWork').hidden=false;
    $('kStems').textContent=data.stems.length?'分離済み '+data.stems.length+'/4':'分離音源なし';
    $('kStems').title=data.offset?'元音源の開始位置 '+data.offset.toFixed(2)+' 秒':'';
    $('kCandidate').replaceChildren(option('','保存済みの編集を使用'),
      ...Object.entries(data.available_candidates).map(([key,text])=>option(key,text)));
    $('kVstRun').replaceChildren(option('','書き出しを選択'),
      ...data.vst_exports.map(run=>option(run.id,new Date(run.created*1000).toLocaleString('ja-JP'))));
    $('kInstruments').replaceChildren(...(state.system?.instruments||[]).filter(i=>i.id!=='drums')
      .map(i=>option(i.id,i.label)));
    for(const field of settingFields) {
      const value=data.settings[field.dataset.kSetting];
      if(field.type==='checkbox') field.checked=value;
      else field.value=value??'';
    }
    $('kRollMode').querySelector('[value="raw"]').disabled=!data.raw_available;
    $('kRollMode').value='corrected';
    $('kMidi').href=url('/melody.mid');
    $('kLrc').href=url('/lyrics.lrc'); $('kLrc').hidden=!data.lyrics;
    $('kProject').href='/api/jobs/'+session.id+'/project?include_stems=true';
    const listen=$('kListen');
    listen.querySelector('[value="mix"]').disabled=!data.audio_key;
    listen.querySelector('[value="guide"]').disabled=!data.audio_key;
    listen.querySelector('[value="backing"]').disabled=!data.audio_key;
    listen.querySelector('[value="vocals"]').disabled=!data.stems.includes('vocals');
    $('kGuide').hidden=!data.audio_key;
    $('kBacking').hidden=!data.audio_key;
    if (data.audio_key) {
      $('kGuide').href=url('/audio/'+data.audio_key+'/guide');
      $('kGuide').download='guide.wav';
      $('kBacking').href=url('/audio/'+data.audio_key+'/backing');
      $('kBacking').download='instrumental.wav';
    }
    if(!listen.selectedOptions[0]?.disabled)syncAudio();
    else if(!audio.getAttribute('src')){listen.value='original';syncAudio();}
    applyMedia();
    selectNote(-1);
    renderLyrics();
    refreshChoices();
    updateFields();
    showIssues();
    buttons();
  }
  async function open(id, alreadyAllowed=false) {
    if (!id||(!alreadyAllowed&&!canLeave())) return;
    const generation=++session.generation;
    status('プロジェクトを読み込み中');
    try {
      const data=await api('/jobs/'+id+'/karaoke');
      if(generation!==session.generation)return;
      if (id!==session.id) {
        audio.pause(); audio.removeAttribute('src'); audio.load();
        $('kListen').value=data.audio_key?'mix':'original';
      }
      if(session.id!==id) {
        clearTimeout(session.guideTimer);
        session.guidePending=false;
        $('kDownload').hidden=true;
        $('kFound').hidden=true;
        $('kLyricText').value='';
        $('kTrack').value=data.metadata?.title||data.name.replace(/\.[^.]+$/,'');
        $('kArtist').value=data.metadata?.artist||'';
        $('kSeparationModel').value=data.separation?.model||'htdemucs';
        $('kPitchBackend').value=data.melody.source==='rmvpe-directml'&&state.system?.karaoke_rmvpe?'rmvpe':'yin';
      }
      session.id=id; session.raw=[];session.run=null;
      hydrate(data);show();status('');
      await loadRuns(generation);
    }catch(e){if(generation===session.generation)status(e.message);}
  }
  async function save() {
    if(!session.dirty.size)return;
    validateControls();
    const update={};
    if(session.dirty.has('settings'))update.settings=session.settings;
    if(session.dirty.has('notes'))update.notes=session.notes;
    if(session.dirty.has('lyrics'))update.lyrics=session.lyrics;
    hydrate(await api(path(),json('PUT',update)));
  }
  async function act(action) {
    if(session.busy)return;
    session.busy=true;buttons();
    try{await action();}catch(e){status(e.message);}
    finally{session.busy=false;buttons();}
  }
  $('karaokeTab').onclick=show;
  async function enterProject() {
    show();
    try{
      if(state.dirty) await saveProjectNotes();
      if(state.lyricsDirty) await saveLyrics();
      await open(state.job.id);
    }catch(e){status(e.message);}
  }
  // The transcription save function belongs to the shared workspace.
  const saveProjectNotes=window.save;
  $('openKaraoke').onclick=enterProject;
  $('kJob').onchange=async()=>{await open($('kJob').value);refreshChoices();$('kExisting').open=false;};
  $('kAdvanced').onclick=()=>{
    const editing=view.classList.toggle('editing');
    $('kAdvanced').textContent=editing?'詳細編集を閉じる':'詳細編集';
    $('kAdvanced').setAttribute('aria-expanded',editing);
    if(!editing){
      $('kPreviewColumn').hidden=false;
      view.querySelector('.karaoke-grid').classList.remove('hide-preview');
      view.querySelector('.karaoke-grid').dataset.active='preview';
      view.querySelector('[data-k-panel="preview"]').setAttribute('aria-pressed','true');
    }
    session.drawKey='';
  };
  $('kToggleSidebar').onclick=()=>sidebar(!document.body.classList.contains('karaoke-focus'));
  $('kBackgroundToggle').onclick=()=>{
    const controls=$('kBackgroundControls');
    controls.hidden=!controls.hidden;
    $('kBackgroundToggle').setAttribute('aria-expanded',!controls.hidden);
  };
  $('kStop').onclick=()=>{audio.pause();audio.currentTime=0;};
  $('kFullscreen').onclick=async()=>{
    try {
      if(document.fullscreenElement)await document.exitFullscreen();
      else await $('kPlayer').requestFullscreen();
    }catch(e){status(e.message);}
  };
  function setFile(file) {
    if(file&&!/\.(mp3|wav|flac|m4a|aiff?|ogg|opus|webm)$/i.test(file.name)){
      status('MP3、WAV、FLAC、M4Aなどの音源を選んでください');
      return;
    }
    session.file=file||null;
    session.resume=null;
    $('kFileName').textContent=file?.name||'音源をドラッグ＆ドロップ';
    $('kClearFile').hidden=!file;
    if(!file)$('kFile').value='';
    status('');
    buttons();
  }
  $('kFile').onchange=()=>setFile($('kFile').files[0]);
  $('kClearFile').onclick=()=>setFile(null);
  $('kDrop').querySelector('label').onkeydown=event=>{
    if(event.key==='Enter'||event.key===' '){event.preventDefault();$('kFile').click();}
  };
  $('kDrop').ondragover=event=>{
    event.preventDefault();
    if(!$('kFile').disabled)$('kDrop').classList.add('dragover');
  };
  $('kDrop').ondragleave=event=>{
    if(!$('kDrop').contains(event.relatedTarget))$('kDrop').classList.remove('dragover');
  };
  $('kDrop').ondrop=event=>{
    event.preventDefault();
    $('kDrop').classList.remove('dragover');
    if(!$('kFile').disabled)setFile(event.dataTransfer.files[0]);
  };
  $('kUploadRange').onchange=()=>{
    for(const field of view.querySelectorAll('.k-clip'))field.hidden=$('kUploadRange').value!=='preview';
  };
  $('kSave').onclick=()=>act(async()=>{await save();status('保存済み');});
  $('kUpload').onsubmit=event=>{
    event.preventDefault();
    if($('kGenerate').disabled)return;
    if(!session.file){start('produce');return;}
    if(!canLeave())return;
    act(async()=>{
      if(session.resume){
        await api('/jobs/'+session.resume+'/retry',{method:'POST'});
        session.uploading=session.resume;
        $('kNewProgress').hidden=false;
        status('');
        void watchJob(session.resume);
        return;
      }
      const form=new FormData();
      form.append('file',session.file);
      form.append('analysis_range',$('kUploadRange').value);
      form.append('options',JSON.stringify({task:'karaoke',device:$('kDevice').value,
        start:+$('kClipStart').value,duration:+$('kClipDuration').value,
        lyrics_language:$('kLanguage').value,lyrics_model:$('kInitialModel').value,lyrics_source:'vocals',
        lyrics_quality:$('kLyricsQuality').value,karaoke_lookup:$('kLookup').checked,
        separation_quality:$('kSeparationQuality').value,karaoke_separation_model:$('kSeparationModel').value,
        pitch_backend:$('kPitchBackend').value}));
      status('音源を読み込み中');
      const job=await api('/jobs',{method:'POST',body:form});
      session.uploading=job.id;
      $('kNewProgress').hidden=false;
      $('kRunBox').hidden=true;
      status('');
      void watchJob(job.id);
    });
  };
  $('kCancelJob').onclick=()=>act(async()=>{if(session.uploading)await api('/jobs/'+session.uploading+'/cancel',{method:'POST'});});
  async function watchJob(id) {
    if(session.uploading!==id)return;
    try {
      const job=await api('/jobs/'+id);
      $('kJobProgress').value=job.progress;
      $('kJobStage').textContent=job.stage+' · '+Math.round(100*job.progress)+'%';
      if (['running','queued'].includes(job.status)) {
        setTimeout(()=>watchJob(id),1400);return;
      }
      $('kNewProgress').hidden=true;session.uploading=null;
      if(job.status==='done'){
        setFile(null);
        await refreshJobs();
        await open(id,true);
      } else if(['cancelled','failed','interrupted'].includes(job.status)) {
        status(job.error||'生成を中止しました。再生成すると保存済みの工程を利用します。');
        session.resume=id;
      } else status(job.error||job.stage);
      buttons();
    }catch(e){status(e.message);setTimeout(()=>watchJob(id),2400);}
  }
  function showIssues() {
    const box=$('kIssues'), issues=session.data?.production?.issues||[];
    box.hidden=!issues.length;
    box.replaceChildren(...issues.map(issue=>{
      const row=document.createElement('div');row.className='karaoke-issue';
      const label=document.createElement('span');label.textContent=issue.stage+'：'+issue.message;
      const again=document.createElement('button');again.type='button';again.className='secondary';
      again.textContent='再試行';again.onclick=()=>start('produce');
      row.append(label,again);
      return row;
    }));
  }
  async function loadRuns(generation) {
    const runs=await api(path()+'/runs');
    if(generation!==session.generation)return;
    const videos=runs.filter(r=>r.kind==='video'&&r.status==='done');
    $('kHistory').replaceChildren(...videos.map(run=>{
      const link=document.createElement('a');
      link.href=url('/runs/'+run.id+'/download');
      link.textContent=new Date(run.created*1000).toLocaleString('ja-JP')+' · '+run.result.encoder;
      return link;
    }));
    if (runs[0]) observe(runs[0],generation);
    else $('kRunBox').hidden=true;
  }
  function showRun(run) {
    session.run=run;
    $('kRunBox').hidden=run.status==='done';$('kProgress').value=run.progress||0;
    $('kStage').textContent=run.error||(run.stage||'')+(run.status==='running'?' · '+Math.round(100*run.progress)+'%':'');
    $('kCancel').hidden=run.status!=='running';
    const video=run.status==='done'&&run.kind==='video';
    if(video){
      $('kDownload').hidden=false;
      $('kDownload').href=url('/runs/'+run.id+'/download');
      $('kStage').textContent=run.result.height+'p / '+run.result.fps+' fps · '+run.result.encoder;
    }
    buttons();
  }
  function observe(run,generation) {
    showRun(run);
    if(run.status!=='running')return;
    setTimeout(async()=>{
      if(generation!==session.generation)return;
      try {
        const next=await api(path()+'/runs/'+run.id);
        if(generation!==session.generation)return;
        if(next.status==='done'){
          const data=await api(path());
          if(generation!==session.generation)return;
          const drafts={settings:session.settings,notes:session.notes,lyrics:session.lyrics};
          const unsaved=[...session.dirty];
          hydrate(data);
          for(const part of unsaved){session[part]=drafts[part];mark(part);}
          if(unsaved.includes('lyrics'))renderLyrics();
          if(unsaved.includes('settings')){
            for(const field of settingFields){
              const value=session.settings[field.dataset.kSetting];
              if(field.type==='checkbox')field.checked=value;else field.value=value??'';
            }
            applyMedia();updateFields();
          }
          if(['produce','guide','video'].includes(next.kind)&&data.audio_key){
            $('kListen').value='mix';syncAudio();
          }
          showRun(next);
          if(next.kind==='video')await loadRuns(generation);
        }else observe(next,generation);
        if(next.status!=='running'&&session.guidePending)scheduleGuide();
      }catch(e){status(e.message);observe(run,generation);}
    },1000);
  }
  function start(kind) {
    return act(async()=>{
      if(kind==='melody'&&session.data.melody.source==='edited'&&!confirm('編集済みの歌唱ノートを再抽出結果に置き換えますか？'))return;
      if(kind==='lyrics'&&session.lyrics?.edited&&!confirm('保存した歌詞を同期結果に置き換えますか？'))return;
      await save();
      const request={kind,all_stems:$('kSeparateMode').value==='all',device:$('kDevice').value,
        separation_quality:$('kSeparationQuality').value,karaoke_separation_model:$('kSeparationModel').value,
        pitch_backend:$('kPitchBackend').value,
        karaoke_lookup:$('kLookup').checked};
      if(kind==='produce')Object.assign(request,{lyrics_model:$('kInitialModel').value,lyrics_language:$('kLanguage').value,
        lyrics_quality:$('kLyricsQuality').value,lyrics_text:$('kLyricText').value});
      if(kind==='lyrics')Object.assign(request,{lyrics_model:$('kLyricsModel').value,lyrics_language:$('kLanguage').value,
        lyrics_quality:$('kLyricsQuality').value,lyrics_text:$('kLyricText').value,
        start:+$('kLyricsStart').value,end:$('kLyricsEnd').value?+$('kLyricsEnd').value:null});
      const result=await api(path()+'/runs',json('POST',request));
      if(kind==='guide'||kind==='video'||kind==='produce')session.guidePending=false;
      if(kind==='video')$('kDownload').hidden=true;
      observe(result,session.generation);
    });
  }
  for(const button of view.querySelectorAll('[data-k-run]')) button.onclick=()=>start(button.dataset.kRun);
  $('kExport').onclick=()=>start('video');
  $('kCancel').onclick=()=>{
    if(session.run) act(async()=>{await api(path()+'/runs/'+session.run.id+'/cancel',{method:'POST'});});
  };
  $('kUseCandidate').onclick=()=>act(async()=>{
    if(session.notes.length&&(!confirm('歌唱ノートを選択した結果に置き換えますか？')))return;
    await save();
    const candidate=$('kCandidate').value;
    if(candidate)hydrate(await api(path(),json('PUT',{candidate})));
    else {
      const job=await api('/jobs/'+session.id);
      const take=job.edited?.notes||job.result.candidates[job.result.default_candidate].notes;
      hydrate(await api(path(),json('PUT',{notes:take.filter(n=>n.instrument==='voice')})));
    }
  });

  function updateFields() {
    $('kVstWrap').hidden=session.settings.backing!=='vst';
    $('kInstrumentsWrap').hidden=session.settings.tone!=='vst';
    $('kMediaWrap').hidden=session.settings.background_mode==='solid';
    $('kGuideLevel').value=Math.round(session.settings.guide*100)+'%';
    const s=session.settings;
    $('kOutput').value=s.show_pitch?(s.vocals>0?'vocals':s.guide>0?'guide':'backing'):
      (!s.vocals&&!s.guide&&s.show_lyrics?'lyrics':'custom');
  }
  const guideSettings=new Set(['tone','guide','vocals','backing','backing_volume','vst_run','vst_instrument','octave']);
  function scheduleGuide() {
    if(!session.data?.audio_key)return;
    session.guidePending=true;
    clearTimeout(session.guideTimer);
    session.guideTimer=setTimeout(()=>{
      if(!session.busy&&!session.uploading&&session.run?.status!=='running'&&session.guidePending)start('guide');
    },420);
  }
  $('kOutput').onchange=()=>{
    const mode=$('kOutput').value;
    if(mode==='custom')return;
    const s=session.settings;
    Object.assign(s,{guide:mode==='guide'?(s.guide||.3):0,vocals:mode==='vocals'?1:0,
      show_pitch:mode!=='lyrics',show_lyrics:true});
    for(const field of settingFields) {
      if(field.type==='checkbox')field.checked=s[field.dataset.kSetting];
      else field.value=s[field.dataset.kSetting]??'';
    }
    updateFields();mark('settings');scheduleGuide();
  };
  view.querySelector('[data-k-setting="guide"]').oninput=event=>{
    $('kGuideLevel').value=Math.round(Number(event.target.value)*100)+'%';
  };
  for(const field of settingFields) field.onchange=()=>{
    const key=field.dataset.kSetting;
    if(!field.checkValidity()){field.reportValidity();return;}
    session.settings[key]=field.type==='checkbox'?field.checked:
      ['number','range'].includes(field.type)||'number' in field.dataset?Number(field.value):field.value||null;
    if(key==='background_mode')applyMedia();
    updateFields();mark('settings');
    if(guideSettings.has(key))scheduleGuide();
  };
  $('kMedia').onchange=()=>act(async()=>{
    const file=$('kMedia').files[0];if(!file)return;
    const form=new FormData();form.append('file',file);
    const info=await api(path()+'/background',{method:'POST',body:form});
    session.data.background=info.kind;
    session.data.background_version=info.version;
    session.settings.background_mode=info.kind;
    view.querySelector('[data-k-setting="background_mode"]').value=info.kind;
    $('kMedia').value='';
    applyMedia();mark('settings');
  });
  function syncAudio() {
    if(!session.data)return;
    const choice=$('kListen').selectedOptions[0]?.disabled?'original':$('kListen').value;
    const src=choice==='original'||choice==='vocals'?'/api/jobs/'+session.id+'/audio?stem='+choice:
      url('/audio/'+session.data.audio_key+'/'+choice);
    if(audio.getAttribute('src')===src)return;
    const time=audio.currentTime, wasPlaying=!audio.paused;
    audio.src=src;
    audio.addEventListener('loadedmetadata',()=>{audio.currentTime=Math.min(time,audio.duration||0);if(wasPlaying) audio.play().catch(()=>{});},{once:true});
  }
  $('kListen').onchange=syncAudio;
  $('kLoop').onchange=()=>audio.loop=$('kLoop').checked;
  function applyMedia() {
    background.pause();background.removeAttribute('src');background.hidden=true;
    session.image=null;
    if(session.settings.background_mode===session.data.background) {
      const media=url('/background')+'?v='+(session.data.background_version||session.data.background);
      if(session.settings.background_mode==='image'){
        session.image=new Image();session.image.onload=()=>session.drawKey='';session.image.src=media;
      }else if(session.settings.background_mode==='video'){
        background.src=media;background.loop=true;background.hidden=false;
      }
    }
    session.drawKey='';
  }
  function syncVideo() {
    if(background.hidden||!background.duration)return;
    const wanted=audio.currentTime%background.duration;
    if(Math.abs(background.currentTime-wanted)>(audio.paused ? .015 : .12))background.currentTime=wanted;
    if(audio.paused)background.pause();
    else if(background.paused)background.play().catch(()=>{});
  }
  $('kSearch').onclick=()=>act(async()=>{
    const query={track:$('kTrack').value.trim(),artist:$('kArtist').value.trim(),
      duration:session.data.offset?null:session.data.duration};
    if(!query.track)throw Error('曲名を入力してください');
    const found=await api(path()+'/lyrics/search',json('POST',query));
    $('kFound').replaceChildren(option('','歌詞を選択'),...found.map((item,i)=>option(i,
      [item.title,item.artist,item.duration&&timeLabel(Math.round(item.duration)),item.lrc&&'時刻付き'].filter(Boolean).join(' · '))));
    $('kFound').hidden=!found.length;
    $('kFound').onchange=()=>{
      if($('kFound').value==='')return;
      const item=found[+$('kFound').value];
      const matchingLength=!query.duration||!item.duration||Math.abs(item.duration-query.duration)<=3;
      $('kLyricText').value=matchingLength?(item.lrc||item.text):(item.text||item.lrc);
      status(item.lrc&&!matchingLength?'候補の曲の長さが異なります。バージョンを確認してください。':'');
    };
    status(found.length?'':'候補がありません。歌詞を入力するか、自動抽出を実行できます。');
  });
  $('kLrcFile').onchange=()=>act(async()=>{
    const file=$('kLrcFile').files[0];
    if(!file)return;
    if(file.size>80_000)throw Error('LRCは20,000文字までです');
    const text=await file.text();
    if(text.length>20_000)throw Error('LRCは20,000文字までです');
    $('kLyricText').value=text;
    $('kLrcFile').value='';
  });

  function numeric(input,value,step) {
    input.type='number';input.value=value;input.step=step;input.min=0; input.max=session.data.duration.toFixed(3);
    return input;
  }
  function renderLyrics() {
    const list=$('kLyrics');list.replaceChildren();
    for(const [index,line] of (session.lyrics?.segments||[]).entries()){
      const row=document.createElement('details');row.className='k-lyric-row';
      const summary=document.createElement('summary');summary.textContent=timeLabel(line.start)+' · '+line.text;
      if(line.needs_review){
        const warning=document.createElement('span');warning.className='k-lyric-review';warning.textContent='要確認';
        warning.title='一致に不確かな箇所があります。試聴して歌詞と時刻を確認してください。';summary.append(warning);
      }
      const form=document.createElement('div');form.className='karaoke-fields';
      const add=(title,input)=>{const label=document.createElement('label');label.textContent=title;label.append(input);form.append(label);return input;};
      const start=add('開始（秒）',numeric(document.createElement('input'),line.start.toFixed(3),'.001'));
      const end=add('終了（秒）',numeric(document.createElement('input'),line.end.toFixed(3),'.001'));
      const word=add('歌詞',document.createElement('input'));word.value=line.text;word.maxLength=2000;
      const ruby=add('ふりがな',document.createElement('input'));ruby.value=line.ruby||'';ruby.maxLength=500;
      const detailed=add('単語・文字の時刻（開始、終了、文字をタブ区切りで1行ずつ）',document.createElement('textarea'));
      detailed.rows=3;detailed.parentElement.className='kWide';
      detailed.value=line.words.map(w=>[w.start,w.end,w.text].join('\t')).join('\n');
      const original=detailed.value;
      const apply=document.createElement('button');apply.textContent='反映';apply.className='secondary';
      const jump=document.createElement('button');jump.textContent='この位置へ';jump.className='secondary';
      const del=document.createElement('button');del.textContent='削除';del.className='text-button danger';
      apply.onclick=()=>{
        const safeStart=Math.min(session.data.duration,+start.value),safeEnd=Math.min(session.data.duration,+end.value);
        const changed=(detailed.value!==original), changedLine=(Math.abs(safeStart-line.start)>.00051||
          Math.abs(safeEnd-line.end)>.00051||word.value!==line.text);
        if(!word.value.trim()||!(safeEnd>safeStart)){status('歌詞と時刻を確認してください');return;}
        let words=changedLine?[]:line.words;
        if(changed) words=detailed.value.split('\n').filter(v=>v.trim()).map(value=>{
          const [a,b,...text]=value.split('\t');return {start:Number(a),end:Number(b),text:text.join('\t')};
        });
        if(words.some(w=>!w.text||!Number.isFinite(w.start)||!Number.isFinite(w.end)||w.start<safeStart-.001||
          w.end>safeEnd+.001||w.end<w.start)){status('単語・文字の時刻と区切りを確認してください');return;}
        status('');
        session.lyrics.segments[index]={...line,start:safeStart,end:safeEnd,text:word.value,ruby:ruby.value,words,needs_review:false,
          word_timing:words.length?(changed?'manual':line.word_timing):'none'};
        mark('lyrics');renderLyrics();
      };
      jump.onclick=()=>audio.currentTime=line.start;
      del.onclick=()=>{session.lyrics.segments.splice(index,1);mark('lyrics');renderLyrics();};
      form.append(apply,jump,del);row.append(summary,form);list.append(row);
    }
  }
  $('kAddLyric').onclick=()=>{
    session.lyrics??={mode:'align',language:'ja',model:'manual',source:'vocals',segments:[],warnings:[],edited:true};
    const end=Math.min(audio.currentTime+3,session.data.duration),start=Math.min(audio.currentTime,end-.05);
    session.lyrics.segments.push({text:'歌詞',ruby:'',start:Math.max(0,start),end,words:[],word_timing:'none'});
    mark('lyrics');renderLyrics();$('kLyrics').lastElementChild.open=true;
  };
  function selectNote(index) {
    session.selected=index;
    const note=session.notes[index];
    $('kNoteEditor').disabled=!note;
    if(note){$('kPitch').value=note.pitch;$('kNoteStart').value=note.start.toFixed(3);$('kNoteEnd').value=note.end.toFixed(3);}
    session.drawKey='';
    session.rollKey='';
  }
  $('kRollMode').onchange=()=>act(async()=>{
    if($('kRollMode').value==='raw'&&!session.raw.length)session.raw=(await api(path()+'/raw')).notes;
    selectNote(-1);
  });
  $('kRoll').onclick=event=>{
    const rect=$('kRoll').getBoundingClientRect(),x=event.clientX-rect.left,y=event.clientY-rect.top;
    const hit=session.roll?.hits.findLast(h=>x>=h.x&&x<=h.x+h.width&&y>=h.y&&y<=h.y+h.height);
    if(hit&&$('kRollMode').value==='corrected')selectNote(hit.i);
    else if(session.roll&&x>=session.roll.left)audio.currentTime=Math.min(session.data.duration,
      session.roll.start+(x-session.roll.left)/(session.roll.w-session.roll.left)*session.roll.span);
  };
  $('kAddNote').onclick=()=>{
    const start=Math.min(audio.currentTime,session.data.duration-.04);
    $('kRollMode').value='corrected';
    session.notes.push({instrument:'voice',pitch:60,start,end:Math.min(start+.4,session.data.duration),velocity:80});
    selectNote(session.notes.length-1);mark('notes');
  };
  $('kApplyNote').onclick=()=>{
    const note=session.notes[session.selected], p=+$('kPitch').value,a=+$('kNoteStart').value,b=Math.min(+$('kNoteEnd').value,session.data.duration);
    if(!note||!Number.isInteger(p)||p<0||p>127||a<0||b<=a){status('音高と時刻を確認してください');return;}
    Object.assign(note,{pitch:p,start:a,end:b});mark('notes');
  };
  $('kDeleteNote').onclick=()=>{if(session.selected>=0){session.notes.splice(session.selected,1);selectNote(-1);mark('notes');}};

  for(const button of view.querySelectorAll('[data-k-panel]')) button.onclick=()=>{
    const pane=view.querySelector('[data-k-pane="'+button.dataset.kPanel+'"]');
    const grid=view.querySelector('.karaoke-grid');
    if(matchMedia('(max-width: 850px)').matches){grid.dataset.active=button.dataset.kPanel;pane.hidden=false;}
    else {pane.hidden=!pane.hidden;grid.classList.toggle('hide-'+button.dataset.kPanel,pane.hidden);}
    for(const b of view.querySelectorAll('[data-k-panel]'))
      b.setAttribute('aria-pressed',String(matchMedia('(max-width: 850px)').matches?
        b.dataset.kPanel===grid.dataset.active:!view.querySelector('[data-k-pane="'+b.dataset.kPanel+'"]').hidden));
    session.drawKey='';
  };
  function rect(x,y,w,h,color) {ctx.fillStyle=color;ctx.fillRect(x,y,w,h);}
  function bar(x,y,right,bottom,radius,fill,outline) {
    if(right<=x||bottom<=y)return;
    ctx.beginPath();
    ctx.roundRect(x,y,right-x,bottom-y,radius);
    ctx.fillStyle=fill;ctx.fill();
    if(outline){ctx.strokeStyle=outline;ctx.lineWidth=1.4;ctx.stroke();}
  }
  function type(value,x,y,size,color,outline,stroke,align='left') {
    ctx.font='700 '+size+'px '+fonts[session.settings.font];
    ctx.textAlign=align;ctx.textBaseline='middle';ctx.lineJoin='round';
    ctx.lineWidth=stroke;ctx.strokeStyle=outline;ctx.strokeText(value,x,y);
    ctx.fillStyle=color;ctx.fillText(value,x,y);
  }
  function paintLine(line,time,rightRow,layout) {
    const s=session.settings, [lo,hi,upper,lower]=layout.lyrics;
    const glyphs=line.glyphs, chars=glyphs.map(glyph=>glyph[0]);
    let size=s.font_size;
    const measure=()=>{
      ctx.font='700 '+size+'px '+fonts[s.font];
      const positions=[0];
      for(const char of chars)positions.push(positions.at(-1)+ctx.measureText(char).width);
      return positions;
    };
    let positions=measure();
    if(positions.at(-1)>hi-lo){size=Math.max(12,Math.floor(size*(hi-lo)/positions.at(-1)));positions=measure();}
    const x=rightRow?hi-positions.at(-1):lo, y=rightRow?lower:upper;
    const amount=glyphs.map(([,a,b])=>clamp((time-a)/Math.max(.005,b-a)));
    const lyric=(fill,outline,stroke)=>chars.forEach((char,i)=>type(char,x+positions[i],y,size,fill,outline,stroke));
    lyric(s.lyric_color,'#080b10',size*.176);
    const edge=9;
    const painted=Math.max(0,...amount.map((value,i)=>value?positions[i]+value*(positions[i+1]-positions[i]):0));
    if(painted>0){
      ctx.save();ctx.beginPath();
      ctx.rect(x-edge,y-size*.48,painted+edge+(painted>=positions.at(-1)?edge:0),size*1.2);
      ctx.clip();lyric(s.lyric_sung,'#f8faff',size*.15);ctx.restore();
    }
    if(!s.furigana)return;
    for(const [a,b,reading] of line.readings){
      const center=x+(positions[a]+positions[b])/2, rubyY=y-size*.75;
      let rubySize=Math.max(9,Math.round(size*.405));
      ctx.font='700 '+rubySize+'px '+fonts[s.font];
      const advance=ctx.measureText(reading).width, available=positions[b]-positions[a]+edge;
      if(advance>available)rubySize=Math.max(8,Math.floor(rubySize*available/advance));
      type(reading,center,rubyY,rubySize,s.lyric_color,'#080b10',size*.10,'center');
      const fraction=amount.slice(a,b).reduce((sum,p)=>sum+p,0)/(b-a);
      if(fraction<=0)continue;
      const width=ctx.measureText(reading).width+edge;
      ctx.save();ctx.beginPath();ctx.rect(center-width/2,rubyY-rubySize,width*fraction,rubySize*2);
      ctx.clip();type(reading,center,rubyY,rubySize,s.lyric_sung,'#f8faff',size*.10,'center');ctx.restore();
    }
  }
  function drawPreview(time) {
    const s=session.settings;
    const {lines,pages,layout}=session.data.scene;
    const media=session.image?.naturalWidth?session.image:(!background.hidden&&background.readyState>=2?background:null);
    rect(0,0,1280,720,s.background);
    if(media){
      const w=media.videoWidth||media.naturalWidth, h=media.videoHeight||media.naturalHeight, k=Math.max(1280/w,720/h);
      ctx.drawImage(media,(1280-k*w)/2,(720-k*h)/2,k*w,k*h);
      rect(0,0,1280,720,'rgba(0,0,0,'+(1-s.background_brightness)+')');
    }
    if(s.show_pitch){
      const scroll=s.pitch_motion==='scroll';
      const page=pages.findLast(([left])=>left<=time)||pages[0];
      const start=scroll?Math.max(0,time-.24*s.window):page[0], end=scroll?start+s.window:page[1];
      const visible=session.notes.filter(n=>n.start<end&&n.end>start);
      let lo=54,hi=66;
      if(visible.length){
        lo=visible.reduce((a,n)=>Math.min(a,n.pitch),128)-1;
        hi=visible.reduce((a,n)=>Math.max(a,n.pitch),-1)+1;
        if(hi-lo<8){lo-=Math.floor((8-hi+lo)/2);hi=lo+8;}
      }
      const [x0,y0,x1,y1]=layout.pitch_inner;
      const x=t=>x0+(x1-x0)*clamp((t-start)/(end-start)),y=p=>y1-(y1-y0)*(p-lo)/(hi-lo);
      bar(...layout.pitch,12,media?'rgba(9,16,26,.745)':'#131d2a','#53647b');
      if(s.grid){
        const step=Math.max(1,Math.ceil((hi-lo)/14));
        for(let p=lo;p<=hi;p+=step)rect(x0,y(p),x1-x0,.75,p%12===0?'#536982':'#2d4157');
        for(let division=1;division<6;division++)rect(x0+(x1-x0)*division/6,y0,.7,y1-y0,'#20354c');
      }
      const half=Math.max(4.8,Math.min(7.8,(y1-y0)/(hi-lo)*.47));
      for(const note of visible){
        const level=y(note.pitch),left=x(note.start),right=Math.min(x1,Math.max(left+3,x(note.end)));
        bar(left,level-half,right,level+half,half*.85,'#26354a','#8094ad');
        bar(left+1,level-half+1,Math.min(right,x(time)),level+half-1,half*.7,s.accent);
      }
      const marker=x(time);
      rect(marker-1.3,y0-11,2.6,y1-y0+23,'#faf4da');
      ctx.beginPath();ctx.moveTo(marker-4,y0-13);ctx.lineTo(marker+4,y0-13);ctx.lineTo(marker,y0-6);
      ctx.fillStyle='#f7d481';ctx.fill();
    }
    if(!s.show_lyrics)return;
    const index=lines.findLastIndex(l=>l.start<=time);
    let now=index>=0&&time<=lines[index].end+layout.hold?lines[index]:null, next=lines[index+1];
    if(!now&&next&&next.start-time<=layout.lead){
      now=next;next=lines[index+2];
      const countdown=now.start-time;
      if(countdown>.05&&countdown<=4)type(String(Math.ceil(countdown)),78,418,42,'#ffffff','#0b1017',8);
    }
    if(now)paintLine(now,time,false,layout);
    if(next&&next.start-time<=13)paintLine(next,time,true,layout);
  }
  function drawTimeline(time) {
    const w=Math.max(1,timeline.clientWidth), h=128, ratio=devicePixelRatio||1;
    const total=session.data.duration;
    if(lanes.width!==Math.floor(w*ratio)||lanes.height!==Math.floor(h*ratio)){
      lanes.width=w*ratio;lanes.height=h*ratio;
      timeline.width=lanes.width;timeline.height=lanes.height;
      const g=lanes.getContext('2d');g.scale(ratio,ratio);
      g.fillStyle='#131619';g.fillRect(0,0,w,h);
      const interval=total<15?2:total<120?10:30;
      for(let second=0;second<total;second+=interval){
        const x=second*w/total;
        g.fillStyle='#353b43';g.fillRect(x,0,1,h);
        g.font='10px sans-serif';g.fillStyle='#b1b8c0';g.fillText(timeLabel(second),x+4,10);
      }
      const track=(start,end,i,color)=>{g.fillStyle=color;g.fillRect(start*w/total,15+i*28,Math.max(1,(end-start)*w/total),22);};
      if(session.data.stems.includes('vocals')){track(0,total,0,'#41564e');track(0,total,1,'#4b515e');}
      session.notes.forEach(note=>track(note.start,note.end,2,'#87867b'));
      session.lyrics?.segments.forEach(line=>track(line.start,line.end,3,'#77716a'));
    }
    const g=timeline.getContext('2d');
    g.drawImage(lanes,0,0);
    g.fillStyle=session.settings.accent;g.fillRect(time*lanes.width/total,0,Math.max(2,ratio),lanes.height);
  }
  timeline.onclick=event=>{audio.currentTime=clamp(event.offsetX/timeline.clientWidth)*session.data.duration;};
  timeline.onkeydown=event=>{
    if(event.key==='ArrowRight'||event.key==='ArrowLeft'){
      event.preventDefault();audio.currentTime=Math.max(0,Math.min(session.data.duration,audio.currentTime+(event.key==='ArrowRight'?1:-1)));
    }
  };
  function animate() {
    requestAnimationFrame(animate);
    if(view.hidden||!session.data)return;
    const time=audio.currentTime||0, key=[Math.round(time*60),timeline.clientWidth,$('kRollPanel').open,$('kRoll').clientWidth].join('/');
    if(session.drawKey===key)return;
    session.drawKey=key;
    syncVideo();
    drawPreview(time);
    if(!view.classList.contains('editing'))return;
    const raw=$('kRollMode').value==='raw', span=Math.min(20,session.data.duration);
    const left=Math.max(0,Math.min(Math.floor(time*4)/4-4,session.data.duration-span));
    const rollKey=[left,$('kRoll').clientWidth,$('kRoll').clientHeight,raw,session.selected].join('/');
    if($('kRollPanel').open&&!$('kPreviewColumn').hidden&&$('kRoll').clientWidth&&session.rollKey!==rollKey){
      const notes=raw?session.raw:session.notes;
      session.roll=drawPianoRoll($('kRoll'),notes,left,span,'all',raw?null:session.selected).geometry;
      $('kNoteCount').textContent=notes.length+' 音';
      session.rollKey=rollKey;
    }
    drawTimeline(time);
  }
  audio.addEventListener('play',syncVideo);
  audio.addEventListener('pause',syncVideo);
  background.addEventListener('loadeddata',()=>session.drawKey='');
  background.addEventListener('seeked',()=>session.drawKey='');
  window.addEventListener('beforeunload',event=>{if(session.dirty.size){event.preventDefault();event.returnValue='';}});
  window.Karaoke={hide,open,pitchSupport};
  buttons();
  requestAnimationFrame(animate);
})();
