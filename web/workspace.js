'use strict';
window.Workspace=(()=>{
  $('projectTools').innerHTML=`<section class="studio-section"><h2>プロジェクト保存</h2><p class="hint">音源・採譜候補・保存した編集・歌詞・テンポをまとめて保存します。認証情報と外部GPUのジョブIDは含めません。</p><label class="studio-check"><input id="backupStems" type="checkbox">分離音声も含める（容量が増えます）</label><button id="backupProject" class="secondary">プロジェクトZIPを保存 ↓</button><p id="backupStatus" class="studio-status" role="status"></p></section>
  <section class="studio-section"><h2>楽器・区間だけ再採譜</h2><p class="hint">開始・終了は、この解析区間内の秒です。別の解析として試聴・編集し、確認後に元の曲へ反映します。</p><div class="studio-grid"><label>開始（秒）<input id="retransStart" type="number" min="0" step="0.01" value="0"></label><label>終了（秒）<input id="retransEnd" type="number" min="0.1" step="0.01" value="10"></label><label>対象楽器（複数選択可）<select id="retransParts" multiple size="4"></select></label><label>モデル<select id="retransModel"><option value="small">small</option><option value="medium">medium</option><option value="large">large</option></select></label><label>方法<select id="retransMode"><option value="separated">stem分離して採譜（標準）</option><option value="direct">原曲を直接採譜（比較用）</option><option value="compare">分離して比較</option></select></label><label>デバイス<select id="retransDevice"><option value="auto">自動</option><option value="cpu">CPU</option><option value="cuda">GPU</option></select></label><label>実行先<select id="retransBackend"></select></label></div><p class="hint">外部GPUの単価・待機上限は、上の解析設定を使用します。</p><div class="studio-buttons"><button id="retranscribe" class="secondary">指定区間を別の解析にする</button><button id="mergeNotes" class="primary" hidden>変更内容を確認して元の曲へ反映</button><button id="openParent" class="text-button" hidden>元の曲を開く</button><button id="undoMerge" class="text-button">直前の再採譜反映を取り消す</button></div><p id="retransStatus" class="studio-status" role="status"></p></section>`;

  function renderBudget(data, fill=false){
    const config=data.settings;
    if(fill){$('budgetEnabled').checked=config.enabled;$('monthlyBudget').value=config.monthly_usd;$('perJobBudget').value=config.per_job_usd;$('maxRemoteJobs').value=config.max_remote_jobs;}
    const message=(config.enabled?'予算管理 ON':'予算管理 OFF')+' · '+data.month+' UTC · 確保 USD '+data.reserved_usd.toFixed(3)+(config.enabled?' / '+config.monthly_usd.toFixed(2):'')+' · 未完了 '+data.active_remote_jobs+'件'+(data.unknown_reservations?' · 確保額不明 '+data.unknown_reservations+'件':'');
    $('budgetSummary').textContent=message;$('budgetStatus').textContent=message+'\n'+data.note;
  }
  async function refreshBudget(fill=false){renderBudget(await api('/providers/budget'),fill);}
  async function initialize(){try{await refreshBudget(true);}catch(error){toast(error.message);}}
  $('saveBudget').onclick=async()=>{try{const result=await api('/providers/budget',json('PUT',{enabled:$('budgetEnabled').checked,monthly_usd:Number($('monthlyBudget').value),per_job_usd:Number($('perJobBudget').value),max_remote_jobs:Number($('maxRemoteJobs').value)}));renderBudget(result,true);toast('予算設定を保存しました');}catch(error){toast(error.message);}};
  $('refreshBudget').onclick=()=>refreshBudget(true).catch(error=>toast(error.message));
  $('setupCheck').onclick=async()=>{
    const button=$('setupCheck');button.disabled=true;$('setupStatus').textContent='処理PCの導入状態を読み取っています…';
    try{const result=await api('/setup/checklist');$('setupChecklist').replaceChildren();for(const check of result.checks){const row=document.createElement('div');row.className='setup-item';const status=document.createElement('span');status.className='setup-state '+check.status;status.textContent=({ok:'確認済み',attention:'要確認',unknown:'取得不可',manual:'手動確認'})[check.status]||check.status;const body=document.createElement('div'),title=document.createElement('strong'),detail=document.createElement('p'),action=document.createElement('p');title.textContent=check.title+(check.optional?'（任意）':'');detail.textContent=check.detail;action.textContent='次の操作：'+check.action;body.append(title,detail,action);row.append(status,body);$('setupChecklist').append(row);}$('setupStatus').textContent='確認しました。モデルの利用条件・実推論・外出先からの接続は実際に確認してください。';}catch(error){$('setupStatus').textContent=error.message;toast(error.message);}finally{button.disabled=false;}
  };
  async function saveCurrent(){const id=state.job.id;function guard(){if(state.job?.id!==id)throw Error('解析が切り替わりました。保存をやり直してください');}await save();guard();if(state.dirty)throw Error('保存中に音符が変更されました。もう一度実行してください');if(state.lyricsDirty)await saveLyrics();guard();if(state.lyricsDirty)throw Error('保存中に歌詞が変更されました。もう一度実行してください');await window.Studio.saveTimeline();guard();}
  function loadEditor(){
    const job=state.job,info=job.options.retranscribe,choices=new Set(state.system.instruments.map(i=>i.id));
    $('retransParts').replaceChildren();for(const instrument of new Set([...state.notes.map(n=>n.instrument),...state.system.instruments.map(i=>i.id)])){if(!choices.has(instrument))continue;const item=option(instrument,label(instrument));item.selected=state.notes.some(n=>n.instrument===instrument);$('retransParts').append(item);}
    $('retransStart').value=0;$('retransEnd').value=Math.min(job.duration,30);$('retransStart').max=job.duration;$('retransEnd').max=job.duration;$('retransModel').value=job.options.model||'small';$('retransMode').value=['separated','direct','compare'].includes(job.options.mode)?job.options.mode:'separated';
    $('retransBackend').replaceChildren(option('local','自分の処理PC'));for(const provider of state.system.providers||[]){const item=option(provider.id,provider.name+(provider.configured?'':'（未設定）'));item.disabled=!provider.configured;$('retransBackend').append(item);}
    $('mergeNotes').hidden=!info;$('openParent').hidden=!info;$('retransStatus').textContent=info?'元の曲の '+info.start.toFixed(2)+'〜'+info.end.toFixed(2)+'秒 ／ '+info.instruments.map(label).join('・')+' の再採譜結果です。':'';$('backupStatus').textContent='';
    refreshBudget().catch(error=>toast(error.message));
  }
  $('backupProject').onclick=async()=>{
    const button=$('backupProject');button.disabled=true;$('backupStatus').textContent='編集を保存し、ZIPを準備しています…';
    try{await saveCurrent();await window.Studio.blobRequest('/jobs/'+state.job.id+'/project?include_stems='+$('backupStems').checked,undefined,'GET');$('backupStatus').textContent='保存しました。復元するには「保存したプロジェクトを開く」を使用してください。';}catch(error){$('backupStatus').textContent=error.message;toast(error.message);}finally{button.disabled=false;}
  };
  $('importProject').onclick=async()=>{
    const file=$('projectFile').files[0];if(!file){toast('プロジェクトZIPを選択してください');return;}if(file.size>500*1024**2){toast('プロジェクトZIPは500MB以内にしてください');return;}if(!leaveEdits())return;
    const button=$('importProject');button.disabled=true;$('importStatus').textContent='プロジェクトを確認・復元しています…';
    try{const form=new FormData();form.append('file',file);const result=await api('/projects/import',{method:'POST',body:form});state.dirty=false;state.lyricsDirty=false;await refreshJobs();await openJob(result.id);$('importStatus').textContent='別のプロジェクトとして復元しました。外部送信・解析は行っていません。';$('projectFile').value='';}catch(error){$('importStatus').textContent=error.message;toast(error.message);}finally{button.disabled=false;}
  };
  $('retranscribe').onclick=async()=>{
    const button=$('retranscribe');button.disabled=true;
    try{const instruments=[...$('retransParts').selectedOptions].map(item=>item.value),start=Number($('retransStart').value),end=Number($('retransEnd').value),backend=$('retransBackend').value;if(!instruments.length||!Number.isFinite(start)||!Number.isFinite(end)||end-start<.1||start<0||end>state.job.duration)throw Error('対象楽器と音声内の区間を指定してください');await saveCurrent();const costs=window.Studio.options(),quote=backend==='local'?null:await api('/providers/quote',json('POST',{...costs,backend}));const estimate=quote?.estimated_usd==null?'概算未設定':'概算 USD '+quote.estimated_usd.toFixed(4);const consent=backend!=='local'&&confirm('指定区間の音声を外部GPUへ送信し、新規課金が発生します。'+estimate+'。開始しますか？');if(backend!=='local'&&!consent)return;const result=await api('/jobs/'+state.job.id+'/notes/retranscribe',json('POST',{start,end,instruments,backend,model:$('retransModel').value,mode:$('retransMode').value,memory_safe:costs.memory_safe,separation_quality:costs.separation_quality,refine_other:costs.refine_other,skip_silence:costs.skip_silence,silence_db:costs.silence_db,device:$('retransDevice').value,remote_consent:consent,remote_hourly_usd:costs.remote_hourly_usd,remote_estimated_seconds:costs.remote_estimated_seconds,remote_max_seconds:costs.remote_max_seconds}));await refreshJobs();await openJob(result.id);toast('別の解析を作成しました。元の音符は反映するまで変更されません。');}catch(error){toast(error.message);$('retransStatus').textContent=error.message;}finally{button.disabled=false;}
  };
  $('mergeNotes').onclick=async()=>{const button=$('mergeNotes');button.disabled=true;try{await save();const parent=state.job.options.retranscribe.parent,body={child_id:state.job.id},plan=await api('/jobs/'+parent+'/notes/preview-merge',json('POST',body));if(!confirm(plan.start.toFixed(2)+'〜'+plan.end.toFixed(2)+'秒の '+plan.instruments.map(label).join('・')+'：'+plan.replaced_notes+'音を置き換え、'+plan.new_notes+'音を追加します。'+plan.note+' 反映しますか？'))return;await api('/jobs/'+parent+'/notes/merge',json('POST',body));await openJob(parent);toast('部分再採譜を反映しました。歌詞・テンポ・他の楽器は保持されています。');}catch(error){toast(error.message);}finally{button.disabled=false;}};
  $('openParent').onclick=()=>openJob(state.job.options.retranscribe.parent);
  $('undoMerge').onclick=async()=>{try{if(state.dirty)throw Error('未保存の音符があります。保存または編集の取り消し後に実行してください');await api('/jobs/'+state.job.id+'/notes/undo-merge',{method:'POST'});await openJob(state.job.id);toast('直前の部分再採譜の反映を取り消しました');}catch(error){toast(error.message);}};
  async function reconcile(job){
    if(!confirm('GPUサービス側で、この解析の終了・停止と料金を確認しましたか？ アプリはサービス側の停止や請求を検証できません。'))return;
    const value=prompt('サービス側で確認した金額をUSDで入力してください。確認済みで無料だった場合は0です。',String(job.manual_usd??job.estimate_usd??''));
    if(value===null)return;const amount=Number(value);if(!value.trim()||!Number.isFinite(amount)||amount<0||amount>10000){toast('確認した金額を0〜10000 USDで入力してください');return;}
    try{renderBudget(await api('/providers/budget/'+job.id+'/reconcile',json('POST',{amount_usd:amount,provider_stopped_confirmed:true})));$('providerHistoryButton').click();toast('手入力の確認済み額を記録しました。');}catch(error){toast(error.message);}
  }
  if(state.system)initialize();
  return {initialize,loadEditor,reconcile};
})();
