'use strict';
window.Tones = (() => {
  $('tonePanel').innerHTML = `<section class="studio-section">
    <h2>音色合わせ <span class="muted">実験的</span></h2>
    <p class="hint">分離音と同じMIDIフレーズを処理PCの音源で鳴らし、近い設定を探します。音源・アンプ・エフェクトは事前登録した組み合わせから選びます。</p>
    <p id="toneSetup" class="hint" role="status"></p>
    <div class="studio-grid">
      <label>対象パート<select id="tonePart"></select></label>
      <label>比較する分離音<select id="toneSource"></select></label>
      <label>音源・エフェクト<select id="toneProfile"></select></label>
      <label>開始（秒）<input id="toneStart" type="number" min="0" step="0.01" value="0"></label>
      <label>終了（秒）<input id="toneEnd" type="number" min="0.25" step="0.01" value="4"></label>
      <label>探索回数<select id="toneTrials"><option value="12">12回</option><option value="24" selected>24回</option><option value="48">48回</option><option value="96">96回</option></select></label>
    </div>
    <p class="hint">音が鳴り始める前から0.25〜12秒を指定。ドラムは分離したdrumsとドラム用音源を選びます。otherには複数楽器が残る場合があります。ギターは「伴奏の追加分離」でguitarを用意すると比較しやすくなります。</p>
    <p id="toneArtHint" class="hint"></p>
    <div class="studio-buttons"><button id="toneRun" class="secondary" disabled>近い音色を探す</button><button id="toneCancel" class="text-button" hidden>探索を中止</button><button id="toneRefresh" class="text-button">導入状態・履歴を更新</button></div>
    <p id="toneStatus" class="studio-status" role="status"></p>
    <div id="toneResults"></div><div id="toneHistory" class="studio-buttons"></div>
    <p class="hint">音色設定は音符を変更しません。設定ZIPは音色合わせから別に取得します。stateはDawDreamer用で、DAWへ直接読み込める共通プリセット形式ではありません。</p>
    <h3>選んだ音色でデモを作る</h3>
    <p class="hint">各パートの探索済み候補を選んで、最大30秒をVSTで再演奏します。分離したボーカルを重ねることもできます。原曲の楽器音声はミックスしません。</p>
    <div id="toneDemoLayers" class="studio-grid"></div>
    <div class="studio-grid">
      <label>デモ開始（秒）<input id="toneDemoStart" type="number" min="0" step="0.01" value="0"></label>
      <label>デモ終了（秒）<input id="toneDemoEnd" type="number" min="0.25" step="0.01" value="30"></label>
      <label>原音への音量追従<select id="toneDemoStrength"><option value="0">音量のみ</option><option value="0.35">弱め</option><option value="0.65" selected>標準</option><option value="0.85">強め</option></select></label>
      <label><input id="toneDemoVocals" type="checkbox" checked> 分離したボーカルを含める</label>
      <label>ボーカル音量（dB）<input id="toneDemoVoiceGain" type="number" min="-12" max="12" step="1" value="0"></label>
      <label><input id="toneDemoStereo" type="checkbox" checked> 原音の左右の広がりに合わせる</label>
    </div>
    <div class="studio-buttons"><button id="toneDemoRun" class="secondary" disabled>デモを作成</button><button id="toneDemoCancel" class="text-button" hidden>デモを中止</button></div>
    <p id="toneDemoStatus" class="studio-status" role="status"></p>
    <div id="toneDemoResults"></div><div id="toneDemoHistory" class="studio-buttons"></div>
  </section>`;
  let config = {ready: false, profiles: []}, timer, generation = 0, current = null;
  let demoTimer, demoGeneration = 0, demoCurrent = null;
  const sourceNames = {bass: 'ベース', guitar: 'ギター', other: 'その他の伴奏（複数楽器の可能性）', accompaniment: '追加分離した伴奏', drums: 'ドラム'};
  function stopPolling() { clearTimeout(timer); timer = null; }
  function stop() {
    stopPolling(); ++generation; clearTimeout(demoTimer); ++demoGeneration;
    for (const audio of $('tonePanel').querySelectorAll('audio')) audio.pause();
  }
  function validJob(job, token) { return state.job?.id === job && generation === token; }
  function choices() {
    const part = $('tonePart').value, old = $('toneProfile').value;
    for (const source of $('toneSource').options) source.disabled = (part === 'drums') !== (source.value === 'drums');
    $('toneProfile').replaceChildren();
    for (const p of config.profiles.filter(p => p.available && p.instruments.includes(part))) {
      const option = document.createElement('option'); option.value = p.id; option.textContent = p.name; $('toneProfile').append(option);
    }
    if ([...$('toneProfile').options].some(p => p.value === old)) $('toneProfile').value = old;
    const sourceValid = [...$('toneSource').selectedOptions].some(option => !option.disabled);
    const selectedProfile=config.profiles.find(p=>p.id===$('toneProfile').value);
    $('toneArtHint').textContent=selectedProfile && STRING_PARTS.has(part) ? '登録済みの奏法: '+((selectedProfile.articulations||[]).map(k=>ART_LABELS[k]||k).join(' / ')||'なし')+'。単音のベンド・スライド・ビブラートは音源と同じベンド範囲（'+(selectedProfile.pitch_bend_range||2)+'半音）で再生します。' : '';
    $('toneRun').disabled = !config.ready || !$('toneProfile').value || !sourceValid || current?.status === 'running' || demoCurrent?.status === 'running';
    updateDemoButton();
  }
  $('tonePart').onchange = () => {
    const preferred = $('tonePart').value === 'drums' ? 'drums' : $('tonePart').value.includes('bass') ? 'bass' : $('tonePart').value.includes('guitar') ? 'guitar' : 'other';
    if ([...$('toneSource').options].some(p => p.value === preferred)) $('toneSource').value = preferred;
    else $('toneSource').value = [...$('toneSource').options].find(p => ($('tonePart').value === 'drums') === (p.value === 'drums'))?.value || '';
    choices();
  };
  $('toneProfile').onchange=choices;
  function render(data, job) {
    current = data; $('toneCancel').hidden = data?.status !== 'running'; choices();
    $('toneResults').replaceChildren();
    if (!data) { $('toneStatus').textContent = '対象パートと分離音を選択してください。'; return; }
    const names = {running: '音色を探索しています', done: '探索が完了しました', failed: '探索に失敗しました', cancelled: '探索を中止しました', interrupted: '探索が中断しました'};
    $('toneStatus').textContent = (names[data.status] || data.status) + (data.completed_trials ? ` · ${data.completed_trials}/${data.total_trials}回` : '') + (data.error ? '\n'+data.error : '') + (data.stale ? '\n音符が探索時から変更されています。再探索してください。' : '');
    if (data.status !== 'done') return;
    const base = '/api/jobs/'+job+'/tones/'+data.id;
    const info = document.createElement('p'); info.className = 'hint'; info.textContent = data.profile_name+' · '+label(data.request.instrument)+' · '+data.request.start+'〜'+data.request.end+'秒。比較指標は小さいほど近い値です。類似率ではありません。';
    $('toneResults').append(info);
    function player(title, url) {
      const row = document.createElement('div'); row.className = 'audio-row';
      const text = document.createElement('span'); text.textContent = title;
      const audio = document.createElement('audio'); audio.controls = true; audio.preload = 'none'; audio.src = url; audio.setAttribute('aria-label', title);
      audio.onplay = () => { stopMidi(); window.Studio?.stopCompare(); for (const other of $('toneResults').querySelectorAll('audio')) if (other !== audio) other.pause(); };
      row.append(text, audio); $('toneResults').append(row);
    }
    player('比較元の分離音', base+'/audio');
    data.result.candidates.forEach((c, index) => player('候補'+(index+1)+' · 指標 '+c.loss.toFixed(4), base+'/audio?candidate='+encodeURIComponent(c.id)));
    const download = document.createElement('a'); download.className = 'secondary'; download.textContent = '音色設定・試聴・MIDIのZIPを取得 ↓'; download.href = base+'/download'; download.download = 'stemline-tones.zip'; $('toneResults').append(download);
    if (state.dirty) { const warning = document.createElement('p'); warning.className = 'hint'; warning.textContent = '未保存の音符編集があります。候補は探索開始時の音符に対応します。'; $('toneResults').append(warning); }
  }
  async function poll(job, id, token) {
    try {
      const data = await api('/jobs/'+job+'/tones/'+id);
      if (!validJob(job, token)) return;
      render(data, job);
      if (data.status === 'running') timer = setTimeout(() => poll(job, id, token), 1200);
      else if (data.status === 'done') {
        const history = await api('/jobs/'+job+'/tones');
        if (validJob(job, token)) demoChoices(history);
      }
    } catch (error) { if (validJob(job, token)) { $('toneStatus').textContent = error.message+'。履歴を更新すると再確認できます。'; $('toneCancel').hidden = true; } }
  }
  async function loadEditor() {
    stopPolling(); const token = ++generation, job = state.job.id; current = null;
    for (const audio of $('tonePanel').querySelectorAll('audio')) audio.pause();
    clearTimeout(demoTimer); ++demoGeneration; demoCurrent = null;
    $('toneDemoResults').replaceChildren(); $('toneDemoHistory').replaceChildren(); $('toneDemoLayers').replaceChildren();
    $('toneDemoCancel').hidden = true; $('toneDemoStatus').textContent = '';
    for (const audio of $('toneResults').querySelectorAll('audio')) audio.pause();
    $('toneResults').replaceChildren(); $('toneHistory').replaceChildren(); $('toneRun').disabled = true; $('toneCancel').hidden = true;
    $('toneSetup').textContent = '音色エンジンの状態を確認しています…';
    $('tonePart').replaceChildren();
    const parts = [...new Set(state.notes.map(n => n.instrument))].filter(n => ['acoustic_guitar','clean_electric_guitar','distorted_electric_guitar','acoustic_bass','electric_bass','synth_lead','synth_pad','synth_strings','drums'].includes(n));
    for (const part of parts) { const option = document.createElement('option'); option.value = part; option.textContent = label(part); $('tonePart').append(option); }
    $('toneSource').replaceChildren();
    for (const name of state.job.result.stems || []) if (sourceNames[name]) { const option = document.createElement('option'); option.value = name; option.textContent = sourceNames[name]; $('toneSource').append(option); }
    $('toneEnd').value = Math.min(state.job.duration, 4); $('toneStart').value = 0;
    $('toneDemoStart').value = 0; $('toneDemoEnd').value = Math.min(state.job.duration, 30);
    $('toneDemoVocals').checked = (state.job.result.stems || []).includes('vocals');
    try {
      const [capabilities, history, demos] = await Promise.all([api('/tones/capabilities'), api('/jobs/'+job+'/tones'), api('/jobs/'+job+'/tone-demos')]);
      if (!validJob(job, token)) return;
      config = capabilities; $('toneSetup').textContent = capabilities.message; $('tonePart').onchange();
      demoChoices(history);
      for (const demo of demos) {
        const button = document.createElement('button'); button.className = 'text-button';
        button.textContent = 'デモ '+demo.request.start+'〜'+demo.request.end+'秒 · '+demo.status;
        button.onclick = () => { clearTimeout(demoTimer); pollDemo(job, demo.id, ++demoGeneration); };
        $('toneDemoHistory').append(button);
      }
      if (demos.length) pollDemo(job, demos[0].id, demoGeneration);
      for (const run of history) {
        const button = document.createElement('button'); button.className = 'text-button'; button.textContent = run.profile_name+' · '+run.request.start+'〜'+run.request.end+'秒 · '+run.status;
        button.onclick = () => { stopPolling(); poll(job, run.id, ++generation); }; $('toneHistory').append(button);
      }
      if (history.length) await poll(job, history[0].id, token); else render(null, job);
    } catch (error) { if (validJob(job, token)) $('toneSetup').textContent = error.message; }
  }
  $('toneRun').onclick = async () => {
    const job = state.job.id; $('toneRun').disabled = true;
    try {
      const body = {instrument: $('tonePart').value, source: $('toneSource').value, profile_id: $('toneProfile').value, start: Number($('toneStart').value), end: Number($('toneEnd').value), trials: Number($('toneTrials').value)};
      if (!Number.isFinite(body.start) || !Number.isFinite(body.end) || body.start < 0 || body.end > state.job.duration || body.end-body.start < .25 || body.end-body.start > 12) throw Error('音声内の0.25〜12秒の区間を指定してください');
      await save(); if (state.job?.id !== job) return;
      stopPolling(); const token = ++generation;
      const data = await api('/jobs/'+job+'/tones', json('POST', body));
      if (validJob(job, token)) await poll(job, data.id, token);
    } catch (error) { if (state.job?.id === job) { $('toneStatus').textContent = error.message; choices(); } }
  };
  $('toneCancel').onclick = async () => {
    if (!current) return; const job = state.job.id, id = current.id, token = generation;
    try { await api('/jobs/'+job+'/tones/'+id+'/cancel', {method: 'POST'}); if (validJob(job, token)) { stopPolling(); await poll(job, id, token); } }
    catch (error) { toast(error.message); }
  };
  $('toneRefresh').onclick = loadEditor;
  function updateDemoButton() {
    $('toneDemoRun').disabled = !config.ready || ![...$('toneDemoLayers').querySelectorAll('select')].some(select => select.value) || demoCurrent?.status === 'running' || current?.status === 'running';
  }
  function demoChoices(history) {
    const previous = new Map([...$('toneDemoLayers').querySelectorAll('select')].map(select => [select.dataset.instrument, select.value]));
    $('toneDemoLayers').replaceChildren();
    const parts = [...new Set(state.notes.map(n => n.instrument))];
    for (const part of parts) {
      const runs = history.filter(run => run.status === 'done' && run.request.instrument === part);
      if (!runs.length) continue;
      const row = document.createElement('label'); row.append(document.createTextNode(label(part)));
      const select = document.createElement('select'); select.dataset.instrument = part; select.setAttribute('aria-label', label(part)+'のデモ音色');
      const off = document.createElement('option'); off.value = ''; off.textContent = 'このパートを含めない'; select.append(off);
      for (const run of runs) for (const [i, candidate] of run.result.candidates.entries()) {
        const option = document.createElement('option'); option.value = run.id+'/'+candidate.id;
        option.textContent = run.profile_name+' · 候補'+(i+1)+' · '+run.request.start+'〜'+run.request.end+'秒'; select.append(option);
      }
      const selected = previous.get(part);
      select.value = selected !== undefined && [...select.options].some(o => o.value === selected) ? selected : select.options[1].value;
      select.onchange = updateDemoButton; row.append(select); $('toneDemoLayers').append(row);
    }
    if (!$('toneDemoLayers').children.length) $('toneDemoLayers').textContent = '先に対象パートの音色探索を完了してください。';
    updateDemoButton();
  }
  function validDemo(job, token) { return state.job?.id === job && token === demoGeneration; }
  async function pollDemo(job, id, token) {
    try {
      const data = await api('/jobs/'+job+'/tone-demos/'+id);
      if (!validDemo(job, token)) return;
      demoCurrent = data; choices(); $('toneDemoCancel').hidden = data.status !== 'running';
      const names = {running: 'デモを作成しています', done: 'デモが完成しました', failed: 'デモを作成できませんでした', cancelled: 'デモを中止しました', interrupted: 'デモが中断しました'};
      $('toneDemoStatus').textContent = (names[data.status] || data.status)+(data.completed_layers ? ' · '+data.completed_layers+'/'+data.total_layers+'パート' : '')+(data.error ? '\n'+data.error : '')+(data.stale ? '\n音符が作成時から変更されています。再作成してください。' : '');
      if (data.status === 'running') { demoTimer = setTimeout(() => pollDemo(job, id, token), 1200); return; }
      $('toneDemoResults').replaceChildren();
      if (data.status !== 'done') return;
      const base = '/api/jobs/'+job+'/tone-demos/'+id;
      for (const [kind, title] of [['mix','完成デモ'],['instrumental','VST伴奏のみ'],['reference','比較元の分離音ミックス']]) {
        const row = document.createElement('div'); row.className = 'audio-row';
        const text = document.createElement('span'); text.textContent = title;
        const audio = document.createElement('audio'); audio.controls = true; audio.preload = 'none'; audio.src = base+'/audio?kind='+kind; audio.setAttribute('aria-label', title);
        audio.onplay = () => { stopMidi(); window.Studio?.stopCompare(); for (const other of $('tonePanel').querySelectorAll('audio')) if (other !== audio) other.pause(); };
        row.append(text, audio); $('toneDemoResults').append(row);
      }
      const info = document.createElement('p'); info.className = 'hint'; info.textContent = data.result.processing+' 採譜・分離・奏法の違いは残ります。'; $('toneDemoResults').append(info);
      const link = document.createElement('a'); link.className = 'secondary'; link.href = base+'/download'; link.textContent = 'デモWAVをダウンロード ↓'; $('toneDemoResults').append(link);
    } catch (error) { if (validDemo(job, token)) { $('toneDemoStatus').textContent = error.message+'。履歴を更新すると再確認できます。'; } }
  }
  $('toneDemoRun').onclick = async () => {
    const job = state.job.id; $('toneDemoRun').disabled = true;
    try {
      const layers = [...$('toneDemoLayers').querySelectorAll('select')].filter(s => s.value).map(s => { const [run_id,candidate] = s.value.split('/'); return {run_id,candidate}; });
      const body = {start: Number($('toneDemoStart').value), end: Number($('toneDemoEnd').value), layers, strength: Number($('toneDemoStrength').value), stereo: $('toneDemoStereo').checked, include_vocals: $('toneDemoVocals').checked, vocal_gain_db: Number($('toneDemoVoiceGain').value)};
      if (!Number.isFinite(body.start) || !Number.isFinite(body.end) || body.start < 0 || body.end > state.job.duration || body.end-body.start < .25 || body.end-body.start > 30) throw Error('音声内の0.25〜30秒を指定してください');
      await save(); if (state.job?.id !== job) return;
      clearTimeout(demoTimer); const token = ++demoGeneration;
      const data = await api('/jobs/'+job+'/tone-demos', json('POST', body));
      if (validDemo(job, token)) { $('toneDemoResults').replaceChildren(); await pollDemo(job, data.id, token); }
    } catch (error) { if (state.job?.id === job) { $('toneDemoStatus').textContent = error.message; updateDemoButton(); } }
  };
  $('toneDemoCancel').onclick = async () => {
    if (!demoCurrent) return; const job = state.job.id, token = demoGeneration;
    try { await api('/jobs/'+job+'/tone-demos/'+demoCurrent.id+'/cancel', {method:'POST'}); if (validDemo(job, token)) { clearTimeout(demoTimer); await pollDemo(job, demoCurrent.id, token); } }
    catch (error) { toast(error.message); }
  };
  return {loadEditor, stop};
})();
