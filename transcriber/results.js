function showResult(data) {
  const field = id => document.getElementById(id);
  const dialog = field('past'), mode = field('pastMode'), download = field('pastTxt');
  const status = field('resultStatus'), preview = field('pastText');
  field('pastTitle').textContent = data.title;
  field('pastJson').hidden = !data.json;
  if (data.json) field('pastJson').href = data.json;
  mode.value = data.version && data.segments.length ? 'lecture' : 'original';
  mode.disabled = !data.segments.length;
  let url, content;
  const release = () => { if (url) URL.revokeObjectURL(url); };
  const warn = event => {
    if (!editor.hidden && dirty) { event.preventDefault(); event.returnValue = ''; }
  };
  window.addEventListener('beforeunload', warn);
  dialog.onclose = () => { release(); window.removeEventListener('beforeunload',warn); };

  function timestamp(seconds) {
    return [seconds / 3600, seconds / 60 % 60, seconds % 60]
      .map(n => String(Math.floor(n)).padStart(2,'0')).join(':');
  }
  function format() {
    if (mode.value === 'original') return data.text;
    const lines = [];
    let previous;
    for (const [i,row] of data.segments.entries()) {
      const text = (data.changes.phrases[i] ?? row.text).trim().replace(/\s+/g,' ');
      if (!text) continue;
      const speaker = Object.hasOwn(data.changes.names,row.speaker) ? data.changes.names[row.speaker] : row.speaker;
      const prefix = speaker ? speaker + ': ' : '';
      if (mode.value === 'plain') lines.push(text);
      else if (mode.value === 'timed') lines.push('[' + timestamp(row.start) + '] ' + prefix + text);
      else if (previous === speaker) lines[lines.length-1] += ' ' + text;
      else lines.push(prefix + text);
      previous = speaker;
    }
    return lines.join(mode.value === 'plain' ? ' ' : mode.value === 'timed' ? '\n' : '\n\n');
  }
  function render() {
    release();
    const timed = data.segments.every(row => row.end != null) &&
      data.segments.some((row,i) => (data.changes.phrases[i] ?? row.text).trim());
    for (const link of field('exports').querySelectorAll('[data-timed]')) link.hidden = !timed;
    status.textContent = '';
    content = format();
    preview.textContent = content || 'Пока нет распознанных фраз.';
    preview.scrollTop = 0;
    field('copyText').disabled = !content;
    if (mode.value === 'original') {
      download.href = data.txt;
      download.removeAttribute('download');
    } else {
      url = URL.createObjectURL(new Blob([content + '\n'], {type:'text/plain;charset=utf-8'}));
      download.href = url;
      download.download = data.title + '_' + mode.value + '.txt';
    }
  }
  mode.onchange = render;
  const editor = field('editor'), rows = field('editRows');
  field('exports').open = false;
  for (const link of field('exports').querySelectorAll('a'))
    link.href = 'export/' + data.id + '.' + link.dataset.extension;
  let draft, page, dirty, saving;
  const count = 20;
  function editing(on) {
    editor.hidden = !on;
    field('exports').hidden = on || !data.segments.length;
    preview.hidden = field('viewTools').hidden = on;
    status.textContent = '';
  }
  editing(false);
  const mayLeave = () => !saving && (editor.hidden || !dirty || confirm('Закрыть без сохранения правок?'));
  dialog.oncancel = event => { if (!mayLeave()) event.preventDefault(); };
  field('closePast').onclick = () => { if (mayLeave()) dialog.close(); };
  function input(title, type, group, key, original) {
    const label = document.createElement('label');
    label.textContent = title;
    const control = document.createElement(type);
    control.maxLength = type === 'textarea' ? 50000 : 100;
    control.value = Object.hasOwn(group,key) ? group[key] : original;
    control.oninput = () => {
      dirty = true;
      const value = type === 'textarea' ? control.value : control.value.trim();
      if (value === original || (!value && type === 'input')) delete group[key];
      else group[key] = value;
    };
    label.append(control);
    rows.append(label);
  }
  function renderPage() {
    rows.replaceChildren();
    const start = page * count;
    const group = data.segments.slice(start, start + count);
    for (const speaker of new Set(group.map(row => row.speaker).filter(Boolean)))
      input('Имя · ' + speaker, 'input', draft.names, speaker, speaker);
    group.forEach((row,i) => input(timestamp(row.start)+' · '+row.speaker,
      'textarea', draft.phrases, start+i, row.text));
    rows.scrollTop = 0;
    field('rowPage').textContent = (start+1)+'–'+(start+group.length)+' из '+data.segments.length;
    field('prevRows').disabled = page === 0;
    field('nextRows').disabled = start + count >= data.segments.length;
  }
  field('editText').hidden = !data.segments.length;
  field('editText').onclick = () => {
    draft = {names:Object.assign(Object.create(null),data.changes.names), phrases:{...data.changes.phrases}};
    page = 0;
    dirty = false;
    editing(true);
    renderPage();
  };
  field('prevRows').onclick = () => { page--; renderPage(); };
  field('nextRows').onclick = () => { page++; renderPage(); };
  field('discardEdits').onclick = () => { if (mayLeave()) editing(false); };
  field('saveEdits').onclick = async () => {
    saving = true;
    editor.inert = true;
    try {
      const response = await fetch('edit/'+data.id, {method:'POST',
        body: JSON.stringify({changes:draft, version:data.version, fingerprint:data.fingerprint})});
      if (response.status === 409) {
        status.textContent = 'Запись изменилась. Скопируйте свои правки и откройте запись заново.';
        return;
      }
      if (!response.ok) throw Error();
      data.version = (await response.json()).version;
      data.changes = draft;
      editing(false);
      if (mode.value === 'original') mode.value = 'lecture';
      render();
      status.textContent = 'Правки сохранены в истории.';
    } catch { status.textContent = 'Не удалось сохранить правки. Попробуйте ещё раз.'; }
    finally { saving = false; editor.inert = false; }
  };
  field('copyText').onclick = async () => {
    try {
      await navigator.clipboard.writeText(content);
      status.textContent = 'Текст скопирован.';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(preview);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = 'Текст выделен. Нажмите Ctrl+C или ⌘C.';
    }
  };
  render();
  dialog.showModal();
}
