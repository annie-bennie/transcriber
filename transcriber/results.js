function showResult(data) {
  const field = id => document.getElementById(id);
  const dialog = field('past'), mode = field('pastMode'), download = field('pastTxt');
  const status = field('resultStatus'), preview = field('pastText');
  field('pastTitle').textContent = data.title;
  field('pastJson').hidden = !data.json;
  if (data.json) field('pastJson').href = data.json;
  mode.value = 'original';
  mode.disabled = !data.segments.length;
  let url, content;
  const release = () => { if (url) URL.revokeObjectURL(url); };
  dialog.onclose = release;

  function timestamp(seconds) {
    return [seconds / 3600, seconds / 60 % 60, seconds % 60]
      .map(n => String(Math.floor(n)).padStart(2,'0')).join(':');
  }
  function format() {
    if (mode.value === 'original') return data.text;
    const lines = [];
    let previous;
    for (const row of data.segments) {
      const text = row.text.trim().replace(/\s+/g,' ');
      if (!text) continue;
      const prefix = row.speaker ? row.speaker + ': ' : '';
      if (mode.value === 'plain') lines.push(text);
      else if (mode.value === 'timed') lines.push('[' + timestamp(row.start) + '] ' + prefix + text);
      else if (previous === row.speaker) lines[lines.length-1] += ' ' + text;
      else lines.push(prefix + text);
      previous = row.speaker;
    }
    return lines.join(mode.value === 'plain' ? ' ' : mode.value === 'timed' ? '\n' : '\n\n');
  }
  function render() {
    release();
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
