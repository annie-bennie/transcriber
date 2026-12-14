// The server supplies only validated, non-sensitive form defaults.
(() => {
  const {mode, keys, values} = window.transcriberDefaults;
  const field = key => document.getElementById(key);
  const status = field('savedDefaults');
  for (const [key, value] of Object.entries(values)) {
    const input = field(key);
    if (input.type === 'checkbox') input.checked = value;
    else input.value = value;
  }
  field('form').addEventListener('change', () => { status.textContent = ''; });
  field('saveDefaults').onclick = async () => {
    const data = {};
    for (const key of keys) {
      const input = field(key);
      if (!input.reportValidity()) return;
      data[key] = input.type === 'checkbox' ? input.checked : input.value;
    }
    try {
      const response = await fetch('preferences/' + mode, {
        method:'POST', body:JSON.stringify(data)
      });
      if (!response.ok) throw Error();
      status.textContent = 'Настройки сохранены для следующих запусков.';
    } catch {
      status.textContent = 'Не удалось сохранить настройки. Проверьте язык и доступ к папке результатов.';
    }
  };
})();
