const tableBody = document.querySelector('#model-rows');
const status = document.querySelector('#comparison-status');
const accuracy = new Intl.NumberFormat('en', {
  style: 'percent', minimumFractionDigits: 2, maximumFractionDigits: 2,
});

async function showValidationResults() {
  try {
    const response = await fetch('./assets/results.json');
    if (!response.ok) throw new Error('Results request failed');
    const { validation } = await response.json();
    const highest = Math.max(...validation.map(result => Number(result.Macro_F1)));
    for (const result of validation) {
      const row = tableBody.insertRow();
      const isBest = Number(result.Macro_F1) === highest;
      row.classList.toggle('best', isBest);
      const name = document.createElement('th');
      name.scope = 'row';
      name.textContent = result.Model;
      row.append(name);
      if (isBest) {
        const note = document.createElement('span');
        note.className = 'best-note';
        note.textContent = 'Highest macro F1';
        name.append(note);
      }
      const values = [
        ['Accuracy', accuracy.format(Number(result.Accuracy))],
        ['Macro_F1', Number(result.Macro_F1).toFixed(4)],
        ['Weighted_F1', Number(result.Weighted_F1).toFixed(4)],
      ];
      for (const [key, display] of values) {
        const cell = row.insertCell();
        cell.textContent = display;
        cell.title = result[key];
      }
    }
  } catch {
    status.textContent = 'Validation results could not load. Refresh the page or use the local preview server.';
  }
}

wirePrediction();
showValidationResults();

function wirePrediction() {
  const form = document.querySelector('#try form');
  const statement = document.querySelector('#statement');
  const button = form.querySelector('button');
  const message = document.querySelector('#prediction-status');
  const labels = new Map([['AGAINST', 'Against'], ['FAVOR', 'Favour'], ['NONE', 'None']]);
  let endpoint;
  const configured = window.INDIC_STANCE_API_BASE?.trim();
  if (configured) {
    try {
      const base = new URL(configured);
      if (base.protocol === 'https:' || (
        base.protocol === 'http:' && ['localhost', '127.0.0.1'].includes(base.hostname)
      )) endpoint = new URL('predict', base.href.replace(/\/?$/, '/'));
    } catch {
      message.textContent = 'Prediction configuration is invalid.';
    }
  }
  button.disabled = !endpoint;
  if (endpoint) message.textContent = 'Enter a statement for the configured prediction model.';
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (!endpoint || button.disabled) return;
    const text = statement.value.trim();
    if (!text) {
      message.textContent = 'Enter a nonblank statement.';
      return;
    }
    button.disabled = true;
    message.textContent = 'Analyzing statement…';
    try {
      const response = await fetch(endpoint, {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text}), signal: AbortSignal.timeout(15000),
      });
      if (!response.ok) throw new Error('Prediction request failed');
      const result = await response.json();
      if (!labels.has(result.label) || !Number.isFinite(result.score) || result.score < 0
          || result.score > 1 || typeof result.model !== 'string' || !result.model.trim()) {
        throw new Error('Invalid prediction response');
      }
      const model = result.model === 'indicclimatestance-v2-distilbert-onnx-fallback'
        ? 'DistilBERT fallback · tends to overpredict Favour' : result.model;
      message.textContent = `${labels.get(result.label)} · Model score ${accuracy.format(result.score)} · ${model}`;
    } catch {
      message.textContent = 'Prediction unavailable. Check the connection and try again.';
    } finally {
      button.disabled = false;
    }
  });
}
