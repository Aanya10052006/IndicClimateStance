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

document.querySelector('#try form').addEventListener('submit', event => event.preventDefault());
showValidationResults();
