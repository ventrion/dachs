{
const replay = {
  '': ['The run has stopped, and nothing was deleted.', 'It is a file now: <code>approval.json</code>.', 'It waits for your decision.'],
  yes: ['The program starts again and reads <code>approval.json</code>.', 'The tool runs, once: <code>deleted /var/log/app.log (not really)</code>', 'The model gets the result and answers.'],
  no: ['The program starts again and reads <code>approval.json</code>.', 'The tool does not run.', 'The model is told: <code>The user says: No, we still need them for the audit.</code>'],
};
const steps = document.getElementById('steps'), buttons = document.querySelectorAll('[data-d]');
const show = d => {
  steps.innerHTML = replay[d].map(s => `<li>${s}</li>`).join('');
  for (const b of buttons) b.setAttribute('aria-pressed', b.dataset.d === d);
};
for (const b of buttons) b.addEventListener('click', () => show(b.dataset.d));
show('');

for (const b of document.querySelectorAll('[data-copy]')) b.addEventListener('click', async () => {
  const code = document.getElementById(b.dataset.copy);
  try {
    await navigator.clipboard.writeText(code.textContent);
    b.textContent = 'Copied';
  } catch {
    getSelection().selectAllChildren(code);
    b.textContent = 'Selected';
  }
  setTimeout(() => b.textContent = 'Copy', 1600);
});

// Colours for Go: comments, texts, keywords.
const go = /(\/\/.*)|("(?:[^"\\]|\\.)*"|`[^`]*`)|\b(type|struct|string|if|for|range|return|func)\b/g;
for (const c of document.querySelectorAll('.code code')) {
  c.innerHTML = c.innerHTML.replace(go, (m, a, b) => `<span class="${a ? 'c' : b ? 's' : 'k'}">${m}</span>`);
}
}
