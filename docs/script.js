(() => {
  'use strict';

  const tabs = [...document.querySelectorAll('[data-tab]')];
  const panels = [...document.querySelectorAll('[role="tabpanel"]')];

  function selectResult(name, focus = false) {
    const active = tabs.find(tab => tab.dataset.tab === name);
    if (!active) return;
    tabs.forEach(tab => {
      const selected = tab === active;
      tab.setAttribute('aria-selected', String(selected));
      tab.tabIndex = selected ? 0 : -1;
    });
    panels.forEach(panel => { panel.hidden = panel.id !== active.getAttribute('aria-controls'); });
    if (focus) active.focus();
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => selectResult(tab.dataset.tab));
    tab.addEventListener('keydown', event => {
      const keys = ['ArrowLeft', 'ArrowRight', 'Home', 'End'];
      if (!keys.includes(event.key)) return;
      event.preventDefault();
      let next = index;
      if (event.key === 'ArrowLeft') next = (index + tabs.length - 1) % tabs.length;
      if (event.key === 'ArrowRight') next = (index + 1) % tabs.length;
      if (event.key === 'Home') next = 0;
      if (event.key === 'End') next = tabs.length - 1;
      selectResult(tabs[next].dataset.tab, true);
    });
  });

  document.querySelectorAll('[data-show-result]').forEach(link => {
    link.addEventListener('click', () => selectResult(link.dataset.showResult));
  });

  const dialog = document.getElementById('figure-dialog');
  const dialogImage = document.getElementById('dialog-image');
  const titles = { single: 'Single-object reflections', multi: 'Multi-object reflections', real: 'Real-world reflections · MSD' };
  let opener = null;

  document.querySelectorAll('[data-enlarge]').forEach(button => {
    button.addEventListener('click', () => {
      const name = button.dataset.enlarge;
      const panel = document.getElementById(`panel-${name}`);
      const image = panel.querySelector('img');
      document.getElementById('dialog-title').textContent = titles[name];
      dialogImage.src = image.src;
      dialogImage.alt = image.alt;
      document.getElementById('dialog-caption').textContent = panel.querySelector('figcaption').textContent;
      opener = button;
      dialog.showModal();
      document.body.style.overflow = 'hidden';
    });
  });

  document.getElementById('close-dialog').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => {
    const rect = dialog.getBoundingClientRect();
    if (event.target === dialog && (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom)) dialog.close();
  });
  dialog.addEventListener('close', () => {
    document.body.style.overflow = '';
    opener?.focus();
  });

  const copyButton = document.getElementById('copy-citation');
  const copyLabel = copyButton.querySelector('span');
  const copyStatus = document.getElementById('copy-status');
  let resetCopy;
  copyButton.addEventListener('click', async () => {
    const citation = document.getElementById('bibtex').textContent.trim() + '\n';
    let copied = false;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(citation);
        copied = true;
      }
    } catch { /* Use the local-file fallback below. */ }
    if (!copied) {
      const textarea = document.createElement('textarea');
      textarea.value = citation;
      textarea.style.cssText = 'position:fixed;left:-9999px;top:0';
      document.body.appendChild(textarea);
      textarea.select();
      try { copied = document.execCommand('copy'); } catch { copied = false; }
      textarea.remove();
      copyButton.focus();
    }
    copyLabel.textContent = copied ? 'Copied!' : 'Copy citation';
    copyStatus.textContent = copied ? 'BibTeX copied to clipboard.' : 'Please select the citation text to copy it, or download the .bib file.';
    clearTimeout(resetCopy);
    resetCopy = setTimeout(() => { copyLabel.textContent = 'Copy citation'; }, 2500);
  });
})();
