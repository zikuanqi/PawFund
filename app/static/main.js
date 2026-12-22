/* PawFund interactions — progressive, dependency-free, all data stays on this origin. */
(() => {
  const csrf = document.querySelector('meta[name="csrf-token"]')?.getAttribute('content') || '';
  const toastEl = document.getElementById('toast');
  let toastTimer;

  function toast(message, ms = 3200) {
    if (!toastEl) return;
    toastEl.textContent = message;
    toastEl.classList.add('is-visible');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove('is-visible'), ms);
  }

  async function copyText(text) {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch (_) { /* fall through to execCommand */ }
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.left = '-9999px';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      ta.remove();
      return ok;
    } catch (_) {
      return false;
    }
  }

  async function recordShare() {
    if (!csrf) return null;
    try {
      const r = await fetch('/api/event', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': csrf },
        body: JSON.stringify({ kind: 'share' }),
      });
      if (!r.ok) return null;
      return await r.json();
    } catch (_) { return null; }
  }

  // Flash messages: dismissable and self-clearing so toasts don't pile up.
  document.querySelectorAll('.flash-close').forEach((btn) => {
    btn.addEventListener('click', () => btn.closest('.flash')?.remove());
  });
  document.querySelectorAll('.flash').forEach((el) => {
    setTimeout(() => el.remove(), 9000);
  });

  // Friendly file-picker label.
  document.querySelectorAll('[data-file-input]').forEach((input) => {
    input.addEventListener('change', () => {
      const label = input.closest('.upload-drop')?.querySelector('[data-file-label]');
      if (!label) return;
      if (input.files && input.files[0]) {
        const f = input.files[0];
        label.textContent = f.name.length > 34 ? f.name.slice(0, 31) + '…' : f.name;
      } else {
        label.textContent = 'Drop a photo here, or click to choose';
      }
    });
  });

  // Share buttons used on Pawtrait + receipt-adjacent pages.
  document.querySelectorAll('[data-share-btn]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const shareData = {
        title: document.title,
        text: 'I just made a Pawtrait for a rescue pet — come see it and help turn a cute moment into a meal.',
        url: window.location.href,
      };
      let shared = false;
      if (navigator.share) {
        try { await navigator.share(shareData); shared = true; } catch (_) { shared = false; }
      }
      if (!shared) {
        const ok = await copyText(shareData.url);
        toast(ok ? 'Link copied — thank you for sharing!' : 'Sharing is unavailable here. You can copy the address bar.');
      }
      const res = await recordShare();
      if (res && res.points > 0) {
        toast(`Shared! +${res.points} Paws added${res.total ? ' · ' + res.total + ' total' : ''}.`);
      } else if (shared) {
        toast('Shared — thank you!');
      }
    });
  });

  document.querySelectorAll('[data-copy-url]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const ok = await copyText(window.location.href);
      toast(ok ? 'Link copied to clipboard.' : 'Copy is unavailable here — copy the address bar.');
    });
  });

  document.querySelectorAll('[data-copy-text]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const ok = await copyText(btn.getAttribute('data-copy-text') || '');
      toast(ok ? 'Pack code copied.' : 'Copy is unavailable here.');
    });
  });

  // Giving amounts: all values come from the server-rendered buttons; update
  // only the hidden field and the transparent preview.
  document.querySelectorAll('[data-donate-form]').forEach((form) => {
    const hidden = form.querySelector('[data-donate-amount]');
    const label = form.querySelector('[data-donate-label]');
    const preview = form.querySelector('[data-impact-preview]');
    const chips = Array.from(form.querySelectorAll('.amount-chip'));
    const cap = Number(form.getAttribute('data-sponsor-cap') || 0);
    const remaining = Number(form.getAttribute('data-sponsor-remaining') || 0);
    if (!hidden || !chips.length) return;
    chips.forEach((chip) => {
      chip.addEventListener('click', () => {
        const amount = Number(chip.getAttribute('data-amount'));
        chips.forEach((c) => c.classList.toggle('is-selected', c === chip));
        hidden.value = String(amount);
        if (label) label.textContent = String(amount);
        if (preview) {
          const match = Math.max(0, Math.min(amount, cap, remaining));
          const meals = Math.round((amount + match) / 3.5);
          preview.replaceChildren();
          const icon = document.createElement('span');
          icon.className = 'impact-icon';
          icon.setAttribute('aria-hidden', 'true');
          icon.textContent = '🍲';
          const text = document.createElement('span');
          const strong = document.createElement('strong');
          strong.textContent = `≈ ${meals} meals`;
          text.appendChild(strong);
          text.appendChild(document.createTextNode(match > 0
            ? ` mapped to this rescue cause — sponsor adds RM${match} match.`
            : ' mapped to this rescue cause.'));
          preview.appendChild(icon);
          preview.appendChild(text);
        }
      });
    });
    // Set the initial visual state to match the server-selected value.
    const initial = String(hidden.value);
    chips.forEach((c) => c.classList.toggle('is-selected', c.getAttribute('data-amount') === initial));
  });

  // Smart Pool slider: pure-Python allocation endpoint, client renders the chart.
  const range = document.querySelector('[data-allocator-range]');
  if (range) {
    const budgetLabel = document.getElementById('budget-value');
    let timer;
    let seq = 0;
    const update = async () => {
      const budget = Number(range.value);
      if (budgetLabel) budgetLabel.textContent = String(budget);
      const mySeq = ++seq;
      try {
        const r = await fetch('/api/allocate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': csrf },
          body: JSON.stringify({ budget }),
        });
        if (!r.ok) return;
        const data = await r.json();
        if (mySeq !== seq) return;
        for (const row of data.rows) {
          const card = document.querySelector(`[data-campaign-id="${CSS.escape(row.id)}"]`);
          if (!card) continue;
          const smartBar = card.querySelector('[data-smart-bar]');
          const equalBar = card.querySelector('[data-equal-bar]');
          const smartAmount = card.querySelector('[data-smart-amount]');
          const equalAmount = card.querySelector('[data-equal-amount]');
          const funded = card.querySelector('[data-funded]');
          if (smartBar) smartBar.style.width = `${Math.min(100, row.funded_fraction * 100).toFixed(1)}%`;
          if (smartAmount) smartAmount.textContent = `RM${Math.round(row.allocated_rm)}`;
          if (equalAmount) equalAmount.textContent = `RM${Math.round(row.equal_rm)}`;
          if (equalBar) equalBar.style.width = `${Math.min(100, (row.equal_rm / row.need_rm) * 100).toFixed(1)}%`;
          if (funded) funded.textContent = `${Math.round(row.funded_fraction * 100)}%`;
        }
        const us = document.getElementById('util-smart');
        const ue = document.getElementById('util-equal');
        const ul = document.getElementById('util-lift');
        if (us) us.textContent = Number(data.utility_smart).toFixed(2);
        if (ue) ue.textContent = Number(data.utility_equal).toFixed(2);
        if (ul) ul.textContent = `+${Number(data.utility_lift_pct).toFixed(1)}%`;
      } catch (_) { /* slider stays at last good chart */ }
    };
    range.addEventListener('input', () => {
      if (budgetLabel) budgetLabel.textContent = String(range.value);
      clearTimeout(timer);
      timer = setTimeout(update, 170);
    });
  }
})();
