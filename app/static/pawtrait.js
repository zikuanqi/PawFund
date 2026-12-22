/* PawFund Pawtrait renderer — all drawing happens client-side on a 2D canvas. */
(() => {
  const BASE_W = 1080;
  const BASE_H = 1350;
  const STYLES = ['sunbeam', 'mint', 'lilac', 'ink'];
  const PALETTES = {
    sunbeam: {
      bg1: '#F9D976', bg2: '#F39A75', ink: '#173F35', sub: 'rgba(23,63,53,.78)',
      chipBg: 'rgba(255,249,238,.85)', chipText: '#173F35', badgeBg: '#173F35',
      badgeInk: '#FFE39A', accent: '#173F35', border: 'rgba(255,249,235,.55)', mat: '#FFF7E8',
    },
    mint: {
      bg1: '#CAE9D5', bg2: '#6DBB9E', ink: '#103C33', sub: 'rgba(16,60,51,.78)',
      chipBg: 'rgba(255,250,238,.86)', chipText: '#103C33', badgeBg: '#FFF8E8',
      badgeInk: '#173F35', accent: '#0E463A', border: 'rgba(255,250,238,.55)', mat: '#FFF9EC',
    },
    lilac: {
      bg1: '#E6D8FF', bg2: '#B596F5', ink: '#2D2055', sub: 'rgba(45,32,85,.76)',
      chipBg: 'rgba(255,249,242,.85)', chipText: '#2D2055', badgeBg: '#2D2055',
      badgeInk: '#FFE29D', accent: '#2D2055', border: 'rgba(255,249,242,.58)', mat: '#FFF8F2',
    },
    ink: {
      bg1: '#1B473C', bg2: '#0B2521', ink: '#FFF7E6', sub: 'rgba(255,247,230,.74)',
      chipBg: 'rgba(255,248,233,.13)', chipText: '#FFF4DD', badgeBg: '#F4C95D',
      badgeInk: '#173F35', accent: '#F4C95D', border: 'rgba(244,201,93,.35)', mat: '#F9EBD3',
    },
  };
  let imgCache = null;
  let imageLoading = null;
  const state = { opts: null, style: 'sunbeam', image: null, previewCanvas: null };

  function roundRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  function drawStar(ctx, cx, cy, radius, color) {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.fillStyle = color;
    ctx.beginPath();
    for (let i = 0; i < 8; i++) {
      const r = i % 2 === 0 ? radius : radius * 0.32;
      const a = (Math.PI / 4) * i - Math.PI / 2;
      const x = Math.cos(a) * r;
      const y = Math.sin(a) * r;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawPaw(ctx, cx, cy, size, color, rotation = 0) {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(rotation);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.ellipse(0, size * 0.3, size * 0.52, size * 0.42, 0, 0, Math.PI * 2);
    ctx.fill();
    const toes = [[-0.62, -0.18, 0.2], [-0.25, -0.58, 0.22], [0.25, -0.58, 0.22], [0.62, -0.18, 0.2]];
    for (const [tx, ty, tr] of toes) {
      ctx.beginPath();
      ctx.ellipse(tx * size, ty * size, tr * size, tr * size * 1.06, 0, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  function wrapLines(ctx, text, maxWidth, maxLines = 2) {
    const words = String(text || '').split(/\s+/).filter(Boolean);
    const lines = [];
    let line = '';
    for (const word of words) {
      const next = line ? line + ' ' + word : word;
      if (ctx.measureText(next).width <= maxWidth || !line) {
        line = next;
      } else {
        lines.push(line);
        line = word;
      }
    }
    if (line) lines.push(line);
    return lines.slice(0, maxLines);
  }

  function drawCover(ctx, img, x, y, w, h) {
    const iw = img.naturalWidth || img.width;
    const ih = img.naturalHeight || img.height;
    const scale = Math.max(w / iw, h / ih);
    const sw = w / scale;
    const sh = h / scale;
    const sx = Math.max(0, (iw - sw) / 2);
    const sy = Math.max(0, (ih - sh) / 2);
    ctx.drawImage(img, sx, sy, sw, sh, x, y, w, h);
  }

  function drawCard(canvas, opts, styleKey, scale = 1) {
    const p = PALETTES[styleKey] || PALETTES.sunbeam;
    canvas.width = Math.round(BASE_W * scale);
    canvas.height = Math.round(BASE_H * scale);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, BASE_W, BASE_H);

    // Background wash + decorative shapes.
    const grad = ctx.createLinearGradient(0, 0, BASE_W, BASE_H);
    grad.addColorStop(0, p.bg1);
    grad.addColorStop(1, p.bg2);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, BASE_W, BASE_H);
    ctx.save();
    ctx.globalAlpha = 0.13;
    ctx.fillStyle = '#fffaf0';
    ctx.beginPath();
    ctx.arc(1010, 1260, 390, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = 0.09;
    ctx.strokeStyle = '#fffaf0';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(70, 40, 280, 0, Math.PI * 2);
    ctx.stroke();
    ctx.globalAlpha = 0.16;
    ctx.beginPath();
    ctx.arc(1000, 70, 170, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
    drawStar(ctx, 52, 742, 13, p.accent === '#F4C95D' ? 'rgba(244,201,93,.55)' : 'rgba(255,250,238,.5)');
    drawStar(ctx, 1035, 885, 10, p.accent === '#F4C95D' ? 'rgba(244,201,93,.55)' : 'rgba(255,250,238,.5)');
    drawPaw(ctx, 1002, 1236, 27, p.accent === '#F4C95D' ? 'rgba(244,201,93,.18)' : 'rgba(255,250,238,.16)', 0.35);

    // Border and header.
    roundRect(ctx, 27, 27, 1026, 1296, 50);
    ctx.strokeStyle = p.border;
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.fillStyle = p.ink;
    ctx.textBaseline = 'middle';
    ctx.font = '700 23px "DM Sans", Arial, sans-serif';
    if ('letterSpacing' in ctx) ctx.letterSpacing = '3px';
    ctx.fillText('PAWFUND  /  PAWTRAIT', 78, 86);
    ctx.textAlign = 'right';
    ctx.fillStyle = p.sub;
    ctx.font = '600 21px "DM Sans", Arial, sans-serif';
    if ('letterSpacing' in ctx) ctx.letterSpacing = '1.5px';
    ctx.fillText(String(opts.serial || 'PF-0000'), 1002, 86);
    ctx.textAlign = 'left';
    if ('letterSpacing' in ctx) ctx.letterSpacing = '0px';

    // Photo with a soft mat.
    const px = 72, py = 132, pw = 936, ph = 696;
    ctx.save();
    ctx.shadowColor = 'rgba(23,40,31,.24)';
    ctx.shadowBlur = 30;
    ctx.shadowOffsetY = 15;
    roundRect(ctx, px - 9, py - 9, pw + 18, ph + 18, 50);
    ctx.fillStyle = p.mat;
    ctx.fill();
    ctx.restore();
    ctx.save();
    roundRect(ctx, px, py, pw, ph, 42);
    ctx.clip();
    ctx.fillStyle = 'rgba(255,255,255,.56)';
    ctx.fillRect(px, py, pw, ph);
    if (state.image) {
      drawCover(ctx, state.image, px, py, pw, ph);
    } else {
      ctx.fillStyle = p.sub;
      ctx.font = '600 36px "DM Sans", Arial, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Your photo here', px + pw / 2, py + ph / 2);
      ctx.textAlign = 'left';
    }
    // A gentle warm wash at the bottom of the photo.
    const wash = ctx.createLinearGradient(0, py + ph - 170, 0, py + ph);
    wash.addColorStop(0, 'rgba(0,0,0,0)');
    wash.addColorStop(1, 'rgba(12,30,24,.25)');
    ctx.fillStyle = wash;
    ctx.fillRect(px, py + ph - 170, pw, 170);
    ctx.restore();

    // Appeal sticker overlapping the photo's bottom-right corner.
    const cx = 942, cy = 824, r = 79;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(0.08);
    ctx.beginPath();
    ctx.arc(0, 0, r, 0, Math.PI * 2);
    ctx.fillStyle = p.badgeBg;
    ctx.shadowColor = 'rgba(23,40,31,.22)';
    ctx.shadowBlur = 20;
    ctx.shadowOffsetY = 9;
    ctx.fill();
    ctx.shadowColor = 'transparent';
    ctx.shadowBlur = 0;
    ctx.shadowOffsetY = 0;
    ctx.beginPath();
    ctx.arc(0, 0, r - 10, 0, Math.PI * 2);
    ctx.strokeStyle = p.badgeInk;
    ctx.globalAlpha = 0.3;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = p.badgeInk;
    ctx.font = '700 15px "DM Sans", Arial, sans-serif';
    if ('letterSpacing' in ctx) ctx.letterSpacing = '1.4px';
    ctx.fillText('APPEAL', 0, -37);
    if ('letterSpacing' in ctx) ctx.letterSpacing = '0px';
    ctx.font = '600 70px "Fraunces", Georgia, serif';
    ctx.fillText(String(Math.round(Number(opts.appeal) || 0)), 0, 13);
    ctx.font = '700 14px "DM Sans", Arial, sans-serif';
    ctx.globalAlpha = 0.8;
    ctx.fillText('/ 100', 0, 49);
    ctx.restore();
    ctx.textAlign = 'left';

    // Copy block below the photo.
    ctx.fillStyle = p.sub;
    ctx.font = '700 22px "DM Sans", Arial, sans-serif';
    if ('letterSpacing' in ctx) ctx.letterSpacing = '3px';
    ctx.fillText(String(opts.archetype || 'The One and Only').toUpperCase(), 82, 892);
    if ('letterSpacing' in ctx) ctx.letterSpacing = '-1px';
    ctx.fillStyle = p.ink;
    let nameSize = 122;
    ctx.font = `600 ${nameSize}px "Fraunces", Georgia, serif`;
    while (ctx.measureText(String(opts.name || 'Your pet')).width > 800 && nameSize > 64) {
      nameSize -= 4;
      ctx.font = `600 ${nameSize}px "Fraunces", Georgia, serif`;
    }
    ctx.fillText(String(opts.name || 'Your pet'), 78, 993);
    if ('letterSpacing' in ctx) ctx.letterSpacing = '0px';
    ctx.fillStyle = p.sub;
    ctx.font = '500 31px "DM Sans", Arial, sans-serif';
    const tagline = String(opts.tagline || 'A little personality with a lot of heart.');
    const lines = wrapLines(ctx, tagline, 880, 2);
    lines.forEach((line, i) => ctx.fillText(line, 82, 1056 + i * 41));

    // Trait pills.
    ctx.font = '700 23px "DM Sans", Arial, sans-serif';
    let tx = 82;
    const ty = 1170;
    const traits = (Array.isArray(opts.traits) ? opts.traits : []).slice(0, 3);
    for (const trait of traits) {
      const text = String(trait);
      const w = ctx.measureText(text).width + 38;
      roundRect(ctx, tx, ty, w, 50, 25);
      ctx.fillStyle = p.chipBg;
      ctx.fill();
      ctx.fillStyle = p.chipText;
      ctx.textBaseline = 'middle';
      ctx.fillText(text, tx + 19, ty + 26);
      tx += w + 10;
    }

    // Footer.
    ctx.strokeStyle = p.border;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(82, 1257);
    ctx.lineTo(998, 1257);
    ctx.stroke();
    drawPaw(ctx, 100, 1295, 21, p.accent, -0.25);
    ctx.fillStyle = p.sub;
    ctx.font = '700 19px "DM Sans", Arial, sans-serif';
    ctx.textBaseline = 'middle';
    if ('letterSpacing' in ctx) ctx.letterSpacing = '1.4px';
    ctx.fillText('MADE WITH CARE', 126, 1295);
    ctx.textAlign = 'right';
    ctx.fillStyle = p.ink;
    ctx.font = '700 19px "DM Sans", Arial, sans-serif';
    ctx.fillText(opts.plus ? 'PAWTRAIT PLUS · 4K KEEPSAKE' : 'PAWFUND × PETFINDER.MY', 998, 1295);
    ctx.textAlign = 'left';
    if ('letterSpacing' in ctx) ctx.letterSpacing = '0px';
  }

  function loadImage(src) {
    if (imgCache && imgCache.src === src) return Promise.resolve(imgCache);
    if (imageLoading) return imageLoading;
    imageLoading = new Promise((resolve) => {
      const img = new Image();
      img.onload = () => { imgCache = img; resolve(img); };
      img.onerror = () => resolve(null);
      img.src = src;
    });
    return imageLoading;
  }

  function redrawPreview() {
    if (!state.previewCanvas || !state.opts) return;
    drawCard(state.previewCanvas, state.opts, state.style, 1);
  }

  function setStyle(style) {
    if (!STYLES.includes(style)) return;
    state.style = style;
    document.querySelectorAll('[data-paw-style]').forEach((b) => {
      const active = b.getAttribute('data-paw-style') === style;
      b.classList.toggle('is-active', active);
      b.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    const label = document.querySelector('[data-style-name]');
    if (label) label.textContent = style.charAt(0).toUpperCase() + style.slice(1);
    redrawPreview();
  }

  async function exportCard(hd) {
    if (!state.opts) return;
    if (hd && !state.opts.plus) return;
    const scale = hd ? 2 : 1;
    const out = document.createElement('canvas');
    drawCard(out, state.opts, state.style, scale);
    const filenameBase = `pawtrait-${String(state.opts.name || 'pet').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'pet'}-${state.style}`;
    const finish = (href, revoke) => {
      const a = document.createElement('a');
      a.href = href;
      a.download = `${filenameBase}${hd ? '-4k' : ''}.png`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      if (revoke) setTimeout(() => URL.revokeObjectURL(href), 2500);
    };
    if (out.toBlob) {
      out.toBlob((blob) => {
        if (blob) finish(URL.createObjectURL(blob), true);
        else finish(out.toDataURL('image/png'), false);
      }, 'image/png');
    } else {
      finish(out.toDataURL('image/png'), false);
    }
  }

  async function init() {
    const canvas = document.getElementById('pawtrait-canvas');
    if (!canvas || !canvas.dataset.pet) return;
    state.previewCanvas = canvas;
    try {
      state.opts = JSON.parse(canvas.dataset.pet);
    } catch (_) { return; }
    state.style = STYLES.includes(state.opts.style) ? state.opts.style : 'sunbeam';
    if (state.style !== state.opts.style) state.opts.style = state.style;
    document.querySelectorAll('[data-paw-style]').forEach((b) => {
      const active = b.getAttribute('data-paw-style') === state.style;
      b.classList.toggle('is-active', active);
      b.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    await Promise.all([
      document.fonts.load('600 120px "Fraunces"').catch(() => null),
      document.fonts.load('700 24px "DM Sans"').catch(() => null),
      document.fonts.ready.catch(() => null),
    ]);
    state.image = await loadImage(state.opts.photo);
    redrawPreview();
    document.querySelectorAll('[data-paw-style]').forEach((b) => {
      b.addEventListener('click', () => setStyle(b.getAttribute('data-paw-style')));
    });
    document.querySelectorAll('[data-paw-download]').forEach((b) => {
      b.addEventListener('click', async () => {
        const hd = b.getAttribute('data-paw-download') === 'hd';
        const old = b.innerHTML;
        b.disabled = true;
        try {
          await document.fonts.ready;
          await exportCard(hd);
          b.innerHTML = 'Saved <span aria-hidden="true">✓</span>';
          setTimeout(() => { b.innerHTML = old; b.disabled = false; }, 1800);
        } catch (_) {
          b.innerHTML = old;
          b.disabled = false;
        }
      });
    });
  }

  window.Pawtrait = { setStyle, exportCard, redraw: redrawPreview };
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
