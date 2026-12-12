(() => {
  'use strict';

  const ASPECT_RATIOS = {
    'auto': null,
    '16:9': 16 / 9,
    '4:3': 4 / 3,
    '1:1': 1.0,
    '3:2': 3 / 2,
    'A4-L': 297 / 210,
    'A4-P': 210 / 297,
  };

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function deepClone(obj) {
    return JSON.parse(JSON.stringify(obj));
  }

  function makeWidgetId(prefix = 'w') {
    return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
  }

  function formatTickNum(v) {
    if (!Number.isFinite(v)) return '—';
    const av = Math.abs(v);
    if (av >= 1000) return v.toFixed(0);
    if (av >= 100) return v.toFixed(1);
    if (av >= 1) return v.toFixed(2).replace(/\.?0+$/, '');
    if (av === 0) return '0';
    return v.toPrecision(3);
  }

  function formatCoordLabel(val, isLat) {
    const abs = Math.abs(val);
    const dir = isLat ? (val >= 0 ? 'N' : 'S') : (val >= 0 ? 'E' : 'W');
    const txt = abs >= 10 ? abs.toFixed(0) : abs.toFixed(1).replace(/\.0$/, '');
    return val === 0 ? '0°' : `${txt}°${dir}`;
  }

  function chooseNiceStep(span, targetTicks) {
    if (!Number.isFinite(span) || span <= 0) return 10;
    const raw = span / Math.max(2, targetTicks);
    const pow = Math.pow(10, Math.floor(Math.log10(raw)));
    const frac = raw / pow;
    let nice = 1;
    if (frac <= 1.5) nice = 1;
    else if (frac <= 3) nice = 2;
    else if (frac <= 7) nice = 5;
    else nice = 10;
    return nice * pow;
  }

  function computeScaleBarInfo(host, units) {
    const fallback = { meters: 500000, label: units === 'mi' ? '300 mi' : '500 km', frac: 0.7 };
    if (!host || typeof host.getMetersPerPixel !== 'function') return fallback;
    const mpp = host.getMetersPerPixel();
    if (!Number.isFinite(mpp) || mpp <= 0) return fallback;
    const maxPx = 150;
    const rawMeters = mpp * maxPx;
    const isMiles = units === 'mi';
    const unitMeters = isMiles ? 1609.344 : 1000.0;
    const rawUnits = rawMeters / unitMeters;
    const niceSteps = [0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000];
    let chosen = niceSteps[0];
    for (const s of niceSteps) {
      if (s <= rawUnits) chosen = s;
    }
    const barPx = (chosen * unitMeters) / mpp;
    const label = `${chosen} ${isMiles ? 'mi' : 'km'}`;
    return { meters: chosen * unitMeters, label, barPx: clamp(barPx, 36, maxPx) };
  }

  const _imgCache = new Map();
  function getLoadedImage(src, onLoad) {
    if (!src) return null;
    let img = _imgCache.get(src);
    if (!img) {
      img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => { if (onLoad) onLoad(); };
      img.src = src;
      _imgCache.set(src, img);
    }
    return img;
  }

  function drawRoundedRect(ctx, x, y, w, h, r) {
    const rad = Math.max(0, Math.min(r || 0, Math.min(w, h) / 2));
    ctx.beginPath();
    if (typeof ctx.roundRect === 'function') {
      ctx.roundRect(x, y, w, h, rad);
    } else {
      ctx.moveTo(x + rad, y);
      ctx.arcTo(x + w, y, x + w, y + h, rad);
      ctx.arcTo(x + w, y + h, x, y + h, rad);
      ctx.arcTo(x, y + h, x, y, rad);
      ctx.arcTo(x, y, x + w, y, rad);
      ctx.closePath();
    }
  }

  function paintWidgetBoxCanvas(ctx, w, rect, scale) {
    const st = w.style || {};
    const bg = st.bgColor && st.bgColor !== 'transparent' ? st.bgColor : null;
    const bw = Number(st.borderWidth || 0) * scale;
    const bc = st.borderColor && st.borderColor !== 'transparent' ? st.borderColor : null;
    const rad = Number(st.borderRadius || 0) * scale;
    if (!bg && !(bw > 0 && bc)) return;
    drawRoundedRect(ctx, rect.x, rect.y, rect.w, rect.h, rad);
    if (bg) {
      ctx.fillStyle = bg;
      ctx.fill();
    }
    if (bw > 0 && bc) {
      ctx.strokeStyle = bc;
      ctx.lineWidth = bw;
      ctx.stroke();
    }
  }

  function resolveBoundLayer(widget, host) {
    const layers = host.getLayers ? host.getLayers() : [];
    const bind = (widget.config && widget.config.layerBind) || 'active';
    if (bind === 'active') {
      return host.getPrimaryScalarLayer ? host.getPrimaryScalarLayer() : layers.find(l => l.visible && l.type === 'scalar');
    }
    return layers.find(l => l.id === bind && l.type === 'scalar') || layers.find(l => l.visible && l.type === 'scalar');
  }

  const WIDGET_REGISTRY = {
    text: {
      label: 'Text / Formula',
      defaults() {
        return {
          id: makeWidgetId('txt'),
          type: 'text',
          anchor: 'figure',
          x: 0.32,
          y: 0.03,
          w: 0.36,
          h: 0.07,
          zIndex: 30,
          visible: true,
          locked: false,
          style: {
            fontFamily: 'Segoe UI, system-ui, sans-serif',
            fontSize: 15,
            fontWeight: '700',
            fontStyle: 'normal',
            color: '#f8fafc',
            bgColor: 'rgba(15,23,42,0.75)',
            borderColor: 'rgba(255,255,255,0.18)',
            borderWidth: 1,
            borderRadius: 6,
            padding: 6,
            align: 'center',
            opacity: 1.0,
            rotation: 0,
            shadow: false,
          },
          config: {
            template: 'Mean: {mean(active):.2f}',
          },
        };
      },
      renderLive(bodyEl, widget, ctx) {
        const st = widget.style || {};
        bodyEl.style.background = st.bgColor || 'transparent';
        bodyEl.style.border = (st.borderWidth > 0 && st.borderColor !== 'transparent')
          ? `${st.borderWidth}px solid ${st.borderColor}` : 'none';
        bodyEl.style.borderRadius = `${st.borderRadius || 0}px`;
        bodyEl.style.padding = `${st.padding ?? 4}px`;

        if (ctx.inlineEditingId === widget.id) {
          return;
        }
        let div = bodyEl.querySelector('.fb-text-content');
        if (!div) {
          bodyEl.innerHTML = '';
          div = document.createElement('div');
          div.className = 'fb-text-content';
          bodyEl.appendChild(div);
        }
        const evaluated = ctx.evalResults[widget.id];
        const rawText = (evaluated !== undefined) ? evaluated : ((widget.config && widget.config.template) || '');
        div.textContent = rawText;
        div.style.fontFamily = st.fontFamily || 'Segoe UI, sans-serif';
        div.style.fontSize = `${st.fontSize || 14}px`;
        div.style.fontWeight = st.fontWeight || '600';
        div.style.fontStyle = st.fontStyle || 'normal';
        div.style.color = st.color || '#f8fafc';
        div.style.textAlign = st.align || 'left';
        div.style.textShadow = st.shadow ? '0 1px 4px rgba(0,0,0,0.85)' : 'none';
      },
      renderExport(cctx, widget, rect, ctx, scale) {
        const st = widget.style || {};
        paintWidgetBoxCanvas(cctx, widget, rect, scale);
        const evaluated = ctx.evalResults[widget.id];
        const rawText = (evaluated !== undefined) ? evaluated : ((widget.config && widget.config.template) || '');
        const lines = String(rawText).split('\n');
        const fontSize = Math.max(8, Math.round((st.fontSize || 14) * scale));
        const pad = Math.round((st.padding ?? 4) * scale);
        cctx.font = `${st.fontStyle || 'normal'} ${st.fontWeight || '600'} ${fontSize}px ${st.fontFamily || 'Segoe UI, sans-serif'}`;
        cctx.fillStyle = st.color || '#f8fafc';
        cctx.textBaseline = 'top';
        const align = st.align || 'left';
        cctx.textAlign = align;
        if (st.shadow) {
          cctx.shadowColor = 'rgba(0,0,0,0.85)';
          cctx.shadowBlur = 4 * scale;
          cctx.shadowOffsetY = 1 * scale;
        }
        const lineH = fontSize * 1.3;
        const startY = rect.y + pad;
        let anchorX = rect.x + pad;
        if (align === 'center') anchorX = rect.x + rect.w / 2;
        else if (align === 'right') anchorX = rect.x + rect.w - pad;
        for (let i = 0; i < lines.length; i++) {
          cctx.fillText(lines[i], anchorX, startY + i * lineH, Math.max(10, rect.w - pad * 2));
        }
        cctx.shadowColor = 'transparent';
        cctx.shadowBlur = 0;
        cctx.textAlign = 'left';
        cctx.textBaseline = 'alphabetic';
      },
    },

    colorbar: {
      label: 'Colorbar',
      defaults() {
        return {
          id: makeWidgetId('cb'),
          type: 'colorbar',
          anchor: 'figure',
          x: 0.25,
          y: 0.90,
          w: 0.50,
          h: 0.08,
          zIndex: 25,
          visible: true,
          locked: false,
          style: {
            fontFamily: 'Segoe UI, system-ui, sans-serif',
            fontSize: 11,
            fontWeight: '600',
            color: '#e2e8f0',
            bgColor: 'rgba(15,23,42,0.72)',
            borderColor: 'rgba(255,255,255,0.16)',
            borderWidth: 1,
            borderRadius: 6,
            padding: 6,
            opacity: 1.0,
          },
          config: {
            layerBind: 'active',
            orientation: 'horizontal',
            ticks: 5,
            showTitle: true,
            titleTemplate: '{var} ({units})',
            barThickness: 14,
          },
        };
      },
      renderLive(bodyEl, widget, ctx) {
        const st = widget.style || {};
        bodyEl.style.background = st.bgColor || 'transparent';
        bodyEl.style.border = (st.borderWidth > 0 && st.borderColor !== 'transparent')
          ? `${st.borderWidth}px solid ${st.borderColor}` : 'none';
        bodyEl.style.borderRadius = `${st.borderRadius || 0}px`;
        bodyEl.style.padding = '0';

        let cv = bodyEl.querySelector('canvas.fb-cb-canvas');
        if (!cv) {
          bodyEl.innerHTML = '';
          cv = document.createElement('canvas');
          cv.className = 'fb-cb-canvas';
          cv.style.width = '100%';
          cv.style.height = '100%';
          cv.style.display = 'block';
          bodyEl.appendChild(cv);
        }
        const dpr = window.devicePixelRatio || 1;
        const wPx = Math.max(20, Math.round(bodyEl.clientWidth || 200));
        const hPx = Math.max(20, Math.round(bodyEl.clientHeight || 50));
        if (cv.width !== Math.round(wPx * dpr) || cv.height !== Math.round(hPx * dpr)) {
          cv.width = Math.round(wPx * dpr);
          cv.height = Math.round(hPx * dpr);
        }
        const cctx = cv.getContext('2d');
        cctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        cctx.clearRect(0, 0, wPx, hPx);
        WIDGET_REGISTRY.colorbar._drawInternal(cctx, widget, { x: 0, y: 0, w: wPx, h: hPx }, ctx, 1.0);
      },
      renderExport(cctx, widget, rect, ctx, scale) {
        paintWidgetBoxCanvas(cctx, widget, rect, scale);
        WIDGET_REGISTRY.colorbar._drawInternal(cctx, widget, rect, ctx, scale);
      },
      _drawInternal(cctx, widget, rect, ctx, scale) {
        const st = widget.style || {};
        const cfg = widget.config || {};
        const layer = resolveBoundLayer(widget, ctx.host);
        const pad = Math.round((st.padding ?? 4) * scale);
        const fontSize = Math.max(8, Math.round((st.fontSize || 11) * scale));
        const orient = cfg.orientation === 'vertical' ? 'vertical' : 'horizontal';
        const ticks = clamp(Math.round(cfg.ticks || 5), 2, 11);
        const barThick = Math.max(6, Math.round((cfg.barThickness || 14) * scale));
        const stops = (layer && layer.cmapStops && layer.cmapStops.length)
          ? layer.cmapStops : [[0, 30, 64, 175], [0.5, 34, 197, 94], [1, 239, 68, 68]];
        const vmin = layer ? Number(layer.vmin) : 0;
        const vmax = layer ? Number(layer.vmax) : 1;
        const span = vmax - vmin;

        let title = '';
        if (cfg.showTitle !== false) {
          const evalKey = `${widget.id}__title`;
          if (ctx.evalResults[evalKey] !== undefined) {
            title = ctx.evalResults[evalKey];
          } else if (layer) {
            title = layer.units ? `${layer.label || layer.varKey} (${layer.units})` : (layer.label || layer.varKey || '');
          } else {
            title = cfg.titleTemplate || 'Colorbar';
          }
        }

        cctx.fillStyle = st.color || '#e2e8f0';
        cctx.font = `${st.fontWeight || '600'} ${fontSize}px ${st.fontFamily || 'Segoe UI, sans-serif'}`;

        if (orient === 'horizontal') {
          const titleH = title ? Math.round(fontSize * 1.30) : 0;
          const tickFontSize = Math.max(8, Math.round(fontSize * 0.92));
          const tickGap = Math.round(3 * scale);
          const tickH = tickFontSize + tickGap;
          const effBarThick = Math.min(barThick, Math.max(4, rect.h - pad * 2 - titleH - tickH));
          const barX = rect.x + pad;
          const barW = Math.max(20, rect.w - pad * 2);
          const barY = rect.y + pad + titleH;
          if (title) {
            cctx.textAlign = 'center';
            cctx.textBaseline = 'top';
            cctx.fillText(title, rect.x + rect.w / 2, rect.y + pad, barW);
          }
          const grad = cctx.createLinearGradient(barX, 0, barX + barW, 0);
          for (const s of stops) {
            grad.addColorStop(clamp(s[0], 0, 1), `rgb(${s[1]},${s[2]},${s[3]})`);
          }
          cctx.fillStyle = grad;
          cctx.fillRect(barX, barY, barW, effBarThick);
          cctx.strokeStyle = 'rgba(148,163,184,0.45)';
          cctx.lineWidth = Math.max(1, scale);
          cctx.strokeRect(barX, barY, barW, effBarThick);

          cctx.fillStyle = st.color || '#e2e8f0';
          cctx.font = `${tickFontSize}px ${st.fontFamily || 'Segoe UI, sans-serif'}`;
          cctx.textBaseline = 'top';
          for (let i = 0; i < ticks; i++) {
            const frac = i / (ticks - 1);
            const tx = barX + barW * frac;
            cctx.textAlign = i === 0 ? 'left' : (i === ticks - 1 ? 'right' : 'center');
            cctx.fillText(formatTickNum(vmin + span * frac), tx, barY + effBarThick + tickGap);
          }
        } else {
          const titleH = title ? Math.round(fontSize * 1.45) : 0;
          const barX = rect.x + pad;
          const barY = rect.y + pad + titleH;
          const barH = Math.max(24, rect.h - pad * 2 - titleH);
          if (title) {
            cctx.textAlign = 'left';
            cctx.textBaseline = 'top';
            cctx.fillText(title, barX, rect.y + pad, Math.max(20, rect.w - pad * 2));
          }
          const grad = cctx.createLinearGradient(0, barY + barH, 0, barY);
          for (const s of stops) {
            grad.addColorStop(clamp(s[0], 0, 1), `rgb(${s[1]},${s[2]},${s[3]})`);
          }
          cctx.fillStyle = grad;
          cctx.fillRect(barX, barY, barThick, barH);
          cctx.strokeStyle = 'rgba(148,163,184,0.45)';
          cctx.lineWidth = Math.max(1, scale);
          cctx.strokeRect(barX, barY, barThick, barH);

          cctx.fillStyle = st.color || '#e2e8f0';
          cctx.font = `${Math.max(8, Math.round(fontSize * 0.92))}px ${st.fontFamily || 'Segoe UI, sans-serif'}`;
          cctx.textAlign = 'left';
          cctx.textBaseline = 'middle';
          for (let i = 0; i < ticks; i++) {
            const frac = i / (ticks - 1);
            const ty = barY + barH * (1 - frac);
            cctx.fillText(formatTickNum(vmin + span * frac), barX + barThick + Math.round(5 * scale), ty);
          }
        }
        cctx.textAlign = 'left';
        cctx.textBaseline = 'alphabetic';
      },
    },

    image: {
      label: 'Image / Logo',
      defaults() {
        return {
          id: makeWidgetId('img'),
          type: 'image',
          anchor: 'figure',
          x: 0.03,
          y: 0.80,
          w: 0.12,
          h: 0.10,
          zIndex: 28,
          visible: true,
          locked: false,
          style: {
            bgColor: 'transparent',
            borderColor: 'transparent',
            borderWidth: 0,
            borderRadius: 4,
            padding: 2,
            opacity: 1.0,
            rotation: 0,
          },
          config: {
            src: '',
            fit: 'contain',
          },
        };
      },
      renderLive(bodyEl, widget) {
        const st = widget.style || {};
        bodyEl.style.background = st.bgColor || 'transparent';
        bodyEl.style.border = (st.borderWidth > 0 && st.borderColor !== 'transparent')
          ? `${st.borderWidth}px solid ${st.borderColor}` : 'none';
        bodyEl.style.borderRadius = `${st.borderRadius || 0}px`;
        bodyEl.style.padding = `${st.padding ?? 2}px`;

        const src = widget.config && widget.config.src;
        if (!src) {
          bodyEl.innerHTML = '<div style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;border:1px dashed #64748b;color:#94a3b8;font-size:11px;border-radius:4px;">Drop / Upload Logo</div>';
          return;
        }
        let img = bodyEl.querySelector('img');
        if (!img || img.src !== src) {
          bodyEl.innerHTML = '';
          img = document.createElement('img');
          img.style.width = '100%';
          img.style.height = '100%';
          img.style.objectFit = (widget.config && widget.config.fit) || 'contain';
          img.style.display = 'block';
          img.draggable = false;
          img.src = src;
          bodyEl.appendChild(img);
        }
      },
      renderExport(cctx, widget, rect, ctx, scale) {
        paintWidgetBoxCanvas(cctx, widget, rect, scale);
        const src = widget.config && widget.config.src;
        if (!src) return;
        const img = getLoadedImage(src);
        if (!img || !img.complete || !img.naturalWidth) return;
        const pad = Math.round(((widget.style && widget.style.padding) || 2) * scale);
        const availW = Math.max(4, rect.w - pad * 2);
        const availH = Math.max(4, rect.h - pad * 2);
        const ar = img.naturalWidth / img.naturalHeight;
        let dw = availW;
        let dh = dw / ar;
        if (dh > availH) {
          dh = availH;
          dw = dh * ar;
        }
        const dx = rect.x + (rect.w - dw) / 2;
        const dy = rect.y + (rect.h - dh) / 2;
        cctx.drawImage(img, dx, dy, dw, dh);
      },
    },

    scale_bar: {
      label: 'Scale Bar',
      defaults() {
        return {
          id: makeWidgetId('scl'),
          type: 'scale_bar',
          anchor: 'figure',
          x: 0.05,
          y: 0.84,
          w: 0.18,
          h: 0.05,
          zIndex: 26,
          visible: true,
          locked: false,
          style: {
            color: '#f8fafc',
            bgColor: 'rgba(15,23,42,0.75)',
            borderColor: 'rgba(255,255,255,0.2)',
            borderWidth: 1,
            borderRadius: 5,
            opacity: 1.0,
            fontSize: 10,
          },
          config: { units: 'km' },
        };
      },
      renderLive(bodyEl, widget, ctx) {
        const st = widget.style || {};
        bodyEl.style.background = st.bgColor || 'transparent';
        bodyEl.style.border = (st.borderWidth > 0 && st.borderColor !== 'transparent')
          ? `${st.borderWidth}px solid ${st.borderColor}` : 'none';
        bodyEl.style.borderRadius = `${st.borderRadius || 0}px`;
        let cv = bodyEl.querySelector('canvas');
        if (!cv) {
          bodyEl.innerHTML = '';
          cv = document.createElement('canvas');
          cv.style.width = '100%';
          cv.style.height = '100%';
          cv.style.display = 'block';
          bodyEl.appendChild(cv);
        }
        const dpr = window.devicePixelRatio || 1;
        const wPx = Math.max(30, Math.round(bodyEl.clientWidth || 160));
        const hPx = Math.max(20, Math.round(bodyEl.clientHeight || 36));
        const pw = Math.round(wPx * dpr);
        const ph = Math.round(hPx * dpr);
        if (cv.width !== pw || cv.height !== ph) {
          cv.width = pw;
          cv.height = ph;
        }
        const cctx = cv.getContext('2d');
        cctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        cctx.clearRect(0, 0, wPx, hPx);
        WIDGET_REGISTRY.scale_bar._drawInternal(cctx, widget, { x: 0, y: 0, w: wPx, h: hPx }, ctx, 1.0);
      },
      renderExport(cctx, widget, rect, ctx, scale) {
        paintWidgetBoxCanvas(cctx, widget, rect, scale);
        WIDGET_REGISTRY.scale_bar._drawInternal(cctx, widget, rect, ctx, scale);
      },
      _drawInternal(cctx, widget, rect, ctx, scale) {
        const st = widget.style || {};
        const units = (widget.config && widget.config.units) || 'km';
        const info = computeScaleBarInfo(ctx.host, units);
        const col = st.color || '#f8fafc';
        const padX = Math.round(10 * scale);
        const barW = Math.min(rect.w - padX * 2, (info.barPx || 90) * scale);
        const barH = Math.max(4, Math.round(6 * scale));
        const x0 = rect.x + (rect.w - barW) / 2;
        const yBar = rect.y + rect.h - Math.round(12 * scale);

        cctx.fillStyle = col;
        cctx.fillRect(x0, yBar, barW / 2, barH);
        cctx.strokeStyle = col;
        cctx.lineWidth = Math.max(1, scale);
        cctx.strokeRect(x0, yBar, barW, barH);

        const fontSize = Math.max(8, Math.round((st.fontSize || 10) * scale));
        cctx.font = `600 ${fontSize}px Segoe UI, sans-serif`;
        cctx.fillStyle = col;
        cctx.textAlign = 'center';
        cctx.textBaseline = 'bottom';
        cctx.fillText(info.label, rect.x + rect.w / 2, yBar - Math.round(3 * scale));
        cctx.textAlign = 'left';
        cctx.textBaseline = 'alphabetic';
      },
    },

    north_arrow: {
      label: 'North Arrow',
      defaults() {
        return {
          id: makeWidgetId('na'),
          type: 'north_arrow',
          anchor: 'figure',
          x: 0.91,
          y: 0.14,
          w: 0.055,
          h: 0.09,
          zIndex: 27,
          visible: true,
          locked: false,
          style: {
            color: '#f8fafc',
            bgColor: 'rgba(15,23,42,0.72)',
            borderColor: 'rgba(255,255,255,0.2)',
            borderWidth: 1,
            borderRadius: 8,
            opacity: 1.0,
          },
          config: { label: 'N' },
        };
      },
      renderLive(bodyEl, widget, ctx) {
        const st = widget.style || {};
        bodyEl.style.background = st.bgColor || 'transparent';
        bodyEl.style.border = (st.borderWidth > 0 && st.borderColor !== 'transparent')
          ? `${st.borderWidth}px solid ${st.borderColor}` : 'none';
        bodyEl.style.borderRadius = `${st.borderRadius || 0}px`;
        let cv = bodyEl.querySelector('canvas');
        if (!cv) {
          bodyEl.innerHTML = '';
          cv = document.createElement('canvas');
          cv.style.width = '100%';
          cv.style.height = '100%';
          cv.style.display = 'block';
          bodyEl.appendChild(cv);
        }
        const dpr = window.devicePixelRatio || 1;
        const wPx = Math.max(24, Math.round(bodyEl.clientWidth || 44));
        const hPx = Math.max(24, Math.round(bodyEl.clientHeight || 60));
        const pw = Math.round(wPx * dpr);
        const ph = Math.round(hPx * dpr);
        if (cv.width !== pw || cv.height !== ph) {
          cv.width = pw;
          cv.height = ph;
        }
        const cctx = cv.getContext('2d');
        cctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        cctx.clearRect(0, 0, wPx, hPx);
        WIDGET_REGISTRY.north_arrow._drawInternal(cctx, widget, { x: 0, y: 0, w: wPx, h: hPx }, ctx, 1.0);
      },
      renderExport(cctx, widget, rect, ctx, scale) {
        paintWidgetBoxCanvas(cctx, widget, rect, scale);
        WIDGET_REGISTRY.north_arrow._drawInternal(cctx, widget, rect, ctx, scale);
      },
      _drawInternal(cctx, widget, rect, ctx, scale) {
        const col = (widget.style && widget.style.color) || '#f8fafc';
        const lbl = (widget.config && widget.config.label) || 'N';
        const cx = rect.x + rect.w / 2;
        const topY = rect.y + rect.h * 0.16;
        const botY = rect.y + rect.h * 0.72;
        const halfW = Math.min(rect.w * 0.28, (botY - topY) * 0.34);
        const midY = botY - (botY - topY) * 0.22;

        cctx.fillStyle = col;
        cctx.beginPath();
        cctx.moveTo(cx, topY);
        cctx.lineTo(cx + halfW, botY);
        cctx.lineTo(cx, midY);
        cctx.closePath();
        cctx.fill();

        cctx.strokeStyle = col;
        cctx.lineWidth = Math.max(1.2, 1.4 * scale);
        cctx.beginPath();
        cctx.moveTo(cx, topY);
        cctx.lineTo(cx - halfW, botY);
        cctx.lineTo(cx, midY);
        cctx.closePath();
        cctx.stroke();

        const fontSize = Math.max(9, Math.round(Math.min(rect.w, rect.h) * 0.24));
        cctx.font = `700 ${fontSize}px Segoe UI, sans-serif`;
        cctx.fillStyle = col;
        cctx.textAlign = 'center';
        cctx.textBaseline = 'bottom';
        cctx.fillText(lbl, cx, rect.y + rect.h * 0.94);
        cctx.textAlign = 'left';
        cctx.textBaseline = 'alphabetic';
      },
    },

    box: {
      label: 'Box / Divider',
      defaults() {
        return {
          id: makeWidgetId('box'),
          type: 'box',
          anchor: 'figure',
          x: 0.04,
          y: 0.12,
          w: 0.20,
          h: 0.22,
          zIndex: 8,
          visible: true,
          locked: false,
          style: {
            bgColor: 'rgba(15,23,42,0.55)',
            borderColor: 'rgba(148,163,184,0.45)',
            borderWidth: 1,
            borderRadius: 8,
            opacity: 1.0,
          },
          config: { shape: 'rect' },
        };
      },
      renderLive(bodyEl, widget) {
        const st = widget.style || {};
        const shape = (widget.config && widget.config.shape) || 'rect';
        if (shape === 'hline') {
          bodyEl.style.background = 'transparent';
          bodyEl.style.border = 'none';
          bodyEl.innerHTML = `<div style="width:100%;height:${Math.max(1, st.borderWidth || 2)}px;background:${st.borderColor || '#64748b'};margin-top:calc(50% - 1px);"></div>`;
          return;
        }
        bodyEl.innerHTML = '';
        bodyEl.style.background = st.bgColor || 'transparent';
        bodyEl.style.border = (st.borderWidth > 0 && st.borderColor !== 'transparent')
          ? `${st.borderWidth}px solid ${st.borderColor}` : 'none';
        bodyEl.style.borderRadius = `${st.borderRadius || 0}px`;
      },
      renderExport(cctx, widget, rect, ctx, scale) {
        const st = widget.style || {};
        const shape = (widget.config && widget.config.shape) || 'rect';
        if (shape === 'hline') {
          cctx.strokeStyle = st.borderColor || '#64748b';
          cctx.lineWidth = Math.max(1, (st.borderWidth || 2) * scale);
          cctx.beginPath();
          cctx.moveTo(rect.x, rect.y + rect.h / 2);
          cctx.lineTo(rect.x + rect.w, rect.y + rect.h / 2);
          cctx.stroke();
          return;
        }
        paintWidgetBoxCanvas(cctx, widget, rect, scale);
      },
    },
  };

  class FigureBuilderController {
    constructor() {
      this.host = null;
      this.active = false;
      this.editMode = false;
      this.layout = null;
      this.selectedId = null;
      this.inlineEditingId = null;
      this.evalResults = {};
      this._evalTimer = null;
      this._evalSeq = 0;
      this._dragState = null;

      this.viewportEl = null;
      this.stageEl = null;
      this.axesEl = null;
      this.ticksCanvas = null;
      this.widgetsLayer = null;
      this.snapV = null;
      this.snapH = null;
      this.editPill = null;
      this._previewAxesW = 0;
      this._previewAxesH = 0;
    }

    init(host) {
      this.host = host;
      this.viewportEl = document.getElementById('figure-viewport');
      this.stageEl = document.getElementById('figure-stage');
      this.axesEl = document.getElementById('map-axes-box');
      this.ticksCanvas = document.getElementById('figure-axes-ticks');
      this.widgetsLayer = document.getElementById('figure-widgets-layer');
      this.snapV = document.getElementById('fb-snap-v');
      this.snapH = document.getElementById('fb-snap-h');
      this.editPill = document.getElementById('fb-edit-pill');

      window.addEventListener('resize', () => {
        if (this.active) {
          this.applyStageGeometry();
          this.renderAllWidgets();
          this.drawAxisTicks();
        }
      });

      this.stageEl.addEventListener('mousedown', (e) => {
        if (!this.active || !this.editMode) return;
        if (e.target === this.stageEl || e.target === this.widgetsLayer) {
          this.selectWidget(null);
        }
      });

      window.addEventListener('keydown', (e) => {
        if (!this.active || !this.editMode || this.inlineEditingId) return;
        if ((e.key === 'Delete' || e.key === 'Backspace') && this.selectedId) {
          const activeTag = document.activeElement && document.activeElement.tagName;
          if (activeTag === 'INPUT' || activeTag === 'TEXTAREA') return;
          e.preventDefault();
          this.deleteWidget(this.selectedId);
        }
      });
    }

    isActive() {
      return Boolean(this.active && this.layout && this.layout.figure && this.layout.figure.enabled);
    }

    setMode(active, editMode, layout) {
      this.active = Boolean(active);
      this.editMode = Boolean(active && editMode);
      if (layout) {
        this.layout = deepClone(layout);
      }
      if (!this.active) {
        this.selectedId = null;
        this.inlineEditingId = null;
      }
      this.applyStageGeometry();
      this.renderAllWidgets();
      this.drawAxisTicks();
      if (this.active) {
        this.evaluateLabelsNow();
      }
      this.notifyParent('mode');
    }

    setEditMode(editMode) {
      this.editMode = Boolean(this.active && editMode);
      if (!this.editMode) {
        this.inlineEditingId = null;
      }
      this.widgetsLayer.classList.toggle('edit-mode', this.editMode);
      this.editPill.classList.toggle('visible', this.editMode);
      this.renderAllWidgets();
    }

    setLayout(layout) {
      this.layout = deepClone(layout);
      if (this.selectedId && !this.layout.widgets.some(w => w.id === this.selectedId)) {
        this.selectedId = null;
      }
      this.applyStageGeometry();
      this.renderAllWidgets();
      this.drawAxisTicks();
      if (this.active) {
        this.evaluateLabelsNow();
      }
    }

    updateFigureConfig(patch) {
      if (!this.layout) return;
      if (patch.padding) {
        this.layout.figure.padding = { ...this.layout.figure.padding, ...patch.padding };
      }
      if (patch.axesBorder) {
        this.layout.figure.axesBorder = { ...this.layout.figure.axesBorder, ...patch.axesBorder };
      }
      for (const k of Object.keys(patch)) {
        if (k !== 'padding' && k !== 'axesBorder') {
          this.layout.figure[k] = patch[k];
        }
      }
      this.applyStageGeometry();
      this.renderAllWidgets();
      this.drawAxisTicks();
      this.notifyParent('figure');
    }

    addWidget(type) {
      if (!this.layout) return null;
      const spec = WIDGET_REGISTRY[type];
      if (!spec) return null;
      const w = spec.defaults();
      const maxZ = this.layout.widgets.reduce((m, item) => Math.max(m, item.zIndex || 20), 20);
      w.zIndex = maxZ + 1;
      this.layout.widgets.push(w);
      this.selectedId = w.id;
      this.renderAllWidgets();
      this.evaluateLabelsNow();
      this.notifyParent('add');
      return w;
    }

    updateWidget(widgetId, patch) {
      if (!this.layout) return;
      const w = this.layout.widgets.find(item => item.id === widgetId);
      if (!w) return;
      if (patch.anchor && patch.anchor !== w.anchor) {
        this._convertWidgetAnchor(w, patch.anchor);
      }
      if (patch.style) {
        w.style = { ...(w.style || {}), ...patch.style };
      }
      if (patch.config) {
        w.config = { ...(w.config || {}), ...patch.config };
      }
      for (const k of Object.keys(patch)) {
        if (k !== 'style' && k !== 'config' && k !== 'anchor') {
          w[k] = patch[k];
        }
      }
      this.renderAllWidgets();
      if (patch.config && (patch.config.template !== undefined || patch.config.titleTemplate !== undefined)) {
        this.scheduleEvaluateLabels(120);
      }
      this.notifyParent('patch');
    }

    deleteWidget(widgetId) {
      if (!this.layout) return;
      this.layout.widgets = this.layout.widgets.filter(w => w.id !== widgetId);
      if (this.selectedId === widgetId) this.selectedId = null;
      this.renderAllWidgets();
      this.notifyParent('delete');
    }

    selectWidget(widgetId) {
      this.selectedId = widgetId || null;
      this.renderAllWidgets();
      this.notifyParent('select');
    }

    _convertWidgetAnchor(w, targetAnchor) {
      const stageRect = this.stageEl.getBoundingClientRect();
      const axesRect = this.axesEl.getBoundingClientRect();
      if (targetAnchor === 'geo' && this.host && this.host.unprojectAxesXY) {
        const cx = w.x * stageRect.width + (w.w * stageRect.width) / 2 - (axesRect.left - stageRect.left);
        const cy = w.y * stageRect.height + (w.h * stageRect.height) / 2 - (axesRect.top - stageRect.top);
        const ll = this.host.unprojectAxesXY(cx, cy);
        if (ll) {
          w.lat = ll.lat;
          w.lon = ll.lon;
        }
        w.anchor = 'geo';
      } else if (targetAnchor === 'figure' && this.host && this.host.projectGeoToAxesXY && Number.isFinite(w.lat) && Number.isFinite(w.lon)) {
        const pt = this.host.projectGeoToAxesXY(w.lat, w.lon);
        if (pt && stageRect.width > 0 && stageRect.height > 0) {
          const sx = (axesRect.left - stageRect.left) + pt.x - (w.w * stageRect.width) / 2;
          const sy = (axesRect.top - stageRect.top) + pt.y - (w.h * stageRect.height) / 2;
          w.x = clamp(sx / stageRect.width, 0, 0.95);
          w.y = clamp(sy / stageRect.height, 0, 0.95);
        }
        w.anchor = 'figure';
      } else {
        w.anchor = targetAnchor;
      }
    }

    applyStageGeometry() {
      const on = this.isActive();
      this.viewportEl.classList.toggle('figure-active', on);
      this.widgetsLayer.classList.toggle('visible', on);
      this.widgetsLayer.classList.toggle('edit-mode', Boolean(on && this.editMode));
      this.editPill.classList.toggle('visible', Boolean(on && this.editMode));

      if (!on) {
        this.stageEl.style.width = '100%';
        this.stageEl.style.height = '100%';
        this.stageEl.style.padding = '0';
        this.stageEl.style.background = 'transparent';
        this.axesEl.style.border = 'none';
        this.ticksCanvas.style.display = 'none';
      } else {
        const fig = this.layout.figure;
        const vpW = Math.max(100, this.viewportEl.clientWidth);
        const vpH = Math.max(100, this.viewportEl.clientHeight);
        const ratio = ASPECT_RATIOS[fig.aspectRatio || 'auto'] || null;
        if (ratio) {
          const padVp = 16;
          const availW = Math.max(200, vpW - padVp * 2);
          const availH = Math.max(200, vpH - padVp * 2);
          let stW = availW;
          let stH = stW / ratio;
          if (stH > availH) {
            stH = availH;
            stW = stH * ratio;
          }
          this.stageEl.style.width = `${Math.round(stW)}px`;
          this.stageEl.style.height = `${Math.round(stH)}px`;
        } else {
          this.stageEl.style.width = '100%';
          this.stageEl.style.height = '100%';
        }
        const p = fig.padding || { top: 48, right: 24, bottom: 72, left: 24 };
        this.stageEl.style.padding = `${p.top}px ${p.right}px ${p.bottom}px ${p.left}px`;
        this.stageEl.style.background = fig.bgColor || '#0f172a';
        const b = fig.axesBorder || { width: 1, color: '#475569' };
        this.axesEl.style.border = b.width > 0 ? `${b.width}px solid ${b.color || '#475569'}` : 'none';
        this.ticksCanvas.style.display = fig.showAxisTicks ? 'block' : 'none';
      }

      if (this.host && this.host.onAxesResize) {
        this.host.onAxesResize();
      }
      if (on && this.axesEl) {
        const ar = this.axesEl.getBoundingClientRect();
        if (ar.width > 40 && ar.height > 40) {
          this._previewAxesW = ar.width;
          this._previewAxesH = ar.height;
        }
      }
    }

    onMapMoved() {
      if (!this.isActive()) return;
      this.drawAxisTicks();
      this.renderAllWidgets();
      this.scheduleEvaluateLabels(140);
    }

    onTimeOrLayerChanged() {
      if (!this.isActive()) return;
      this.evaluateLabelsNow();
    }

    drawAxisTicks(targetCtx = null, stageW = null, stageH = null, axesBox = null, scale = 1.0) {
      if (!this.isActive() || !this.layout.figure.showAxisTicks) {
        if (!targetCtx && this.ticksCanvas) {
          const c = this.ticksCanvas.getContext('2d');
          c.clearRect(0, 0, this.ticksCanvas.width, this.ticksCanvas.height);
        }
        return;
      }
      const bbox = this.host && this.host.getViewportBbox ? this.host.getViewportBbox() : null;
      if (!bbox || bbox.length !== 4) return;
      const [north, south, west, east] = bbox;
      let ctx = targetCtx;
      let W = stageW;
      let H = stageH;
      let ax = axesBox;
      if (!ctx) {
        const sr = this.stageEl.getBoundingClientRect();
        const ar = this.axesEl.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        W = Math.max(10, Math.round(sr.width));
        H = Math.max(10, Math.round(sr.height));
        if (this.ticksCanvas.width !== Math.round(W * dpr) || this.ticksCanvas.height !== Math.round(H * dpr)) {
          this.ticksCanvas.width = Math.round(W * dpr);
          this.ticksCanvas.height = Math.round(H * dpr);
        }
        ctx = this.ticksCanvas.getContext('2d');
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, W, H);
        ax = { x: ar.left - sr.left, y: ar.top - sr.top, w: ar.width, h: ar.height };
      }

      const fig = this.layout.figure;
      const color = fig.axisTickColor || '#cbd5e1';
      const fontSize = Math.max(8, Math.round((fig.axisTickFontSize || 10) * scale));
      const tickLen = Math.round(5 * scale);
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = Math.max(1, scale);
      ctx.font = `600 ${fontSize}px Segoe UI, sans-serif`;

      const lonSpan = east - west;
      if (lonSpan > 0 && lonSpan <= 360) {
        const stepLon = chooseNiceStep(lonSpan, Math.max(3, Math.floor(ax.w / (110 * scale))));
        const firstLon = Math.ceil(west / stepLon) * stepLon;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        for (let lon = firstLon; lon <= east + 1e-6; lon += stepLon) {
          const frac = (lon - west) / lonSpan;
          const px = ax.x + frac * ax.w;
          ctx.beginPath();
          ctx.moveTo(px, ax.y + ax.h);
          ctx.lineTo(px, ax.y + ax.h + tickLen);
          ctx.stroke();
          ctx.fillText(formatCoordLabel(lon, false), px, ax.y + ax.h + tickLen + Math.round(2 * scale));
        }
      }

      const latSpan = north - south;
      if (latSpan > 0 && latSpan <= 180) {
        const stepLat = chooseNiceStep(latSpan, Math.max(3, Math.floor(ax.h / (85 * scale))));
        const firstLat = Math.ceil(south / stepLat) * stepLat;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        for (let lat = firstLat; lat <= north + 1e-6; lat += stepLat) {
          const frac = (north - lat) / latSpan;
          const py = ax.y + frac * ax.h;
          ctx.beginPath();
          ctx.moveTo(ax.x - tickLen, py);
          ctx.lineTo(ax.x, py);
          ctx.stroke();
          ctx.fillText(formatCoordLabel(lat, true), ax.x - tickLen - Math.round(4 * scale), py);
        }
      }
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
    }

    _computeWidgetPixelRect(w, stageW, stageH, axesBox) {
      const ww = Math.max(24, (w.w || 0.2) * stageW);
      const wh = Math.max(18, (w.h || 0.06) * stageH);
      if (w.anchor === 'geo' && Number.isFinite(w.lat) && Number.isFinite(w.lon) && this.host && this.host.projectGeoToAxesXY) {
        const pt = this.host.projectGeoToAxesXY(w.lat, w.lon, axesBox.w, axesBox.h);
        if (!pt) return null;
        return { x: axesBox.x + pt.x - ww / 2, y: axesBox.y + pt.y - wh / 2, w: ww, h: wh };
      }
      return { x: (w.x || 0) * stageW, y: (w.y || 0) * stageH, w: ww, h: wh };
    }

    renderAllWidgets() {
      if (!this.isActive() || !this.layout) {
        this.widgetsLayer.innerHTML = '';
        return;
      }
      const sr = this.stageEl.getBoundingClientRect();
      const ar = this.axesEl.getBoundingClientRect();
      const stageW = Math.max(10, sr.width);
      const stageH = Math.max(10, sr.height);
      const axesBox = { x: ar.left - sr.left, y: ar.top - sr.top, w: ar.width, h: ar.height };

      const existing = new Map();
      for (const node of Array.from(this.widgetsLayer.children)) {
        existing.set(node.dataset.widgetId, node);
      }

      const activeIds = new Set();
      const ctx = { host: this.host, evalResults: this.evalResults, inlineEditingId: this.inlineEditingId };

      for (const w of this.layout.widgets) {
        if (!w.visible) continue;
        const spec = WIDGET_REGISTRY[w.type];
        if (!spec) continue;
        const rect = this._computeWidgetPixelRect(w, stageW, stageH, axesBox);
        if (!rect) continue;
        activeIds.add(w.id);

        let el = existing.get(w.id);
        if (!el) {
          el = this._createWidgetElement(w);
          this.widgetsLayer.appendChild(el);
        }
        el.style.left = `${rect.x}px`;
        el.style.top = `${rect.y}px`;
        el.style.width = `${rect.w}px`;
        el.style.height = `${rect.h}px`;
        el.style.zIndex = String(w.zIndex || 20);
        el.style.opacity = String((w.style && w.style.opacity !== undefined) ? w.style.opacity : 1.0);
        const rot = (w.style && w.style.rotation) ? Number(w.style.rotation) : 0;
        el.style.transform = rot ? `rotate(${rot}deg)` : '';
        el.classList.toggle('selected', w.id === this.selectedId);
        el.classList.toggle('locked', Boolean(w.locked));
        el.classList.toggle('is-geo', w.anchor === 'geo');

        const bodyEl = el.querySelector('.fb-widget-body');
        spec.renderLive(bodyEl, w, ctx);
      }

      for (const [id, node] of existing.entries()) {
        if (!activeIds.has(id)) {
          node.remove();
        }
      }
    }

    _createWidgetElement(w) {
      const el = document.createElement('div');
      el.className = `fb-widget type-${w.type || 'text'}`;
      el.dataset.widgetId = w.id;

      const body = document.createElement('div');
      body.className = 'fb-widget-body';
      el.appendChild(body);

      const badge = document.createElement('div');
      badge.className = 'fb-geo-badge';
      badge.textContent = 'GEO PIN';
      el.appendChild(badge);

      for (const dir of ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w']) {
        const h = document.createElement('div');
        h.className = `fb-handle ${dir}`;
        h.dataset.dir = dir;
        h.addEventListener('mousedown', (e) => this._startResize(e, w.id, dir));
        el.appendChild(h);
      }

      el.addEventListener('mousedown', (e) => {
        if (!this.editMode) return;
        if (e.target.classList.contains('fb-handle') || e.target.classList.contains('fb-inline-editor')) return;
        e.stopPropagation();
        this.selectWidget(w.id);
        const item = this.layout.widgets.find(x => x.id === w.id);
        if (item && !item.locked) {
          this._startDrag(e, w.id);
        }
      });

      el.addEventListener('dblclick', (e) => {
        if (!this.editMode) return;
        const item = this.layout.widgets.find(x => x.id === w.id);
        if (!item || item.type !== 'text' || item.locked) return;
        e.stopPropagation();
        this._openInlineEditor(item, body);
      });

      return el;
    }

    _openInlineEditor(widget, bodyEl) {
      this.inlineEditingId = widget.id;
      bodyEl.innerHTML = '';
      const ta = document.createElement('textarea');
      ta.className = 'fb-inline-editor';
      ta.value = (widget.config && widget.config.template) || '';
      bodyEl.appendChild(ta);
      ta.focus();
      ta.select();

      const commit = () => {
        if (this.inlineEditingId !== widget.id) return;
        this.inlineEditingId = null;
        widget.config = { ...(widget.config || {}), template: ta.value };
        this.renderAllWidgets();
        this.evaluateLabelsNow();
        this.notifyParent('inline_edit');
      };
      ta.addEventListener('blur', commit);
      ta.addEventListener('keydown', (ev) => {
        if (ev.key === 'Escape') {
          this.inlineEditingId = null;
          this.renderAllWidgets();
        } else if (ev.key === 'Enter' && (ev.ctrlKey || !ev.shiftKey)) {
          ev.preventDefault();
          commit();
        }
      });
    }

    _startDrag(e, widgetId) {
      const w = this.layout.widgets.find(x => x.id === widgetId);
      if (!w) return;
      const sr = this.stageEl.getBoundingClientRect();
      const ar = this.axesEl.getBoundingClientRect();
      const axesBox = { x: ar.left - sr.left, y: ar.top - sr.top, w: ar.width, h: ar.height };
      const initRect = this._computeWidgetPixelRect(w, sr.width, sr.height, axesBox);
      if (!initRect) return;

      const startX = e.clientX;
      const startY = e.clientY;
      const snapTargetsX = [
        0,
        0.5,
        1,
        axesBox.x / sr.width,
        (axesBox.x + axesBox.w / 2) / sr.width,
        (axesBox.x + axesBox.w) / sr.width,
      ];
      const snapTargetsY = [
        0,
        0.5,
        1,
        axesBox.y / sr.height,
        (axesBox.y + axesBox.h / 2) / sr.height,
        (axesBox.y + axesBox.h) / sr.height,
      ];
      for (const other of this.layout.widgets) {
        if (other.id === w.id || !other.visible) continue;
        const oRect = this._computeWidgetPixelRect(other, sr.width, sr.height, axesBox);
        if (!oRect) continue;
        snapTargetsX.push(oRect.x / sr.width, (oRect.x + oRect.w / 2) / sr.width, (oRect.x + oRect.w) / sr.width);
        snapTargetsY.push(oRect.y / sr.height, (oRect.y + oRect.h / 2) / sr.height, (oRect.y + oRect.h) / sr.height);
      }
      const tolX = 10 / Math.max(1, sr.width);
      const tolY = 10 / Math.max(1, sr.height);

      const onMove = (ev) => {
        const dx = ev.clientX - startX;
        const dy = ev.clientY - startY;
        let nx = (initRect.x + dx) / sr.width;
        let ny = (initRect.y + dy) / sr.height;

        let snappedV = null;
        let snappedH = null;
        if (!ev.altKey) {
          let bestDx = tolX;
          let bestNx = nx;
          for (const tx of snapTargetsX) {
            const dLeft = Math.abs(nx - tx);
            if (dLeft < bestDx) { bestDx = dLeft; bestNx = tx; snappedV = tx; }
            const dCenter = Math.abs((nx + w.w / 2) - tx);
            if (dCenter < bestDx) { bestDx = dCenter; bestNx = tx - w.w / 2; snappedV = tx; }
            const dRight = Math.abs((nx + w.w) - tx);
            if (dRight < bestDx) { bestDx = dRight; bestNx = tx - w.w; snappedV = tx; }
          }
          nx = bestNx;

          let bestDy = tolY;
          let bestNy = ny;
          for (const ty of snapTargetsY) {
            const dTop = Math.abs(ny - ty);
            if (dTop < bestDy) { bestDy = dTop; bestNy = ty; snappedH = ty; }
            const dMid = Math.abs((ny + w.h / 2) - ty);
            if (dMid < bestDy) { bestDy = dMid; bestNy = ty - w.h / 2; snappedH = ty; }
            const dBot = Math.abs((ny + w.h) - ty);
            if (dBot < bestDy) { bestDy = dBot; bestNy = ty - w.h; snappedH = ty; }
          }
          ny = bestNy;
        }

        this.snapV.style.display = snappedV !== null ? 'block' : 'none';
        if (snappedV !== null) this.snapV.style.left = `${snappedV * 100}%`;
        this.snapH.style.display = snappedH !== null ? 'block' : 'none';
        if (snappedH !== null) this.snapH.style.top = `${snappedH * 100}%`;

        if (w.anchor === 'geo' && this.host && this.host.unprojectAxesXY) {
          const cx = nx * sr.width + initRect.w / 2 - axesBox.x;
          const cy = ny * sr.height + initRect.h / 2 - axesBox.y;
          const ll = this.host.unprojectAxesXY(cx, cy);
          if (ll) { w.lat = ll.lat; w.lon = ll.lon; }
        } else {
          w.x = clamp(nx, -0.2, 0.98);
          w.y = clamp(ny, -0.2, 0.98);
        }
        this.renderAllWidgets();
      };

      const onUp = () => {
        window.removeEventListener('mousemove', onMove);
        window.removeEventListener('mouseup', onUp);
        this.snapV.style.display = 'none';
        this.snapH.style.display = 'none';
        this.notifyParent('move');
      };

      window.addEventListener('mousemove', onMove);
      window.addEventListener('mouseup', onUp);
    }

    _startResize(e, widgetId, dir) {
      e.stopPropagation();
      e.preventDefault();
      const w = this.layout.widgets.find(x => x.id === widgetId);
      if (!w || w.locked) return;
      const sr = this.stageEl.getBoundingClientRect();
      const startX = e.clientX;
      const startY = e.clientY;
      const initX = w.x;
      const initY = w.y;
      const initW = w.w;
      const initH = w.h;

      const onMove = (ev) => {
        const dx = (ev.clientX - startX) / Math.max(1, sr.width);
        const dy = (ev.clientY - startY) / Math.max(1, sr.height);
        const minW = 28 / Math.max(1, sr.width);
        const minH = 20 / Math.max(1, sr.height);
        if (dir.includes('e')) w.w = Math.max(minW, initW + dx);
        if (dir.includes('s')) w.h = Math.max(minH, initH + dy);
        if (dir.includes('w')) {
          const nw = Math.max(minW, initW - dx);
          w.x = initX + (initW - nw);
          w.w = nw;
        }
        if (dir.includes('n')) {
          const nh = Math.max(minH, initH - dy);
          w.y = initY + (initH - nh);
          w.h = nh;
        }
        this.renderAllWidgets();
      };

      const onUp = () => {
        window.removeEventListener('mousemove', onMove);
        window.removeEventListener('mouseup', onUp);
        this.notifyParent('resize');
      };

      window.addEventListener('mousemove', onMove);
      window.addEventListener('mouseup', onUp);
    }

    scheduleEvaluateLabels(delayMs = 140) {
      if (this._evalTimer) clearTimeout(this._evalTimer);
      this._evalTimer = setTimeout(() => {
        this._evalTimer = null;
        this.evaluateLabelsNow();
      }, delayMs);
    }

    async evaluateLabelsNow() {
      if (!this.isActive() || !this.layout || !this.host) return;
      const templates = {};
      for (const w of this.layout.widgets) {
        if (!w.visible) continue;
        if (w.type === 'text' && w.config && typeof w.config.template === 'string') {
          templates[w.id] = w.config.template;
        } else if (w.type === 'colorbar' && w.config && w.config.showTitle !== false && typeof w.config.titleTemplate === 'string') {
          templates[`${w.id}__title`] = w.config.titleTemplate;
        }
      }
      if (!Object.keys(templates).length) return;

      const seq = ++this._evalSeq;
      const ctx = this.host.getEvalContext ? this.host.getEvalContext() : {};
      try {
        const resp = await fetch('/api/plot/eval_labels', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            templates,
            active_var_key: ctx.activeVarKey || null,
            time_idx: ctx.timeIdx || 0,
            level_idx: ctx.levelIdx || 0,
            dim_indices: ctx.dimIndices || {},
            bbox: ctx.bbox || null,
            meta_context: ctx.metaContext || {},
          }),
        });
        if (!resp.ok) return;
        const data = await resp.json();
        if (seq !== this._evalSeq) return;
        if (data && data.results) {
          this.evalResults = { ...this.evalResults, ...data.results };
          this.renderAllWidgets();
        }
      } catch (e) {
      }
    }

    compositeFigureCanvas(axesCanvas, isPanelGrid = false) {
      if (!this.isActive() || !this.layout) return axesCanvas;
      const fig = this.layout.figure;
      if (isPanelGrid && !fig.applyToPanelGrid) return axesCanvas;

      const ar = this.axesEl.getBoundingClientRect();
      const refAxesW = Math.max(100, this._previewAxesW || ar.width || axesCanvas.width);
      const refAxesH = Math.max(100, this._previewAxesH || ar.height || axesCanvas.height);
      const scaleX = Math.max(0.4, axesCanvas.width / refAxesW);
      const scaleY = Math.max(0.4, axesCanvas.height / refAxesH);
      const scale = Math.min(scaleX, scaleY);

      const p = fig.padding || { top: 48, right: 24, bottom: 72, left: 24 };
      const padT = Math.round(p.top * scaleY);
      const padR = Math.round(p.right * scaleX);
      const padB = Math.round(p.bottom * scaleY);
      const padL = Math.round(p.left * scaleX);

      const totalW = axesCanvas.width + padL + padR;
      const totalH = axesCanvas.height + padT + padB;
      const out = document.createElement('canvas');
      out.width = totalW;
      out.height = totalH;
      const ctx = out.getContext('2d');

      ctx.fillStyle = fig.bgColor || '#0f172a';
      ctx.fillRect(0, 0, totalW, totalH);

      ctx.drawImage(axesCanvas, padL, padT, axesCanvas.width, axesCanvas.height);

      const b = fig.axesBorder || { width: 1, color: '#475569' };
      if (b.width > 0) {
        ctx.strokeStyle = b.color || '#475569';
        ctx.lineWidth = Math.max(1, b.width * scale);
        ctx.strokeRect(padL, padT, axesCanvas.width, axesCanvas.height);
      }

      const axesBox = { x: padL, y: padT, w: axesCanvas.width, h: axesCanvas.height };
      if (!isPanelGrid && fig.showAxisTicks) {
        this.drawAxisTicks(ctx, totalW, totalH, axesBox, scale);
      }

      const sorted = [...this.layout.widgets].filter(w => w.visible).sort((a, b2) => (a.zIndex || 20) - (b2.zIndex || 20));
      const renderCtx = { host: this.host, evalResults: this.evalResults };
      for (const w of sorted) {
        if (isPanelGrid && w.anchor === 'geo') continue;
        const spec = WIDGET_REGISTRY[w.type];
        if (!spec) continue;
        const rect = this._computeWidgetPixelRect(w, totalW, totalH, axesBox);
        if (!rect) continue;
        ctx.save();
        ctx.globalAlpha = (w.style && w.style.opacity !== undefined) ? Number(w.style.opacity) : 1.0;
        const rot = (w.style && w.style.rotation) ? Number(w.style.rotation) : 0;
        if (rot) {
          ctx.translate(rect.x + rect.w / 2, rect.y + rect.h / 2);
          ctx.rotate((rot * Math.PI) / 180);
          ctx.translate(-(rect.x + rect.w / 2), -(rect.y + rect.h / 2));
        }
        spec.renderExport(ctx, w, rect, renderCtx, scale);
        ctx.restore();
      }
      return out;
    }

    notifyParent(reason = 'change') {
      try {
        window.parent.postMessage({
          type: 'metplot_figure_state',
          reason,
          active: this.active,
          editMode: this.editMode,
          selectedId: this.selectedId,
          layout: this.layout,
        }, '*');
      } catch (e) {
      }
    }
  }

  window.MetPlotFigureBuilder = new FigureBuilderController();
})();
