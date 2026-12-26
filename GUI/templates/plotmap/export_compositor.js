// ---------------- 10. Export Compositor (OSM + Multi-Layer WebGL + Wind + Labels + HUD) ----------------
function waitForTiles(timeoutMs = 2500) {
  return new Promise((resolve) => {
    let done = false;
    const finish = () => { if (!done) { done = true; resolve(); } };
    if (projState.mode !== 'mercator') { setTimeout(finish, 60); return; }
    try {
      if (glMap.loaded() && glMap.areTilesLoaded()) {
        glMap.triggerRepaint();
        setTimeout(finish, 80);
        return;
      }
      glMap.once('idle', () => setTimeout(finish, 80));
    } catch (e) {
      setTimeout(finish, 120);
      return;
    }
    setTimeout(finish, timeoutMs);
  });
}

let dataBoxOnly = false;

function getBboxPixelRect(bbox, W, H) {
  if (!Array.isArray(bbox) || bbox.length !== 4) return null;
  const [top, bottom, left, right] = bbox;
  if (projState.mode === 'mercator') {
    const nw = map.latLngToContainerPoint([top, left]);
    const se = map.latLngToContainerPoint([bottom, right]);
    const x0 = Math.max(0, Math.round(Math.min(nw.x, se.x)));
    const y0 = Math.max(0, Math.round(Math.min(nw.y, se.y)));
    const x1 = Math.min(W, Math.round(Math.max(nw.x, se.x)));
    const y1 = Math.min(H, Math.round(Math.max(nw.y, se.y)));
    if (x1 - x0 < 8 || y1 - y0 < 8) return null;
    return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
  }
  return null;
}

function getDataPixelRect(W, H) {
  const first = layers.find(l => l.hasData && l.meta);
  if (!first) return null;
  const m = first.meta;
  if (projState.mode === 'mercator') {
    return getBboxPixelRect([m.latMax, m.latMin, m.lonMin, m.lonMax], W, H);
  }
  let minX = W, minY = H, maxX = 0, maxY = 0, any = false;
  for (let i = 0; i <= 12; i++) {
    const la = m.latMin + (m.latMax - m.latMin) * (i / 12);
    for (let j = 0; j <= 12; j++) {
      const lo = m.lonMin + (m.lonMax - m.lonMin) * (j / 12);
      const p = projectLatLon(la, lo, W, H);
      if (p) {
        any = true;
        if (p[0] < minX) minX = p[0];
        if (p[0] > maxX) maxX = p[0];
        if (p[1] < minY) minY = p[1];
        if (p[1] > maxY) maxY = p[1];
      }
    }
  }
  if (!any) return null;
  const x0 = Math.max(0, Math.floor(minX)), y0 = Math.max(0, Math.floor(minY));
  const x1 = Math.min(W, Math.ceil(maxX)), y1 = Math.min(H, Math.ceil(maxY));
  if (x1 - x0 < 8 || y1 - y0 < 8) return null;
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}

function setDataBoxOnly(enabled) {
  dataBoxOnly = Boolean(enabled);
  const first = layers.find(l => l.hasData && l.meta);
  if (dataBoxOnly && first && projState.mode === 'mercator') {
    const m = first.meta;
    const b = [[m.latMin, m.lonMin], [m.latMax, m.lonMax]];
    map.fitBounds(b, { animate: false, padding: [0, 0] });
    map.setMaxBounds(b);
  } else if (!dataBoxOnly) {
    map.setMaxBounds(null);
  }
  render();
}

let exportViewportSaved = null;

function setExportViewport(targetW, targetH, bbox = null) {
  const W = Math.max(0, Math.round(Number(targetW || 0)));
  const H = Math.max(0, Math.round(Number(targetH || 0)));
  const hasBbox = Array.isArray(bbox) && bbox.length === 4;
  if ((W < 64 || H < 64) && !hasBbox) return null;
  const mapEl = document.getElementById('map');
  const curBounds = map.getBounds();
  exportViewportSaved = {
    styleW: mapEl.style.width,
    styleH: mapEl.style.height,
    stylePos: mapEl.style.position,
    bounds: curBounds,
    origCssW: Math.max(1, mapEl.clientWidth || 1),
    origCssH: Math.max(1, mapEl.clientHeight || 1),
    cW: canvas.width,
    cH: canvas.height,
    cStyleW: canvas.style.width,
    cStyleH: canvas.style.height,
    targetW: W,
    targetH: H,
  };
  const resize = W >= 64 && H >= 64;
  if (projState.mode === 'mercator') {
    if (resize) {
      mapEl.style.position = 'fixed';
      mapEl.style.width = W + 'px';
      mapEl.style.height = H + 'px';
      map.invalidateSize({ animate: false });
    }
    if (hasBbox) {
      const [top, bottom, left, right] = bbox;
      map.fitBounds([[bottom, left], [top, right]], { animate: false, padding: [0, 0] });
    } else if (resize) {
      map.fitBounds(curBounds, { animate: false, padding: [0, 0] });
    }
  }
  if (resize) {
    canvas.width = W;
    canvas.height = H;
    if (gl) gl.viewport(0, 0, W, H);
  }
  return { width: canvas.width, height: canvas.height };
}

function restoreExportViewport() {
  if (!exportViewportSaved) return;
  const s = exportViewportSaved;
  exportViewportSaved = null;
  const mapEl = document.getElementById('map');
  mapEl.style.width = s.styleW;
  mapEl.style.height = s.styleH;
  mapEl.style.position = s.stylePos;
  canvas.style.width = s.cStyleW;
  canvas.style.height = s.cStyleH;
  map.invalidateSize({ animate: false });
  if (projState.mode === 'mercator' && s.bounds) {
    map.fitBounds(s.bounds, { animate: false, padding: [0, 0] });
  }
  resizeCanvases();
  render();
}

let _expOffCanvas = null;
let _expCropCanvas = null;
let _expDockCanvas = null;
let releaseExportTimer = null;

function releaseExportCanvasesSoon() {
  clearTimeout(releaseExportTimer);
  releaseExportTimer = setTimeout(() => {
    if (exportingFrames) return;
    for (const cv of [_expOffCanvas, _expCropCanvas, _expDockCanvas]) {
      if (cv) cv.width = cv.height = 0;
    }
    _expOffCanvas = _expCropCanvas = _expDockCanvas = null;
  }, 3000);
}

function _reuseExportCanvas(cur, w, h) {
  const cv = cur || document.createElement('canvas');
  if (cv.width !== w) cv.width = w;
  if (cv.height !== h) cv.height = h;
  return cv;
}

async function compositeFrameToBlob(includeHud, cropDataOnly = false, cropBbox = null, hudScaleMult = 1.0, mimeType = 'image/png', quality = 0.95) {
  const alreadyExporting = exportingFrames;
  exportingFrames = true;
  try {
    if (!alreadyExporting && layers.some(l => l.visible && l.meta &&
        (l.meta.stride > 1 || l.meta.crop || l.windA?.some(f => f.meta.stride > 1 || f.meta.crop)))) {
      await loadAllLayersAtTime(currentT, false, true);
    }
    if (spaghettiState.enabled && spaghettiState.varKey) {
      await refreshSpaghetti();
      if (!spaghettiState.data) throw new Error('Ensemble contours unavailable for the selected time');
    }
    return await capturePlotFrame(includeHud, cropDataOnly, cropBbox, hudScaleMult, mimeType, quality);
  } finally {
    exportingFrames = alreadyExporting;
    if (!alreadyExporting) releaseExportCanvasesSoon();
    if (!alreadyExporting && !exportViewportSaved) render();
  }
}

async function capturePlotFrame(includeHud, cropDataOnly, cropBbox, hudScaleMult = 1.0, mimeType = 'image/png', quality = 0.95) {
  const fbActive = Boolean(window.MetPlotFigureBuilder && window.MetPlotFigureBuilder.isActive());
  if (fbActive) {
    await window.MetPlotFigureBuilder.evaluateLabelsNow();
  }
  const mapEl = document.getElementById('map');
  const mapRect = mapEl.getBoundingClientRect();
  const hasExpSize = Boolean(exportViewportSaved && exportViewportSaved.targetW > 0 && exportViewportSaved.targetH > 0);
  const snapDpr = hasExpSize ? 1.0 : Math.min(2.0, Math.max(1.0, window.devicePixelRatio || 1));
  const W = hasExpSize ? exportViewportSaved.targetW : Math.max(2, Math.round(mapRect.width * snapDpr));
  const H = hasExpSize ? exportViewportSaved.targetH : Math.max(2, Math.round(mapRect.height * snapDpr));
  const isLight = (projState.theme === 'light' && projState.mode !== 'mercator');

  const off = _expOffCanvas = _reuseExportCanvas(_expOffCanvas, W, H);
  const ctx = off.getContext('2d');

  ctx.fillStyle = _projBgColor();
  ctx.fillRect(0, 0, W, H);

  // 1. MapLibre GL GPU basemap + overlays (Mercator mode only)
  if (projState.mode === 'mercator') {
    try {
      glMap.triggerRepaint();
      const mlCanvas = glMap.getCanvas();
      if (mlCanvas && mlCanvas.width > 0 && mlCanvas.height > 0) {
        ctx.drawImage(mlCanvas, 0, 0, W, H);
      }
    } catch (e) {}
  }

  // 2. All scalar/contour layers (rendered at exact target W x H!)
  render(true, hasExpSize ? W : null, hasExpSize ? H : null);
  ctx.save();
  if (renderQuality.blendMode === 'multiply' || renderQuality.blendMode === 'screen') {
    ctx.globalCompositeOperation = renderQuality.blendMode;
  }
  ctx.drawImage(canvas, 0, 0, W, H);
  ctx.restore();

  // 3. Wind vectors + borders + custom map labels (drawn directly at crisp target W x H)
  renderOverlay(ctx, W, H);

  // 3b. Crop map+data to chosen box or data box BEFORE drawing HUD so Title/Colorbar stay inside!
  let finalCanvas = off;
  let outW = W, outH = H;
  const cropRect = cropBbox ? getBboxPixelRect(cropBbox, W, H) : ((cropDataOnly || dataBoxOnly) ? getDataPixelRect(W, H) : null);
  if (cropRect && cropRect.w >= 16 && cropRect.h >= 16) {
    outW = Math.max(2, cropRect.w - (cropRect.w % 2));
    outH = Math.max(2, cropRect.h - (cropRect.h % 2));
    const c2 = _expCropCanvas = _reuseExportCanvas(_expCropCanvas, outW, outH);
    c2.getContext('2d').drawImage(off, cropRect.x, cropRect.y, outW, outH, 0, 0, outW, outH);
    finalCanvas = c2;
  }

  const diagScale = Math.hypot(outW, outH) / 1180;
  const widthCap = outW / 680;
  const userHudMult = Math.max(0.5, Math.min(2.5, Number(hudScaleMult || 1.0)));
  const hudScale = Math.max(0.85, Math.min(3.2, Math.min(diagScale, widthCap) * userHudMult));
  const dockBottom = Boolean(includeHud && !fbActive && hudConfig.showColorbar && hudConfig.colorbarPos === 'dock-bottom');
  const extraH = dockBottom ? Math.round(74 * hudScale) : 0;
  if (extraH > 0) {
    const c3 = _expDockCanvas = _reuseExportCanvas(_expDockCanvas, outW, outH + extraH);
    const c3ctx = c3.getContext('2d');
    c3ctx.fillStyle = _projBgColor();
    c3ctx.fillRect(0, 0, outW, outH + extraH);
    c3ctx.drawImage(finalCanvas, 0, 0);
    finalCanvas = c3;
  }
  const fctx = finalCanvas.getContext('2d');

  if (includeHud && !fbActive) {
    const pad = Math.round(16 * hudScale);
    const boxRadius = Math.round(8 * hudScale);
    fctx.lineWidth = Math.max(1, hudScale);
    if (hudConfig.showTitle) {
      const titleText = document.getElementById('hud-var-title').textContent || '';
      const subText = document.getElementById('hud-time-sub').textContent || '';
      if (titleText) {
        const f1 = Math.round(16 * hudScale);
        const f2 = Math.round(12.5 * hudScale);
        const maxBoxW = Math.max(160, outW - pad * 2);
        const innerPad = Math.round(14 * hudScale);

        const fitText = (txt, fontPx, bold) => {
          fctx.font = `${bold ? 'bold ' : ''}${fontPx}px "Segoe UI", sans-serif`;
          let s = txt;
          const maxTW = maxBoxW - innerPad * 2;
          while (s.length > 4 && fctx.measureText(s).width > maxTW) {
            s = s.slice(0, -2) + '…';
          }
          return { text: s, w: fctx.measureText(s).width };
        };
        const t1 = fitText(titleText, f1, true);
        const t2 = subText ? fitText(subText, f2, false) : { text: '', w: 0 };
        const boxW = Math.min(maxBoxW, Math.max(t1.w, t2.w) + innerPad * 2);
        const boxH = t2.text ? Math.round(54 * hudScale) : Math.round(36 * hudScale);

        fctx.fillStyle = isLight ? 'rgba(248, 250, 252, 0.90)' : 'rgba(18, 18, 24, 0.84)';
        fctx.beginPath(); fctx.roundRect(pad, pad, boxW, boxH, boxRadius); fctx.fill();
        fctx.strokeStyle = isLight ? 'rgba(15, 23, 42, 0.14)' : 'rgba(255,255,255,0.18)'; fctx.stroke();

        fctx.fillStyle = isLight ? '#0f172a' : '#f3f4f6';
        fctx.font = `bold ${f1}px "Segoe UI", sans-serif`;
        fctx.fillText(t1.text, pad + innerPad, pad + Math.round(22 * hudScale));
        if (t2.text) {
          fctx.fillStyle = isLight ? '#475569' : '#cbd5e1';
          fctx.font = `${f2}px "Segoe UI", sans-serif`;
          fctx.fillText(t2.text, pad + innerPad, pad + Math.round(43 * hudScale));
        }
      }
    }

    if (hudConfig.watermark && hudConfig.watermark.trim()) {
      fctx.font = `bold ${Math.round(13 * hudScale)}px "Segoe UI", sans-serif`;
      fctx.fillStyle = isLight ? 'rgba(15, 23, 42, 0.65)' : 'rgba(255, 255, 255, 0.72)';
      fctx.fillText(hudConfig.watermark.trim(), pad, outH - Math.round(14 * hudScale));
    }

    const primary = getPrimaryScalarLayer();
    if (primary && hudConfig.showColorbar) {
      const barW = Math.min(Math.round(310 * hudScale), Math.max(160, outW - pad * 4));
      const cbW = barW + Math.round(26 * hudScale);
      const cbH = Math.round(62 * hudScale);
      let cbX = outW - cbW - pad, cbY = outH - cbH - pad;
      if (hudConfig.colorbarPos === 'dock-bottom') {
        cbX = Math.round((outW - cbW) / 2);
        cbY = outH + Math.round(6 * hudScale);
      } else if (hudConfig.colorbarPos === 'bottom-center') {
        cbX = Math.round((outW - cbW) / 2);
        cbY = outH - cbH - pad;
      } else if (hudConfig.colorbarPos === 'top-right') {
        cbX = outW - cbW - pad;
        cbY = pad;
      }
      if (!dockBottom) {
        fctx.fillStyle = isLight ? 'rgba(248, 250, 252, 0.90)' : 'rgba(18, 18, 24, 0.86)';
        fctx.beginPath(); fctx.roundRect(cbX, cbY, cbW, cbH, boxRadius); fctx.fill();
        fctx.strokeStyle = isLight ? 'rgba(15, 23, 42, 0.14)' : 'rgba(255,255,255,0.18)'; fctx.stroke();
      }

      const cbTitle = document.getElementById('colorbar-title').textContent;
      fctx.fillStyle = isLight ? '#0f172a' : '#e2e8f0';
      fctx.font = `600 ${Math.round(12 * hudScale)}px "Segoe UI", sans-serif`;
      fctx.textAlign = 'center';
      fctx.fillText(cbTitle, cbX + cbW / 2, cbY + Math.round(16 * hudScale));

      const barX = cbX + Math.round(13 * hudScale);
      const barY = cbY + Math.round(23 * hudScale);
      const barH = Math.round(16 * hudScale);
      fctx.drawImage(document.getElementById('colorbar-canvas'), barX, barY, barW, barH);

      fctx.fillStyle = isLight ? '#334155' : '#e2e8f0';
      fctx.font = `${Math.round(11.5 * hudScale)}px "Segoe UI", sans-serif`;
      const span = primary.vmax - primary.vmin;
      for (let i = 0; i < 5; i++) {
        const tx = barX + (barW * i) / 4;
        fctx.textAlign = i === 0 ? 'left' : (i === 4 ? 'right' : 'center');
        fctx.fillText(formatNum(primary.vmin + span * (i / 4)), tx, cbY + Math.round(53 * hudScale));
      }
      fctx.textAlign = 'left';
    }
    fctx.lineWidth = 1;
  }

  if (fbActive) {
    finalCanvas = window.MetPlotFigureBuilder.compositeFigureCanvas(finalCanvas, false);
  }

  const encMime = mimeType === 'image/jpeg' ? 'image/jpeg' : 'image/png';
  return new Promise((resolve) => finalCanvas.toBlob(resolve, encMime, encMime === 'image/jpeg' ? quality : undefined));
}

let smoothBeforeExport = null;

function beginFrameExport(subframes) {
  if (exportingFrames) throw new Error('Frame export already in progress');
  setPlayback({ playing: false, restoreQuality: false });
  mirrorTime = null;
  smoothBeforeExport = playback.smooth;
  playback.smooth = subframes > 1;
  exportingFrames = true;
}

function finishFrameExport() {
  exportStreamTimeSec = null;
  exportingFrames = false;
  playback.smooth = smoothBeforeExport;
  smoothBeforeExport = null;
  releaseExportCanvasesSoon();
  if (exportViewportSaved) restoreExportViewport();
  else render();
}

async function runExport(opts) {
  const subframes = Math.max(1, Math.round(opts.subframes || 1));
  const exportFps = Math.max(1, Number(opts.fps || 24));
  let frameNum = 0;
  const inFlight = [];
  beginFrameExport(subframes);
  regionBounds = null;

  try {
    if (opts.exportWidth && opts.exportHeight) {
      setExportViewport(opts.exportWidth, opts.exportHeight);
    }
    if (opts.bbox && opts.bbox.length === 4) {
      const [top, bottom, left, right] = opts.bbox;
      map.fitBounds([[bottom, left], [top, right]], { animate: false, padding: [0, 0] });
      await waitForTiles(3000);
    } else {
      await waitForTiles(1400);
    }
    for (let t = opts.startIdx; t <= opts.endIdx; t++) {
      const kMax = (t < opts.endIdx) ? subframes : 1;
      for (let k = 0; k < kMax; k++) {
        exportStreamTimeSec = frameNum / exportFps;
        await loadAllLayersAtTime(t + (k / subframes), false, true);
        if (trajFollowCam && projState.mode === 'mercator') {
          await waitForTiles(450);
        }
        const blob = await compositeFrameToBlob(
          opts.includeHud,
          Boolean(opts.cropDataOnly),
          opts.bbox || null,
          Number(opts.hudScale || 1.0),
          'image/jpeg',
          0.95
        );
        const idxNow = frameNum++;
        const uploadP = fetch(
          `/api/plot/export/frame?sid=${encodeURIComponent(opts.sessionId)}&idx=${idxNow}`,
          { method: 'POST', body: blob }
        ).then((resp) => {
          if (!resp.ok) throw new Error('Failed to upload export frame');
        });
        inFlight.push(uploadP);
        if (inFlight.length >= 3) {
          await inFlight.shift();
        }
      }
    }
    await Promise.all(inFlight);
  } finally {
    await Promise.allSettled(inFlight);
    finishFrameExport();
  }
  return frameNum;
}

// ---------------- 10b. Flexible Scrollable Panel Grid Renderer ----------------
let panelGridActive = false;
let panelGridGen = 0;
let panelGridConfig = null; // { panelSpecs, opts, cardCanvases, tileW, tileH, savedDims, savedT }
let panelGridPlayTimer = null;
let lastPanelGridData = null; // { cols, panels: [{ title, canvas }], gridTitle, primary }

const pgOverlay = document.getElementById('panel-grid-overlay');
const pgScroll = document.getElementById('panel-grid-scroll');
const pgContainer = document.getElementById('panel-grid-container');
const pgTitleEl = document.getElementById('panel-grid-title');
const pgStatusEl = document.getElementById('panel-grid-status');
const pgZoomLbl = document.getElementById('pg-zoom-lbl');
const pgFooterEl = document.getElementById('panel-grid-footer');
const pgCbTitleEl = document.getElementById('pg-cb-title');
const pgCbCanvas = document.getElementById('pg-cb-canvas');
const pgCbTicksEl = document.getElementById('pg-cb-ticks');

let pgZoom = 1.0;

function applyPanelGridZoom(z) {
  pgZoom = Math.max(0.25, Math.min(2.5, Number(z) || 1.0));
  pgContainer.style.zoom = String(pgZoom);
  pgZoomLbl.textContent = `${Math.round(pgZoom * 100)}%`;
}

function fitAllPanelsOnScreen() {
  if (!panelGridConfig || !panelGridConfig.panelSpecs.length) return;
  const n = panelGridConfig.panelSpecs.length;
  const availW = Math.max(300, pgScroll.clientWidth - 28);
  const availH = Math.max(200, pgScroll.clientHeight - 28);
  const aspect = (panelGridConfig.tileH && panelGridConfig.tileW)
    ? (panelGridConfig.tileH / panelGridConfig.tileW) : 0.62;
  const gap = 8;
  const hdrH = 24;

  // Find column count that maximizes panel size while fitting ALL panels inside availW × availH
  let bestCols = 1;
  let bestPanelW = 0;
  for (let c = 1; c <= n; c++) {
    const r = Math.ceil(n / c);
    const maxWByWidth = (availW - gap * (c - 1)) / c;
    const maxHByHeight = (availH - gap * (r - 1)) / r - hdrH;
    const maxWByHeight = maxHByHeight / aspect;
    const pw = Math.min(maxWByWidth, maxWByHeight);
    if (pw > bestPanelW) {
      bestPanelW = pw;
      bestCols = c;
    }
  }
  const finalW = Math.max(80, Math.floor(bestPanelW));
  pgContainer.style.gap = `${gap}px`;
  pgContainer.style.gridTemplateColumns = `repeat(${bestCols}, ${finalW}px)`;
  pgContainer.style.justifyContent = 'center';
  applyPanelGridZoom(1.0);
  if (lastPanelGridData) {
    lastPanelGridData.cols = bestCols;
  }
}

document.getElementById('pg-zoom-out').addEventListener('click', () => applyPanelGridZoom(pgZoom - 0.15));
document.getElementById('pg-zoom-in').addEventListener('click', () => applyPanelGridZoom(pgZoom + 0.15));
document.getElementById('pg-fit-all').addEventListener('click', fitAllPanelsOnScreen);
pgScroll.addEventListener('wheel', (e) => {
  if (e.ctrlKey) {
    e.preventDefault();
    e.stopPropagation();
    const step = e.deltaY < 0 ? 0.1 : -0.1;
    applyPanelGridZoom(pgZoom + step);
  }
}, { passive: false });

function stopPanelGridPlayback() {
  if (panelGridPlayTimer) {
    clearTimeout(panelGridPlayTimer);
    panelGridPlayTimer = null;
  }
}

function closePanelGrid() {
  if (panelGridActive && playback.playing) {
    playback.playing = false;
    window.parent.postMessage({ type: 'metplot_playback_ended', t: currentT }, '*');
  }
  panelGridActive = false;
  panelGridGen++;
  stopPanelGridPlayback();
  pgOverlay.classList.remove('open');
  pgContainer.replaceChildren();
  lastPanelGridData = null;
  if (panelGridConfig) {
    const cfg = panelGridConfig;
    panelGridConfig = null;
    for (const tile of cfg.cardCanvases) tile.width = tile.height = 0;
    loadAllLayersAtTime(currentT, false);
  }
}

document.getElementById('pg-close-btn').addEventListener('click', closePanelGrid);
document.getElementById('pg-export-btn').addEventListener('click', () => {
  window.parent.postMessage({ type: 'metplot_panel_export_png' }, '*');
});
document.getElementById('pg-export-vid-btn').addEventListener('click', () => {
  window.parent.postMessage({ type: 'metplot_panel_export_video' }, '*');
});

function drawPanelSharedColorbar(primary) {
  if (!primary || primary.type !== 'scalar') {
    pgFooterEl.style.display = 'none';
    return;
  }
  pgFooterEl.style.display = 'flex';
  const unitStr = primary.displayUnit ? ` (${primary.displayUnit})` : '';
  pgCbTitleEl.textContent = `${primary.customName || primary.varKey}${unitStr}`;
  const ctx = pgCbCanvas.getContext('2d');
  const w = pgCbCanvas.width, h = pgCbCanvas.height;
  const grad = ctx.createLinearGradient(0, 0, w, 0);
  const stops = primary.cmapStops || [[0, 0, 0, 255], [1, 255, 0, 0]];
  for (const s of stops) {
    grad.addColorStop(Math.max(0, Math.min(1, s[0])), `rgb(${s[1]},${s[2]},${s[3]})`);
  }
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);
  const span = primary.vmax - primary.vmin;
  pgCbTicksEl.innerHTML = '';
  for (let i = 0; i <= 4; i++) {
    const sp = document.createElement('span');
    sp.textContent = formatNum(primary.vmin + span * (i / 4));
    pgCbTicksEl.appendChild(sp);
  }
}

function buildPanelGridCanvas() {
  if (!lastPanelGridData || !lastPanelGridData.panels.length) return null;
  const { cols, panels, gridTitle, primary } = lastPanelGridData;
  const n = panels.length;
  const actualCols = Math.max(1, Math.min(cols, n));
  const rows = Math.ceil(n / actualCols);
  const pw = panels[0].canvas.width;
  const ph = panels[0].canvas.height;
  const hdrH = 26;
  const pad = 12;
  const topBannerH = 38;
  const cbH = (primary && primary.type === 'scalar') ? 54 : 0;

  // Ensure even dimensions for H.264/MP4 compatibility
  let totalW = pad + actualCols * (pw + pad);
  let totalH = topBannerH + pad + rows * (ph + hdrH + pad) + cbH;
  if (totalW % 2 !== 0) totalW += 1;
  if (totalH % 2 !== 0) totalH += 1;

  const out = document.createElement('canvas');
  out.width = totalW;
  out.height = totalH;
  const ctx = out.getContext('2d');
  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, totalW, totalH);

  // Top title
  ctx.fillStyle = '#f8fafc';
  ctx.font = 'bold 18px system-ui, sans-serif';
  ctx.fillText(gridTitle || 'MetPlot Panel Grid', pad, 26);

  for (let idx = 0; idx < n; idx++) {
    const r = Math.floor(idx / actualCols);
    const c = idx % actualCols;
    const x = pad + c * (pw + pad);
    const y = topBannerH + pad + r * (ph + hdrH + pad);
    ctx.fillStyle = '#111827';
    ctx.fillRect(x, y, pw, hdrH + ph);
    ctx.strokeStyle = '#334155';
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, pw - 1, hdrH + ph - 1);
    ctx.fillStyle = '#e2e8f0';
    ctx.font = '600 13px system-ui, sans-serif';
    ctx.fillText(panels[idx].title, x + 8, y + 18, pw - 16);
    ctx.drawImage(panels[idx].canvas, x, y + hdrH, pw, ph);
  }

  if (cbH > 0 && primary) {
    const cbW = Math.min(440, totalW - 40);
    const cbX = Math.round((totalW - cbW) / 2);
    const cbY = totalH - cbH + 14;
    const grad = ctx.createLinearGradient(cbX, 0, cbX + cbW, 0);
    for (const s of (primary.cmapStops || [[0, 0, 0, 255], [1, 255, 0, 0]])) {
      grad.addColorStop(Math.max(0, Math.min(1, s[0])), `rgb(${s[1]},${s[2]},${s[3]})`);
    }
    ctx.fillStyle = grad;
    ctx.fillRect(cbX, cbY, cbW, 14);
    ctx.strokeStyle = 'rgba(255,255,255,0.3)';
    ctx.strokeRect(cbX, cbY, cbW, 14);
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '11px system-ui, sans-serif';
    const span = primary.vmax - primary.vmin;
    for (let i = 0; i <= 4; i++) {
      ctx.textAlign = i === 0 ? 'left' : (i === 4 ? 'right' : 'center');
      ctx.fillText(formatNum(primary.vmin + span * (i / 4)), cbX + cbW * (i / 4), cbY + 30);
    }
    ctx.textAlign = 'left';
  }
  if (window.MetPlotFigureBuilder && window.MetPlotFigureBuilder.isActive()) {
    return window.MetPlotFigureBuilder.compositeFigureCanvas(out, true);
  }
  return out;
}

async function uploadPanelGridPng(saveUrl) {
  const out = buildPanelGridCanvas();
  if (!out) return false;
  const blob = await new Promise((resolve) => out.toBlob(resolve, 'image/png'));
  const resp = await fetch(saveUrl, { method: 'POST', body: blob });
  if (!resp.ok) throw new Error('Failed to save panel grid PNG');
  return true;
}

async function exportPanelGridVideo(opts) {
  if (!panelGridActive || !panelGridConfig) throw new Error('Panel grid is not open');
  stopPanelGridPlayback();
  playback.playing = false;
  let frameNum = 0;
  for (let t = opts.startIdx; t <= opts.endIdx; t++) {
    await renderPanelGridPass(t);
    const out = buildPanelGridCanvas();
    if (!out) throw new Error('Panel grid canvas unavailable');
    const blob = await new Promise((resolve) => out.toBlob(resolve, 'image/png'));
    const resp = await fetch(
      `/api/plot/export/frame?sid=${encodeURIComponent(opts.sessionId)}&idx=${frameNum}`,
      { method: 'POST', body: blob }
    );
    if (!resp.ok) throw new Error('Failed to upload panel grid frame');
    frameNum++;
  }
  return frameNum;
}

function snapshotBasemapCanvas(tileW, tileH) {
  const snap = document.createElement('canvas');
  snap.width = tileW;
  snap.height = tileH;
  const ctx = snap.getContext('2d');
  if (projState.mode !== 'mercator') {
    ctx.fillStyle = _projBgColor();
    ctx.fillRect(0, 0, tileW, tileH);
    return snap;
  }
  ctx.fillStyle = '#1a1d24';
  ctx.fillRect(0, 0, tileW, tileH);
  try {
    glMap.triggerRepaint();
    const mlCanvas = glMap.getCanvas();
    if (mlCanvas && mlCanvas.width > 0 && mlCanvas.height > 0) {
      ctx.drawImage(mlCanvas, 0, 0, tileW, tileH);
    }
  } catch (e) {}
  return snap;
}

function snapshotStaticOverlayCanvas(W, H) {
  if (!vectorBorders.enabled && !mapLabels.length && projState.mode === 'mercator') return null;
  const off = document.createElement('canvas');
  off.width = W;
  off.height = H;
  const ctx = off.getContext('2d');
  const size = map.getSize();
  const srcW = Math.max(1, size.x);
  const srcH = Math.max(1, size.y);
  ctx.save();
  ctx.scale(W / srcW, H / srcH);
  renderOverlay(ctx, srcW, srcH, 'static');
  ctx.restore();
  return off;
}

async function renderPanelGridPass(overrideTimeIdx = null) {
  if (!panelGridActive || !panelGridConfig || !layers.length) return null;
  const myGen = ++panelGridGen;
  const cfg = panelGridConfig;
  const { panelSpecs, opts, cardCanvases, cardHeaders, tileW, tileH, savedDims, basemapSnap, staticOvSnap } = cfg;
  const liveTime = Boolean(opts.liveTime);
  const timesList = opts.timesList || [];
  const activeT = (overrideTimeIdx !== null)
    ? Math.max(0, Math.min(numTimes - 1, Math.round(overrideTimeIdx)))
    : Math.max(0, Math.min(numTimes - 1, Math.round(currentT)));

  if (liveTime && overrideTimeIdx !== null) {
    currentT = activeT;
  }

  const tLabel = timesList[activeT] || `Step ${activeT + 1}`;
  const titleNow = liveTime
    ? `${opts.baseTitle || 'Panel Grid'} — ${opts.dimName || 'Dim'} Panels @ ${tLabel}`
    : (opts.gridTitle || 'Panel Grid');
  pgTitleEl.textContent = titleNow;
  pgStatusEl.textContent = `Loading ${panelSpecs.length} panels...`;

  const primary = layers.find(l => l.id === activeLayerId && l.visible) || layers.find(l => l.visible && l.type === 'scalar') || layers[0];
  drawPanelSharedColorbar(primary);

  const sources = frameSources(false, true);
  const dimsByLayer = new Map(savedDims.map(item => [item.id, item.dimIndices]));
  const hasDynOverlay = spaghettiState.enabled || layers.some(
    l => l.visible && (l.type === 'wind' || l.type === 'trajectory' || l.showContourLabels || l.showHL)
  );
  const renderedPanels = [];

  const mapSize = map.getSize();
  const srcW = Math.max(1, mapSize.x);
  const srcH = Math.max(1, mapSize.y);
  for (let i = 0; i < panelSpecs.length; i++) {
    const spec = panelSpecs[i];
    let panelT = Number(spec.timeIdx || 0);
    if (liveTime) {
      panelT = activeT;
    } else if (overrideTimeIdx !== null && opts.anchorTimeIdx !== undefined) {
      const delta = activeT - Number(opts.anchorTimeIdx || 0);
      panelT = Math.max(0, Math.min(numTimes - 1, panelT + delta));
    }
    const plan = planStep(sources.map(source => ({
      ...source, dims: { ...dimsByLayer.get(source.layer.id), ...spec.dimOverrides },
    })), panelT, panelT);
    let entries;
    try {
      entries = await fetchPlannedFrames(plan);
    } catch (error) {
      if (!panelGridActive || myGen !== panelGridGen) return null;
      throw error;
    }
    if (!panelGridActive || myGen !== panelGridGen) return null;
    applyStep(plan, entries, 0);

    render(true);

    const ctx = cardCanvases[i].getContext('2d');
    ctx.drawImage(basemapSnap, 0, 0, tileW, tileH);
    ctx.save();
    if (renderQuality.blendMode === 'multiply' || renderQuality.blendMode === 'screen') {
      ctx.globalCompositeOperation = renderQuality.blendMode;
    }
    ctx.drawImage(canvas, 0, 0, tileW, tileH);
    ctx.restore();
    if (staticOvSnap) {
      ctx.drawImage(staticOvSnap, 0, 0, tileW, tileH);
    }
    if (hasDynOverlay) {
      ctx.save();
      ctx.scale(tileW / srcW, tileH / srcH);
      renderOverlay(ctx, srcW, srcH, 'dynamic');
      ctx.restore();
    }

    if (!liveTime && overrideTimeIdx !== null && opts.anchorTimeIdx !== undefined && cardHeaders[i]) {
      const pLbl = timesList[panelT] || `Step ${panelT + 1}`;
      cardHeaders[i].textContent = spec.dimPrefix ? `${spec.dimPrefix} • ${pLbl}` : `[${panelT + 1}] ${pLbl}`;
    }
    const cardTitle = cardHeaders[i] ? cardHeaders[i].textContent : (spec.title || `Panel ${i + 1}`);
    renderedPanels.push({ title: cardTitle, canvas: cardCanvases[i] });
  }

  const requestedCols = Number(opts.cols || 0);
  const minW = Math.max(200, Math.round(opts.minPanelWidth || 340));
  const computedCols = lastPanelGridData?.cols || requestedCols ||
    Math.max(1, Math.floor((pgContainer.clientWidth || 1200) / (minW + 10)));
  lastPanelGridData = { cols: computedCols, panels: renderedPanels, gridTitle: titleNow, primary };
  pgStatusEl.textContent = `${renderedPanels.length} panels ready — scrub bottom time bar to update live`;
  return { timeLabel: tLabel, count: renderedPanels.length };
}

async function renderPanelGrid(panelSpecs, opts = {}) {
  if (!panelSpecs || !panelSpecs.length || !layers.length) return 0;
  setPlayback({ playing: false, restoreQuality: false });
  stopPanelGridPlayback();

  const minW = Math.max(200, Math.round(opts.minPanelWidth || 340));
  const qScale = Math.max(1.0, Math.min(3.5, Number(opts.qualityScale || 1.8)));
  const requestedCols = Number(opts.cols || 0);
  const mapRect = document.getElementById('map').getBoundingClientRect();
  const aspect = (mapRect.height > 40 && mapRect.width > 40) ? (mapRect.height / mapRect.width) : 0.62;
  const tileW = Math.max(420, Math.min(1600, Math.round(minW * qScale)));
  const tileH = Math.max(240, Math.round(tileW * aspect));

  pgContainer.innerHTML = '';
  if (requestedCols > 0) {
    pgContainer.style.gridTemplateColumns = `repeat(${requestedCols}, minmax(${minW}px, 1fr))`;
  } else {
    pgContainer.style.gridTemplateColumns = `repeat(auto-fill, minmax(${minW}px, 1fr))`;
  }

  const savedDims = layers.map(l => ({ id: l.id, dimIndices: { ...(l.dimIndices || {}) } }));
  const cardCanvases = [];
  const cardHeaders = [];
  for (const spec of panelSpecs) {
    const card = document.createElement('div');
    card.className = 'pg-card';
    const hdr = document.createElement('div');
    hdr.className = 'pg-card-hdr';
    hdr.textContent = spec.title || 'Panel';
    const cv = document.createElement('canvas');
    cv.width = tileW;
    cv.height = tileH;
    card.appendChild(hdr);
    card.appendChild(cv);
    pgContainer.appendChild(card);
    cardHeaders.push(hdr);
    cardCanvases.push(cv);
  }

  await waitForTiles(800);
  const basemapSnap = snapshotBasemapCanvas(tileW, tileH);
  const staticOvSnap = snapshotStaticOverlayCanvas(tileW, tileH);

  lastPanelGridData = null;
  panelGridConfig = { panelSpecs, opts, cardCanvases, cardHeaders, tileW, tileH, savedDims, basemapSnap, staticOvSnap };
  panelGridActive = true;
  pgContainer.style.justifyContent = '';
  pgContainer.style.gap = '10px';
  applyPanelGridZoom(1.0);
  pgOverlay.classList.add('open');

  if (opts.fitAll) {
    fitAllPanelsOnScreen();
  }

  const res = await renderPanelGridPass(null);
  return res ? res.count : 0;
}

function schedulePanelGridPlayStep() {
  stopPanelGridPlayback();
  if (!panelGridActive || !playback.playing || numTimes <= 1) return;
  const delayMs = Math.max(120, Math.round(1000 / Math.max(0.25, playback.stepsPerSec || 2)));
  panelGridPlayTimer = setTimeout(async () => {
    if (!panelGridActive || !playback.playing) return;
    const nextT = (Math.round(currentT) + 1) % numTimes;
    currentT = nextT;
    const res = await renderPanelGridPass(nextT);
    if (res && panelGridActive) {
      window.parent.postMessage({
        type: 'metplot_time_sync',
        t: nextT,
        timeLabel: res.timeLabel,
        numTimes,
      }, '*');
    }
    if (panelGridActive && playback.playing) {
      schedulePanelGridPlayStep();
    }
  }, delayMs);
}

