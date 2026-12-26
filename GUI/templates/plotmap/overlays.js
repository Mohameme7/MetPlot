// ---------------- 5. CPU Grid Sampler (for Wind Vectors & Hover) ----------------
function sampleLayerCPU(gridA, gridB, blend, meta, lat, lon, metaB = null) {
  if (!gridA || !meta) return null;
  if (gridA instanceof Uint8Array) return null;

  let adjLat = lat;
  const latStepEst = (meta.latMax - meta.latMin) / Math.max(meta.height - 1, 1);
  if (meta.latMax >= 90.0 - latStepEst * 1.25 && adjLat > meta.latMax) adjLat = meta.latMax;
  if (meta.latMin <= -90.0 + latStepEst * 1.25 && adjLat < meta.latMin) adjLat = meta.latMin;
  if (adjLat < meta.latMin || adjLat > meta.latMax) return null;

  const lonSpan = meta.lonMax - meta.lonMin;
  const lonStepEst = lonSpan / Math.max(meta.width - 1, 1);
  const wrapLon = (lonSpan + lonStepEst * 1.15) >= 359.5;
  const periodicOpen = wrapLon && lonSpan < 359.95;

  let x0, x1, tx;
  if (wrapLon) {
    const dLon = (((lon - meta.lonMin) % 360) + 360) % 360;
    if (periodicOpen) {
      const fx = (dLon / 360.0) * meta.width;
      x0 = ((Math.floor(fx) % meta.width) + meta.width) % meta.width;
      x1 = (x0 + 1) % meta.width;
      tx = fx - Math.floor(fx);
    } else {
      const u = Math.max(0, Math.min(1, dLon / Math.max(lonSpan, 1e-6)));
      const fx = u * (meta.width - 1);
      x0 = Math.max(0, Math.min(meta.width - 1, Math.floor(fx)));
      x1 = Math.min(meta.width - 1, x0 + 1);
      tx = fx - x0;
    }
  } else {
    let adjLon = lon;
    if (adjLon < meta.lonMin && adjLon + 360 <= meta.lonMax) adjLon += 360;
    else if (adjLon > meta.lonMax && adjLon - 360 >= meta.lonMin) adjLon -= 360;
    if (adjLon < meta.lonMin || adjLon > meta.lonMax) return null;
    const u = (adjLon - meta.lonMin) / Math.max(lonSpan, 1e-6);
    const fx = u * (meta.width - 1);
    x0 = Math.max(0, Math.min(meta.width - 1, Math.floor(fx)));
    x1 = Math.min(meta.width - 1, x0 + 1);
    tx = fx - x0;
  }

  const v = (meta.latMax - adjLat) / Math.max(meta.latMax - meta.latMin, 1e-6);
  const fy = Math.max(0, Math.min(1, v)) * (meta.height - 1);
  const y0 = Math.max(0, Math.min(meta.height - 1, Math.floor(fy)));
  const y1 = Math.min(meta.height - 1, y0 + 1);
  const ty = fy - y0;

  const row0 = y0 * meta.width, row1 = y1 * meta.width;
  const valA = interpolateCells(gridA, meta, row0 + x0, row0 + x1, row1 + x0, row1 + x1, tx, ty);
  if (valA === null) return null;
  if (blend > 0.0005 && gridB) {
    const valB = interpolateCells(gridB, metaB || meta, row0 + x0, row0 + x1, row1 + x0, row1 + x1, tx, ty);
    if (valB !== null) return valA + (valB - valA) * blend;
  }
  return valA;
}

function interpolateCells(arr, meta, i00, i10, i01, i11, tx, ty) {
  const a = arr[i00], b = arr[i10], c = arr[i01], d = arr[i11];
  const packed = arr instanceof Uint16Array;
  if (packed ? Math.max(a, b, c, d) >= 65535 : Math.min(a, b, c, d) < -1e20) return null;
  const value = (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
  return packed ? meta.frameMin + (value / 65534) * (meta.frameMax - meta.frameMin) : value;
}

function sampleScalarLayer(layer, lat, lon) {
  return sampleLayerCPU(layer.gridA, layer.gridB, layer.blend, layer.meta, lat, lon, layer.metaB);
}

function sampleWindComponent(layer, index, lat, lon) {
  const a = layer.windA[index], b = layer.windB[index];
  return sampleLayerCPU(a.arr, b.arr, layer.blend, a.meta, lat, lon, b.meta);
}

// ---------------- 6. Wind Vector & Map Label 2D Overlay Renderer ----------------
function projectWindUV(u, v, lat, lon) {
  if (projState.mode === 'mercator' || projState.mode === 'equirectangular') {
    return [u, v];
  }
  const DEG = Math.PI / 180;
  if (projState.mode === 'polar_north') {
    const dlon = (lon - projState.centerLon) * DEG;
    const c = Math.cos(dlon), s = Math.sin(dlon);
    return [u * c - v * s, u * s + v * c];
  }
  if (projState.mode === 'polar_south') {
    const dlon = (lon - projState.centerLon) * DEG;
    const c = Math.cos(dlon), s = Math.sin(dlon);
    return [u * c + v * s, -u * s + v * c];
  }
  if (projState.mode === 'orthographic') {
    const phi = lat * DEG;
    const phi0 = projState.centerLat * DEG;
    const dlam = (lon - projState.centerLon) * DEG;
    const sinP = Math.sin(phi), cosP = Math.cos(phi);
    const sinP0 = Math.sin(phi0), cosP0 = Math.cos(phi0);
    const sinL = Math.sin(dlam), cosL = Math.cos(dlam);
    let exX = cosL, exY = sinP0 * sinL;
    const exLen = Math.hypot(exX, exY);
    if (exLen > 1e-6) { exX /= exLen; exY /= exLen; } else { exX = 1; exY = 0; }
    let eyX = -sinP * sinL, eyY = cosP0 * cosP + sinP0 * sinP * cosL;
    const eyLen = Math.hypot(eyX, eyY);
    if (eyLen > 1e-6) { eyX /= eyLen; eyY /= eyLen; } else { eyX = 0; eyY = 1; }
    return [u * exX + v * eyX, u * exY + v * eyY];
  }
  return [u, v];
}

function speedToColor(spd) {
  // Smooth meteorological wind color scale (m/s or scaled)
  const t = Math.max(0, Math.min(1, spd / 35.0));
  const r = Math.round(Math.min(255, Math.max(0, 255 * (1.8 * t))));
  const g = Math.round(Math.min(255, Math.max(0, 255 * (1.0 - Math.abs(t - 0.5) * 1.8))));
  const b = Math.round(Math.min(255, Math.max(0, 255 * (1.0 - 1.5 * t))));
  return `rgb(${r},${g},${b})`;
}

function drawArrow(ctx, x, y, u, v, speed, scaleFactor, color) {
  const angle = Math.atan2(-v, u); // screen Y points down, +V is north (up)
  const len = Math.max(6, Math.min(34, (6 + speed * 0.9) * scaleFactor));
  const head = Math.max(4, len * 0.34);

  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(angle);
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 1.6;
  ctx.lineCap = 'round';

  ctx.beginPath();
  ctx.moveTo(-len * 0.45, 0);
  ctx.lineTo(len * 0.55, 0);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(len * 0.55, 0);
  ctx.lineTo(len * 0.55 - head, -head * 0.48);
  ctx.lineTo(len * 0.55 - head, head * 0.48);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawWindBarb(ctx, x, y, u, v, speedKt, scaleFactor, color, isSouthHem = false) {
  ctx.save();
  ctx.translate(x, y);
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 1.4;
  ctx.lineCap = 'round';

  if (speedKt < 2.5) {
    // Calm circle
    ctx.beginPath();
    ctx.arc(0, 0, 3.2 * scaleFactor, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
    return;
  }

  // Wind barb staff points INTO the wind (where wind comes FROM)
  const fromAngle = Math.atan2(v, -u);
  ctx.rotate(fromAngle);

  const side = isSouthHem ? 1 : -1;
  const staffLen = 22 * scaleFactor;
  const barbLen = 8.5 * scaleFactor;
  const step = 3.8 * scaleFactor;

  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(staffLen, 0);
  ctx.stroke();

  let rem = Math.round(speedKt / 5) * 5;
  let pos = staffLen;

  // 50-kt pennants
  while (rem >= 50 && pos > 4) {
    ctx.beginPath();
    ctx.moveTo(pos, 0);
    ctx.lineTo(pos - step * 0.7, side * barbLen);
    ctx.lineTo(pos - step * 1.5, 0);
    ctx.closePath();
    ctx.fill();
    pos -= step * 1.9;
    rem -= 50;
  }
  // 10-kt full barbs
  while (rem >= 10 && pos > 2) {
    ctx.beginPath();
    ctx.moveTo(pos, 0);
    ctx.lineTo(pos + 2.2 * scaleFactor, side * barbLen);
    ctx.stroke();
    pos -= step;
    rem -= 10;
  }
  // 5-kt half barb
  if (rem >= 5 && pos > 2) {
    if (pos === staffLen) pos -= step;
    ctx.beginPath();
    ctx.moveTo(pos, 0);
    ctx.lineTo(pos + 1.1 * scaleFactor, side * barbLen * 0.55);
    ctx.stroke();
  }

  ctx.restore();
}

const _staticOvCanvas = document.createElement('canvas');
const _staticOvCtx = _staticOvCanvas.getContext('2d');
let _staticOvKey = '';
let _lastLiveOvKey = '';

function _computeStaticOverlayKey(W, H, dpr) {
  let camKey = '';
  if (projState.mode === 'mercator') {
    const c = map.getCenter();
    camKey = `m:${c.lat.toFixed(4)},${c.lng.toFixed(4)},${map.getZoom().toFixed(3)}`;
  } else {
    camKey = `${projState.mode}:${projState.centerLat.toFixed(3)},${projState.centerLon.toFixed(3)},${projState.scale.toFixed(4)}:` +
      `${(projState.panX || 0).toFixed(4)},${(projState.panY || 0).toFixed(4)},${(projState.polarMinLat || 0).toFixed(1)}:` +
      `${projState.showGraticule ? 1 : 0},${projState.showGratLabels ? 1 : 0},${projState.gratSpacing},${projState.rimStyle},${projState.discBackdrop}`;
  }
  const vbKey = `${vectorBorders.enabled ? 1 : 0}:${vectorBorders.showLabels ? 1 : 0}:${vectorBorders.color}:${vectorBorders.width}:${vectorBorders.coasts.length}:${vectorBorders.borders.length}`;
  const lblKey = mapLabels.length ? mapLabels.map(l => `${l.id}:${l.lat}:${l.lon}:${l.text}:${l.color}`).join('|') : '0';
  const rbKey = regionBounds ? regionBounds.join(',') : '';
  const agKey = `${analysisMarkers.length}:${analysisLines.length}`;
  return `${W}x${H}@${dpr}|${camKey}|${projState.theme}|${vbKey}|${lblKey}|${dataBoxOnly ? 1 : 0}|${rbKey}|${agKey}`;
}

function _hasDynamicOverlays() {
  if (spaghettiState.enabled) return true;
  if (getActiveTrajectories().length > 0) return true;
  for (const layer of layers) {
    if (!layer.visible || !layer.hasData) continue;
    if (layer.type === 'wind' && !usesGpuWind(layer) && !usesGpuStreamlines(layer)) return true;
    if (layer.type === 'scalar' && (layer.showContourLabels || layer.showHL)) return true;
  }
  return false;
}

function usesGpuWind(layer) {
  return Boolean(drawWindGlyphs && renderQuality.blendMode === 'normal' && layer.type === 'wind' &&
    layer.windA && !String(layer.vectorStyle).includes('streamlines'));
}

function usesGpuStreamlines(layer) {
  return Boolean(drawWindStreamlines && renderQuality.blendMode === 'normal' && layer.type === 'wind' &&
    layer.windA && layer.vectorStyle === 'streamlines');
}

let sampleView = '';
const samplePositions = new Map();
const hlValues = new Float32Array(36 * 24);

function overlaySamplePositions(W, H, startX, startY, stepX, stepY, endX = W, endY = H) {
  const center = map.getCenter();
  const view = projState.mode === 'mercator'
    ? `${W}|${H}|${center.lat}|${center.lng}|${map.getZoom()}`
    : `${W}|${H}|${projState.mode}|${projState.centerLat}|${projState.centerLon}|${projState.scale}|${projState.panX}|${projState.panY}|${_polarRhoMax()}`;
  if (view !== sampleView) {
    samplePositions.clear();
    sampleView = view;
  }
  const key = `${startX}|${startY}|${stepX}|${stepY}|${endX}|${endY}`;
  if (samplePositions.has(key)) return samplePositions.get(key);
  if (samplePositions.size >= 12) samplePositions.clear();
  const points = [];
  for (let y = startY; y < endY; y += stepY) {
    for (let x = startX; x < endX; x += stepX) points.push([x, y, unprojectXY(x, y, W, H)]);
  }
  samplePositions.set(key, points);
  return points;
}

function _drawStaticOverlayContent(ctx, W, H, isExportTarget) {
  const disc = _getDiscGeometry(W, H);
  if (disc.isDisc) {
    ctx.save();
    ctx.beginPath();
    ctx.arc(disc.cx, disc.cy, disc.rimR, 0, Math.PI * 2);
    ctx.clip();
  }
  if (projState.mode !== 'mercator') {
    drawNonMercatorGraticule(ctx, W, H);
  }
  if (vectorBorders.enabled && (vectorBorders.coasts.length || vectorBorders.borders.length)) {
    drawVectorBorders(ctx, W, H);
  }
  if (disc.isDisc) {
    ctx.restore();
    drawDiscRimAndLabels(ctx, W, H);
  }
  for (const lbl of mapLabels) {
    const pArr = projectLatLon(lbl.lat, lbl.lon, W, H);
    if (!pArr) continue;
    const pt = { x: pArr[0], y: pArr[1] };
    if (pt.x < -80 || pt.x > W + 80 || pt.y < -40 || pt.y > H + 40) continue;

    const fSize = Number(lbl.fontSize || 13);
    ctx.font = `600 ${fSize}px "Segoe UI", sans-serif`;
    const textW = ctx.measureText(lbl.text).width;
    const padX = 7, padY = 4;
    const boxW = textW + padX * 2;
    const boxH = fSize + padY * 2;

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 3.8, 0, Math.PI * 2);
    ctx.fillStyle = lbl.color || '#ffffff';
    ctx.fill();
    ctx.strokeStyle = 'rgba(0,0,0,0.8)';
    ctx.lineWidth = 1.4;
    ctx.stroke();

    const bx = pt.x - boxW / 2;
    const by = pt.y - boxH - 8;
    ctx.fillStyle = 'rgba(15, 18, 25, 0.82)';
    ctx.beginPath();
    ctx.roundRect(bx, by, boxW, boxH, 5);
    ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.22)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = lbl.color || '#ffffff';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'center';
    ctx.fillText(lbl.text, pt.x, by + boxH / 2 + 0.5);
  }
  if (dataBoxOnly && !isExportTarget) {
    const r = getDataPixelRect(W, H);
    if (r) {
      ctx.fillStyle = _projBgColor();
      ctx.beginPath();
      ctx.rect(0, 0, W, H);
      ctx.rect(r.x, r.y, r.w, r.h);
      ctx.fill('evenodd');
    }
  }
  if (regionBounds && !isExportTarget && projState.mode === 'mercator') {
    const [n, s, w, e] = regionBounds;
    const nw = map.latLngToContainerPoint([n, w]);
    const se = map.latLngToContainerPoint([s, e]);
    const rx = Math.min(nw.x, se.x), ry = Math.min(nw.y, se.y);
    const rw = Math.abs(se.x - nw.x), rh = Math.abs(se.y - nw.y);
    if (rw > 2 && rh > 2) {
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 2.2;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(239, 68, 68, 0.08)';
      ctx.fillRect(rx, ry, rw, rh);
    }
  }
  if (!isExportTarget && (analysisLines.length || analysisMarkers.length)) {
    for (const ln of analysisLines) {
      const segs = projState.mode === 'mercator' ? 1 : 32;
      ctx.save();
      ctx.strokeStyle = ln.color || '#ef4444';
      ctx.lineWidth = 2.5;
      ctx.setLineDash([6, 5]);
      ctx.beginPath();
      let started = false;
      let dlon = ln.lon2 - ln.lon1;
      if (dlon > 180) dlon -= 360;
      if (dlon < -180) dlon += 360;
      for (let k = 0; k <= segs; k++) {
        const f = k / segs;
        const la = ln.lat1 + (ln.lat2 - ln.lat1) * f;
        const lo = ((ln.lon1 + dlon * f + 540) % 360) - 180;
        const p = projectLatLon(la, lo, W, H);
        if (!p) { started = false; continue; }
        if (!started) { ctx.moveTo(p[0], p[1]); started = true; }
        else ctx.lineTo(p[0], p[1]);
      }
      ctx.stroke();
      ctx.restore();
    }
    for (const mk of analysisMarkers) {
      const pt = projectLatLon(mk.lat, mk.lon, W, H);
      if (!pt) continue;
      ctx.save();
      ctx.beginPath();
      ctx.arc(pt[0], pt[1], 6, 0, Math.PI * 2);
      ctx.fillStyle = mk.fillColor || '#38bdf8';
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.stroke();
      if (mk.label) {
        ctx.font = '700 12px "Segoe UI", sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillStyle = '#ffffff';
        ctx.strokeStyle = 'rgba(0,0,0,0.85)';
        ctx.lineWidth = 3;
        ctx.strokeText(mk.label, pt[0], pt[1] - 9);
        ctx.fillText(mk.label, pt[0], pt[1] - 9);
      }
      ctx.restore();
    }
  }
}

function renderOverlay(targetCtx = null, cssW = null, cssH = null, mode = 'all') {
  const size = map.getSize();
  const dpr = targetCtx ? 1 : getEffectiveDpr();
  const W = cssW || size.x;
  const H = cssH || size.y;
  const ctx = targetCtx || overlayCtx;

  if (!targetCtx && mode === 'all') {
    const sKey = _computeStaticOverlayKey(W, H, dpr);
    const hasDyn = _hasDynamicOverlays();
    if (!hasDyn && _lastLiveOvKey === sKey) {
      return;
    }
    if (_staticOvKey !== sKey) {
      const pw = Math.max(1, Math.round(W * dpr));
      const ph = Math.max(1, Math.round(H * dpr));
      if (_staticOvCanvas.width !== pw || _staticOvCanvas.height !== ph) {
        _staticOvCanvas.width = pw;
        _staticOvCanvas.height = ph;
      }
      _staticOvCtx.setTransform(1, 0, 0, 1, 0, 0);
      _staticOvCtx.clearRect(0, 0, pw, ph);
      _staticOvCtx.scale(dpr, dpr);
      _drawStaticOverlayContent(_staticOvCtx, W, H, false);
      _staticOvKey = sKey;
    }
    if (!hasDyn) {
      ctx.save();
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
      ctx.drawImage(_staticOvCanvas, 0, 0);
      ctx.restore();
      _lastLiveOvKey = sKey;
      return;
    }
    _lastLiveOvKey = '';
  }

  ctx.save();
  if (!targetCtx) {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    ctx.scale(dpr, dpr);
  }

  if (mode !== 'static') {
    const discDyn = _getDiscGeometry(W, H);
    if (discDyn.isDisc) {
      ctx.save();
      ctx.beginPath();
      ctx.arc(discDyn.cx, discDyn.cy, discDyn.rimR, 0, Math.PI * 2);
      ctx.clip();
    }
    // 1. Draw all visible Wind Vector layers
  for (const layer of layers) {
    if (layer.type !== 'wind' || !layer.visible || !layer.windA || usesGpuWind(layer) || usesGpuStreamlines(layer)) continue;
    const spacing = Math.max(16, Number(layer.spacing || 36));
    const vScale = Number(layer.vectorScale || 1.0);
    const uScale = Number(layer.scale || 1.0);
    const style = layer.vectorStyle || 'arrows';
    const colorMode = layer.colorMode || 'white';
    const fixedColor = {
      white: '#ffffff',
      black: '#111827',
      cyan: '#22d3ee',
      yellow: '#fde047',
    }[colorMode] || '#ffffff';

    ctx.save();
    ctx.globalAlpha = Number(layer.opacity ?? 0.9);

    if (style === 'streamlines') {
      if (!targetCtx) ensureStreamlineLoop();
      drawStreamlines(ctx, layer, W, H, uScale, colorMode, fixedColor, Boolean(targetCtx));
      ctx.restore();
      continue;
    }
    if (style === 'static_streamlines') {
      drawStaticStreamlines(ctx, layer, W, H, uScale, colorMode, fixedColor);
      ctx.restore();
      continue;
    }

    for (const [px, py, ll] of overlaySamplePositions(W, H, spacing * 0.5, spacing * 0.5, spacing, spacing)) {
      if (!ll) continue;
      const uRaw = sampleWindComponent(layer, 0, ll[0], ll[1]);
      if (uRaw === null) continue;
      const vRaw = sampleWindComponent(layer, 1, ll[0], ll[1]);
      if (vRaw === null) continue;

      const u = uRaw * uScale;
      const v = vRaw * uScale;
      const spd = Math.hypot(u, v);
      const col = (colorMode === 'speed') ? speedToColor(spd) : fixedColor;
      const [pu, pv] = projectWindUV(u, v, ll[0], ll[1]);

      if (style === 'barbs') {
        // Convert raw m/s to knots if user left scale=1, otherwise use scaled value
        const spdKt = (uScale === 1.0 && (layer.displayUnit === 'm/s' || !layer.displayUnit))
          ? spd * 1.94384 : spd;
        drawWindBarb(ctx, px, py, pu, pv, spdKt, vScale, col, ll[0] < 0);
      } else {
        drawArrow(ctx, px, py, pu, pv, spd, vScale, col);
      }
    }
    ctx.restore();
  }

  // 1b. Draw Numeric Contour Labels & Auto H / L Centers for scalar layers
  for (const layer of layers) {
    if (layer.type !== 'scalar' || !layer.visible || !layer.hasData || !layer.meta) continue;
    if (layer.showContourLabels) {
      drawContourLabels(ctx, layer, W, H);
    }
    if (layer.showHL) {
      drawHLCenters(ctx, layer, W, H);
    }
  }

  // 1c. Draw Ensemble Spaghetti Contours (all members + bold mean)
  drawSpaghettiOverlay(ctx, W, H);

  if (discDyn.isDisc) {
    ctx.restore();
  }

  // 1d. Draw Air Parcel Trajectories (Forward / Backward RK4 + Day markers + live dot; tracks self-clipped inside disc)
  drawTrajectories(ctx, W, H);
  } // end dynamic overlays

  if (mode !== 'dynamic') {
    if (!targetCtx && _staticOvCanvas.width > 0 && _staticOvCanvas.height > 0) {
      ctx.save();
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.drawImage(_staticOvCanvas, 0, 0);
      ctx.restore();
    } else {
      _drawStaticOverlayContent(ctx, W, H, Boolean(targetCtx));
    }
  }

  ctx.restore();
}

// ---------------- 6b. Graticules, Polar Rim, Vector Coastlines/Borders, Contour Labels, Auto H/L & Streamlines ----------------
function _formatLonLabel(lon) {
  let l = ((Math.round(lon) + 180) % 360 + 360) % 360 - 180;
  if (l === 0) return '0°';
  if (l === -180 || l === 180) return '180°';
  return l > 0 ? `${l}°E` : `${-l}°W`;
}

function _formatLatLabel(lat) {
  const v = Math.round(lat);
  if (v === 0) return '0°';
  return v > 0 ? `${v}°N` : `${-v}°S`;
}

function _resolvePolarGratStep() {
  const sp = projState.gratSpacing || 'auto';
  if (sp === '10x30') return [10, 30];
  if (sp === '15x30') return [15, 30];
  if (sp === '20x30') return [20, 30];
  if (sp === '30x60') return [30, 60];
  const minL = Number(projState.polarMinLat || 0);
  const latStep = minL >= 45 ? 10 : (minL >= 25 ? 15 : 20);
  return [latStep, 30];
}

function drawNonMercatorGraticule(ctx, W, H) {
  if (projState.mode === 'mercator' || !projState.showGraticule) return;
  const isLight = projState.theme === 'light';
  const isPolar = _isPolarMode();
  const DEG = Math.PI / 180;

  ctx.save();
  ctx.strokeStyle = isLight ? 'rgba(51, 65, 85, 0.24)' : 'rgba(203, 213, 225, 0.24)';
  ctx.lineWidth = 0.85;

  if (isPolar) {
    const disc = _getDiscGeometry(W, H);
    const rhoMax = _polarRhoMax();
    const minLat = Math.max(0, Number(projState.polarMinLat || 0));
    const [latStep, lonStep] = _resolvePolarGratStep();
    const isNorth = projState.mode === 'polar_north';

    const rings = [];
    const firstRing = Math.ceil((minLat + 0.5) / latStep) * latStep;
    for (let latAbs = firstRing; latAbs <= 88; latAbs += latStep) {
      const rNorm = Math.tan(((90.0 - latAbs) * DEG) * 0.5) / rhoMax;
      if (rNorm <= 0.02 || rNorm >= 0.995) continue;
      rings.push({ latAbs, rPx: rNorm * disc.rimR });
    }

    ctx.beginPath();
    for (const rg of rings) {
      ctx.moveTo(disc.cx + rg.rPx, disc.cy);
      ctx.arc(disc.cx, disc.cy, rg.rPx, 0, Math.PI * 2);
    }
    ctx.stroke();

    const innerR = rings.length ? rings[rings.length - 1].rPx : 0;
    ctx.beginPath();
    for (let lon = -180; lon < 180; lon += lonStep) {
      const dlon = (lon - projState.centerLon) * DEG;
      const ux = Math.sin(dlon);
      const uy = isNorth ? Math.cos(dlon) : -Math.cos(dlon);
      const isCardinal = (((lon % 90) + 90) % 90) === 0;
      const rStart = isCardinal ? Math.min(innerR, 5) : innerR;
      ctx.moveTo(disc.cx + ux * rStart, disc.cy + uy * rStart);
      ctx.lineTo(disc.cx + ux * disc.rimR, disc.cy + uy * disc.rimR);
    }
    ctx.stroke();

    // Tiny clean pole crosshair at 90N / 90S
    ctx.strokeStyle = isLight ? 'rgba(51, 65, 85, 0.45)' : 'rgba(226, 232, 240, 0.45)';
    ctx.lineWidth = 1.0;
    ctx.beginPath();
    ctx.moveTo(disc.cx - 4, disc.cy);
    ctx.lineTo(disc.cx + 4, disc.cy);
    ctx.moveTo(disc.cx, disc.cy - 4);
    ctx.lineTo(disc.cx, disc.cy + 4);
    ctx.stroke();

    if (projState.showGratLabels && rings.length) {
      const spokeLon = projState.centerLon + lonStep * 0.5;
      const dlon = (spokeLon - projState.centerLon) * DEG;
      const ux = Math.sin(dlon);
      const uy = isNorth ? Math.cos(dlon) : -Math.cos(dlon);
      ctx.font = '600 10px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.lineWidth = 3.0;
      ctx.strokeStyle = isLight ? 'rgba(248, 250, 252, 0.88)' : 'rgba(2, 6, 23, 0.85)';
      ctx.fillStyle = isLight ? '#334155' : '#cbd5e1';
      for (const rg of rings) {
        if (rg.rPx < 24 || rg.rPx > disc.rimR - 18) continue;
        const lx = disc.cx + ux * rg.rPx;
        const ly = disc.cy + uy * rg.rPx;
        if (lx < 16 || lx > W - 16 || ly < 12 || ly > H - 12) continue;
        const txt = _formatLatLabel(isNorth ? rg.latAbs : -rg.latAbs);
        ctx.strokeText(txt, lx, ly);
        ctx.fillText(txt, lx, ly);
      }
    }
  } else {
    ctx.beginPath();
    for (let lat = -75; lat <= 75; lat += 15) {
      let prev = null;
      for (let lon = -180; lon <= 180; lon += 4) {
        const p = projectLatLon(lat, lon, W, H, true);
        if (!p) { prev = null; continue; }
        if (prev && Math.hypot(p[0] - prev[0], p[1] - prev[1]) < W * 0.25) ctx.lineTo(p[0], p[1]);
        else ctx.moveTo(p[0], p[1]);
        prev = p;
      }
    }
    for (let lon = -180; lon < 180; lon += 30) {
      let prev = null;
      for (let lat = -85; lat <= 85; lat += 4) {
        const p = projectLatLon(lat, lon, W, H, true);
        if (!p) { prev = null; continue; }
        if (prev && Math.hypot(p[0] - prev[0], p[1] - prev[1]) < W * 0.25) ctx.lineTo(p[0], p[1]);
        else ctx.moveTo(p[0], p[1]);
        prev = p;
      }
    }
    ctx.stroke();
  }
  ctx.restore();
}

function drawDiscRimAndLabels(ctx, W, H) {
  const disc = _getDiscGeometry(W, H);
  if (!disc.isDisc) return;
  const isLight = projState.theme === 'light';
  const rimStyle = projState.rimStyle || 'crisp';

  ctx.save();
  if (rimStyle !== 'none') {
    if (rimStyle === 'crisp') {
      if (!isLight) {
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.45)';
        ctx.lineWidth = 3.4;
        ctx.beginPath();
        ctx.arc(disc.cx, disc.cy, disc.rimR, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.strokeStyle = isLight ? 'rgba(15, 23, 42, 0.86)' : 'rgba(241, 245, 249, 0.90)';
      ctx.lineWidth = 1.8;
    } else if (rimStyle === 'cyan') {
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
      ctx.lineWidth = 1.8;
    } else {
      ctx.strokeStyle = isLight ? 'rgba(100, 116, 139, 0.50)' : 'rgba(148, 163, 184, 0.45)';
      ctx.lineWidth = 1.2;
    }
    ctx.beginPath();
    ctx.arc(disc.cx, disc.cy, disc.rimR, 0, Math.PI * 2);
    ctx.stroke();
  }

  if (_isPolarMode() && projState.showGratLabels) {
    const DEG = Math.PI / 180;
    const isNorth = projState.mode === 'polar_north';
    const [, lonStep] = _resolvePolarGratStep();
    const tickOut = 4.5;
    const lblR = disc.rimR + 15;

    ctx.strokeStyle = isLight ? 'rgba(51, 65, 85, 0.65)' : 'rgba(226, 232, 240, 0.68)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    for (let lon = -180; lon < 180; lon += lonStep) {
      const dlon = (lon - projState.centerLon) * DEG;
      const ux = Math.sin(dlon);
      const uy = isNorth ? Math.cos(dlon) : -Math.cos(dlon);
      const tx0 = disc.cx + ux * disc.rimR;
      const ty0 = disc.cy + uy * disc.rimR;
      if (tx0 < -10 || tx0 > W + 10 || ty0 < -10 || ty0 > H + 10) continue;
      ctx.moveTo(tx0, ty0);
      ctx.lineTo(disc.cx + ux * (disc.rimR + tickOut), disc.cy + uy * (disc.rimR + tickOut));
    }
    ctx.stroke();

    ctx.font = '600 10.5px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineWidth = 3.0;
    ctx.strokeStyle = isLight ? 'rgba(248, 250, 252, 0.92)' : 'rgba(8, 21, 41, 0.92)';
    ctx.fillStyle = isLight ? '#1e293b' : '#cbd5e1';

    for (let lon = -180; lon < 180; lon += lonStep) {
      const dlon = (lon - projState.centerLon) * DEG;
      const ux = Math.sin(dlon);
      const uy = isNorth ? Math.cos(dlon) : -Math.cos(dlon);
      const lx = disc.cx + ux * lblR;
      const ly = disc.cy + uy * lblR;
      if (lx < 20 || lx > W - 20 || ly < 12 || ly > H - 12) continue;
      const lbl = _formatLonLabel(lon);
      ctx.strokeText(lbl, lx, ly);
      ctx.fillText(lbl, lx, ly);
    }
  }
  ctx.restore();
}

function drawVectorBorders(ctx, W, H) {
  const isMerc = projState.mode === 'mercator';
  const isPolar = _isPolarMode();
  const disc = _getDiscGeometry(W, H);
  let minLat = -90, maxLat = 90, minLon = -180, maxLon = 180;
  let shifts = [0];
  let projLinePt, projLabelPt;

  if (isMerc) {
    const b = map.getBounds();
    minLat = b.getSouth() - 1; maxLat = b.getNorth() + 1;
    minLon = b.getWest() - 2; maxLon = b.getEast() + 2;
    const tl = map.containerPointToLatLng([0, 0]);
    const br = map.containerPointToLatLng([W, H]);
    const lonSpan = br.lng - tl.lng;
    const mTop = mercY(tl.lat);
    const mBot = mercY(br.lat);
    const mSpan = mTop - mBot;
    if (!(Math.abs(lonSpan) > 1e-6) || !(Math.abs(mSpan) > 1e-6)) return;
    if (minLon < -180) shifts.push(-360);
    if (maxLon > 180) shifts.push(360);
    projLinePt = (lon, lat) => [((lon - tl.lng) / lonSpan) * W, ((mTop - mercY(lat)) / mSpan) * H];
    projLabelPt = projLinePt;
  } else {
    projLinePt = (lon, lat) => projectLatLon(lat, lon, W, H, true);
    projLabelPt = (lon, lat) => projectLatLon(lat, lon, W, H, false);
  }

  const maxSegJump = isPolar ? Math.max(W, H) * 0.45 * Math.max(1, projState.scale) : W * 0.25;

  const traceSet = (items) => {
    ctx.beginPath();
    for (let k = 0; k < items.length; k++) {
      const it = items[k];
      if (isMerc && (it.maxLat < minLat || it.minLat > maxLat)) continue;
      for (let si = 0; si < shifts.length; si++) {
        const sh = shifts[si];
        if (isMerc && (it.maxLon + sh < minLon || it.minLon + sh > maxLon)) continue;
        const pts = it.pts;
        let prev = null;
        for (let i = 0; i < pts.length; i++) {
          const p = projLinePt(pts[i][0] + sh, pts[i][1]);
          if (!p) { prev = null; continue; }
          if (prev && Math.hypot(p[0] - prev[0], p[1] - prev[1]) < maxSegJump) {
            ctx.lineTo(p[0], p[1]);
          } else {
            ctx.moveTo(p[0], p[1]);
          }
          prev = p;
        }
      }
    }
    ctx.stroke();
  };

  ctx.save();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';

  const baseW = Number(vectorBorders.width || 1.4);
  const isLight = (vectorBorders.color === '#ffffff' || vectorBorders.color === '#fde047');

  // Subtle contrasting halo so lines stay crisp on ANY colormap
  ctx.strokeStyle = isLight ? 'rgba(0, 0, 0, 0.55)' : 'rgba(255, 255, 255, 0.35)';
  ctx.lineWidth = baseW + 1.2;
  traceSet(vectorBorders.coasts);
  traceSet(vectorBorders.borders);

  // Crisp foreground coastlines (full width) & country borders (slightly finer)
  ctx.strokeStyle = vectorBorders.color || '#111111';
  ctx.lineWidth = baseW;
  traceSet(vectorBorders.coasts);
  ctx.lineWidth = Math.max(0.8, baseW * 0.85);
  traceSet(vectorBorders.borders);

  // Zoom-aware, collision-avoided Country & City Labels on top!
  if (vectorBorders.showLabels) {
    const z = isMerc ? map.getZoom() : Math.round(3 + Math.log2(Math.max(0.5, projState.scale)) * 2);
    const placedBoxes = [];
    const maxLblR = disc.isDisc ? Math.max(0, disc.rimR - 10) : Infinity;
    const fits = (x1, y1, x2, y2) => {
      if (x1 < 6 || x2 > W - 6 || y1 < 6 || y2 > H - 6) return false;
      if (disc.isDisc) {
        const cxL = (x1 + x2) * 0.5;
        const cyL = (y1 + y2) * 0.5;
        if (Math.hypot(cxL - disc.cx, cyL - disc.cy) > maxLblR) return false;
      }
      for (let i = 0; i < placedBoxes.length; i++) {
        const pb = placedBoxes[i];
        if (!(x2 < pb[0] || x1 > pb[2] || y2 < pb[1] || y1 > pb[3])) return false;
      }
      placedBoxes.push([x1, y1, x2, y2]);
      return true;
    };

    const txtCol = isLight ? '#ffffff' : '#111827';
    const haloCol = isLight ? 'rgba(0, 0, 0, 0.85)' : 'rgba(255, 255, 255, 0.88)';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    if (z >= 3 && vectorBorders.countries.length) {
      const cFontPx = z >= 6 ? 12 : (z >= 4 ? 11 : 10);
      ctx.font = `700 ${cFontPx}px system-ui, sans-serif`;
      ctx.lineWidth = 3.2;
      ctx.strokeStyle = haloCol;
      ctx.fillStyle = txtCol;
      for (let i = 0; i < vectorBorders.countries.length; i++) {
        const [cname, lon, lat] = vectorBorders.countries[i];
        if (isMerc && (lat < minLat || lat > maxLat)) continue;
        for (let si = 0; si < shifts.length; si++) {
          const lonS = lon + shifts[si];
          if (isMerc && (lonS < minLon || lonS > maxLon)) continue;
          const p = projLabelPt(lonS, lat);
          if (!p) continue;
          const label = cname.toUpperCase();
          const tw = ctx.measureText(label).width + 10;
          if (fits(p[0] - tw / 2, p[1] - 9, p[0] + tw / 2, p[1] + 9)) {
            ctx.strokeText(label, p[0], p[1]);
            ctx.fillText(label, p[0], p[1]);
          }
        }
      }
    }

    if (z >= 4 && vectorBorders.cities.length) {
      const maxRank = z >= 7 ? 10 : (z >= 6 ? 6 : (z >= 5 ? 4 : 2));
      ctx.font = '600 10.5px system-ui, sans-serif';
      ctx.lineWidth = 2.8;
      ctx.strokeStyle = haloCol;
      ctx.fillStyle = txtCol;
      for (let i = 0; i < vectorBorders.cities.length; i++) {
        const [name, lon, lat, rank] = vectorBorders.cities[i];
        if (rank > maxRank || (isMerc && (lat < minLat || lat > maxLat))) continue;
        for (let si = 0; si < shifts.length; si++) {
          const lonS = lon + shifts[si];
          if (isMerc && (lonS < minLon || lonS > maxLon)) continue;
          const p = projLabelPt(lonS, lat);
          if (!p) continue;
          const tw = ctx.measureText(name).width + 10;
          if (fits(p[0] - tw / 2, p[1] - 15, p[0] + tw / 2, p[1] + 4)) {
            ctx.beginPath();
            ctx.arc(p[0], p[1], 2.2, 0, Math.PI * 2);
            ctx.fillStyle = txtCol;
            ctx.fill();
            ctx.strokeText(name, p[0], p[1] - 8);
            ctx.fillText(name, p[0], p[1] - 8);
          }
        }
      }
    }
  }
  ctx.restore();
}
function drawContourLabels(ctx, layer, W, H) {
  const vmin = Number(layer.vmin), vmax = Number(layer.vmax);
  const span = vmax - vmin;
  if (!(span > 1e-9)) return;
  const step = (layer.contourStep && Number(layer.contourStep) > 0)
    ? Number(layer.contourStep)
    : span / Math.max(2, Number(layer.contourLevels || 12));
  if (!(step > 1e-9)) return;

  const sc = Number(layer.scale ?? 1.0), off = Number(layer.offset ?? 0.0);
  const placed = [];
  const minDist2 = 90 * 90;
  const gridStep = 28;

  ctx.save();
  ctx.font = 'bold 11px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  for (const [px, py, ll] of overlaySamplePositions(W, H, gridStep, gridStep, gridStep, gridStep, W - gridStep, H - gridStep)) {
    if (!ll) continue;
    const r0 = sampleScalarLayer(layer, ll[0], ll[1]);
    if (r0 === null) continue;
    const v0 = r0 * sc + off;
    if (v0 < vmin || v0 > vmax) continue;
    const nearestLvl = Math.round((v0 - vmin) / step) * step + vmin;
    if (Math.abs(v0 - nearestLvl) > step * 0.14) continue;

    let tooClose = false;
    for (const [qx, qy] of placed) {
      if ((px - qx) * (px - qx) + (py - qy) * (py - qy) < minDist2) { tooClose = true; break; }
    }
    if (tooClose) continue;
    placed.push([px, py]);

    const txt = Math.abs(step) >= 1 ? String(Math.round(nearestLvl)) : nearestLvl.toFixed(1);
    const tw = ctx.measureText(txt).width + 8;
    ctx.fillStyle = 'rgba(15, 23, 42, 0.78)';
    ctx.beginPath(); ctx.roundRect(px - tw / 2, py - 8, tw, 16, 4); ctx.fill();
    ctx.fillStyle = (layer.lineColorName === 'Dark') ? '#f8fafc' : '#fde047';
    ctx.fillText(txt, px, py + 0.5);
  }
  ctx.restore();
}

function drawHLCenters(ctx, layer, W, H) {
  const sc = Number(layer.scale ?? 1.0), off = Number(layer.offset ?? 0.0);
  const nx = 36, ny = 24;
  const vals = hlValues;
  const points = overlaySamplePositions(W, H, W / (2 * nx), H / (2 * ny), W / nx, H / ny);
  for (let i = 0; i < points.length; i++) {
    const ll = points[i][2];
    const raw = ll ? sampleScalarLayer(layer, ll[0], ll[1]) : null;
    vals[i] = raw === null ? NaN : raw * sc + off;
  }
  const centers = [];
  for (let j = 2; j < ny - 2; j++) {
    for (let i = 2; i < nx - 2; i++) {
      const v = vals[j * nx + i];
      if (!Number.isFinite(v)) continue;
      let isMax = true, isMin = true;
      for (let dj = -2; dj <= 2; dj++) {
        for (let di = -2; di <= 2; di++) {
          if (di === 0 && dj === 0) continue;
          const nv = vals[(j + dj) * nx + (i + di)];
          if (!Number.isFinite(nv)) { isMax = false; isMin = false; break; }
          if (nv >= v) isMax = false;
          if (nv <= v) isMin = false;
        }
        if (!isMax && !isMin) break;
      }
      if (isMax || isMin) {
        const [x, y] = points[j * nx + i];
        centers.push({ kind: isMax ? 'H' : 'L', val: v, x, y });
      }
    }
  }
  // Keep strongest well-separated H/L centers
  centers.sort((a, b) => (a.kind === 'H' ? b.val - a.val : a.val - b.val));
  const kept = [];
  for (const c of centers) {
    if (kept.length >= 14) break;
    if (kept.some(k => k.kind === c.kind && Math.hypot(k.x - c.x, k.y - c.y) < 115)) continue;
    kept.push(c);
  }

  ctx.save();
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (const c of kept) {
    const col = c.kind === 'H' ? '#38bdf8' : '#ef4444';
    ctx.font = '900 22px system-ui, sans-serif';
    ctx.lineWidth = 4;
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.85)';
    ctx.strokeText(c.kind, c.x, c.y);
    ctx.fillStyle = col;
    ctx.fillText(c.kind, c.x, c.y);
    const valTxt = Math.abs(c.val) >= 100 ? String(Math.round(c.val)) : c.val.toFixed(1);
    ctx.font = 'bold 11px system-ui, sans-serif';
    ctx.strokeText(valTxt, c.x, c.y + 16);
    ctx.fillStyle = '#f8fafc';
    ctx.fillText(valTxt, c.x, c.y + 16);
  }
  ctx.restore();
}

let streamRafId = null;
let streamLastTs = 0;
let streamFrameDt = 1 / 60;
let exportStreamTimeSec = null;

function ensureStreamlineLoop() {
  if (streamRafId || playback.playing || panelGridActive || exportingFrames) return;
  streamLastTs = performance.now();
  const tick = (now) => {
    const streamLayers = (!playback.playing && !panelGridActive && !exportingFrames)
      ? layers.filter(l => l.type === 'wind' && l.visible && l.hasData && l.vectorStyle === 'streamlines')
      : [];
    if (!streamLayers.length) {
      streamRafId = null;
      streamLastTs = 0;
      return;
    }
    const allGpu = streamLayers.every(l => usesGpuStreamlines(l));
    const minInterval = allGpu ? (1000 / 60 - 1) : (1000 / 30 - 1);
    if (now - streamLastTs >= minInterval) {
      advanceStreamlines(now);
      if (allGpu) {
        render(true);
      } else {
        renderOverlay();
      }
    }
    streamRafId = requestAnimationFrame(tick);
  };
  streamRafId = requestAnimationFrame(tick);
}

function advanceStreamlines(now) {
  streamFrameDt = Math.min(0.05, Math.max(0.004, (now - (streamLastTs || now)) / 1000 || 1 / 30));
  streamLastTs = now;
}

function _streamViewKey(W, H) {
  if (projState.mode === 'mercator') {
    const c = map.getCenter();
    return `m|${W}x${H}|${map.getZoom().toFixed(2)}|${c.lat.toFixed(3)}|${c.lng.toFixed(3)}`;
  }
  return `${projState.mode}|${W}x${H}|${projState.centerLon.toFixed(2)}|${projState.centerLat.toFixed(2)}|${projState.scale.toFixed(3)}|${(projState.panX || 0).toFixed(3)}|${(projState.panY || 0).toFixed(3)}`;
}

function _sampleWindScreen(layer, px, py, W, H, uScale) {
  const ll = unprojectXY(px, py, W, H);
  if (!ll) return null;
  const uRaw = sampleWindComponent(layer, 0, ll[0], ll[1]);
  if (uRaw === null) return null;
  const vRaw = sampleWindComponent(layer, 1, ll[0], ll[1]);
  if (vRaw === null) return null;
  const spdRaw = Math.hypot(uRaw, vRaw);
  const u = uRaw * uScale;
  const v = vRaw * uScale;
  const spd = spdRaw * uScale;
  const [pu, pv] = projectWindUV(uRaw, vRaw, ll[0], ll[1]);
  const pLen = Math.hypot(pu, pv);
  if (pLen < 1e-6) return { dx: 0, dy: 0, spd, spdRaw };
  return { dx: pu / pLen, dy: -pv / pLen, spd, spdRaw };
}

function _rk2WindStep(layer, x, y, W, H, uScale, distFn, dirSign = 1) {
  const w1 = _sampleWindScreen(layer, x, y, W, H, uScale);
  if (!w1 || w1.spdRaw < 0.12) return null;
  const ds = distFn(w1.spdRaw);
  if (ds <= 0.05) return null;
  const dx1 = w1.dx * dirSign;
  const dy1 = w1.dy * dirSign;
  const mx = x + dx1 * (ds * 0.5);
  const my = y + dy1 * (ds * 0.5);
  const w2 = _sampleWindScreen(layer, mx, my, W, H, uScale);
  const dx = (w2 && w2.spdRaw >= 0.08) ? (w2.dx * dirSign) : dx1;
  const dy = (w2 && w2.spdRaw >= 0.08) ? (w2.dy * dirSign) : dy1;
  return {
    nx: x + dx * ds,
    ny: y + dy * ds,
    dx: dx * dirSign,
    dy: dy * dirSign,
    spd: w1.spd,
    spdRaw: w1.spdRaw,
    ds,
  };
}

function _drawStreamArrowhead(ctx, x, y, dx, dy, size, fillColor, haloColor) {
  const len = Math.hypot(dx, dy);
  if (len < 1e-4) return;
  const ux = dx / len;
  const uy = dy / len;
  const px = -uy;
  const py = ux;
  const tipX = x + ux * (size * 0.35);
  const tipY = y + uy * (size * 0.35);
  const backX = tipX - ux * size;
  const backY = tipY - uy * size;
  const notchX = tipX - ux * (size * 0.7);
  const notchY = tipY - uy * (size * 0.7);
  const hw = size * 0.48;

  ctx.beginPath();
  ctx.moveTo(tipX, tipY);
  ctx.lineTo(backX + px * hw, backY + py * hw);
  ctx.lineTo(notchX, notchY);
  ctx.lineTo(backX - px * hw, backY - py * hw);
  ctx.closePath();
  if (haloColor) {
    ctx.strokeStyle = haloColor;
    ctx.lineWidth = Math.max(1.2, size * 0.18);
    ctx.lineJoin = 'round';
    ctx.stroke();
  }
  ctx.fillStyle = fillColor;
  ctx.fill();
}

function drawStreamlines(ctx, layer, W, H, uScale, colorMode, fixedColor, isExport = false) {
  const disc = _getDiscGeometry(W, H);
  const spacing = Math.max(18, Number(layer.spacing || 36));
  const vScale = Math.max(0.4, Number(layer.vectorScale ?? 1.0));
  const speedMul = Math.max(0.15, Number(layer.streamSpeed ?? 1.0));
  const showArrows = Boolean(layer.streamArrows);
  const area = disc.isDisc ? (Math.PI * disc.rimR * disc.rimR) : (W * H);
  const count = Math.max(140, Math.min(1150, Math.round((area / (spacing * spacing)) * 0.72)));
  const MAX_TRAIL = 22;
  const viewKey = _streamViewKey(W, H);

  const inBounds = (x, y) => {
    if (x < -4 || x > W + 4 || y < -4 || y > H + 4) return false;
    if (disc.isDisc && Math.hypot(x - disc.cx, y - disc.cy) > disc.rimR) return false;
    return true;
  };

  const spawnPt = () => {
    if (disc.isDisc) {
      const ang = Math.random() * Math.PI * 2;
      const rad = Math.sqrt(Math.random()) * disc.rimR * 0.98;
      return [disc.cx + Math.cos(ang) * rad, disc.cy + Math.sin(ang) * rad];
    }
    return [Math.random() * W, Math.random() * H];
  };

  const makeParticle = (sx, sy, staggerAge) => {
    const maxAge = 2.6 + Math.random() * 1.8;
    return {
      x: sx,
      y: sy,
      age: staggerAge ? (Math.random() * maxAge * 0.85) : 0,
      maxAge,
      trail: [{ x: sx, y: sy }],
      accDist: 0,
      spd: 0,
      dx: 1,
      dy: 0,
    };
  };

  const pxPerSec = (spdRaw) => {
    if (spdRaw < 0.12) return 0;
    return (12 + Math.pow(Math.min(spdRaw, 65), 0.88) * 2.4) * speedMul;
  };

  const stepParticle = (p, dtSec) => {
    const step = _rk2WindStep(layer, p.x, p.y, W, H, uScale, (s) => pxPerSec(s) * dtSec, 1);
    if (!step || !inBounds(step.nx, step.ny) || p.age >= p.maxAge) {
      const [sx, sy] = spawnPt();
      p.x = sx;
      p.y = sy;
      p.age = 0;
      p.maxAge = 2.6 + Math.random() * 1.8;
      p.trail = [{ x: sx, y: sy }];
      p.accDist = 0;
      p.spd = 0;
      return false;
    }
    p.x = step.nx;
    p.y = step.ny;
    p.dx = step.dx;
    p.dy = step.dy;
    p.spd = step.spd;
    p.age += dtSec;
    p.accDist += step.ds;
    if (p.accDist >= 2.6 || p.trail.length < 2) {
      p.trail.push({ x: p.x, y: p.y });
      p.accDist = 0;
      if (p.trail.length > MAX_TRAIL) {
        p.trail.shift();
      }
    } else {
      p.trail[p.trail.length - 1] = { x: p.x, y: p.y };
    }
    return true;
  };

  let st = layer._streamState;
  const needsReset = !st || st.viewKey !== viewKey || st.particles.length !== count;
  if (needsReset) {
    const particles = [];
    const cols = Math.max(6, Math.round(Math.sqrt(count * (W / Math.max(1, H)))));
    const rows = Math.max(6, Math.ceil(count / cols));
    const cellW = W / cols;
    const cellH = H / rows;
    for (let i = 0; i < count; i++) {
      let sx, sy;
      if (disc.isDisc) {
        [sx, sy] = spawnPt();
      } else {
        const c = i % cols;
        const r = Math.floor(i / cols) % rows;
        sx = (c + 0.15 + Math.random() * 0.7) * cellW;
        sy = (r + 0.15 + Math.random() * 0.7) * cellH;
      }
      particles.push(makeParticle(sx, sy, true));
    }
    for (let k = 0; k < 14; k++) {
      for (const p of particles) {
        stepParticle(p, 0.045);
      }
    }
    st = { viewKey, particles };
    layer._streamState = st;
  } else if (!isExport) {
    const dt = streamFrameDt || (1 / 60);
    for (const p of st.particles) {
      stepParticle(p, dt);
    }
  }

  const baseAlpha = ctx.globalAlpha;
  const baseW = Math.max(1.25, Math.min(4.2, 2.05 * vScale));
  const haloCol = (colorMode === 'black') ? 'rgba(255, 255, 255, 0.28)' : 'rgba(6, 11, 22, 0.42)';
  const arrowSize = Math.max(6.5, Math.min(16, 8.2 * vScale));

  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (const p of st.particles) {
    const pts = p.trail;
    const n = pts.length;
    if (n < 2) continue;

    const fadeIn = Math.min(1, p.age / 0.35);
    const fadeOut = Math.min(1, (p.maxAge - p.age) / 0.65);
    const lifeAlpha = Math.max(0, Math.min(1, fadeIn * fadeOut));
    if (lifeAlpha < 0.03) continue;

    const col = (colorMode === 'speed') ? speedToColor(p.spd) : fixedColor;
    const i1 = Math.max(1, Math.floor((n - 1) * 0.35));
    const i2 = Math.max(i1, Math.floor((n - 1) * 0.7));

    // Subtle contrast casing on the brighter leading portion for legibility
    ctx.globalAlpha = baseAlpha * lifeAlpha * 0.55;
    ctx.strokeStyle = haloCol;
    ctx.lineWidth = baseW + 1.5;
    ctx.beginPath();
    ctx.moveTo(pts[i1].x, pts[i1].y);
    for (let i = i1 + 1; i < n; i++) ctx.lineTo(pts[i].x, pts[i].y);
    ctx.stroke();

    // Band 1: faint tapered tail
    if (i1 > 0) {
      ctx.globalAlpha = baseAlpha * lifeAlpha * 0.25;
      ctx.strokeStyle = col;
      ctx.lineWidth = baseW * 0.5;
      ctx.beginPath();
      ctx.moveTo(pts[0].x, pts[0].y);
      for (let i = 1; i <= i1; i++) ctx.lineTo(pts[i].x, pts[i].y);
      ctx.stroke();
    }

    // Band 2: mid body
    if (i2 > i1) {
      ctx.globalAlpha = baseAlpha * lifeAlpha * 0.62;
      ctx.strokeStyle = col;
      ctx.lineWidth = baseW * 0.82;
      ctx.beginPath();
      ctx.moveTo(pts[i1].x, pts[i1].y);
      for (let i = i1 + 1; i <= i2; i++) ctx.lineTo(pts[i].x, pts[i].y);
      ctx.stroke();
    }

    // Band 3: bright leading head
    ctx.globalAlpha = baseAlpha * lifeAlpha * 0.96;
    ctx.strokeStyle = col;
    ctx.lineWidth = baseW * 1.05;
    ctx.beginPath();
    ctx.moveTo(pts[i2].x, pts[i2].y);
    for (let i = i2 + 1; i < n; i++) ctx.lineTo(pts[i].x, pts[i].y);
    ctx.stroke();

    if (showArrows) {
      const head = pts[n - 1];
      const prev = pts[Math.max(0, n - 3)];
      const adx = head.x - prev.x;
      const ady = head.y - prev.y;
      const aLen = Math.hypot(adx, ady);
      if (aLen > 1.5) {
        ctx.globalAlpha = baseAlpha * lifeAlpha * 0.98;
        _drawStreamArrowhead(ctx, head.x, head.y, adx / aLen, ady / aLen, arrowSize, col, haloCol);
      }
    }
  }
  ctx.globalAlpha = baseAlpha;
}

function drawStaticStreamlines(ctx, layer, W, H, uScale, colorMode, fixedColor) {
  const disc = _getDiscGeometry(W, H);
  const spacing = Math.max(18, Number(layer.spacing || 36));
  const vScale = Math.max(0.4, Number(layer.vectorScale ?? 1.0));
  const showArrows = Boolean(layer.streamArrows);
  const viewKey = _streamViewKey(W, H);
  const timeKey = `${(layer.blend || 0).toFixed(3)}|${uScale.toFixed(4)}|${vScale}|${spacing}|` +
    [...layer.windA, ...layer.windB].map(frame => frame.key).join('|');
  const cacheKey = `${viewKey}|${timeKey}`;
  const prevCache = layer._staticStreamCache;

  let curves = (prevCache && prevCache.key === cacheKey)
    ? prevCache.curves
    : null;

  if (!curves) {
    curves = [];
    const sepCell = Math.max(10, Math.round(spacing * 0.52));
    const gCols = Math.ceil(W / sepCell) + 1;
    const gRows = Math.ceil(H / sepCell) + 1;
    const occupied = new Uint8Array(gCols * gRows);

    const inBounds = (x, y) => {
      if (x < 0 || x > W || y < 0 || y > H) return false;
      if (disc.isDisc && Math.hypot(x - disc.cx, y - disc.cy) > disc.rimR) return false;
      return true;
    };
    const cellIdx = (x, y) => {
      const cx = Math.floor(x / sepCell);
      const cy = Math.floor(y / sepCell);
      if (cx < 0 || cx >= gCols || cy < 0 || cy >= gRows) return -1;
      return cy * gCols + cx;
    };

    const stepPx = 4.5;
    const maxHalfSteps = 85;

    const traceDir = (sx, sy, dirSign, localVisited) => {
      const pts = [];
      let x = sx;
      let y = sy;
      let prevCell = cellIdx(x, y);
      for (let k = 0; k < maxHalfSteps; k++) {
        const st = _rk2WindStep(layer, x, y, W, H, uScale, () => stepPx, dirSign);
        if (!st || !inBounds(st.nx, st.ny)) break;
        x = st.nx;
        y = st.ny;
        const ci = cellIdx(x, y);
        if (ci < 0) break;
        if (ci !== prevCell) {
          if (occupied[ci] || localVisited.has(ci)) break;
          localVisited.add(ci);
          prevCell = ci;
        }
        pts.push({ x, y, spd: st.spd });
      }
      return pts;
    };

    for (let sy = spacing * 0.5; sy < H; sy += spacing) {
      for (let sx = spacing * 0.5; sx < W; sx += spacing) {
        if (!inBounds(sx, sy)) continue;
        const startCell = cellIdx(sx, sy);
        if (startCell < 0 || occupied[startCell]) continue;
        const w0 = _sampleWindScreen(layer, sx, sy, W, H, uScale);
        if (!w0 || w0.spdRaw < 0.15) continue;

        const localVisited = new Set([startCell]);
        const backPts = traceDir(sx, sy, -1, localVisited);
        const fwdPts = traceDir(sx, sy, 1, localVisited);
        backPts.reverse();
        const full = backPts.concat([{ x: sx, y: sy, spd: w0.spd }], fwdPts);
        if (full.length < 4) continue;

        for (const ci of localVisited) occupied[ci] = 1;
        curves.push(full);
      }
    }
    layer._staticStreamCache = {
      key: cacheKey,
      curves,
    };
  }

  const baseAlpha = ctx.globalAlpha;
  const lineW = Math.max(1.2, Math.min(3.8, 1.75 * vScale));
  const haloCol = (colorMode === 'black') ? 'rgba(255, 255, 255, 0.28)' : 'rgba(6, 11, 22, 0.42)';
  const arrowSize = Math.max(6.5, Math.min(16, 8.0 * vScale));
  const arrowGap = Math.max(58, spacing * 2.2);

  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (const pts of curves) {
    const n = pts.length;
    if (n < 2) continue;

    // Subtle contrast casing
    ctx.globalAlpha = baseAlpha * 0.45;
    ctx.strokeStyle = haloCol;
    ctx.lineWidth = lineW + 1.5;
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < n; i++) ctx.lineTo(pts[i].x, pts[i].y);
    ctx.stroke();

    // Main streamline stroke
    ctx.globalAlpha = baseAlpha * 0.94;
    ctx.lineWidth = lineW;
    if (colorMode === 'speed') {
      for (let i = 1; i < n; i++) {
        ctx.strokeStyle = speedToColor(pts[i].spd);
        ctx.beginPath();
        ctx.moveTo(pts[i - 1].x, pts[i - 1].y);
        ctx.lineTo(pts[i].x, pts[i].y);
        ctx.stroke();
      }
    } else {
      ctx.strokeStyle = fixedColor;
      ctx.beginPath();
      ctx.moveTo(pts[0].x, pts[0].y);
      for (let i = 1; i < n; i++) ctx.lineTo(pts[i].x, pts[i].y);
      ctx.stroke();
    }

    if (showArrows) {
      let totalLen = 0;
      const cum = [0];
      for (let i = 1; i < n; i++) {
        totalLen += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
        cum.push(totalLen);
      }
      if (totalLen >= 20) {
        const targets = [];
        if (totalLen < arrowGap * 1.15) {
          targets.push(totalLen * 0.55);
        } else {
          for (let d = arrowGap * 0.5; d < totalLen - 12; d += arrowGap) {
            targets.push(d);
          }
        }
        ctx.globalAlpha = baseAlpha * 0.98;
        let idx = 1;
        for (const td of targets) {
          while (idx < n - 1 && cum[idx] < td) idx++;
          const p0 = pts[Math.max(0, idx - 1)];
          const p1 = pts[idx];
          const dx = p1.x - p0.x;
          const dy = p1.y - p0.y;
          const dLen = Math.hypot(dx, dy);
          if (dLen > 0.5) {
            const col = (colorMode === 'speed') ? speedToColor(p1.spd) : fixedColor;
            _drawStreamArrowhead(ctx, p1.x, p1.y, dx / dLen, dy / dLen, arrowSize, col, haloCol);
          }
        }
      }
    }
  }
  ctx.globalAlpha = baseAlpha;
}

