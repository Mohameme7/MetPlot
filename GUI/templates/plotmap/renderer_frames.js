// ---------------- 7. Main WebGL + Overlay Render ----------------
let renderRequest = null;
let drawnCamera = null;
let scalarUniformLayer = null;
function scheduleRender() {
  if (renderRequest !== null) return;
  renderRequest = requestAnimationFrame(() => {
    renderRequest = null;
    if (!exportingFrames && !panelGridActive) render();
  });
}

function render(skipOverlay = false, overrideW = null, overrideH = null, timed = false) {
  if (!skipOverlay && renderRequest !== null) {
    cancelAnimationFrame(renderRequest);
    renderRequest = null;
    timed = false;
  }
  counters.draws++;
  if (!gl) {
    if (!skipOverlay) renderOverlay();
    return;
  }
  let viewW, viewH;
  if (overrideW && overrideH) {
    viewW = Math.max(1, Math.round(overrideW));
    viewH = Math.max(1, Math.round(overrideH));
    if (canvas.width !== viewW || canvas.height !== viewH) {
      canvas.width = viewW;
      canvas.height = viewH;
    }
    gl.viewport(0, 0, viewW, viewH);
  } else {
    resizeCanvases();
    const sizeNow = map.getSize();
    viewW = Math.max(1, sizeNow.x);
    viewH = Math.max(1, sizeNow.y);
  }
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT);

  const size = map.getSize();
  const tl = map.containerPointToLatLng([0, 0]);
  const br = map.containerPointToLatLng([size.x, size.y]);
  const worldSize = 512 * Math.pow(2, glMap.getZoom());
  const center = glMap.getCenter();
  if (!skipOverlay) {
    drawnCamera = projState.mode === 'mercator' ? [center.lng, center.lat, glMap.getZoom(), size.x, size.y] : null;
  }
  const cy = (0.5 - _mlMercY(center.lat) / (2 * Math.PI)) * worldSize;
  const viewMercTop = Math.PI * (1 - 2 * ((cy - size.y * 0.5) / worldSize));
  const viewMercBot = Math.PI * (1 - 2 * ((cy + size.y * 0.5) / worldSize));

  const projModeInt = PROJ_MODES[projState.mode] || 0;
  gl.useProgram(program);
  gl.uniform4f(uniforms.u_viewBounds, tl.lng, br.lng, viewMercTop, viewMercBot);
  gl.uniform1i(uniforms.u_projMode, projModeInt);
  gl.uniform4f(uniforms.u_projParams, projState.centerLon, projState.centerLat, projState.scale, viewW / Math.max(1, viewH));
  gl.uniform3f(uniforms.u_projExtra, projState.panX || 0.0, projState.panY || 0.0, _polarRhoMax());

  // Pass 0: Anti-aliased circular disc backdrop fill for Globe / Polar Stereographic
  if (projModeInt === 1 || projModeInt === 2 || projModeInt === 3) {
    const bgRgba = _discBackdropRGBA();
    if (bgRgba) {
      gl.uniform1i(uniforms.u_isBackdropPass, 1);
      gl.uniform4f(uniforms.u_backdropColor, bgRgba[0], bgRgba[1], bgRgba[2], bgRgba[3]);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
  }
  gl.uniform1i(uniforms.u_isBackdropPass, 0);

  function drawScalarLayer(layer) {
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, layer.texA);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, layer.cmapTex);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, layer.blend > 0.0005 ? layer.texB : layer.texA);

    gl.uniform1f(uniforms.u_blend, layer.blend || 0.0);
    gl.uniform1f(uniforms.u_scale, Number(layer.scale ?? 1.0));
    gl.uniform1f(uniforms.u_offset, Number(layer.offset ?? 0.0));
    gl.uniform2f(uniforms.u_gridSize, layer.meta.width, layer.meta.height);
    gl.uniform4f(uniforms.u_dataBounds, layer.meta.lonMin, layer.meta.lonMax, layer.meta.latMin, layer.meta.latMax);
    gl.uniform1f(uniforms.u_vmin, Number(layer.vmin));
    gl.uniform1f(uniforms.u_vmax, Number(layer.vmax));
    gl.uniform1f(uniforms.u_opacity, Number(layer.opacity));
    gl.uniform1i(uniforms.u_mode, Number(layer.mode));
    const effLevels = (layer.contourStep && Number(layer.contourStep) > 0)
      ? Math.max(1.0, (Number(layer.vmax) - Number(layer.vmin)) / Number(layer.contourStep))
      : Number(layer.contourLevels);
    gl.uniform1f(uniforms.u_contourLevels, effLevels);
    gl.uniform1f(uniforms.u_lineWidth, Number(layer.lineWidth));
    const lc = layer.lineColor || [0.08, 0.08, 0.08];
    gl.uniform3f(uniforms.u_lineColor, lc[0], lc[1], lc[2]);
    gl.uniform1i(uniforms.u_clipOutOfRange, layer.clipOutOfRange ? 1 : 0);
    gl.uniform1i(uniforms.u_maskBelow, layer.maskBelow ? 1 : 0);
    gl.uniform1f(uniforms.u_maskThreshold, Number(layer.maskThreshold ?? 0.0));
    gl.uniform1i(uniforms.u_isUint16A, layer.isU16A || 0);
    const qA = layer.qRangeA || [0, 1];
    gl.uniform2f(uniforms.u_qRangeA, qA[0], qA[1]);
    gl.uniform1i(uniforms.u_isUint16B, layer.isU16B || 0);
    const qB = layer.qRangeB || qA;
    gl.uniform2f(uniforms.u_qRangeB, qB[0], qB[1]);
    gl.uniform1i(uniforms.u_reliefEnabled, layer.reliefEnabled ? 1 : 0);
    gl.uniform1f(uniforms.u_reliefStrength, Number(layer.reliefStrength ?? 1.2));
    gl.uniform1f(uniforms.u_reliefAzimuth, Number(layer.reliefAzimuth ?? 315.0));
    gl.uniform1f(uniforms.u_reliefElevation, Number(layer.reliefElevation ?? 40.0));
    gl.uniform1i(uniforms.u_reliefStyle, layer.reliefStyle === 'sculpted' ? 1 : 0);
    gl.uniform1i(uniforms.u_reliefVolumetric, layer.reliefVolumetric ? 1 : 0);
    scalarUniformLayer = layer;

    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  // Pass 1: Shaded / filled layers in stack order (with optional Swipe Compare scissor!)
  const splitPx = Math.round(canvas.width * swipeCfg.pos);
  for (const layer of layers) {
    if (layer.type !== 'scalar' || !layer.visible || !layer.hasData || !layer.texA || !layer.cmapTex) continue;
    if (Number(layer.mode) === 4) continue;
    if (swipeCfg.enabled && (layer.id === swipeCfg.leftId || layer.id === swipeCfg.rightId)) {
      gl.enable(gl.SCISSOR_TEST);
      if (layer.id === swipeCfg.leftId) {
        gl.scissor(0, 0, splitPx, canvas.height);
      } else {
        gl.scissor(splitPx, 0, canvas.width - splitPx, canvas.height);
      }
      drawScalarLayer(layer);
      gl.disable(gl.SCISSOR_TEST);
    } else {
      drawScalarLayer(layer);
    }
  }

  // Pass 2: Contour-Lines-Only layers ALWAYS on top of shaded fills
  for (const layer of layers) {
    if (layer.type !== 'scalar' || !layer.visible || !layer.hasData || !layer.texA || !layer.cmapTex) continue;
    if (Number(layer.mode) !== 4) continue;
    if (swipeCfg.enabled && (layer.id === swipeCfg.leftId || layer.id === swipeCfg.rightId)) {
      gl.enable(gl.SCISSOR_TEST);
      if (layer.id === swipeCfg.leftId) {
        gl.scissor(0, 0, splitPx, canvas.height);
      } else {
        gl.scissor(splitPx, 0, canvas.width - splitPx, canvas.height);
      }
      drawScalarLayer(layer);
      gl.disable(gl.SCISSOR_TEST);
    } else {
      drawScalarLayer(layer);
    }
  }

  const winds = layers.filter(l => l.visible && l.hasData && usesGpuWind(l));
  const gpuStreams = layers.filter(l => l.visible && l.hasData && usesGpuStreamlines(l));
  if (winds.length || gpuStreams.length) {
    const windCam = {
      mercator: [tl.lng, br.lng, viewMercTop, viewMercBot],
      projection: [projState.centerLon, projState.centerLat, projState.scale, _polarRhoMax()],
      pan: [projState.panX || 0, projState.panY || 0],
      mode: projModeInt,
    };
    let windViewW = viewW;
    let windViewH = viewH;
    if (overrideW && overrideH) {
      const baseCssW = (typeof exportViewportSaved !== 'undefined' && exportViewportSaved && exportViewportSaved.origCssW > 0)
        ? exportViewportSaved.origCssW
        : size.x;
      const baseCssH = (typeof exportViewportSaved !== 'undefined' && exportViewportSaved && exportViewportSaved.origCssH > 0)
        ? exportViewportSaved.origCssH
        : size.y;
      const expScale = (baseCssW > 0 && baseCssH > 0)
        ? Math.max(1.0, Math.min(viewW / baseCssW, viewH / baseCssH))
        : 1.0;
      windViewW = Math.max(1, Math.round(viewW / expScale));
      windViewH = Math.max(1, Math.round(viewH / expScale));
    }
    const _drawWithOptionalSwipe = (layerList, drawFn) => {
      if (!swipeCfg.enabled || !layerList.some(l => l.id === swipeCfg.leftId || l.id === swipeCfg.rightId)) {
        drawFn(layerList);
        return;
      }
      for (const wl of layerList) {
        if (wl.id === swipeCfg.leftId || wl.id === swipeCfg.rightId) {
          gl.enable(gl.SCISSOR_TEST);
          if (wl.id === swipeCfg.leftId) gl.scissor(0, 0, splitPx, canvas.height);
          else gl.scissor(splitPx, 0, canvas.width - splitPx, canvas.height);
          drawFn([wl]);
          gl.disable(gl.SCISSOR_TEST);
        } else {
          drawFn([wl]);
        }
      }
    };
    if (winds.length) {
      _drawWithOptionalSwipe(winds, (list) => drawWindGlyphs(list, windViewW, windViewH, windCam, _acquireGpuTex));
    }
    if (gpuStreams.length) {
      const sTime = exportStreamTimeSec !== null ? exportStreamTimeSec : (performance.now() * 0.001);
      _drawWithOptionalSwipe(gpuStreams, (list) => drawWindStreamlines(list, windViewW, windViewH, windCam, _acquireGpuTex, sTime));
      if (!exportingFrames) ensureStreamlineLoop();
    }
  }

  if (!skipOverlay) {
    if (!timed) renderOverlay();
  }
}

function renderPlaybackOverlay(now) {
  const animated = layers.some(l => l.visible && l.windA && l.vectorStyle === 'streamlines' && !usesGpuStreamlines(l));
  const progressiveTraj = getActiveTrajectories().some(tr => tr.progressiveDraw);
  const interval = 1000 / ((animated || progressiveTraj) ? 30 : 15);
  if (now - playback.overlayTs < interval - 1) return;
  if (!animated && !playback.overlayPending) return;
  if (animated) advanceStreamlines(now);
  playback.overlayTs = now;
  playback.overlayPending = false;
  renderOverlay();
}

map.on('render', () => {
  if (projState.mode !== 'mercator' || exportingFrames || panelGridActive) return;
  const center = glMap.getCenter(), size = map.getSize();
  if (drawnCamera && drawnCamera[0] === center.lng && drawnCamera[1] === center.lat &&
      drawnCamera[2] === glMap.getZoom() && drawnCamera[3] === size.x && drawnCamera[4] === size.y) return;
  applyInstantFallbackIfClipped();
  render();
});
map.on('move zoom', () => {
  cameraBusyUntil = performance.now() + 200;
  if (projState.mode === 'mercator' && !syncingCamera) notifyParentCamera();
});
map.on('resize', scheduleRender);
map.on('zoomend moveend resize', () => {
  if (projState.mode === 'mercator') scheduleLodRefresh();
});
window.addEventListener('resize', () => { map.invalidateSize(); scheduleRender(); });

// ---------------- 8. Multi-Layer Hover Inspection ----------------
function updateHoverReadout(latlng) {
  if (hudConfig.showHoverHud === false) return;
  const el = document.getElementById('hover-hud');
  const lat = latlng.lat, lon = latlng.lng;
  const parts = [`Lat: ${lat.toFixed(2)}°  Lon: ${lon.toFixed(2)}°`];

  for (const layer of layers) {
    if (!layer.visible || !layer.hasData) continue;
    if (layer.type === 'scalar') {
      const raw = sampleScalarLayer(layer, lat, lon);
      if (raw !== null) {
        const val = raw * Number(layer.scale ?? 1.0) + Number(layer.offset ?? 0.0);
        const un = layer.displayUnit || (layer.meta ? layer.meta.units : '');
        const nm = layer.customName || layer.meta.varName;
        parts.push(`${nm}: ${val.toFixed(2)}${un ? ' ' + un : ''}`);
      }
    } else if (layer.type === 'wind') {
      const uRaw = sampleWindComponent(layer, 0, lat, lon);
      const vRaw = sampleWindComponent(layer, 1, lat, lon);
      if (uRaw !== null && vRaw !== null) {
        const sc = Number(layer.scale ?? 1.0);
        const u = uRaw * sc, v = vRaw * sc;
        const spd = Math.hypot(u, v);
        const dir = (Math.atan2(-u, -v) * 180 / Math.PI + 360) % 360;
        const un = layer.displayUnit || 'm/s';
        parts.push(`Wind: ${spd.toFixed(1)} ${un} @ ${Math.round(dir)}°`);
      }
    }
  }
  el.textContent = parts.join('  |  ');
}

// ---------------- 9. Multi-Layer Frame Loading & 60 FPS Sync ----------------
let loadGeneration = 0;
let loadingTime = false;
let mirrorTime = null;
let mirroringTime = false;
let exportingFrames = false;
let playbackPlan = null;

function frameSources(moving, native = false) {
  const sources = [];
  for (const layer of layers) {
    if (!layer.visible) continue;
    const keys = layer.type === 'scalar' ? [layer.varKey] : [layer.uVarKey, layer.vVarKey];
    if (!keys.every(Boolean)) continue;
    sources.push({ layer, keys, lod: computeDesiredLod(layer, moving, native) });
  }
  return sources;
}

function resolveLayerTimeIdx(layer, masterIdx) {
  const lMax = Math.max(0, (layer.numTimes || numTimes) - 1);
  const mi = Math.max(0, Math.round(masterIdx));
  if (Array.isArray(layer.timeMap) && layer.timeMap.length > 0) {
    const clampedM = Math.min(layer.timeMap.length - 1, mi);
    const mapped = Number(layer.timeMap[clampedM]);
    if (Number.isFinite(mapped)) return Math.max(0, Math.min(lMax, mapped));
  }
  return Math.min(mi, lMax);
}

function planFrame(source, idx) {
  const { layer, keys, dims = layer.dimIndices, lod: { stride, crop } } = source;
  const step = resolveLayerTimeIdx(layer, idx);
  if (source.requests?.has(step)) return source.requests.get(step);
  const requests = keys.map(key => {
    const args = [key, layer.levelIdx || 0, step, dims, stride, crop];
    return { args, key: frameKey(...args) };
  });
  source.requests?.set(step, requests);
  return requests;
}

function planStep(sources, idxA, idxB) {
  const frames = new Map();
  const updates = sources.map(source => {
    const a = planFrame(source, idxA);
    const b = idxB === idxA ? a : planFrame(source, idxB);
    for (const frame of [...a, ...b]) frames.set(frame.key, frame);
    return { source, a, b };
  });
  return { frames, updates };
}

function planPlayback(sources, idxA, idxB) {
  const prev = playbackPlan;
  if (prev && idxA === prev.idxA && idxB === prev.idxB && prev.sources.length === sources.length &&
      sources.every(({layer, lod}, i) => {
        const old = prev.sources[i];
        return old.layer === layer && !layer._fallbackActive && old.lod.stride === lod.stride &&
          cropTag(old.lod.crop) === cropTag(lod.crop);
      })) return prev;
  for (const source of sources) source.requests = new Map();
  const plan = planStep(sources, idxA, idxB);
  prioritizeFrames(new Set(plan.frames.keys()));
  playbackPlan = { ...plan, sources, idxA, idxB, entries: new Map(), fallbackKeys: new Set(), applied: false };
  return playbackPlan;
}

async function fetchPlannedFrames(plan) {
  return new Map(await Promise.all([...plan.frames.values()].map(async req =>
    [req.key, await fetchFrameCached(...req.args)])));
}

function setWindFrames(layer, uA, vA, uB, vB, blend) {
  layer.windA = [uA, vA];
  layer.windB = uA === uB && vA === vB ? layer.windA : [uB, vB];
  layer.meta = uA.meta;
  layer.blend = blend;
  layer.hasData = true;
}

function applyStep(plan, entries, frac) {
  let first = null, labelA = '', labelB = '', hasClockLabel = false;
  for (const update of plan.updates) {
    const { source: { layer, lod }, a, b } = update;
    const [eA, vA] = a.map(f => entries.get(f.key));
    const [eB, vB] = b.map(f => entries.get(f.key));
    const sameBounds = eA && eB && cropTag(eA.meta.crop) === cropTag(eB.meta.crop);
    update.interpolates = sameBounds && (eA !== eB || vA !== vB);
    const blend = update.interpolates ? frac : 0;
    layer.requestedStride = Number(eA.meta.stride || lod.stride || 1);
    layer._fallbackActive = false;
    if (vA) {
      setWindFrames(layer, eA, vA, eB, vB, blend);
    } else {
      layer.gridA = eA.arr;
      layer.gridB = eB.arr;
      layer.meta = eA.meta;
      layer.metaB = eB.meta;
      layer.blend = blend;
      layer.hasData = true;
      uploadLayerTex(layer, 'A', eA);
      if (blend > 0.0005) uploadLayerTex(layer, 'B', eB);
    }
    if (!first) first = eA.meta;
    if (layer.isClockDriver) {
      labelA = eA.meta.timeLabel;
      labelB = eB.meta.timeLabel;
      hasClockLabel = true;
    } else if (!hasClockLabel && (!labelA || (labelA === labelB && eA.meta.timeLabel !== eB.meta.timeLabel))) {
      labelA = eA.meta.timeLabel;
      labelB = eB.meta.timeLabel;
    }
  }
  for (const [key, entry] of entries) {
    if (frameCache.delete(key)) frameCache.set(key, entry);
  }
  plan.labelA = labelA;
  plan.labelB = labelB;
  currentTimeLabel = interpolateTimeLabel(labelA, labelB, frac);
  return first;
}

function timelineBounds() {
  const max = Math.max(0, numTimes - 1);
  const low = Math.min(max, Math.max(0, Number(playback.trimStart || 0)));
  return [low, Math.min(max, Math.max(low, Number(playback.trimEnd ?? max)))];
}

function prefetchSteps(sources, first, low, high, direction) {
  if (!sources.length || low >= high || memoryPressure >= 2) return 0;
  const maxSeconds = playbackProfile.bufferSecs / (memoryPressure + 1);
  const seconds = fetchMs ? Math.min(maxSeconds, 0.35 + 3 * fetchMs * sources.length / 1000) : maxSeconds;
  const horizon = Math.min(high - low, Math.max(2, Math.ceil(playback.stepsPerSec * seconds)));
  const budget = cacheBudget(playbackProfile.frameMiB) * 0.7;
  const seen = new Set();
  let bytes = 0, ready = 0;
  for (let k = 1; k <= horizon; k++) {
    let step = first + direction * k;
    if (step < low || step > high) {
      if (playback.loopMode === 'once') break;
      step = playback.loopMode === 'pingpong'
        ? (step > high ? 2 * high - step : 2 * low - step)
        : low + ((step - low + high - low + 1) % (high - low + 1));
    }
    let complete = true;
    for (const source of sources) {
      for (const req of planFrame(source, step)) {
        if (seen.has(req.key)) {
          complete &&= frameCache.has(req.key);
          continue;
        }
        seen.add(req.key);
        const entry = frameCache.get(req.key);
        const meta = source.layer.meta;
        const stride = source.lod.stride;
        const estimate = meta && cropTag(meta.crop) === cropTag(source.lod.crop) && (meta.stride || 1) === stride
          ? meta.width * meta.height * (meta.dtype === 'uint16' ? 2 : 4)
          : meta ? Math.ceil(meta.origWidth / stride) * Math.ceil(meta.origHeight / stride) *
            (meta.dtype === 'uint16' ? 2 : 4) : 2 * MIB;
        bytes += entry?.arr.byteLength || estimate;
        if (bytes > budget) return ready;
        if (!entry) {
          if (activeFetches >= fetchLimit() - 1 || frameQueue.length) return ready;
          if (!inflightFetches.has(req.key)) fetchFrameCached(...req.args).catch(() => {});
          complete = false;
        }
      }
    }
    if (complete && ready === k - 1) ready++;
  }
  return ready;
}

async function loadAllLayersAtTime(tFloat, fitBounds = false, native = false, moving = playback.playing) {
  const generation = ++loadGeneration;
  clearTimeout(_lodRefreshTimer);
  refreshAfterLoad = false;
  if (layers.length) refreshPlaybackMemory(performance.now());
  playbackPlan = null;
  loadingTime = true;
  const maxIdx = Math.max(0, numTimes - 1);
  const time = Math.max(0, Math.min(maxIdx, Number(tFloat)));
  const idxA = Math.floor(time);
  const frac = playback.smooth ? time - idxA : 0;
  const idxB = frac > 0.0005 ? Math.min(maxIdx, idxA + 1) : idxA;
  const sources = frameSources(moving, native || fitBounds);
  const plan = planStep(sources, idxA, idxB);
  prioritizeFrames(new Set(plan.frames.keys()));
  let entries;
  try {
    entries = await fetchPlannedFrames(plan);
  } catch (error) {
    if (generation !== loadGeneration && !native) return null;
    throw error;
  } finally {
    if (generation === loadGeneration) {
      loadingTime = false;
      neededFrameKeys.clear();
      evictCacheIfNeeded();
    }
  }
  if (generation !== loadGeneration) {
    if (native) throw new Error('Export interrupted by a change of frame');
    return null;
  }
  currentT = time;
  playback.position = time;
  const firstMeta = applyStep(plan, entries, frac);
  if (refreshAfterLoad && !native && !moving) scheduleLodRefresh();
  if (trajFollowCam) centerCameraOnParcel(currentT);
  if (spaghettiState.enabled) refreshSpaghetti(false);

  if (fitBounds && firstMeta) {
    const oLonMin = firstMeta.origLonMin !== undefined ? firstMeta.origLonMin : firstMeta.lonMin;
    const oLonMax = firstMeta.origLonMax !== undefined ? firstMeta.origLonMax : firstMeta.lonMax;
    const oLatMin = firstMeta.origLatMin !== undefined ? firstMeta.origLatMin : firstMeta.latMin;
    const oLatMax = firstMeta.origLatMax !== undefined ? firstMeta.origLatMax : firstMeta.latMax;
    const spanLon = oLonMax - oLonMin;
    if (spanLon >= 350) map.setView([20, 0], 2, { animate: false });
    else map.fitBounds([[oLatMin, oLonMin], [oLatMax, oLonMax]], {
      padding: [24, 24], animate: false,
    });
  }

  updateHUD();
  // CPU particles advance in the live overlay pass; capture itself only reads their trails.
  if (!exportingFrames || layers.some(l => l.visible && l.windA &&
      l.vectorStyle === 'streamlines' && !usesGpuStreamlines(l))) render();
  if (window.MetPlotFigureBuilder && window.MetPlotFigureBuilder.isActive()) {
    window.MetPlotFigureBuilder.onTimeOrLayerChanged();
  }
  return firstMeta;
}

function notifyParentTime(nowMs, force = false) {
  const syncUI = force || nowMs - playback.lastNotifyTs >= 125;
  const mirror = (window.parent._metplotViewCount || 1) > 1 && nowMs - playback.lastMirrorTs >= 32;
  if (!syncUI && !mirror) return;
  if (syncUI) playback.lastNotifyTs = nowMs;
  playback.lastMirrorTs = nowMs;
  window.parent.postMessage({
    type: 'metplot_time_sync',
    t: currentT,
    timeLabel: currentTimeLabel,
    numTimes: numTimes,
    moving: !force,
    syncUI,
  }, '*');
}

async function followPlaybackTime(time, moving) {
  if (exportingFrames) return;
  mirrorTime = { time, moving };
  if (mirroringTime) return;
  mirroringTime = true;
  try {
    while (mirrorTime) {
      const target = mirrorTime;
      mirrorTime = null;
      await loadAllLayersAtTime(target.time, false, false, target.moving).catch(() => {});
    }
  } finally {
    mirroringTime = false;
  }
}

function playbackLoop(nowMs) {
  if (!playback.playing) {
    playback.rafId = null;
    return;
  }
  playback.rafId = requestAnimationFrame(playbackLoop);
  if (numTimes <= 1 || layers.length === 0 || loadingTime || exportingFrames) {
    playback.lastTs = nowMs;
    playback.nextDraw = 0;
    playback.lastRafTs = 0;
    return;
  }
  const rafGap = nowMs - (playback.lastRafTs || nowMs);
  playback.lastRafTs = nowMs;
  if (!playback.buffering && rafGap > 38) {
    playback.slowTicks++;
    playback.fastTicks = 0;
    if (playback.slowTicks >= 3) {
      playback.renderScale = Math.max(0.55, playback.renderScale - 0.15);
      playback.slowTicks = 0;
    }
  } else if (rafGap > 0 && rafGap < 23) {
    playback.fastTicks++;
    playback.slowTicks = 0;
    if (playback.fastTicks >= 150) {
      playback.renderScale = Math.min(1, playback.renderScale + 0.15);
      playback.fastTicks = 0;
    }
  }
  const interval = Math.max(1000 / playbackProfile.fps, Math.min(1000 / 20, playback.renderMs * 2));
  if (!playback.nextDraw) playback.nextDraw = playback.lastTs + interval;
  if (nowMs < playback.nextDraw - 1) return;
  playback.nextDraw += interval;
  if (playback.nextDraw <= nowMs) playback.nextDraw = nowMs + interval;
  refreshPlaybackMemory(nowMs);

  const dtSec = playback.lastTs ? Math.min(0.1, (nowMs - playback.lastTs) / 1000.0) : 0.0;
  playback.lastTs = nowMs;

  const [loIdx, hiIdx] = timelineBounds();
  const loopMode = playback.loopMode || 'loop';
  let dir = loopMode === 'pingpong' ? playback.dir || 1 : 1;
  let position = playback.position + (playback.starting ? 0 : dir * dtSec * playback.stepsPerSec);
  let endedOnce = false;
  if (hiIdx <= loIdx) {
    position = loIdx;
    endedOnce = loopMode === 'once';
  } else if (loopMode === 'pingpong') {
    if (position >= hiIdx) {
      position = hiIdx;
      dir = -1;
    } else if (position <= loIdx) {
      position = loIdx;
      dir = 1;
    }
  } else if (loopMode === 'once') {
    if (position >= hiIdx) {
      position = hiIdx;
      endedOnce = true;
    }
  } else {
    const span = hiIdx - loIdx + 1;
    if (position >= hiIdx + 1) position = loIdx + ((position - loIdx) % span);
  }

  position = Math.max(loIdx, position);
  const nextT = Math.min(hiIdx, position);
  const idxA = Math.floor(nextT);
  const frac = playback.smooth ? nextT - idxA : 0;
  const idxB = frac > 0.0005 ? Math.min(hiIdx, idxA + 1) : idxA;
  const plan = planPlayback(frameSources(true), idxA, idxB);
  const { sources, entries, fallbackKeys } = plan;
  if (entries.size !== plan.frames.size || (fallbackKeys && fallbackKeys.size > 0)) {
    for (const req of plan.frames.values()) {
      const exact = frameCache.get(req.key);
      if (exact) {
        if (fallbackKeys && fallbackKeys.delete(req.key)) {
          plan.applied = false;
        }
        entries.set(req.key, exact);
      } else {
        if (!inflightFetches.has(req.key)) fetchFrameCached(...req.args).catch(() => {});
        if (!entries.has(req.key)) {
          const [vk, lvl, step, dims] = req.args;
          const fb = findCachedGlobalFallback(vk, lvl, dims, step);
          if (fb) {
            entries.set(req.key, fb);
            if (fallbackKeys) fallbackKeys.add(req.key);
          }
        }
      }
    }
  }
  const buffered = prefetchSteps(sources, idxA, loIdx, hiIdx, dir);
  playback.buffered = buffered;
  const stepsLeft = loopMode === 'once' ? hiIdx - idxA : hiIdx - loIdx;
  const warmup = Math.min(stepsLeft, Math.ceil(playback.stepsPerSec / 6), 2);
  const ready = entries.size === plan.frames.size && (!playback.starting || buffered >= warmup ||
    performance.now() >= playback.startDeadline || memoryPressure > 0 || !sources.length);
  if (stats) {
    stats.textContent = `${ready ? playback.stepsPerSec + '×' : 'Buffering'} · ${Math.round(playback.fps)} FPS · ${buffered} steps buffered · ` +
      `${Math.round(playback.renderScale * 100)}% draw resolution · ` +
      `${Math.round(cacheBytes / MIB)}/${Math.round(gpuTexBytes / MIB)} MiB frame/GPU` +
      (measuredRss ? ` · ${(measuredRss / 1e9).toFixed(2)}/${playbackProfile.ramGB} GB RAM (RSS)` : '');
  }
  if (!ready && !playback.buffering) counters.stalls++;
  playback.buffering = !ready;
  if (!ready) {
    renderPlaybackOverlay(nowMs);
    return;
  }
  playback.starting = false;
  playback.dir = dir;
  playback.position = position;
  currentT = nextT;
  const drawStart = performance.now();
  if (!plan.applied || playback.smooth || getActiveTrajectories().length) {
    if (!plan.applied) {
      applyStep(plan, entries, frac);
      plan.applied = true;
    } else {
      for (const update of plan.updates) {
        update.source.layer.blend = update.interpolates ? frac : 0;
      }
      currentTimeLabel = interpolateTimeLabel(plan.labelA, plan.labelB, frac);
    }
    if (trajFollowCam) centerCameraOnParcel(currentT);
    if (spaghettiState.enabled) refreshSpaghetti(false);
    updateHUD();
    render(false, null, null, true);
    playback.overlayPending = true;
    const sinceDraw = (nowMs - (playback.lastDrawTs || nowMs)) / 1000;
    if (sinceDraw > 0) {
      playback.drawInterval = playback.drawInterval ? playback.drawInterval * 0.9 + sinceDraw * 0.1 : sinceDraw;
      playback.fps = 1 / playback.drawInterval;
    }
    playback.lastDrawTs = nowMs;
  }
  renderPlaybackOverlay(nowMs);
  playback.renderMs = playback.renderMs * 0.8 + (performance.now() - drawStart) * 0.2;
  evictCacheIfNeeded();
  if (window.MetPlotFigureBuilder && window.MetPlotFigureBuilder.isActive() && playback._lastFbIdx !== idxA) {
    playback._lastFbIdx = idxA;
    window.MetPlotFigureBuilder.onTimeOrLayerChanged();
  }
  notifyParentTime(nowMs, endedOnce);
  if (endedOnce) {
    playback.playing = false;
    if (playback.rafId) {
      cancelAnimationFrame(playback.rafId);
      playback.rafId = null;
    }
    playbackPlan = null;
    neededFrameKeys.clear();
    loadAllLayersAtTime(currentT).catch(() => {});
    window.parent.postMessage({ type: 'metplot_playback_ended', t: currentT }, '*');
  }
}

function setPlayback(cfg) {
  if (cfg.stepsPerSec !== undefined) playback.stepsPerSec = Math.max(0.1, Number(cfg.stepsPerSec));
  if (cfg.smooth !== undefined) playback.smooth = Boolean(cfg.smooth);
  if (cfg.numTimes !== undefined) numTimes = Math.max(1, Number(cfg.numTimes));
  if (cfg.loopMode !== undefined) {
    playback.loopMode = String(cfg.loopMode || 'loop');
    if (playback.loopMode !== 'pingpong') {
      playback.dir = 1;
      playback.position = currentT;
    }
  }
  if (cfg.trimStart !== undefined) playback.trimStart = Math.max(0, Number(cfg.trimStart || 0));
  if (cfg.trimEnd !== undefined) playback.trimEnd = (cfg.trimEnd === null ? null : Math.max(0, Number(cfg.trimEnd)));
  if (cfg.playing !== undefined) {
    const wantPlay = Boolean(cfg.playing);
    if (wantPlay && !playback.playing) {
      const [loIdx, hiIdx] = timelineBounds();
      if ((playback.loopMode || 'loop') === 'once' && currentT >= hiIdx - 0.001) {
        currentT = loIdx;
      } else if (currentT < loIdx || currentT > hiIdx) {
        currentT = loIdx;
      }
      playback.playing = true;
      playback.starting = true;
      playback.startDeadline = performance.now() + 750;
      playback.lastDrawTs = 0;
      playback.drawInterval = 0;
      playback.lastRafTs = 0;
      playback.buffering = false;
      playback.slowTicks = 0;
      playback.fastTicks = 0;
      playback.fps = 0;
      playback.position = currentT;
      playbackPlan = null;
      playback.nextDraw = 0;
      playback.lastTs = performance.now();
      playback.rafId = requestAnimationFrame(playbackLoop);
    } else if (!wantPlay && playback.playing) {
      playback.playing = false;
      playback.buffering = false;
      if (playback.rafId) {
        cancelAnimationFrame(playback.rafId);
        playback.rafId = null;
      }
      playbackPlan = null;
      neededFrameKeys.clear();
      if (cfg.restoreQuality !== false) loadAllLayersAtTime(currentT).catch(() => {});
      if (cfg.notify !== false) notifyParentTime(performance.now(), true);
    }
  }
}

