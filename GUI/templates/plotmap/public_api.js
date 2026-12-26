// ---------------- 11. Public API exposed to NiceGUI parent ----------------
window.MetPlotGL = {
  getPlaybackStats,
  followPlaybackTime,
  syncLayers(layerSpecs, activeId, maxTimes, fitBounds = false, generation = frameGeneration, time = null, smooth = playback.smooth) {
    mirrorTime = null;
    playback.smooth = smooth;
    scalarUniformLayer = null;
    if (generation !== frameGeneration) {
      spaghettiRequest?.controller.abort();
      spaghettiRequest = null;
      spaghettiState.data = null;
      spaghettiState.lastTimeIdx = -1;
      frameGeneration = generation;
      frameCache.clear();
      cacheBytes = 0;
      neededFrameKeys.clear();
      clearGpuTexCache();
      fetchMs = 0;
      for (const layer of layers) {
        if (layer.cmapTex && gl) gl.deleteTexture(layer.cmapTex);
      }
      layers = [];
      currentT = 0;
    }
    // Preserve GPU textures & cached grids for existing layer IDs
    const byId = new Map(layers.map(l => [l.id, l]));
    const nextLayers = [];
    for (const spec of layerSpecs) {
      const prev = byId.get(spec.id) || {};
      const merged = { ...prev, ...spec };
      if (!merged.visible) {
        merged.hasData = false;
        merged.gridA = null;
        merged.gridB = null;
        merged.windA = null;
        merged.windB = null;
        merged._streamState = null;
        merged._staticStreamCache = null;
      }
      if (merged.type === 'scalar') {
        const prevStopsJson = prev._stopsJson || '';
        const newStopsJson = JSON.stringify(spec.cmapStops || []);
        if (newStopsJson !== prevStopsJson || !merged.cmapTex) {
          merged._stopsJson = newStopsJson;
          uploadLayerCmap(merged);
        }
      }
      nextLayers.push(merged);
    }
    // Clean up colormap textures of removed layers (data textures are owned by gpuTexCache)
    const keptIds = new Set(nextLayers.map(l => l.id));
    for (const old of layers) {
      if (!keptIds.has(old.id) && gl) {
        if (old.cmapTex) gl.deleteTexture(old.cmapTex);
      }
    }
    if (!nextLayers.length) {
      clearGpuTexCache();
      frameCache.clear();
      cacheBytes = 0;
    }
    layers = nextLayers;
    evictCacheIfNeeded();
    trimGpuTexCache();
    activeLayerId = activeId;
    numTimes = Math.max(1, Number(maxTimes || 1));
    return loadAllLayersAtTime(time ?? currentT, fitBounds);
  },

  updateLayerStyle(layerId, patch) {
    const layer = layers.find(l => l.id === layerId);
    if (!layer) return;
    playbackPlan = null;
    scalarUniformLayer = null;
    Object.assign(layer, patch);
    if (patch.cmapStops && layer.type === 'scalar') {
      const stops = JSON.stringify(patch.cmapStops);
      if (stops !== layer._stopsJson || !layer.cmapTex) {
        layer._stopsJson = stops;
        uploadLayerCmap(layer);
      }
    }
    updateHUD();
    if (window.MetPlotFigureBuilder && window.MetPlotFigureBuilder.isActive()) {
      window.MetPlotFigureBuilder.renderAllWidgets();
    }
    scheduleRender();
    if (panelGridActive) {
      renderPanelGridPass(currentT);
    }
  },

  setActiveLayer(layerId) {
    activeLayerId = layerId;
    updateHUD();
    if (window.MetPlotFigureBuilder && window.MetPlotFigureBuilder.isActive()) {
      window.MetPlotFigureBuilder.onTimeOrLayerChanged();
    }
  },

  scrubTime(time) {
    if (exportingFrames) return;
    if (playback.playing) this.setPlayback({playing: false, restoreQuality: false, notify: false});
    return this.loadTime(time);
  },

  loadTime(tFloat, fitBounds = false, native = false) {
    mirrorTime = null;
    if (panelGridActive) {
      return renderPanelGridPass(Math.round(tFloat));
    }
    return loadAllLayersAtTime(tFloat, fitBounds, native);
  },

  setPlayback(cfg) {
    if (panelGridActive) {
      if (cfg.playing !== undefined) playback.playing = Boolean(cfg.playing);
      if (cfg.stepsPerSec !== undefined) playback.stepsPerSec = Math.max(0.25, Number(cfg.stepsPerSec));
      if (cfg.numTimes !== undefined) numTimes = Math.max(1, Number(cfg.numTimes));
      if (playback.playing) {
        schedulePanelGridPlayStep();
      } else {
        stopPanelGridPlayback();
      }
      return { time: currentT };
    }
    setPlayback(cfg);
    return { time: currentT, timeLabel: currentTimeLabel };
  },
  setBasemap,
  setBasemapConfig,
  setTileOverlays,
  setVectorBorders,
  setSpaghettiConfig,
  setTrajectories,
  setTrajFollowCam,
  setProjection,
  getProjectionState,
  setCanvasTheme,
  applyCameraSync,
  setSwipeCompare,
  setViewBounds(bbox) {
    if (Array.isArray(bbox) && bbox.length === 4) {
      map.fitBounds([[bbox[1], bbox[2]], [bbox[0], bbox[3]]], { animate: false });
    }
  },

  setRenderQuality(cfg) {
    if (cfg.blendMode !== undefined) {
      renderQuality.blendMode = String(cfg.blendMode || 'normal');
      canvas.style.mixBlendMode = renderQuality.blendMode;
    }
    render();
  },

  setHudConfig(cfg) {
    Object.assign(hudConfig, cfg);
    const cb = document.getElementById('colorbar-hud');
    cb.classList.remove('pos-bottom-center', 'pos-top-right', 'pos-dock-bottom');
    if (cfg.colorbarPos === 'bottom-center') cb.classList.add('pos-bottom-center');
    else if (cfg.colorbarPos === 'top-right') cb.classList.add('pos-top-right');
    else if (cfg.colorbarPos === 'dock-bottom') cb.classList.add('pos-dock-bottom');
    const wm = document.getElementById('watermark-hud');
    if (cfg.watermark && cfg.watermark.trim()) {
      wm.textContent = cfg.watermark.trim();
      wm.style.display = 'block';
    } else {
      wm.style.display = 'none';
    }
    if (cfg.showZoomControl !== undefined) {
      const zc = document.querySelector('.maplibregl-ctrl-top-left');
      if (zc) zc.style.display = hudConfig.showZoomControl ? '' : 'none';
      const titleHud = document.getElementById('title-hud');
      if (titleHud) titleHud.style.left = (hudConfig.showZoomControl && projState.mode === 'mercator') ? '56px' : '14px';
    }
    if (cfg.showHoverHud !== undefined) {
      const hh = document.getElementById('hover-hud');
      if (hh) hh.style.display = hudConfig.showHoverHud ? '' : 'none';
    }
    applyColorbarDock();
    updateHUD();
    render();
  },

  setMapLabels(lbls) {
    mapLabels = Array.isArray(lbls) ? lbls : [];
    renderOverlay();
  },

  setLabelPlacementMode(enabled, text, color) {
    labelPlaceMode = Boolean(enabled);
    pendingLabelText = text || 'Label';
    pendingLabelColor = color || '#ffffff';
    const mapEl = document.getElementById('map');
    if (labelPlaceMode) {
      mapEl.classList.add('label-place-cursor');
      _showHintBanner(`Place Label: Click map to drop "${pendingLabelText}"`, '#f87171');
    } else {
      mapEl.classList.remove('label-place-cursor');
      _hideHintBanner();
    }
  },

  getRegionBounds() { return regionBounds; },
  getCurrentViewBounds() {
    const b = map.getBounds();
    return [
      Number(b.getNorth().toFixed(3)),
      Number(b.getSouth().toFixed(3)),
      Number(b.getWest().toFixed(3)),
      Number(b.getEast().toFixed(3)),
    ];
  },
  clearRegionBox() {
    regionBounds = null;
    renderOverlay();
  },
  fitDataBounds() {
    const first = layers.find(l => l.hasData && l.meta);
    if (!first) return;
    const m = first.meta;
    const latMin = m.origLatMin !== undefined ? m.origLatMin : m.latMin;
    const latMax = m.origLatMax !== undefined ? m.origLatMax : m.latMax;
    const lonMin = m.origLonMin !== undefined ? m.origLonMin : m.lonMin;
    const lonMax = m.origLonMax !== undefined ? m.origLonMax : m.lonMax;
    if (projState.mode === 'mercator') {
      map.fitBounds([[latMin, lonMin], [latMax, lonMax]], { padding: [24, 24] });
      return;
    }
    const lonSpan = lonMax - lonMin;
    if (lonSpan >= 350) {
      projState.panX = 0.0;
      projState.panY = 0.0;
      projState.scale = projState.mode === 'equirectangular' ? 0.50 : (_isPolarMode() ? 0.84 : 0.82);
      render();
      notifyParentCamera();
      scheduleLodRefresh();
      return;
    }
    const midLon = (((lonMin + lonMax) * 0.5 + 540) % 360) - 180;
    const midLat = (latMin + latMax) * 0.5;
    projState.centerLon = midLon;
    if (_isPolarMode()) {
      const size = map.getSize();
      const aspect = Math.max(0.2, (size.x || 1) / Math.max(1, size.y || 1));
      const DEG = Math.PI / 180;
      const rhoMax = _polarRhoMax();
      const isNorth = projState.mode === 'polar_north';
      let minPx = Infinity, maxPx = -Infinity, minPy = Infinity, maxPy = -Infinity;
      for (let i = 0; i <= 8; i++) {
        const la = latMin + (latMax - latMin) * (i / 8);
        if ((isNorth && la < -50) || (!isNorth && la > 50)) continue;
        const rNorm = Math.tan(((isNorth ? (90 - la) : (90 + la)) * DEG) * 0.5) / rhoMax;
        if (rNorm > 1.05) continue;
        for (let j = 0; j <= 8; j++) {
          const lo = lonMin + (lonMax - lonMin) * (j / 8);
          const dlon = (lo - midLon) * DEG;
          const px = rNorm * Math.sin(dlon);
          const py = (isNorth ? -1 : 1) * rNorm * Math.cos(dlon);
          if (px < minPx) minPx = px;
          if (px > maxPx) maxPx = px;
          if (py < minPy) minPy = py;
          if (py > maxPy) maxPy = py;
        }
      }
      if (Number.isFinite(minPx) && maxPx > minPx && maxPy > minPy) {
        const spanX = Math.max(0.08, maxPx - minPx);
        const spanY = Math.max(0.08, maxPy - minPy);
        const scX = (aspect * 1.72) / spanX;
        const scY = 1.72 / spanY;
        projState.scale = Math.max(0.5, Math.min(6.0, Math.min(scX, scY)));
        projState.panX = -0.5 * (minPx + maxPx) * projState.scale;
        projState.panY = -0.5 * (minPy + maxPy) * projState.scale;
        _clampProjPan(aspect);
      } else {
        projState.panX = 0.0;
        projState.panY = 0.0;
        projState.scale = 0.84;
      }
    } else {
      projState.centerLat = Math.max(-85, Math.min(85, midLat));
      projState.panX = 0.0;
      projState.panY = 0.0;
      const maxSpan = Math.max(15, Math.max(lonSpan, latMax - latMin));
      projState.scale = Math.max(0.5, Math.min(6.0, 140.0 / maxSpan));
    }
    render();
    notifyParentCamera();
    scheduleLodRefresh();
  },
  setDataBoxOnly,
  runExport,
  beginFrameExport,
  finishFrameExport,
  setExportViewport,
  restoreExportViewport,
  compositeFrameToBlob,
  renderPanelGrid,
  closePanelGrid,
  uploadPanelGridPng,
  exportPanelGridVideo,
  setAnalysisPickMode,
  clearAnalysisGraphics,
  setFigureMode(active, editMode, layout) {
    if (!window.MetPlotFigureBuilder) return;
    window.MetPlotFigureBuilder.setMode(active, editMode, layout);
    updateHUD();
    render();
  },
  setFigureEditMode(editMode) {
    if (window.MetPlotFigureBuilder) window.MetPlotFigureBuilder.setEditMode(editMode);
  },
  setFigureLayout(layout) {
    if (window.MetPlotFigureBuilder) window.MetPlotFigureBuilder.setLayout(layout);
  },
  updateFigureConfig(patch) {
    if (window.MetPlotFigureBuilder) window.MetPlotFigureBuilder.updateFigureConfig(patch);
  },
  addFigureWidget(type) {
    return window.MetPlotFigureBuilder ? window.MetPlotFigureBuilder.addWidget(type) : null;
  },
  updateFigureWidget(widgetId, patch) {
    if (window.MetPlotFigureBuilder) window.MetPlotFigureBuilder.updateWidget(widgetId, patch);
  },
  deleteFigureWidget(widgetId) {
    if (window.MetPlotFigureBuilder) window.MetPlotFigureBuilder.deleteWidget(widgetId);
  },
  selectFigureWidget(widgetId) {
    if (window.MetPlotFigureBuilder) window.MetPlotFigureBuilder.selectWidget(widgetId);
  },
};

if (window.MetPlotFigureBuilder) {
  window.MetPlotFigureBuilder.init({
    getLayers: () => layers,
    getPrimaryScalarLayer: () => getPrimaryScalarLayer(),
    getViewportBbox: () => {
      if (projState.mode === 'mercator') {
        const b = map.getBounds();
        return [
          Number(b.getNorth().toFixed(4)),
          Number(b.getSouth().toFixed(4)),
          Number(b.getWest().toFixed(4)),
          Number(b.getEast().toFixed(4)),
        ];
      }
      if (projState.mode === 'polar_north') {
        const bLat = Math.max(0, Math.min(70, Number(projState.polarMinLat || 0)));
        return [90, bLat, -180, 180];
      }
      if (projState.mode === 'polar_south') {
        const bLat = Math.max(0, Math.min(70, Number(projState.polarMinLat || 0)));
        return [-bLat, -90, -180, 180];
      }
      return [90, -90, -180, 180];
    },
    getMetersPerPixel: () => {
      const size = map.getSize();
      const H = Math.max(1, size.y);
      const W = Math.max(1, size.x);
      if (projState.mode === 'mercator') {
        const c = map.getCenter();
        const z = map.getZoom();
        return 156543.03392 * Math.cos((c.lat * Math.PI) / 180) / Math.pow(2, z);
      }
      const R_EARTH = 6371000.0;
      const rimR = Math.max(4, projState.scale * (H * 0.5));
      if (_isPolarMode()) {
        const rhoMax = _polarRhoMax();
        const cLL = unprojectXY(W * 0.5, H * 0.5, W, H);
        let rhoCenter = 0.0;
        if (cLL) {
          const absLat = Math.abs(cLL[0]);
          rhoCenter = Math.tan(((90.0 - absLat) * Math.PI) / 360.0);
        }
        return (2.0 * R_EARTH * rhoMax) / (rimR * (1.0 + rhoCenter * rhoCenter));
      }
      if (projState.mode === 'orthographic') {
        return R_EARTH / rimR;
      }
      return (Math.PI * R_EARTH) / Math.max(1, projState.scale * H);
    },
    projectGeoToAxesXY: (lat, lon, W, H) => {
      const size = map.getSize();
      const aw = W || size.x;
      const ah = H || size.y;
      const pt = projectLatLon(lat, lon, aw, ah);
      return pt ? { x: pt[0], y: pt[1] } : null;
    },
    unprojectAxesXY: (x, y) => {
      const size = map.getSize();
      const ll = unprojectXY(x, y, size.x, size.y);
      return ll ? { lat: ll[0], lon: ll[1] } : null;
    },
    onAxesResize: () => {
      map.invalidateSize({ animate: false });
      resizeCanvases();
      render();
    },
    getEvalContext: () => {
      const primary = getPrimaryScalarLayer() || layers.find(l => l.visible) || layers[0];
      const b = projState.mode === 'mercator' ? map.getBounds() : null;
      return {
        activeVarKey: primary ? (primary.varKey || primary.uVarKey || null) : null,
        timeIdx: Math.round(currentT || 0),
        levelIdx: primary ? (primary.levelIdx || 0) : 0,
        dimIndices: primary ? (primary.dimIndices || {}) : {},
        bbox: b ? [b.getNorth(), b.getSouth(), b.getWest(), b.getEast()] : null,
        metaContext: {
          var: primary ? (primary.customName || (primary.meta && primary.meta.varName) || primary.varKey || '') : '',
          units: primary ? (primary.displayUnit || (primary.meta && primary.meta.units) || '') : '',
          valid_time: currentTimeLabel || '',
          num_steps: numTimes || 1,
        },
      };
    },
  });
  map.on('moveend zoomend', () => {
    if (window.MetPlotFigureBuilder.isActive()) {
      window.MetPlotFigureBuilder.onMapMoved();
    }
    if (projState.mode === 'mercator' && window.parent && window.parent !== window) {
      try {
        const b = map.getBounds();
        window.parent.postMessage({
          type: 'metplot_view_box',
          bbox: [b.getNorth(), b.getSouth(), b.getWest(), b.getEast()],
        }, '*');
      } catch (_) {}
    }
  });
}

window.addEventListener('keydown', (e) => {
  const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
  if (tag === 'input' || tag === 'textarea' || tag === 'select' || (e.target && e.target.isContentEditable)) return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const key = e.key;
  if (key === 'Escape') {
    if (typeof panelGridActive !== 'undefined' && panelGridActive) {
      e.preventDefault();
      if (typeof closePanelGrid === 'function') closePanelGrid();
      return;
    }
    if ((typeof analysisPickMode !== 'undefined' && analysisPickMode) || (typeof labelPlacementMode !== 'undefined' && labelPlacementMode)) {
      e.preventDefault();
      if (typeof setAnalysisPickMode === 'function') setAnalysisPickMode(null);
      if (typeof setLabelPlacementMode === 'function') setLabelPlacementMode(false, '', '#ffffff');
      if (window.parent && window.parent !== window) {
        window.parent.postMessage({ type: 'metplot_pick_cancelled' }, '*');
      }
      return;
    }
  }
  if ([' ', 'ArrowLeft', 'ArrowRight', 'Home', 'End', '[', ']', 'f', 'F', 'Escape'].includes(key)) {
    if (window.parent && window.parent !== window) {
      e.preventDefault();
      window.parent.postMessage({ type: 'metplot_hotkey', key, shiftKey: Boolean(e.shiftKey) }, '*');
    }
  }
});
