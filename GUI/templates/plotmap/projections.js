// ---------------- 4. Multi-Layer State & Shared Frame Cache ----------------
let layers = [];          // Ordered bottom -> top
let activeLayerId = null; // Layer whose colorbar is displayed in HUD
let numTimes = 1;
let currentT = 0.0;
let currentTimeLabel = '';

// Display options
const renderQuality = {
  blendMode: 'normal',
};
canvas.style.mixBlendMode = renderQuality.blendMode;

// ---------------- Multi-Projection Engine (Mercator / Orthographic / Polar N & S / Equirectangular) ----------------
const PROJ_MODES = { mercator: 0, orthographic: 1, polar_north: 2, polar_south: 3, equirectangular: 4 };
const projState = {
  mode: 'mercator',
  centerLon: 0,
  centerLat: 30,
  scale: 0.84,
  panX: 0.0,
  panY: 0.0,
  polarMinLat: 0.0,
  showGraticule: true,
  showGratLabels: true,
  gratSpacing: 'auto',
  rimStyle: 'crisp',
  discBackdrop: 'auto',
  theme: 'dark',
};
let projDragging = false;
let projDragStart = null;

function _isPolarMode() {
  return projState.mode === 'polar_north' || projState.mode === 'polar_south';
}

function _polarRhoMax() {
  const bLat = Math.max(-15, Math.min(75, Number(projState.polarMinLat ?? 0)));
  return Math.tan(((90.0 - bLat) * Math.PI) / 360.0);
}

function _getDiscGeometry(W, H) {
  const isDisc = (projState.mode === 'orthographic' || projState.mode === 'polar_north' || projState.mode === 'polar_south');
  if (!isDisc) return { isDisc: false, cx: W * 0.5, cy: H * 0.5, rimR: 0 };
  const halfH = H * 0.5;
  return {
    isDisc: true,
    cx: W * 0.5 + (projState.panX || 0) * halfH,
    cy: H * 0.5 - (projState.panY || 0) * halfH,
    rimR: Math.max(4, projState.scale * halfH),
  };
}

function _projBgColor() {
  if (projState.mode === 'mercator') return '#0f1117';
  return projState.theme === 'light' ? '#f8fafc' : '#081529';
}

function _discBackdropRGBA() {
  const mode = projState.discBackdrop || 'auto';
  if (mode === 'transparent') return null;
  if (mode === 'black') return [0.0, 0.0, 0.0, 1.0];
  if (mode === 'navy') return [0.027, 0.078, 0.149, 1.0];
  if (mode === 'white') return [1.0, 1.0, 1.0, 1.0];
  return projState.theme === 'light'
    ? [0.902, 0.933, 0.969, 1.0]
    : [0.008, 0.016, 0.035, 1.0];
}

function _clampProjPan(aspect) {
  if (!_isPolarMode()) {
    projState.panX = 0.0;
    projState.panY = 0.0;
    return;
  }
  const maxPan = Math.max(0.5, projState.scale * 1.15);
  const maxPanX = maxPan * Math.max(1.0, aspect || 1.0);
  projState.panX = Math.max(-maxPanX, Math.min(maxPanX, Number(projState.panX) || 0.0));
  projState.panY = Math.max(-maxPan, Math.min(maxPan, Number(projState.panY) || 0.0));
}

function setCanvasTheme(theme) {
  projState.theme = (theme === 'light') ? 'light' : 'dark';
  const isLight = projState.theme === 'light';
  document.documentElement.style.setProperty('--mp-canvas-bg', _projBgColor());
  const titleHud = document.getElementById('title-hud');
  const cbHud = document.getElementById('colorbar-hud');
  if (titleHud) {
    titleHud.style.background = isLight ? 'rgba(248, 250, 252, 0.88)' : 'rgba(18, 18, 24, 0.84)';
    titleHud.style.color = isLight ? '#0f172a' : '#f3f4f6';
    titleHud.style.borderColor = isLight ? 'rgba(15, 23, 42, 0.14)' : 'rgba(255, 255, 255, 0.14)';
    const subEl = document.getElementById('hud-time-sub');
    if (subEl) subEl.style.color = isLight ? '#475569' : '#cbd5e1';
  }
  if (cbHud) {
    cbHud.style.background = isLight ? 'rgba(248, 250, 252, 0.90)' : 'rgba(18, 18, 24, 0.84)';
    cbHud.style.color = isLight ? '#0f172a' : '#f3f4f6';
    cbHud.style.borderColor = isLight ? 'rgba(15, 23, 42, 0.14)' : 'rgba(255, 255, 255, 0.14)';
    const tEl = document.getElementById('colorbar-title');
    if (tEl) tEl.style.color = isLight ? '#0f172a' : '#e2e8f0';
    const ticksEl = document.getElementById('colorbar-ticks');
    if (ticksEl) ticksEl.style.color = isLight ? '#334155' : '#cbd5e1';
  }
  render();
}

function setProjection(cfg) {
  if (!cfg) return;
  const prevMode = projState.mode;
  if (cfg.mode && cfg.mode in PROJ_MODES) projState.mode = cfg.mode;
  if (cfg.centerLon !== undefined) projState.centerLon = ((Number(cfg.centerLon) + 540) % 360) - 180;
  if (cfg.centerLat !== undefined) projState.centerLat = Math.max(-89, Math.min(89, Number(cfg.centerLat)));
  if (cfg.scale !== undefined) projState.scale = Math.max(0.25, Math.min(8.0, Number(cfg.scale)));
  if (cfg.panX !== undefined) projState.panX = Number(cfg.panX) || 0.0;
  if (cfg.panY !== undefined) projState.panY = Number(cfg.panY) || 0.0;
  if (cfg.polarMinLat !== undefined) projState.polarMinLat = Math.max(0, Math.min(70, Number(cfg.polarMinLat)));
  if (cfg.showGraticule !== undefined) projState.showGraticule = Boolean(cfg.showGraticule);
  if (cfg.showGratLabels !== undefined) projState.showGratLabels = Boolean(cfg.showGratLabels);
  if (cfg.gratSpacing !== undefined) projState.gratSpacing = String(cfg.gratSpacing || 'auto');
  if (cfg.rimStyle !== undefined) projState.rimStyle = String(cfg.rimStyle || 'crisp');
  if (cfg.discBackdrop !== undefined) projState.discBackdrop = String(cfg.discBackdrop || 'auto');

  const isMerc = projState.mode === 'mercator';
  const mapEl = document.getElementById('map');
  mapEl.style.visibility = isMerc ? 'visible' : 'hidden';
  const titleHud = document.getElementById('title-hud');
  if (titleHud) titleHud.style.left = (isMerc && hudConfig.showZoomControl) ? '56px' : '14px';
  document.documentElement.style.setProperty('--mp-canvas-bg', _projBgColor());
  applyColorbarDock();
  canvas.style.pointerEvents = isMerc ? 'none' : 'auto';
  canvas.style.cursor = isMerc ? '' : ((analysisPickMode || labelPlaceMode) ? 'crosshair' : 'grab');
  if (cfg.reset) {
    if (cfg.centerLon === undefined) {
      projState.centerLon = _isPolarMode() ? 0 : 20;
    }
    projState.centerLat = (projState.mode === 'polar_south') ? -90 : (projState.mode === 'polar_north' ? 90 : 30);
    projState.scale = (projState.mode === 'equirectangular') ? 0.50 : (_isPolarMode() ? 0.84 : 0.82);
    projState.panX = 0.0;
    projState.panY = 0.0;
  } else if (prevMode !== projState.mode && (projState.mode === 'orthographic' || projState.mode === 'mercator')) {
    projState.panX = 0.0;
    projState.panY = 0.0;
  }
  const size = map.getSize();
  _clampProjPan((size.x || 1) / Math.max(1, size.y || 1));
  render();
  scheduleLodRefresh();
  if (window.MetPlotFigureBuilder && window.MetPlotFigureBuilder.isActive()) {
    window.MetPlotFigureBuilder.onMapMoved();
  }
}

function getProjectionState() {
  return {
    mode: projState.mode,
    centerLon: projState.centerLon,
    centerLat: projState.centerLat,
    scale: projState.scale,
    panX: projState.panX,
    panY: projState.panY,
    polarMinLat: projState.polarMinLat,
    showGraticule: projState.showGraticule,
    showGratLabels: projState.showGratLabels,
    gratSpacing: projState.gratSpacing,
    rimStyle: projState.rimStyle,
    discBackdrop: projState.discBackdrop,
  };
}

// Interactive drag-to-rotate, right/shift-drag-to-pan & wheel zoom-to-cursor for non-Mercator projections
canvas.addEventListener('contextmenu', (e) => {
  if (_isPolarMode()) e.preventDefault();
});
canvas.addEventListener('mousedown', (e) => {
  if (projState.mode === 'mercator') return;
  if (e.button !== 0 && e.button !== 1 && e.button !== 2) return;
  if (!_isPolarMode() && e.button !== 0) return;
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  const disc = _getDiscGeometry(rect.width, rect.height);
  const isPan = _isPolarMode() && (e.button === 2 || e.button === 1 || e.shiftKey);
  projDragging = true;
  projDragStart = {
    x: e.clientX,
    y: e.clientY,
    lon: projState.centerLon,
    lat: projState.centerLat,
    panX: projState.panX || 0.0,
    panY: projState.panY || 0.0,
    isPan,
    startAngle: Math.atan2(my - disc.cy, mx - disc.cx),
    startRadius: Math.hypot(mx - disc.cx, my - disc.cy),
    cx: disc.cx,
    cy: disc.cy,
    H: Math.max(1, rect.height),
    aspect: rect.width / Math.max(1, rect.height),
  };
  canvas.style.cursor = isPan ? 'move' : 'grabbing';
});
window.addEventListener('mousemove', (e) => {
  if (projState.mode !== 'mercator') {
    const rect = canvas.getBoundingClientRect();
    const ll = unprojectXY(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
    if (ll) {
      updateHoverReadout({ lat: ll[0], lng: ll[1] });
    } else {
      const hoverEl = document.getElementById('hover-hud');
      if (hoverEl) hoverEl.textContent = 'Move cursor over projection disc to inspect values';
    }
  }
  if (!projDragging || !projDragStart) return;
  const dx = e.clientX - projDragStart.x;
  const dy = e.clientY - projDragStart.y;
  if (projDragStart.isPan && _isPolarMode()) {
    const halfH = projDragStart.H * 0.5;
    projState.panX = projDragStart.panX + dx / halfH;
    projState.panY = projDragStart.panY - dy / halfH;
    _clampProjPan(projDragStart.aspect);
  } else if (_isPolarMode()) {
    if (projDragStart.startRadius > 24) {
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const curAngle = Math.atan2(my - projDragStart.cy, mx - projDragStart.cx);
      let da = curAngle - projDragStart.startAngle;
      while (da > Math.PI) da -= Math.PI * 2;
      while (da < -Math.PI) da += Math.PI * 2;
      const deltaDeg = (da * 180) / Math.PI;
      const rawLon = (projState.mode === 'polar_north')
        ? (projDragStart.lon + deltaDeg)
        : (projDragStart.lon - deltaDeg);
      projState.centerLon = ((rawLon + 540) % 360) - 180;
    } else {
      const sens = 0.35 / Math.max(0.3, projState.scale);
      projState.centerLon = ((projDragStart.lon - dx * sens) + 540) % 360 - 180;
    }
  } else {
    const sens = 0.35 / Math.max(0.3, projState.scale);
    projState.centerLon = ((projDragStart.lon - dx * sens) + 540) % 360 - 180;
    projState.centerLat = Math.max(-85, Math.min(85, projDragStart.lat + dy * sens));
  }
  scheduleRender();
  notifyParentCamera();
});
window.addEventListener('mouseup', (e) => {
  if (projDragging) {
    const wasPan = Boolean(projDragStart && projDragStart.isPan);
    const moved = projDragStart ? Math.hypot(e.clientX - projDragStart.x, e.clientY - projDragStart.y) : 99;
    projDragging = false;
    projDragStart = null;
    if (projState.mode !== 'mercator') {
      canvas.style.cursor = (analysisPickMode || labelPlaceMode) ? 'crosshair' : 'grab';
      // Treat stationary left-click (< 5px movement) as map click for Skew-T / Meteogram / Cross-Sec / Pins!
      if (!wasPan && moved < 5 && (analysisPickMode || labelPlaceMode)) {
        const rect = canvas.getBoundingClientRect();
        const ll = unprojectXY(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
        if (ll) handleMapClickLatLon(ll[0], ll[1]);
      }
      if (moved >= 5 && window.MetPlotFigureBuilder && window.MetPlotFigureBuilder.isActive()) {
        window.MetPlotFigureBuilder.onMapMoved();
      }
    }
  }
});
canvas.addEventListener('dblclick', () => {
  if (!_isPolarMode() || analysisPickMode || labelPlaceMode) return;
  projState.panX = 0.0;
  projState.panY = 0.0;
  projState.scale = 0.84;
  scheduleRender();
  notifyParentCamera();
  scheduleLodRefresh();
  if (window.MetPlotFigureBuilder && window.MetPlotFigureBuilder.isActive()) {
    window.MetPlotFigureBuilder.onMapMoved();
  }
});
canvas.addEventListener('wheel', (e) => {
  if (projState.mode === 'mercator') return;
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.12 : 0.89;
  const oldScale = projState.scale;
  const minSc = _isPolarMode() ? 0.35 : 0.25;
  const newScale = Math.max(minSc, Math.min(8.0, oldScale * factor));
  if (_isPolarMode()) {
    const rect = canvas.getBoundingClientRect();
    const W = Math.max(1, rect.width);
    const H = Math.max(1, rect.height);
    const aspect = W / H;
    const u = (e.clientX - rect.left) / W;
    const v = (e.clientY - rect.top) / H;
    const sx = (u * 2.0 - 1.0) * aspect;
    const sy = 1.0 - v * 2.0;
    const px = (sx - (projState.panX || 0.0)) / Math.max(0.05, oldScale);
    const py = (sy - (projState.panY || 0.0)) / Math.max(0.05, oldScale);
    projState.scale = newScale;
    projState.panX = sx - px * newScale;
    projState.panY = sy - py * newScale;
    if (factor < 1.0 && newScale < 1.05) {
      if (newScale <= 0.86) {
        projState.panX = 0.0;
        projState.panY = 0.0;
      } else {
        const ease = Math.max(0.0, Math.min(1.0, (newScale - 0.86) / (1.05 - 0.86)));
        projState.panX *= ease;
        projState.panY *= ease;
      }
    }
    _clampProjPan(aspect);
  } else {
    projState.scale = newScale;
  }
  scheduleRender();
  notifyParentCamera();
  scheduleLodRefresh();
  if (window.MetPlotFigureBuilder && window.MetPlotFigureBuilder.isActive()) {
    window.MetPlotFigureBuilder.onMapMoved();
  }
}, { passive: false });

let syncingCamera = false;
function notifyParentCamera() {
  if (syncingCamera || !window.parent._metplotSyncCamera || (window.parent._metplotViewCount || 1) < 2) return;
  if (projState.mode === 'mercator') {
    const c = map.getCenter();
    window.parent.postMessage({
      type: 'metplot_camera_sync',
      mode: 'mercator',
      lat: c.lat,
      lng: c.lng,
      zoom: map.getZoom(),
    }, '*');
  } else {
    window.parent.postMessage({
      type: 'metplot_camera_sync',
      mode: projState.mode,
      centerLon: projState.centerLon,
      centerLat: projState.centerLat,
      scale: projState.scale,
      panX: projState.panX,
      panY: projState.panY,
      polarMinLat: projState.polarMinLat,
    }, '*');
  }
}
function applyCameraSync(cam) {
  if (!cam) return;
  syncingCamera = true;
  try {
    if (cam.mode === 'mercator' && projState.mode === 'mercator') {
      map.setView([cam.lat, cam.lng], cam.zoom, { animate: false });
    } else if (cam.mode !== 'mercator' && projState.mode !== 'mercator') {
      if (cam.centerLon !== undefined) projState.centerLon = Number(cam.centerLon);
      if (!_isPolarMode() && cam.centerLat !== undefined) {
        projState.centerLat = Number(cam.centerLat);
      }
      if (cam.scale !== undefined) projState.scale = Number(cam.scale);
      if (_isPolarMode()) {
        if (cam.panX !== undefined) projState.panX = Number(cam.panX) || 0.0;
        if (cam.panY !== undefined) projState.panY = Number(cam.panY) || 0.0;
        if (cam.polarMinLat !== undefined) projState.polarMinLat = Math.max(0, Math.min(70, Number(cam.polarMinLat)));
      }
      scheduleRender();
    }
  } finally {
    setTimeout(() => { syncingCamera = false; }, 20);
  }
}

function projectLatLon(lat, lon, W, H, allowOutsideRim = false) {
  if (projState.mode === 'mercator') {
    const pt = map.latLngToContainerPoint([lat, lon]);
    return [pt.x, pt.y];
  }
  const aspect = W / Math.max(1, H);
  const sc = projState.scale;
  const DEG = Math.PI / 180;
  let px = 0, py = 0;

  if (projState.mode === 'orthographic') {
    const phi = lat * DEG, lam = lon * DEG;
    const phi0 = projState.centerLat * DEG, lam0 = projState.centerLon * DEG;
    const cosC = Math.sin(phi0) * Math.sin(phi) + Math.cos(phi0) * Math.cos(phi) * Math.cos(lam - lam0);
    if (cosC < (allowOutsideRim ? -0.12 : 0)) return null; // far side of globe
    px = Math.cos(phi) * Math.sin(lam - lam0);
    py = Math.cos(phi0) * Math.sin(phi) - Math.sin(phi0) * Math.cos(phi) * Math.cos(lam - lam0);
  } else if (projState.mode === 'polar_north') {
    if (lat < -70) return null;
    const rhoMax = _polarRhoMax();
    const rNorm = Math.tan((90 - lat) * DEG * 0.5) / rhoMax;
    if (rNorm > (allowOutsideRim ? 1.45 : 1.0005)) return null;
    const dlon = (lon - projState.centerLon) * DEG;
    px = rNorm * Math.sin(dlon);
    py = -rNorm * Math.cos(dlon);
  } else if (projState.mode === 'polar_south') {
    if (lat > 70) return null;
    const rhoMax = _polarRhoMax();
    const rNorm = Math.tan((90 + lat) * DEG * 0.5) / rhoMax;
    if (rNorm > (allowOutsideRim ? 1.45 : 1.0005)) return null;
    const dlon = (lon - projState.centerLon) * DEG;
    px = rNorm * Math.sin(dlon);
    py = rNorm * Math.cos(dlon);
  } else {
    // Equirectangular
    let dlon = ((lon - projState.centerLon) + 540) % 360 - 180;
    px = dlon / 90.0;
    py = (lat - projState.centerLat) / 90.0;
  }

  const u = ((px * sc + (projState.panX || 0.0)) / aspect + 1.0) * 0.5;
  const v = (1.0 - (py * sc + (projState.panY || 0.0))) * 0.5;
  return [u * W, v * H];
}

function unprojectXY(screenX, screenY, W, H) {
  if (projState.mode === 'mercator') {
    const ll = map.containerPointToLatLng([screenX, screenY]);
    return [ll.lat, ll.lng];
  }
  const aspect = W / Math.max(1, H);
  const sc = Math.max(0.05, projState.scale);
  const u = screenX / Math.max(1, W);
  const v = screenY / Math.max(1, H);
  const px = (((u * 2.0 - 1.0) * aspect) - (projState.panX || 0.0)) / sc;
  const py = ((1.0 - v * 2.0) - (projState.panY || 0.0)) / sc;
  const RAD2DEG = 180 / Math.PI;
  const DEG = Math.PI / 180;

  if (projState.mode === 'orthographic') {
    const rho = Math.hypot(px, py);
    if (rho > 1.0) return null;
    const c = Math.asin(Math.min(1.0, rho));
    const lat0 = projState.centerLat * DEG, lon0 = projState.centerLon * DEG;
    const sinC = Math.sin(c), cosC = Math.cos(c);
    const lat = Math.asin(Math.max(-1, Math.min(1, cosC * Math.sin(lat0) + (rho > 1e-6 ? (py * sinC * Math.cos(lat0)) / rho : 0)))) * RAD2DEG;
    let lon = (lon0 + Math.atan2(px * sinC, rho * Math.cos(lat0) * cosC - py * Math.sin(lat0) * sinC)) * RAD2DEG;
    lon = ((lon + 180) % 360 + 360) % 360 - 180;
    return [lat, lon];
  } else if (projState.mode === 'polar_north') {
    const rNorm = Math.hypot(px, py);
    if (rNorm > 1.0) return null;
    const rho = rNorm * _polarRhoMax();
    const lat = 90.0 - 2.0 * Math.atan(rho) * RAD2DEG;
    let lon = projState.centerLon + Math.atan2(px, -py) * RAD2DEG;
    lon = ((lon + 180) % 360 + 360) % 360 - 180;
    return [lat, lon];
  } else if (projState.mode === 'polar_south') {
    const rNorm = Math.hypot(px, py);
    if (rNorm > 1.0) return null;
    const rho = rNorm * _polarRhoMax();
    const lat = -90.0 + 2.0 * Math.atan(rho) * RAD2DEG;
    let lon = projState.centerLon + Math.atan2(px, py) * RAD2DEG;
    lon = ((lon + 180) % 360 + 360) % 360 - 180;
    return [lat, lon];
  } else {
    const lat = projState.centerLat + py * 90.0;
    if (lat < -90 || lat > 90) return null;
    let lon = projState.centerLon + px * 90.0;
    lon = ((lon + 180) % 360 + 360) % 360 - 180;
    return [lat, lon];
  }
}

function getEffectiveDpr() {
  const cap = playback.playing ? (memoryPressure || playbackProfile.fps <= 24 ? 1 : 1.5) : 2;
  return Math.min(window.devicePixelRatio || 1, cap);
}

const playback = {
  playing: false,
  smooth: true,
  stepsPerSec: 2.0,
  rafId: null,
  lastTs: 0,
  lastNotifyTs: 0,
  lastMirrorTs: 0,
  position: 0,
  renderMs: 0,
  fps: 0,
  renderScale: 1,
  slowTicks: 0,
  fastTicks: 0,
  overlayTs: 0,
  overlayPending: false,
  buffering: false,
  starting: false,
  buffered: 0,
};

const playbackProfile = window.__METPLOT_PLAYBACK__ || {
  ramGB: 3, frameMiB: 256, textureMiB: 160, workers: 2, decodeThreads: 6, fps: 45, bufferSecs: 1.5,
};
const MIB = 1024 * 1024;
const MIN_LOD_PIXELS = 250000;
let memoryPressure = 0;
let nextMemoryCheck = 0;
let measuredRss = 0;
const frameCache = new Map();
const inflightFetches = new Map();
const frameQueue = [];
let frameGeneration = 0;
let activeFetches = 0;
let neededFrameKeys = new Set();
let cacheBytes = 0;
let pythonFrameBytes = 0;
let fetchMs = 0;
const counters = { draws: 0, uploads: 0, reads: 0, cancelled: 0, stalls: 0 };
const stats = window.__METPLOT_PLAYBACK_STATS__ ? document.createElement('div') : null;
if (stats) {
  stats.style.cssText = 'position:absolute;right:8px;bottom:35px;z-index:20;pointer-events:none;background:#101827dc;color:white;padding:5px 8px;border-radius:4px;font:11px monospace';
  document.body.append(stats);
}

function cacheBudget(mib) {
  return Math.floor(mib * MIB / (window.parent._metplotViewCount || 1)) >> memoryPressure;
}

function fetchLimit() {
  const conc = playbackProfile.decodeThreads || playbackProfile.workers || 2;
  return Math.max(2, conc + 1 - memoryPressure);
}

function refreshPlaybackMemory(now) {
  if (now < nextMemoryCheck) return;
  nextMemoryCheck = now + 5000;
  const read = window.parent._metplotReadPlaybackMemory || (() => fetch('/api/plot/playback-memory').then(r => r.json()));
  read().then(({ rss, pressure, pythonFrameBytes: packed }) => {
    measuredRss = rss;
    pythonFrameBytes = packed || 0;
    memoryPressure = pressure || 0;
    evictCacheIfNeeded();
    trimGpuTexCache();
  }).catch(() => {});
}

function getPlaybackStats() {
  return {
    time: currentT, playing: playback.playing, buffering: playback.buffering,
    bufferedSteps: playback.buffered, fps: playback.fps, drawMs: playback.renderMs,
    frameBytes: cacheBytes, textureBytes: gpuTexBytes, rss: measuredRss,
    renderScale: playback.renderScale, pythonFrameBytes, fetchMs, activeFetches,
    queued: frameQueue.length, ...counters,
  };
}

function evictCacheIfNeeded() {
  const budget = cacheBudget(playbackProfile.frameMiB);
  for (const [key, entry] of frameCache) {
    if (cacheBytes <= budget && frameCache.size <= 520) break;
    if (neededFrameKeys.has(key)) continue;
    frameCache.delete(key);
    cacheBytes -= entry.arr.byteLength;
  }
}

// Dedicated Binary WebSocket client (separate port from NiceGUI -> zero UI blocking)
const textDecoder = new TextDecoder('utf-8');
let gridWs = null;
let gridWsConnecting = null;
let wsReqCounter = 1;
const wsPending = new Map(); // reqId -> { resolve, reject }

function ensureGridWs() {
  const port = window.__METPLOT_WS_PORT__;
  if (!port) return Promise.resolve(null);
  if (gridWs && gridWs.readyState === WebSocket.OPEN) return Promise.resolve(gridWs);
  if (gridWsConnecting) return gridWsConnecting;

  gridWsConnecting = new Promise((resolve) => {
    const ws = new WebSocket(`ws://127.0.0.1:${port}`);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => {
      gridWs = ws;
      gridWsConnecting = null;
      resolve(ws);
    };
    ws.onmessage = (ev) => {
      if (typeof ev.data === 'string') {
        try {
          const errObj = JSON.parse(ev.data);
          const p = wsPending.get(errObj.reqId);
          if (p) {
            wsPending.delete(errObj.reqId);
            p.reject(new Error(errObj.error || 'Grid WS error'));
          }
        } catch (e) {}
        return;
      }
      const buf = ev.data;
      const dv = new DataView(buf);
      const headerLen = dv.getUint32(0, true);
      const headerBytes = new Uint8Array(buf, 4, headerLen);
      const meta = JSON.parse(textDecoder.decode(headerBytes));
      const p = wsPending.get(meta.reqId);
      if (!p) return;
      wsPending.delete(meta.reqId);
      if (p.timer) clearTimeout(p.timer);
      const dataOffset = 4 + headerLen;
      const isU16 = meta.dtype === 'rgba8' ? 2 : (meta.dtype === 'uint16' ? 1 : 0);
      // Zero-copy aligned TypedArray view directly over the WebSocket ArrayBuffer!
      const arr = isU16 === 2
        ? new Uint8Array(buf, dataOffset)
        : (isU16 === 1 ? new Uint16Array(buf, dataOffset) : new Float32Array(buf, dataOffset));
      p.resolve({ arr, isU16, meta });
    };
    ws.onerror = () => {
      gridWsConnecting = null;
      resolve(null);
    };
    ws.onclose = () => {
      if (gridWs === ws) gridWs = null;
      for (const [, p] of wsPending) {
        if (p.timer) clearTimeout(p.timer);
        p.reject(new Error('Grid WS closed'));
      }
      wsPending.clear();
    };
  });
  return gridWsConnecting;
}
ensureGridWs();

function computeDesiredStride(meta, windSpacing = 0) {
  if (!meta || meta.isRgb) return 1;
  const origW = Number(meta.origWidth || meta.width || 0);
  const origH = Number(meta.origHeight || meta.height || 0);
  if (origW * origH < MIN_LOD_PIXELS) return 1;

  const size = map.getSize();
  const cssW = Math.max(200, size.x || canvas.clientWidth || 1000);
  const oLonMin = meta.origLonMin !== undefined ? Number(meta.origLonMin) : Number(meta.lonMin);
  const oLonMax = meta.origLonMax !== undefined ? Number(meta.origLonMax) : Number(meta.lonMax);
  const dataLonSpan = Math.max(1.0, Math.abs(oLonMax - oLonMin));

  let visLon = dataLonSpan;
  if (projState.mode === 'mercator') {
    const tl = map.containerPointToLatLng([0, 0]);
    const br = map.containerPointToLatLng([size.x, size.y]);
    visLon = Math.min(360.0, Math.max(1.0, Math.abs(br.lng - tl.lng)));
  } else {
    visLon = Math.min(360.0, Math.max(10.0, 180.0 * Math.max(1, size.x / Math.max(1, size.y)) / Math.max(0.25, projState.scale)));
  }
  const visibleCells = (Math.min(visLon, dataLonSpan) / dataLonSpan) * origW;
  const cellsPerPixel = playbackProfile.fps <= 24 ? 0.5 : playbackProfile.fps >= 60 ? 1 : 0.65;
  const stride = windSpacing
    ? visibleCells * Math.max(16, windSpacing) / (cssW * 5)
    : visibleCells / (cssW * cellsPerPixel);
  return Math.max(1, Math.min(4, Math.floor(stride)));
}

function computeDesiredCrop(meta, stride) {
  if (!meta || stride !== 1 || projState.mode !== 'mercator') return null;
  const origW = Number(meta.origWidth || meta.width || 0);
  const origH = Number(meta.origHeight || meta.height || 0);
  if (origW * origH < MIN_LOD_PIXELS) return null;

  const oLatMin = meta.origLatMin !== undefined ? Number(meta.origLatMin) : Number(meta.latMin);
  const oLatMax = meta.origLatMax !== undefined ? Number(meta.origLatMax) : Number(meta.latMax);
  const oLonMin = meta.origLonMin !== undefined ? Number(meta.origLonMin) : Number(meta.lonMin);
  const oLonMax = meta.origLonMax !== undefined ? Number(meta.origLonMax) : Number(meta.lonMax);
  const dataLatSpan = Math.max(1.0, oLatMax - oLatMin);
  const dataLonSpan = Math.max(1.0, oLonMax - oLonMin);

  const size = map.getSize();
  const tl = map.containerPointToLatLng([0, 0]);
  const br = map.containerPointToLatLng([size.x, size.y]);
  const vN = Math.min(oLatMax, Math.max(oLatMin, tl.lat));
  const vS = Math.min(oLatMax, Math.max(oLatMin, br.lat));
  const vW = tl.lng;
  const vE = br.lng;
  if (vN <= vS || vE <= vW) return null;
  if (vW < oLonMin - 0.5 || vE > oLonMax + 0.5) return null;
  if ((vE - vW) > 150 || (vN - vS) > 100) return null;

  const cur = Array.isArray(meta.crop) && meta.crop.length === 4 ? meta.crop : null;
  if (cur) {
    const [curS, curN, curW, curE] = cur;
    const inLat = (vS >= curS + 1.5 || curS <= oLatMin + 0.5) && (vN <= curN - 1.5 || curN >= oLatMax - 0.5);
    const inLon = (vW >= curW + 1.5 || curW <= oLonMin + 0.5) && (vE <= curE - 1.5 || curE >= oLonMax - 0.5);
    const notTooBig = (curN - curS) <= Math.max(30, (vN - vS) * 3.8) && (curE - curW) <= Math.max(40, (vE - vW) * 3.8);
    if (inLat && inLon && notTooBig) return cur;
  }

  const padLat = Math.max(8, (vN - vS) * 0.45);
  const padLon = Math.max(8, (vE - vW) * 0.45);
  const cS = Math.max(oLatMin, Math.floor((vS - padLat) / 10) * 10);
  const cN = Math.min(oLatMax, Math.ceil((vN + padLat) / 10) * 10);
  const cW = Math.max(oLonMin, Math.floor((vW - padLon) / 10) * 10);
  const cE = Math.min(oLonMax, Math.ceil((vE + padLon) / 10) * 10);

  const areaFrac = ((cN - cS) * (cE - cW)) / (dataLatSpan * dataLonSpan);
  if (areaFrac >= 0.58) return null;
  return [cS, cN, cW, cE];
}

function cropTag(crop) {
  if (!Array.isArray(crop) || crop.length !== 4) return 'c0';
  return `c${crop[0]},${crop[1]},${crop[2]},${crop[3]}`;
}

let cameraBusyUntil = 0;

function isLayerCropClipped(meta) {
  if (!meta || !Array.isArray(meta.crop) || projState.mode !== 'mercator') return false;
  const size = map.getSize();
  const tl = map.containerPointToLatLng([0, 0]);
  const br = map.containerPointToLatLng([size.x, size.y]);
  return (br.lat < meta.latMin - 0.5) || (tl.lat > meta.latMax + 0.5)
    || (tl.lng < meta.lonMin - 0.5) || (br.lng > meta.lonMax + 0.5);
}

function computeDesiredLod(layer, moving = playback.playing, native = false) {
  if (native) return { stride: 1, crop: null };
  if (moving && layer.meta && !layer._fallbackActive && performance.now() < cameraBusyUntil && !isLayerCropClipped(layer.meta)) {
    return {
      stride: Math.max(1, Number(layer.requestedStride || layer.meta.stride || 1)),
      crop: Array.isArray(layer.meta.crop) && layer.meta.crop.length === 4 ? layer.meta.crop : null,
    };
  }
  const crop = computeDesiredCrop(layer.meta, 1);
  if (crop || !moving) return { stride: 1, crop };
  const glyphSpacing = layer.type === 'wind' && !String(layer.vectorStyle).includes('streamlines')
    ? Number(layer.spacing || 36) : 0;
  return { stride: computeDesiredStride(layer.meta, glyphSpacing), crop: null };
}

function findCachedGlobalFallback(varKey, levelIdx, dimIndices, idx) {
  for (const s of [1, 2, 3, 4]) {
    const fk = frameKey(varKey, levelIdx, idx, dimIndices, s, null);
    if (frameCache.has(fk)) return frameCache.get(fk);
  }
  return null;
}

function applyInstantFallbackIfClipped() {
  if (projState.mode !== 'mercator' || !layers.length) return;
  const size = map.getSize();
  const tl = map.containerPointToLatLng([0, 0]);
  const br = map.containerPointToLatLng([size.x, size.y]);
  const vN = tl.lat, vS = br.lat, vW = tl.lng, vE = br.lng;
  const idxA = Math.floor(currentT);

  for (const layer of layers) {
    if (!layer.visible || !layer.meta || !Array.isArray(layer.meta.crop)) continue;
    const clipped = (vS < layer.meta.latMin - 0.5) || (vN > layer.meta.latMax + 0.5)
      || (vW < layer.meta.lonMin - 0.5) || (vE > layer.meta.lonMax + 0.5);
    if (!clipped) continue;

    const a = resolveLayerTimeIdx(layer, idxA);
    if (layer.type === 'scalar' && layer.varKey) {
      const fb = findCachedGlobalFallback(layer.varKey, layer.levelIdx || 0, layer.dimIndices, a);
      if (fb) {
        layer.gridA = fb.arr;
        layer.gridB = fb.arr;
        layer.blend = 0.0;
        layer.meta = fb.meta;
        layer.metaB = fb.meta;
        layer.requestedStride = Number(fb.meta.stride || 1);
        layer._fallbackActive = true;
        uploadLayerTex(layer, 'A', fb);
      }
    } else if (layer.type === 'wind' && layer.uVarKey && layer.vVarKey) {
      const fbU = findCachedGlobalFallback(layer.uVarKey, layer.levelIdx || 0, layer.dimIndices, a);
      const fbV = findCachedGlobalFallback(layer.vVarKey, layer.levelIdx || 0, layer.dimIndices, a);
      if (fbU && fbV) {
        layer.requestedStride = Math.max(Number(fbU.meta.stride || 1), Number(fbV.meta.stride || 1));
        layer._fallbackActive = true;
        setWindFrames(layer, fbU, fbV, fbU, fbV, 0);
      }
    }
  }
}

let _lodRefreshTimer = null;
let refreshAfterLoad = false;
function scheduleLodRefresh() {
  if (!layers.length) return;
  if (loadingTime) {
    refreshAfterLoad = true;
    return;
  }
  let needsRefresh = false;
  for (const layer of layers) {
    if (!layer.visible || !layer.meta) continue;
    const origPx = Number(layer.meta.origWidth || layer.meta.width || 0) * Number(layer.meta.origHeight || layer.meta.height || 0);
    if (origPx < MIN_LOD_PIXELS) continue;
    const want = computeDesiredLod(layer);
    const curCropTag = cropTag(layer.meta.crop);
    if (layer._fallbackActive || want.stride !== (layer.requestedStride || layer.meta.stride || 1) || cropTag(want.crop) !== curCropTag) {
      needsRefresh = true;
      break;
    }
  }
  if (!needsRefresh) return;
  if (_lodRefreshTimer) clearTimeout(_lodRefreshTimer);
  _lodRefreshTimer = setTimeout(() => {
    _lodRefreshTimer = null;
    if (!playback.playing && !exportingFrames && !panelGridActive) {
      if (loadingTime) {
        refreshAfterLoad = true;
        return;
      }
      loadAllLayersAtTime(currentT, false).catch(() => {});
    }
  }, 160);
}

function frameKey(varKey, levelIdx, idx, dimIndices, stride = 1, crop = null) {
  const dk = dimIndices ? JSON.stringify(dimIndices, Object.keys(dimIndices).sort()) : '';
  const s = Math.max(1, Number(stride || 1));
  return `${frameGeneration}|${varKey}|${levelIdx}|${dk}|${idx}|s${s}|${cropTag(crop)}`;
}

function pumpFrameQueue() {
  while (activeFetches < fetchLimit() && frameQueue.length) {
    const job = frameQueue.shift();
    activeFetches++;
    job.start();
  }
}

function prioritizeFrames(keys) {
  neededFrameKeys = keys;
  for (let i = frameQueue.length - 1; i >= 0; i--) {
    const job = frameQueue[i];
    if (keys.has(job.key)) continue;
    frameQueue.splice(i, 1);
    inflightFetches.delete(job.key);
    counters.cancelled++;
    job.cancel();
  }
}

function fetchFrameCached(varKey, levelIdx, idx, dimIndices = null, stride = 1, crop = null) {
  const reqStride = Math.max(1, Number(stride || 1));
  const reqCrop = (reqStride === 1 && Array.isArray(crop) && crop.length === 4) ? crop : null;
  const k = frameKey(varKey, levelIdx, idx, dimIndices, reqStride, reqCrop);
  if (frameCache.has(k)) {
    const hit = frameCache.get(k);
    frameCache.delete(k);
    frameCache.set(k, hit);
    return Promise.resolve(hit);
  }
  if (inflightFetches.has(k)) return inflightFetches.get(k);

  const generation = frameGeneration;
  const read = async () => {
    const started = performance.now();
    counters.reads++;
    const ws = await ensureGridWs();
    let arr, isU16, meta;
    if (ws && ws.readyState === WebSocket.OPEN) {
      const reqId = wsReqCounter++;
      const payload = { reqId, varKey, timeIdx: idx, levelIdx, dimIndices: dimIndices || {}, stride: reqStride, generation };
      if (reqCrop) payload.crop = reqCrop;
      const res = await new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          if (wsPending.delete(reqId)) {
            reject(new Error('Grid WS request timed out'));
          }
        }, 20000);
        wsPending.set(reqId, { resolve, reject, timer });
        ws.send(JSON.stringify(payload));
      });
      ({ arr, isU16, meta } = res);
    } else {
      const diParam = dimIndices && Object.keys(dimIndices).length
        ? `&dim_indices=${encodeURIComponent(JSON.stringify(dimIndices))}`
        : '';
      const cropParam = reqCrop ? `&crop=${encodeURIComponent(reqCrop.join(','))}` : '';
      const url = `/api/plot/grid?var_key=${encodeURIComponent(varKey)}&time_idx=${idx}&level_idx=${levelIdx}${diParam}&stride=${reqStride}${cropParam}&generation=${generation}`;
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`Grid fetch failed: ${resp.status}`);
      meta = JSON.parse(resp.headers.get('X-Grid-Meta'));
      const buf = await resp.arrayBuffer();
      isU16 = meta.dtype === 'rgba8' ? 2 : (meta.dtype === 'uint16' ? 1 : 0);
      arr = isU16 === 2
        ? new Uint8Array(buf)
        : (isU16 === 1 ? new Uint16Array(buf) : new Float32Array(buf));
    }

    const entry = { key: k, idx, arr, isU16, meta };
    if (generation === frameGeneration && layers.length && !frameCache.has(k)) {
      const elapsed = performance.now() - started;
      fetchMs = fetchMs ? 0.8 * fetchMs + 0.2 * elapsed : elapsed;
      frameCache.set(k, entry);
      cacheBytes += arr.byteLength;
      evictCacheIfNeeded();
    }
    return entry;
  };

  const prom = new Promise((resolve, reject) => {
    frameQueue.push({
      key: k,
      cancel: () => reject(new DOMException('Frame no longer requested', 'AbortError')),
      start: () => read().then(resolve, reject).finally(() => {
        activeFetches--;
        pumpFrameQueue();
      }),
    });
  }).finally(() => {
    if (inflightFetches.get(k) === prom) inflightFetches.delete(k);
  });
  inflightFetches.set(k, prom);
  pumpFrameQueue();
  return prom;
}

function buildLUTArray(stops) {
  const lut = new Uint8Array(256 * 4);
  const sorted = [...stops].sort((a, b) => a[0] - b[0]);
  for (let i = 0; i < 256; i++) {
    const t = i / 255.0;
    let s0 = sorted[0], s1 = sorted[sorted.length - 1];
    for (let j = 0; j < sorted.length - 1; j++) {
      if (t >= sorted[j][0] && t <= sorted[j + 1][0]) {
        s0 = sorted[j]; s1 = sorted[j + 1]; break;
      }
    }
    const span = Math.max(s1[0] - s0[0], 1e-6);
    const f = Math.max(0, Math.min(1, (t - s0[0]) / span));
    lut[i * 4 + 0] = Math.round(s0[1] + (s1[1] - s0[1]) * f);
    lut[i * 4 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * f);
    lut[i * 4 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * f);
    lut[i * 4 + 3] = 255;
  }
  return lut;
}

function uploadLayerCmap(layer) {
  if (!gl || layer.type !== 'scalar' || !layer.cmapStops) return;
  layer.cmapLUT = buildLUTArray(layer.cmapStops);
  gl.activeTexture(gl.TEXTURE1);
  if (!layer.cmapTex) layer.cmapTex = makeCmapTex();
  gl.bindTexture(gl.TEXTURE_2D, layer.cmapTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, layer.cmapLUT);
}

// Bounded GPU Texture LRU Ring: eliminates repeated texSubImage2D uploads during cached playback
const gpuTexCache = new Map(); // entry.key -> { tex, bytes, spec, isU16, qRange }
let gpuTexBytes = 0;

function _collectPinnedGpuKeys() {
  const pinned = new Set();
  for (const l of layers) {
    if (!l.visible || !l.hasData) continue;
    if (l.uploadedKeyA) pinned.add(l.uploadedKeyA);
    if (l.blend > 0.0005 && l.uploadedKeyB) pinned.add(l.uploadedKeyB);
    if (usesGpuWind(l) || usesGpuStreamlines(l)) {
      if (l.windA) for (const frame of l.windA) pinned.add(frame.key);
      if (l.blend > 0.0005 && l.windB) for (const frame of l.windB) pinned.add(frame.key);
    }
  }
  return pinned;
}

function clearGpuTexCache() {
  if (gl) {
    for (const item of gpuTexCache.values()) {
      if (item && item.tex) gl.deleteTexture(item.tex);
    }
  }
  gpuTexCache.clear();
  gpuTexBytes = 0;
}

function trimGpuTexCache(needBytes = 0, spec = null) {
  const budget = cacheBudget(playbackProfile.textureMiB);
  if (gpuTexBytes + needBytes <= budget && gpuTexCache.size < 128) return null;
  const pinned = _collectPinnedGpuKeys();
  let recycledTex = null;
  for (const [key, item] of gpuTexCache) {
    if (gpuTexBytes + needBytes <= budget && gpuTexCache.size < 128) break;
    if (pinned.has(key)) continue;
    gpuTexCache.delete(key);
    gpuTexBytes -= item.bytes;
    if (!recycledTex && item.spec === spec) {
      recycledTex = item.tex;
    } else {
      gl.deleteTexture(item.tex);
    }
  }
  return recycledTex;
}

function _acquireGpuTex(entry, unit) {
  if (gpuTexCache.has(entry.key)) {
    const hit = gpuTexCache.get(entry.key);
    gpuTexCache.delete(entry.key);
    gpuTexCache.set(entry.key, hit);
    return hit;
  }
  const w = entry.meta.width;
  const h = entry.meta.height;
  const texKind = entry.isU16;
  const spec = `${w}x${h}:${texKind}`;
  const needBytes = entry.arr.byteLength;
  counters.uploads++;
  const recycledTex = trimGpuTexCache(needBytes, spec);
  gl.activeTexture(unit);
  const tex = recycledTex || makeDataTex();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  if (texKind === 2) {
    if (tex._allocSpec === spec) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, entry.arr);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, entry.arr);
      tex._allocSpec = spec;
    }
  } else if (texKind === 1) {
    const bytes = new Uint8Array(entry.arr.buffer, entry.arr.byteOffset, entry.arr.byteLength);
    if (tex._allocSpec === spec) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RG, gl.UNSIGNED_BYTE, bytes);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG8, w, h, 0, gl.RG, gl.UNSIGNED_BYTE, bytes);
      tex._allocSpec = spec;
    }
  } else {
    if (tex._allocSpec === spec) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RED, gl.FLOAT, entry.arr);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, w, h, 0, gl.RED, gl.FLOAT, entry.arr);
      tex._allocSpec = spec;
    }
  }

  const item = {
    tex,
    bytes: needBytes,
    spec,
    isU16: texKind,
    qRange: [entry.meta.frameMin, entry.meta.frameMax],
  };
  gpuTexCache.set(entry.key, item);
  gpuTexBytes += needBytes;
  return item;
}

function uploadLayerTex(layer, slot, entry) {
  if (!gl || !entry) return;
  scalarUniformLayer = null;
  const cached = gpuTexCache.get(entry.key);
  if (layer[`uploadedKey${slot}`] === entry.key && cached && cached.tex === layer[`tex${slot}`]) {
    layer[`isU16${slot}`] = cached.isU16;
    layer[`qRange${slot}`] = cached.qRange;
    return;
  }

  const unit = slot === 'A' ? gl.TEXTURE0 : gl.TEXTURE2;
  const item = _acquireGpuTex(entry, unit);
  layer[`tex${slot}`] = item.tex;
  layer[`uploadedKey${slot}`] = entry.key;
  layer[`isU16${slot}`] = item.isU16;
  layer[`qRange${slot}`] = item.qRange;
}

function parseUtcMs(label) {
  if (!label) return null;
  const m = /^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2})/.exec(label.trim());
  if (!m) return null;
  const ms = Date.parse(`${m[1]}T${m[2]}:00Z`);
  return Number.isFinite(ms) ? ms : null;
}

function formatUtcMs(ms) {
  const d = new Date(ms);
  const pad = (n) => String(n).padStart(2, '0');
  return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ` +
         `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())} UTC`;
}

function interpolateTimeLabel(labelA, labelB, blend) {
  if (!labelB || blend <= 0.001) return labelA || '';
  if (blend >= 0.999) return labelB || '';
  const msA = parseUtcMs(labelA);
  const msB = parseUtcMs(labelB);
  if (msA !== null && msB !== null) return formatUtcMs(msA + (msB - msA) * blend);
  return blend < 0.5 ? labelA : labelB;
}

function formatNum(v) {
  if (!Number.isFinite(v)) return '';
  const abs = Math.abs(v);
  if (abs >= 10000 || (abs > 0 && abs < 0.01)) return v.toExponential(1);
  if (abs >= 100) return v.toFixed(0);
  if (abs >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

function getPrimaryScalarLayer() {
  const active = layers.find(l => l.id === activeLayerId && l.type === 'scalar' && l.visible && l.hasData && !(l.meta && l.meta.isRgb));
  if (active) return active;
  return layers.find(l => l.type === 'scalar' && l.visible && l.hasData && !(l.meta && l.meta.isRgb)) || null;
}

let _lastCbKey = '';
function drawColorbar() {
  const primary = getPrimaryScalarLayer();
  const cbHud = document.getElementById('colorbar-hud');
  if (!primary || !hudConfig.showColorbar || !primary.cmapLUT) {
    cbHud.style.display = 'none';
    _lastCbKey = '';
    return;
  }
  const cbDpr = Math.min(2, Math.max(1, Math.round(window.devicePixelRatio || 1)));
  const cbKey = `${primary.id}|${primary.vmin}|${primary.vmax}|${primary.mode}|${primary.contourLevels}|${primary.contourStep || 0}|${cbDpr}|${primary._stopsJson || ''}|${primary.customName || ''}|${primary.displayUnit || ''}|${primary.meta ? primary.meta.varName : ''}`;
  if (cbKey === _lastCbKey && cbHud.style.display === 'block') return;
  _lastCbKey = cbKey;
  cbHud.style.display = 'block';
  const cbCanvas = document.getElementById('colorbar-canvas');
  const cssW = 260, cssH = 14;
  if (cbCanvas.width !== cssW * cbDpr || cbCanvas.height !== cssH * cbDpr) {
    cbCanvas.width = cssW * cbDpr;
    cbCanvas.height = cssH * cbDpr;
    cbCanvas.style.width = `${cssW}px`;
    cbCanvas.style.height = `${cssH}px`;
  }
  const ctx = cbCanvas.getContext('2d');
  const w = cbCanvas.width, h = cbCanvas.height;
  const img = ctx.createImageData(w, h);
  const levels = (primary.contourStep && Number(primary.contourStep) > 0)
    ? Math.max(1, Math.round((Number(primary.vmax) - Number(primary.vmin)) / Number(primary.contourStep)))
    : Math.max(primary.contourLevels, 2);
  const stepped = (primary.mode === 1 || primary.mode === 3);

  for (let x = 0; x < w; x++) {
    let t = x / (w - 1);
    if (stepped) t = (Math.floor(Math.min(t, 0.99999) * levels) + 0.5) / levels;
    const idx = Math.min(255, Math.max(0, Math.round(t * 255))) * 4;
    const r = primary.cmapLUT[idx], g = primary.cmapLUT[idx + 1], b = primary.cmapLUT[idx + 2];
    for (let y = 0; y < h; y++) {
      const p = (y * w + x) * 4;
      img.data[p] = r; img.data[p + 1] = g; img.data[p + 2] = b; img.data[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  const span = primary.vmax - primary.vmin;
  for (let i = 0; i < 5; i++) {
    const el = document.getElementById('cb-t' + i);
    if (el) el.textContent = formatNum(primary.vmin + span * (i / 4));
  }
  const unitStr = primary.displayUnit || (primary.meta ? primary.meta.units : '');
  const nameStr = primary.customName || (primary.meta ? primary.meta.varName : '');
  document.getElementById('colorbar-title').textContent = unitStr ? `${nameStr} (${unitStr})` : nameStr;
}

function updateHUD() {
  const titleHud = document.getElementById('title-hud');
  const cbHud = document.getElementById('colorbar-hud');
  const wmHud = document.getElementById('watermark-hud');
  if (window.MetPlotFigureBuilder && window.MetPlotFigureBuilder.isActive()) {
    if (titleHud.style.display !== 'none') titleHud.style.display = 'none';
    if (cbHud.style.display !== 'none') cbHud.style.display = 'none';
    if (wmHud.style.display !== 'none') wmHud.style.display = 'none';
    return;
  }
  const anyVisible = layers.some(l => l.visible && l.hasData);
  const activeTraj = getActiveTrajectories();
  const customTitleText = (hudConfig.customTitle || '').trim();
  const customSubText = (hudConfig.customSubtitle || '').trim();
  const hasCustomText = Boolean(customTitleText || customSubText);
  if ((!anyVisible && activeTraj.length === 0 && !hasCustomText) || !hudConfig.showTitle) {
    titleHud.style.display = 'none';
  } else {
    titleHud.style.display = 'block';
    let titleText = customTitleText;
    if (!titleText) {
      const names = layers
        .filter(l => l.visible && l.hasData)
        .map(l => {
          if (l.type === 'wind') return l.customName || `Wind (${l.displayUnit || 'm/s'})`;
          const nm = l.customName || (l.meta ? l.meta.varName : '');
          const un = l.displayUnit || (l.meta ? l.meta.units : '');
          return un ? `${nm} [${un}]` : nm;
        });
      if (!names.length && activeTraj.length > 0) {
        const trajNames = layers
          .filter(l => l.visible && l.type === 'trajectory')
          .map(l => l.customName || 'Air Parcel Trajectory');
        names.push(...(trajNames.length ? trajNames : ['Air Parcel Trajectories']));
      }
      titleText = names.join('  +  ');
    }
    const title = document.getElementById('hud-var-title');
    if (title.textContent !== titleText) title.textContent = titleText;

    const subParts = [];
    if (customSubText) subParts.push(customSubText);
    if (currentTimeLabel) subParts.push(currentTimeLabel);
    const subtitle = document.getElementById('hud-time-sub');
    const subText = subParts.join('  •  ');
    if (subtitle.textContent !== subText) subtitle.textContent = subText;
  }
  drawColorbar();
}

function mercY(latDeg) {
  const rad = Math.max(-85.05112878, Math.min(85.05112878, latDeg)) * Math.PI / 180.0;
  return Math.log(Math.tan(Math.PI / 4.0 + rad / 2.0));
}

function resizeCanvases() {
  const size = map.getSize();
  const dpr = getEffectiveDpr();
  const pw = Math.max(1, Math.round(size.x * dpr));
  const ph = Math.max(1, Math.round(size.y * dpr));
  const scale = playback.playing && !exportingFrames ? playback.renderScale : 1;
  const renderW = Math.max(1, Math.round(pw * scale)), renderH = Math.max(1, Math.round(ph * scale));
  if (canvas.width !== renderW || canvas.height !== renderH) {
    canvas.width = renderW; canvas.height = renderH;
    canvas.style.width = size.x + 'px'; canvas.style.height = size.y + 'px';
  }
  if (overlayCanvas.width !== pw || overlayCanvas.height !== ph) {
    overlayCanvas.width = pw; overlayCanvas.height = ph;
    overlayCanvas.style.width = size.x + 'px'; overlayCanvas.style.height = size.y + 'px';
    _lastLiveOvKey = '';
  }
  if (gl) gl.viewport(0, 0, canvas.width, canvas.height);
}

