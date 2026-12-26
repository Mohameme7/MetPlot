// ---------------- 1. MapLibre GL GPU Basemap & Fast Analytical Mercator Adapter ----------------
const BASEMAPS = {
  osm: {
    url: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
    attr: '&copy; OpenStreetMap contributors',
    maxZoom: 19,
  },
  opentopo: {
    url: 'https://a.tile.opentopomap.org/{z}/{x}/{y}.png',
    attr: '&copy; OpenStreetMap contributors, SRTM | &copy; OpenTopoMap',
    maxZoom: 17,
  },
  osm_hot: {
    url: 'https://a.tile.openstreetmap.fr/hot/{z}/{x}/{y}.png',
    attr: '&copy; OpenStreetMap contributors, HOT',
    maxZoom: 19,
  },
};

function _expandTileUrls(url) {
  const clean = String(url || '').replace(/\{r\}/g, '');
  if (clean.includes('{s}')) {
    return ['a', 'b', 'c'].map(s => clean.replace(/\{s\}/g, s));
  }
  return [clean];
}

function _mlMercY(lat) {
  const clamped = Math.max(-85.05112878, Math.min(85.05112878, Number(lat)));
  const rad = clamped * Math.PI / 180;
  return Math.log(Math.tan(Math.PI / 4 + rad / 2));
}

if (typeof window.maplibregl === 'undefined') {
  window.maplibregl = {
    NavigationControl: class { constructor() {} },
    Map: class {
      constructor(opts) {
        this._container = typeof opts.container === 'string' ? document.getElementById(opts.container) : opts.container;
        this._center = { lng: (opts.center && opts.center[0]) || 0, lat: (opts.center && opts.center[1]) || 0 };
        this._zoom = opts.zoom || 2;
        this._handlers = {};
        this._canvas = document.createElement('canvas');
        this._canvas.width = 1024;
        this._canvas.height = 640;
        if (this._container) this._container.appendChild(this._canvas);
        setTimeout(() => (this._handlers['load'] || []).forEach(fn => fn()), 0);
      }
      addControl() { return this; }
      getContainer() { return this._container; }
      getCanvasContainer() { return this._container; }
      on(ev, fn) { (this._handlers[ev] = this._handlers[ev] || []).push(fn); return this; }
      off() { return this; }
      once(ev, fn) { setTimeout(fn, 0); return this; }
      getCenter() { return this._center; }
      getZoom() { return this._zoom; }
      setCenter(c) { this._center = Array.isArray(c) ? { lng: c[0], lat: c[1] } : c; }
      setZoom(z) { this._zoom = z; }
      jumpTo(o) { if (o && o.center) this.setCenter(o.center); if (o && o.zoom !== undefined) this._zoom = o.zoom; }
      easeTo(o) { this.jumpTo(o); }
      flyTo(o) { this.jumpTo(o); }
      fitBounds() {}
      resize() {}
      loaded() { return true; }
      areTilesLoaded() { return true; }
      isMoving() { return false; }
      getCanvas() { return this._canvas; }
      getStyle() { return { layers: [], sources: {} }; }
      getSource() { return null; }
      getLayer() { return null; }
      addSource() {}
      addLayer() {}
      removeLayer() {}
      removeSource() {}
      setLayoutProperty() {}
      setPaintProperty() {}
      triggerRepaint() {}
      dragPan = { enable() {}, disable() {}, isEnabled() { return true; } };
      scrollZoom = { enable() {}, disable() {} };
      boxZoom = { enable() {}, disable() {} };
      doubleClickZoom = { enable() {}, disable() {} };
      keyboard = { enable() {}, disable() {} };
      touchZoomRotate = { enable() {}, disable() {} };
    },
  };
}

const glMap = new maplibregl.Map({
  container: 'map',
  style: {
    version: 8,
    sources: {},
    layers: [
      { id: 'mp-bg', type: 'background', paint: { 'background-color': '#1a1d24' } },
    ],
  },
  center: [20, 25],
  zoom: 2,
  minZoom: 0,
  maxZoom: 18,
  dragRotate: false,
  pitchWithRotate: false,
  touchPitch: false,
  attributionControl: false,
  preserveDrawingBuffer: true,
  renderWorldCopies: true,
  fadeDuration: 80,
});
glMap.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-left');

let _mapStyleReady = false;
let _pendingBasemapCfg = null;
let _pendingOverlayCfgs = [];
let _activeOverlayLayerIds = [];

function _mlGetSize() {
  const el = glMap.getContainer();
  return { x: Math.max(1, el.clientWidth || 1), y: Math.max(1, el.clientHeight || 1) };
}

function _mlLatLngToContainerPoint(ll) {
  const lat = Array.isArray(ll) ? Number(ll[0]) : Number(ll.lat);
  const lon = Array.isArray(ll) ? Number(ll[1]) : Number(ll.lng !== undefined ? ll.lng : ll.lon);
  const sz = _mlGetSize();
  const worldSize = 512 * Math.pow(2, glMap.getZoom());
  const c = glMap.getCenter();
  const cx = ((c.lng + 180) / 360) * worldSize;
  const cy = (0.5 - _mlMercY(c.lat) / (2 * Math.PI)) * worldSize;
  const px = ((lon + 180) / 360) * worldSize - cx + sz.x * 0.5;
  const py = (0.5 - _mlMercY(lat) / (2 * Math.PI)) * worldSize - cy + sz.y * 0.5;
  return { x: px, y: py };
}

function _mlContainerPointToLatLng(pt) {
  const x = Array.isArray(pt) ? Number(pt[0]) : Number(pt.x);
  const y = Array.isArray(pt) ? Number(pt[1]) : Number(pt.y);
  const sz = _mlGetSize();
  const worldSize = 512 * Math.pow(2, glMap.getZoom());
  const c = glMap.getCenter();
  const cx = ((c.lng + 180) / 360) * worldSize;
  const cy = (0.5 - _mlMercY(c.lat) / (2 * Math.PI)) * worldSize;
  const lng = ((cx + (x - sz.x * 0.5)) / worldSize) * 360 - 180;
  const normY = (cy + (y - sz.y * 0.5)) / worldSize;
  const mercN = Math.PI * (1 - 2 * normY);
  const lat = (Math.atan(Math.sinh(mercN)) * 180) / Math.PI;
  return { lat, lng };
}

function _mlGetBounds() {
  const sz = _mlGetSize();
  const tl = _mlContainerPointToLatLng([0, 0]);
  const br = _mlContainerPointToLatLng([sz.x, sz.y]);
  const north = Math.max(tl.lat, br.lat);
  const south = Math.min(tl.lat, br.lat);
  const west = Math.min(tl.lng, br.lng);
  const east = Math.max(tl.lng, br.lng);
  return {
    getNorth: () => north,
    getSouth: () => south,
    getWest: () => west,
    getEast: () => east,
  };
}

const map = {
  glMap,
  getSize: _mlGetSize,
  getCenter: () => {
    const c = glMap.getCenter();
    return { lat: c.lat, lng: c.lng };
  },
  getZoom: () => glMap.getZoom() + 1,
  getBounds: _mlGetBounds,
  latLngToContainerPoint: _mlLatLngToContainerPoint,
  containerPointToLatLng: _mlContainerPointToLatLng,
  setView(center, zoom) {
    const lat = Array.isArray(center) ? Number(center[0]) : Number(center.lat);
    const lng = Array.isArray(center) ? Number(center[1]) : Number(center.lng);
    const z = (zoom !== undefined && zoom !== null) ? Math.max(0, Number(zoom) - 1) : glMap.getZoom();
    glMap.jumpTo({ center: [lng, Math.max(-85, Math.min(85, lat))], zoom: z });
  },
  fitBounds(bounds, opts = {}) {
    let south, west, north, east;
    if (bounds && typeof bounds.getSouth === 'function') {
      south = bounds.getSouth();
      north = bounds.getNorth();
      west = bounds.getWest();
      east = bounds.getEast();
    } else if (Array.isArray(bounds) && bounds.length === 2) {
      south = Math.min(Number(bounds[0][0]), Number(bounds[1][0]));
      north = Math.max(Number(bounds[0][0]), Number(bounds[1][0]));
      west = Math.min(Number(bounds[0][1]), Number(bounds[1][1]));
      east = Math.max(Number(bounds[0][1]), Number(bounds[1][1]));
    } else {
      return;
    }
    south = Math.max(-85, Math.min(85, south));
    north = Math.max(-85, Math.min(85, north));
    if (north - south < 0.01 || east - west < 0.01) return;
    const rawPad = opts && opts.padding !== undefined ? opts.padding : 0;
    const pad = Array.isArray(rawPad) ? Math.max(0, Number(rawPad[0] || 0)) : Math.max(0, Number(rawPad || 0));
    try {
      glMap.fitBounds([[west, south], [east, north]], {
        padding: pad,
        animate: false,
        maxZoom: 16,
      });
    } catch (e) {}
  },
  setMaxBounds(bounds) {
    if (!bounds) {
      glMap.setMaxBounds(null);
      return;
    }
    if (Array.isArray(bounds) && bounds.length === 2) {
      const south = Math.max(-85, Math.min(Number(bounds[0][0]), Number(bounds[1][0])));
      const north = Math.min(85, Math.max(Number(bounds[0][0]), Number(bounds[1][0])));
      const west = Math.min(Number(bounds[0][1]), Number(bounds[1][1]));
      const east = Math.max(Number(bounds[0][1]), Number(bounds[1][1]));
      try {
        glMap.setMaxBounds([[west, south], [east, north]]);
      } catch (e) {}
    }
  },
  invalidateSize() {
    glMap.resize();
  },
  dragging: {
    enable: () => glMap.dragPan.enable(),
    disable: () => glMap.dragPan.disable(),
  },
  on(eventsStr, handler) {
    const names = String(eventsStr || '').trim().split(/\s+/);
    for (const evName of names) {
      if (!evName) continue;
      if (evName === 'click' || evName === 'mousedown' || evName === 'mousemove' || evName === 'mouseup') {
        glMap.on(evName, (e) => {
          const ll = e.lngLat ? { lat: e.lngLat.lat, lng: e.lngLat.lng } : _mlContainerPointToLatLng([e.point.x, e.point.y]);
          handler({ latlng: ll, originalEvent: e.originalEvent || {}, point: e.point });
        });
      } else {
        glMap.on(evName, handler);
      }
    }
  },
};

// Crisp 60 FPS Vector Coastlines, Country Borders & Place Labels (Natural Earth 50m)
const vectorBorders = {
  enabled: true,
  showLabels: true,
  color: '#111111',
  width: 1.4,
  coasts: [],   // [{ pts: [[lon, lat], ...], minLon, maxLon, minLat, maxLat }]
  borders: [],
  countries: [], // [[name, lon, lat], ...]
  cities: [],    // [[name, lon, lat, rank], ...]
};

function prepBorderLines(rawLines) {
  const out = [];
  for (const pts of (rawLines || [])) {
    let minLon = 999, maxLon = -999, minLat = 999, maxLat = -999;
    for (let i = 0; i < pts.length; i++) {
      const lo = pts[i][0], la = pts[i][1];
      if (lo < minLon) minLon = lo;
      if (lo > maxLon) maxLon = lo;
      if (la < minLat) minLat = la;
      if (la > maxLat) maxLat = la;
    }
    out.push({ pts, minLon, maxLon, minLat, maxLat });
  }
  return out;
}

fetch('/api/plot/borders')
  .then(r => r.json())
  .then(data => {
    vectorBorders.coasts = prepBorderLines(data.coasts);
    vectorBorders.borders = prepBorderLines(data.borders);
    vectorBorders.countries = data.countries || [];
    vectorBorders.cities = data.cities || [];
    renderOverlay();
  })
  .catch(() => {});

// Crisp 60 FPS Ensemble Spaghetti Contours Overlay
const spaghettiState = {
  enabled: false,
  varKey: '',
  isoValue: 5520,
  levelIdx: 0,
  dimIndices: {},
  ensDim: '',
  scale: 1.0,
  offset: 0.0,
  lastTimeIdx: -1,
  data: null, // { members: [[[[lon,lat],...]]], mean: [...] }
};

let spaghettiRequest = null;
function refreshSpaghetti(force = false) {
  if (!spaghettiState.enabled || !spaghettiState.varKey) {
    spaghettiRequest?.controller.abort();
    spaghettiRequest = null;
    spaghettiState.data = null;
    renderOverlay();
    return;
  }
  const ti = Math.max(0, Math.round(currentT));
  if (!force && spaghettiState.lastTimeIdx === ti && (spaghettiState.data || spaghettiRequest)) {
    return spaghettiRequest?.done;
  }
  spaghettiRequest?.controller.abort();
  spaghettiState.data = null;
  spaghettiState.lastTimeIdx = ti;
  const controller = new AbortController();
  const done = fetchSpaghetti(ti, controller.signal);
  spaghettiRequest = {controller, done};
  return done;
}

async function fetchSpaghetti(ti, signal) {
  try {
    const qs = new URLSearchParams({
      var_key: spaghettiState.varKey,
      iso_value: String(spaghettiState.isoValue),
      time_idx: String(ti),
      level_idx: String(spaghettiState.levelIdx || 0),
      dim_indices: JSON.stringify(spaghettiState.dimIndices || {}),
      ens_dim: spaghettiState.ensDim || '',
      scale: String(spaghettiState.scale ?? 1.0),
      offset: String(spaghettiState.offset ?? 0.0),
    });
    const resp = await fetch(`/api/plot/spaghetti?${qs.toString()}`, {signal});
    if (!resp.ok) return;
    const data = await resp.json();
    if (signal.aborted) return;
    spaghettiState.data = data;
    if (!exportingFrames) renderOverlay();
  } catch (error) {
    if (!signal.aborted) console.warn('Spaghetti overlay unavailable', error);
  } finally {
    if (!signal.aborted) spaghettiRequest = null;
  }
}

function setSpaghettiConfig(cfg) {
  if (!cfg || !cfg.enabled) {
    spaghettiState.enabled = false;
    refreshSpaghetti();
    return;
  }
  Object.assign(spaghettiState, cfg, { enabled: true, lastTimeIdx: -1 });
  refreshSpaghetti(true);
}

function drawSpaghettiOverlay(ctx, W, H) {
  if (!spaghettiState.enabled || !spaghettiState.data) return;
  const isMerc = projState.mode === 'mercator';
  const isPolar = _isPolarMode();
  const shifts = isMerc ? [-360, 0, 360] : [0];
  const maxJump = isPolar ? Math.max(W, H) * 0.45 * Math.max(1, projState.scale) : 120;
  const strokePoly = (pts) => {
    if (!pts || pts.length < 2) return;
    for (let si = 0; si < shifts.length; si++) {
      const sh = shifts[si];
      let started = false;
      let prevX = 0, prevY = 0;
      ctx.beginPath();
      for (let i = 0; i < pts.length; i++) {
        const p = projectLatLon(pts[i][1], pts[i][0] + sh, W, H, !isMerc);
        if (!p) { started = false; continue; }
        if (!started || Math.hypot(p[0] - prevX, p[1] - prevY) > maxJump) {
          ctx.moveTo(p[0], p[1]);
          started = true;
        } else {
          ctx.lineTo(p[0], p[1]);
        }
        prevX = p[0]; prevY = p[1];
      }
      ctx.stroke();
    }
  };

  ctx.save();
  const members = spaghettiState.data.members || [];
  const nMem = Math.max(1, members.length);
  ctx.lineWidth = 1.25;
  for (let m = 0; m < members.length; m++) {
    const hue = Math.round((m * 360) / nMem);
    ctx.strokeStyle = `hsla(${hue}, 82%, 55%, 0.62)`;
    for (const poly of members[m]) strokePoly(poly);
  }
  // Bold ensemble mean contour on top
  const meanLines = spaghettiState.data.mean || [];
  if (meanLines.length) {
    ctx.lineWidth = 3.2;
    ctx.strokeStyle = (projState.theme === 'light' && projState.mode !== 'mercator')
      ? 'rgba(255,255,255,0.9)' : 'rgba(0,0,0,0.9)';
    for (const poly of meanLines) strokePoly(poly);
    ctx.lineWidth = 2.0;
    ctx.strokeStyle = (projState.theme === 'light' && projState.mode !== 'mercator')
      ? '#0f172a' : '#ffffff';
    for (const poly of meanLines) strokePoly(poly);
  }
  ctx.restore();
}

// Air Parcel Trajectories Overlay (Forward / Backward 2D & 3D Omega RK4 tracks + Follow-Cam + live parcel telemetry)
let trajectories = [];
let trajFollowCam = false;

function getActiveTrajectories() {
  const fromLayers = layers
    .filter(l => l.type === 'trajectory' && l.visible && l.trajData)
    .map(l => ({
      ...l.trajData,
      opacity: l.opacity ?? 1.0,
      colorMode: l.colorMode || (l.trajData.isCoreTrack ? 'intensity' : (l.trajData.is3D ? 'pressure' : 'time')),
      showLabels: l.showLabels !== false,
      labelFormat: l.labelFormat || 'date',
      markerIntervalHours: l.markerIntervalHours !== undefined ? Number(l.markerIntervalHours) : 24,
      progressiveDraw: Boolean(l.progressiveDraw),
      trailHours: Number.isFinite(Number(l.trailHours)) ? Math.max(0, Number(l.trailHours)) : 0,
    }));
  return trajectories.length ? [...fromLayers, ...trajectories] : fromLayers;
}

function _interpSegmentPoint(ptA, ptB, targetVal, field = 't') {
  const vA = Number(ptA[field]);
  const vB = Number(ptB[field]);
  const span = vB - vA;
  const f = Math.abs(span) > 1e-9 ? Math.max(0, Math.min(1, (targetVal - vA) / span)) : 0;
  let dlo = ptB.lon - ptA.lon;
  if (dlo > 180) dlo -= 360;
  if (dlo < -180) dlo += 360;
  const out = {
    lat: ptA.lat + (ptB.lat - ptA.lat) * f,
    lon: ((ptA.lon + dlo * f + 540) % 360) - 180,
    t: ptA.t + (ptB.t - ptA.t) * f,
    hours: (Number(ptA.hours) || 0) + ((Number(ptB.hours) || 0) - (Number(ptA.hours) || 0)) * f,
    speed: (ptA.speed || 0) + ((ptB.speed || 0) - (ptA.speed || 0)) * f,
  };
  if (typeof ptA.pressure === 'number' && typeof ptB.pressure === 'number') {
    out.pressure = ptA.pressure + (ptB.pressure - ptA.pressure) * f;
  }
  if (typeof ptA.omega === 'number' && typeof ptB.omega === 'number') {
    out.omega = ptA.omega + (ptB.omega - ptA.omega) * f;
  }
  if (typeof ptA.altKm === 'number' && typeof ptB.altKm === 'number') {
    out.altKm = ptA.altKm + (ptB.altKm - ptA.altKm) * f;
  }
  if (typeof ptA.intensity === 'number' && typeof ptB.intensity === 'number') {
    out.intensity = ptA.intensity + (ptB.intensity - ptA.intensity) * f;
  }
  return out;
}

function _resolveGroupHoursAtTime(tracks, tFloat) {
  const primaries = tracks.filter(tr => tr.isPrimary && tr.points && tr.points.length >= 2);
  const pool = primaries.length ? primaries : tracks.filter(tr => tr.points && tr.points.length >= 2);
  let nearestPt = null;
  let nearestDist = Infinity;
  let sumAbsH = 0;
  let sumAbsT = 0;

  for (const tr of pool) {
    const pts = tr.points;
    const pFirst = pts[0];
    const pLast = pts[pts.length - 1];
    sumAbsH += Math.abs((Number(pLast.hours) || 0) - (Number(pFirst.hours) || 0));
    sumAbsT += Math.abs(pLast.t - pFirst.t);

    for (let i = 0; i < pts.length - 1; i++) {
      const tA = pts[i].t, tB = pts[i + 1].t;
      const loT = Math.min(tA, tB), hiT = Math.max(tA, tB);
      if (tFloat >= loT - 1e-4 && tFloat <= hiT + 1e-4) {
        const f = Math.abs(tB - tA) > 1e-9 ? Math.max(0, Math.min(1, (tFloat - tA) / (tB - tA))) : 0;
        const hA = Number(pts[i].hours) || 0;
        const hB = Number(pts[i + 1].hours) || 0;
        return hA + (hB - hA) * f;
      }
    }
    for (const ep of [pFirst, pLast]) {
      const d = Math.abs(tFloat - ep.t);
      if (d < nearestDist) {
        nearestDist = d;
        nearestPt = ep;
      }
    }
  }
  if (!nearestPt) return null;
  const hrsPerStep = sumAbsT > 1e-6 ? (sumAbsH / sumAbsT) : 6.0;
  return (Number(nearestPt.hours) || 0) + (tFloat - nearestPt.t) * hrsPerStep;
}

function _interpTrackAtTime(pts, tFloat) {
  if (!pts || !pts.length) return null;
  for (let i = 0; i < pts.length - 1; i++) {
    const tA = pts[i].t, tB = pts[i + 1].t;
    const loT = Math.min(tA, tB), hiT = Math.max(tA, tB);
    if (tFloat >= loT - 0.001 && tFloat <= hiT + 0.001) {
      const f = Math.abs(tB - tA) > 1e-6 ? (tFloat - tA) / (tB - tA) : 0;
      const la = pts[i].lat + (pts[i + 1].lat - pts[i].lat) * f;
      let dlo = pts[i + 1].lon - pts[i].lon;
      if (dlo > 180) dlo -= 360;
      if (dlo < -180) dlo += 360;
      const lo = ((pts[i].lon + dlo * f + 540) % 360) - 180;
      const out = {
        lat: la,
        lon: lo,
        speed: (pts[i].speed || 0) + ((pts[i + 1].speed || 0) - (pts[i].speed || 0)) * f,
      };
      if (typeof pts[i].pressure === 'number' && typeof pts[i + 1].pressure === 'number') {
        out.pressure = pts[i].pressure + (pts[i + 1].pressure - pts[i].pressure) * f;
      }
      if (typeof pts[i].omega === 'number' && typeof pts[i + 1].omega === 'number') {
        out.omega = pts[i].omega + (pts[i + 1].omega - pts[i].omega) * f;
      }
      if (typeof pts[i].altKm === 'number' && typeof pts[i + 1].altKm === 'number') {
        out.altKm = pts[i].altKm + (pts[i + 1].altKm - pts[i].altKm) * f;
      }
      if (typeof pts[i].intensity === 'number' && typeof pts[i + 1].intensity === 'number') {
        out.intensity = pts[i].intensity + (pts[i + 1].intensity - pts[i].intensity) * f;
      }
      return out;
    }
  }
  return null;
}

function getActiveParcelLatLon(tFloat) {
  const allTr = getActiveTrajectories();
  if (!allTr.length) return null;
  const grp = allTr[allTr.length - 1];
  const tracks = grp.tracks || [];
  const primaries = tracks.filter(tr => tr.isPrimary && tr.points && tr.points.length >= 2);
  const pool = primaries.length ? primaries : tracks.filter(tr => tr.points && tr.points.length >= 1);
  if (!pool.length) return null;

  for (const tr of pool) {
    const hit = _interpTrackAtTime(tr.points, tFloat);
    if (hit) return hit;
  }

  let bestPt = null;
  let bestDist = Infinity;
  for (const tr of pool) {
    const pts = tr.points;
    for (const ep of [pts[0], pts[pts.length - 1]]) {
      const d = Math.abs(tFloat - ep.t);
      if (d < bestDist) {
        bestDist = d;
        bestPt = ep;
      }
    }
  }
  return bestPt ? { lat: bestPt.lat, lon: bestPt.lon } : null;
}

function centerCameraOnParcel(tFloat) {
  if (!trajFollowCam) return;
  const pos = getActiveParcelLatLon(tFloat);
  if (!pos) return;
  if (projState.mode === 'mercator') {
    syncingCamera = true;
    try {
      map.setView([pos.lat, pos.lon], map.getZoom(), { animate: false });
    } finally {
      syncingCamera = false;
    }
  } else if (projState.mode === 'polar_north' || projState.mode === 'polar_south') {
    projState.centerLon = pos.lon;
  } else {
    projState.centerLon = pos.lon;
    projState.centerLat = Math.max(-85, Math.min(85, pos.lat));
  }
}

function setTrajFollowCam(enabled) {
  trajFollowCam = Boolean(enabled);
  if (trajFollowCam) {
    centerCameraOnParcel(currentT);
  }
  render();
}

function setTrajectories(list) {
  trajectories = Array.isArray(list) ? list : [];
  updateHUD();
  if (trajFollowCam) {
    centerCameraOnParcel(currentT);
    render();
  } else {
    renderOverlay();
  }
}

const _MONTH_NAMES = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

function _formatTrackDateLabel(timeLabel, intervalHours) {
  if (!timeLabel) return null;
  const m = String(timeLabel).match(/^(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{2}):(\d{2}))?/);
  if (!m) return null;
  const monIdx = Number(m[2]) - 1;
  const dayNum = Number(m[3]);
  if (monIdx < 0 || monIdx > 11 || !dayNum) return null;
  const base = `${dayNum} ${_MONTH_NAMES[monIdx]}`;
  if (intervalHours > 0 && intervalHours < 24 && m[4]) {
    return `${base} ${m[4]}Z`;
  }
  return base;
}

function _formatCoreVal(val) {
  if (!Number.isFinite(val)) return '--';
  const av = Math.abs(val);
  if (av >= 100) return String(Math.round(val));
  if (av >= 10) return val.toFixed(1);
  return val.toFixed(2);
}

function _trajSegmentColor(ptA, ptB, frac, isFwd, colorMode, isLight, alpha, group) {
  const lit = isLight ? 42 : 58;
  if (colorMode === 'intensity' && typeof ptA.intensity === 'number') {
    const iMid = 0.5 * (ptA.intensity + (typeof ptB.intensity === 'number' ? ptB.intensity : ptA.intensity));
    const iMin = (group && typeof group.minIntensity === 'number') ? group.minIntensity : 0;
    const iMax = (group && typeof group.maxIntensity === 'number') ? group.maxIntensity : (iMin + 1);
    let norm = Math.max(0, Math.min(1, (iMid - iMin) / Math.max(1e-6, iMax - iMin)));
    if (group && group.extremum === 'min') norm = 1 - norm;
    const hue = Math.round(195 - norm * 190);
    return `hsla(${hue}, 92%, ${lit}%, ${alpha})`;
  }
  if (colorMode === 'pressure' && typeof ptA.pressure === 'number') {
    const pMid = 0.5 * (ptA.pressure + (typeof ptB.pressure === 'number' ? ptB.pressure : ptA.pressure));
    const pFrac = Math.max(0, Math.min(1, (pMid - 150) / 850));
    const hue = Math.round(235 - pFrac * 225);
    return `hsla(${hue}, 92%, ${lit}%, ${alpha})`;
  }
  if (colorMode === 'omega' && typeof ptA.omega === 'number') {
    const wMid = 0.5 * (ptA.omega + (typeof ptB.omega === 'number' ? ptB.omega : ptA.omega));
    const norm = Math.max(-1, Math.min(1, wMid / 1.0));
    const hue = norm < 0 ? Math.round(195 + Math.abs(norm) * 25) : Math.round(35 - norm * 25);
    const sat = Math.round(25 + Math.abs(norm) * 70);
    return `hsla(${hue}, ${sat}%, ${lit}%, ${alpha})`;
  }
  if (colorMode === 'speed') {
    const sMid = 0.5 * ((ptA.speed || 0) + (ptB.speed || 0));
    const sFrac = Math.max(0, Math.min(1, sMid / 55));
    const hue = Math.round(195 - sFrac * 195);
    return `hsla(${hue}, 92%, ${lit}%, ${alpha})`;
  }
  const hue = isFwd ? Math.round(190 - frac * 175) : Math.round(270 - frac * 80);
  return `hsla(${hue}, 92%, ${lit}%, ${alpha})`;
}

function drawTrajectories(ctx, W, H) {
  const allTr = getActiveTrajectories();
  if (!allTr.length) return;
  const isMerc = projState.mode === 'mercator';
  const isPolar = _isPolarMode();
  const disc = _getDiscGeometry(W, H);
  const shifts = isMerc ? [-360, 0, 360] : [0];
  const isLight = (projState.theme === 'light' && !isMerc);
  const maxSegPx = Math.max(W, H) * 0.45 * (isPolar ? Math.max(1, projState.scale) : 1);
  let legendMode = null;
  let legendMeta = null;

  ctx.save();
  if (disc.isDisc) {
    ctx.save();
    ctx.beginPath();
    ctx.arc(disc.cx, disc.cy, disc.rimR, 0, Math.PI * 2);
    ctx.clip();
  }
  for (const group of allTr) {
    ctx.globalAlpha = Number(group.opacity ?? 1.0);
    const tracks = group.tracks || [];
    const is3D = Boolean(group.is3D);
    const isCore = Boolean(group.isCoreTrack);
    const progressiveDraw = Boolean(group.progressiveDraw);
    const trailHours = (progressiveDraw && Number(group.trailHours) > 0) ? Number(group.trailHours) : 0;
    const currentGroupHours = trailHours > 0 ? _resolveGroupHoursAtTime(tracks, currentT) : null;
    const minTrailHours = (trailHours > 0 && currentGroupHours !== null) ? (currentGroupHours - trailHours) : null;
    const colorMode = group.colorMode || (isCore ? 'intensity' : (is3D ? 'pressure' : 'time'));
    if (isCore && colorMode === 'intensity') {
      legendMode = 'intensity';
      legendMeta = group;
    } else if (is3D && (colorMode === 'pressure' || colorMode === 'omega')) {
      legendMode = colorMode;
      legendMeta = group;
    }

    for (let trIdx = 0; trIdx < tracks.length; trIdx++) {
      const tr = tracks[trIdx];
      const pts = tr.points || [];
      if (pts.length < 2) continue;
      const isFwd = tr.direction === 'forward';
      const isPrimary = Boolean(tr.isPrimary);
      const showLabels = group.showLabels !== false;
      const labelFormat = group.labelFormat || 'date';
      const intervalH = Number.isFinite(Number(group.markerIntervalHours))
        ? Math.max(0, Number(group.markerIntervalHours))
        : 24;

      const intervalIdxSet = new Set();
      if (intervalH > 0) {
        let lastBucket = 0;
        for (let i = 1; i < pts.length; i++) {
          const hrs = Number(pts[i].hours || 0);
          const bucket = isFwd
            ? Math.floor((hrs + 1e-4) / intervalH)
            : -Math.floor(((-hrs) + 1e-4) / intervalH);
          if (bucket !== lastBucket && bucket !== 0) {
            intervalIdxSet.add(i);
            lastBucket = bucket;
          }
        }
      }

      for (let si = 0; si < shifts.length; si++) {
        const sh = shifts[si];
        // 1. Draw colored trajectory segments
        for (let i = 0; i < pts.length - 1; i++) {
          let segStart = pts[i];
          let segEnd = pts[i + 1];
          let clippedTip = false;
          let tailFade = 1.0;
          let widthFade = 1.0;

          if (progressiveDraw) {
            const loPt = (pts[i].t <= pts[i + 1].t) ? pts[i] : pts[i + 1];
            const hiPt = (pts[i].t <= pts[i + 1].t) ? pts[i + 1] : pts[i];
            if (currentT <= loPt.t + 1e-5) continue;
            segStart = loPt;
            if (currentT < hiPt.t - 1e-4) {
              segEnd = _interpSegmentPoint(loPt, hiPt, currentT, 't');
              clippedTip = true;
            } else {
              segEnd = hiPt;
            }
            if (minTrailHours !== null) {
              const startH = Number(segStart.hours) || 0;
              const endH = Number(segEnd.hours) || 0;
              if (endH < minTrailHours - 1e-4) continue;
              if (startH < minTrailHours) {
                segStart = _interpSegmentPoint(segStart, segEnd, minTrailHours, 'hours');
              }
              const midH = 0.5 * ((Number(segStart.hours) || 0) + (Number(segEnd.hours) || 0));
              const tailFrac = Math.max(0, Math.min(1, (midH - minTrailHours) / Math.max(1e-6, trailHours)));
              tailFade = 0.15 + 0.85 * tailFrac;
              widthFade = 0.55 + 0.45 * tailFrac;
            }
          }

          const p0 = projectLatLon(segStart.lat, segStart.lon + sh, W, H, !isMerc);
          const p1 = projectLatLon(segEnd.lat, segEnd.lon + sh, W, H, !isMerc);
          if (!p0 || !p1) continue;
          if (!isPolar && Math.abs(segEnd.lon - segStart.lon) > 180) continue;
          if (Math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > maxSegPx) continue;
          const frac = i / Math.max(1, pts.length - 1);
          const segT = (segStart.t + segEnd.t) * 0.5;
          const isPast = progressiveDraw ? true : (isFwd ? (segT <= currentT + 0.05) : (segT >= currentT - 0.05));
          const alphaPri = ((trajFollowCam && !isPast) ? 0.25 : 0.95) * tailFade;
          ctx.strokeStyle = _trajSegmentColor(
            segStart,
            segEnd,
            frac,
            isFwd,
            colorMode,
            isLight,
            isPrimary ? alphaPri : (0.42 * tailFade),
            group
          );
          ctx.lineWidth = (isPrimary ? (trajFollowCam && isPast ? 3.8 : 3.0) : 1.4) * widthFade;
          ctx.lineCap = 'round';
          ctx.beginPath();
          ctx.moveTo(p0[0], p0[1]);
          ctx.lineTo(p1[0], p1[1]);
          ctx.stroke();

          if (isPrimary && !clippedTip && i > 0 && i % 6 === 0) {
            const ang = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]);
            const mx = (p0[0] + p1[0]) * 0.5, my = (p0[1] + p1[1]) * 0.5;
            const ah = 6.5;
            ctx.beginPath();
            ctx.moveTo(mx + Math.cos(ang) * ah, my + Math.sin(ang) * ah);
            ctx.lineTo(mx + Math.cos(ang + 2.4) * ah, my + Math.sin(ang + 2.4) * ah);
            ctx.lineTo(mx + Math.cos(ang - 2.4) * ah, my + Math.sin(ang - 2.4) * ah);
            ctx.closePath();
            ctx.fillStyle = ctx.strokeStyle;
            ctx.fill();
          }
        }

        if (!isPrimary) continue;

        // 2. Interval marker dots & optional labels
        ctx.font = 'bold 10.5px system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        for (let i = 0; i < pts.length; i++) {
          const pt = pts[i];
          if (progressiveDraw) {
            if (pt.t > currentT + 1e-4) continue;
            if (minTrailHours !== null && (Number(pt.hours) || 0) < minTrailHours - 1e-4) continue;
          }
          const isStart = (i === 0);
          const isEnd = (i === pts.length - 1);
          const isIntervalPt = intervalIdxSet.has(i);
          if (!isStart && !isEnd && !isIntervalPt) continue;
          const p = projectLatLon(pt.lat, pt.lon + sh, W, H);
          if (!p) continue;
          ctx.beginPath();
          ctx.arc(p[0], p[1], isStart ? 5.5 : 4.2, 0, Math.PI * 2);
          ctx.fillStyle = isStart
            ? '#ffffff'
            : _trajSegmentColor(pt, pt, i / Math.max(1, pts.length - 1), isFwd, colorMode, isLight, 1.0, group);
          ctx.fill();
          ctx.lineWidth = 1.8;
          ctx.strokeStyle = isStart ? '#ef4444' : '#0f172a';
          ctx.stroke();

          const drawStartDate = isStart && trIdx === 0 && labelFormat === 'date';
          if (showLabels && (isIntervalPt || drawStartDate)) {
            const hrs = Number(pt.hours || 0);
            let timeTxt = '';
            if (labelFormat === 'date') {
              timeTxt = _formatTrackDateLabel(pt.timeLabel, intervalH) || '';
            }
            if (!timeTxt) {
              if (isStart) {
                timeTxt = 'D0';
              } else if (intervalH > 0 && intervalH % 24 === 0) {
                const dNum = Math.round(hrs / 24);
                timeTxt = dNum > 0 ? `D+${dNum}` : `D${dNum}`;
              } else {
                const hNum = Math.round(hrs);
                timeTxt = hNum > 0 ? `+${hNum}h` : `${hNum}h`;
              }
            }
            let lbl = timeTxt;
            if (is3D && typeof pt.pressure === 'number') {
              lbl = `${timeTxt} · ${Math.round(pt.pressure)}hPa`;
            } else if (isCore && typeof pt.intensity === 'number') {
              const uShort = group.units ? ` ${group.units}` : '';
              lbl = `${timeTxt} · ${_formatCoreVal(pt.intensity)}${uShort}`;
            }
            const tw = ctx.measureText(lbl).width + 10;
            const bx = p[0] - tw / 2, by = p[1] - 21;
            ctx.fillStyle = isLight ? 'rgba(15, 23, 42, 0.85)' : 'rgba(15, 23, 42, 0.90)';
            ctx.beginPath();
            ctx.roundRect(bx, by, tw, 16, 4);
            ctx.fill();
            ctx.fillStyle = '#f8fafc';
            ctx.fillText(lbl, p[0], by + 8);
          }
        }

        // 3. Live animated parcel dot + 3D telemetry pill interpolated at currentT
        const live = _interpTrackAtTime(pts, currentT);
        if (live) {
          const p = projectLatLon(live.lat, live.lon + sh, W, H);
          if (p) {
            ctx.beginPath();
            ctx.arc(p[0], p[1], 8.0, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(239, 68, 68, 0.35)';
            ctx.fill();
            ctx.beginPath();
            ctx.arc(p[0], p[1], 4.6, 0, Math.PI * 2);
            ctx.fillStyle = '#ffffff';
            ctx.fill();
            ctx.lineWidth = 2;
            ctx.strokeStyle = '#ef4444';
            ctx.stroke();

            if (is3D && typeof live.pressure === 'number' && p[0] > 0 && p[0] < W && p[1] > 0 && p[1] < H) {
              const wTxt = typeof live.omega === 'number'
                ? ` · ω ${live.omega >= 0 ? '+' : ''}${live.omega.toFixed(2)} Pa/s`
                : '';
              const altTxt = typeof live.altKm === 'number' ? ` (${live.altKm.toFixed(1)}km)` : '';
              const pill = `${Math.round(live.pressure)} hPa${altTxt}${wTxt} · ${Math.round(live.speed || 0)} m/s`;
              ctx.font = 'bold 10.5px system-ui, sans-serif';
              ctx.textAlign = 'left';
              ctx.textBaseline = 'middle';
              const pw = ctx.measureText(pill).width + 12;
              const px = Math.min(W - pw - 8, p[0] + 12);
              const py = Math.max(8, p[1] - 10);
              ctx.fillStyle = 'rgba(15, 23, 42, 0.90)';
              ctx.beginPath();
              ctx.roundRect(px, py, pw, 19, 5);
              ctx.fill();
              ctx.strokeStyle = '#38bdf8';
              ctx.lineWidth = 1;
              ctx.stroke();
              ctx.fillStyle = '#f8fafc';
              ctx.fillText(pill, px + 6, py + 9.5);
            } else if (isCore && typeof live.intensity === 'number' && p[0] > 0 && p[0] < W && p[1] > 0 && p[1] < H) {
              const uTxt = group.units ? ` ${group.units}` : '';
              const pill = `${_formatCoreVal(live.intensity)}${uTxt} · ${Math.round(live.speed || 0)} m/s`;
              ctx.font = 'bold 10.5px system-ui, sans-serif';
              ctx.textAlign = 'left';
              ctx.textBaseline = 'middle';
              const pw = ctx.measureText(pill).width + 12;
              const px = Math.min(W - pw - 8, p[0] + 12);
              const py = Math.max(8, p[1] - 10);
              ctx.fillStyle = 'rgba(15, 23, 42, 0.90)';
              ctx.beginPath();
              ctx.roundRect(px, py, pw, 19, 5);
              ctx.fill();
              ctx.strokeStyle = '#f59e0b';
              ctx.lineWidth = 1;
              ctx.stroke();
              ctx.fillStyle = '#f8fafc';
              ctx.fillText(pill, px + 6, py + 9.5);
            }
          }
        }
      }
    }
  }

  if (disc.isDisc) {
    ctx.restore();
  }

  if (legendMode) {
    ctx.globalAlpha = 1.0;
    const lw = 176, lh = 44;
    const lx = 14, ly = Math.max(60, H - 108);
    ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
    ctx.beginPath();
    ctx.roundRect(lx, ly, lw, lh, 6);
    ctx.fill();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.font = 'bold 10px system-ui, sans-serif';
    ctx.fillStyle = '#e2e8f0';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    const legendTitle = legendMode === 'pressure'
      ? '3D Parcel Pressure (hPa)'
      : (legendMode === 'intensity'
        ? `Core Intensity${legendMeta && legendMeta.units ? ` (${legendMeta.units})` : ''}`
        : 'Parcel Vertical Velocity ω (Pa/s)');
    ctx.fillText(legendTitle, lx + 8, ly + 5);
    const bx = lx + 8, by = ly + 20, bw = lw - 16, bh = 8;
    const grad = ctx.createLinearGradient(bx, 0, bx + bw, 0);
    if (legendMode === 'pressure') {
      grad.addColorStop(0.0, 'hsl(10, 92%, 56%)');
      grad.addColorStop(0.35, 'hsl(70, 92%, 52%)');
      grad.addColorStop(0.7, 'hsl(180, 92%, 54%)');
      grad.addColorStop(1.0, 'hsl(235, 92%, 58%)');
    } else if (legendMode === 'intensity') {
      grad.addColorStop(0.0, 'hsl(195, 92%, 56%)');
      grad.addColorStop(0.5, 'hsl(95, 92%, 54%)');
      grad.addColorStop(1.0, 'hsl(5, 92%, 56%)');
    } else {
      grad.addColorStop(0.0, 'hsl(220, 95%, 56%)');
      grad.addColorStop(0.5, 'hsl(200, 25%, 65%)');
      grad.addColorStop(1.0, 'hsl(10, 95%, 56%)');
    }
    ctx.fillStyle = grad;
    ctx.fillRect(bx, by, bw, bh);
    ctx.font = '9.5px system-ui, sans-serif';
    ctx.fillStyle = '#cbd5e1';
    ctx.textBaseline = 'top';
    if (legendMode === 'pressure') {
      ctx.textAlign = 'left'; ctx.fillText('1000', bx, by + 10);
      ctx.textAlign = 'center'; ctx.fillText('500', bx + bw * 0.58, by + 10);
      ctx.textAlign = 'right'; ctx.fillText('150 hPa', bx + bw, by + 10);
    } else if (legendMode === 'intensity' && legendMeta) {
      const isMin = legendMeta.extremum === 'min';
      const leftV = isMin ? legendMeta.maxIntensity : legendMeta.minIntensity;
      const rightV = isMin ? legendMeta.minIntensity : legendMeta.maxIntensity;
      const midV = 0.5 * (Number(leftV) + Number(rightV));
      ctx.textAlign = 'left'; ctx.fillText(_formatCoreVal(Number(leftV)), bx, by + 10);
      ctx.textAlign = 'center'; ctx.fillText(_formatCoreVal(midV), bx + bw * 0.5, by + 10);
      ctx.textAlign = 'right'; ctx.fillText(_formatCoreVal(Number(rightV)), bx + bw, by + 10);
    } else {
      ctx.textAlign = 'left'; ctx.fillText('-1 (Up)', bx, by + 10);
      ctx.textAlign = 'center'; ctx.fillText('0', bx + bw * 0.5, by + 10);
      ctx.textAlign = 'right'; ctx.fillText('+1 (Sink)', bx + bw, by + 10);
    }
  }
  ctx.restore();
}

function setVectorBorders(cfg) {
  if (!cfg) return;
  if (cfg.enabled !== undefined) vectorBorders.enabled = Boolean(cfg.enabled);
  if (cfg.showLabels !== undefined) vectorBorders.showLabels = Boolean(cfg.showLabels);
  if (cfg.color !== undefined) vectorBorders.color = String(cfg.color);
  if (cfg.width !== undefined) vectorBorders.width = Math.max(0.5, Number(cfg.width) || 1.4);
  renderOverlay();
}

function _applyRasterLayers() {
  if (!_mapStyleReady) return;

  if (glMap.getLayer('mp-basemap')) glMap.removeLayer('mp-basemap');
  if (glMap.getSource('mp-basemap')) glMap.removeSource('mp-basemap');
  for (const lid of _activeOverlayLayerIds) {
    if (glMap.getLayer(lid)) glMap.removeLayer(lid);
    if (glMap.getSource(lid)) glMap.removeSource(lid);
  }
  _activeOverlayLayerIds = [];

  if (_pendingBasemapCfg && _pendingBasemapCfg.url) {
    const cfg = _pendingBasemapCfg;
    glMap.addSource('mp-basemap', {
      type: 'raster',
      tiles: _expandTileUrls(cfg.url),
      tileSize: 256,
      maxzoom: Math.min(22, Number(cfg.maxZoom || 18)),
    });
    glMap.addLayer({
      id: 'mp-basemap',
      type: 'raster',
      source: 'mp-basemap',
      paint: {
        'raster-opacity': Number(cfg.opacity ?? 1.0),
        'raster-fade-duration': 80,
      },
    });
  }

  if (Array.isArray(_pendingOverlayCfgs)) {
    _pendingOverlayCfgs.forEach((cfg, idx) => {
      if (!cfg || !cfg.url) return;
      const lid = `mp-overlay-${idx}`;
      glMap.addSource(lid, {
        type: 'raster',
        tiles: _expandTileUrls(cfg.url),
        tileSize: 256,
        maxzoom: Math.min(22, Number(cfg.maxZoom || 18)),
      });
      glMap.addLayer({
        id: lid,
        type: 'raster',
        source: lid,
        paint: {
          'raster-opacity': Number(cfg.opacity ?? 0.9),
          'raster-fade-duration': 80,
        },
      });
      _activeOverlayLayerIds.push(lid);
    });
  }
}

glMap.on('load', () => {
  _mapStyleReady = true;
  _applyRasterLayers();
});

function setBasemap(key) {
  const cfg = BASEMAPS[key] || BASEMAPS.osm;
  setBasemapConfig(cfg);
}

function setBasemapConfig(cfg) {
  if (!cfg || !cfg.url) return;
  _pendingBasemapCfg = cfg;
  _applyRasterLayers();
}

function setTileOverlays(overlayCfgs) {
  _pendingOverlayCfgs = Array.isArray(overlayCfgs) ? overlayCfgs : [];
  _applyRasterLayers();
}
setBasemap('osm');

// ---------------- Swipe / Split-Screen Compare Divider ----------------
const swipeCfg = { enabled: false, leftId: null, rightId: null, pos: 0.5 };
const swipeDiv = document.getElementById('swipe-divider');
let draggingSwipe = false;

swipeDiv.addEventListener('mousedown', (e) => {
  draggingSwipe = true;
  e.preventDefault();
  e.stopPropagation();
});
window.addEventListener('mousemove', (e) => {
  if (!draggingSwipe) return;
  const rect = document.getElementById('map').getBoundingClientRect();
  swipeCfg.pos = Math.max(0.05, Math.min(0.95, (e.clientX - rect.left) / Math.max(1, rect.width)));
  swipeDiv.style.left = `${(swipeCfg.pos * 100).toFixed(2)}%`;
  scheduleRender();
});
window.addEventListener('mouseup', () => { draggingSwipe = false; });

function setSwipeCompare(cfg) {
  swipeCfg.enabled = Boolean(cfg && cfg.enabled);
  swipeCfg.leftId = cfg ? (cfg.leftId || null) : null;
  swipeCfg.rightId = cfg ? (cfg.rightId || null) : null;
  swipeDiv.style.display = swipeCfg.enabled ? 'block' : 'none';
  swipeDiv.style.left = `${(swipeCfg.pos * 100).toFixed(2)}%`;
  render();
}

// ---------------- 2. Shift+Drag Box & Click-to-Place Label ----------------
let regionBounds = null;
let isDrawingBox = false;
let boxStartLatLng = null;

let labelPlaceMode = false;
let pendingLabelText = 'Point';
let pendingLabelColor = '#ffffff';
let mapLabels = []; // [{ id, lat, lon, text, color, fontSize }]

// Analysis pick modes: null | 'meteogram' | 'skewt' | 'xsec'
let analysisPickMode = null;
let xsecStartLatLng = null;
let analysisMarkers = []; // [{ lat, lon, fillColor, label }]
let analysisLines = [];   // [{ lat1, lon1, lat2, lon2, color }]

function clearAnalysisGraphics() {
  analysisMarkers = [];
  analysisLines = [];
  xsecStartLatLng = null;
  renderOverlay();
}

function _showHintBanner(text, accentColor) {
  const hint = document.getElementById('hint-hud');
  const dot = document.getElementById('hint-hud-dot');
  const txt = document.getElementById('hint-hud-text');
  if (!hint) return;
  if (txt) txt.textContent = text || '';
  if (dot) dot.style.background = accentColor || '#38bdf8';
  hint.style.borderColor = accentColor || '#38bdf8';
  hint.style.display = 'flex';
}

function _hideHintBanner() {
  const hint = document.getElementById('hint-hud');
  const txt = document.getElementById('hint-hud-text');
  if (txt) txt.textContent = '';
  if (hint) hint.style.display = 'none';
}

const _cancelHintBtn = document.getElementById('hint-hud-cancel');
if (_cancelHintBtn) {
  _cancelHintBtn.addEventListener('click', (ev) => {
    ev.stopPropagation();
    analysisPickMode = null;
    labelPlaceMode = false;
    clearAnalysisGraphics();
    const mapEl = document.getElementById('map');
    if (mapEl) mapEl.classList.remove('label-place-cursor');
    if (projState.mode !== 'mercator') canvas.style.cursor = 'grab';
    _hideHintBanner();
    window.parent.postMessage({ type: 'metplot_pick_cancelled' }, '*');
  });
}

let _dropDepth = 0;
const _dropOverlay = document.getElementById('drop-overlay');
window.addEventListener('dragenter', (ev) => {
  ev.preventDefault();
  _dropDepth++;
  if (_dropOverlay) _dropOverlay.classList.add('open');
});
window.addEventListener('dragover', (ev) => {
  ev.preventDefault();
});
window.addEventListener('dragleave', (ev) => {
  ev.preventDefault();
  _dropDepth = Math.max(0, _dropDepth - 1);
  if (_dropDepth === 0 && _dropOverlay) _dropOverlay.classList.remove('open');
});
window.addEventListener('drop', async (ev) => {
  ev.preventDefault();
  _dropDepth = 0;
  if (_dropOverlay) _dropOverlay.classList.remove('open');
  const dt = ev.dataTransfer;
  if (!dt) return;
  if (dt.files && dt.files.length > 0) {
    const f = dt.files[0];
    if (f.size > 250 * 1024 * 1024) {
      window.parent.postMessage({ type: 'metplot_file_dropped', error: 'File exceeds 250 MB drop limit. Use Open button for instant zero-copy loading.' }, '*');
      return;
    }
    try {
      const resp = await fetch(`/api/plot/drop_upload?name=${encodeURIComponent(f.name)}`, {
        method: 'POST',
        body: f,
      });
      if (!resp.ok) throw new Error(await resp.text());
      const data = await resp.json();
      window.parent.postMessage({ type: 'metplot_file_dropped', path: data.path, ext: data.ext, name: f.name }, '*');
    } catch (err) {
      window.parent.postMessage({ type: 'metplot_file_dropped', error: String(err) }, '*');
    }
    return;
  }
  const uri = dt.getData('text/uri-list') || dt.getData('text/plain') || '';
  if (uri.trim()) {
    window.parent.postMessage({ type: 'metplot_file_dropped', uri: uri.trim() }, '*');
  }
});

function setAnalysisPickMode(mode) {
  analysisPickMode = mode || null;
  xsecStartLatLng = null;
  const mapEl = document.getElementById('map');
  if (analysisPickMode === 'meteogram') {
    labelPlaceMode = false;
    mapEl.classList.add('label-place-cursor');
    if (projState.mode !== 'mercator') canvas.style.cursor = 'crosshair';
    _showHintBanner('Meteogram: Click anywhere on the map to open Point Time Series / Plume', '#38bdf8');
  } else if (analysisPickMode === 'skewt') {
    labelPlaceMode = false;
    mapEl.classList.add('label-place-cursor');
    if (projState.mode !== 'mercator') canvas.style.cursor = 'crosshair';
    _showHintBanner('Skew-T & Hodograph: Click anywhere on the map to extract sounding', '#facc15');
  } else if (analysisPickMode === 'xsec') {
    labelPlaceMode = false;
    mapEl.classList.add('label-place-cursor');
    if (projState.mode !== 'mercator') canvas.style.cursor = 'crosshair';
    _showHintBanner('Cross-Section: Click Point A, then click Point B on the map', '#f87171');
  } else if (analysisPickMode === 'trajectory') {
    labelPlaceMode = false;
    mapEl.classList.add('label-place-cursor');
    if (projState.mode !== 'mercator') canvas.style.cursor = 'crosshair';
    _showHintBanner('Trajectory: Click anywhere on the map to trace air parcel path', '#22d3ee');
  } else if (analysisPickMode === 'core_track') {
    labelPlaceMode = false;
    mapEl.classList.add('label-place-cursor');
    if (projState.mode !== 'mercator') canvas.style.cursor = 'crosshair';
    _showHintBanner('Core Tracker: Click on or near a feature core (max/min) to track across time', '#f59e0b');
  } else {
    mapEl.classList.remove('label-place-cursor');
    if (projState.mode !== 'mercator') canvas.style.cursor = 'grab';
    _hideHintBanner();
  }
}

const hudConfig = {
  customTitle: '',
  customSubtitle: '',
  colorbarPos: 'bottom-right',
  showTitle: true,
  showColorbar: true,
  showZoomControl: true,
  showHoverHud: true,
};

function applyColorbarDock() {
  const dockBottom = (hudConfig.colorbarPos === 'dock-bottom') && hudConfig.showColorbar;
  const mapEl = document.getElementById('map');
  const hoverEl = document.getElementById('hover-hud');
  if (mapEl) {
    mapEl.style.height = dockBottom ? 'calc(100% - 64px)' : '100%';
    mapEl.style.bottom = dockBottom ? '64px' : '0';
  }
  if (hoverEl) {
    hoverEl.style.bottom = dockBottom ? '70px' : '14px';
  }
  if (dockBottom) {
    document.documentElement.style.setProperty('--mp-canvas-bg', _projBgColor());
  }
  map.invalidateSize({ animate: false });
}

function handleMapClickLatLon(lat, lon) {
  lat = Number(lat.toFixed(4));
  lon = Number(lon.toFixed(4));
  if (analysisPickMode === 'meteogram' || analysisPickMode === 'skewt' || analysisPickMode === 'trajectory' || analysisPickMode === 'core_track') {
    const modeNow = analysisPickMode;
    analysisMarkers = [];
    analysisLines = [];
    if (modeNow !== 'trajectory' && modeNow !== 'core_track') {
      analysisMarkers.push({
        lat,
        lon,
        fillColor: modeNow === 'skewt' ? '#facc15' : '#38bdf8',
        label: '',
      });
    }
    setAnalysisPickMode(null);
    renderOverlay();
    window.parent.postMessage({ type: 'metplot_point_picked', mode: modeNow, lat, lon }, '*');
    return;
  }
  if (analysisPickMode === 'xsec') {
    if (!xsecStartLatLng) {
      xsecStartLatLng = [lat, lon];
      analysisMarkers = [{ lat, lon, fillColor: '#ef4444', label: 'A' }];
      analysisLines = [];
      _showHintBanner(`Cross-Section: Point A (${lat.toFixed(2)}, ${lon.toFixed(2)}) set — now click Point B`, '#f87171');
      renderOverlay();
    } else {
      const [lat1, lon1] = xsecStartLatLng;
      analysisMarkers.push({ lat, lon, fillColor: '#ef4444', label: 'B' });
      analysisLines.push({ lat1, lon1, lat2: lat, lon2: lon, color: '#ef4444' });
      setAnalysisPickMode(null);
      renderOverlay();
      window.parent.postMessage({ type: 'metplot_xsec_picked', lat1, lon1, lat2: lat, lon2: lon }, '*');
    }
    return;
  }
  if (!labelPlaceMode) return;
  const lbl = {
    id: 'lbl_' + Date.now() + '_' + Math.floor(Math.random() * 1000),
    lat,
    lon,
    text: pendingLabelText || 'Label',
    color: pendingLabelColor || '#ffffff',
    fontSize: 13,
  };
  mapLabels.push(lbl);
  renderOverlay();
  window.parent.postMessage({ type: 'metplot_label_added', label: lbl }, '*');
}

map.on('click', (e) => {
  handleMapClickLatLon(e.latlng.lat, e.latlng.lng);
});

map.on('mousedown', (e) => {
  if (e.originalEvent.shiftKey && e.originalEvent.button === 0) {
    map.dragging.disable();
    isDrawingBox = true;
    boxStartLatLng = e.latlng;
    regionBounds = [
      Number(boxStartLatLng.lat.toFixed(3)),
      Number(boxStartLatLng.lat.toFixed(3)),
      Number(boxStartLatLng.lng.toFixed(3)),
      Number(boxStartLatLng.lng.toFixed(3)),
    ];
    renderOverlay();
  }
});

map.on('mousemove', (e) => {
  updateHoverReadout(e.latlng);
  if (isDrawingBox && boxStartLatLng) {
    regionBounds = [
      Number(Math.max(boxStartLatLng.lat, e.latlng.lat).toFixed(3)),
      Number(Math.min(boxStartLatLng.lat, e.latlng.lat).toFixed(3)),
      Number(Math.min(boxStartLatLng.lng, e.latlng.lng).toFixed(3)),
      Number(Math.max(boxStartLatLng.lng, e.latlng.lng).toFixed(3)),
    ];
    renderOverlay();
  }
});

map.on('mouseup', () => {
  if (isDrawingBox) {
    isDrawingBox = false;
    map.dragging.enable();
    renderOverlay();
  }
});

