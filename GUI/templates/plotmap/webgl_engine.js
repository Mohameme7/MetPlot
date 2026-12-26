// ---------------- 3. WebGL2 Multi-Layer Shader Engine ----------------
const canvas = document.getElementById('gl-canvas');
const overlayCanvas = document.getElementById('overlay-canvas');
const overlayCtx = overlayCanvas.getContext('2d');

const gl = canvas.getContext('webgl2', {
  alpha: true,
  antialias: false,
  premultipliedAlpha: true,
  preserveDrawingBuffer: true,
});

const VS_SRC = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = vec2((a_pos.x + 1.0) * 0.5, (1.0 - a_pos.y) * 0.5);
  gl_Position = vec4(a_pos, 0.0, 1.0);
}`;

const FS_SRC = `#version 300 es
precision highp float;
precision highp sampler2D;

in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_dataTexA;
uniform sampler2D u_dataTexB;
uniform sampler2D u_cmapTex;
uniform float u_blend;
uniform float u_scale;
uniform float u_offset;
uniform vec2 u_gridSize;
uniform vec4 u_dataBounds;     // (lonMin, lonMax, latMin, latMax)
uniform vec4 u_viewBounds;     // (lonMin, lonMax, mercTop, mercBot)
uniform int u_projMode;        // 0=mercator, 1=orthographic, 2=polar_north, 3=polar_south, 4=equirectangular
uniform vec4 u_projParams;     // (centerLonDeg, centerLatDeg, scale, aspect)
uniform vec3 u_projExtra;      // (panX, panY, polarRhoMax)
uniform int u_isBackdropPass;
uniform vec4 u_backdropColor;
uniform float u_vmin;
uniform float u_vmax;
uniform float u_opacity;
uniform int u_mode;            // 0=smooth, 1=filled, 2=smooth+lines, 3=filled+lines, 4=lines_only
uniform float u_contourLevels;
uniform float u_lineWidth;
uniform vec3 u_lineColor;
uniform int u_clipOutOfRange;
uniform int u_maskBelow;
uniform float u_maskThreshold;
uniform int u_isUint16A;
uniform vec2 u_qRangeA;
uniform int u_isUint16B;
uniform vec2 u_qRangeB;
uniform int u_reliefEnabled;
uniform float u_reliefStrength;
uniform float u_reliefAzimuth;
uniform float u_reliefElevation;
uniform int u_reliefStyle;
uniform int u_reliefVolumetric;

const float PI = 3.141592653589793;
const float SENTINEL = -1.0e20;

float fetchRaw(sampler2D tex, ivec2 coord, int isU16, vec2 qRange, out bool ok) {
  if (isU16 == 1) {
    vec2 rg = texelFetch(tex, coord, 0).rg;
    float q = floor(rg.r * 255.0 + 0.5) + floor(rg.g * 255.0 + 0.5) * 256.0;
    if (q >= 65534.5) { ok = false; return 0.0; }
    ok = true;
    return mix(qRange.x, qRange.y, q / 65534.0);
  }
  float v = texelFetch(tex, coord, 0).r;
  if (v < SENTINEL) { ok = false; return 0.0; }
  ok = true;
  return v;
}

float sampleTex(sampler2D tex, vec2 normUV, int isU16, vec2 qRange, bool wrapPeriodic, out bool valid) {
  ivec2 maxC = ivec2(u_gridSize) - ivec2(1, 1);
  int ix0, ix1;
  float tx;
  if (wrapPeriodic) {
    float wF = max(u_gridSize.x, 1.0);
    int wI = max(int(wF), 1);
    float fx = fract(normUV.x) * wF;
    ix0 = int(floor(fx)) % wI;
    if (ix0 < 0) ix0 += wI;
    ix1 = (ix0 + 1) % wI;
    tx = fract(fx);
  } else {
    float fx = clamp(normUV.x, 0.0, 1.0) * (u_gridSize.x - 1.0);
    ix0 = clamp(int(floor(fx)), 0, maxC.x);
    ix1 = min(ix0 + 1, maxC.x);
    tx = fract(fx);
  }
  float fy = clamp(normUV.y, 0.0, 1.0) * (u_gridSize.y - 1.0);
  int iy0 = clamp(int(floor(fy)), 0, maxC.y);
  int iy1 = min(iy0 + 1, maxC.y);
  float ty = fract(fy);

  bool ok00, ok10, ok01, ok11;
  float v00 = fetchRaw(tex, ivec2(ix0, iy0), isU16, qRange, ok00);
  float v10 = fetchRaw(tex, ivec2(ix1, iy0), isU16, qRange, ok10);
  float v01 = fetchRaw(tex, ivec2(ix0, iy1), isU16, qRange, ok01);
  float v11 = fetchRaw(tex, ivec2(ix1, iy1), isU16, qRange, ok11);

  if (!ok00 || !ok10 || !ok01 || !ok11) {
    valid = false;
    return 0.0;
  }
  valid = true;
  return mix(mix(v00, v10, tx), mix(v01, v11, tx), ty);
}

float sampleBlended(vec2 normUV, bool wrapPeriodic, out bool ok) {
  bool okA = false;
  float a = sampleTex(u_dataTexA, normUV, u_isUint16A, u_qRangeA, wrapPeriodic, okA);
  if (!okA) {
    ok = false;
    return 0.0;
  }
  float v = a;
  if (u_blend > 0.0005) {
    bool okB = false;
    float b = sampleTex(u_dataTexB, normUV, u_isUint16B, u_qRangeB, wrapPeriodic, okB);
    if (okB) v = mix(a, b, u_blend);
  }
  ok = true;
  return v * u_scale + u_offset;
}

vec4 sampleRgbaTex(sampler2D tex, vec2 normUV, bool wrapPeriodic) {
  ivec2 maxC = ivec2(u_gridSize) - ivec2(1, 1);
  int ix0, ix1;
  float tx;
  if (wrapPeriodic) {
    float wF = max(u_gridSize.x, 1.0);
    int wI = max(int(wF), 1);
    float fx = fract(normUV.x) * wF;
    ix0 = int(floor(fx)) % wI;
    if (ix0 < 0) ix0 += wI;
    ix1 = (ix0 + 1) % wI;
    tx = fract(fx);
  } else {
    float fx = clamp(normUV.x, 0.0, 1.0) * (u_gridSize.x - 1.0);
    ix0 = clamp(int(floor(fx)), 0, maxC.x);
    ix1 = min(ix0 + 1, maxC.x);
    tx = fract(fx);
  }
  float fy = clamp(normUV.y, 0.0, 1.0) * (u_gridSize.y - 1.0);
  int iy0 = clamp(int(floor(fy)), 0, maxC.y);
  int iy1 = min(iy0 + 1, maxC.y);
  float ty = fract(fy);

  vec4 c00 = texelFetch(tex, ivec2(ix0, iy0), 0);
  vec4 c10 = texelFetch(tex, ivec2(ix1, iy0), 0);
  vec4 c01 = texelFetch(tex, ivec2(ix0, iy1), 0);
  vec4 c11 = texelFetch(tex, ivec2(ix1, iy1), 0);
  return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

float sampleHeight(float uu, float vv, bool wrapLon, bool periodicOpen, float span, float fallbackH) {
  vec2 uv = vec2(wrapLon ? fract(uu) : clamp(uu, 0.0, 1.0), clamp(vv, 0.0, 1.0));
  bool ok = false;
  float v = sampleBlended(uv, periodicOpen, ok);
  return ok ? (v - u_vmin) / span : fallbackH;
}

void main() {
  float lon = 0.0;
  float lat = 0.0;
  float edgeMask = 1.0;

  if (u_projMode == 0) {
    if (u_isBackdropPass == 1) discard;
    lon = mix(u_viewBounds.x, u_viewBounds.y, v_uv.x);
    float mercY = mix(u_viewBounds.z, u_viewBounds.w, v_uv.y);
    lat = degrees(2.0 * atan(exp(mercY)) - 0.5 * PI);
  } else {
    float cLon = u_projParams.x;
    float cLat = u_projParams.y;
    float pScale = max(u_projParams.z, 0.05);
    float aspect = max(u_projParams.w, 0.1);
    vec2 s = vec2((v_uv.x * 2.0 - 1.0) * aspect, 1.0 - v_uv.y * 2.0);
    vec2 p = (s - u_projExtra.xy) / pScale;
    float rNorm = length(p);

    if (u_isBackdropPass == 1) {
      if (u_projMode == 1 || u_projMode == 2 || u_projMode == 3) {
        float aa = max(fwidth(rNorm), 0.0015);
        float mask = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, rNorm);
        if (mask < 0.002) discard;
        float bgA = u_backdropColor.a * mask;
        outColor = vec4(u_backdropColor.rgb * bgA, bgA);
        return;
      }
      discard;
    }

    if (u_projMode == 1) {
      // Orthographic 3D Globe
      float aa = max(fwidth(rNorm), 0.0015);
      if (rNorm > 1.0 + aa) discard;
      edgeMask = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, rNorm);
      float rho = min(rNorm, 1.0);
      float c = asin(clamp(rho, 0.0, 1.0));
      float lat0 = radians(cLat);
      float lon0 = radians(cLon);
      float sinC = sin(c), cosC = cos(c);
      lat = degrees(asin(clamp(cosC * sin(lat0) + (rNorm > 1e-6 ? (p.y * sinC * cos(lat0)) / rNorm : 0.0), -1.0, 1.0)));
      lon = degrees(lon0 + atan(p.x * sinC, rNorm * cos(lat0) * cosC - p.y * sin(lat0) * sinC));
    } else if (u_projMode == 2) {
      // North Polar Stereographic
      float aa = max(fwidth(rNorm), 0.0015);
      if (rNorm > 1.0 + aa) discard;
      edgeMask = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, rNorm);
      float rho = rNorm * max(u_projExtra.z, 0.05);
      lat = 90.0 - degrees(2.0 * atan(rho));
      lon = cLon + degrees(atan(p.x, -p.y));
    } else if (u_projMode == 3) {
      // South Polar Stereographic
      float aa = max(fwidth(rNorm), 0.0015);
      if (rNorm > 1.0 + aa) discard;
      edgeMask = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, rNorm);
      float rho = rNorm * max(u_projExtra.z, 0.05);
      lat = -90.0 + degrees(2.0 * atan(rho));
      lon = cLon + degrees(atan(p.x, p.y));
    } else {
      // Equirectangular (Plate Carree)
      lon = cLon + p.x * 90.0;
      lat = cLat + p.y * 90.0;
      if (lat < -90.0 || lat > 90.0) discard;
    }
    lon = mod(lon + 180.0, 360.0) - 180.0;
  }

  float lonMin = u_dataBounds.x;
  float lonMax = u_dataBounds.y;
  float latMin = u_dataBounds.z;
  float latMax = u_dataBounds.w;

  float latStepEst = (latMax - latMin) / max(u_gridSize.y - 1.0, 1.0);
  if (latMax >= 90.0 - latStepEst * 1.25 && lat > latMax) lat = latMax;
  if (latMin <= -90.0 + latStepEst * 1.25 && lat < latMin) lat = latMin;
  if (lat < latMin || lat > latMax) discard;

  float lonSpan = lonMax - lonMin;
  float lonStepEst = lonSpan / max(u_gridSize.x - 1.0, 1.0);
  bool wrapLon = (lonSpan + lonStepEst * 1.15 >= 359.5);
  bool periodicOpen = wrapLon && (lonSpan < 359.95);
  float u = 0.0;
  if (wrapLon) {
    float dLon = mod(lon - lonMin, 360.0);
    u = periodicOpen ? (dLon / 360.0) : clamp(dLon / max(lonSpan, 1e-6), 0.0, 1.0);
  } else {
    if (lon < lonMin && (lon + 360.0) <= lonMax) lon += 360.0;
    else if (lon > lonMax && (lon - 360.0) >= lonMin) lon -= 360.0;
    if (lon < lonMin || lon > lonMax) discard;
    u = (lon - lonMin) / max(lonSpan, 1e-6);
  }
  float v = (latMax - lat) / max(latMax - latMin, 1e-6);

  if (u_isUint16A == 2) {
    vec4 colA = sampleRgbaTex(u_dataTexA, vec2(u, v), periodicOpen);
    vec4 colOut = colA;
    if (u_blend > 0.0005 && u_isUint16B == 2) {
      vec4 colB = sampleRgbaTex(u_dataTexB, vec2(u, v), periodicOpen);
      colOut = mix(colA, colB, u_blend);
    }
    float outA = colOut.a * u_opacity * edgeMask;
    if (outA < 0.01) discard;
    outColor = vec4(colOut.rgb * outA, outA);
    return;
  }

  bool validVal = false;
  float val = sampleBlended(vec2(u, v), periodicOpen, validVal);
  if (!validVal) discard;

  if (u_maskBelow == 1 && val <= u_maskThreshold) discard;
  if (u_clipOutOfRange == 1 && (val < u_vmin || val > u_vmax)) discard;

  float span = max(u_vmax - u_vmin, 1e-9);
  float tRaw = (val - u_vmin) / span;
  float t = clamp(tRaw, 0.0, 1.0);

  float levels = max(u_contourLevels, 2.0);
  float tDisplay = t;
  if (u_mode == 1 || u_mode == 3) {
    tDisplay = (floor(min(t, 0.99999) * levels) + 0.5) / levels;
  }

  vec4 col = texture(u_cmapTex, vec2(tDisplay, 0.5));
  float alpha = u_opacity;

  if (u_reliefEnabled == 1 && u_reliefStrength > 0.001 && u_mode != 4) {
    vec2 texel = 1.0 / max(u_gridSize - 1.0, vec2(1.0));
    vec2 d1 = texel;
    vec2 d2 = texel * 4.0;

    float hTL = sampleHeight(u - d1.x, v - d1.y, wrapLon, periodicOpen, span, tRaw);
    float hT  = sampleHeight(u,        v - d1.y, wrapLon, periodicOpen, span, tRaw);
    float hTR = sampleHeight(u + d1.x, v - d1.y, wrapLon, periodicOpen, span, tRaw);
    float hL  = sampleHeight(u - d1.x, v,        wrapLon, periodicOpen, span, tRaw);
    float hR  = sampleHeight(u + d1.x, v,        wrapLon, periodicOpen, span, tRaw);
    float hBL = sampleHeight(u - d1.x, v + d1.y, wrapLon, periodicOpen, span, tRaw);
    float hB  = sampleHeight(u,        v + d1.y, wrapLon, periodicOpen, span, tRaw);
    float hBR = sampleHeight(u + d1.x, v + d1.y, wrapLon, periodicOpen, span, tRaw);

    float gxFine = ((hTR + 2.0 * hR + hBR) - (hTL + 2.0 * hL + hBL)) * 0.125;
    float gyFine = ((hTL + 2.0 * hT + hTR) - (hBL + 2.0 * hB + hBR)) * 0.125;
    float fineAvg = (hTL + hT + hTR + hL + hR + hBL + hB + hBR) * 0.125;
    float microCrest = tRaw - fineAvg;

    float bL = sampleHeight(u - d2.x, v, wrapLon, periodicOpen, span, tRaw);
    float bR = sampleHeight(u + d2.x, v, wrapLon, periodicOpen, span, tRaw);
    float bT = sampleHeight(u, v - d2.y, wrapLon, periodicOpen, span, tRaw);
    float bB = sampleHeight(u, v + d2.y, wrapLon, periodicOpen, span, tRaw);
    float gxBroad = (bR - bL) / 8.0;
    float gyBroad = (bT - bB) / 8.0;

    float resScale = sqrt(max(u_gridSize.x, 64.0) / 360.0);
    vec2 g;
    if (u_reliefStyle == 0) {
      vec2 gDetail = vec2(gxFine - 0.80 * gxBroad, gyFine - 0.80 * gyBroad);
      g = (gDetail * 1.65 + vec2(gxBroad, gyBroad) * 0.10) * (u_reliefStrength * 18.0 * resScale);
    } else {
      g = vec2(gxFine * 0.65 + gxBroad * 0.35, gyFine * 0.65 + gyBroad * 0.35) * (u_reliefStrength * 10.0 * resScale);
    }

    if (u_projMode == 2) {
      float dlonR = radians(lon - u_projParams.x);
      float cD = cos(dlonR), sD = sin(dlonR);
      g = vec2(g.x * cD - g.y * sD, g.x * sD + g.y * cD);
    } else if (u_projMode == 3) {
      float dlonR = radians(lon - u_projParams.x);
      float cD = cos(dlonR), sD = sin(dlonR);
      g = vec2(g.x * cD + g.y * sD, -g.x * sD + g.y * cD);
    } else if (u_projMode == 1) {
      float dlonR = radians(lon - u_projParams.x);
      float latR = radians(lat);
      float lat0R = radians(u_projParams.y);
      vec2 eDir = vec2(cos(dlonR), sin(lat0R) * sin(dlonR));
      vec2 nDir = vec2(-sin(latR) * sin(dlonR), cos(lat0R) * cos(latR) + sin(lat0R) * sin(latR) * cos(dlonR));
      float eLen = length(eDir);
      float nLen = length(nDir);
      g = g.x * (eLen > 1e-4 ? eDir / eLen : vec2(1.0, 0.0))
        + g.y * (nLen > 1e-4 ? nDir / nLen : vec2(0.0, 1.0));
    }

    vec2 gSoft = g / (1.0 + length(g) * 0.75);
    float az = radians(u_reliefAzimuth);
    vec2 sunDir = vec2(sin(az), cos(az));
    float dirLight = dot(-gSoft, sunDir);

    float crest = clamp(microCrest * u_reliefStrength * 22.0 * resScale, -0.45, 0.45);
    float elFactor = mix(1.30, 0.65, clamp((u_reliefElevation - 10.0) / 70.0, 0.0, 1.0));
    float delta = clamp((dirLight * 0.85 + crest * (u_reliefStyle == 0 ? 0.50 : 0.20)) * elFactor, -1.0, 1.0);
    float s = clamp(0.5 + delta * 0.5, 0.0, 1.0);

    // Pegtop / LightSource Soft Light blend: preserves vibrant chroma, never turns bright colors muddy
    vec3 c = col.rgb;
    vec3 sl = (1.0 - 2.0 * s) * c * c + 2.0 * s * c;
    float extra = clamp((u_reliefStrength - 1.0) * 0.45, 0.0, 0.65);
    vec3 sl2 = (1.0 - 2.0 * s) * sl * sl + 2.0 * s * sl;
    vec3 shaded = mix(sl, sl2, extra);
    float peakMod = mix(0.84, 1.12, s);
    col.rgb = clamp(shaded * mix(1.0, peakMod, 0.45), 0.0, 1.0);

    if (u_reliefVolumetric == 1) {
      float luma = dot(col.rgb, vec3(0.299, 0.587, 0.114));
      float peak = max(col.r, max(col.g, col.b));
      float glowMask = smoothstep(0.015, 0.48, max(luma * 1.15, peak * 0.85));
      alpha *= pow(glowMask, 0.85);
      if (alpha < 0.004) discard;
    }
  }

  if (u_mode == 2 || u_mode == 3 || u_mode == 4) {
    float scaled = tRaw * levels;
    float fw = max(fwidth(scaled), 1e-5);
    float distToLine = abs(fract(scaled + 0.5) - 0.5) / fw;
    float lineMask = 1.0 - smoothstep(u_lineWidth * 0.45, u_lineWidth * 0.45 + 1.0, distToLine);

    if (u_mode == 4) {
      if (lineMask < 0.02) discard;
      float lineA = lineMask * max(u_opacity, 0.85) * edgeMask;
      outColor = vec4(u_lineColor * lineA, lineA);
      return;
    } else {
      col.rgb = mix(col.rgb, u_lineColor, lineMask * 0.85);
    }
  }

  float outA = alpha * edgeMask;
  outColor = vec4(col.rgb * outA, outA);
}`;

function compileShader(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    console.error('Shader error:', gl.getShaderInfoLog(s));
  }
  return s;
}

let program = null;
let uniforms = {};

function makeDataTex() {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return tex;
}

function makeCmapTex() {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return tex;
}

if (gl) {
  program = gl.createProgram();
  gl.attachShader(program, compileShader(gl.VERTEX_SHADER, VS_SRC));
  gl.attachShader(program, compileShader(gl.FRAGMENT_SHADER, FS_SRC));
  gl.linkProgram(program);
  gl.useProgram(program);

  const quad = new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, quad, gl.STATIC_DRAW);
  const posLoc = gl.getAttribLocation(program, 'a_pos');
  gl.enableVertexAttribArray(posLoc);
  gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

  const uNames = [
    'u_dataTexA', 'u_dataTexB', 'u_cmapTex', 'u_blend', 'u_scale', 'u_offset',
    'u_gridSize', 'u_dataBounds', 'u_viewBounds', 'u_projMode', 'u_projParams',
    'u_projExtra', 'u_isBackdropPass', 'u_backdropColor',
    'u_vmin', 'u_vmax', 'u_opacity', 'u_mode', 'u_contourLevels',
    'u_lineWidth', 'u_lineColor', 'u_clipOutOfRange',
    'u_maskBelow', 'u_maskThreshold',
    'u_isUint16A', 'u_qRangeA', 'u_isUint16B', 'u_qRangeB',
    'u_reliefEnabled', 'u_reliefStrength', 'u_reliefAzimuth', 'u_reliefElevation',
    'u_reliefStyle', 'u_reliefVolumetric',
  ];
  for (const n of uNames) uniforms[n] = gl.getUniformLocation(program, n);
  gl.uniform1i(uniforms.u_dataTexA, 0);
  gl.uniform1i(uniforms.u_cmapTex, 1);
  gl.uniform1i(uniforms.u_dataTexB, 2);

  // Enable premultiplied alpha blending for multi-layer compositing!
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
}
const drawWindGlyphs = gl && window.createMetPlotWindGlyphs?.(gl, compileShader);
const drawWindStreamlines = gl && window.createMetPlotWindStreamlines?.(gl, compileShader);

