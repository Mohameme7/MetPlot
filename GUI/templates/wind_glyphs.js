(() => {
  const vertex = `#version 300 es
    precision highp float;
    precision highp int;
    precision highp sampler2D;
    uniform sampler2D fields[4];
    uniform vec4 bounds[4];
    uniform vec2 ranges[4];
    uniform int encoding[4];
    uniform vec2 viewport;
    uniform vec4 mercator;
    uniform vec4 projection;
    uniform vec2 pan;
    uniform int mode;
    uniform int columns;
    uniform float spacing;
    uniform float blend;
    uniform float unitScale;
    uniform float knotScale;
    uniform float glyphScale;
    uniform bool barbs;
    out vec2 glyph;
    out vec2 screen;
    flat out vec2 magnitude;
    flat out float hemisphere;
    flat out vec4 curvePts;

    bool geo(vec2 uv, out vec2 ll) {
      if (mode == 0) {
        ll = vec2(mix(mercator.x, mercator.y, uv.x),
          degrees(2.0 * atan(exp(mix(mercator.z, mercator.w, uv.y))) - 1.5707963268));
        return true;
      }
      float aspect = max(0.1, viewport.x / viewport.y);
      vec2 p = (vec2((uv.x * 2.0 - 1.0) * aspect, 1.0 - uv.y * 2.0) - pan) / max(0.05, projection.z);
      float rho = length(p);
      if (mode <= 3 && rho > 1.0) return false;
      if (mode == 1) {
        float lat0 = radians(projection.y);
        float cosC = sqrt(max(0.0, 1.0 - rho * rho));
        ll.x = projection.x + (rho > 1e-6 ? degrees(atan(p.x, cosC * cos(lat0) - p.y * sin(lat0))) : 0.0);
        ll.y = degrees(asin(clamp(cosC * sin(lat0) + p.y * cos(lat0), -1.0, 1.0)));
      } else if (mode == 2 || mode == 3) {
        float side = mode == 2 ? 1.0 : -1.0;
        ll = vec2(projection.x + (rho > 1e-6 ? degrees(atan(p.x, -side * p.y)) : 0.0),
          side * (90.0 - degrees(2.0 * atan(rho * projection.w))));
      } else {
        ll = projection.xy + p * 90.0;
        if (abs(ll.y) > 90.0) return false;
      }
      ll.x = mod(ll.x + 180.0, 360.0) - 180.0;
      return true;
    }

    float readCell(sampler2D field, ivec2 xy, vec2 range, int kind) {
      vec2 raw = texelFetch(field, xy, 0).rg;
      if (kind != 1) return raw.r;
      float q = dot(floor(raw * 255.0 + 0.5), vec2(1.0, 256.0));
      return q >= 65534.5 ? -9.99e30 : mix(range.x, range.y, q / 65534.0);
    }

    float sampleField(sampler2D field, vec4 area, vec2 range, int kind, vec2 ll) {
      ivec2 size = textureSize(field, 0);
      vec2 span = area.yw - area.xz;
      vec2 step = span / vec2(max(size - 1, ivec2(1)));
      if (area.w >= 90.0 - step.y * 1.25) ll.y = min(ll.y, area.w);
      if (area.z <= -90.0 + step.y * 1.25) ll.y = max(ll.y, area.z);
      if (ll.y < area.z || ll.y > area.w) return -9.99e30;
      bool wrap = span.x + step.x * 1.15 >= 359.5;
      bool periodic = wrap && span.x < 359.95;
      if (wrap) {
        ll.x = area.x + mod(ll.x - area.x, 360.0);
      } else {
        if (ll.x < area.x && ll.x + 360.0 <= area.y) ll.x += 360.0;
        else if (ll.x > area.y && ll.x - 360.0 >= area.x) ll.x -= 360.0;
        if (ll.x < area.x || ll.x > area.y) return -9.99e30;
      }
      vec2 xy = clamp(vec2(ll.x - area.x, area.w - ll.y) / max(span, vec2(1e-6)), 0.0, 1.0) * vec2(size - 1);
      if (periodic) xy.x = mod((ll.x - area.x) * float(size.x) / 360.0, float(size.x));
      ivec2 a = min(ivec2(xy), size - 1);
      ivec2 b = min(a + 1, size - 1);
      if (periodic) b.x = (a.x + 1) % size.x;
      vec4 v = vec4(readCell(field, a, range, kind), readCell(field, ivec2(b.x, a.y), range, kind),
        readCell(field, ivec2(a.x, b.y), range, kind), readCell(field, b, range, kind));
      if (any(lessThan(v, vec4(-1e20)))) return -9.99e30;
      vec2 f = fract(xy);
      return mix(mix(v.x, v.y, f.x), mix(v.z, v.w, f.x), f.y);
    }

    vec2 screenWind(vec2 wind, vec2 ll) {
      float delta = radians(ll.x - projection.x);
      if (mode == 2 || mode == 3) {
        float c = cos(delta), s = sin(delta) * (mode == 2 ? 1.0 : -1.0);
        wind = vec2(wind.x * c - wind.y * s, wind.x * s + wind.y * c);
      } else if (mode == 1) {
        float phi = radians(ll.y), phi0 = radians(projection.y);
        vec2 east = vec2(cos(delta), sin(phi0) * sin(delta));
        vec2 north = vec2(-sin(phi) * sin(delta), cos(phi0) * cos(phi) + sin(phi0) * sin(phi) * cos(delta));
        wind = wind.x * (length(east) > 1e-6 ? normalize(east) : vec2(1, 0))
             + wind.y * (length(north) > 1e-6 ? normalize(north) : vec2(0, 1));
      }
      return wind * vec2(1.0, -1.0);
    }

    void main() {
      vec2 center = (vec2(gl_InstanceID % columns, gl_InstanceID / columns) + 0.5) * spacing;
      vec2 ll;
      gl_Position = vec4(2, 2, 0, 1);
      if (!geo(center / viewport, ll)) return;
      float u = sampleField(fields[0], bounds[0], ranges[0], encoding[0], ll);
      float v = sampleField(fields[1], bounds[1], ranges[1], encoding[1], ll);
      if (u < -1e20 || v < -1e20) return;
      if (blend > 0.0005) {
        float nextU = sampleField(fields[2], bounds[2], ranges[2], encoding[2], ll);
        float nextV = sampleField(fields[3], bounds[3], ranges[3], encoding[3], ll);
        if (nextU > -1e20) u = mix(u, nextU, blend);
        if (nextV > -1e20) v = mix(v, nextV, blend);
      }
      vec2 wind = vec2(u, v) * unitScale;
      float speed = length(wind);
      float lengthPx = clamp((6.0 + speed * 0.9) * glyphScale, 6.0, 34.0);
      vec2 d = screenWind(wind, ll);
      d = length(d) > 1e-6 ? normalize(d) : vec2(1, 0);
      if (barbs) d = -d;
      magnitude = vec2(speed, barbs ? speed * knotScale : lengthPx);
      hemisphere = ll.y < 0.0 ? 1.0 : -1.0;

      vec2 p0 = vec2(-lengthPx * 0.45, 0.0);
      vec2 p2 = vec2(lengthPx * 0.55, 0.0);
      float padY = 7.0;
      if (!barbs) {
        vec2 nrm = vec2(-d.y, d.x);
        vec2 llBack, llFwd;
        vec2 dBack = d, dFwd = d;
        vec2 cBack = center - d * (lengthPx * 0.45);
        vec2 cFwd = center + d * (lengthPx * 0.55);
        if (geo(cBack / viewport, llBack)) {
          float ub = sampleField(fields[0], bounds[0], ranges[0], encoding[0], llBack);
          float vb = sampleField(fields[1], bounds[1], ranges[1], encoding[1], llBack);
          if (ub > -1e20 && vb > -1e20) {
            if (blend > 0.0005) {
              float nub = sampleField(fields[2], bounds[2], ranges[2], encoding[2], llBack);
              float nvb = sampleField(fields[3], bounds[3], ranges[3], encoding[3], llBack);
              if (nub > -1e20) ub = mix(ub, nub, blend);
              if (nvb > -1e20) vb = mix(vb, nvb, blend);
            }
            vec2 sb = screenWind(vec2(ub, vb) * unitScale, llBack);
            if (length(sb) > 1e-5) dBack = normalize(sb);
          }
        }
        if (geo(cFwd / viewport, llFwd)) {
          float uf = sampleField(fields[0], bounds[0], ranges[0], encoding[0], llFwd);
          float vf = sampleField(fields[1], bounds[1], ranges[1], encoding[1], llFwd);
          if (uf > -1e20 && vf > -1e20) {
            if (blend > 0.0005) {
              float nuf = sampleField(fields[2], bounds[2], ranges[2], encoding[2], llFwd);
              float nvf = sampleField(fields[3], bounds[3], ranges[3], encoding[3], llFwd);
              if (nuf > -1e20) uf = mix(uf, nuf, blend);
              if (nvf > -1e20) vf = mix(vf, nvf, blend);
            }
            vec2 sf = screenWind(vec2(uf, vf) * unitScale, llFwd);
            if (length(sf) > 1e-5) dFwd = normalize(sf);
          }
        }
        float angB = clamp(atan(dot(dBack, nrm), dot(dBack, d)), -0.85, 0.85);
        float angF = clamp(atan(dot(dFwd, nrm), dot(dFwd, d)), -0.85, 0.85);
        p0 = -vec2(cos(angB), sin(angB)) * (lengthPx * 0.45);
        p2 = vec2(cos(angF), sin(angF)) * (lengthPx * 0.55);
        padY = max(7.0, max(abs(p0.y), abs(p2.y)) + 7.0);
      }
      curvePts = vec4(p0, p2);
      vec2 lo = barbs ? vec2(-4.0, -10.0) * glyphScale - 2.0 : vec2(min(p0.x, -lengthPx * 0.45) - 4.0, -padY) - 2.0;
      vec2 hi = barbs ? vec2(25.0, 10.0) * glyphScale + 2.0 : vec2(max(p2.x, lengthPx * 0.55) + 4.0, padY) + 2.0;
      vec2 corners[4] = vec2[4](vec2(0, 0), vec2(1, 0), vec2(0, 1), vec2(1, 1));
      glyph = mix(lo, hi, corners[gl_VertexID]);
      screen = (center + d * glyph.x + vec2(-d.y, d.x) * glyph.y) / viewport;
      gl_Position = vec4(screen * vec2(2, -2) + vec2(-1, 1), 0, 1);
    }`;

  const fragment = `#version 300 es
    precision highp float;
    precision highp int;
    uniform vec2 viewport;
    uniform vec4 projection;
    uniform vec2 pan;
    uniform int mode;
    uniform float glyphScale;
    uniform bool barbs;
    uniform bool speedColor;
    uniform vec4 color;
    in vec2 glyph;
    in vec2 screen;
    flat in vec2 magnitude;
    flat in float hemisphere;
    flat in vec4 curvePts;
    out vec4 outColor;

    float segment(vec2 a, vec2 b) {
      vec2 d = b - a;
      return length(glyph - mix(a, b, clamp(dot(glyph - a, d) / max(dot(d, d), 1e-6), 0.0, 1.0)));
    }

    float cross2(vec2 a, vec2 b) { return a.x * b.y - a.y * b.x; }

    float triangle(vec2 a, vec2 b, vec2 c) {
      float s = cross2(b - a, c - a);
      bool inside = s * cross2(b - a, glyph - a) >= 0.0 &&
                    s * cross2(c - b, glyph - b) >= 0.0 &&
                    s * cross2(a - c, glyph - c) >= 0.0;
      return (inside ? -1.0 : 1.0) * min(segment(a, b), min(segment(b, c), segment(c, a)));
    }

    void main() {
      if (mode >= 1 && mode <= 3) {
        float aspect = max(0.1, viewport.x / viewport.y);
        vec2 p = vec2((screen.x * 2.0 - 1.0) * aspect, 1.0 - screen.y * 2.0) - pan;
        if (length(p) > projection.z) discard;
      }
      float distanceToGlyph;
      if (!barbs) {
        float len = magnitude.y;
        vec2 p0 = curvePts.xy;
        vec2 p2 = curvePts.zw;
        float head = max(4.0, len * 0.34);
        vec2 tipDir = length(p2) > 1e-5 ? normalize(p2) : vec2(1.0, 0.0);
        vec2 tipNrm = vec2(-tipDir.y, tipDir.x);
        vec2 shaftEnd = p2 - tipDir * (head * 0.72);
        vec2 b0 = p0;
        float shaftD = 1e9;
        for (int i = 1; i <= 4; i++) {
          float tf = float(i) * 0.25;
          float omt = 1.0 - tf;
          vec2 b1 = omt * omt * p0 + tf * tf * shaftEnd;
          shaftD = min(shaftD, segment(b0, b1));
          b0 = b1;
        }
        float headD = triangle(
          p2,
          p2 - tipDir * head + tipNrm * (head * 0.48),
          p2 - tipDir * head - tipNrm * (head * 0.48)
        );
        distanceToGlyph = min(shaftD - 0.8, headD);
      } else if (magnitude.y < 2.5) {
        distanceToGlyph = abs(length(glyph) - 3.2 * glyphScale) - 0.7;
      } else {
        float staff = 22.0 * glyphScale;
        float side = hemisphere * 8.5 * glyphScale;
        float step = 3.8 * glyphScale;
        float pos = staff;
        float rem = floor(magnitude.y / 5.0 + 0.5) * 5.0;
        distanceToGlyph = segment(vec2(0), vec2(staff, 0)) - 0.7;
        for (int i = 0; i < 4; i++) {
          if (rem < 50.0 || pos <= 4.0) break;
          distanceToGlyph = min(distanceToGlyph, triangle(vec2(pos, 0), vec2(pos - step * 0.7, side), vec2(pos - step * 1.5, 0)));
          pos -= step * 1.9;
          rem -= 50.0;
        }
        for (int i = 0; i < 6; i++) {
          if (rem < 10.0 || pos <= 2.0) break;
          distanceToGlyph = min(distanceToGlyph, segment(vec2(pos, 0), vec2(pos + 2.2 * glyphScale, side)) - 0.7);
          pos -= step;
          rem -= 10.0;
        }
        if (rem >= 5.0 && pos > 2.0) {
          if (pos == staff) pos -= step;
          distanceToGlyph = min(distanceToGlyph, segment(vec2(pos, 0), vec2(pos + 1.1 * glyphScale, side * 0.55)) - 0.7);
        }
      }
      float aa = max(fwidth(distanceToGlyph) * 0.5, 0.2);
      float alpha = 1.0 - smoothstep(-aa, aa, distanceToGlyph);
      if (alpha < 0.005) discard;
      float t = clamp(magnitude.x / 35.0, 0.0, 1.0);
      vec3 rgb = speedColor ? clamp(vec3(1.8 * t, 1.0 - abs(t - 0.5) * 1.8, 1.0 - 1.5 * t), 0.0, 1.0) : color.rgb;
      float outA = alpha * color.a;
      outColor = vec4(rgb * outA, outA);
    }`;

  const colors = {
    white: [1, 1, 1], black: [17 / 255, 24 / 255, 39 / 255],
    cyan: [34 / 255, 211 / 255, 238 / 255], yellow: [253 / 255, 224 / 255, 71 / 255],
  };

  window.createMetPlotWindGlyphs = (gl, compileShader) => {
    const program = gl.createProgram();
    const vs = compileShader(gl.VERTEX_SHADER, vertex);
    const fs = compileShader(gl.FRAGMENT_SHADER, fragment);
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      console.warn('Using Canvas wind glyphs:', gl.getProgramInfoLog(program));
      gl.deleteProgram(program);
      return null;
    }
    const names = ['fields[0]', 'bounds[0]', 'ranges[0]', 'encoding[0]', 'viewport', 'mercator', 'projection', 'pan',
      'mode', 'columns', 'spacing', 'blend', 'unitScale', 'knotScale', 'glyphScale', 'barbs', 'speedColor', 'color'];
    const loc = Object.fromEntries(names.map(name => [name, gl.getUniformLocation(program, name)]));
    const bounds = new Float32Array(16), ranges = new Float32Array(8), packed = new Int32Array(4);
    const units = new Int32Array([0, 1, 2, 3]);
    const vao = gl.createVertexArray();
    return (windLayers, width, height, camera, acquireTexture) => {
      gl.useProgram(program);
      gl.bindVertexArray(vao);
      gl.uniform1iv(loc['fields[0]'], units);
      gl.uniform2f(loc.viewport, width, height);
      gl.uniform4fv(loc.mercator, camera.mercator);
      gl.uniform4fv(loc.projection, camera.projection);
      gl.uniform2fv(loc.pan, camera.pan);
      gl.uniform1i(loc.mode, camera.mode);
      for (const layer of windLayers) {
        const spacing = Math.max(16, Number(layer.spacing || 36));
        const cols = Math.max(0, Math.ceil(width / spacing - 0.5));
        const rows = Math.max(0, Math.ceil(height / spacing - 0.5));
        if (!cols || !rows) continue;
        const frames = [...layer.windA, ...layer.windB];
        const items = frames.map((frame, i) => acquireTexture(frame, gl.TEXTURE0 + i));
        for (let i = 0; i < frames.length; i++) {
          const meta = frames[i].meta, item = items[i];
          const unit = gl.TEXTURE0 + i;
          gl.activeTexture(unit);
          gl.bindTexture(gl.TEXTURE_2D, item.tex);
          bounds.set([meta.lonMin, meta.lonMax, meta.latMin, meta.latMax], 4 * i);
          ranges.set(item.qRange, 2 * i);
          packed[i] = item.isU16;
        }
        gl.uniform4fv(loc['bounds[0]'], bounds);
        gl.uniform2fv(loc['ranges[0]'], ranges);
        gl.uniform1iv(loc['encoding[0]'], packed);
        gl.uniform1i(loc.columns, cols);
        gl.uniform1f(loc.spacing, spacing);
        gl.uniform1f(loc.blend, layer.blend);
        const scale = Number(layer.scale ?? 1);
        gl.uniform1f(loc.unitScale, scale);
        gl.uniform1f(loc.knotScale, scale === 1 && (!layer.displayUnit || layer.displayUnit === 'm/s') ? 1.94384 : 1);
        gl.uniform1f(loc.glyphScale, Math.max(0.1, Number(layer.vectorScale ?? 1)));
        gl.uniform1i(loc.barbs, layer.vectorStyle === 'barbs');
        gl.uniform1i(loc.speedColor, layer.colorMode === 'speed');
        gl.uniform4f(loc.color, ...(colors[layer.colorMode] || colors.white), Number(layer.opacity ?? 0.9));
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, cols * rows);
      }
      gl.bindVertexArray(null);
    };
  };

  const streamVertex = `#version 300 es
    precision highp float;
    precision highp int;
    precision highp sampler2D;
    uniform sampler2D fields[4];
    uniform vec4 bounds[4];
    uniform vec2 ranges[4];
    uniform int encoding[4];
    uniform vec2 viewport;
    uniform vec4 mercator;
    uniform vec4 projection;
    uniform vec2 pan;
    uniform int mode;
    uniform float blend;
    uniform float unitScale;
    uniform float u_time;
    uniform float u_speedMul;
    uniform float u_widthPx;
    uniform float u_stepPx;
    uniform bool u_arrows;
    out vec2 vScreen;
    out float vAcross;
    out float vAlpha;
    out float vSpeed;

    float hash1(float n) {
      return fract(sin(n * 127.1 + 311.7) * 43758.5453123);
    }

    vec2 hash2(float id, float cyc) {
      float a = id * 0.61803398875 + cyc * 17.31;
      float b = id * 0.32471795724 + cyc * 43.17;
      return vec2(
        fract(sin(a * 127.1 + b * 311.7) * 43758.5453123),
        fract(sin(a * 269.5 + b * 183.3) * 43758.5453123)
      );
    }

    bool geo(vec2 uv, out vec2 ll) {
      if (mode == 0) {
        ll = vec2(mix(mercator.x, mercator.y, uv.x),
          degrees(2.0 * atan(exp(mix(mercator.z, mercator.w, uv.y))) - 1.5707963268));
        return true;
      }
      float aspect = max(0.1, viewport.x / viewport.y);
      vec2 p = (vec2((uv.x * 2.0 - 1.0) * aspect, 1.0 - uv.y * 2.0) - pan) / max(0.05, projection.z);
      float rho = length(p);
      if (mode <= 3 && rho > 1.0) return false;
      if (mode == 1) {
        float lat0 = radians(projection.y);
        float cosC = sqrt(max(0.0, 1.0 - rho * rho));
        ll.x = projection.x + (rho > 1e-6 ? degrees(atan(p.x, cosC * cos(lat0) - p.y * sin(lat0))) : 0.0);
        ll.y = degrees(asin(clamp(cosC * sin(lat0) + p.y * cos(lat0), -1.0, 1.0)));
      } else if (mode == 2 || mode == 3) {
        float side = mode == 2 ? 1.0 : -1.0;
        ll = vec2(projection.x + (rho > 1e-6 ? degrees(atan(p.x, -side * p.y)) : 0.0),
          side * (90.0 - degrees(2.0 * atan(rho * projection.w))));
      } else {
        ll = projection.xy + p * 90.0;
        if (abs(ll.y) > 90.0) return false;
      }
      ll.x = mod(ll.x + 180.0, 360.0) - 180.0;
      return true;
    }

    float readCell(sampler2D field, ivec2 xy, vec2 range, int kind) {
      vec2 raw = texelFetch(field, xy, 0).rg;
      if (kind != 1) return raw.r;
      float q = dot(floor(raw * 255.0 + 0.5), vec2(1.0, 256.0));
      return q >= 65534.5 ? -9.99e30 : mix(range.x, range.y, q / 65534.0);
    }

    float sampleField(sampler2D field, vec4 area, vec2 range, int kind, vec2 ll) {
      ivec2 size = textureSize(field, 0);
      vec2 span = area.yw - area.xz;
      vec2 step = span / vec2(max(size - 1, ivec2(1)));
      if (area.w >= 90.0 - step.y * 1.25) ll.y = min(ll.y, area.w);
      if (area.z <= -90.0 + step.y * 1.25) ll.y = max(ll.y, area.z);
      if (ll.y < area.z || ll.y > area.w) return -9.99e30;
      bool wrap = span.x + step.x * 1.15 >= 359.5;
      bool periodic = wrap && span.x < 359.95;
      if (wrap) {
        ll.x = area.x + mod(ll.x - area.x, 360.0);
      } else {
        if (ll.x < area.x && ll.x + 360.0 <= area.y) ll.x += 360.0;
        else if (ll.x > area.y && ll.x - 360.0 >= area.x) ll.x -= 360.0;
        if (ll.x < area.x || ll.x > area.y) return -9.99e30;
      }
      vec2 xy = clamp(vec2(ll.x - area.x, area.w - ll.y) / max(span, vec2(1e-6)), 0.0, 1.0) * vec2(size - 1);
      if (periodic) xy.x = mod((ll.x - area.x) * float(size.x) / 360.0, float(size.x));
      ivec2 a = min(ivec2(xy), size - 1);
      ivec2 b = min(a + 1, size - 1);
      if (periodic) b.x = (a.x + 1) % size.x;
      vec4 v = vec4(readCell(field, a, range, kind), readCell(field, ivec2(b.x, a.y), range, kind),
        readCell(field, ivec2(a.x, b.y), range, kind), readCell(field, b, range, kind));
      if (any(lessThan(v, vec4(-1e20)))) return -9.99e30;
      vec2 f = fract(xy);
      return mix(mix(v.x, v.y, f.x), mix(v.z, v.w, f.x), f.y);
    }

    vec2 screenWind(vec2 wind, vec2 ll) {
      float delta = radians(ll.x - projection.x);
      if (mode == 2 || mode == 3) {
        float c = cos(delta), s = sin(delta) * (mode == 2 ? 1.0 : -1.0);
        wind = vec2(wind.x * c - wind.y * s, wind.x * s + wind.y * c);
      } else if (mode == 1) {
        float phi = radians(ll.y), phi0 = radians(projection.y);
        vec2 east = vec2(cos(delta), sin(phi0) * sin(delta));
        vec2 north = vec2(-sin(phi) * sin(delta), cos(phi0) * cos(phi) + sin(phi0) * sin(phi) * cos(delta));
        wind = wind.x * (length(east) > 1e-6 ? normalize(east) : vec2(1, 0))
             + wind.y * (length(north) > 1e-6 ? normalize(north) : vec2(0, 1));
      }
      return wind * vec2(1.0, -1.0);
    }

    bool sampleVelPx(vec2 px, out vec2 velPx, out vec2 dir, out float spd) {
      vec2 uv = px / viewport;
      if (uv.x < -0.02 || uv.x > 1.02 || uv.y < -0.02 || uv.y > 1.02) return false;
      vec2 ll;
      if (!geo(uv, ll)) return false;
      float u = sampleField(fields[0], bounds[0], ranges[0], encoding[0], ll);
      float v = sampleField(fields[1], bounds[1], ranges[1], encoding[1], ll);
      if (u < -1e20 || v < -1e20) return false;
      if (blend > 0.0005) {
        float nextU = sampleField(fields[2], bounds[2], ranges[2], encoding[2], ll);
        float nextV = sampleField(fields[3], bounds[3], ranges[3], encoding[3], ll);
        if (nextU > -1e20) u = mix(u, nextU, blend);
        if (nextV > -1e20) v = mix(v, nextV, blend);
      }
      vec2 wind = vec2(u, v) * unitScale;
      spd = length(wind);
      if (spd < 0.08) return false;
      vec2 sw = screenWind(wind, ll);
      float swLen = length(sw);
      if (swLen < 1e-5) return false;
      dir = sw / swLen;
      float stepLen = clamp(0.45 + spd * 0.085, 0.35, 3.0) * u_stepPx;
      velPx = dir * stepLen;
      return true;
    }

    void main() {
      gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
      vAlpha = 0.0;
      vAcross = 0.0;
      vSpeed = 0.0;
      vScreen = vec2(0.0);

      float id = float(gl_InstanceID);
      float rate = 0.28 * u_speedMul;
      float tCycle = u_time * rate + hash1(id);
      float cyc = floor(tCycle);
      float life = fract(tCycle);

      vec2 pos = mix(vec2(0.01), vec2(0.99), hash2(id, cyc)) * viewport;
      vec2 vel, dir;
      float spd;
      if (!sampleVelPx(pos, vel, dir, spd)) return;

      int segIdx = gl_VertexID / 2;
      float side = (gl_VertexID % 2 == 0) ? -1.0 : 1.0;
      float sFrac = float(min(segIdx, 9)) / 9.0;

      float headStep = life * 16.0;
      float tailSpan = 9.0;
      float targetStep = max(0.0, headStep - (1.0 - sFrac) * tailSpan);
      int nFull = int(floor(targetStep));
      float rem = fract(targetStep);

      bool alive = true;
      for (int i = 0; i < 16; i++) {
        if (i >= nFull) break;
        pos += vel;
        if (!sampleVelPx(pos, vel, dir, spd)) {
          alive = false;
          break;
        }
      }
      if (alive && rem > 0.001) {
        pos += vel * rem;
        vec2 vel2, dir2;
        float spd2;
        if (sampleVelPx(pos, vel2, dir2, spd2)) {
          dir = dir2;
          spd = spd2;
        } else {
          alive = false;
        }
      }

      vec2 nrm = vec2(-dir.y, dir.x);
      vec2 finalPx;
      if (u_arrows && segIdx >= 10) {
        float headLen = max(5.5, u_widthPx * 5.2);
        float headHalfW = max(3.2, u_widthPx * 2.75);
        if (segIdx == 10) {
          finalPx = pos + nrm * (side * headHalfW);
        } else {
          finalPx = pos + dir * headLen;
        }
        vAcross = side * 0.45;
      } else {
        float wFactor = mix(0.28, 1.0, sFrac);
        finalPx = pos + nrm * (side * u_widthPx * wFactor);
        vAcross = side;
      }
      vScreen = finalPx / viewport;
      gl_Position = vec4(vScreen * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0);
      vSpeed = spd;
      float lifeFade = smoothstep(0.0, 0.14, life) * smoothstep(1.0, 0.80, life);
      float tailFade = (u_arrows && segIdx >= 10) ? 1.0 : pow(sFrac, 1.35);
      vAlpha = (alive && headStep > 0.15) ? (lifeFade * tailFade) : 0.0;
    }`;

  const streamFragment = `#version 300 es
    precision highp float;
    precision highp int;
    uniform vec2 viewport;
    uniform vec4 projection;
    uniform vec2 pan;
    uniform int mode;
    uniform bool speedColor;
    uniform vec4 color;
    in vec2 vScreen;
    in float vAcross;
    in float vAlpha;
    in float vSpeed;
    out vec4 outColor;

    void main() {
      if (vAlpha < 0.004) discard;
      if (mode >= 1 && mode <= 3) {
        float aspect = max(0.1, viewport.x / viewport.y);
        vec2 p = vec2((vScreen.x * 2.0 - 1.0) * aspect, 1.0 - vScreen.y * 2.0) - pan;
        if (length(p) > projection.z) discard;
      }
      float edgeAA = 1.0 - smoothstep(0.55, 1.0, abs(vAcross));
      float a = vAlpha * edgeAA * color.a;
      if (a < 0.004) discard;
      float t = clamp(vSpeed / 35.0, 0.0, 1.0);
      vec3 rgb = speedColor ? clamp(vec3(1.8 * t, 1.0 - abs(t - 0.5) * 1.8, 1.0 - 1.5 * t), 0.0, 1.0) : color.rgb;
      outColor = vec4(rgb * a, a);
    }`;

  window.createMetPlotWindStreamlines = (gl, compileShader) => {
    const program = gl.createProgram();
    const vs = compileShader(gl.VERTEX_SHADER, streamVertex);
    const fs = compileShader(gl.FRAGMENT_SHADER, streamFragment);
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      console.warn('Using Canvas streamlines:', gl.getProgramInfoLog(program));
      gl.deleteProgram(program);
      return null;
    }
    const names = [
      'fields[0]', 'bounds[0]', 'ranges[0]', 'encoding[0]', 'viewport', 'mercator', 'projection', 'pan',
      'mode', 'blend', 'unitScale', 'u_time', 'u_speedMul', 'u_widthPx', 'u_stepPx', 'u_arrows',
      'speedColor', 'color',
    ];
    const loc = Object.fromEntries(names.map(name => [name, gl.getUniformLocation(program, name)]));
    const bounds = new Float32Array(16), ranges = new Float32Array(8), packed = new Int32Array(4);
    const units = new Int32Array([0, 1, 2, 3]);
    const vao = gl.createVertexArray();
    return (streamLayers, width, height, camera, acquireTexture, timeSec) => {
      gl.useProgram(program);
      gl.bindVertexArray(vao);
      gl.uniform1iv(loc['fields[0]'], units);
      gl.uniform2f(loc.viewport, width, height);
      gl.uniform4fv(loc.mercator, camera.mercator);
      gl.uniform4fv(loc.projection, camera.projection);
      gl.uniform2fv(loc.pan, camera.pan);
      gl.uniform1i(loc.mode, camera.mode);
      gl.uniform1f(loc.u_time, Number(timeSec || 0));
      for (const layer of streamLayers) {
        const spacing = Math.max(16, Number(layer.spacing || 36));
        const area = width * height;
        const count = Math.max(300, Math.min(4000, Math.round((area / (spacing * spacing)) * 1.35)));
        const frames = [...layer.windA, ...layer.windB];
        const items = frames.map((frame, i) => acquireTexture(frame, gl.TEXTURE0 + i));
        for (let i = 0; i < frames.length; i++) {
          const meta = frames[i].meta, item = items[i];
          gl.activeTexture(gl.TEXTURE0 + i);
          gl.bindTexture(gl.TEXTURE_2D, item.tex);
          bounds.set([meta.lonMin, meta.lonMax, meta.latMin, meta.latMax], 4 * i);
          ranges.set(item.qRange, 2 * i);
          packed[i] = item.isU16;
        }
        gl.uniform4fv(loc['bounds[0]'], bounds);
        gl.uniform2fv(loc['ranges[0]'], ranges);
        gl.uniform1iv(loc['encoding[0]'], packed);
        gl.uniform1f(loc.blend, layer.blend || 0);
        gl.uniform1f(loc.unitScale, Number(layer.scale ?? 1));
        gl.uniform1f(loc.u_speedMul, Math.max(0.15, Number(layer.streamSpeed ?? 1.0)));
        const vScale = Math.max(0.35, Number(layer.vectorScale ?? 1.0));
        gl.uniform1f(loc.u_widthPx, 1.35 * vScale);
        gl.uniform1f(loc.u_stepPx, Math.max(3.5, Math.min(9.0, Math.hypot(width, height) / 240.0)));
        gl.uniform1i(loc.u_arrows, layer.streamArrows ? 1 : 0);
        gl.uniform1i(loc.speedColor, layer.colorMode === 'speed' ? 1 : 0);
        gl.uniform4f(loc.color, ...(colors[layer.colorMode] || colors.white), Number(layer.opacity ?? 0.9));
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 24, count);
      }
      gl.bindVertexArray(null);
    };
  };
})();
