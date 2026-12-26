"""Offline WebGL regression probe. Run with Python, Playwright Chromium and a local
maplibre-gl 4.7.1 JS file: python tests/plotter_benchmark.py maplibre.js output_dir
Optionally pass a previous output directory to check decoded pixels.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image
from playwright.sync_api import Route, sync_playwright

TEMPLATES = Path(__file__).resolve().parents[1] / "GUI" / "templates"


def serve(route: Route, maplibre: Path, out: Path) -> None:
    """Keep the test deterministic, including map tiles and weather fields."""
    url = urlsplit(route.request.url)
    name = Path(url.path).name
    if url.path == "/plot_canvas":
        route.fulfill(path=TEMPLATES / "PlotMAP.html", content_type="text/html")
    elif name == "maplibre-gl.js":
        route.fulfill(path=maplibre, content_type="application/javascript")
    elif name in {"figure_builder.js", "wind_glyphs.js", "figure_builder.css"}:
        route.fulfill(path=TEMPLATES / name)
    elif url.path.startswith("/static/plotmap/"):
        route.fulfill(path=TEMPLATES / "plotmap" / name)
    elif url.path == "/api/plot/grid":
        args = parse_qs(url.query)
        t = int(args["time_idx"][0])
        key = args["var_key"][0]
        y, x = np.mgrid[90:-91:-1, -180:180]
        values = 10 * np.sin(np.deg2rad(x * 4 + t * 20)) + 6 * np.cos(np.deg2rad(y * 5))
        if key == "v":
            values = values[::-1, ::-1]
        if key == "masked":
            values[60:67, 200:208] = -9.99e30
        meta = dict(width=360, height=181, origWidth=360, origHeight=181, dtype="float32",
                    latMin=-90, latMax=90, lonMin=-180, lonMax=179, varName=key, units="m/s",
                    frameMin=-16, frameMax=16, timeIdx=t, timeLabel=f"2026-01-01 {t:02}:00 UTC")
        route.fulfill(body=values.astype("<f4").tobytes(), headers={"X-Grid-Meta": json.dumps(meta)})
    elif url.path == "/api/plot/playback-memory":
        route.fulfill(json={"rss": 0, "pressure": 0})
    elif url.path == "/api/plot/export/frame":
        index = int(parse_qs(url.query)["idx"][0])
        (out / f"video-{index}.jpg").write_bytes(route.request.post_data_buffer)
        route.fulfill(json={"ok": True})
    else:
        route.fulfill(status=204)


def compare_pixels(pixels: np.ndarray, reference: Path, projection: str, canvas: str) -> None:
    """SwiftShader's wind glyphs on the antialiased rim vary across identical runs."""
    baseline = np.asarray(Image.open(reference))
    if canvas != "gl" or projection == "mercator":
        np.testing.assert_array_equal(pixels, baseline)
        return
    y, x = np.indices(pixels.shape[:2])
    radius = 164 if projection == "orthographic" else 168
    rim = abs(np.hypot(x + 0.5 - 320, y + 0.5 - 200) - radius) <= 2
    changed = np.any(pixels != baseline, axis=2)
    print(reference.name, "changed rim pixels:", (changed & rim).sum())
    assert not (changed & ~rim).any() and changed.sum() <= 64


def run(maplibre: Path, out: Path, reference: Path | None = None) -> None:
    out.mkdir(exist_ok=True, parents=True)
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 640, "height": 400})
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.route("**/*", lambda route: serve(route, maplibre, out))
        page.goto("http://localhost/plot_canvas")
        assert not errors, errors
        page.evaluate("""async () => {
          window.mp = MetPlotGL;
          window.scalar = {id:'s', type:'scalar', varKey:'u', visible:true, numTimes:12,
            opacity:1, mode:0, vmin:-16, vmax:16, contourLevels:14, lineWidth:1.3,
            cmapStops:[[0,10,20,255],[0.5,32,255,20],[1,255,0,22]]};
          window.wind = {id:'w',type:'wind',visible:true,uVarKey:'u',vVarKey:'v',numTimes:12,
            vectorStyle:'arrows',opacity:0.9,spacing:36,vectorScale:1,colorMode:'white'};
          window.paint = () => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
          await mp.syncLayers([scalar,wind],'s',12);
          await mp.loadTime(2.5);
          await paint();
        }""")
        for projection, mode in [("mercator", 4), ("orthographic", 1), ("polar_north", 0), ("polar_south", 0)]:
            page.evaluate("""async ([projection,mode]) => {
              mp.setProjection({mode:projection,reset:true});
              mp.updateLayerStyle('s',{mode,showContourLabels:mode===4,reliefEnabled:mode===1});
              await paint();
            }""", [projection, mode])
            for canvas in ("gl", "overlay"):
                png = page.evaluate("id => document.getElementById(id+'-canvas').toDataURL()", canvas)
                filename = f"{projection}-{canvas}.png"
                (out / filename).write_bytes(base64.b64decode(png.split(",")[1]))
                pixels = np.asarray(Image.open(out / filename))
                if canvas == "gl":
                    assert pixels.std() > 5
                if reference:
                    compare_pixels(pixels, reference / filename, projection, canvas)
        export = page.evaluate("""async () => {
          mp.setProjection({mode:'mercator',reset:true});
          await mp.syncLayers([{...scalar,varKey:'masked'}],'s',12);
          await mp.loadTime(3.75,false,true);
          const blob = await mp.compositeFrameToBlob(true);
          return new Promise(done => {
            const reader = new FileReader();
            reader.onload = () => done(reader.result);
            reader.readAsDataURL(blob);
          });
        }""")
        (out / "export.png").write_bytes(base64.b64decode(export.split(",")[1]))
        if reference:
            np.testing.assert_array_equal(np.asarray(Image.open(out / "export.png")),
                                          np.asarray(Image.open(reference / "export.png")))
        assert page.evaluate("""() => mp.runExport({startIdx:1,endIdx:3,subframes:2,
            includeHud:true,sessionId:'probe',exportWidth:800,exportHeight:500})""") == 5
        for i in range(5):
            name = f"video-{i}.jpg"
            pixels = np.asarray(Image.open(out / name))
            assert pixels.shape[:2] == (500, 800)
            if reference:
                np.testing.assert_array_equal(pixels, np.asarray(Image.open(reference / name)))
        result = page.evaluate("""async () => {
          mp.setProjection({mode:'mercator',reset:true});
          await mp.syncLayers([scalar],'s',12);
          for(let i=0;i<12;i++) await mp.loadTime(i);
          await paint();
          const gl = document.getElementById('gl-canvas').getContext('webgl2');
          const counts = {drawArrays:0, texImage2D:0, uniform1f:0};
          for(const k of Object.keys(counts)) {
            const original = gl[k].bind(gl);
            gl[k] = (...args) => { counts[k]++; return original(...args); };
          }
          const start = performance.now();
          for(let i=1;i<=30;i++) mp.updateLayerStyle('s',{...scalar,opacity:i/30});
          const styleMs = performance.now()-start;
          await paint();
          const styles = {...counts,styleMs};
          const raf = window.requestAnimationFrame;
          let tick;
          window.requestAnimationFrame = fn => { tick = fn; return 987654; };
          const epoch = performance.now();
          const draws = counts.drawArrays;
          mp.setPlayback({playing:true,stepsPerSec:2,smooth:true});
          for(let i=1;i<=60;i++) tick(epoch+i*1000/60);
          const cadence = counts.drawArrays - draws;
          const uniforms = counts.uniform1f - styles.uniform1f;
          const time = mp.getPlaybackStats().time;
          const interpolated = gl.canvas.toDataURL();
          window.requestAnimationFrame = raf;
          mp.setPlayback({playing:false,restoreQuality:false});
          await mp.loadTime(time);
          if (gl.canvas.toDataURL()!==interpolated) throw Error('Interpolated frame differs from seek');
          await Promise.all(Array.from({length:90},(_,i)=>mp.loadTime(i%11+0.25)));
          if (mp.getPlaybackStats().time!==1.25) throw Error('Stale frame');
          mp.setPlayback({playing:true,stepsPerSec:4,smooth:true});
          await new Promise(resolve=>setTimeout(resolve,2200));
          const playback = mp.getPlaybackStats();
          if (!(playback.time>1.25)) throw Error('Playback stalled');
          mp.setPlayback({playing:false});
          await paint();
          if(gl.getError()) throw Error('GL error');
          return {styles,playback,cadence,uniforms};
        }""")
        print(result)
        if reference:
            assert result["styles"]["drawArrays"] == 1 and result["styles"]["texImage2D"] == 0
            assert result["cadence"] == 45
            page.evaluate("""async () => {
              const requests = [mp.syncLayers([scalar,wind],'s',12,false,1,0.5)];
              for(let i=0;i<36;i++) requests.push(mp.scrubTime(i%11+0.5));
              await Promise.all(requests);
              if(mp.getPlaybackStats().time!==2.5) throw Error('Stale queued seek');
              const image = document.getElementById('gl-canvas').toDataURL();
              await mp.syncLayers([scalar,wind],'s',12,false,2,2.5);
              if(image!==document.getElementById('gl-canvas').toDataURL()) throw Error('Wrong frame after seek');
              const panels = [1,2,3,4].map(timeIdx => ({timeIdx}));
              if(await mp.renderPanelGrid(panels,{cols:2})!==4) throw Error('Missing panel');
              mp.closePanelGrid();
              await paint();
              if(document.querySelector('.pg-card')) throw Error('Retained panels');
              await mp.syncLayers([scalar],'s',12,false,2,2);
              for (let i=2; i<=4; i++) await mp.loadTime(i);
              const raf = window.requestAnimationFrame;
              let tick;
              window.requestAnimationFrame = fn => { tick = fn; return 987654; };
              const bounds = {trimStart:2,trimEnd:4,playing:true,stepsPerSec:4,smooth:true};
              try {
                mp.setPlayback({...bounds,loopMode:'once'});
                const start = performance.now();
                for(let i=1;i<=50 && mp.getPlaybackStats().playing;i++) tick(start+i*1000/60);
                const end = mp.getPlaybackStats();
                if(end.playing || end.time!==4) throw Error('Play once missed last step');
                await mp.loadTime(2);
                mp.setPlayback({...bounds,loopMode:'pingpong'});
                const restart = performance.now();
                const times = [];
                for(let i=1;i<=50;i++){
                  tick(restart+i*1000/60);
                  times.push(mp.getPlaybackStats().time);
                }
                if(Math.max(...times)!==4 || Math.min(...times)<2 || times.at(-1)>=4)
                  throw Error('Ping-pong failed to reverse within trim bounds');
              } finally {
                window.requestAnimationFrame = raf;
                mp.setPlayback({playing:false,restoreQuality:false});
              }
              await mp.loadTime(3.25);
              const gl = document.getElementById('gl-canvas');
              const original = gl.toDataURL();
              mp.beginFrameExport(1);
              try {
                await mp.loadTime(3,false,true);
                await mp.scrubTime(1);
                if(mp.getPlaybackStats().time!==3) throw Error('Export interrupted by seek');
              } finally {
                mp.finishFrameExport();
              }
              await mp.loadTime(3.25);
              if(gl.toDataURL()!==original) throw Error('Export changed interpolation');
              await mp.syncLayers([scalar],'s',12,false,2,3.25,false);
              const stepped = gl.toDataURL();
              await mp.loadTime(3);
              if(stepped===original || stepped!==gl.toDataURL()) throw Error('View ignored stepped playback');
            }""")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
