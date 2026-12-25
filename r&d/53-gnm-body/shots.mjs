// Browser check without any package: drives headless Chrome over its own protocol.
//   node shots.mjs <url> <out dir> <steps.json>     steps: [{size:[w,h,mobile], js:"...", wait:"js that turns true", shot:"name.png"}]
import {spawn} from "node:child_process";
import {readFileSync, writeFileSync, mkdirSync} from "node:fs";
import {resolve} from "node:path";
const [url, out, stepsFile, ...flags] = process.argv.slice(2);
const chrome = process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
mkdirSync(out, {recursive: true});
const gl = flags.includes("--nogl") ? ["--disable-gpu", "--disable-3d-apis"] : ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"];
const p = spawn(chrome, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${resolve(out, "profile")}`, "--no-first-run", "--hide-scrollbars", ...gl, "about:blank"]);
const ws = await new Promise((ok, no) => { let s = ""; p.stderr.on("data", d => { s += d; const m = s.match(/ws:\/\/\S+/); if (m) ok(m[0]) }); setTimeout(() => no(Error(s)), 20000) });
const port = new URL(ws).port, page = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === "page");
const s = new WebSocket(page.webSocketDebuggerUrl); await new Promise(r => s.onopen = r);
let id = 0; const open = new Map(), problems = [];
s.onmessage = e => { const m = JSON.parse(e.data); if (m.id) { open.get(m.id)(m); open.delete(m.id) }
  else if (m.method === "Runtime.exceptionThrown") problems.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
  else if (m.method === "Log.entryAdded" && m.params.entry.level === "error") problems.push(m.params.entry.text + " " + (m.params.entry.url || "")) };
const cdp = (method, params = {}) => new Promise(r => { open.set(++id, r); s.send(JSON.stringify({id, method, params})) });
const js = async x => { const r = (await cdp("Runtime.evaluate", {expression: x, returnByValue: true, awaitPromise: true})).result; if (r.exceptionDetails) problems.push(x + ": " + r.exceptionDetails.exception?.description); return r.result?.value };
for (const d of ["Page", "Runtime", "Log"]) await cdp(d + ".enable");
let first = true;
try {
  for (const st of JSON.parse(readFileSync(stepsFile, "utf8"))) {
    if (st.size) await cdp("Emulation.setDeviceMetricsOverride", {width: st.size[0], height: st.size[1], deviceScaleFactor: 1, mobile: !!st.size[2]});
    if (first || st.url) { await cdp("Page.navigate", {url: st.url || url}); await new Promise(r => setTimeout(r, 700)); first = false }
    if (st.drag) { const [x, y, X, Y] = st.drag, b = {button: "left", clickCount: 1};
      await cdp("Input.dispatchMouseEvent", {type: "mousePressed", x, y, ...b}); await cdp("Input.dispatchMouseEvent", {type: "mouseMoved", x: X, y: Y, buttons: 1, ...b}); await cdp("Input.dispatchMouseEvent", {type: "mouseReleased", x: X, y: Y, ...b}) }
    if (st.wheel) await cdp("Input.dispatchMouseEvent", {type: "mouseWheel", x: st.wheel[0], y: st.wheel[1], deltaX: 0, deltaY: st.wheel[2]});
    if (st.js) { const v = await js(st.js); if (st.print) console.log(st.print, JSON.stringify(v)) }
    if (st.wait) { const t = Date.now(); while (!(await js(st.wait))) { if (Date.now() - t > 60000) { problems.push("waited too long: " + st.wait); break } await new Promise(r => setTimeout(r, 100)) } }
    if (st.shot) { const r = await cdp("Page.captureScreenshot", {format: "png", captureBeyondViewport: !!st.full, ...(st.full ? {clip: {x: 0, y: 0, width: st.size[0], height: await js("document.documentElement.scrollHeight"), scale: 1}} : {})}); writeFileSync(resolve(out, st.shot), Buffer.from(r.result.data, "base64")) }
  }
} finally { console.log("problems:", problems.length, problems.slice(0, 8)); await cdp("Browser.close"); p.kill() }
process.exit(problems.length ? 1 : 0);
