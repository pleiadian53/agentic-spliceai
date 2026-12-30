"""Capture the Lab screenshots used in docs/bio_lab/.

Drives a headless Chrome through the DevTools protocol, so a page can be put
into a state (a meta model selected, a variant scored) before it is captured.
The Lab must be running on port 8005, and the showcase genes prepared.

Usage:
    python scripts/docs/capture_lab_screenshots.py docs/images/bio_lab [name ...]
"""
import asyncio, base64, json, subprocess, sys, tempfile, time, urllib.request
import websockets

OUT = sys.argv[1]; BASE = "http://127.0.0.1:8005"; PORT = 9333
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SET = "(id,v)=>{const e=document.getElementById(id); e.value=v; e.dispatchEvent(new Event('input',{bubbles:true})); e.dispatchEvent(new Event('change',{bubbles:true}));}"
SHOTS = [
    ("gene-browser", "/", 760, 3, None, 0),
    ("gene-browser-search", "/", 560, 3, f"({SET})('search-input','TDP-43')", 4),
    ("genome-view-base", "/genome/TARDBP", 1250, 9, None, 0),
    ("genome-view-tp53", "/genome/TP53", 1250, 9, None, 0),  # used by the quick start
    ("genome-view-overlay", "/genome/TARDBP", 1330, 9,
     f"({SET})('meta-select','m2s.concat_fusion.cleanannot'); ({SET})('threshold-range','0.9');", 12),
    ("novel-sites", "/novel/DHX29", 1010, 8, None, 0),
    ("metrics-m1s", "/metrics", 1250, 5, None, 0),
    ("metrics-m2s", "/metrics", 1250, 5, "selectMetaRun('m2s.concat_fusion.cleanannot__m2a')", 4),
    ("variant-effect", "/variant", 1330, 3,
     f"({SET})('chrom','chr1'); ({SET})('pos','50970498'); ({SET})('ref','G'); ({SET})('alt','T'); ({SET})('gene','CDKN2C');"
     f"({SET})('strand','+'); ({SET})('meta-select','m2s.concat_fusion.cleanannot'); scoreVariant();", 12),
]
only = set(sys.argv[2:])

async def main():
    proc = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={PORT}", "--remote-allow-origins=*",
                             "--hide-scrollbars", "--window-size=1280,1000", f"--user-data-dir={tempfile.mkdtemp(prefix='lab-shots-')}", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(40):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json")); break
            except Exception:
                time.sleep(0.25)
        ws_url = [t for t in tabs if t["type"] == "page"][0]["webSocketDebuggerUrl"]
        async with websockets.connect(ws_url, max_size=None) as ws:
            n = 0
            async def send(method, **params):
                nonlocal n; n += 1; mid = n
                await ws.send(json.dumps({"id": mid, "method": method, "params": params}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == mid:
                        return msg.get("result", msg)
            await send("Page.enable")
            for name, path, h, wait, js, wait2 in SHOTS:
                if only and name not in only: continue
                await send("Emulation.setDeviceMetricsOverride", width=1280, height=h, deviceScaleFactor=1, mobile=False)
                await send("Page.navigate", url=BASE + path); await asyncio.sleep(wait)
                if js:
                    r = await send("Runtime.evaluate", expression=js)
                    if "exceptionDetails" in r: print(name, "JS error:", json.dumps(r["exceptionDetails"])[:300])
                    await asyncio.sleep(wait2)
                r = await send("Page.captureScreenshot", format="png")
                open(f"{OUT}/{name}.png", "wb").write(base64.b64decode(r["data"])); print("wrote", name)
    finally:
        proc.terminate()

asyncio.run(main())
