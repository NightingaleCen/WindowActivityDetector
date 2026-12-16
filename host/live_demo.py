"""Live demo page: shows board A's live classification and the probability of every class.

The board runs window_fl with `infer all`, which prints one line per 1 s window every 0.25 s:
    t=12.25s  raw open  |  background 0.10  open 0.80  close 0.05  knock 0.05
This script reads those lines from the serial port and streams them to a web page.
The decision shown is the same majority vote over the last 3 windows that drives the LED.

Usage (from the repository root, board A plugged in, no other program using the port):
    uv run python -m host.live_demo                     # auto-detects the board
    uv run python -m host.live_demo --port /dev/ttyACM0
Then open http://127.0.0.1:8765 (it opens by itself).
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import queue
import re
import threading
import time
import webbrowser
from collections import deque

import serial
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

CLASSES = ("background", "open", "close", "knock")
LINE_RE = re.compile(r"^t=([\d.]+)s\s+raw\s+(\w+)\s+\|\s+(.*)$")
PROB_RE = re.compile(r"(background|open|close|knock)\s+([\d.]+)")


class Board:
    """Reads the board in a background thread and forwards every line to the open pages."""

    def __init__(self, port: str, baud: int) -> None:
        self.port = port
        self.ser = serial.Serial(port, baud, timeout=0.2)
        self.lock = threading.Lock()
        self.listeners: list[queue.Queue] = []
        self.hist: deque[str] = deque(maxlen=3)
        self.vote = "background"
        threading.Thread(target=self._read, daemon=True).start()

    def send(self, cmd: str) -> None:
        with self.lock:
            self.ser.write((cmd.strip() + "\n").encode())  # the sketch echoes "> cmd" itself
        if cmd.strip().startswith("infer"):
            self.hist.clear()
            self.vote = "background"

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=500)
        self.listeners.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        if q in self.listeners:
            self.listeners.remove(q)

    def _emit(self, ev: dict) -> None:
        for q in list(self.listeners):
            try:
                q.put_nowait(ev)
            except queue.Full:
                pass

    def _vote(self, raw: str) -> str:
        """Same rule as the sketch: whatever shows up in 2 of the last 3 windows wins."""
        self.hist.append(raw)
        if len(self.hist) < 3:
            self.vote = raw
        else:
            for c in self.hist:
                if list(self.hist).count(c) >= 2:
                    self.vote = c
                    break
        return self.vote

    def _read(self) -> None:
        buf = b""
        while True:
            try:
                buf += self.ser.read(256)
            except serial.SerialException as e:
                self._emit({"type": "log", "text": f"[serial error: {e}]"})
                time.sleep(1)
                continue
            while b"\n" in buf:
                raw_line, buf = buf.split(b"\n", 1)
                line = raw_line.decode(errors="replace").strip()
                if not line:
                    continue
                m = LINE_RE.match(line)
                if m:
                    probs = {k: float(v) for k, v in PROB_RE.findall(m.group(3))}
                    raw = m.group(2)
                    self._emit({
                        "type": "window",
                        "t": float(m.group(1)),
                        "raw": raw,
                        "vote": self._vote(raw),
                        "probs": [probs.get(c, 0.0) for c in CLASSES],
                    })
                else:
                    self._emit({"type": "log", "text": line})


class Cmd(BaseModel):
    cmd: str


def find_port() -> str:
    ports = sorted(glob.glob("/dev/serial/by-id/*Arduino_Nano_33_BLE*")) or sorted(glob.glob("/dev/ttyACM*"))
    if not ports:
        raise SystemExit("No board found. Plug in board A or pass --port.")
    return ports[0]


def make_app(board: Board) -> FastAPI:
    app = FastAPI()

    @app.get("/")
    def page() -> HTMLResponse:
        return HTMLResponse(PAGE)

    @app.post("/cmd")
    def cmd(c: Cmd) -> dict:
        board.send(c.cmd)
        return {"ok": True}

    @app.get("/events")
    async def events() -> StreamingResponse:
        q = board.subscribe()

        async def gen():
            try:
                yield f"data: {json.dumps({'type': 'hello', 'port': board.port})}\n\n"
                while True:
                    try:
                        ev = q.get_nowait()
                    except queue.Empty:
                        await asyncio.sleep(0.03)
                        continue
                    yield f"data: {json.dumps(ev)}\n\n"
            finally:
                board.unsubscribe(q)

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Window Activity Detector — live</title>
<style>
  :root {
    --bg: #f6f7f9; --card: #ffffff; --ink: #14171c; --muted: #6b7280; --line: #e5e7eb;
    --background: #8b95a5; --open: #10b981; --close: #3b82f6; --knock: #ef4444;
  }
  @media (prefers-color-scheme: dark) {
    :root { --bg: #0f1115; --card: #181b21; --ink: #eef0f3; --muted: #9aa3b2; --line: #2a2f38; --background: #6b7686; }
  }
  * { box-sizing: border-box; }
  body { margin: 0; font: 16px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--bg); color: var(--ink); }
  header { display: flex; align-items: baseline; gap: 16px; padding: 18px 28px 6px; }
  h1 { font-size: 20px; margin: 0; font-weight: 650; letter-spacing: -0.01em; }
  #conn { color: var(--muted); font-size: 14px; }
  #conn.on::before { content: "● "; color: var(--open); }
  main { display: grid; grid-template-columns: 1.1fr 1fr; gap: 18px; padding: 12px 28px 28px; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 20px 22px; }
  .label { color: var(--muted); font-size: 13px; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 8px; }
  #decision { display: flex; align-items: center; gap: 22px; min-height: 150px; }
  #led { width: 96px; height: 96px; border-radius: 50%; background: var(--line); flex: none; transition: background .15s, box-shadow .15s; }
  #word { font-size: 72px; font-weight: 700; letter-spacing: -0.03em; line-height: 1; }
  #sub { color: var(--muted); font-size: 15px; margin-top: 8px; font-variant-numeric: tabular-nums; }
  .bar { display: grid; grid-template-columns: 120px 1fr 64px; align-items: center; gap: 12px; margin: 12px 0; }
  .bar .name { font-size: 18px; font-weight: 600; }
  .bar .track { height: 30px; background: var(--bg); border-radius: 8px; overflow: hidden; border: 1px solid var(--line); }
  .bar .fill { height: 100%; width: 0; border-radius: 7px; transition: width .18s ease-out; }
  .bar .val { text-align: right; font-size: 20px; font-weight: 600; font-variant-numeric: tabular-nums; }
  .bar { opacity: 0.55; transition: opacity .15s; }
  .bar.top { opacity: 1; }
  #chartcard { grid-column: 1 / -1; }
  canvas { width: 100%; height: 220px; display: block; }
  .legend { display: flex; gap: 18px; font-size: 14px; color: var(--muted); margin-top: 8px; }
  .legend i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  button { font: inherit; font-size: 15px; padding: 8px 14px; border-radius: 9px; border: 1px solid var(--line); background: var(--card); color: var(--ink); cursor: pointer; }
  button:hover { border-color: var(--muted); }
  button.primary { background: var(--ink); color: var(--card); border-color: var(--ink); }
  .sep { width: 1px; height: 28px; background: var(--line); margin: 0 4px; }
  input { font: inherit; font-size: 15px; padding: 8px 10px; border-radius: 9px; border: 1px solid var(--line); background: var(--bg); color: var(--ink); width: 160px; }
  #events { max-height: 210px; overflow-y: auto; font-size: 15px; font-variant-numeric: tabular-nums; }
  #events div { padding: 4px 0; border-bottom: 1px solid var(--line); }
  #log { max-height: 210px; overflow-y: auto; font: 12px/1.45 ui-monospace, Menlo, monospace; color: var(--muted); white-space: pre-wrap; }
  .chip { display: inline-block; padding: 1px 9px; border-radius: 999px; color: #fff; font-weight: 600; font-size: 13px; margin-left: 8px; }
</style></head>
<body>
<header><h1>Window Activity Detector — live classification</h1><span id="conn">connecting…</span></header>
<main>
  <section class="card">
    <div class="label">Decision (majority vote of the last 3 windows)</div>
    <div id="decision"><div id="led"></div><div><div id="word">—</div><div id="sub">Press “Start”</div></div></div>
  </section>
  <section class="card">
    <div class="label">Class probabilities (current window)</div>
    <div id="bars"></div>
  </section>
  <section class="card" id="chartcard">
    <div class="label">Probabilities over the last 20 s</div>
    <canvas id="chart"></canvas>
    <div class="legend" id="legend"></div>
  </section>
  <section class="card">
    <div class="label">Controls</div>
    <div class="controls">
      <button class="primary" onclick="send('infer all')">Start</button>
      <button onclick="send('stop')">Stop</button>
      <span class="sep"></span>
      <span style="color:var(--muted);font-size:14px">Learn:</span>
      <button onclick="send('learn open')">open</button>
      <button onclick="send('learn close')">close</button>
      <button onclick="send('learn knock')">knock</button>
      <button onclick="send('learn background')">background</button>
    </div>
    <div class="controls" style="margin-top:10px">
      <input id="cmd" placeholder="other command…" onkeydown="if(event.key==='Enter'){send(this.value);this.value=''}">
      <button onclick="send('status')">status</button>
    </div>
    <div class="label" style="margin-top:18px">Detected events</div>
    <div id="events"></div>
  </section>
  <section class="card">
    <div class="label">Board output</div>
    <div id="log"></div>
  </section>
</main>
<script>
const CLASSES = ["background", "open", "close", "knock"];
const css = n => getComputedStyle(document.documentElement).getPropertyValue("--" + n).trim();
const color = c => css(c);
const bars = document.getElementById("bars");
CLASSES.forEach(c => {
  bars.insertAdjacentHTML("beforeend",
    `<div class="bar" id="bar-${c}"><span class="name">${c}</span><div class="track"><div class="fill" style="background:${color(c)}"></div></div><span class="val">0.00</span></div>`);
  document.getElementById("legend").insertAdjacentHTML("beforeend", `<span><i style="background:${color(c)}"></i>${c}</span>`);
});

const history = [];  // {t, probs}
let lastVote = null;

function send(cmd) {
  if (!cmd.trim()) return;
  fetch("/cmd", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({cmd})});
  if (cmd.startsWith("infer")) { history.length = 0; lastVote = null; }
}

function log(text) {
  const el = document.getElementById("log");
  el.textContent += text + "\n";
  if (el.textContent.length > 20000) el.textContent = el.textContent.slice(-15000);
  el.scrollTop = el.scrollHeight;
}

function showWindow(ev) {
  const top = ev.probs.indexOf(Math.max(...ev.probs));
  CLASSES.forEach((c, i) => {
    const b = document.getElementById("bar-" + c);
    b.querySelector(".fill").style.width = (ev.probs[i] * 100).toFixed(1) + "%";
    b.querySelector(".val").textContent = ev.probs[i].toFixed(2);
    b.classList.toggle("top", i === top);
  });
  const v = ev.vote, col = color(v);
  document.getElementById("word").textContent = v;
  document.getElementById("word").style.color = v === "background" ? "var(--muted)" : col;
  const led = document.getElementById("led");
  led.style.background = v === "background" ? "var(--line)" : col;
  led.style.boxShadow = v === "background" ? "none" : `0 0 36px ${col}`;
  document.getElementById("sub").textContent =
    `t = ${ev.t.toFixed(2)} s · current window: ${ev.raw} (${ev.probs[CLASSES.indexOf(ev.raw)].toFixed(2)})`;
  if (v !== lastVote) {
    if (v !== "background" && lastVote !== null) {
      document.getElementById("events").insertAdjacentHTML("afterbegin",
        `<div>t = ${ev.t.toFixed(2)} s<span class="chip" style="background:${col}">${v}</span></div>`);
    }
    lastVote = v;
  }
  history.push({t: ev.t, probs: ev.probs});
  while (history.length && history[history.length - 1].t - history[0].t > 20) history.shift();
  draw();
}

function draw() {
  const cv = document.getElementById("chart"), dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth, H = cv.clientHeight;
  cv.width = W * dpr; cv.height = H * dpr;
  const g = cv.getContext("2d"); g.scale(dpr, dpr);
  const L = 36, R = 8, T = 8, B = 22;
  g.font = "12px system-ui"; g.fillStyle = css("muted"); g.strokeStyle = css("line"); g.lineWidth = 1;
  [0, 0.5, 1].forEach(y => {
    const py = T + (1 - y) * (H - T - B);
    g.beginPath(); g.moveTo(L, py); g.lineTo(W - R, py); g.stroke();
    g.fillText(y.toFixed(1), 6, py + 4);
  });
  if (!history.length) return;
  const t1 = history[history.length - 1].t, t0 = t1 - 20;
  const x = t => L + (t - t0) / 20 * (W - L - R);
  for (let s = Math.ceil(t0 / 5) * 5; s <= t1; s += 5) if (s >= 0) g.fillText(s + " s", x(s) - 8, H - 4);
  CLASSES.forEach((c, i) => {
    g.strokeStyle = color(c); g.lineWidth = c === "background" ? 1.5 : 2.5;
    g.beginPath();
    history.forEach((h, k) => {
      const px = x(h.t), py = T + (1 - h.probs[i]) * (H - T - B);
      k ? g.lineTo(px, py) : g.moveTo(px, py);
    });
    g.stroke();
  });
}
window.addEventListener("resize", draw);

const es = new EventSource("/events");
es.onmessage = m => {
  const ev = JSON.parse(m.data);
  if (ev.type === "hello") { const c = document.getElementById("conn"); c.textContent = "board on " + ev.port; c.className = "on"; }
  else if (ev.type === "window") showWindow(ev);
  else if (ev.type === "log") log(ev.text);
};
es.onerror = () => { const c = document.getElementById("conn"); c.textContent = "disconnected"; c.className = ""; };
draw();
</script>
</body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Live demo page for window_fl (board A).")
    ap.add_argument("--port", help="serial port (default: first Arduino Nano 33 BLE found)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--http-port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    board = Board(args.port or find_port(), args.baud)
    url = f"http://127.0.0.1:{args.http_port}"
    print(f"Board on {board.port}. Open {url}  (Ctrl+C to quit)")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(make_app(board), host="127.0.0.1", port=args.http_port, log_level="warning")


if __name__ == "__main__":
    main()
