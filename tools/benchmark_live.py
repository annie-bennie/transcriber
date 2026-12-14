"""Replay a local clip through the browser capture path, without microphone access."""
import argparse
import base64
import json
import math
import queue
import statistics
import subprocess
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transcriber.audio import ffmpeg_executable
from transcriber.browser import serve

MIC = """async encoded => {
  const ctx = new AudioContext({sampleRate:16000});
  const source = ctx.createBufferSource();
  const out = ctx.createMediaStreamDestination();
  const bytes = Uint8Array.from(atob(encoded), c=>c.charCodeAt(0));
  const samples = new Int16Array(bytes.buffer);
  source.buffer = ctx.createBuffer(1,samples.length,16000);
  source.buffer.copyToChannel(Float32Array.from(samples,v=>v/32768),0);
  source.connect(out);
  navigator.mediaDevices.getUserMedia = async () => {await ctx.resume(); return out.stream;};
  window.stats = {sent:[], lag:[], peak:0, first:null};
  const send = enqueue, receive = request;
  enqueue = (s,track,data) => {
    if (!data.preview) stats.sent.push(performance.now());
    send(s,track,data);
    stats.peak = Math.max(stats.peak,s.pending);
  };
  request = async (...args) => {
    const data = await receive(...args);
    for (const row of data.rows || []) {
      const delay = performance.now()-stats.sent.shift();
      if (row.line) stats.lag.push(delay);
    }
    return data;
  };
  new MutationObserver(()=>{
    if (stats.first===null && (el('lines').textContent || el('draft-mic').textContent))
      stats.first = performance.now()-stats.play;
  }).observe(el('transcript'),{childList:true,subtree:true,characterData:true});
  window.playClip = () => {
    stats.play = performance.now();
    source.start();
    source.onended = () => {stats.ended = performance.now();};
  };
}"""


def run(page, url, args, audio):
    page.set_default_timeout(300000)
    page.goto(url + "live")
    page.evaluate(MIC, base64.b64encode(audio).decode())
    page.click("#preferences summary")
    page.select_option("#device", args.device)
    page.select_option("#profile", args.profile)
    page.fill("#language", args.language)
    page.set_checked("#partials", not args.no_previews)
    page.evaluate("window.clicked=performance.now()")
    page.click("#startLive")
    page.wait_for_function("run?.session && !el('stop').disabled || "
                           "el('status').textContent.match(/Ошибка|не началась/)")
    if not page.is_enabled("#stop"):
        raise RuntimeError(page.inner_text("#status"))
    page.evaluate("playClip()")
    page.wait_for_function("stats.ended", timeout=len(audio) / 32 + 30000)
    page.click("#stop")
    page.wait_for_function("!run")
    if "Ошибка" in page.inner_text("#status"):
        raise RuntimeError(page.inner_text("#status"))
    data = page.evaluate("({...stats, prepare:stats.play-clicked, "
                         "drain:performance.now()-stats.ended})")
    lag = sorted(data["lag"])
    return {"audio_s": len(audio) / 32000, "device": args.device, "profile": args.profile,
            "previews": not args.no_previews, "prepare_ms": round(data["prepare"]),
            "first_text_ms": round(data["first"]) if data["first"] is not None else None,
            "speech_chunks": len(lag),
            "mean_ms": round(statistics.mean(lag)) if lag else None,
            "p95_ms": round(lag[math.ceil(.95 * len(lag)) - 1]) if lag else None,
            "peak_queue": data["peak"], "drain_ms": round(data["drain"])}


def main():
    from playwright.sync_api import sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--seconds", type=int, default=60, choices=range(1, 601),
                        metavar="1..600")
    parser.add_argument("--channel", help="installed Chromium channel, e.g. msedge")
    parser.add_argument("--device", choices=["cpu", "auto"], default="auto")
    parser.add_argument("--language", default="ru")
    parser.add_argument("--profile", choices=["auto", "fast"], default="auto")
    parser.add_argument("--no-previews", action="store_true")
    args = parser.parse_args()
    audio = subprocess.check_output([ffmpeg_executable(), "-v", "error", "-nostdin",
                                     "-i", str(args.file), "-t", str(args.seconds),
                                     "-ac", "1", "-ar", "16000", "-f", "s16le", "-"])
    address = queue.Queue()
    with TemporaryDirectory() as output, sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.channel)
        page = browser.new_page()
        with patch("webbrowser.open", address.put), patch("builtins.print"):
            thread = threading.Thread(target=serve, args=(output,), daemon=True)
            thread.start()
            url = address.get(timeout=10)
        try:
            result = run(page, url, args, audio)
            print(json.dumps(result, indent=2))
        finally:
            browser.close()


if __name__ == "__main__":
    main()
