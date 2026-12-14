"""Exercise the native launcher and browser in the disposable CI environment."""
import json
import os
import socket
import subprocess
import sys
import sysconfig
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright


def verify(folder):
    url_file = folder / "browser-url"
    # Desktop launch services need not inherit shell variables. Capture the URL
    # at the default-browser handoff inside the installed interpreter instead.
    hook = Path(sysconfig.get_path("purelib")) / "transcriber_ui_test.pth"
    assert sys.prefix != sys.base_prefix and not hook.exists()
    hook.write_text("import webbrowser, pathlib; webbrowser.open = "
                    f"pathlib.Path({ascii(str(url_file))}).write_text\n",
                    encoding="ascii")
    try:
        launcher = Path(subprocess.check_output(
            ["transcribe", "--install-shortcut"], text=True).strip())
        assert launcher.exists(), launcher
        if sys.platform == "win32":
            os.startfile(launcher)
        elif sys.platform == "darwin":
            subprocess.run(["open", str(launcher)], check=True)
        else:
            subprocess.run(["gio", "launch", str(launcher)], check=True)
        deadline = time.monotonic() + 45
        while not url_file.exists() or not url_file.stat().st_size:
            if time.monotonic() > deadline:
                raise RuntimeError(f"No browser opened by {launcher}")
            time.sleep(.2)
        url = url_file.read_text()
    finally:
        hook.unlink()

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.goto(url)
        try:
            page.click("#setup summary")
            page.wait_for_selector("#modelList div")
            assert page.locator("#modelList div").count() == 3
            page.route("https://api.github.com/**", lambda route: route.fulfill(
                json={"tag_name": "v999.10.0"}, headers={"Access-Control-Allow-Origin": "*"}))
            page.click("#updates")
            page.get_by_text("Открыть выпуск v999.10.0").wait_for()
            page.click("#setup summary")
            state = {"source": {"name": "example.wav"}, "stages": {"transcribe": "done"},
                     "speakers": ["A"], "segments": [{"id": 0, "start": 0, "end": 1,
                                                      "speaker": "A", "text": "Привет."}]}
            page.locator("#file").set_input_files({
                "name": "example.json", "mimeType": "application/json",
                "buffer": json.dumps(state).encode(),
            })
            page.locator("#start").click()
            with page.expect_download() as downloaded:
                page.locator("#txt").click()
            assert downloaded.value.path().read_text(encoding="utf-8") == "A: Привет.\n"
            page.reload()
            page.locator("#txt").wait_for()
            assert page.locator("#preview").inner_text().strip() == "A: Привет."
            page.select_option("#lang", "en")
            page.locator("#saveDefaults").click()
            page.get_by_text("Настройки сохранены", exact=False).wait_for()
            page.reload()
            assert page.input_value("#lang") == "en"
            page.fill("#search", "EXAMPLE")
            page.locator("#records button").click()
            page.locator("#past").wait_for()
            assert page.inner_text("#pastText").strip() == "A: Привет."
            page.select_option("#pastMode", "plain")
            assert page.inner_text("#pastText") == "Привет."
            page.select_option("#pastMode", "timed")
            assert page.inner_text("#pastText") == "[00:00:00] A: Привет."
            page.click("#editText")
            page.fill("#editRows input", "Анна")
            page.fill("#editRows textarea", "Добрый день.")
            page.click("#saveEdits")
            page.get_by_text("Правки сохранены в истории.", exact=True).wait_for()
            page.click("#closePast")
            page.click("#records button")
            page.locator("#past").wait_for()
            assert page.inner_text("#pastText") == "Анна: Добрый день."
            page.click("#exports summary")
            for kind in ("srt", "vtt"):
                with page.expect_download() as downloaded:
                    page.click("#" + kind)
                assert "Анна: Добрый день." in downloaded.value.path().read_text("utf-8")
            page.select_option("#pastMode", "original")
            assert page.inner_text("#pastText").strip() == "A: Привет."
            page.locator("#closePast").click()
            page.set_input_files("#file", [
                {"name": name + ".json", "mimeType": "application/json",
                 "buffer": json.dumps(state if name != "bad" else {}).encode()}
                for name in ("one", "bad", "two")])
            page.click("#start")
            page.get_by_text("Готово · 2 из 3", exact=True).wait_for()
            assert "bad.json · Ошибка" in page.inner_text("#queueItems")
            page.locator("a[href=live]").click()
            # A silent virtual microphone exercises worklet capture without model downloads.
            page.evaluate("""() => {
                navigator.mediaDevices.getUserMedia = async () => {
                    const ctx = new AudioContext();
                    const source = ctx.createConstantSource();
                    source.offset.value = 0;
                    const out = ctx.createMediaStreamDestination();
                    source.connect(out);
                    source.start();
                    await ctx.resume();
                    window.testAudio = ctx;
                    return out.stream;
                };
            }""")
            assert page.locator("#preferences").get_attribute("open") is None
            assert page.locator("#transcript").is_visible()
            page.locator("#readiness").wait_for()
            page.locator("#preferences summary").click()
            page.click("#testInputs")
            page.get_by_text("Проверка завершена.", exact=False).wait_for()
            assert "звук не обнаружен" in page.inner_text("#testLevels")
            page.evaluate("window.testAudio.close().then(() => {window.testAudio=null;})")
            assert not page.locator("#voices").is_checked()
            assert not page.locator("#refine").is_checked()
            page.select_option("#device", "cpu")
            page.locator('#readiness[data-phase="deferred"]').wait_for()
            # Hold the first model download without requiring network access in CI.
            def prepare(route):
                assert page.locator("#preparing").is_visible()
                assert page.evaluate("!window.testAudio")
                route.fulfill(json={"ready": True})

            page.route("**/live/prepare?*", prepare)
            with page.expect_response(lambda r: "/live/chunk?" in r.url) as first_chunk:
                page.get_by_role("button", name="Начать").click()
            response = first_chunk.value.json()
            assert response == {"queued": 1}, response
            assert "Длительность" in page.inner_text("#latency")
            page.click("#pause")
            assert page.evaluate("run.paused > 0 && "
                                 "!run.streams[0].stream.getAudioTracks()[0].enabled")
            page.click("#pause")
            assert page.evaluate("run.breaks > 0 && "
                                 "run.streams[0].stream.getAudioTracks()[0].enabled")
            assert page.locator("#readiness").is_hidden()
            # Simulate both tracks outrunning inference, using real local uploads.
            page.evaluate("""() => {
                for (let i=0; i<40; i++)
                    enqueue(run, i%2 ? 'mic' : 'shared', {ms:i*500, pcm:new Int16Array(8000)});
                if (run.stopping || run.pending < 40) throw Error('capture stopped early');
            }""")
            page.wait_for_function("run && !run.pending && !run.stopping")
            page.locator("#stop").click()
            page.get_by_text("Запись завершена", exact=True).wait_for()
            with page.expect_download() as downloaded:
                page.locator("#download").click()
            assert downloaded.value.path().read_bytes() == b""
        finally:
            page.goto(url)
            page.locator("#quit").click()
            page.get_by_text("Программа завершена.", exact=False).wait_for()
        browser.close()
    address = urlsplit(url)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((address.hostname, address.port), timeout=4):
                time.sleep(.1)
        except ConnectionRefusedError:
            return
        except (ConnectionResetError, TimeoutError):
            continue
    raise AssertionError("The launcher server is still listening")


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        verify(Path(temp))
