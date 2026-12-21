"""Optional end-to-end smoke check for the default sample in Microsoft Edge."""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def main(url):
    Path("docs").mkdir(exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1200, "height": 1040})
        page.on("pageerror", lambda error: print(str(error)[:200]))
        page.goto(url)
        page.wait_for_selector("#pin", timeout=20000)
        page.wait_for_function("Number.isFinite(document.querySelector('#pin audio').duration)")
        assert not page.locator("#hybrid").is_checked()
        for hybrid, rerank in ((False, False), (False, True), (True, False), (True, True)):
            page.locator("#hybrid").set_checked(hybrid)
            page.locator("#rerank").set_checked(rerank)
            page.select_option("#count", "3")
            with page.expect_response("**/search", timeout=120000) as response:
                page.locator(".examples button").nth(1).click()
            rows = response.value.json()
            assert response.value.ok, rows
            payload = response.value.request.post_data_json
            assert payload["hybrid"] == hybrid and payload["rerank"] == rerank
            page.wait_for_selector("#hits article")
            mode = ("Hybrid" if hybrid else "Semantic") + (" + reranked" if rerank else "")
            assert mode in page.locator("#status").inner_text()
            assert page.locator("#hits article").count() == len(rows) == 3
            assert page.locator("#hits p").first.inner_text() == rows[0]["text"]
            assert "Polaris" in rows[0]["text"]
            start = rows[0]["start"]
            assert start > 1
            page.locator("#hits button").first.click()
            page.wait_for_function("""t => {
                const a = document.querySelector('#pin audio');
                return !a.paused && !a.seeking && a.currentTime > t + 0.1;
            }""", arg=start, timeout=5000)
            actual = page.locator("#pin audio").evaluate("a => {a.pause();return a.currentTime}")
            print("hybrid", hybrid, "rerank", rerank, "expected", start, "observed", actual)
            assert abs(actual-start) < 1
        for name, width in (("desktop", 1200), ("mobile", 390)):
            page.set_viewport_size({"width": width, "height": 960})
            page.wait_for_timeout(400)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.screenshot(path=f"docs/{name}.png", full_page=True)
        for body, expected in [([], "No matches"), ({"detail": "Index unavailable"}, "Index unavailable"),
                               ([dict(rows[0], text="<img src=x onerror=alert(1)>")], "1 match")]:
            page.route("**/search", lambda route: route.fulfill(
                json=body, status=503 if isinstance(body, dict) else 200), times=1)
            page.locator(".bar button").click()
            page.locator("#status").get_by_text(expected).wait_for(timeout=5000)
            assert page.locator("#hits img").count() == 0
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860")
