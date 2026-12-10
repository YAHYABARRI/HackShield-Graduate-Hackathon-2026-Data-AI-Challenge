"""Smoke-test the running Streamlit app and capture synthetic-only screenshots."""
import argparse
import time
from pathlib import Path

import httpx
from playwright.sync_api import expect, sync_playwright

FIXTURES = ("CLM-SYN-001", "CLM-SYN-002", "CLM-SYN-003", "CLM-SYN-004")


def seed(api: str) -> None:
    with httpx.Client(base_url=api, timeout=8, trust_env=False) as client:
        rows = client.get("/claims").raise_for_status().json()
        if any(row["fixture_key"] not in FIXTURES for row in rows):
            raise ValueError("Use an isolated database containing only official synthetic cases")
        for fixture in FIXTURES:
            prior = next((row for row in rows if row["fixture_key"] == fixture), None)
            claim = prior["id"] if prior else client.post(f"/demo/{fixture}").raise_for_status().json()["id"]
            client.post(f"/claims/{claim}/analyze").raise_for_status()
            for _ in range(40):
                snapshot = client.get(f"/claims/{claim}").raise_for_status().json()
                if snapshot["status"] == "complete":
                    break
                if snapshot["status"] == "failed":
                    raise RuntimeError(f"Analysis failed for {fixture}")
                time.sleep(0.25)
            else:
                raise TimeoutError(f"Analysis is still running for {fixture}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8780")
    parser.add_argument("--ui", default="http://127.0.0.1:8781")
    parser.add_argument("--channel", default="msedge")
    parser.add_argument("--output", type=Path, default=Path("results/screenshots"))
    args = parser.parse_args()
    seed(args.api)
    args.output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel=args.channel or None)
        page = browser.new_page(viewport={"width": 1420, "height": 930}, device_scale_factor=1)
        page.goto(args.ui)
        expect(page.get_by_role("heading", name="Pilotage des sinistres")).to_be_visible(timeout=25000)
        expect(page.get_by_text("Total des dossiers")).to_be_visible()
        expect(page.get_by_text("Service d’analyse connecté")).to_be_visible()
        page.screenshot(path=str(args.output / "dashboard.png"), animations="disabled")
        page.get_by_text("Résultats d’analyse", exact=True).click()
        expect(page.get_by_role("heading", name="Résultats d’analyse")).to_be_visible()
        page.get_by_role("combobox").click()
        page.get_by_role("option", name="CLM-SYN-001").click()
        expect(page.get_by_text("La collision déclarée relève", exact=False)).to_be_visible()
        expect(page.get_by_text("1 550 €", exact=True)).to_be_visible()
        page.get_by_role("tab", name="Clauses").click()
        page.get_by_text("C-01 · Collision damage", exact=True).click()
        expect(page.get_by_text("Collision damage is covered when", exact=False)).to_be_visible()
        page.screenshot(path=str(args.output / "decision.png"), animations="disabled")
        for heading in ("Evidence Explorer", "Human Review", "Model Evaluation", "Nouveau sinistre"):
            page.get_by_test_id("stSidebar").get_by_text(heading, exact=True).click()
            expect(page.get_by_role("heading", name=heading)).to_be_visible()
            expect(page.get_by_test_id("stException")).to_have_count(0)
        page.set_viewport_size({"width": 390, "height": 844})
        expect(page.get_by_role("heading", name="Nouveau sinistre")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        browser.close()
    print("Dashboard, dossier couvert, six pages et viewport mobile vérifiés.")


if __name__ == "__main__":
    main()
