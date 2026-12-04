"""前端页面截图（开发检查与文档配图）。

    python scripts/12_screenshots.py [--base http://127.0.0.1:8000] [--out docs/figures] [--demo renshen]
需要先启动服务（python run_server.py）。依赖 playwright（python -m playwright install chromium）。
"""
import argparse
import asyncio
from pathlib import Path

from playwright.async_api import async_playwright


async def main(base: str, out: Path, demo: str | None, pages: list[str]):
    out.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        try:
            b = await p.chromium.launch()
        except Exception:  # 未下载 playwright 浏览器时使用本机 Chrome / Edge
            try:
                b = await p.chromium.launch(channel="chrome")
            except Exception:
                b = await p.chromium.launch(channel="msedge")
        pg = await b.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=2)
        pg.on("console", lambda m: print("[console]", m.type, m.text) if m.type in ("error", "warning") else None)
        pg.on("pageerror", lambda e: print("[pageerror]", e))
        if "home" in pages:
            await pg.goto(f"{base}/#/workbench")
            await pg.wait_for_timeout(1500)
            await pg.screenshot(path=str(out / "ui_home.png"))
        if demo and "demo" in pages:
            await pg.goto(f"{base}/#/workbench")
            await pg.wait_for_timeout(800)
            await pg.click(f'.demo-item[data-id="{demo}"]')
            await pg.wait_for_timeout(9000)
            await pg.screenshot(path=str(out / f"ui_live_{demo}.png"))
            await pg.wait_for_selector("#summary-box div", state="attached", timeout=180000)
            await pg.wait_for_timeout(1500)
            await pg.screenshot(path=str(out / f"ui_result_{demo}.png"))
            for tab in ("report", "bio", "process"):
                await pg.click(f'#result-tabs button[data-tab="{tab}"]')
                await pg.wait_for_timeout(1500)
                await pg.screenshot(path=str(out / f"ui_{tab}_{demo}.png"))
        if "architecture" in pages:
            await pg.goto(f"{base}/#/architecture")
            await pg.wait_for_timeout(1200)
            await pg.screenshot(path=str(out / "ui_architecture.png"), full_page=False)
            if demo:
                await pg.select_option("#arch-demo-select", demo)
                await pg.click("#arch-play")
                await pg.wait_for_timeout(6000)
                await pg.screenshot(path=str(out / "ui_architecture_live.png"))
        if "evaluation" in pages:
            await pg.goto(f"{base}/#/evaluation")
            await pg.wait_for_timeout(2500)
            await pg.screenshot(path=str(out / "ui_evaluation.png"), full_page=True)
            if await pg.locator("#ev-judge").count():
                await pg.locator("#ev-judge").scroll_into_view_if_needed()
                await pg.screenshot(path=str(out / "ui_evaluation_judge.png"))
        if "dataset" in pages:
            await pg.goto(f"{base}/#/dataset")
            await pg.wait_for_timeout(2500)
            await pg.screenshot(path=str(out / "ui_dataset.png"), full_page=True)
        await b.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "docs" / "figures"))
    ap.add_argument("--demo", default=None)
    ap.add_argument("--pages", default="home,demo,architecture,evaluation,dataset")
    a = ap.parse_args()
    asyncio.run(main(a.base, Path(a.out), a.demo, a.pages.split(",")))
