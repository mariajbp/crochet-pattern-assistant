"""Download the pages listed in data/sources.yaml into data/raw/, politely.

- identifies itself with an honest User-Agent
- respects robots.txt
- waits between requests
- skips pages already downloaded (use --force to download again)

Run:  uv run python -m crochet_assistant.corpus.download [--force]
"""

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from crochet_assistant.config import RAW_DIR
from crochet_assistant.corpus.parse import load_sources

USER_AGENT = "crochet-pattern-assistant/0.1 (personal learning project)"
DELAY_SECONDS = 2.0


def allowed_by_robots(client: httpx.Client, url: str) -> bool:
    parts = urlsplit(url)
    try:
        resp = client.get(f"{parts.scheme}://{parts.netloc}/robots.txt")
    except httpx.HTTPError:
        return True  # no robots.txt reachable: no rules to follow
    if resp.status_code >= 400:
        return True
    rules = RobotFileParser()
    rules.parse(resp.text.splitlines())
    return rules.can_fetch(USER_AGENT, url)


def download(client: httpx.Client, source: dict, force: bool) -> str:
    target = RAW_DIR / f"{source['id']}.html"
    if target.exists() and not force:
        return "already downloaded"
    if not allowed_by_robots(client, source["url"]):
        return "NOT allowed by robots.txt, skipped"
    resp = client.get(source["url"])
    if resp.status_code != 200:
        return f"FAILED: HTTP {resp.status_code}"
    target.write_text(resp.text, encoding="utf-8")
    meta = {
        "url": source["url"],
        "final_url": str(resp.url),
        "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(resp.content).hexdigest(),
    }
    target.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return f"ok ({len(resp.content) // 1024} KB)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="download again even if cached")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(headers=headers, follow_redirects=True, timeout=30) as client:
        for i, source in enumerate(load_sources()):
            if i:
                time.sleep(DELAY_SECONDS)
            print(f"{source['id']:30} {download(client, source, args.force)}")


if __name__ == "__main__":
    main()
