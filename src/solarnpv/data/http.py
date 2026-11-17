"""HTTP access with on-disk caching, retries and clear errors.

Every external call goes through `cached_get`, so:
  * repeated runs never hit the API twice for the same URL (reproducible, polite);
  * transient failures (5xx, timeouts, REE's "try again later") are retried with backoff;
  * permanent failures raise `DataSourceError` naming the source and URL.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import requests

from solarnpv.config import RAW_DIR

try:
    # Use the operating system's certificate store (some public sites ship incomplete
    # chains that certifi cannot verify, while the OS store can). Verification stays ON.
    import truststore

    truststore.inject_into_ssl()
except ImportError:  # optional dependency
    pass

USER_AGENT = "solarnpv-portfolio-project/0.1 (educational, non-commercial)"


class DataSourceError(RuntimeError):
    """Raised when a data source cannot deliver the requested data."""


def _cache_path(namespace: str, url: str, suffix: str) -> Path:
    digest = hashlib.sha1(url.encode()).hexdigest()[:16]
    d = RAW_DIR / namespace
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{digest}{suffix}"


def cached_get(url: str, namespace: str, *, as_json: bool = True, headers: dict | None = None,
               retries: int = 4, backoff: float = 2.0, timeout: int = 90, refresh: bool = False,
               validate=None):
    """GET `url`, caching the body under data/raw/<namespace>/.

    `validate(payload)` may raise ValueError to reject a payload (e.g. an API that
    answers 200 with an error body); rejected payloads are retried and never cached.
    """
    suffix = ".json" if as_json else ".bin"
    path = _cache_path(namespace, url, suffix)
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8")) if as_json else path.read_bytes()

    hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=hdrs, timeout=timeout)
            if r.status_code >= 500 or r.status_code == 429:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            if r.status_code >= 400:
                # 4xx is permanent, except REE's 400 'data temporarily unavailable'
                body = r.text[:300]
                if "try again later" in body.lower() or "tarde" in body.lower():  # 'más tarde' (may be \u-escaped)
                    raise requests.HTTPError(f"HTTP {r.status_code} (temporary): {body}")
                raise DataSourceError(f"{namespace}: HTTP {r.status_code} for {url}\n{body}")
            payload = r.json() if as_json else r.content
            if validate is not None:
                validate(payload)
            if as_json:
                path.write_text(json.dumps(payload), encoding="utf-8")
            else:
                path.write_bytes(payload)
            return payload
        except DataSourceError:
            raise
        except (requests.RequestException, ValueError) as e:
            last_err = e
            time.sleep(backoff * (2 ** attempt))
    raise DataSourceError(f"{namespace}: giving up after {retries} attempts for {url}: {last_err}")
