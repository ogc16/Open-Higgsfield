"""Sonnet Studio backend.

Configure with SONNET_STUDIO_URL (base URL of a running Sonnet Studio server).
Optional: SONNET_STUDIO_API_KEY.
"""

from __future__ import annotations

import base64
import os

import httpx

from providers import ProviderError
from providers.base import Output


def target() -> str:
    return os.environ.get("SONNET_STUDIO_URL", "").strip().rstrip("/")


def is_set() -> bool:
    return bool(target())


def _headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("SONNET_STUDIO_API_KEY", "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _url() -> str:
    url = target()
    if not url:
        raise ProviderError(
            "Sonnet Studio is not configured. Set SONNET_STUDIO_URL to your Sonnet Studio server.", 400
        )
    return url


async def generate_image(body: dict) -> list[Output]:
    """Generate one or more images via Sonnet Studio."""
    url = _url()
    payload = {
        "prompt": str(body.get("prompt") or ""),
        "model": "sonnet-studio",
        "n": max(1, min(int(body.get("n") or 1), 4)),
        "aspect_ratio": body.get("aspect_ratio") or "1:1",
    }
    if body.get("seed") is not None:
        payload["seed"] = body.get("seed")
    # Pass through camera/lens/steering metadata when provided by the app.
    for key in ("camera", "lens", "style", "negative_prompt", "input_references"):
        if body.get(key) is not None:
            payload[key] = body.get(key)

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=15.0)) as client:
        try:
            response = await client.post(f"{url}/v1/images/generations", json=payload, headers=_headers())
        except httpx.HTTPError as exc:
            raise ProviderError(f"Could not reach Sonnet Studio at {url}: {exc}", 502) from exc
        if response.status_code >= 400:
            message = _error_message(response)
            raise ProviderError(f"Sonnet Studio error: {message}", response.status_code)

        data = response.json()
        items = data.get("data") or data.get("images") or []
        outputs: list[Output] = []
        for item in items:
            outputs.append(await _to_output(item, client_headers=_headers(), client=client))
        if not outputs:
            # Some servers return a single image object.
            if isinstance(data, dict) and ("b64_json" in data or "url" in data):
                outputs.append(await _to_output(data, client_headers=_headers(), client=client))
        if not outputs:
            raise ProviderError("Sonnet Studio returned no images.", 502)
        return outputs


async def generate_video(job: dict) -> Output:
    """Generate a video via Sonnet Studio."""
    url = _url()
    payload = {
        "prompt": str(job.get("prompt") or ""),
        "model": "sonnet-studio",
        "aspect_ratio": job.get("ratio") or "16:9",
        "seed": job.get("seed"),
    }
    if job.get("image"):
        payload["start_image"] = _file_data_url(job["image"])
    for key in ("camera", "lens", "style", "duration_secs"):
        if job.get(key) is not None:
            payload[key] = job.get(key)

    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=15.0)) as client:
        try:
            response = await client.post(f"{url}/v1/video/generations", json=payload, headers=_headers())
        except httpx.HTTPError as exc:
            raise ProviderError(f"Could not reach Sonnet Studio at {url}: {exc}", 502) from exc
        if response.status_code >= 400:
            raise ProviderError(f"Sonnet Studio error: {_error_message(response)}", response.status_code)
        data = response.json()
        # Accept either direct content or a URL.
        if data.get("b64_json"):
            return Output(content=base64.b64decode(data["b64_json"]), content_type=data.get("content_type") or "video/mp4")
        media_url = data.get("url") or data.get("video_url") or ((data.get("data") or [{}])[0].get("url"))
        if not media_url:
            raise ProviderError("Sonnet Studio returned no video.", 502)
        try:
            media = await client.get(media_url, headers=_headers(), follow_redirects=True)
            media.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Could not download Sonnet Studio video: {exc}", 502) from exc
        content_type = media.headers.get("content-type", "video/mp4").split(";")[0].strip() or "video/mp4"
        return Output(content=media.content, content_type=content_type)


def _file_data_url(path: str) -> str:
    """Encode a local file as a data URL for APIs that accept inline image input."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError:
        return path
    ext = path.rsplit(".", 1)[-1].lower()
    mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}.get(ext, "application/octet-stream")
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


async def _to_output(item: dict, client_headers: dict[str, str], client: httpx.AsyncClient) -> Output:
    if item.get("b64_json"):
        return Output(content=base64.b64decode(item["b64_json"]), content_type=item.get("content_type") or "image/png")
    url = item.get("url")
    if not url:
        raise ProviderError("Sonnet Studio returned an invalid image item.", 502)
    try:
        r = await client.get(url, headers=client_headers, follow_redirects=True)
        r.raise_for_status()
    except httpx.HTTPError as exc:
        raise ProviderError(f"Could not download Sonnet Studio image: {exc}", 502) from exc
    content_type = r.headers.get("content-type", "image/png").split(";")[0].strip() or "image/png"
    return Output(content=r.content, content_type=content_type)


def _error_message(response: httpx.Response) -> str:
    try:
        data = response.json()
        err = data.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err)
        if err:
            return str(err)
        return str(data)[:300]
    except Exception:
        return response.text[:300] or f"HTTP {response.status_code}"
