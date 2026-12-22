"""Models that run on this computer: no API key, nothing is sent anywhere.

Optional: each needs its engine first (pictures: `pip install -r requirements-local.txt`; video:
`scripts/build_video_engine.sh` and ffmpeg). Weights are downloaded from Hugging Face when you ask for them, into `./models`.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import logging
import os
import platform
import random
import shutil
import sys
import tempfile
import threading
import zipfile
from pathlib import Path
from typing import Callable, Optional

import httpx

import hosted
from providers import ProviderError
from providers.base import Output

from . import sonnet_adapter, wan2gp

ROOT = Path(__file__).parent.parent
MODELS_DIR = Path(os.environ.get("MODELS_DIR") or ROOT / "models").resolve()
PROVIDER_ID = "local"
log = logging.getLogger("open-higgsfield")
ENGINE_HOME = Path(os.environ.get("ENGINE_HOME") or ROOT)   # the desktop app keeps the engine in your user folder
ENGINE_DIR = ENGINE_HOME / "engine"                # where scripts/build_video_engine.sh puts stable-diffusion.cpp

# width x height for each aspect ratio, all about one megapixel
SIZES = {"1:1": (1024, 1024), "16:9": (1344, 768), "9:16": (768, 1344), "4:3": (1152, 896), "3:4": (896, 1152),
         "3:2": (1216, 832), "2:3": (832, 1216)}
# Stable Diffusion 1.5 models were trained on 512 pixel pictures: about a quarter of a megapixel
SD15_SIZES = {"1:1": (512, 512), "16:9": (768, 448), "9:16": (448, 768), "4:3": (640, 512), "3:4": (512, 640),
              "3:2": (704, 448), "2:3": (448, 704)}
_SD15_NEGATIVE = "lowres, bad anatomy, bad hands, extra fingers, cropped, worst quality, low quality, watermark, text"
# video sizes, about 0.4 megapixels ("480p"); both sides are multiples of 32
VIDEO_SIZES = {"16:9": (864, 480), "9:16": (480, 864), "1:1": (640, 640), "4:3": (736, 544), "3:4": (544, 736)}
VIDEO_FRAMES = {2: 56, 5: 124}              # seconds shown in the page -> frames at 24 fps (H3 takes 17k + 5)
# An image model may set: "sizes" (width x height for each aspect ratio; default: about one megapixel), "sample_method"
# and "negative".
# A video model may set: "frames" ({seconds: frame count}), "fps", "negative" (a negative prompt), "extra" (more engine
# arguments), "modes" (default: text and image to video) and "end_image" (last frame; default: yes).


def _file(role: str, repo: str, revision: str, path: str, size: int, sha256: str, shared: bool = False) -> dict:
    """`shared` files (a text encoder or VAE that several models use) are kept once in `models/shared`."""
    return {"role": role, "repo": repo, "revision": revision, "path": path, "size": size, "sha256": sha256,
            "name": path.rsplit("/", 1)[-1], "shared": shared}


# the negative prompt the Wan authors recommend
_WAN_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")

_H3_REPO, _H3_REV = "Comfy-Org/MiniMax-H3", "4b53a35191437de05370da548e59aeabe2a5a09a"
_H3_GGUF_REPO, _H3_GGUF_REV = "leejet/MiniMax-H3-GGUF", "eee1dd2f05b755b28bd1b785925cbfeebfcba9d9"

# `role` is the engine argument that takes the file. Revisions and checksums are pinned.
MODELS = {
    "local/z-image-turbo": {
        # `key` is the cloud catalog's name for the same model, so this computer is listed as one of its hosts
        "key": "tongyimaizimageturbo", "label": "z-image-turbo", "creator": "Alibaba", "license": "Apache-2.0",
        "kind": "image", "steps": 8, "cfg_scale": 1.0,
        "files": [
            _file("diffusion_model_path", "leejet/Z-Image-Turbo-GGUF", "c61c0e422dc8b541b7548cf33a4ef8302b0f8085",
                  "z_image_turbo-Q4_K.gguf", 3864250304,
                  "14b375ab4f226bc5378f68f37e899ef3c2242b8541e61e2bc1aff40976086fbd"),
            _file("llm_path", "unsloth/Qwen3-4B-Instruct-2507-GGUF", "a06e946bb6b655725eafa393f4a9745d460374c9",
                  "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 2497281120,
                  "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597", shared=True),
            _file("vae_path", "Comfy-Org/Z-Image-Turbo", "6fc90a3b1b653e935a0d175e260736de25b84df5",
                  "split_files/vae/ae.safetensors", 335304388,
                  "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38", shared=True),
        ],
    },
    "local/dreamshaper-8": {
        "key": "dreamshaper8", "label": "dreamshaper-8", "creator": "Lykon", "license": "No license is stated on its Hugging Face page. Check the model's page on Civitai before you use its pictures", "kind": "image",
        "steps": 20, "cfg_scale": 7.0, "sample_method": "euler_a", "sizes": SD15_SIZES, "negative": _SD15_NEGATIVE,
        "files": [_file("model_path", "Lykon/DreamShaper", "228d79cb20811466f5c5710aa91f05dabd0b8a14", "DreamShaper_8_pruned.safetensors", 2132625894,
                        "879db523c30d3b9017143d56705015e15a2cb5628762c11d086fed9538abd7fd")],
    },
    "local/realistic-vision-v5.1": {
        "key": "realisticvision51", "label": "realistic-vision-v5.1", "creator": "SG161222", "license": 'CreativeML OpenRAIL-M', "kind": "image",
        "steps": 25, "cfg_scale": 7.0, "sample_method": "euler_a", "sizes": SD15_SIZES, "negative": _SD15_NEGATIVE,
        "files": [_file("model_path", "SG161222/Realistic_Vision_V5.1_noVAE", "1e9f017a7b1eaefb63a1900ea6c5953d2739fd21", "Realistic_Vision_V5.1_fp16-no-ema.safetensors", 2132625894,
                        "99a75a901f4fec732056930a89fa34cf360f6f72d75ce5bf333ddf82adf8dd2a")],
    },
    "local/anything-v5": {
        "key": "anythingv5", "label": "anything-v5", "creator": "Yntec (mirror of Anything V5)", "license": 'CreativeML OpenRAIL-M', "kind": "image",
        "steps": 20, "cfg_scale": 7.0, "sample_method": "euler_a", "sizes": SD15_SIZES, "negative": _SD15_NEGATIVE,
        "files": [_file("model_path", "Yntec/AnythingV5", "ca6595b27b8dce279b8f2b075a1e373907fda95b", "Anything-v5.0-PRT.safetensors", 2132625616,
                        "23b41e5091ffe1c9ee25f807771b6a007306fe185ecbc21d1fab835f5655a4f7")],
    },
    "local/sdxl-base-1.0": {
        "key": "sdxlbase10", "label": "sdxl-base-1.0", "creator": "Stability AI", "license": "CreativeML OpenRAIL++-M",
        "kind": "image", "steps": 30, "cfg_scale": 7.0, "sample_method": "euler_a", "negative": _SD15_NEGATIVE,
        "files": [_file("model_path", "stabilityai/stable-diffusion-xl-base-1.0", "462165984030d82259a11f4367a4eed129e94a7b",
                        "sd_xl_base_1.0.safetensors", 6938078334,
                        "31e35c80fc4829d14f90153f4c74cd59c90b779f6afe05a74cd6120b893f7e5b")],
    },
    "local/z-image-base": {
        "key": "tongyimaizimage", "label": "z-image", "creator": "Alibaba", "license": "Apache-2.0", "kind": "image",
        "steps": 28, "cfg_scale": 4.0,
        "files": [
            _file("diffusion_model_path", "unsloth/Z-Image-GGUF", "a84a5f4e7dcff6bc446c0a54a477a4a21aa800b0",
                  "z-image-Q4_K_M.gguf", 3850115136,
                  "e7fe0cd70917d8f266df936672210b5397bca8092a22608cf2c1fdc266f78a8c"),
            _file("llm_path", "unsloth/Qwen3-4B-Instruct-2507-GGUF", "a06e946bb6b655725eafa393f4a9745d460374c9",
                  "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 2497281120,
                  "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597", shared=True),
            _file("vae_path", "Comfy-Org/Z-Image-Turbo", "6fc90a3b1b653e935a0d175e260736de25b84df5",
                  "split_files/vae/ae.safetensors", 335304388,
                  "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38", shared=True),
        ],
    },
    "local/minimax-h3": {
        "key": "minimaxh3", "label": "minimax/h3", "creator": "MiniMax", "kind": "video", "steps": 20,
        "cfg_scale": 1.0,
        "license": "MiniMax H3 Community License. It gives no rights in the US, EU, UK or South Korea, "
                   "including to the videos you make",
        "files": [
            _file("--diffusion-model", _H3_GGUF_REPO, _H3_GGUF_REV, "minimax_h3_fl2va_pruned-Q4_K_M.gguf",
                  11420663904, "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10"),
            _file("--llm", _H3_GGUF_REPO, _H3_GGUF_REV, "qwen3vl_32b_minimax_h3-Q4_K_M.gguf", 18218065024,
                  "11e6efe70a57ce7f4838c47bdbd1a1c4b8ce10e2b7747f1b065990b70f4b05fc"),
            _file("--vae", _H3_REPO, _H3_REV, "vae/minimax_h3_video_vae_fp16.safetensors", 5207808496,
                  "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"),
            _file("--audio-vae", _H3_REPO, _H3_REV, "vae/minimax_h3_audio_vae_fp32.safetensors", 605254808,
                  "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"),
        ],
    },
    "local/wan2.2-ti2v-5b": {
        "key": "wan22ti2v5b", "label": "wan-2.2-ti2v-5b", "creator": "Alibaba", "license": "Apache-2.0", "kind": "video",
        "steps": 20, "cfg_scale": 6.0, "fps": 24, "frames": {2: 49, 5: 121}, "negative": _WAN_NEGATIVE,
        "extra": ["--sampling-method", "euler", "--flow-shift", "3.0"],
        "end_image": False,
        "files": [
            _file("--diffusion-model", "QuantStack/Wan2.2-TI2V-5B-GGUF", "57437632ddd08bdcbd1508c866aa22e126ed51d2",
                  "Wan2.2-TI2V-5B-Q8_0.gguf", 5400179040,
                  "57bece983817ab2f957546683bb670f13be7d99022d45674840cd999a050ea8f"),
            _file("--vae", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "5df3a4a3ed0628002308022198249dbbbd045d09",
                  "split_files/vae/wan2.2_vae.safetensors", 1409400960,
                  "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156", shared=True),
            _file("--t5xxl", "city96/umt5-xxl-encoder-gguf", "b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7",
                  "umt5-xxl-encoder-Q8_0.gguf", 6043068256,
                  "2521d4de0bf9e1cc6549866463ceae85e4ec3239bc6063f7488810be39033bbc", shared=True),
        ],
    },
    "local/wan2.2-t2v-a14b": {
        "key": "wan22a14b", "label": "wan-2.2-a14b", "creator": "Alibaba", "license": "Apache-2.0", "kind": "video",
        "steps": 20, "cfg_scale": 3.5, "fps": 16, "frames": {2: 33, 5: 81}, "negative": _WAN_NEGATIVE,
        "extra": ["--sampling-method", "euler", "--flow-shift", "3.0"],
        "modes": ["text_to_video"], "end_image": False,
        "files": [
            _file("--diffusion-model", "QuantStack/Wan2.2-T2V-A14B-GGUF", "73eafba53a1a8f29254e4c77f92e74ea27d7cd6f",
                  "LowNoise/Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf", 9650090496,
                  "091a5bae02e14aa016bc9b10a7892efda4c629346b81c5dcebbe30ea2ac8923a"),
            _file("--high-noise-diffusion-model", "QuantStack/Wan2.2-T2V-A14B-GGUF", "73eafba53a1a8f29254e4c77f92e74ea27d7cd6f",
                  "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf", 9650090496,
                  "e0c490c6e316fd91ff52034e4ca66b825717e33ff11624585c0ccfcb5d410c59"),
            _file("--vae", "Comfy-Org/Wan_2.1_ComfyUI_repackaged", "d6258323e18f14c60d37899da97ca555f3118259",
                  "split_files/vae/wan_2.1_vae.safetensors", 253815318,
                  "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b", shared=True),
            _file("--t5xxl", "city96/umt5-xxl-encoder-gguf", "b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7",
                  "umt5-xxl-encoder-Q8_0.gguf", 6043068256,
                  "2521d4de0bf9e1cc6549866463ceae85e4ec3239bc6063f7488810be39033bbc", shared=True),
        ],
    },
    "local/wan2.2-i2v-a14b": {
        "key": "wanaiwan22i2va14b", "label": "Wan2.2-I2V-A14B", "creator": "Alibaba", "license": "Apache-2.0", "kind": "video",
        "steps": 20, "cfg_scale": 3.5, "fps": 16, "frames": {2: 33, 5: 81}, "negative": _WAN_NEGATIVE,
        "extra": ["--sampling-method", "euler", "--flow-shift", "3.0"],
        "modes": ["image_to_video"], "end_image": False,
        "files": [
            _file("--diffusion-model", "QuantStack/Wan2.2-I2V-A14B-GGUF", "6c6717459277b9cd1f72579d78a0fd62a79e57dc",
                  "LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf", 9651728896,
                  "e2f98d834af009d035c6b0918268f2eba0aa8a63025ce942277e2384d40b0866"),
            _file("--high-noise-diffusion-model", "QuantStack/Wan2.2-I2V-A14B-GGUF", "6c6717459277b9cd1f72579d78a0fd62a79e57dc",
                  "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", 9651728896,
                  "836250abfaa3411694e2c9cf3a0cc18265329d5156d81aa116d5366b0f8f02e7"),
            _file("--vae", "Comfy-Org/Wan_2.1_ComfyUI_repackaged", "d6258323e18f14c60d37899da97ca555f3118259",
                  "split_files/vae/wan_2.1_vae.safetensors", 253815318,
                  "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b", shared=True),
            _file("--t5xxl", "city96/umt5-xxl-encoder-gguf", "b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7",
                  "umt5-xxl-encoder-Q8_0.gguf", 6043068256,
                  "2521d4de0bf9e1cc6549866463ceae85e4ec3239bc6063f7488810be39033bbc", shared=True),
        ],
    },
    "local/ltx-2.3": {
        "key": "ltx23", "label": "ltx-2.3", "creator": "Lightricks", "kind": "video", "steps": 30, "cfg_scale": 6.0,
        "fps": 24, "frames": {2: 49, 5: 121}, "negative": "worst quality, low quality, blurry, distorted, artifacts",
        "extra": ["--sampling-method", "euler"],
        "license": "LTX-2.x Community License (companies with US$10 million or more in yearly revenue need a paid licence "
                   "for commercial use) and the Gemma terms of use",
        "files": [
            _file("--diffusion-model", "unsloth/LTX-2.3-GGUF", "96e8ed4925ead3db9ff4d0084f165ef6a74f28d0",
                  "ltx-2.3-22b-dev-UD-Q4_K_M.gguf", 16506438688,
                  "a6983fcf16cda13ec6dc22711dae47fa7cf160204d5a3b42b0c09d1f13fc853b"),
            _file("--llm", "unsloth/gemma-3-12b-it-qat-GGUF", "858acec7ec0541a46c39985c95d3b52d8f3ab183",
                  "gemma-3-12b-it-qat-UD-Q4_K_XL.gguf", 7432229248,
                  "da98f81c86916ed1c76b3eeda56b25cb7b8352b01093e2edb8028110fe2cb53b"),
            _file("--embeddings-connectors", "unsloth/LTX-2.3-GGUF", "96e8ed4925ead3db9ff4d0084f165ef6a74f28d0",
                  "text_encoders/ltx-2.3-22b-dev_embeddings_connectors.safetensors", 2312144712,
                  "a5c5148788d8d9d5d1e650e4cbf3502a46a2f7f975ce70c59082732c8905a8ae"),
            _file("--vae", "unsloth/LTX-2.3-GGUF", "96e8ed4925ead3db9ff4d0084f165ef6a74f28d0",
                  "vae/ltx-2.3-22b-dev_video_vae.safetensors", 1452256522,
                  "8732bb70cf4343541815f45c9f90f5ff0519d679bd63483afc27bf79a08d3f4e"),
            _file("--audio-vae", "unsloth/LTX-2.3-GGUF", "96e8ed4925ead3db9ff4d0084f165ef6a74f28d0",
                  "vae/ltx-2.3-22b-dev_audio_vae.safetensors", 364853140,
                  "d7711812d9387ce940c2cd5d65a4f5a1e57bf6087cf618d89b56dd3c722c4dea"),
        ],
    },
    "local/ltx-2.5": {
        "key": "ltx25", "label": "ltx-2.5", "creator": "Lightricks", "kind": "video", "steps": 30, "cfg_scale": 3.0,
        "fps": 24, "frames": {2: 49, 5: 121}, "negative": "worst quality, low quality, blurry, distorted, artifacts",
        "extra": ["--sampling-method", "euler"],
        "end_image": False,
        "license": "LTX-2.x Community License (companies with US$10 million or more in yearly revenue need a paid licence "
                   "for commercial use) and the Gemma terms of use",
        "files": [
            _file("--diffusion-model", "unsloth/LTX-2.5-GGUF", "ac3c540c6025903784336e99b2dc179385c4c3b7",
                  "ltx-2.5-22b-dev-Q4_K_M.gguf", 13584703872,
                  "29eee663a51f49981ecdcc40a4191b0a37b69d24544e863eedc05f7f2bca3f74"),
            _file("--llm", "unsloth/LTX-2.5-GGUF", "ac3c540c6025903784336e99b2dc179385c4c3b7",
                  "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", 26263858182,
                  "ef7243612fdae7a75cb4d5cee9433e81380675fb6c213bd98ae74a9cd16561d1"),
            _file("--vae", "unsloth/LTX-2.5-GGUF", "ac3c540c6025903784336e99b2dc179385c4c3b7",
                  "vae/ltx-2.5-video-vae-conv-bf16.safetensors", 1452269922,
                  "685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d"),
            _file("--audio-vae", "unsloth/LTX-2.5-GGUF", "ac3c540c6025903784336e99b2dc179385c4c3b7",
                  "vae/ltx-2.5-audio-vae-bf16.safetensors", 364866540,
                  "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5"),
        ],
    },
}

MODELS.update(wan2gp.MODELS)          # run by the user's own Wan2GP, not by the engine below

# Sonnet Studio: external HTTP backend configured via SONNET_STUDIO_URL.
MODELS["local/sonnet-studio"] = {
    "key": "sonnetstudio",
    "label": "sonnet-studio",
    "creator": "Sonnet Studio",
    "kind": "image",
    "license": "Depends on your Sonnet Studio backend configuration",
    "engine": "sonnet",
    "files": [],
}

# ── the engine ───────────────────────────────────────────────────────────────────────────
# Mac (Apple silicon) and Windows can install the engine with one click: the stable-diffusion.cpp release this app was
# tested with (the same commit as scripts/build_video_engine.sh). Linux builds it from source.
ENGINE_TAG = "master-1198-c7e2aaa"
PREBUILT_DIR = ENGINE_HOME / "engine-prebuilt"   # not inside ./engine: the build script clones into that
_ENGINE_ASSETS = {
    "MAC": {"name": "sd-master-c7e2aaa-bin-Darwin-macOS-26.7.2-arm64.zip", "size": 47932767,
        "sha256": "07e28d7e00869787d60a0be0f9d64a2694030c6c05b90d197dadfa3daec79699"},
    "WIN_CUDA": {"name": "sd-master-c7e2aaa-bin-win-cuda12-x64.zip", "size": 429629026,
        "sha256": "2bb17434d10609fc5272cf78eacad2387ff1ecdf72248774bbe23026560043ff"},
    "WIN_CUDART": {"name": "cudart-sd-bin-win-cu12-x64.zip", "size": 563452046,
        "sha256": "fe20366827d357c00797eebb58244dddab7fd9a348d70090c3871004c320f38d"},
    "WIN_VULKAN": {"name": "sd-master-c7e2aaa-bin-win-vulkan-x64.zip", "size": 32495124,
        "sha256": "8b31f34fa08a62908a6fc533cbb490cf32d44baf63d07ec40baabce373d4285d"},
}
_engine_job: dict = {"running": False, "error": None}


def _engine_assets() -> list[dict]:
    """The release files for this computer, or none when it has to build the engine itself."""
    machine = platform.machine().lower()
    if platform.system() == "Darwin" and machine == "arm64":
        return [_ENGINE_ASSETS["MAC"]]
    if platform.system() == "Windows" and machine in ("amd64", "x86_64"):
        if shutil.which("nvidia-smi"):
            return [_ENGINE_ASSETS["WIN_CUDA"], _ENGINE_ASSETS["WIN_CUDART"]]
        return [_ENGINE_ASSETS["WIN_VULKAN"]]
    return []


def _prebuilt_cli() -> Optional[str]:
    name = "sd-cli.exe" if platform.system() == "Windows" else "sd-cli"
    found = PREBUILT_DIR / name
    return str(found) if found.is_file() else None


def engine_status() -> dict:
    assets = _engine_assets()
    done = 0
    for asset in assets:
        target = PREBUILT_DIR / "download" / asset["name"]
        part = target.with_name(target.name + ".part")
        done += asset["size"] if target.is_file() else part.stat().st_size if part.is_file() else 0
    installing = bool(_engine_job["running"])
    return {"installed": bool(video_engine()), "installable": bool(assets), "installing": installing,
            "error": _engine_job["error"], "done_bytes": done, "total_bytes": sum(a["size"] for a in assets),
            "ffmpeg": bool(shutil.which("ffmpeg"))}


def _unzip(archive: Path, folder: Path) -> None:
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (folder / member.filename).resolve()
            if folder.resolve() not in target.parents and target != folder.resolve():
                raise ProviderError("The engine download is damaged. Try again.")
        bundle.extractall(folder)


def _install_engine(assets: list[dict]) -> None:
    error = None
    try:
        download = PREBUILT_DIR / "download"
        download.mkdir(parents=True, exist_ok=True)
        for asset in assets:
            url = f"https://github.com/leejet/stable-diffusion.cpp/releases/download/{ENGINE_TAG}/{asset['name']}"
            _get(url, download / asset["name"], asset["size"], asset["sha256"])
        for asset in assets:
            _unzip(download / asset["name"], PREBUILT_DIR)
            (download / asset["name"]).unlink()
        cli = _prebuilt_cli()
        if not cli:
            raise ProviderError("The engine download has no sd-cli. Build it instead: see the README.")
        os.chmod(cli, 0o755)
    except ProviderError as exc:
        error = exc.message
    except (httpx.HTTPError, OSError, zipfile.BadZipFile) as exc:
        log.warning("engine install failed: %s", exc)
        error = "The engine download failed. Check your connection and try again."
    _engine_job.update(running=False, error=error)


def start_engine_install() -> None:
    assets = _engine_assets()
    if not assets:
        raise ProviderError("This computer has to build the engine: see the README.", 400)
    with _download_lock:
        if video_engine() or _engine_job["running"]:
            return
        status_ = engine_status()
        PREBUILT_DIR.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(PREBUILT_DIR).free < status_["total_bytes"] * 2:
            raise ProviderError(f"Not enough disk space: this needs {status_['total_bytes'] * 2 / 1e9:.1f} GB free.", 400)
        _engine_job.update(running=True, error=None)
        threading.Thread(target=_install_engine, args=(assets,), daemon=True).start()


_downloads: dict[str, dict] = {}        # slug -> {"error": str|None, "running": bool}
_download_lock = threading.Lock()
_generating = asyncio.Lock()            # one at a time: a second model would not fit in memory


def video_engine() -> Optional[str]:
    """The stable-diffusion.cpp command line program that makes videos."""
    built = ENGINE_DIR / "build" / "bin" / "sd-cli"
    return (os.environ.get("SD_CLI") or _prebuilt_cli() or (str(built) if built.is_file() else None)
            or shutil.which("sd-cli"))


def _wan2gp(slug: str) -> bool:
    return MODELS[slug].get("engine") == "wan2gp"


def _sonnet(slug: str) -> bool:
    return MODELS[slug].get("engine") == "sonnet"


def installed(slug: str) -> bool:
    if _sonnet(slug):
        return sonnet_adapter.is_set()
    if _wan2gp(slug):
        return wan2gp.is_set()
    if MODELS[slug]["kind"] == "video":
        return bool(video_engine() and shutil.which("ffmpeg"))
    return importlib.util.find_spec("stable_diffusion_cpp") is not None or bool(video_engine())


def is_local(model: object) -> bool:
    return not hosted.HOSTED and str(model or "").startswith("local/")


def _host(slug: str) -> dict:
    """This computer as a host in the model picker. Until the engine is installed it has no price, so the picker
    never chooses it by itself."""
    ready_to_use = installed(slug)
    video = MODELS[slug]["kind"] == "video"
    model = MODELS[slug]
    if _sonnet(slug):
        return {
            "slug": slug, "provider": "Sonnet Studio",
            "modes": model.get("modes", ["text_to_image"]), "price": "Configured via SONNET_STUDIO_URL",
            "price_value": 0 if ready_to_use else None, "end_image": False,
            "ratios": model.get("ratios", ["1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3"]),
            "img_tiers": [], "img_qualities": [], "custom_size": "", "durations": None,
            "ref_max_total_secs": None, "resolutions": [], "res_prices": None, "ref_video_billed": False,
            "default_resolution": None, "img_formats": [], "img_backgrounds": [], "img_format_text_only": False}
    if _wan2gp(slug):
        sizes = model["sizes"]
        return {
            "slug": slug, "provider": "Wan2GP",
            "modes": model.get("modes", ["text_to_video", "image_to_video"]) if video else ["text_to_image"],
            "price": "Free" if ready_to_use else "Free, needs setup", "price_value": 0 if ready_to_use else None,
            "end_image": False, "ratios": list(sizes), "img_tiers": [], "img_qualities": [], "custom_size": "",
            "durations": [5.0] if video else None, "ref_max_total_secs": None,
            "resolutions": ["480p" if model["model_type"] != "ltx2_22B_distilled" else "720p"] if video else [],
            "res_prices": None, "ref_video_billed": False,
            "default_resolution": ("480p" if model["model_type"] != "ltx2_22B_distilled" else "720p") if video else None,
            "img_formats": [], "img_backgrounds": [], "img_format_text_only": False}
    return {
        "slug": slug, "provider": "This computer",
        "modes": model.get("modes", ["text_to_video", "image_to_video"]) if video else ["text_to_image"],
        "price": "Free" if ready_to_use else "Free, needs setup", "price_value": 0 if ready_to_use else None,
        "end_image": video and model.get("end_image", True), "ratios": list(VIDEO_SIZES if video else model.get("sizes", SIZES)),
        "img_tiers": [], "img_qualities": [], "custom_size": "",
        "durations": [float(s) for s in model.get("frames", VIDEO_FRAMES)] if video else None,
        "ref_max_total_secs": None, "resolutions": ["480p"] if video else [], "res_prices": None,
        "ref_video_billed": False, "default_resolution": "480p" if video else None, "img_formats": [],
        "img_backgrounds": [], "img_format_text_only": False}


def add_to_catalog(models: list[dict], kind: str) -> list[dict]:
    """The provider's models with this computer added: first among the hosts once the engine is installed, last
    before that. A model the provider does not have gets its own row."""
    models = list(models)                       # the provider keeps its own list: never change it in place
    for slug, model in MODELS.items():
        if model["kind"] != kind:
            continue
        host = _host(slug)
        at = next((i for i, row in enumerate(models) if row["key"] == model["key"]), None)
        if at is None:
            models.append({"key": model["key"], "label": model["label"], "creator": model["creator"],
                           "providers": [host]})
            continue
        hosts = models[at]["providers"]
        models[at] = {**models[at], "providers": [host, *hosts] if installed(slug) else [*hosts, host]}
    return models


# ── files ────────────────────────────────────────────────────────────────────────────────
def _folder(slug: str) -> Path:
    return MODELS_DIR / slug.split("/", 1)[1]


def _path(slug: str, file: dict) -> Path:
    if not file.get("shared"):
        return _folder(slug) / file["name"]
    shared = MODELS_DIR / "shared" / file["name"]
    if not shared.is_file():        # a copy kept in a model's own folder from before the file was shared is reused
        for kept in MODELS_DIR.glob(f"*/{file['name']}"):
            if kept.stat().st_size == file["size"]:
                return kept
    return shared


def _have(slug: str, file: dict) -> bool:
    """A file gets its final name only after its checksum matched."""
    path = _path(slug, file)
    return path.is_file() and path.stat().st_size == file["size"]


def ready(slug: str) -> bool:
    if slug not in MODELS:
        return False
    if _sonnet(slug):
        return sonnet_adapter.is_set()
    return all(_have(slug, f) for f in MODELS[slug]["files"])


def status(slug: str) -> dict:
    files = MODELS[slug]["files"]
    done = 0
    for file in files:
        path = _path(slug, file)
        part = path.with_name(path.name + ".part")
        done += file["size"] if _have(slug, file) else part.stat().st_size if part.is_file() else 0
    job = _downloads.get(slug) or {}
    if _sonnet(slug):
        configured = sonnet_adapter.is_set()
        return {"slug": slug, "label": MODELS[slug]["label"], "license": MODELS[slug]["license"], "ready": configured,
                "installed": configured, "kind": MODELS[slug]["kind"], "downloading": False, "error": None,
                "done_bytes": 0, "total_bytes": 0, "sonnet": {"url": sonnet_adapter.target()},
                "engine": {"installed": True, "installable": False, "installing": False, "error": None,
                           "done_bytes": 0, "total_bytes": 0, "ffmpeg": True}}
    if _wan2gp(slug):
        return {"slug": slug, "label": MODELS[slug]["label"], "license": MODELS[slug]["license"], "ready": True,
                "installed": wan2gp.is_set(), "kind": MODELS[slug]["kind"], "downloading": False, "error": None,
                "done_bytes": 0, "total_bytes": 0, "wan2gp": {"target": wan2gp.target()},
                "engine": {"installed": True, "installable": False, "installing": False, "error": None,
                           "done_bytes": 0, "total_bytes": 0, "ffmpeg": True}}
    return {"slug": slug, "label": MODELS[slug]["label"], "license": MODELS[slug]["license"], "ready": ready(slug),
            "installed": installed(slug), "kind": MODELS[slug]["kind"],
            "downloading": bool(job.get("running")), "error": job.get("error"), "done_bytes": done,
            "total_bytes": sum(f["size"] for f in files), "engine": engine_status()}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _get(url: str, target: Path, size: int, sha256: str) -> None:
    """Download one file, continuing a partial one. It gets its final name only after its checksum matched."""
    part = target.with_name(target.name + ".part")
    have = part.stat().st_size if part.is_file() else 0
    if have > size:
        part.unlink()
        have = 0
    if have < size:
        headers = {"Range": f"bytes={have}-"} if have else {}
        with httpx.stream("GET", url, headers=headers, follow_redirects=True,
                          timeout=httpx.Timeout(60.0, connect=15.0)) as response:
            response.raise_for_status()
            with part.open("ab" if response.status_code == 206 else "wb") as handle:
                for chunk in response.iter_bytes(1 << 20):
                    handle.write(chunk)
    if part.stat().st_size < size:
        raise ProviderError("The download stopped early. Try again to continue it.")
    if _sha256(part) != sha256:
        part.unlink()
        raise ProviderError("The downloaded file is damaged. Try again.")
    part.replace(target)


def _fetch(slug: str, file: dict) -> None:
    url = f"https://huggingface.co/{file['repo']}/resolve/{file['revision']}/{file['path']}"
    _get(url, _path(slug, file), file["size"], file["sha256"])


def _download(slug: str) -> None:
    error = None
    try:
        for file in MODELS[slug]["files"]:
            if not _have(slug, file):
                _fetch(slug, file)
    except ProviderError as exc:
        error = exc.message
    except (httpx.HTTPError, OSError) as exc:
        log.warning("model download failed: %s", exc)
        error = "The download failed. Check your connection and try again."
    _downloads[slug] = {"running": False, "error": error}


def start_download(slug: str) -> None:
    if slug not in MODELS or not installed(slug):
        raise ProviderError("That local model is not available.", 400)
    with _download_lock:
        if ready(slug) or (_downloads.get(slug) or {}).get("running"):
            return
        for folder in {_path(slug, f).parent for f in MODELS[slug]["files"]}:
            folder.mkdir(parents=True, exist_ok=True)
        state = status(slug)
        needed = state["total_bytes"] - state["done_bytes"]
        if shutil.disk_usage(MODELS_DIR).free < needed + 1_000_000_000:
            raise ProviderError(f"Not enough disk space: this needs {needed / 1e9:.1f} GB free.", 400)
        _downloads[slug] = {"running": True, "error": None}
        threading.Thread(target=_download, args=(slug,), daemon=True).start()


# ── generating ───────────────────────────────────────────────────────────────────────────
def _usable(body: dict, kind: str) -> str:
    slug = str(body.get("model") or "")
    if slug not in MODELS or MODELS[slug]["kind"] != kind:
        raise ProviderError("That local model is not available.", 400)
    if _sonnet(slug):
        if not sonnet_adapter.is_set():
            raise ProviderError("Set SONNET_STUDIO_URL to use Sonnet Studio.", 400)
        return slug
    if _wan2gp(slug):
        if not wan2gp.is_set():
            raise ProviderError("Tell the app where Wan2GP is first: use the box under the prompt.", 400)
        return slug
    if not installed(slug):
        raise ProviderError("Install the local engine first: see Local models in the README.", 400)
    if not ready(slug):
        raise ProviderError("Download this model first.", 400)
    return slug


async def generate_image(body: dict) -> list[Output]:
    """Runs in a separate process, so running out of memory cannot take the app down with it."""
    slug = _usable(body, "image")
    model = MODELS[slug]
    if _sonnet(slug):
        async with _generating:
            return await sonnet_adapter.generate_image(body)
    if body.get("input_references"):
        raise ProviderError("This local model makes pictures from text only.", 400)
    if _wan2gp(slug):
        seed = body.get("seed")
        job = {"prompt": str(body.get("prompt") or ""), "ratio": str(body.get("aspect_ratio")),
               "seed": seed if isinstance(seed, int) else random.randrange(2**31)}
        async with _generating:
            return [await wan2gp.run(slug, job)]
    sizes = model.get("sizes", SIZES)
    width, height = sizes.get(str(body.get("aspect_ratio")), sizes["1:1"])
    try:
        count = max(1, min(int(body.get("n") or 1), 4))
    except (TypeError, ValueError):
        count = 1
    async with _generating:
        with tempfile.TemporaryDirectory() as out:
            if importlib.util.find_spec("stable_diffusion_cpp"):
                pictures = await _image_with_package(slug, body, width, height, count, out)
            else:
                pictures = await _image_with_engine(slug, body, width, height, count, out)
            return [Output(content=p.read_bytes(), content_type="image/png") for p in pictures]


async def _image_with_package(slug: str, body: dict, width: int, height: int, count: int, out: str) -> list[Path]:
    model = MODELS[slug]
    job = {"files": {f["role"]: str(_path(slug, f)) for f in model["files"]},
           "prompt": str(body.get("prompt") or ""), "width": width, "height": height, "count": count,
           "steps": model["steps"], "cfg_scale": model["cfg_scale"], "out": out,
           "sample_method": model.get("sample_method", "default"), "negative": model.get("negative", "")}
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "localgen.worker", cwd=ROOT, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
    try:
        _, stderr = await asyncio.wait_for(process.communicate(json.dumps(job).encode()), timeout=30 * 60)
    except asyncio.TimeoutError as exc:
        raise ProviderError("The local model took too long.") from exc
    finally:
        if process.returncode is None:
            process.kill()
    pictures = sorted(Path(out).glob("*.png"))
    if process.returncode != 0 or len(pictures) != count:
        log.warning("local model failed (exit %s): %s", process.returncode, stderr.decode(errors="replace")[-2000:])
        raise ProviderError("The local model failed. It may have run out of memory: close other apps and try again.")
    return pictures


# the Python package names each file by its argument; the engine program uses these flags
_IMAGE_FLAGS = {"model_path": "-m", "diffusion_model_path": "--diffusion-model", "llm_path": "--llm",
                "vae_path": "--vae"}


async def _image_with_engine(slug: str, body: dict, width: int, height: int, count: int, out: str) -> list[Path]:
    """The engine program, one picture at a time: used when the Python package is not installed (one-click install)."""
    model = MODELS[slug]
    pictures = []
    for number in range(count):
        picture = Path(out) / f"{number}.png"
        command = [video_engine(), "-M", "img_gen"]
        for file in model["files"]:
            command += [_IMAGE_FLAGS[file["role"]], str(_path(slug, file))]
        command += ["-p", str(body.get("prompt") or ""), "-W", str(width), "-H", str(height),
                    "--steps", str(model["steps"]), "--cfg-scale", str(model["cfg_scale"]),
                    "-s", str(random.randrange(2**31)), "--offload-to-cpu", "--diffusion-fa", "--vae-tiling",
                    "-o", str(picture)]
        if model.get("sample_method"):
            command += ["--sampling-method", model["sample_method"]]
        if model.get("negative"):
            command += ["-n", model["negative"]]
        await _run(command, Path(out) / "engine.log")
        if not picture.is_file():
            raise ProviderError("The local model made no picture.")
        pictures.append(picture)
    return pictures


def video_job(body: dict, local_file: Callable[[str], Optional[Path]]) -> dict:
    """Check a video request before it is accepted. `local_file` finds one of this app's own files."""
    slug = _usable(body, "video")
    if body.get("input_references") or body.get("input_video_references") or body.get("input_audio_references"):
        raise ProviderError("This local model takes text, or a first and last frame, not reference files.", 400)
    model = MODELS[slug]
    if _wan2gp(slug):
        if model.get("modes") == ["image_to_video"] and not body.get("start_image_url"):
            raise ProviderError("This model makes a video from a picture: add a start frame.", 400)
        if body.get("end_image_url"):
            raise ProviderError("This local model takes a first frame, not a last frame.", 400)
        image = None
        if body.get("start_image_url"):
            image = local_file(str(body["start_image_url"]))
            if not image:
                raise ProviderError("That picture is not in your library. Add it again.", 400)
        seed = body.get("seed")
        return {"slug": slug, "engine": "wan2gp", "prompt": str(body.get("prompt") or ""),
                "ratio": str(body.get("aspect_ratio")), "image": str(image) if image else None,
                "seed": seed if isinstance(seed, int) else random.randrange(2**31)}
    if model.get("modes") == ["image_to_video"] and not body.get("start_image_url"):
        raise ProviderError("This model makes a video from a picture: add a start frame.", 400)
    if body.get("end_image_url") and not model.get("end_image", True):
        raise ProviderError("This local model takes a first frame, not a last frame.", 400)
    frames = {}
    for flag, field in (("--init-img", "start_image_url"), ("--end-img", "end_image_url")):
        if body.get(field):
            path = local_file(str(body[field]))
            if not path:
                raise ProviderError("That picture is not in your library. Add it again.", 400)
            frames[flag] = str(path)
    try:
        seconds = float(body.get("duration_secs") or 2)
    except (TypeError, ValueError):
        seconds = 2
    seed = body.get("seed")
    return {"slug": slug, "prompt": str(body.get("prompt") or ""), "frames": frames,
            "size": VIDEO_SIZES.get(str(body.get("aspect_ratio")), VIDEO_SIZES["16:9"]),
            "count": model.get("frames", VIDEO_FRAMES)[2 if seconds < 4 else 5],
            "seed": seed if isinstance(seed, int) else random.randrange(2**31)}


def _video_command(job: dict, output: Path) -> list[str]:
    model = MODELS[job["slug"]]
    width, height = job["size"]
    command = [video_engine(), "-M", "vid_gen"]
    for file in model["files"]:
        command += [file["role"], str(_path(job["slug"], file))]
    for flag, path in job["frames"].items():
        command += [flag, path]
    # weights wait in main memory until their turn, so a 24 GB graphics card is enough
    if model.get("negative"):
        command += ["-n", model["negative"]]
    return command + [*model.get("extra", []), "-p", job["prompt"], "-W", str(width), "-H", str(height),
                      "--video-frames", str(job["count"]), "--fps", str(model.get("fps", 24)),
                      "--steps", str(model["steps"]), "--cfg-scale", str(model["cfg_scale"]),
                      "-s", str(job["seed"]), "--rng", "cpu", "--offload-to-cpu", "-o", str(output)]


async def _run(command: list[str], log_file: Path) -> None:
    with log_file.open("wb") as handle:
        process = await asyncio.create_subprocess_exec(*command, stdin=asyncio.subprocess.DEVNULL, stdout=handle,
                                                       stderr=handle)
        try:
            await asyncio.wait_for(process.wait(), timeout=2 * 60 * 60)
        except asyncio.TimeoutError as exc:
            raise ProviderError("The local model took too long.") from exc
        finally:
            if process.returncode is None:
                process.kill()
    if process.returncode != 0:
        log.warning("local video failed (exit %s): %s", process.returncode,
                    log_file.read_bytes()[-2000:].decode(errors="replace"))
        raise ProviderError("The local model failed. It may have run out of memory: close other apps and try again.")


async def generate_video(job: dict) -> Output:
    """One video with sound, as an MP4. Takes minutes, and waits for the generation before it."""
    if job.get("engine") == "wan2gp":
        async with _generating:
            return await wan2gp.run(job["slug"], job)
    async with _generating:
        with tempfile.TemporaryDirectory() as folder:
            raw, mp4 = Path(folder) / "video.avi", Path(folder) / "video.mp4"
            await _run(_video_command(job, raw), Path(folder) / "engine.log")
            if not raw.is_file():
                raise ProviderError("The local model made no video.")
            # the engine writes AVI, which browsers do not play
            await _run([shutil.which("ffmpeg"), "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(mp4)],
                       Path(folder) / "ffmpeg.log")
            return Output(content=mp4.read_bytes(), content_type="video/mp4")
