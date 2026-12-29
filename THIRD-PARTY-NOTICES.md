# Third-Party Open Source Notices / 第三方开源组件声明

Ollama Voice Input incorporates or interacts with the following third-party open-source software components and machine-learning models. Each component remains governed by its respective license.

---

## 1. LGPL Components & Dynamic-Linking Replaceability / LGPL 组件与动态链接可替换说明

Under both the `AGPL-3.0-only` open-source distribution and the Commercial License path, the following LGPL-licensed libraries are **dynamically linked** and kept replaceable by end users (per LGPL-3.0 Section 4(d) / LGPL-2.1 Section 6):

- **Windows / macOS bundles**: Built with PyInstaller `--onedir` and `upx=False`. All LGPL shared libraries (`.dll` / `.dylib`) and Python packages reside in the unpacked `_internal/` directory and can be replaced directly by users with ABI-compatible builds.
- **Linux `.deb` package**: Installs Python dependencies into an independent `/usr/lib/ollama-voice-input/venv` and links system GTK/WebKit libraries dynamically via `python3-gi` / `gir1.2-webkit2-4.1`, allowing standard replacement of LGPL components.

| Component | License | Project URL / Notes |
|---|---|---|
| **PySide6-Essentials** & **shiboken6** (Qt for Python) | LGPL-3.0-only (or GPL-2.0 / GPL-3.0) | <https://doc.qt.io/qtforpython-6/> — Dynamically linked Qt 6 shared libraries |
| **PyAV (`av`)** with bundled **FFmpeg** libraries | BSD-3-Clause (PyAV) / LGPL-2.1-or-later (FFmpeg shared libs in official wheels) | <https://github.com/PyAV-Org/PyAV> / <https://ffmpeg.org/> — Audio decoding (`av.libs/` dynamic libraries replaceable) |
| **pynput** | LGPL-3.0-only | <https://github.com/moses-palmer/pynput> — Cross-platform keyboard/mouse input |
| **python-xlib** (Linux) | LGPL-2.1-or-later | <https://github.com/python-xlib/python-xlib> — X11 protocol binding |
| **WebKit2GTK 4.1** & **GTK 3** (Linux system runtime) | LGPL-2.1-or-later / BSD-2-Clause | <https://webkitgtk.org/> / <https://www.gtk.org/> — Dynamically loaded via system `gir1.2-webkit2-4.1` & `gir1.2-gtk-3.0` |

---

## 2. Permissive Core Dependencies & Bundled Components / 核心宽松许可依赖与随包分发组件

| Component | License | Project URL / Distribution Notes |
|---|---|---|
| **FastAPI** | MIT | <https://fastapi.tiangolo.com/> |
| **Starlette** | BSD-3-Clause | <https://www.starlette.io/> |
| **Pydantic** | MIT | <https://docs.pydantic.dev/> |
| **Uvicorn** | BSD-3-Clause | <https://www.uvicorn.org/> |
| **httpx** | BSD-3-Clause | <https://www.python-httpx.org/> |
| **python-multipart** | Apache-2.0 | <https://github.com/Kludex/python-multipart> |
| **cryptography** | Apache-2.0 OR BSD-3-Clause | <https://cryptography.io/> |
| **Pillow** | MIT-CMU | <https://python-pillow.org/> |
| **NumPy** | BSD-3-Clause | <https://numpy.org/> |
| **sounddevice** & bundled **PortAudio** | MIT | <https://python-sounddevice.readthedocs.io/> / <https://www.portaudio.com/> |
| **mss** | MIT | <https://github.com/BoboTiG/python-mss> |
| **qrcode** | BSD-3-Clause | <https://github.com/lincolnloop/python-qrcode> |
| **evdev** (Linux) | BSD-3-Clause | <https://github.com/gvalkov/python-evdev> |
| **pywebview** (Windows / macOS) | BSD-3-Clause | <https://pywebview.flowrl.com/> |
| **RapidOCR** (`rapidocr`) | Apache-2.0 | <https://github.com/RapidAI/RapidOCR> — Offline OCR engine bundled across Windows / macOS (`_internal/rapidocr/`) and Linux `.deb` venv |
| **PP-OCRv6 Models** (`PP-OCRv6_det_small.onnx`, `PP-OCRv6_rec_small.onnx`, `ch_ppocr_mobile_v2.0_cls_mobile.onnx`) | Apache-2.0 | <https://github.com/PaddlePaddle/PaddleOCR> / <https://github.com/RapidAI/RapidOCR> — Bundled ONNX model weights under `_internal/rapidocr/models/` (originally created by Baidu PaddlePaddle / PaddleOCR and converted & distributed by RapidAI under Apache-2.0; original copyright notices and Apache-2.0 license terms preserved per RapidOCR `MODEL_LICENSES.md`) |
| **ONNX Runtime** (`onnxruntime`) | MIT | <https://github.com/microsoft/onnxruntime> — Local CPU neural inference runtime for RapidOCR |
| **OpenCV (`opencv-python-headless`)** | Apache-2.0 | <https://github.com/opencv/opencv-python> — Image array & geometric transforms for OCR |
| **Shapely** | BSD-3-Clause | <https://github.com/shapely/shapely> — Planar polygon operations for OCR text box post-processing |
| **Pyclipper** | MIT | <https://github.com/fonttools/pyclipper> — Polygon unclipping for DBNet text detection boxes |
| **OmegaConf** | BSD-3-Clause | <https://github.com/omry/omegaconf> — Structured YAML configuration loader used by RapidOCR |
| **CTranslate2** (`ctranslate2`) | MIT | <https://github.com/OpenNMT/CTranslate2> — INT8 local neural machine translation runtime |
| **SentencePiece** (`sentencepiece`) | Apache-2.0 | <https://github.com/google/sentencepiece> — Subword tokenizer for local NMT models |

---

## 3. On-Demand Downloaded Runtimes & Models / 按需下载运行环境与模型

The following components are **not embedded inside this repository or installer binaries**; they are downloaded on demand into the user's data directory when the user triggers setup or model download:

| Component | License | Project URL / Attribution & Notes |
|---|---|---|
| **Argos Translate / Helsinki-NLP OPUS-MT (`en_zh` & `zh_en`)** | **CC-BY 4.0** (<https://creativecommons.org/licenses/by/4.0/>) | SHA256-verified `.argosmodel` archives downloaded on demand into user data directory `models/nmt/` (unused `stanza/` sub-archive excluded at extraction time). **Attribution**: Original neural machine translation models trained by Helsinki-NLP / OPUS-MT — *Jörg Tiedemann and Santhosh Thottingal, "OPUS-MT — Building open translation services for the World", Proceedings of the 22nd Annual Conference of the European Association for Machine Translation (EAMT 2020), pp. 479–480* (<https://github.com/Helsinki-NLP/Opus-MT>); converted and packaged for CTranslate2 by Argos Open Tech / Argos Translate (<https://github.com/argosopentech/argos-translate>, <https://argos-net.com/>). Licensed under Creative Commons Attribution 4.0 International (CC-BY 4.0). |
| **Ollama** | MIT | <https://github.com/ollama/ollama> — Downloaded on demand into user data directory |
| **uv** | Apache-2.0 OR MIT | <https://github.com/astral-sh/uv> — Downloaded on demand into user data directory |
| **Qwen3-ASR** (model & runtime) | Apache-2.0 | <https://github.com/QwenLM/Qwen3-ASR> — Downloaded on demand into isolated ASR venv |

Full texts of standard licenses (`LGPL-3.0`, `LGPL-2.1`, `Apache-2.0`, `MIT`, `BSD-3-Clause`, `BSD-2-Clause`, `CC-BY-4.0`) are available from <https://opensource.org/licenses/>, <https://www.gnu.org/licenses/>, and <https://creativecommons.org/licenses/by/4.0/> (and on Debian/Ubuntu systems under `/usr/share/common-licenses/`).
