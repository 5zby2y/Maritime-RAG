from __future__ import annotations


import logging
import re
from dataclasses import dataclass
import gc
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import Any

import pymupdf

@dataclass
class OCRConfig:
    # PaddleOCR: ch / en / japan / ...
    language: str = "ch"
    dpi: int = 220
    min_confidence: float = 35.0


@dataclass
class OCRResult:
    source: str  # full_page
    image_index: int | None
    bbox: tuple[float, float, float, float]
    text: str
    mean_confidence: float
    dpi: int


class OCRUnavailableError(RuntimeError):
    pass


def pixmap_to_pil(pixmap: pymupdf.Pixmap):
    try:
        from PIL import Image
    except ImportError as exc:
        raise OCRUnavailableError(
            "缺少 Pillow。请执行: python -m pip install pillow"
        ) from exc

    # Work directly with pixels rather than PNG encoding and decoding.
    if pixmap.colorspace is None:
        return Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples).convert("RGB")
    if pixmap.colorspace.n != 3:
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pixmap)
    mode = "RGBA" if pixmap.alpha else "RGB"
    return Image.frombytes(mode, (pixmap.width, pixmap.height), pixmap.samples).convert("RGB")


def render_page_to_pil(
    page: pymupdf.Page,
    *,
    dpi: int,
    clip: pymupdf.Rect | None = None,
):
    scale = dpi / 72.0
    pixmap = page.get_pixmap(
        matrix=pymupdf.Matrix(scale, scale),
        clip=clip,
        alpha=False,
    )
    return pixmap_to_pil(pixmap)


def normalize_ocr_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\u00A0]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    lines = [
        line.strip()
        for line in text.splitlines()
    ]

    return "\n".join(
        line
        for line in lines
        if line
    ).strip()


def printable_ratio(text: str) -> float:
    """Return ratio of printable characters in OCR text."""
    if not text:
        return 0.0
    printable = sum(
        1
        for char in text
        if char.isprintable() or char in "\n\t"
    )
    return printable / max(len(text), 1)


def is_ocr_result_acceptable(
    result: OCRResult | None,
    *,
    min_chars: int = 40,
    min_confidence: float = 50.0,
    min_printable_ratio: float = 0.85,
) -> bool:
    """Quality gate for PaddleOCR results used by the smart PDF router."""
    if result is None:
        return False

    text = (result.text or "").strip()
    if len(text) < min_chars:
        return False

    if result.mean_confidence < min_confidence:
        return False

    return printable_ratio(text) >= min_printable_ratio


logger = logging.getLogger("maritime_rag.image_ocr_paddle")


def _install_local_only_stubs() -> list[str]:
    """Temporarily stub optional online model hubs during PaddleOCR import.

    PaddleOCR 3.x imports PaddleX, which can eagerly import ModelScope,
    HuggingFace/Transformers and PyTorch even when OCR models are already local.
    The stubs are removed immediately after importing PaddleOCR so later BGE /
    sentence-transformers code can import the real packages normally.
    """
    inserted: list[str] = []

    def put(name: str, module: types.ModuleType) -> None:
        if name not in sys.modules:
            sys.modules[name] = module
            inserted.append(name)

    def offline_download(*args, **kwargs):
        raise RuntimeError(
            "PaddleOCR 当前为 local_only=True，本地模型缺失时不允许在线下载。"
        )

    hf = types.ModuleType("huggingface_hub")
    hf.__path__ = []

    class HFLogging:
        @staticmethod
        def set_verbosity_error():
            return None

    hf.logging = HFLogging()
    hf.snapshot_download = offline_download

    hf_utils = types.ModuleType("huggingface_hub.utils")

    class RepositoryNotFoundError(Exception):
        pass

    class EntryNotFoundError(Exception):
        pass

    class RevisionNotFoundError(Exception):
        pass

    class HfHubHTTPError(Exception):
        pass

    hf_utils.RepositoryNotFoundError = RepositoryNotFoundError
    hf_utils.EntryNotFoundError = EntryNotFoundError
    hf_utils.RevisionNotFoundError = RevisionNotFoundError
    hf_utils.HfHubHTTPError = HfHubHTTPError
    hf.utils = hf_utils

    put("huggingface_hub", hf)
    put("huggingface_hub.utils", hf_utils)

    modelscope = types.ModuleType("modelscope")
    modelscope.snapshot_download = offline_download
    put("modelscope", modelscope)

    aistudio = types.ModuleType("aistudio_sdk")
    aistudio.__path__ = []
    ai_errors = types.ModuleType("aistudio_sdk.errors")

    class NotExistError(Exception):
        pass

    ai_errors.NotExistError = NotExistError
    ai_snapshot = types.ModuleType("aistudio_sdk.snapshot_download")
    ai_snapshot.snapshot_download = offline_download

    put("aistudio_sdk", aistudio)
    put("aistudio_sdk.errors", ai_errors)
    put("aistudio_sdk.snapshot_download", ai_snapshot)

    return inserted


def _remove_local_only_stubs(inserted: list[str]) -> None:
    for name in reversed(inserted):
        sys.modules.pop(name, None)


class PaddleOCREngine:
    """Local PaddleOCR backend with fast local-only startup.

    Default behavior for PaddleOCR 3.x:
      * use local PP-OCRv6 medium detection + recognition models;
      * avoid eager online model-hub imports during first PaddleOCR import;
      * keep one model instance alive when reused by OCRManager.

    Set ``local_only=False`` to restore normal PaddleOCR/PaddleX model-source
    behavior.
    """

    name = "paddleocr"

    def __init__(
        self,
        config: OCRConfig | None = None,
        *,
        device: str | None = None,
        engine: str = "paddle",
        enable_hpi: bool = False,
        detection_model: str | None = None,
        recognition_model: str | None = None,
        recognition_batch_size: int | None = 1,
        detection_limit_side_len: int = 960,
        max_input_side: int = 1920,
        local_only: bool = True,
        model_root: str | Path | None = None,
        detection_model_dir: str | Path | None = None,
        recognition_model_dir: str | Path | None = None,
    ) -> None:
        self.config = config or OCRConfig()
        self.device = device
        self.engine = engine
        self.enable_hpi = enable_hpi
        self.local_only = local_only
        if detection_limit_side_len < 32 or max_input_side < 32:
            raise ValueError("OCR 输入尺寸限制必须至少为 32")
        self.detection_limit_side_len = detection_limit_side_len
        self.max_input_side = max_input_side

        if local_only:
            detection_model = detection_model or "PP-OCRv6_medium_det"
            recognition_model = recognition_model or "PP-OCRv6_medium_rec"

        root = (
            Path(model_root).expanduser()
            if model_root is not None
            else Path.home() / ".paddlex" / "official_models"
        )

        det_dir = (
            Path(detection_model_dir).expanduser()
            if detection_model_dir is not None
            else root / (detection_model or "PP-OCRv6_medium_det")
        )
        rec_dir = (
            Path(recognition_model_dir).expanduser()
            if recognition_model_dir is not None
            else root / (recognition_model or "PP-OCRv6_medium_rec")
        )

        if local_only:
            missing = [str(path) for path in (det_dir, rec_dir) if not path.is_dir()]
            if missing:
                raise OCRUnavailableError(
                    "PaddleOCR local_only 模式缺少本地模型目录: "
                    + "; ".join(missing)
                )

        import_started = perf_counter()
        inserted: list[str] = []
        try:
            if local_only and "paddleocr" not in sys.modules:
                inserted = _install_local_only_stubs()
            import paddleocr
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise OCRUnavailableError(
                "未找到 PaddleOCR。请在当前虚拟环境安装 paddleocr "
                "以及对应的 paddlepaddle/paddlepaddle-gpu。"
            ) from exc
        finally:
            if inserted:
                _remove_local_only_stubs(inserted)

        import_elapsed = perf_counter() - import_started
        self.version = getattr(
            paddleocr,
            "__version__",
            getattr(paddleocr, "VERSION", "unknown"),
        )

        lang = self._normalize_language(self.config.language)

        kwargs: dict[str, Any] = {
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "text_det_limit_side_len": detection_limit_side_len,
            "text_det_limit_type": "max",
        }
        if not detection_model and not recognition_model and not local_only:
            kwargs["lang"] = lang

        if engine:
            kwargs["engine"] = engine
        if device:
            kwargs["device"] = device
        if enable_hpi:
            kwargs["enable_hpi"] = True

        if detection_model:
            kwargs["text_detection_model_name"] = detection_model
        if recognition_model:
            kwargs["text_recognition_model_name"] = recognition_model

        if local_only:
            kwargs["text_detection_model_dir"] = str(det_dir.resolve())
            kwargs["text_recognition_model_dir"] = str(rec_dir.resolve())

        recognition_batch_size = 1 if recognition_batch_size is None else recognition_batch_size
        if recognition_batch_size is not None:
            if recognition_batch_size < 1:
                raise ValueError("recognition_batch_size 必须大于 0")
            kwargs["text_recognition_batch_size"] = recognition_batch_size

        init_started = perf_counter()
        # Model construction, warmup and every prediction use this one worker.
        # Moving CUDA predictors between warmup and main threads can retain
        # additional per-thread workspaces on small GPUs.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="paddle-inference")
        self._closed = False
        self._model_kwargs = kwargs.copy()
        self._model_factory = PaddleOCR
        try:
            self.model = self._executor.submit(PaddleOCR, **kwargs).result()

        except Exception as exc:
            self._executor.shutdown(wait=True)
            raise OCRUnavailableError(f"PaddleOCR 初始化失败: {exc}") from exc

        logger.info(
            "PaddleOCR 初始化完成 | version=%s | local_only=%s | "
            "import=%.3fs | model=%.3fs | det=%s | rec=%s",
            self.version,
            local_only,
            import_elapsed,
            perf_counter() - init_started,
            det_dir if local_only else detection_model,
            rec_dir if local_only else recognition_model,
        )
        logger.info("OCR 显存限制 | det_max_side=%s | input_max_side=%s | rec_batch=%s",
                    detection_limit_side_len, max_input_side, recognition_batch_size)

    @staticmethod
    def _normalize_language(language: str) -> str:
        raw = (language or "ch").strip().lower()

        aliases = {
            "eng": "en",
            "english": "en",
            "chi_sim": "ch",
            "zh": "ch",
            "zh-cn": "ch",
            "chinese": "ch",
            "jpn": "japan",
            "ja": "japan",
        }

        # Tesseract-style "eng+chi_sim" -> Chinese+English model.
        if "+" in raw:
            parts = {
                aliases.get(
                    part.strip(),
                    part.strip(),
                )
                for part in raw.split("+")
            }

            if "ch" in parts:
                return "ch"

            if "en" in parts:
                return "en"

        return aliases.get(raw, raw)

    def _predict_v3(
        self,
        image_input: Any,
    ) -> tuple[str, float]:
        try:
            result = self.model.predict(
                image_input
            )
        except Exception as exc:
            raise RuntimeError(
                f"PaddleOCR predict 失败: {exc}"
            ) from exc

        return self._normalize_v3_results(result)

    def _normalize_v3_results(self, result: Any) -> tuple[str, float]:
        lines: list[str] = []
        confidences: list[float] = []

        for res in result:
            try:
                texts = res["rec_texts"]
                scores = res["rec_scores"]
            except Exception:
                # Some result wrappers expose a JSON/dict representation.
                payload = getattr(res, "json", None)

                if callable(payload):
                    payload = payload()

                if isinstance(payload, dict):
                    payload = payload.get(
                        "res",
                        payload,
                    )

                    texts = payload.get(
                        "rec_texts",
                        [],
                    )

                    scores = payload.get(
                        "rec_scores",
                        [],
                    )
                else:
                    texts = []
                    scores = []

            for index, text in enumerate(texts):
                text = str(text).strip()

                if not text:
                    continue

                try:
                    score = float(
                        scores[index]
                    )
                except Exception:
                    score = 0.0

                score_percent = (
                    score * 100.0
                    if score <= 1.0
                    else score
                )

                if (
                    score_percent
                    < self.config.min_confidence
                ):
                    continue

                lines.append(text)
                confidences.append(
                    score_percent
                )

        text = normalize_ocr_text(
            "\n".join(lines)
        )

        confidence = (
            sum(confidences)
            / len(confidences)
            if confidences
            else 0.0
        )

        return (
            text,
            round(confidence, 2),
        )


    def _ocr_pil(
        self,
        image,
    ) -> tuple[str, float]:
        import numpy as np

        image = image.convert("RGB")
        if max(image.size) > self.max_input_side:
            scale = self.max_input_side / max(image.size)
            from PIL import Image
            image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
        # Paddle's file reader produces BGR pixels. Pass identical pixels
        # directly, avoiding temporary PNG encoding, disk IO and decoding.
        image_input = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
        return self._executor.submit(self._predict_with_recovery, image_input).result()

    @staticmethod
    def _is_gpu_oom(exc: Exception) -> bool:
        message = str(exc).lower()
        return any(token in message for token in (
            "out of memory", "resourceexhaustederror", "cuda_error_out_of_memory",
            "cuda out of memory", "cannot allocate",
        ))

    @staticmethod
    def _clear_cuda_cache() -> None:
        gc.collect()
        paddle = sys.modules.get("paddle")
        if paddle is not None:
            try:
                paddle.device.cuda.empty_cache()
            except Exception:
                logger.debug("CUDA 缓存清理不可用", exc_info=True)

    def _predict_with_recovery(self, image_input: Any) -> tuple[str, float]:
        """Runs only on the model worker; retry GPU OOM, then keep using CPU."""
        import numpy as np
        from PIL import Image

        def predict(array):
            return self._predict_v3(array)

        try:
            return predict(image_input)
        except Exception as exc:
            if not self._is_gpu_oom(exc) or not str(self.device).lower().startswith("gpu"):
                raise
            logger.warning("GPU 显存不足，缩小输入后重试 | %s", exc)

        # Leave the except block before releasing cached tensors so the exception
        # traceback does not keep failed inference buffers alive.
        self._clear_cuda_cache()
        longest = max(image_input.shape[:2])
        retry_limit = max(32, min(736, self.detection_limit_side_len, longest - 1))
        scale = retry_limit / longest
        rgb = Image.fromarray(image_input[:, :, ::-1])
        rgb = rgb.resize((max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))), Image.Resampling.LANCZOS)
        reduced = np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1])
        try:
            # Ensure the detector cannot upscale the retry input.
            result = self.model.predict(reduced, text_det_limit_side_len=retry_limit, text_det_limit_type="max")
            return self._normalize_v3_results(result)
        except Exception as exc:
            if not self._is_gpu_oom(exc):
                raise
            logger.warning("缩小输入后仍显存不足，释放 GPU 模型并切换 CPU")

        self.model = None
        self._clear_cuda_cache()
        cpu_kwargs = self._model_kwargs.copy()
        cpu_kwargs["device"] = "cpu"
        self.model = self._model_factory(**cpu_kwargs)
        self.device = "cpu"
        self._model_kwargs = cpu_kwargs
        logger.info("PaddleOCR 已切换 CPU，当前页及后续页面使用 CPU")
        return predict(image_input)

    def close(self) -> None:
        """Release native predictors on their owning worker before batch exit."""
        if self._closed:
            return
        def release():
            self.model = None
            self._clear_cuda_cache()
        try:
            self._executor.submit(release).result()
        finally:
            self._executor.shutdown(wait=True)
            self._closed = True

    def warmup(self) -> None:
        """Exercise detection and recognition once before any real OCR page."""
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (640, 192), "white")
        draw = ImageDraw.Draw(image)
        draw.text((24, 40), "Maritime OCR warmup 0123456789", fill="black", font_size=24)
        draw.text((24, 90), "Vessel trajectory and port information", fill="black", font_size=24)
        started_at = perf_counter()
        self._ocr_pil(image)  # Fully consumes predict()'s lazy result iterator.
        logger.info("PaddleOCR 试推理预热完成 | elapsed=%.3fs", perf_counter() - started_at)

    def ocr_full_page(
        self,
        page: pymupdf.Page,
    ) -> OCRResult | None:
        image = render_page_to_pil(
            page,
            dpi=self.config.dpi,
        )

        text, confidence = (
            self._ocr_pil(image)
        )

        if not text:
            return None

        rect = page.rect

        return OCRResult(
            source="full_page",
            image_index=None,
            bbox=(
                round(float(rect.x0), 2),
                round(float(rect.y0), 2),
                round(float(rect.x1), 2),
                round(float(rect.y1), 2),
            ),
            text=text,
            mean_confidence=confidence,
            dpi=self.config.dpi,
        )

