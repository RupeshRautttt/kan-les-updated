"""Thread-safe, batched Kannada→English translation with an in-memory cache."""
from __future__ import annotations
import threading
import time

from .huggingface import auth_kwargs


class NLLBTranslator:
    """NLLB-200 sentence-to-sentence translator (Kannada → English)."""

    provides = "NLLB-200"

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.lock = threading.RLock()
        self.ready = threading.Event()
        self.error: str | None = None
        self.tokenizer = self.model = self.device = None
        self.cache: dict[str, str] = {}

    def load(self) -> None:
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            authentication = auth_kwargs()
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            torch.set_num_threads(max(1, torch.get_num_threads()))
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, src_lang="kan_Knda", **authentication
            )
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name, torch_dtype=dtype, **authentication
            ).to(self.device)
            self.model.eval()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self.ready.set()

    def translate(self, texts: list[str]) -> tuple[list[str], int]:
        start = time.perf_counter()
        if not texts:
            return [], 0
        self.ready.wait()
        if self.error or self.model is None:
            raise RuntimeError(f"Translation model unavailable: {self.error}")

        # Translate line by line: short segments translate more accurately than a
        # whole stanza and keep the Kannada/English line pairing intact.
        segments = [part.strip() for text in texts for part in text.split("\n") if part.strip()]
        if not segments:
            return ["" for _ in texts], 0

        missing = [segment for segment in dict.fromkeys(segments) if segment not in self.cache]
        if missing:
            with self.lock:
                target = self.tokenizer.convert_tokens_to_ids("eng_Latn")
                for chunk in _chunks(missing, 16):
                    encoded = self.tokenizer(
                        chunk, return_tensors="pt", padding=True, truncation=True, max_length=256
                    ).to(self.device)
                    output = self.model.generate(
                        **encoded,
                        forced_bos_token_id=target,
                        num_beams=4,
                        max_new_tokens=192,
                    )
                    for source, result in zip(
                        chunk, self.tokenizer.batch_decode(output, skip_special_tokens=True)
                    ):
                        self.cache[source] = " ".join(result.split())
                # Bound memory in a long-running live session.
                if len(self.cache) > 4096:
                    for key in list(self.cache)[:1024]:
                        self.cache.pop(key, None)

        translations = []
        for text in texts:
            parts = [part.strip() for part in text.split("\n") if part.strip()]
            translations.append(" ".join(self.cache.get(part, "") for part in parts).strip())
        return translations, round((time.perf_counter() - start) * 1000)


class IndicTrans2Translator(NLLBTranslator):
    """AI4Bharat IndicTrans2 adapter with the same service interface and cache."""

    provides = "IndicTrans2"

    def load(self) -> None:
        try:
            import torch
            from IndicTransToolkit import IndicProcessor
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            authentication = auth_kwargs()
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.processor = IndicProcessor(inference=True)
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=True, **authentication
            )
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype=dtype,
                **authentication,
            ).to(self.device)
            self.model.eval()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self.ready.set()

    def translate(self, texts: list[str]) -> tuple[list[str], int]:
        start = time.perf_counter()
        if not texts:
            return [], 0
        self.ready.wait()
        if self.error or self.model is None:
            raise RuntimeError(f"Translation model unavailable: {self.error}")
        segments = [part.strip() for text in texts for part in text.split("\n") if part.strip()]
        if not segments:
            return ["" for _ in texts], 0
        missing = [segment for segment in dict.fromkeys(segments) if segment not in self.cache]
        if missing:
            with self.lock:
                batch = self.processor.preprocess_batch(
                    missing, src_lang="kan_Knda", tgt_lang="eng_Latn"
                )
                encoded = self.tokenizer(
                    batch, return_tensors="pt", padding=True, truncation=True, max_length=256
                ).to(self.device)
                output = self.model.generate(**encoded, num_beams=4, max_new_tokens=192)
                decoded = self.tokenizer.batch_decode(
                    output, skip_special_tokens=True, clean_up_tokenization_spaces=True
                )
                decoded = self.processor.postprocess_batch(decoded, lang="eng_Latn")
                self.cache.update(dict(zip(missing, decoded)))
        translations = []
        for text in texts:
            parts = [part.strip() for part in text.split("\n") if part.strip()]
            translations.append(" ".join(self.cache.get(part, "") for part in parts).strip())
        return translations, round((time.perf_counter() - start) * 1000)


def _chunks(items: list[str], size: int):
    for index in range(0, len(items), size):
        yield items[index:index + size]


def build_translator(model_name: str):
    """Pick an adapter from the model name.

    The default is the ONNX IndicTrans2 bundle: 258 MB, MIT licensed, ungated and
    roughly a second per passage on CPU.
    """
    from .indictrans_onnx import IndicTransONNXTranslator

    name = model_name.lower()
    if "onnx" in name:
        return IndicTransONNXTranslator(model_name)
    if "indictrans2" in name:
        return IndicTrans2Translator(model_name)
    return NLLBTranslator(model_name)
