"""IndicTrans2 (Kannada → English) on onnxruntime — no torch, no gated license.

IndicTrans2 was trained on a Devanagari-unified vocabulary, so Kannada is
transliterated to Devanagari before tokenisation. `indic-transliteration` does
that in pure Python, which keeps this path independent of torch and of
IndicTransToolkit (whose Cython build is blocked by some Windows policies).
"""
from __future__ import annotations

import json
import threading
import time
import unicodedata

from .huggingface import model_directory
from .ocr import contains_kannada

MT_FILES = ["*.json", "*.onnx", "*.onnx.data", "*.model", "*.txt"]
ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u200e\u200f\ufeff"), None)


class IndicTransONNXTranslator:
    provides = "IndicTrans2 200M"

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.lock = threading.RLock()
        self.ready = threading.Event()
        self.error: str | None = None
        self.cache: dict[str, str] = {}
        self.sessions = None

    # -- loading ------------------------------------------------------------ #

    def load(self) -> None:
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
            from indic_transliteration import sanscript

            folder = model_directory(self.model_name, MT_FILES)
            self.sanscript = sanscript
            self.src_tokenizer = Tokenizer.from_file(str(folder / "tokenizer_src.json"))
            self.tgt_tokenizer = Tokenizer.from_file(str(folder / "tokenizer_tgt.json"))
            self.meta = json.loads((folder / "tokenizer_meta.json").read_text(encoding="utf-8"))
            generation = json.loads((folder / "generation_config.json").read_text(encoding="utf-8"))

            providers = ["CPUExecutionProvider"]
            self.encoder = ort.InferenceSession(str(folder / "encoder_model.onnx"), providers=providers)
            self.decoder = ort.InferenceSession(str(folder / "decoder_model.onnx"), providers=providers)
            self.decoder_past = ort.InferenceSession(
                str(folder / "decoder_with_past_model.onnx"), providers=providers
            )
            self.layers = (len(self.decoder.get_outputs()) - 1) // 4
            self.start_id = int(generation.get("decoder_start_token_id", 2))
            self.eos_id = int(generation.get("eos_token_id", 2))
            self.sessions = True
        except Exception as exc:  # noqa: BLE001 - reported through /api/status
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self.ready.set()

    # -- translation -------------------------------------------------------- #

    def translate(self, texts: list[str]) -> tuple[list[str], int]:
        start = time.perf_counter()
        if not texts:
            return [], 0
        self.ready.wait()
        if self.error or not self.sessions:
            raise RuntimeError(f"Translation model unavailable: {self.error}")

        translations = []
        for text in texts:
            parts = [part.strip() for part in text.split("\n") if part.strip()]
            translated = [self._translate_segment(part) for part in parts]
            translations.append(" ".join(item for item in translated if item).strip())
        return translations, round((time.perf_counter() - start) * 1000)

    def _translate_segment(self, segment: str) -> str:
        segment = _clean(segment)
        if not segment:
            return ""
        # English or numbers only: nothing to translate, keep it intact.
        if not contains_kannada(segment):
            return segment
        if segment in self.cache:
            return self.cache[segment]

        from indic_transliteration.sanscript import transliterate

        devanagari = transliterate(segment, self.sanscript.KANNADA, self.sanscript.DEVANAGARI)
        with self.lock:
            english = self._greedy(f"kan_Knda eng_Latn {devanagari}")
        self.cache[segment] = english
        if len(self.cache) > 4096:
            for key in list(self.cache)[:1024]:
                self.cache.pop(key, None)
        return english

    def _greedy(self, prefixed: str, max_new_tokens: int = 96) -> str:
        import numpy as np

        encoded = self.src_tokenizer.encode(prefixed)
        input_ids = np.array(
            [[i if i < self.meta["src_dict_size"] else self.meta["unk_id"] for i in encoded.ids]],
            dtype=np.int64,
        )
        attention = np.array([encoded.attention_mask], dtype=np.int64)
        hidden = self.encoder.run(
            ["last_hidden_state"], {"input_ids": input_ids, "attention_mask": attention}
        )[0]

        ids = [self.start_id]
        current = np.array([[self.start_id]], dtype=np.int64)
        past = None
        for step in range(max_new_tokens):
            if step == 0:
                output = self.decoder.run(
                    None,
                    {
                        "input_ids": current,
                        "encoder_hidden_states": hidden,
                        "encoder_attention_mask": attention,
                    },
                )
            else:
                output = self.decoder_past.run(
                    None,
                    {"input_ids": current, "encoder_attention_mask": attention, **_past(past, self.layers)},
                )
            logits = output[0]
            past = list(output[1:])
            next_id = int(np.argmax(logits[0, -1, :]))
            if next_id == self.eos_id:
                break
            ids.append(next_id)
            current = np.array([[next_id]], dtype=np.int64)

        safe = [i if i < self.meta["tgt_dict_size"] else self.meta["unk_id"] for i in ids]
        text = self.tgt_tokenizer.decode(safe, skip_special_tokens=True)
        return " ".join(text.split())


def _past(outputs, layers: int) -> dict:
    feed = {}
    for layer in range(layers):
        base = layer * 4
        feed[f"past_key_values.{layer}.decoder.key"] = outputs[base]
        feed[f"past_key_values.{layer}.decoder.value"] = outputs[base + 1]
        feed[f"past_key_values.{layer}.encoder.key"] = outputs[base + 2]
        feed[f"past_key_values.{layer}.encoder.value"] = outputs[base + 3]
    return feed


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(ZERO_WIDTH)
    return " ".join(text.split())
