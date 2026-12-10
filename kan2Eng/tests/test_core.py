from kannada_lens.ocr import contains_kannada, merge_words


def test_kannada_filter():
    assert contains_kannada("ಬೆಂಗಳೂರು")
    assert not contains_kannada("Bengaluru")


def test_words_merge_and_noise_is_removed():
    words = [
        {"text": "ಬೆಂಗಳೂರು", "confidence": 90.0, "box": (10, 10, 80, 30)},
        {"text": "ನಗರ", "confidence": 80.0, "box": (98, 12, 42, 28)},
        {"text": "ಅ", "confidence": 20.0, "box": (10, 90, 10, 20)},
    ]
    lines = merge_words(words, 35)
    assert len(lines) == 1
    assert lines[0].text == "ಬೆಂಗಳೂರು ನಗರ"
    assert lines[0].confidence == 85.0
