"""Segment translation via NLLB-200 (CC-BY-NC — non-commercial)."""

from opendub.transcribe import Segment

MODEL = "facebook/nllb-200-distilled-600M"

# ISO 639-1 -> NLLB FLORES-200 codes, the languages people actually dub between.
# Full list: https://github.com/facebookresearch/flores/blob/main/flores200/README.md
FLORES = {
    "ar": "arb_Arab", "bn": "ben_Beng", "cs": "ces_Latn", "de": "deu_Latn",
    "el": "ell_Grek", "en": "eng_Latn", "es": "spa_Latn", "fa": "pes_Arab",
    "fr": "fra_Latn", "he": "heb_Hebr", "hi": "hin_Deva", "id": "ind_Latn",
    "it": "ita_Latn", "ja": "jpn_Jpan", "ko": "kor_Hang", "nl": "nld_Latn",
    "pl": "pol_Latn", "ps": "pbt_Arab", "pt": "por_Latn", "ro": "ron_Latn",
    "ru": "rus_Cyrl", "sv": "swe_Latn", "sw": "swh_Latn", "tg": "tgk_Cyrl",
    "th": "tha_Thai", "tr": "tur_Latn", "uk": "ukr_Cyrl", "ur": "urd_Arab",
    "uz": "uzn_Latn", "vi": "vie_Latn", "zh": "zho_Hans",
}


def flores_code(lang: str) -> str:
    """Accept ISO 639-1 ('es') or a raw FLORES code ('spa_Latn')."""
    if "_" in lang:
        return lang
    try:
        return FLORES[lang.lower()]
    except KeyError:
        raise ValueError(
            f"Unknown language {lang!r}. Use ISO 639-1 ({', '.join(sorted(FLORES))}) "
            "or a FLORES-200 code like 'spa_Latn'."
        ) from None


def translate(segments: list[Segment], src_lang: str, tgt_lang: str) -> list[Segment]:
    """Translate segment text in place. Timings are never touched."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # lazy: heavy import

    src, tgt = flores_code(src_lang), flores_code(tgt_lang)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, src_lang=src)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)

    texts = [s.text for s in segments]
    batch = 16  # ponytail: fixed batch, tune if OOM on tiny machines
    out: list[str] = []
    for i in range(0, len(texts), batch):
        inputs = tokenizer(texts[i : i + batch], return_tensors="pt", padding=True)
        tokens = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(tgt),
            max_new_tokens=256,
        )
        out.extend(tokenizer.batch_decode(tokens, skip_special_tokens=True))

    for seg, text in zip(segments, out, strict=True):
        seg.text = text
    return segments
