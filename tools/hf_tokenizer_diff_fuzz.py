#!/usr/bin/env python3
"""Differential-fuzz oracle generating real HF `tokenizers` JSONs + reference IDs/decodes.

Used by `tests/external_oracle.rs` to verify Tachibana's pure-Rust `HfJsonTokenizer`
against official HuggingFace `tokenizers` (Rust) on an ugly adversarial corpus across
ByteLevel BPE, Metaspace Unigram, and WordPiece models.
"""

import argparse
import json
from pathlib import Path

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers


UGLY_CORPUS = [
    "",
    " ",
    "   ",
    "\n",
    "\t\r\n",
    "a",
    "Hello, world!",
    "  leading and trailing spaces  ",
    "multiple   internal    spaces",
    "Present day, present time. HAHAHAHA!",
    "contractions: don't, I'll, we've, she's, it's, wouldn't've",
    "numbers: 0 1 42 3.14159 -999 0xDEAD 1,000,000",
    "punct: !@#$%^&*()_+-=[]{}|;':\",./<>?~`",
    "code: fn main() { println!(\"hello\\nworld\"); }",
    "json: {\"key\": [1, true, null, \"val\"]}",
    "hello<|im_end|>world",
    "<|im_start|>system\nYou are Lain.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>",
    "<|im_start|><|im_end|><|im_start|>",
    "prefix<|im_start|>middle<|im_end|>suffix",
    "café naïve résumé über façade",
    "日本語テスト：岩倉玲音はワイヤードに接続している。",
    "한국어 테스트 및 中文测试",
    "Кириллица и Ελληνικά",
    "emoji: ✨🚀🦀👩‍💻🔥💯",
    "mixed: Lain64_v2 → [N64] 100% — 'wired'…",
    "repeated: " + "ab" * 40,
    "long_word: " + "supercalifragilisticexpialidocious" * 4,
    "newlines:\nline1\n\nline2\n   indented\n",
]

TRAINING_TEXTS = [
    "Present day, present time. HAHAHAHA! Hello, world! You are Lain in the Wired.",
    "The quick brown fox jumps over the lazy dog 0123456789.",
    "fn main() { println!(\"hello world\"); } let x = 42; if a == b { return true; }",
    "don't I'll we've she's it's leading and trailing spaces multiple internal spaces",
    "café naïve résumé über façade 日本語テスト 岩倉玲音 한국어 中文 Кириллица",
    "supercalifragilisticexpialidocious system user assistant prefix middle suffix",
] * 12


def build_bytelevel_bpe() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=340, min_frequency=2, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(TRAINING_TEXTS, trainer=trainer)
    tok.add_special_tokens([AddedToken("<|im_start|>", special=True), AddedToken("<|im_end|>", special=True)])
    return tok


def build_metaspace_unigram() -> Tokenizer:
    tok = Tokenizer(models.Unigram())
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    trainer = trainers.UnigramTrainer(vocab_size=260, unk_token="<unk>", special_tokens=["<unk>", "<|im_start|>", "<|im_end|>"])
    tok.train_from_iterator(TRAINING_TEXTS, trainer=trainer)
    return tok


def build_wordpiece() -> Tokenizer:
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.decoder = decoders.WordPiece()
    trainer = trainers.WordPieceTrainer(vocab_size=260, min_frequency=2, special_tokens=["[UNK]", "<|im_start|>", "<|im_end|>"])
    tok.train_from_iterator(TRAINING_TEXTS, trainer=trainer)
    return tok


def export_fuzz_suite(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = [
        ("bytelevel_bpe", build_bytelevel_bpe),
        ("metaspace_unigram", build_metaspace_unigram),
        ("wordpiece", build_wordpiece),
    ]
    manifest = {}
    for name, fn in builders:
        tok = fn()
        tok_path = out_dir / f"{name}.tokenizer.json"
        tok.save(str(tok_path))
        cases = []
        for text in UGLY_CORPUS:
            enc = tok.encode(text, add_special_tokens=False)
            dec = tok.decode(enc.ids, skip_special_tokens=False)
            cases.append({"text": text, "ids": list(enc.ids), "decoded": dec})
        manifest[name] = {"tokenizer_json": str(tok_path.name), "cases": cases}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", type=Path, required=True)
    args = ap.parse_args()
    export_fuzz_suite(args.export_dir)


if __name__ == "__main__":
    main()
