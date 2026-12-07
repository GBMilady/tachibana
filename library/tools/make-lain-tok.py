#!/usr/bin/env python3
"""Build and inspect Lain tokenizers (LNKT v1), and inspect legacy llama2.c tok*.bin files.

LNKT v1 is the format read by src/lain_tok.c; the layout is documented in
src/lain_tok.h. A built vocabulary is laid out as

    [0..32)     the 32 canonical Lain special tokens
    [32..288)   the 256 raw bytes (byte-level BPE alphabet)
    [288..N)    merged pieces, scores -1, -2, ... in merge order

The encode/decode commands mirror the C implementation exactly, so training
data tokenized here matches what the N64 runtime produces.

    make-lain-tok.py build lain4k.lnkt --vocab-size 4096 --from-legacy assets-15m/tok32000.bin
    make-lain-tok.py build lain4k.lnkt --vocab-size 4096 --corpus chat.txt lore.txt
    make-lain-tok.py inspect lain4k.lnkt
    make-lain-tok.py inspect assets/tok512.bin --vocab-size 512
    make-lain-tok.py encode lain4k.lnkt "<mood:blush>hi!"
"""
import argparse
import collections
import math
import re
import struct
import sys
from pathlib import Path

MAGIC = b"LNKT"
VERSION = 1
HEADER_BYTES = 32
MIN_VOCAB, MAX_VOCAB = 64, 65536
MAX_PIECE = 128
FLAG_BYTE_BPE = 1 << 0
FLAG_SPM_SPACE = 1 << 1
PIECE_SPECIAL = 1 << 0
PIECE_CONTROL = 1 << 1
PIECE_BYTE = 1 << 2  # runtime only, never stored

CONTROL = PIECE_SPECIAL | PIECE_CONTROL
# Must match canonical_specials[] in src/lain_tok.c.
CANONICAL_SPECIALS = (
    [(text, CONTROL) for text in ("<|bos|>", "<|eos|>", "<|sys|>", "<|user|>", "<|lain|>", "<|end|>")]
    + [(text, PIECE_SPECIAL) for text in (
        "[U:", "|B:", "|M:", "]",
        "<mem:fact:", "<mem:like:", "<mem:dislike:", "<mem:episode:", "<mem:bond:", "<mem:note:",
        "<mem:name=", "<mem:nick=", "<mem:forget=", "<rel:", "<mood:", "<tool:", ">",
        "|E:", "<ep:")]
    + [(f"<|rsv{i}|>", CONTROL) for i in range(2, 9)]
)
assert len(CANONICAL_SPECIALS) == 32
BYTE_SCORE = -1e9
BYTE_PIECE = re.compile(rb"<0x([0-9A-Fa-f]{2})>")


class Tokenizer:
    """In-memory vocabulary with the same encode/decode rules as src/lain_tok.c."""

    def __init__(self, fmt, flags, bos, eos, special_start, special_count, pieces):
        self.format, self.flags, self.bos, self.eos = fmt, flags, bos, eos
        self.special_start, self.special_count = special_start, special_count
        self.pieces = pieces  # list of (bytes, score, piece_flags)
        lnkt = fmt == "LNKT v1"
        byte_bpe = bool(flags & FLAG_BYTE_BPE)
        self.lookup, self.byte_ids, self.byte_value = {}, {}, {}
        self.match = []
        for index, (text, _, piece_flags) in enumerate(pieces):
            if piece_flags & PIECE_SPECIAL:
                if lnkt:
                    self.match.append(index)
                    continue
            else:
                literal = BYTE_PIECE.fullmatch(text)
                byte = text[0] if byte_bpe and len(text) == 1 else int(literal[1], 16) if literal and not byte_bpe else None
                if byte is not None:
                    self.byte_value[index] = byte
                    self.byte_ids.setdefault(byte, index)
            self.lookup.setdefault(text, index)
        self.match.sort(key=lambda index: (-len(pieces[index][0]), index))
        self.max_piece = max(len(text) for text, _, _ in pieces)

    def match_special(self, data, at):
        for index in self.match:
            if data.startswith(self.pieces[index][0], at):
                return index
        return -1

    def encode(self, text, bos=False, eos=False):
        data = text.encode("utf-8") if isinstance(text, str) else bytes(text)
        data = data.split(b"\0")[0]  # the C encoder reads a NUL-terminated string
        byte_bpe = bool(self.flags & FLAG_BYTE_BPE)
        tokens = [self.bos] if bos else []
        at = 0
        while at < len(data):
            special = self.match_special(data, at)
            if special >= 0:
                tokens.append(special)
                at += len(self.pieces[special][0])
                continue
            end = at + 1
            while end < len(data) and self.match_special(data, end) < 0:
                end += 1
            span = []
            if at == 0 and self.flags & FLAG_SPM_SPACE and b" " in self.lookup:
                span.append(self.lookup[b" "])
            while at < end:
                n = 1
                if not byte_bpe and data[at] >= 0xC0:
                    while n < 4 and at + n < end and data[at + n] & 0xC0 == 0x80:
                        n += 1
                index = self.lookup.get(data[at:at + n])
                if index is not None:
                    span.append(index)
                else:
                    span.extend(self.byte_ids[b] for b in data[at:at + n] if b in self.byte_ids)
                at += n
            tokens.extend(self.merge(span))
        if eos:
            tokens.append(self.eos)
        return tokens

    def merge(self, span):
        while True:
            best_score, best, best_at = -1e10, -1, -1
            for i in range(len(span) - 1):
                joined = self.pieces[span[i]][0] + self.pieces[span[i + 1]][0]
                if len(joined) > self.max_piece:
                    continue
                index = self.lookup.get(joined)
                if index is not None and self.pieces[index][1] > best_score:
                    best_score, best, best_at = self.pieces[index][1], index, i
            if best_at < 0:
                return span
            span[best_at:best_at + 2] = [best]

    def decode_token(self, previous, token):
        text = self.pieces[token][0]
        if token in self.byte_value and len(text) != 1:
            return bytes([self.byte_value[token]])
        if self.flags & FLAG_SPM_SPACE and previous == self.bos and text[:1] == b" ":
            return text[1:]
        return text

    def decode(self, tokens):
        out, previous = bytearray(), -1
        for token in tokens:
            out += self.decode_token(previous, token)
            previous = token
        return bytes(out)


def f32(value):
    return struct.unpack(">f", struct.pack(">f", value))[0]


def load_lnkt(raw):
    if len(raw) < HEADER_BYTES:
        raise ValueError("truncated LNKT header")
    magic, version, vocab, flags, bos, eos, special_start, special_count = struct.unpack_from(">4s7I", raw)
    if magic != MAGIC or version != VERSION:
        raise ValueError(f"not an LNKT v{VERSION} file")
    if not MIN_VOCAB <= vocab <= MAX_VOCAB or bos >= vocab or eos >= vocab or special_start + special_count > vocab:
        raise ValueError("LNKT header out of range")
    cursor, pieces = HEADER_BYTES, []
    for index in range(vocab):
        if cursor + 8 > len(raw):
            raise ValueError(f"truncated at piece {index}")
        score, length, piece_flags, _ = struct.unpack_from(">fHBB", raw, cursor)
        cursor += 8
        if not math.isfinite(score) or not 0 < length <= MAX_PIECE or cursor + length > len(raw):
            raise ValueError(f"bad piece {index}")
        piece_flags &= PIECE_SPECIAL | PIECE_CONTROL
        if special_start <= index < special_start + special_count:
            piece_flags |= PIECE_SPECIAL
        pieces.append((raw[cursor:cursor + length], score, piece_flags))
        cursor += length
    if len(raw) - cursor >= 16 or any(raw[cursor:]):
        raise ValueError("unexpected trailing bytes")
    return Tokenizer("LNKT v1", flags, bos, eos, special_start, special_count, pieces)


def load_legacy(raw, vocab):
    if not MIN_VOCAB <= vocab <= MAX_VOCAB:
        raise ValueError("legacy vocabulary size out of range")
    (max_token_length,) = struct.unpack_from("<I", raw)
    if not 0 < max_token_length <= MAX_PIECE:
        raise ValueError("not a legacy llama2.c tokenizer")
    cursor, pieces = 4, []
    for index in range(vocab):
        if cursor + 8 > len(raw):
            raise ValueError(f"truncated at piece {index}; wrong --vocab-size?")
        score, length = struct.unpack_from("<fI", raw, cursor)
        cursor += 8
        if not math.isfinite(score) or not 0 < length <= MAX_PIECE or cursor + length > len(raw):
            raise ValueError(f"bad piece {index}; wrong --vocab-size?")
        pieces.append((raw[cursor:cursor + length], score, CONTROL if index < 3 else 0))
        cursor += length
    if cursor != len(raw):
        raise ValueError("trailing bytes; wrong --vocab-size?")
    return Tokenizer("llama2.c legacy", FLAG_SPM_SPACE, 1, 2, 0, 3, pieces)


def load(path, legacy_vocab=None):
    raw = Path(path).read_bytes()
    if raw[:4] == MAGIC:
        return load_lnkt(raw)
    if legacy_vocab is None:
        guess = re.search(r"(\d+)", Path(path).stem)
        if not guess:
            raise ValueError("legacy tokenizer: pass --vocab-size")
        legacy_vocab = int(guess[1])
    return load_legacy(raw, legacy_vocab)


def serialize(flags, bos, eos, special_start, special_count, pieces):
    out = bytearray(struct.pack(">4s7I", MAGIC, VERSION, len(pieces), flags, bos, eos, special_start, special_count))
    for text, score, piece_flags in pieces:
        if not 0 < len(text) <= MAX_PIECE:
            raise ValueError(f"piece length {len(text)} outside 1..{MAX_PIECE}")
        out += struct.pack(">fHBB", score, len(text), piece_flags & (PIECE_SPECIAL | PIECE_CONTROL), 0) + text
    out += bytes(-len(out) % 16)  # 16-byte PI DMA alignment
    return bytes(out)


def reachable(piece, special_texts):
    """A merged piece is useless when a special token would be matched inside it."""
    return not any(special in piece for special in special_texts)


def merges_from_legacy(path, legacy_vocab, wanted, special_texts):
    """The highest-scored multi-byte pieces of a llama2.c vocabulary, best first."""
    source = load(path, legacy_vocab)
    ranked = sorted(range(3, len(source.pieces)), key=lambda index: (-source.pieces[index][1], index))
    merges, seen = [], set()
    for index in ranked:
        text = source.pieces[index][0]
        if len(text) < 2 or index in source.byte_value or text in seen or not reachable(text, special_texts):
            continue
        seen.add(text)
        merges.append(text)
        if len(merges) == wanted:
            break
    return merges


def merges_from_corpus(paths, wanted, special_texts):
    """Train byte-level BPE. Words keep their leading space; specials split the text."""
    split = re.compile(b"|".join(re.escape(text) for text in sorted(special_texts, key=len, reverse=True)))
    counts = collections.Counter()
    for path in paths:
        for chunk in split.split(Path(path).read_bytes()):
            counts.update(re.findall(rb" ?[^\s]+|\s", chunk))
    words = [[bytes([b]) for b in word] for word in counts]
    weights = list(counts.values())
    pairs, where = collections.Counter(), collections.defaultdict(set)
    for index, word in enumerate(words):
        for pair in zip(word, word[1:]):
            pairs[pair] += weights[index]
            where[pair].add(index)
    merges = []
    while len(merges) < wanted and pairs:
        # Most frequent pair; ties break on the bytes so the build is deterministic.
        best = max(pairs.items(), key=lambda item: (item[1], item[0]))
        (left, right), count = best
        if count <= 0:
            break
        joined = left + right
        if len(joined) > MAX_PIECE:
            del pairs[(left, right)]
            continue
        merges.append(joined)
        touched = set()
        for index in list(where.pop((left, right))):
            word, weight = words[index], weights[index]
            for pair in zip(word, word[1:]):
                pairs[pair] -= weight
                where[pair].discard(index)
                touched.add(pair)
            merged, i = [], 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == left and word[i + 1] == right:
                    merged.append(joined)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            words[index] = merged
            for pair in zip(merged, merged[1:]):
                pairs[pair] += weight
                where[pair].add(index)
        for pair in touched:
            if pairs[pair] <= 0:
                del pairs[pair]
                where.pop(pair, None)
    return merges


def cmd_build(args):
    if not 288 <= args.vocab_size <= MAX_VOCAB:
        sys.exit(f"--vocab-size must be 288..{MAX_VOCAB}")
    special_texts = [text.encode() for text, _ in CANONICAL_SPECIALS]
    wanted = args.vocab_size - len(CANONICAL_SPECIALS) - 256
    if args.from_legacy:
        merges = merges_from_legacy(args.from_legacy, args.legacy_vocab_size, wanted, special_texts)
    else:
        merges = merges_from_corpus(args.corpus, wanted, special_texts)
    if len(merges) < wanted:
        sys.exit(f"source yields only {len(merges)} merges; --vocab-size can be at most {288 + len(merges)}")
    pieces = [(text.encode(), 0.0, flags) for text, flags in CANONICAL_SPECIALS]
    pieces += [(bytes([b]), BYTE_SCORE, 0) for b in range(256)]
    pieces += [(text, f32(-(rank + 1)), 0) for rank, text in enumerate(merges)]
    raw = serialize(FLAG_BYTE_BPE, 0, 1, 0, len(CANONICAL_SPECIALS), pieces)
    tokenizer = load_lnkt(raw)  # the file must read back before it is written
    for index, (text, _) in enumerate(CANONICAL_SPECIALS):
        if tokenizer.encode(text) != [index]:
            sys.exit(f"special {text!r} does not encode to its own ID")
    Path(args.output).write_bytes(raw)
    print(f"{args.output}: LNKT v1, {len(pieces)} pieces "
          f"({len(CANONICAL_SPECIALS)} special + 256 bytes + {len(merges)} merges), {len(raw)} bytes")


def show(text):
    return repr(text.decode("utf-8", "backslashreplace"))


def cmd_inspect(args):
    tokenizer = load(args.tokenizer, args.vocab_size)
    pieces = tokenizer.pieces
    names = [name for bit, name in ((FLAG_BYTE_BPE, "BYTE_BPE"), (FLAG_SPM_SPACE, "SPM_SPACE")) if tokenizer.flags & bit]
    specials = [index for index, piece in enumerate(pieces) if piece[2] & PIECE_SPECIAL]
    print(f"format         {tokenizer.format}")
    print(f"file bytes     {Path(args.tokenizer).stat().st_size}")
    print(f"vocab_size     {len(pieces)}")
    print(f"flags          0x{tokenizer.flags:x} ({'|'.join(names) or 'none'})")
    print(f"bos_id/eos_id  {tokenizer.bos} / {tokenizer.eos}")
    print(f"specials       start {tokenizer.special_start}, count {tokenizer.special_count}, "
          f"{len(tokenizer.match)} matched from text")
    print(f"byte tokens    {len(tokenizer.byte_ids)}")
    print(f"max piece      {tokenizer.max_piece} bytes")
    for index in specials:
        kind = "control" if pieces[index][2] & PIECE_CONTROL else "special"
        print(f"  {index:5d}  {kind:7s}  {show(pieces[index][0])}")
    if tokenizer.format == "LNKT v1":
        expected = [(text.encode(), flags) for text, flags in CANONICAL_SPECIALS]
        found = [(pieces[index][0], pieces[index][2]) for index in specials]
        print(f"canonical      {'yes' if found == expected else 'NO: differs from the 32 Lain specials'}")
    if args.pieces:
        ordinary = [index for index in range(len(pieces)) if index not in set(specials) | set(tokenizer.byte_value)]
        for index in ordinary[:args.pieces]:
            print(f"  {index:5d}  {pieces[index][1]:12g}  {show(pieces[index][0])}")


def cmd_encode(args):
    tokenizer = load(args.tokenizer, args.vocab_size)
    if args.file:
        texts = Path(args.file).read_bytes().split(b"\n")
        if texts and not texts[-1]:
            texts.pop()
    else:
        texts = [text.encode() for text in args.text]
    for text in texts:
        print(" ".join(map(str, tokenizer.encode(text, args.bos, args.eos))))


def cmd_decode(args):
    tokenizer = load(args.tokenizer, args.vocab_size)
    sys.stdout.buffer.write(tokenizer.decode(args.tokens) + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="write an LNKT v1 tokenizer")
    build.add_argument("output")
    build.add_argument("--vocab-size", type=int, default=4096)
    source = build.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-legacy", metavar="TOK_BIN", help="take the best merges of a llama2.c tokenizer")
    source.add_argument("--corpus", nargs="+", metavar="TEXT", help="train byte-level BPE on these files")
    build.add_argument("--legacy-vocab-size", type=int, help="vocabulary size of --from-legacy (default: from its name)")
    build.set_defaults(run=cmd_build)

    def with_tokenizer(name, help_text, run):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("tokenizer")
        command.add_argument("--vocab-size", type=int, help="legacy files only (default: from the file name)")
        command.set_defaults(run=run)
        return command

    inspect = with_tokenizer("inspect", "describe an LNKT v1 or legacy tokenizer", cmd_inspect)
    inspect.add_argument("--pieces", type=int, default=0, help="also list the first N ordinary pieces")
    encode = with_tokenizer("encode", "print token IDs, one line per text", cmd_encode)
    encode.add_argument("text", nargs="*")
    encode.add_argument("--file", help="encode each line of this file instead")
    encode.add_argument("--bos", action="store_true")
    encode.add_argument("--eos", action="store_true")
    decode = with_tokenizer("decode", "print the text of token IDs", cmd_decode)
    decode.add_argument("tokens", nargs="+", type=int)

    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError, struct.error) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
