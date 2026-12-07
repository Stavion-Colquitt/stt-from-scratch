"""Build the STT subword model from the SSD copy of LibriSpeech train-clean-100.

Reads every *.trans.txt under data/LibriSpeech/train-clean-100/<speaker>/<chapter>/,
keeps the transcript text (transcript ids dropped) in lowercase, writes that as a
plain text corpus, then trains a SentencePiece unigram model (vocab 256) and saves
stt_sp256.model / stt_sp256.vocab next to this script. CPU only, no GPU touched.

Special ids: unk_id=0 only (bos/eos/pad disabled) so all 256 ids are usable as
CTC output labels apart from unk.
"""
import glob
import os
import random

import sentencepiece as spm

ROOT = r"C:\Users\stavi\Projects\stt-scratch"
DATA = os.path.join(ROOT, "data", "LibriSpeech", "train-clean-100")
CODE = os.path.join(ROOT, "code")
LOGS = os.path.join(ROOT, "logs")
CORPUS = os.path.join(CODE, "sp_corpus.txt")
PREFIX = os.path.join(CODE, "stt_sp256")
STATS = os.path.join(LOGS, "tokenizer_stats.txt")


def main():
    files = sorted(glob.glob(os.path.join(DATA, "*", "*", "*.trans.txt")))
    if not files:
        raise SystemExit(f"no .trans.txt found under {DATA}")
    texts = []
    for path in files:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(" ", 1)
                if len(parts) < 2:
                    continue
                texts.append(parts[1].lower())
    with open(CORPUS, "w", encoding="utf-8") as fh:
        fh.write("\n".join(texts) + "\n")

    spm.SentencePieceTrainer.train(
        input=CORPUS,
        model_prefix=PREFIX,
        vocab_size=256,
        model_type="unigram",
        character_coverage=1.0,
        unk_id=0,
        bos_id=-1,
        eos_id=-1,
        pad_id=-1,
        num_threads=4,
        shuffle_input_sentence=False,
    )

    sp = spm.SentencePieceProcessor(model_file=PREFIX + ".model")
    out = []
    out.append(f"transcript files: {len(files)}")
    out.append(f"transcripts: {len(texts)}")
    out.append(f"vocab size (pieces): {sp.get_piece_size()}")
    out.append("model_type: unigram, character_coverage: 1.0, unk_id=0, bos/eos/pad off")

    token_counts = [len(sp.encode(t)) for t in texts]
    char_counts = [len(t) for t in texts]
    avg = sum(token_counts) / len(token_counts)
    out.append(f"avg tokens per transcript: {avg:.2f}")
    out.append(f"min/max tokens per transcript: {min(token_counts)} / {max(token_counts)}")
    out.append(f"avg chars per transcript: {sum(char_counts)/len(char_counts):.2f}")
    out.append(f"chars per token: {sum(char_counts)/sum(token_counts):.2f}")

    rng = random.Random(0)
    out.append("")
    out.append("5 example encodings:")
    for t in rng.sample(texts, 5):
        pieces = sp.encode(t, out_type=str)
        ids = sp.encode(t)
        out.append(f"  text:   {t}")
        out.append(f"  pieces: {' '.join(pieces)}")
        out.append(f"  ids:    {ids}  (n={len(ids)})")

    text = "\n".join(out)
    print(text)
    with open(STATS, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
