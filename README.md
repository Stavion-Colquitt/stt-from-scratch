# STT from scratch

A 23.3M-parameter Conformer-CTC speech recognizer trained from scratch on LibriSpeech `train-clean-100` (100 h) on one
RTX 4060. Greedy decoding, no language model: **12.86% WER on test-clean, 32.15% on test-other.**

- Weights: [huggingface.co/Stavion-Colquitt/conformer-ctc-librispeech100-from-scratch](https://huggingface.co/Stavion-Colquitt/conformer-ctc-librispeech100-from-scratch) (MIT)
- Model card with the full results, training recipe, the failed first run and limitations: [MODEL_CARD.md](MODEL_CARD.md)

| file | what it does |
|---|---|
| `stt_model.py` | the model: conv subsampling, torchaudio Conformer, CTC head, greedy decoder |
| `train_spm.py`, `stt_sp256.model` | SentencePiece tokenizer (256 pieces) and the trained model |
| `train_stt.py`, `run_stt.ps1` | training (length-bucketed batches, SpecAugment, bf16, resume) and its launcher |
| `export_and_eval.py` | exports a checkpoint to safetensors and scores it on the full dev and test sets |
| `transcribe.py` | inference: `python transcribe.py speech.wav` (needs the weights folder from Hugging Face) |
| `results/results.json` | raw evaluation output |

Paths in the training and eval scripts point at the author's machine (`C:\Users\stavi\Projects\stt-scratch`); edit the
constants at the top before re-running. Code: MIT.

AI-assisted with Claude; creative and technical decisions are Stavion's.
