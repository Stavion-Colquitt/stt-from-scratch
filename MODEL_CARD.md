---
license: mit
library_name: pytorch
pipeline_tag: automatic-speech-recognition
language:
  - en
datasets:
  - openslr/librispeech_asr
tags:
  - speech-recognition
  - conformer
  - ctc
  - from-scratch
  - librispeech
model-index:
  - name: conformer-ctc-librispeech100-from-scratch
    results:
      - task:
          type: automatic-speech-recognition
        dataset:
          name: LibriSpeech test-clean
          type: openslr/librispeech_asr
        metrics:
          - type: wer
            value: 12.86
      - task:
          type: automatic-speech-recognition
        dataset:
          name: LibriSpeech test-other
          type: openslr/librispeech_asr
        metrics:
          - type: wer
            value: 32.15
---

# Conformer-CTC from scratch (LibriSpeech 100 h)

AI-assisted with Claude; creative and technical decisions are Stavion's.

A 23.3M-parameter speech recognizer written and trained from scratch on one RTX 4060: a 14-layer Conformer encoder with a
CTC head, trained on the 100-hour `train-clean-100` subset of LibriSpeech only. No pretrained weights, no extra data,
no language model. It is a small reproducible baseline, not a competitor to Whisper.

## Results

Word error rate, greedy CTC decoding, full sets, final checkpoint (epoch 40, step 83,880), measured from the files in
this repository with `eval/results.json` as the raw output:

| set | utterances | words | WER |
|---|---|---|---|
| dev-clean | 2,703 | 54,402 | 12.30% |
| dev-other | 2,864 | 50,948 | 31.40% |
| test-clean | 2,620 | 52,576 | 12.86% |
| test-other | 2,939 | 52,343 | 32.15% |

During training the log reported 12.19% on dev-clean and 32.57% on dev-other. Those were scored on a random sample of
300 utterances per set and were used to watch training and pick checkpoints, so use the full-set numbers above. The test
sets were not scored until after training finished and nothing was tuned on them.

The "other" sets are much worse because the training audio is all "clean" read speech. A language model or more
training data would lower both numbers; neither was used here.

## Model

| | |
|---|---|
| Input | 16 kHz mono, 80-dim log-mel (25 ms window, 10 ms hop), per-utterance mean/variance normalisation |
| Subsampling | two 3x3 stride-2 Conv2d layers (4x in time) |
| Encoder | torchaudio `Conformer`, 14 layers, d_model 256, 4 heads, FFN 1,024, depthwise kernel 31 |
| Output | linear layer over 256 SentencePiece units plus a CTC blank (id 256) |
| Tokenizer | SentencePiece, 256 pieces, trained on the training transcripts (`stt_sp256.model`) |
| Parameters | 23.3M |

## Training

- Data: LibriSpeech `train-clean-100`, 28,539 utterances, 100.6 hours (CC BY 4.0, Panayotov et al. 2015).
- 40 epochs, 83,880 steps, batches of up to 180 s of audio (length-bucketed), AdamW (betas 0.9/0.98, weight decay
  0.01), peak lr 5e-4 with 3,000 warmup steps and cosine decay to 1e-5, gradient clipping 5.0, dropout 0.1, bf16
  autocast. SpecAugment (2 frequency masks up to 27 bins, 2 time masks of up to 5%). About 3.6 hours on one RTX 4060.
- A first attempt failed: the log-mel features were not normalised, the loss sat on a blank plateau, and fp16 then
  produced NaNs. Per-utterance normalisation and bf16 fixed it, and the published model comes from the clean rerun.
- One quirk, kept so that the released code matches what was trained: the per-utterance normalisation statistics are
  computed over the first quarter of the frames (the length passed in was the subsampled length). It is deterministic and
  identical in training and in `transcribe.py`.

## Usage

```
pip install torch torchaudio soundfile sentencepiece safetensors
python transcribe.py speech.wav
```

Any sample rate and channel count is converted to 16 kHz mono. Output is lowercase without punctuation. Example
(test-clean, utterance 1089-134686-0000): the model writes "...thick peppered fler fatten sauce" where the reference is
"...thick peppered flour fattened sauce", the typical error: phonetically right, spelling wrong.

## Limitations

- English, read audiobook speech only. Expect much worse accuracy on conversation, noise, accents and singing.
- Spelling errors on rare words and names, because there is no language model and only 100 hours of text.
- Greedy decoding, no punctuation or casing, no timestamps, offline (not streaming).
- Not evaluated on anything outside LibriSpeech, and not compared against other systems on the same hardware.

## License and data

Code and weights: MIT. Training data: LibriSpeech (CC BY 4.0), Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev
Khudanpur, *LibriSpeech: an ASR corpus based on public domain audio books*, ICASSP 2015.

## Links

- Code and training details: [github.com/Stavion-Colquitt/stt-from-scratch](https://github.com/Stavion-Colquitt/stt-from-scratch)
- Same recipe applied to speech synthesis: [Stavion-Colquitt/piper-ljspeech-from-scratch](https://huggingface.co/Stavion-Colquitt/piper-ljspeech-from-scratch)
