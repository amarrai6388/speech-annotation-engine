# Multilingual Speech Annotation Engine

Build a reviewable annotation record from audio, optionally paired with a timestamped transcript. The engine tracks speaker turns, word timing, overlap events, language evidence and possible sensitive spans. It keeps review metadata separate from the annotation.

## Check the installation

Run these commands from the extracted folder with Python 3.11. The synthetic self-test uses the standard library and requires no recordings or model downloads.

    python universal_annotation.py --self-test
    python universal_annotation.py --help

The test checks speaker IDs, word offsets, overlapping turns, personal data spans, conflicting language predictions and pending QA status. It does not measure model accuracy.

## Run a recording

Install FFmpeg and ffprobe on PATH. Use an isolated Python environment with PyTorch for your hardware. Model paths use NumPy, SciPy, Transformers, Hugging Face Hub, safetensors, ONNX Runtime, FunASR and NVIDIA NeMo ASR depending on the features selected. Check the model identifiers in universal_annotation.py and review their access terms before downloading weights.

    python universal_annotation.py --audio input/demo.wav --asr input/demo.txt --out-dir results --device cpu --download-models

Omit --asr for audio-only processing. For a batch, provide directories with one matching TXT or JSON transcript per recording. Omit --download-models when using cached weights. Choose a fresh output directory for each run.

## Inspect the result

Start with results/batch_summary.json. Exit code 2 can indicate a failed batch item. Open demo.wav.annotation/annotation.json for the structured record, words.json for word timing and timestamps.json for turn boundaries and events. Keep internal_review.json private.

Validate model predictions against the recording. Flags can miss personal information. Never infer a person's identity or location from voice labels. The flat segment schema differs from the nested channel schema used by the duplex QC toolkit.
