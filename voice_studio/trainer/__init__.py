"""
Voice Studio Training Suite:
  - `dataset_curator`: Curates high-SNR 44.1 kHz studio human audiobook recordings (HiFi-TTS & custom folders).
  - `kokoro_fitter`: Optimizes custom `(510, 1, 256)` `.pt` Kokoro-82M voice tensors on CPU via decoupled
    Timbre + Prosody SVD manifold fitting against real human studio narrators.
"""
