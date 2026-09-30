# A2 Q2 - MFCC on a test tone (no speech recording available)
import numpy as np
import librosa

SR = 16000
DUR = 1.0
t = np.linspace(0, DUR, int(SR * DUR), endpoint=False)
# two formant-like tones with a slow amplitude envelope, plus a touch of noise
envelope = 0.5 * (1 + np.sin(2 * np.pi * 2 * t))
signal = envelope * (0.6 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 880 * t))
rng = np.random.default_rng(42)
signal = (signal + 0.02 * rng.normal(size=signal.shape)).astype(np.float32)

mfcc = librosa.feature.mfcc(y=signal, sr=SR, n_mfcc=13, n_fft=512, hop_length=160)
delta = librosa.feature.delta(mfcc)
delta2 = librosa.feature.delta(mfcc, order=2)

print(f"signal: {len(signal)} samples at {SR} Hz ({DUR}s)")
print(f"MFCC shape (n_mfcc, n_frames): {mfcc.shape}")
print(f"delta shape: {delta.shape}, delta-delta shape: {delta2.shape}")
print(f"static+delta+delta2 feature vector per frame: {mfcc.shape[0] + delta.shape[0] + delta2.shape[0]}-dim")
print(f"first frame, static MFCCs (c0..c12): {np.round(mfcc[:, 0], 2).tolist()}")
