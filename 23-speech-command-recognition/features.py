import tensorflow as tf


def spectrogram(wave):
    """wave: float32 [..., 16000] in -1..1 -> log-mel [..., frames, 64, 1]"""
    stft = tf.abs(tf.signal.stft(wave, frame_length=480, frame_step=160, fft_length=512))
    mel = tf.signal.linear_to_mel_weight_matrix(64, stft.shape[-1], 16000, 40.0, 7600.0)
    return tf.math.log(tf.tensordot(stft, mel, 1) + 1e-6)[..., None]
