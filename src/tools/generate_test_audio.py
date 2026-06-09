"""
Demo Audio Generator - Tạo âm thanh mẫu để test analyzer
Tạo âm thanh sáo trúc giả lập với các tham số có thể điều chỉnh
"""

import numpy as np
import soundfile as sf
from scipy import signal


def generate_flute_tone(frequency=440, duration=3.0, sample_rate=44100,
                        harmonics=5, vibrato_rate=5, vibrato_depth=0.02):
    """
    Tạo âm thanh sáo với các harmonics và vibrato

    Args:
        frequency: Tần số cơ bản (Hz)
        duration: Thời lượng (giây)
        sample_rate: Tần số lấy mẫu
        harmonics: Số lượng harmonics
        vibrato_rate: Tốc độ rung (Hz)
        vibrato_depth: Độ sâu rung (0-1)
    """
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

    # Tạo vibrato (dao động tần số)
    vibrato = 1 + vibrato_depth * np.sin(2 * np.pi * vibrato_rate * t)

    # Tạo âm cơ bản với harmonics
    audio = np.zeros_like(t)
    for i in range(1, harmonics + 1):
        # Biên độ giảm dần cho các harmonics cao hơn
        amplitude = 1.0 / i
        # Tần số harmonic
        harmonic_freq = frequency * i
        # Thêm vibrato vào tần số
        audio += amplitude * np.sin(2 * np.pi * harmonic_freq * vibrato * t)

    # Normalize
    audio = audio / np.max(np.abs(audio))

    # Thêm envelope (ADSR đơn giản)
    attack = int(0.1 * sample_rate)  # 0.1s attack
    release = int(0.2 * sample_rate)  # 0.2s release

    envelope = np.ones_like(audio)
    # Attack
    envelope[:attack] = np.linspace(0, 1, attack)
    # Release
    envelope[-release:] = np.linspace(1, 0, release)

    audio = audio * envelope

    return audio


def add_breath_noise(audio, sample_rate, noise_level=0.03):
    """Thêm tiếng thở nhẹ (breath noise) để âm thanh tự nhiên hơn"""
    # Tạo white noise
    noise = np.random.randn(len(audio)) * noise_level

    # Lọc noise để giống tiếng thở (high-pass filter)
    sos = signal.butter(4, 2000, 'hp', fs=sample_rate, output='sos')
    filtered_noise = signal.sosfilt(sos, noise)

    return audio + filtered_noise


def generate_melody(notes, note_duration=0.5, sample_rate=44100):
    """
    Tạo một đoạn giai điệu đơn giản

    Args:
        notes: List các tần số (Hz) hoặc tên nốt
        note_duration: Thời lượng mỗi nốt (giây)
        sample_rate: Tần số lấy mẫu
    """
    # Mapping tên nốt sang tần số
    note_to_freq = {
        'C4': 261.63, 'D4': 293.66, 'E4': 329.63, 'F4': 349.23,
        'G4': 392.00, 'A4': 440.00, 'B4': 493.88,
        'C5': 523.25, 'D5': 587.33, 'E5': 659.25, 'F5': 698.46,
        'G5': 783.99, 'A5': 880.00, 'B5': 987.77,
        'C6': 1046.50
    }

    melody = []

    for note in notes:
        # Convert note name to frequency if needed
        if isinstance(note, str):
            freq = note_to_freq.get(note, 440)
        else:
            freq = note

        # Generate tone for this note
        tone = generate_flute_tone(freq, note_duration, sample_rate)
        melody.append(tone)

    # Concatenate all notes
    return np.concatenate(melody)


def create_test_samples():
    """Tạo các file âm thanh mẫu để test"""
    sample_rate = 44100

    # 1. Âm thanh chất lượng tốt
    print("Đang tạo: good_quality_flute.wav")
    good_audio = generate_flute_tone(
        frequency=523.25,  # C5
        duration=5.0,
        harmonics=6,
        vibrato_rate=5.5,
        vibrato_depth=0.015
    )
    good_audio = add_breath_noise(good_audio, sample_rate, noise_level=0.02)
    sf.write('good_quality_flute.wav', good_audio, sample_rate)
    print("✓ Đã tạo good_quality_flute.wav")

    # 2. Âm thanh chất lượng trung bình (ít harmonics, nhiều noise)
    print("\nĐang tạo: medium_quality_flute.wav")
    medium_audio = generate_flute_tone(
        frequency=440,  # A4
        duration=5.0,
        harmonics=3,
        vibrato_rate=6,
        vibrato_depth=0.03
    )
    medium_audio = add_breath_noise(medium_audio, sample_rate, noise_level=0.08)
    sf.write('medium_quality_flute.wav', medium_audio, sample_rate)
    print("✓ Đã tạo medium_quality_flute.wav")

    # 3. Âm thanh chất lượng kém (tần số không ổn định, nhiều noise)
    print("\nĐang tạo: poor_quality_flute.wav")
    poor_audio = generate_flute_tone(
        frequency=350,
        duration=5.0,
        harmonics=2,
        vibrato_rate=8,
        vibrato_depth=0.08
    )
    poor_audio = add_breath_noise(poor_audio, sample_rate, noise_level=0.15)
    # Thêm một số biến dạng
    poor_audio = np.clip(poor_audio * 1.5, -1, 1)
    sf.write('poor_quality_flute.wav', poor_audio, sample_rate)
    print("✓ Đã tạo poor_quality_flute.wav")

    # 4. Giai điệu ngắn
    print("\nĐang tạo: melody_sample.wav")
    melody_notes = ['C5', 'D5', 'E5', 'F5', 'G5', 'A5', 'G5', 'F5', 'E5', 'D5', 'C5']
    melody_audio = generate_melody(melody_notes, note_duration=0.4, sample_rate=sample_rate)
    melody_audio = add_breath_noise(melody_audio, sample_rate, noise_level=0.02)
    sf.write('melody_sample.wav', melody_audio, sample_rate)
    print("✓ Đã tạo melody_sample.wav")

    print("\n" + "=" * 60)
    print("✅ Đã tạo xong tất cả các file mẫu!")
    print("=" * 60)
    print("\nCác file đã tạo:")
    print("  1. good_quality_flute.wav - Chất lượng tốt")
    print("  2. medium_quality_flute.wav - Chất lượng trung bình")
    print("  3. poor_quality_flute.wav - Chất lượng kém")
    print("  4. melody_sample.wav - Giai điệu mẫu")
    print("\nSử dụng để test:")
    print("  python bamboo_flute_analyzer.py good_quality_flute.wav")


if __name__ == "__main__":
    print("=" * 60)
    print("DEMO AUDIO GENERATOR")
    print("Tạo âm thanh sáo trúc giả lập để test analyzer")
    print("=" * 60 + "\n")

    create_test_samples()