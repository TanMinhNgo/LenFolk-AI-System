"""
Bamboo Flute Audio Quality Analyzer using Librosa
Phân tích chất lượng âm thanh sáo trúc

Requirements:
pip install librosa numpy matplotlib soundfile audioread --break-system-packages
"""

# pyrefly: ignore [missing-import]
import librosa
import numpy as np
import matplotlib.pyplot as plt
# pyrefly: ignore [missing-import]
import soundfile as sf
from pathlib import Path
import json
import sys
import time
import warnings

# Cấu hình UTF-8 console cho Windows để tránh lỗi UnicodeEncodeError
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass


class BambooFluteAnalyzer:
    """Phân tích chất lượng âm thanh sáo trúc"""

    SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}

    def __init__(self, audio_path, max_duration_sec=None):
        """
        Khởi tạo analyzer với đường dẫn file âm thanh

        Args:
            audio_path: Đường dẫn đến file âm thanh
        """
        self.audio_path = audio_path
        self.y = None  # Audio time series
        self.sr = None  # Sample rate
        self.duration = None
        self.max_duration_sec = max_duration_sec

    def load_audio(self, target_sr=16000):
        """Load file âm thanh"""
        print(f"Đang load file: {self.audio_path}")
        self._validate_audio_extension()
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="PySoundFile failed.*")
                warnings.filterwarnings("ignore", message=r"librosa\.core\.audio\.__audioread_load.*")
                duration = self.max_duration_sec if self.max_duration_sec and self.max_duration_sec > 0 else None
                self.y, self.sr = librosa.load(self.audio_path, sr=target_sr, duration=duration)
        except Exception as exc:
            raise RuntimeError(self._build_decode_error(exc)) from exc
        self.duration = librosa.get_duration(y=self.y, sr=self.sr)
        print(f"✓ Đã load thành công! Sample rate: {self.sr} Hz, Thời lượng: {self.duration:.2f}s")

    def _validate_audio_extension(self):
        ext = Path(self.audio_path).suffix.lower()
        if ext and ext not in self.SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(self.SUPPORTED_EXTENSIONS))
            raise ValueError(f"Định dạng không hỗ trợ: '{ext}'. Chỉ chấp nhận: {supported}")

    def _build_decode_error(self, exc: Exception) -> str:
        ext = Path(self.audio_path).suffix.lower()
        message = f"Không thể đọc file âm thanh: {self.audio_path}."
        if ext in {".mp3", ".m4a", ".aac"}:
            message += " Vui lòng cài ffmpeg và audioread để decode định dạng nén."
        return f"{message} Lỗi gốc: {exc}"

    def analyze_pitch(self):
        """Phân tích cao độ (pitch) của âm thanh"""
        # Trích xuất tần số cơ bản bằng YIN algorithm
        f0 = librosa.yin(self.y, fmin=librosa.note_to_hz('C2'),
                         fmax=librosa.note_to_hz('C7'), sr=self.sr)

        # Lọc bỏ các giá trị không xác định
        f0_valid = f0[f0 > 0]

        if len(f0_valid) > 0:
            avg_frequency = np.mean(f0_valid)
            std_frequency = np.std(f0_valid)
            min_frequency = np.min(f0_valid)
            max_frequency = np.max(f0_valid)
        else:
            avg_frequency = std_frequency = min_frequency = max_frequency = 0

        return {
            'average_frequency': float(avg_frequency),
            'std_frequency': float(std_frequency),
            'min_frequency': float(min_frequency),
            'max_frequency': float(max_frequency),
            'frequency_range': float(max_frequency - min_frequency)
        }

    def analyze_spectral_features(self):
        """Phân tích các đặc trưng phổ tần"""
        # Spectral Centroid - đo độ sáng của âm thanh
        spectral_centroid = librosa.feature.spectral_centroid(y=self.y, sr=self.sr)[0]

        # Spectral Rolloff - tần số mà tại đó 85% năng lượng phổ tập trung
        spectral_rolloff = librosa.feature.spectral_rolloff(y=self.y, sr=self.sr, roll_percent=0.85)[0]

        # Spectral Bandwidth - độ rộng phổ
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=self.y, sr=self.sr)[0]

        # Spectral Contrast - độ tương phản giữa đỉnh và đáy trong phổ
        spectral_contrast = librosa.feature.spectral_contrast(y=self.y, sr=self.sr)

        # Spectral Flatness - đo độ phẳng của phổ (noise-like vs tone-like)
        spectral_flatness = librosa.feature.spectral_flatness(y=self.y)[0]

        return {
            'spectral_centroid_mean': float(np.mean(spectral_centroid)),
            'spectral_centroid_std': float(np.std(spectral_centroid)),
            'spectral_rolloff_mean': float(np.mean(spectral_rolloff)),
            'spectral_rolloff_std': float(np.std(spectral_rolloff)),
            'spectral_bandwidth_mean': float(np.mean(spectral_bandwidth)),
            'spectral_bandwidth_std': float(np.std(spectral_bandwidth)),
            'spectral_contrast_mean': float(np.mean(spectral_contrast)),
            'spectral_contrast_std': float(np.std(spectral_contrast)),
            'spectral_flatness_mean': float(np.mean(spectral_flatness)),
            'spectral_flatness_std': float(np.std(spectral_flatness))
        }

    def analyze_temporal_features(self):
        """Phân tích các đặc trưng thời gian"""
        # Zero Crossing Rate - tần suất thay đổi dấu của tín hiệu
        zcr = librosa.feature.zero_crossing_rate(self.y)[0]

        # RMS Energy - năng lượng trung bình
        rms = librosa.feature.rms(y=self.y)[0]

        # Tempo estimation
        tempo, beats = librosa.beat.beat_track(y=self.y, sr=self.sr)

        return {
            'zero_crossing_rate_mean': float(np.mean(zcr)),
            'zero_crossing_rate_std': float(np.std(zcr)),
            'rms_energy_mean': float(np.mean(rms)),
            'rms_energy_std': float(np.std(rms)),
            'tempo': float(tempo) if tempo else 0,
            'num_beats': int(len(beats))
        }

    def analyze_mfcc(self):
        """Phân tích MFCC (Mel-frequency cepstral coefficients)"""
        # MFCC - đặc trưng quan trọng cho nhận dạng âm thanh
        mfcc = librosa.feature.mfcc(y=self.y, sr=self.sr, n_mfcc=13)

        # Delta MFCC - đo sự thay đổi của MFCC
        mfcc_delta = librosa.feature.delta(mfcc)

        return {
            'mfcc_mean': mfcc.mean(axis=1).tolist(),
            'mfcc_std': mfcc.std(axis=1).tolist(),
            'mfcc_delta_mean': mfcc_delta.mean(axis=1).tolist(),
            'mfcc_delta_std': mfcc_delta.std(axis=1).tolist()
        }

    def analyze_harmony(self):
        """Phân tích hài hòa"""
        # Harmonic-Percussive Source Separation
        y_harmonic, y_percussive = librosa.effects.hpss(self.y)

        # Tính năng lượng của thành phần hài
        harmonic_energy = float(np.sum(y_harmonic ** 2))
        percussive_energy = float(np.sum(y_percussive ** 2))
        total_energy = harmonic_energy + percussive_energy

        harmonic_ratio = harmonic_energy / total_energy if total_energy > 0 else 0

        return {
            'harmonic_energy': harmonic_energy,
            'percussive_energy': percussive_energy,
            'harmonic_ratio': float(harmonic_ratio)
        }

    def calculate_quality_score(self, features):
        """
        Tính điểm chất lượng tổng thể cho âm thanh sáo trúc

        Tiêu chí đánh giá:
        - Tần số phù hợp với sáo trúc (250-2000 Hz)
        - Độ rõ ràng và sáng của âm thanh
        - Tính ổn định của âm thanh
        - Độ phong phú của âm sắc
        """
        score = 0
        max_score = 100
        recommendations = []

        # 1. Đánh giá tần số (20 điểm)
        pitch = features['pitch_analysis']
        avg_freq = pitch['average_frequency']

        if 250 <= avg_freq <= 2000:
            score += 20
            recommendations.append("✓ Tần số trung bình nằm trong khoảng tối ưu cho sáo trúc")
        elif 200 <= avg_freq <= 2500:
            score += 15
            recommendations.append("⚠ Tần số trung bình gần tối ưu, có thể điều chỉnh nhẹ")
        else:
            score += 8
            recommendations.append(
                "✗ Tần số nằm ngoài khoảng thông thường của sáo trúc. Kiểm tra lại ghi âm hoặc nhạc cụ")

        # Đánh giá độ ổn định tần số
        if pitch['std_frequency'] < 50:
            score += 5
            recommendations.append("✓ Tần số ổn định tốt")
        elif pitch['std_frequency'] < 100:
            score += 3
        else:
            recommendations.append("⚠ Tần số dao động nhiều, cần ổn định hơi thở")

        # 2. Đánh giá độ sáng (Spectral Centroid) (20 điểm)
        spectral = features['spectral_features']
        centroid = spectral['spectral_centroid_mean']

        if 1000 <= centroid <= 2500:
            score += 20
            recommendations.append("✓ Âm thanh có độ sáng và rõ ràng tốt")
        elif 800 <= centroid <= 3000:
            score += 15
            recommendations.append("⚠ Độ sáng âm thanh ở mức khá")
        else:
            score += 10
            recommendations.append("✗ Âm thanh thiếu độ sáng hoặc quá sáng, cần điều chỉnh kỹ thuật thổi")

        # 3. Đánh giá Zero Crossing Rate (15 điểm)
        temporal = features['temporal_features']
        zcr = temporal['zero_crossing_rate_mean']

        if 0.05 <= zcr <= 0.15:
            score += 15
            recommendations.append("✓ Âm thanh mượt mà và ổn định")
        elif 0.03 <= zcr <= 0.2:
            score += 10
        else:
            score += 5
            recommendations.append("⚠ Âm thanh có thể bị nhiễu hoặc không đều")

        # 4. Đánh giá năng lượng RMS (15 điểm)
        rms = temporal['rms_energy_mean']

        if 0.1 <= rms <= 0.4:
            score += 15
            recommendations.append("✓ Cường độ âm thanh phù hợp")
        elif 0.05 <= rms <= 0.5:
            score += 10
        else:
            score += 5
            if rms < 0.05:
                recommendations.append("✗ Âm thanh quá yếu, tăng âm lượng hoặc thổi mạnh hơn")
            else:
                recommendations.append("⚠ Âm thanh có thể bị quá tải, giảm âm lượng ghi")

        # 5. Đánh giá Spectral Contrast (15 điểm)
        contrast = spectral['spectral_contrast_mean']

        if contrast >= 15:
            score += 15
            recommendations.append("✓ Âm sắc phong phú và sống động")
        elif contrast >= 10:
            score += 10
            recommendations.append("⚠ Âm sắc khá tốt, có thể cải thiện thêm")
        else:
            score += 5
            recommendations.append("✗ Âm sắc thiếu đa dạng, cần luyện tập kỹ thuật biểu cảm")

        # 6. Đánh giá tỷ lệ hài (15 điểm)
        harmony = features['harmony_analysis']
        harmonic_ratio = harmony['harmonic_ratio']

        if harmonic_ratio >= 0.7:
            score += 15
            recommendations.append("✓ Âm thanh có tính nhạc cao, ít tiếng ồn")
        elif harmonic_ratio >= 0.5:
            score += 10
            recommendations.append("⚠ Chất lượng âm nhạc khá, có một ít tiếng ồn")
        else:
            score += 5
            recommendations.append("✗ Có nhiều tiếng ồn hoặc nhiễu, cần cải thiện môi trường ghi âm")

        # Xác định mức chất lượng
        if score >= 85:
            quality_label = "Xuất Sắc 🌟"
        elif score >= 70:
            quality_label = "Tốt ✨"
        elif score >= 55:
            quality_label = "Khá 👍"
        elif score >= 40:
            quality_label = "Trung Bình ⚠️"
        else:
            quality_label = "Cần Cải Thiện ❌"

        return {
            'overall_score': int(score),
            'max_score': max_score,
            'quality_label': quality_label,
            'recommendations': recommendations
        }

    def run_full_analysis(self):
        """Chạy phân tích đầy đủ"""
        print("\n" + "=" * 60)
        print("BẮT ĐẦU PHÂN TÍCH ÂM THANH SÁO TRÚC")
        print("=" * 60 + "\n")

        # Load audio
        self.load_audio()

        # Chạy các phân tích
        print("\n1️⃣  Phân tích cao độ...")
        pitch_analysis = self.analyze_pitch()

        print("2️⃣  Phân tích đặc trưng phổ tần...")
        spectral_features = self.analyze_spectral_features()

        print("3️⃣  Phân tích đặc trưng thời gian...")
        temporal_features = self.analyze_temporal_features()

        print("4️⃣  Phân tích MFCC...")
        mfcc_features = self.analyze_mfcc()

        print("5️⃣  Phân tích độ hài hòa...")
        harmony_analysis = self.analyze_harmony()

        # Tổng hợp kết quả
        features = {
            'file_info': {
                'filename': str(Path(self.audio_path).name),
                'duration': float(self.duration),
                'sample_rate': int(self.sr)
            },
            'pitch_analysis': pitch_analysis,
            'spectral_features': spectral_features,
            'temporal_features': temporal_features,
            'mfcc_features': mfcc_features,
            'harmony_analysis': harmony_analysis
        }

        # Tính điểm chất lượng
        print("6️⃣  Tính điểm chất lượng...")
        quality_score = self.calculate_quality_score(features)
        features['quality_score'] = quality_score
        features['instrument_check'] = self._evaluate_instrument(features)

        return features

    def run_fast_analysis(self):
        """Run the scoring pipeline with one shared STFT and no unused features."""
        started_at = time.perf_counter()
        self.load_audio()

        f0 = librosa.yin(
            self.y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=self.sr,
            frame_length=1024,
            hop_length=512,
        )
        valid_f0 = f0[np.isfinite(f0) & (f0 > 0)]
        if valid_f0.size:
            pitch_analysis = {
                "average_frequency": float(np.mean(valid_f0)),
                "std_frequency": float(np.std(valid_f0)),
                "min_frequency": float(np.min(valid_f0)),
                "max_frequency": float(np.max(valid_f0)),
                "frequency_range": float(np.ptp(valid_f0)),
            }
        else:
            pitch_analysis = {
                "average_frequency": 0.0,
                "std_frequency": 0.0,
                "min_frequency": 0.0,
                "max_frequency": 0.0,
                "frequency_range": 0.0,
            }

        magnitude = np.abs(librosa.stft(self.y, n_fft=1024, hop_length=512))
        centroid = librosa.feature.spectral_centroid(S=magnitude, sr=self.sr)[0]
        rolloff = librosa.feature.spectral_rolloff(S=magnitude, sr=self.sr)[0]
        bandwidth = librosa.feature.spectral_bandwidth(S=magnitude, sr=self.sr)[0]
        contrast = librosa.feature.spectral_contrast(S=magnitude, sr=self.sr)
        flatness = librosa.feature.spectral_flatness(S=magnitude)[0]
        spectral_features = {
            "spectral_centroid_mean": float(np.mean(centroid)),
            "spectral_centroid_std": float(np.std(centroid)),
            "spectral_rolloff_mean": float(np.mean(rolloff)),
            "spectral_rolloff_std": float(np.std(rolloff)),
            "spectral_bandwidth_mean": float(np.mean(bandwidth)),
            "spectral_bandwidth_std": float(np.std(bandwidth)),
            "spectral_contrast_mean": float(np.mean(contrast)),
            "spectral_contrast_std": float(np.std(contrast)),
            "spectral_flatness_mean": float(np.mean(flatness)),
            "spectral_flatness_std": float(np.std(flatness)),
        }

        zcr = librosa.feature.zero_crossing_rate(self.y, hop_length=512)[0]
        rms = librosa.feature.rms(S=magnitude, frame_length=1024, hop_length=512)[0]
        temporal_features = {
            "zero_crossing_rate_mean": float(np.mean(zcr)),
            "zero_crossing_rate_std": float(np.std(zcr)),
            "rms_energy_mean": float(np.mean(rms)),
            "rms_energy_std": float(np.std(rms)),
            "tempo": 0.0,
            "num_beats": 0,
        }

        total_energy = float(np.sum(self.y ** 2))
        harmonic_ratio = float(np.clip(1.0 - np.mean(flatness), 0.0, 1.0))
        harmony_analysis = {
            "harmonic_energy": total_energy * harmonic_ratio,
            "percussive_energy": total_energy * (1.0 - harmonic_ratio),
            "harmonic_ratio": harmonic_ratio,
        }
        features = {
            "file_info": {
                "filename": str(Path(self.audio_path).name),
                "duration": float(self.duration),
                "sample_rate": int(self.sr),
            },
            "pitch_analysis": pitch_analysis,
            "spectral_features": spectral_features,
            "temporal_features": temporal_features,
            "mfcc_features": {},
            "harmony_analysis": harmony_analysis,
        }
        features["quality_score"] = self.calculate_quality_score(features)
        features["instrument_check"] = self._evaluate_instrument(features)
        print(f"Fast analysis completed in {time.perf_counter() - started_at:.2f}s")
        return features

    def _evaluate_instrument(self, features):
        """Heuristic kiểm tra có phải sáo trúc hay không."""
        reasons = []
        score = 0

        pitch = features.get('pitch_analysis', {})
        spectral = features.get('spectral_features', {})
        temporal = features.get('temporal_features', {})
        harmony = features.get('harmony_analysis', {})

        avg_freq = pitch.get('average_frequency', 0)
        if 250 <= avg_freq <= 2000:
            score += 1
        else:
            reasons.append("Pitch trung bình ngoài khoảng sáo trúc (250-2000 Hz)")

        centroid = spectral.get('spectral_centroid_mean', 0)
        if 800 <= centroid <= 3000:
            score += 1
        else:
            reasons.append("Spectral centroid không phù hợp dải sáo trúc")

        zcr = temporal.get('zero_crossing_rate_mean', 0)
        if 0.02 <= zcr <= 0.2:
            score += 1
        else:
            reasons.append("Zero-crossing rate bất thường")

        rms = temporal.get('rms_energy_mean', 0)
        if 0.03 <= rms <= 0.6:
            score += 1
        else:
            reasons.append("Cường độ RMS không phù hợp")

        harmonic_ratio = harmony.get('harmonic_ratio', 0)
        if harmonic_ratio >= 0.5:
            score += 1
        else:
            reasons.append("Tỷ lệ harmonic thấp, nhiều nhiễu")

        return {
            "score": score,
            "max_score": 5,
            "label": "likely_bamboo_flute" if score >= 4 else "not_bamboo_flute",
            "reasons": reasons,
        }

    def print_results(self, results):
        """In kết quả phân tích ra console"""
        print("\n" + "=" * 60)
        print("KẾT QUẢ PHÂN TÍCH")
        print("=" * 60 + "\n")

        # Thông tin file
        print("📁 THÔNG TIN FILE:")
        print(f"   Tên file: {results['file_info']['filename']}")
        print(f"   Thời lượng: {results['file_info']['duration']:.2f} giây")
        print(f"   Sample rate: {results['file_info']['sample_rate']} Hz")

        # Điểm chất lượng
        score = results['quality_score']
        print(f"\n🎯 ĐIỂM TỔNG THỂ: {score['overall_score']}/{score['max_score']}")
        print(f"   Đánh giá: {score['quality_label']}")

        # Phân tích cao độ
        pitch = results['pitch_analysis']
        print(f"\n🎼 PHÂN TÍCH CAO ĐỘ:")
        print(f"   Tần số trung bình: {pitch['average_frequency']:.2f} Hz")
        print(f"   Độ lệch chuẩn: {pitch['std_frequency']:.2f} Hz")
        print(f"   Khoảng tần số: {pitch['min_frequency']:.2f} - {pitch['max_frequency']:.2f} Hz")

        # Đặc trưng phổ
        spectral = results['spectral_features']
        print(f"\n📊 ĐẶC TRƯNG PHỔ TẦN:")
        print(f"   Spectral Centroid: {spectral['spectral_centroid_mean']:.2f} Hz")
        print(f"   Spectral Rolloff: {spectral['spectral_rolloff_mean']:.2f} Hz")
        print(f"   Spectral Bandwidth: {spectral['spectral_bandwidth_mean']:.2f} Hz")
        print(f"   Spectral Contrast: {spectral['spectral_contrast_mean']:.2f} dB")
        print(f"   Spectral Flatness: {spectral['spectral_flatness_mean']:.4f}")

        # Đặc trưng thời gian
        temporal = results['temporal_features']
        print(f"\n🌊 ĐẶC TRƯNG THỜI GIAN:")
        print(f"   Zero Crossing Rate: {temporal['zero_crossing_rate_mean']:.4f}")
        print(f"   RMS Energy: {temporal['rms_energy_mean']:.4f}")

        # Hài hòa
        harmony = results['harmony_analysis']
        print(f"\n🎭 PHÂN TÍCH HÀI HÒA:")
        print(f"   Tỷ lệ thành phần hài: {harmony['harmonic_ratio']:.2%}")

        # Đề xuất
        print(f"\n💡 NHẬN XÉT & ĐỀ XUẤT:")
        for i, rec in enumerate(score['recommendations'], 1):
            print(f"   {i}. {rec}")

        # Kiểm tra nhạc cụ
        instrument_check = results.get('instrument_check', {})
        print(f"\n🎵 KIỂM TRA NHẠC CỤ:")
        print(f"   Điểm: {instrument_check['score']}/{instrument_check['max_score']}")
        print(f"   Kết luận: {'Có khả năng là sáo trúc' if instrument_check['label'] == 'likely_bamboo_flute' else 'Không phải sáo trúc'}")
        if instrument_check['reasons']:
            print(f"   Lý do: {', '.join(instrument_check['reasons'])}")

        print("\n" + "=" * 60 + "\n")

    def save_results(self, results, output_path='analysis_results.json'):
        """Lưu kết quả phân tích ra file JSON"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"✓ Đã lưu kết quả vào: {output_path}")

    def visualize_results(self, save_path='analysis_plots.png'):
        """Tạo visualization cho kết quả phân tích"""
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        fig.suptitle('Phân Tích Âm Thanh Sáo Trúc', fontsize=16, fontweight='bold')

        # 1. Waveform
        ax = axes[0, 0]
        librosa.display.waveshow(self.y, sr=self.sr, ax=ax)
        ax.set_title('Dạng Sóng Âm Thanh')
        ax.set_xlabel('Thời gian (s)')
        ax.set_ylabel('Biên độ')

        # 2. Spectrogram
        ax = axes[0, 1]
        D = librosa.amplitude_to_db(np.abs(librosa.stft(self.y)), ref=np.max)
        img = librosa.display.specshow(D, sr=self.sr, x_axis='time', y_axis='hz', ax=ax)
        ax.set_title('Spectrogram')
        fig.colorbar(img, ax=ax, format='%+2.0f dB')

        # 3. Mel Spectrogram
        ax = axes[1, 0]
        S = librosa.feature.melspectrogram(y=self.y, sr=self.sr)
        S_db = librosa.amplitude_to_db(S, ref=np.max)
        img = librosa.display.specshow(S_db, sr=self.sr, x_axis='time', y_axis='mel', ax=ax)
        ax.set_title('Mel Spectrogram')
        fig.colorbar(img, ax=ax, format='%+2.0f dB')

        # 4. Chromagram
        ax = axes[1, 1]
        chroma = librosa.feature.chroma_cqt(y=self.y, sr=self.sr)
        img = librosa.display.specshow(chroma, sr=self.sr, x_axis='time', y_axis='chroma', ax=ax)
        ax.set_title('Chromagram')
        fig.colorbar(img, ax=ax)

        # 5. Spectral Features
        ax = axes[2, 0]
        times = librosa.times_like(librosa.feature.spectral_centroid(y=self.y, sr=self.sr)[0])
        ax.plot(times, librosa.feature.spectral_centroid(y=self.y, sr=self.sr)[0],
                label='Centroid', alpha=0.8)
        ax.plot(times, librosa.feature.spectral_rolloff(y=self.y, sr=self.sr)[0],
                label='Rolloff', alpha=0.8)
        ax.set_title('Đặc Trưng Phổ Tần')
        ax.set_xlabel('Thời gian (s)')
        ax.set_ylabel('Tần số (Hz)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 6. Temporal Features
        ax = axes[2, 1]
        times = librosa.times_like(librosa.feature.zero_crossing_rate(self.y)[0])
        ax.plot(times, librosa.feature.zero_crossing_rate(self.y)[0],
                label='ZCR', alpha=0.8)
        ax2 = ax.twinx()
        ax2.plot(times, librosa.feature.rms(y=self.y)[0],
                 label='RMS', color='orange', alpha=0.8)
        ax.set_title('Đặc Trưng Thời Gian')
        ax.set_xlabel('Thời gian (s)')
        ax.set_ylabel('Zero Crossing Rate')
        ax2.set_ylabel('RMS Energy')
        ax.legend(loc='upper left')
        ax2.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Đã lưu biểu đồ vào: {save_path}")
        plt.close()


def main():
    """Hàm main để chạy demo"""
    import sys

    if len(sys.argv) < 2:
        print("Cách sử dụng: python bamboo_flute_analyzer.py <đường_dẫn_file_âm_thanh>")
        print("\nVí dụ:")
        print("  python bamboo_flute_analyzer.py sao_truc.wav")
        print("  python bamboo_flute_analyzer.py /path/to/audio.mp3")
        print("  python bamboo_flute_analyzer.py /path/to/audio.m4a")
        return

    audio_file = sys.argv[1]

    # Kiểm tra file tồn tại
    if not Path(audio_file).exists():
        print(f"❌ Lỗi: Không tìm thấy file {audio_file}")
        return

    # Tạo analyzer và chạy phân tích
    analyzer = BambooFluteAnalyzer(audio_file)

    try:
        # Chạy phân tích đầy đủ
        results = analyzer.run_full_analysis()

        # In kết quả
        analyzer.print_results(results)

        # Lưu kết quả
        analyzer.save_results(results)

        # Tạo visualization
        analyzer.visualize_results()

        print("✅ Hoàn thành phân tích!")

    except Exception as e:
        print(f"❌ Lỗi khi phân tích: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
