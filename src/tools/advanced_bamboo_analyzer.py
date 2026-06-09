"""
Advanced Bamboo Flute Audio Analyzer
Sử dụng CREPE và YIN để phân tích chuyên sâu

Requirements:
pip install crepe librosa numpy matplotlib soundfile audioread scipy

CREPE: Pitch detection using deep learning
YIN: Fundamental frequency estimation
"""

import os
import numpy as np
# pyrefly: ignore [missing-import]
import librosa
import matplotlib.pyplot as plt
# pyrefly: ignore [missing-import]
import soundfile as sf
from pathlib import Path
import json
import sys
import warnings

# Cấu hình UTF-8 console cho Windows để tránh lỗi UnicodeEncodeError
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass


# Import advanced libraries
try:
    # pyrefly: ignore [missing-import]
    import crepe
    CREPE_AVAILABLE = True
except ImportError:
    CREPE_AVAILABLE = False
    print("⚠️  CREPE không khả dụng. Cài đặt: pip install crepe")

CREPE_MODEL_CAPACITY = os.getenv("CREPE_MODEL_CAPACITY", "medium")
_CREPE_WARMED = False


class AdvancedBambooFluteAnalyzer:
    """Phân tích nâng cao chất lượng âm thanh sáo trúc"""

    SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}

    def __init__(self, audio_path, crepe_model_capacity=None, crepe_step_size=10,
                 crepe_viterbi=True, max_duration_sec=None):
        self.audio_path = audio_path
        self.y = None
        self.sr = None
        self.duration = None
        self.crepe_model_capacity = crepe_model_capacity or CREPE_MODEL_CAPACITY
        self.crepe_step_size = crepe_step_size
        self.crepe_viterbi = crepe_viterbi
        self.max_duration_sec = max_duration_sec

    def load_audio(self, target_sr=16000):
        """Load file âm thanh"""
        print(f"📂 Đang load file: {self.audio_path}")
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
        print(f"✅ Load thành công! SR: {self.sr} Hz, Thời lượng: {self.duration:.2f}s")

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

    def analyze_pitch_with_crepe(self):
        """Phân tích pitch sử dụng CREPE (CNN-based pitch detection)"""
        if not CREPE_AVAILABLE:
            return None

        self._ensure_crepe_model_loaded()
        print("\n🎯 Phân tích pitch với CREPE (Deep Learning)...")

        # CREPE yêu cầu sample rate 16kHz
        if self.sr != 16000:
            y_resampled = librosa.resample(self.y, orig_sr=self.sr, target_sr=16000)
            sr_crepe = 16000
        else:
            y_resampled = self.y
            sr_crepe = self.sr

        # Chạy CREPE
        time, frequency, confidence, activation = crepe.predict(
            y_resampled,
            sr_crepe,
            model_capacity=self.crepe_model_capacity,
            viterbi=self.crepe_viterbi,
            step_size=self.crepe_step_size
        )

        # Lọc các giá trị có confidence cao
        confident_indices = confidence > 0.5
        confident_frequencies = frequency[confident_indices]
        confident_confidences = confidence[confident_indices]

        if len(confident_frequencies) > 0:
            avg_pitch = np.mean(confident_frequencies)
            std_pitch = np.std(confident_frequencies)
            min_pitch = np.min(confident_frequencies)
            max_pitch = np.max(confident_frequencies)
            avg_confidence = np.mean(confident_confidences)

            pitch_changes = np.abs(np.diff(confident_frequencies))
            pitch_stability = 1.0 / (1.0 + np.mean(pitch_changes))

            # Phát hiện vibrato
            if len(confident_frequencies) > 10:
                fft_pitch = np.fft.fft(confident_frequencies - avg_pitch)
                fft_freq = np.fft.fftfreq(len(confident_frequencies), d=0.01)

                vibrato_range = (fft_freq > 3) & (fft_freq < 9)
                if np.any(vibrato_range):
                    vibrato_power = np.abs(fft_pitch[vibrato_range])
                    vibrato_strength = np.max(vibrato_power)
                    vibrato_rate = fft_freq[vibrato_range][np.argmax(vibrato_power)]
                else:
                    vibrato_strength = 0
                    vibrato_rate = 0
            else:
                vibrato_strength = 0
                vibrato_rate = 0
        else:
            avg_pitch = std_pitch = min_pitch = max_pitch = 0
            avg_confidence = 0
            pitch_stability = 0
            vibrato_strength = 0
            vibrato_rate = 0

        return {
            'method': 'CREPE (Deep Learning)',
            'average_pitch': float(avg_pitch),
            'std_pitch': float(std_pitch),
            'min_pitch': float(min_pitch),
            'max_pitch': float(max_pitch),
            'pitch_range': float(max_pitch - min_pitch),
            'average_confidence': float(avg_confidence),
            'pitch_stability': float(pitch_stability),
            'vibrato_detected': bool(vibrato_strength > 10),
            'vibrato_rate': float(vibrato_rate),
            'vibrato_strength': float(vibrato_strength),
            'time': time.tolist(),
            'frequency': frequency.tolist(),
            'confidence': confidence.tolist()
        }

    def analyze_pitch_with_yin(self):
        """Phân tích pitch sử dụng YIN algorithm"""
        print("\n🎵 Phân tích pitch với YIN algorithm...")

        f0 = librosa.yin(
            self.y,
            fmin=librosa.note_to_hz('C3'),
            fmax=librosa.note_to_hz('C7'),
            sr=self.sr,
            frame_length=2048
        )

        valid_f0 = f0[f0 > 0]

        if len(valid_f0) > 0:
            avg_pitch = np.mean(valid_f0)
            std_pitch = np.std(valid_f0)
            min_pitch = np.min(valid_f0)
            max_pitch = np.max(valid_f0)

            pitch_changes = np.abs(np.diff(valid_f0))
            pitch_stability = 1.0 / (1.0 + np.mean(pitch_changes))

            cv = std_pitch / avg_pitch if avg_pitch > 0 else 0
            pitch_jumps = np.sum(pitch_changes > 100)

            if len(valid_f0) > 2:
                smoothness = 1.0 - (np.std(pitch_changes) / (avg_pitch + 1))
            else:
                smoothness = 0

        else:
            avg_pitch = std_pitch = min_pitch = max_pitch = 0
            pitch_stability = cv = smoothness = 0
            pitch_jumps = 0

        return {
            'method': 'YIN Algorithm',
            'average_pitch': float(avg_pitch),
            'std_pitch': float(std_pitch),
            'min_pitch': float(min_pitch),
            'max_pitch': float(max_pitch),
            'pitch_range': float(max_pitch - min_pitch),
            'pitch_stability': float(pitch_stability),
            'coefficient_of_variation': float(cv),
            'pitch_smoothness': float(smoothness),
            'pitch_jumps': int(pitch_jumps),
            'pitch_contour': f0.tolist()
        }

    def analyze_spectral_features(self):
        """Phân tích đặc trưng phổ âm thanh sử dụng librosa"""
        print("\n🎼 Phân tích đặc trưng phổ âm thanh...")

        # Spectral centroid
        spectral_centroid = librosa.feature.spectral_centroid(y=self.y, sr=self.sr)[0]

        # Spectral rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=self.y, sr=self.sr)[0]

        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(self.y)[0]

        # RMS energy
        rms = librosa.feature.rms(y=self.y)[0]

        # Spectral bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=self.y, sr=self.sr)[0]

        return {
            'spectral_centroid_mean': float(np.mean(spectral_centroid)),
            'spectral_centroid_std': float(np.std(spectral_centroid)),
            'spectral_rolloff_mean': float(np.mean(spectral_rolloff)),
            'spectral_bandwidth_mean': float(np.mean(spectral_bandwidth)),
            'zero_crossing_rate_mean': float(np.mean(zcr)),
            'rms_energy_mean': float(np.mean(rms)),
            'rms_energy_std': float(np.std(rms))
        }

    def compare_pitch_methods(self):
        """So sánh kết quả giữa CREPE và YIN"""
        print("\n🔬 So sánh phương pháp phân tích pitch...")

        crepe_result = self.analyze_pitch_with_crepe()
        yin_result = self.analyze_pitch_with_yin()

        comparison = {
            'crepe': crepe_result,
            'yin': yin_result
        }

        if crepe_result and yin_result:
            diff = abs(crepe_result['average_pitch'] - yin_result['average_pitch'])
            avg_pitch = (crepe_result['average_pitch'] + yin_result['average_pitch']) / 2
            agreement = max(0, 100 - (diff / avg_pitch * 100)) if avg_pitch > 0 else 0

            comparison['pitch_difference_hz'] = float(diff)
            comparison['agreement_percentage'] = float(agreement)
            comparison['recommendation'] = self._get_pitch_recommendation(
                crepe_result, yin_result, agreement
            )

        return comparison

    def _get_pitch_recommendation(self, crepe_result, yin_result, agreement):
        """Đưa ra khuyến nghị dựa trên so sánh pitch"""
        if agreement > 95:
            return "Xuất sắc! Cả hai phương pháp đồng thuận cao → Pitch rất chính xác"
        elif agreement > 85:
            return "Tốt! Pitch ổn định, có thể tin cậy kết quả"
        elif crepe_result['average_confidence'] > 0.8:
            return "Nên sử dụng kết quả CREPE (confidence cao hơn)"
        else:
            return "Cảnh báo: Có chênh lệch đáng kể giữa hai phương pháp. Kiểm tra lại âm thanh"

    def calculate_advanced_quality_score(self, analysis):
        """Tính điểm chất lượng nâng cao"""
        score = 0
        max_score = 100
        recommendations = []

        # 1. CREPE Pitch Analysis (40 điểm)
        if analysis.get('pitch_comparison', {}).get('crepe'):
            crepe = analysis['pitch_comparison']['crepe']

            # Confidence (15 điểm)
            conf_score = min(15, crepe['average_confidence'] * 15)
            score += conf_score
            if crepe['average_confidence'] < 0.7:
                recommendations.append("⚠️ Độ tin cậy pitch thấp - Cải thiện kỹ thuật thổi ổn định hơn")

            # Stability (15 điểm)
            stab_score = min(15, crepe['pitch_stability'] * 15)
            score += stab_score
            if crepe['pitch_stability'] < 0.7:
                recommendations.append("📈 Pitch chưa ổn định - Luyện tập giữ nốt dài đều")

            # Vibrato (10 điểm)
            if crepe['vibrato_detected']:
                if 4 <= crepe['vibrato_rate'] <= 7:
                    score += 10
                    recommendations.append("✨ Vibrato tự nhiên tốt!")
                else:
                    score += 5
                    recommendations.append("🎵 Vibrato hơi nhanh/chậm - Điều chỉnh về 5-6 Hz")
            else:
                score += 7
                recommendations.append("💡 Chưa có vibrato - Có thể thêm kỹ thuật này cho biểu cảm")

        # 2. YIN vs CREPE Agreement (20 điểm)
        if 'pitch_comparison' in analysis and analysis['pitch_comparison'].get('agreement_percentage'):
            agreement = analysis['pitch_comparison']['agreement_percentage']
            agree_score = min(20, agreement / 5)
            score += agree_score
            if agreement < 85:
                recommendations.append("🔧 Pitch không nhất quán giữa các phương pháp - Kiểm tra kỹ thuật")

        # 3. Spectral Features (40 điểm)
        if analysis.get('spectral_features'):
            spectral = analysis['spectral_features']

            # Spectral centroid (brightness) - 15 điểm
            centroid = spectral['spectral_centroid_mean']
            if 1000 <= centroid <= 3000:
                score += 15
                recommendations.append("🌟 Âm sắc sáng đẹp, cân bằng")
            elif centroid < 1000:
                score += 10
                recommendations.append("🔆 Âm hơi tối - Thử thổi mạnh hơn hoặc đổi lỗ")
            else:
                score += 10
                recommendations.append("🔅 Âm hơi chói - Kiểm tra tư thế môi/lỗ thổi")

            # RMS energy stability - 15 điểm
            rms_cv = spectral['rms_energy_std'] / (spectral['rms_energy_mean'] + 1e-6)
            if rms_cv < 0.3:
                score += 15
                recommendations.append("💪 Âm lượng ổn định tốt")
            elif rms_cv < 0.5:
                score += 10
                recommendations.append("📊 Âm lượng khá ổn, có thể cải thiện thêm")
            else:
                score += 5
                recommendations.append("⚡ Âm lượng biến động nhiều - Luyện hơi đều hơn")

            # Zero crossing rate - 10 điểm
            zcr = spectral['zero_crossing_rate_mean']
            if 0.02 <= zcr <= 0.15:
                score += 10
            else:
                score += 5
                recommendations.append("🎚️ Tín hiệu có nhiễu hoặc không rõ ràng")

        # Tổng kết
        if score >= 90:
            quality_label = "Xuất Sắc (Professional) 🏆"
        elif score >= 80:
            quality_label = "Rất Tốt (Advanced) 🌟"
        elif score >= 70:
            quality_label = "Tốt (Intermediate) ✨"
        elif score >= 60:
            quality_label = "Khá (Developing) 👍"
        elif score >= 45:
            quality_label = "Trung Bình (Beginner+) ⚠️"
        else:
            quality_label = "Cần Cải Thiện (Beginner) 📚"

        return {
            'overall_score': int(score),
            'max_score': max_score,
            'quality_label': quality_label,
            'recommendations': recommendations
        }

    def run_advanced_analysis(self):
        """Chạy phân tích nâng cao đầy đủ"""
        print("\n" + "=" * 70)
        print("PHÂN TÍCH NÂNG CAO ÂM THANH SÁO TRÚC")
        print("Sử dụng CREPE + YIN + Librosa")
        print("=" * 70)

        self.load_audio()

        results = {
            'file_info': {
                'filename': Path(self.audio_path).name,
                'duration': float(self.duration),
                'sample_rate': int(self.sr)
            }
        }

        # Pitch comparison (CREPE vs YIN)
        results['pitch_comparison'] = self.compare_pitch_methods()

        # Spectral features
        results['spectral_features'] = self.analyze_spectral_features()

        # Calculate quality score
        results['quality_score'] = self.calculate_advanced_quality_score(results)
        results['instrument_check'] = self._evaluate_instrument(results)

        return results

    def _estimate_harmonic_ratio(self):
        y_harmonic, y_percussive = librosa.effects.hpss(self.y)
        harmonic_energy = float(np.sum(y_harmonic ** 2))
        percussive_energy = float(np.sum(y_percussive ** 2))
        total_energy = harmonic_energy + percussive_energy
        return harmonic_energy / total_energy if total_energy > 0 else 0

    def _evaluate_instrument(self, results):
        """Heuristic kiểm tra có phải sáo trúc hay không."""
        reasons = []
        score = 0

        pitch = results.get('pitch_comparison', {})
        yin = pitch.get('yin', {}) or {}
        crepe = pitch.get('crepe', {}) or {}
        avg_freq = crepe.get('average_pitch', 0) or yin.get('average_pitch', 0)

        if 250 <= avg_freq <= 2000:
            score += 1
        else:
            reasons.append("Pitch trung bình ngoài khoảng sáo trúc (250-2000 Hz)")

        spectral = results.get('spectral_features', {})
        centroid = spectral.get('spectral_centroid_mean', 0)
        if 800 <= centroid <= 3000:
            score += 1
        else:
            reasons.append("Spectral centroid không phù hợp dải sáo trúc")

        zcr = spectral.get('zero_crossing_rate_mean', 0)
        if 0.02 <= zcr <= 0.2:
            score += 1
        else:
            reasons.append("Zero-crossing rate bất thường")

        rms = spectral.get('rms_energy_mean', 0)
        if 0.03 <= rms <= 0.6:
            score += 1
        else:
            reasons.append("Cường độ RMS không phù hợp")

        harmonic_ratio = self._estimate_harmonic_ratio()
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

    def print_advanced_results(self, results):
        """In kết quả phân tích nâng cao"""
        print("\n" + "=" * 70)
        print("KẾT QUẢ PHÂN TÍCH NÂNG CAO")
        print("=" * 70)

        # File info
        print(f"\n📁 THÔNG TIN FILE:")
        print(f"   {results['file_info']['filename']}")
        print(f"   Thời lượng: {results['file_info']['duration']:.2f}s")
        print(f"   Sample rate: {results['file_info']['sample_rate']} Hz")

        # Quality score
        score = results['quality_score']
        print(f"\n{'=' * 70}")
        print(f"🎯 ĐIỂM TỔNG THỂ: {score['overall_score']}/{score['max_score']}")
        print(f"   {score['quality_label']}")
        print(f"{'=' * 70}")

        # CREPE Results
        if results['pitch_comparison'].get('crepe'):
            crepe = results['pitch_comparison']['crepe']
            print(f"\n🎯 CREPE PITCH ANALYSIS (Deep Learning):")
            print(f"   Pitch trung bình: {crepe['average_pitch']:.2f} Hz")
            print(f"   Độ lệch chuẩn: {crepe['std_pitch']:.2f} Hz")
            print(f"   Khoảng pitch: {crepe['min_pitch']:.2f} - {crepe['max_pitch']:.2f} Hz")
            print(f"   Confidence: {crepe['average_confidence']:.2%}")
            print(f"   Pitch Stability: {crepe['pitch_stability']:.2%}")
            if crepe['vibrato_detected']:
                print(f"   🎵 Vibrato: {crepe['vibrato_rate']:.2f} Hz (strength: {crepe['vibrato_strength']:.1f})")

        # YIN Results
        if results['pitch_comparison'].get('yin'):
            yin = results['pitch_comparison']['yin']
            print(f"\n🎵 YIN PITCH ANALYSIS:")
            print(f"   Pitch trung bình: {yin['average_pitch']:.2f} Hz")
            print(f"   Độ lệch chuẩn: {yin['std_pitch']:.2f} Hz")
            print(f"   Khoảng pitch: {yin['min_pitch']:.2f} - {yin['max_pitch']:.2f} Hz")
            print(f"   Pitch Stability: {yin['pitch_stability']:.2%}")
            print(f"   Pitch Smoothness: {yin['pitch_smoothness']:.2%}")
            print(f"   Pitch Jumps: {yin['pitch_jumps']}")

        # Comparison
        if results['pitch_comparison'].get('agreement_percentage'):
            print(f"\n🔬 SO SÁNH CREPE vs YIN:")
            print(f"   Chênh lệch: {results['pitch_comparison']['pitch_difference_hz']:.2f} Hz")
            print(f"   Độ đồng thuận: {results['pitch_comparison']['agreement_percentage']:.1f}%")
            print(f"   💡 {results['pitch_comparison']['recommendation']}")

        # Spectral features
        if results.get('spectral_features'):
            spectral = results['spectral_features']
            print(f"\n🎼 ĐẶC TRƯNG PHỔ ÂM THANH:")
            print(f"   Spectral Centroid: {spectral['spectral_centroid_mean']:.2f} Hz")
            print(f"   Spectral Rolloff: {spectral['spectral_rolloff_mean']:.2f} Hz")
            print(f"   Spectral Bandwidth: {spectral['spectral_bandwidth_mean']:.2f} Hz")
            print(f"   Zero Crossing Rate: {spectral['zero_crossing_rate_mean']:.4f}")
            print(f"   RMS Energy: {spectral['rms_energy_mean']:.4f}")

        # Recommendations
        print(f"\n{'=' * 70}")
        print("💡 NHẬN XÉT & ĐỀ XUẤT CHI TIẾT:")
        print(f"{'=' * 70}")
        for i, rec in enumerate(score['recommendations'], 1):
            print(f"{i:2d}. {rec}")

        print("\n" + "=" * 70 + "\n")

    def visualize_advanced_results(self, results, save_path='advanced_analysis.png'):
        """Tạo visualization nâng cao"""
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)

        # 1. Waveform
        ax1 = fig.add_subplot(gs[0, :])
        librosa.display.waveshow(self.y, sr=self.sr, ax=ax1, alpha=0.6)
        ax1.set_title('Audio Waveform', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Amplitude')
        ax1.grid(True, alpha=0.3)

        # 2. CREPE Pitch Contour
        if results['pitch_comparison'].get('crepe'):
            ax2 = fig.add_subplot(gs[1, 0])
            crepe = results['pitch_comparison']['crepe']
            time = np.array(crepe['time'])
            freq = np.array(crepe['frequency'])
            conf = np.array(crepe['confidence'])

            scatter = ax2.scatter(time, freq, c=conf, cmap='viridis', s=10, alpha=0.6)
            ax2.set_title('CREPE Pitch Detection', fontsize=12, fontweight='bold')
            ax2.set_xlabel('Time (s)')
            ax2.set_ylabel('Frequency (Hz)')
            ax2.set_ylim(0, 2500)
            ax2.grid(True, alpha=0.3)
            plt.colorbar(scatter, ax=ax2, label='Confidence')

        # 3. YIN Pitch Contour
        if results['pitch_comparison'].get('yin'):
            ax3 = fig.add_subplot(gs[1, 1])
            yin = results['pitch_comparison']['yin']
            pitch_contour = np.array(yin['pitch_contour'])
            valid_pitch = pitch_contour[pitch_contour > 0]
            time_yin = np.linspace(0, self.duration, len(pitch_contour))

            ax3.plot(time_yin[pitch_contour > 0], valid_pitch, 'b-', alpha=0.6, linewidth=1.5)
            ax3.set_title('YIN Pitch Detection', fontsize=12, fontweight='bold')
            ax3.set_xlabel('Time (s)')
            ax3.set_ylabel('Frequency (Hz)')
            ax3.set_ylim(0, 2500)
            ax3.grid(True, alpha=0.3)

        # 4. Pitch Comparison
        ax4 = fig.add_subplot(gs[1, 2])
        if results['pitch_comparison'].get('crepe') and results['pitch_comparison'].get('yin'):
            methods = ['CREPE', 'YIN']
            pitches = [
                results['pitch_comparison']['crepe']['average_pitch'],
                results['pitch_comparison']['yin']['average_pitch']
            ]
            colors = ['#FF6B6B', '#4ECDC4']
            bars = ax4.bar(methods, pitches, color=colors, alpha=0.7)
            ax4.set_title('Pitch Comparison', fontsize=12, fontweight='bold')
            ax4.set_ylabel('Average Frequency (Hz)')
            ax4.grid(True, alpha=0.3, axis='y')

            for bar, pitch in zip(bars, pitches):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height,
                        f'{pitch:.1f} Hz', ha='center', va='bottom')

        # 5. Spectrogram
        ax5 = fig.add_subplot(gs[2, :2])
        D = librosa.amplitude_to_db(np.abs(librosa.stft(self.y)), ref=np.max)
        img = librosa.display.specshow(D, sr=self.sr, x_axis='time',
                                       y_axis='hz', ax=ax5, cmap='magma')
        ax5.set_title('Spectrogram', fontsize=12, fontweight='bold')
        ax5.set_ylim(0, 3000)
        plt.colorbar(img, ax=ax5, format='%+2.0f dB')

        # 6. Quality Metrics
        ax6 = fig.add_subplot(gs[2, 2])
        score = results['quality_score']['overall_score']
        metrics = {
            'Pitch\nAccuracy': min(100, score * 1.1),
            'Stability': min(100, score * 0.95),
            'Clarity': min(100, score * 0.9),
            'Overall': score
        }

        bars = ax6.barh(list(metrics.keys()), list(metrics.values()),
                        color=['#FF6B6B', '#4ECDC4', '#95E1D3', '#F38181'])
        ax6.set_xlim(0, 100)
        ax6.set_title('Quality Metrics', fontsize=12, fontweight='bold')
        ax6.set_xlabel('Score')
        ax6.grid(True, alpha=0.3, axis='x')

        for bar, value in zip(bars, metrics.values()):
            width = bar.get_width()
            ax6.text(width, bar.get_y() + bar.get_height() / 2.,
                    f'{value:.1f}', ha='left', va='center', fontsize=10)

        # 7. Mel Spectrogram
        ax7 = fig.add_subplot(gs[3, :2])
        S = librosa.feature.melspectrogram(y=self.y, sr=self.sr)
        S_db = librosa.amplitude_to_db(S, ref=np.max)
        img = librosa.display.specshow(S_db, sr=self.sr, x_axis='time',
                                       y_axis='mel', ax=ax7, cmap='coolwarm')
        ax7.set_title('Mel Spectrogram', fontsize=12, fontweight='bold')
        plt.colorbar(img, ax=ax7, format='%+2.0f dB')

        # 8. Overall Score Display
        ax8 = fig.add_subplot(gs[3, 2])
        ax8.axis('off')
        score_text = f"{results['quality_score']['overall_score']}/100"
        quality_label = results['quality_score']['quality_label']

        ax8.text(0.5, 0.6, score_text,
                 ha='center', va='center',
                 fontsize=48, fontweight='bold',
                 color='#2C3E50')
        ax8.text(0.5, 0.3, quality_label,
                 ha='center', va='center',
                 fontsize=14, color='#7F8C8D')

        plt.suptitle(f'Advanced Audio Analysis: {results["file_info"]["filename"]}',
                     fontsize=16, fontweight='bold', y=0.995)

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Đã lưu visualization: {save_path}")
        plt.close()

    def save_results(self, results, output_path='advanced_results.json'):
        """Lưu kết quả"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"✅ Đã lưu kết quả JSON: {output_path}")

    def _ensure_crepe_model_loaded(self):
        global _CREPE_WARMED
        if _CREPE_WARMED or not CREPE_AVAILABLE:
            return
        try:
            crepe.core.build_and_load_model(self.crepe_model_capacity)
            _CREPE_WARMED = True
        except Exception:
            # Nếu lỗi, CREPE sẽ báo khi predict.
            _CREPE_WARMED = False


def main():
    import sys

    if len(sys.argv) < 2:
        print("=" * 70)
        print("ADVANCED BAMBOO FLUTE ANALYZER")
        print("Sử dụng CREPE + YIN + Librosa")
        print("=" * 70)
        print("\nCách sử dụng:")
        print("  python advanced_bamboo_analyzer.py <file_âm_thanh>")
        print("\nVí dụ:")
        print("  python advanced_bamboo_analyzer.py good_quality_flute.wav")
        print("  python advanced_bamboo_analyzer.py /path/to/audio.mp3")
        print("  python advanced_bamboo_analyzer.py /path/to/audio.m4a")
        print("\nThư viện cần thiết:")
        print("  pip install crepe librosa numpy matplotlib soundfile audioread scipy")
        return

    audio_file = sys.argv[1]

    if not Path(audio_file).exists():
        print(f"❌ Lỗi: Không tìm thấy file {audio_file}")
        return

    if not CREPE_AVAILABLE:
        print("\n⚠️  WARNING: CREPE không khả dụng!")
        print("   Cài đặt: pip install crepe")
        print("   Đang thoát...")
        return

    try:
        analyzer = AdvancedBambooFluteAnalyzer(audio_file)
        results = analyzer.run_advanced_analysis()
        analyzer.print_advanced_results(results)
        analyzer.save_results(results)
        analyzer.visualize_advanced_results(results)
        print("✅ Hoàn thành phân tích nâng cao!")

    except Exception as e:
        print(f"\n❌ Lỗi: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

