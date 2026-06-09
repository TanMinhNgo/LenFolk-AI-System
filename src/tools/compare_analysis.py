"""
Comparison Script - So sánh kết quả giữa phân tích cơ bản và nâng cao

Chạy cả 2 phiên bản và so sánh kết quả
"""

import subprocess
import json
import sys
from pathlib import Path


def run_basic_analysis(audio_file):
    """Chạy phân tích cơ bản"""
    print("\n" + "=" * 70)
    print("🔵 CHẠY PHÂN TÍCH CƠ BẢN (Librosa)")
    print("=" * 70)

    try:
        result = subprocess.run(
            ['python', 'bamboo_flute_analyzer.py', audio_file],
            capture_output=True,
            text=True
        )

        # Load kết quả JSON
        if Path('analysis_results.json').exists():
            with open('analysis_results.json', 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            print("⚠️  Không tìm thấy kết quả cơ bản")
            return None
    except Exception as e:
        print(f"❌ Lỗi chạy phân tích cơ bản: {e}")
        return None


def run_advanced_analysis(audio_file):
    """Chạy phân tích nâng cao"""
    print("\n" + "=" * 70)
    print("🟢 CHẠY PHÂN TÍCH NÂNG CAO (CREPE + YIN + Essentia)")
    print("=" * 70)

    try:
        result = subprocess.run(
            ['python', 'advanced_bamboo_analyzer.py', audio_file],
            capture_output=True,
            text=True
        )

        # Load kết quả JSON
        if Path('advanced_results.json').exists():
            with open('advanced_results.json', 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            print("⚠️  Không tìm thấy kết quả nâng cao")
            return None
    except Exception as e:
        print(f"❌ Lỗi chạy phân tích nâng cao: {e}")
        return None


def compare_results(basic, advanced):
    """So sánh kết quả 2 phiên bản"""
    print("\n" + "=" * 70)
    print("📊 SO SÁNH KẾT QUẢ")
    print("=" * 70)

    if not basic or not advanced:
        print("❌ Thiếu dữ liệu để so sánh")
        return

    # So sánh điểm số
    print("\n🎯 ĐIỂM TỔNG THỂ:")
    basic_score = basic['quality_score']['overall_score']
    advanced_score = advanced['quality_score']['overall_score']

    print(f"   Cơ bản:   {basic_score}/100 ({basic['quality_score']['quality_label']})")
    print(f"   Nâng cao: {advanced_score}/100 ({advanced['quality_score']['quality_label']})")
    print(f"   Chênh lệch: {abs(advanced_score - basic_score)} điểm")

    # So sánh pitch
    print("\n🎼 PITCH ANALYSIS:")

    # Basic pitch
    basic_pitch = basic['pitch_analysis']['average_frequency']
    print(f"   Cơ bản (YIN):    {basic_pitch:.2f} Hz")

    # Advanced pitch methods
    if advanced.get('pitch_comparison'):
        if advanced['pitch_comparison'].get('crepe'):
            crepe_pitch = advanced['pitch_comparison']['crepe']['average_pitch']
            print(f"   Nâng cao (CREPE): {crepe_pitch:.2f} Hz")
            print(f"      → Chênh lệch với cơ bản: {abs(crepe_pitch - basic_pitch):.2f} Hz")
            print(f"      → Confidence: {advanced['pitch_comparison']['crepe']['average_confidence']:.2%}")

        if advanced['pitch_comparison'].get('yin'):
            yin_pitch = advanced['pitch_comparison']['yin']['average_pitch']
            print(f"   Nâng cao (YIN):   {yin_pitch:.2f} Hz")
            print(f"      → Chênh lệch với cơ bản: {abs(yin_pitch - basic_pitch):.2f} Hz")

    # So sánh spectral features
    print("\n📊 SPECTRAL FEATURES:")

    basic_centroid = basic['spectral_features']['spectral_centroid_mean']
    print(f"   Spectral Centroid:")
    print(f"      Cơ bản: {basic_centroid:.2f} Hz")

    # So sánh temporal features
    print("\n🌊 TEMPORAL FEATURES:")

    basic_zcr = basic['temporal_features']['zero_crossing_rate_mean']
    basic_rms = basic['temporal_features']['rms_energy_mean']
    print(f"   Zero Crossing Rate:")
    print(f"      Cơ bản: {basic_zcr:.4f}")
    print(f"   RMS Energy:")
    print(f"      Cơ bản: {basic_rms:.4f}")

    # Tính năng độc quyền của phiên bản nâng cao
    print("\n🌟 TÍNH NĂNG NÂNG CAO (Chỉ có ở phiên bản nâng cao):")

    if advanced.get('pitch_comparison', {}).get('crepe'):
        crepe = advanced['pitch_comparison']['crepe']
        print(f"\n   🎯 CREPE Analysis:")
        print(f"      • Pitch Stability: {crepe['pitch_stability']:.2%}")
        if crepe['vibrato_detected']:
            print(f"      • Vibrato phát hiện: {crepe['vibrato_rate']:.1f} Hz")
        else:
            print(f"      • Không phát hiện vibrato")

    if advanced.get('essentia'):
        print(f"\n   🎼 Essentia Analysis:")

        if advanced['essentia'].get('inharmonicity'):
            inharm = advanced['essentia']['inharmonicity']['average']
            print(f"      • Inharmonicity: {inharm:.4f}")
            if inharm < 0.1:
                print(f"        → Rất hài hòa ✓")
            elif inharm < 0.3:
                print(f"        → Khá hài hòa")
            else:
                print(f"        → Thiếu hài hòa ✗")

        if advanced['essentia'].get('pitch_salience'):
            salience = advanced['essentia']['pitch_salience']['average']
            print(f"      • Pitch Salience: {salience:.4f}")
            if salience > 0.7:
                print(f"        → Pitch rất rõ ràng ✓")
            elif salience > 0.5:
                print(f"        → Pitch khá rõ")
            else:
                print(f"        → Pitch không rõ ✗")

        if advanced['essentia'].get('rhythm'):
            rhythm = advanced['essentia']['rhythm']
            print(f"      • BPM: {rhythm['bpm']:.1f}")
            print(f"      • Rhythm Regularity: {rhythm['rhythm_regularity']:.2%}")

    # Đề xuất
    print("\n" + "=" * 70)
    print("💡 KẾT LUẬN:")
    print("=" * 70)

    recommendations = []

    if advanced_score > basic_score + 5:
        recommendations.append("✓ Phân tích nâng cao cho điểm cao hơn đáng kể")
    elif advanced_score < basic_score - 5:
        recommendations.append("⚠ Phân tích cơ bản cho điểm cao hơn - cần xem xét")
    else:
        recommendations.append("✓ Kết quả 2 phiên bản tương đương")

    # So sánh pitch accuracy
    if advanced.get('pitch_comparison', {}).get('agreement_percentage'):
        agreement = advanced['pitch_comparison']['agreement_percentage']
        if agreement > 95:
            recommendations.append("✓ CREPE và YIN đồng ý cao - kết quả rất đáng tin cậy")
        elif agreement > 85:
            recommendations.append("✓ CREPE và YIN tương đồng - kết quả đáng tin cậy")
        else:
            recommendations.append("⚠ CREPE và YIN có khác biệt - nên xem xét kỹ")

    # Crepe confidence
    if advanced.get('pitch_comparison', {}).get('crepe', {}).get('average_confidence', 0) > 0.8:
        recommendations.append("✓ CREPE confidence cao - pitch detection rất chính xác")

    # Essentia insights
    if advanced.get('essentia', {}).get('inharmonicity', {}).get('average', 1) < 0.1:
        recommendations.append("✓ Essentia: Âm thanh rất hài hòa")

    if advanced.get('essentia', {}).get('pitch_salience', {}).get('average', 0) > 0.7:
        recommendations.append("✓ Essentia: Pitch rất rõ ràng và nổi bật")

    for i, rec in enumerate(recommendations, 1):
        print(f"{i}. {rec}")

    print("\n" + "=" * 70)
    print("\n📈 KHUYẾN NGHỊ SỬ DỤNG:")
    print("   • Phân tích cơ bản: Nhanh, phù hợp cho đánh giá sơ bộ")
    print("   • Phân tích nâng cao: Chính xác hơn, phù hợp cho đánh giá chuyên sâu")
    print("   • Nếu cần kết quả nhanh: Dùng phiên bản cơ bản")
    print("   • Nếu cần độ chính xác cao: Dùng phiên bản nâng cao")
    print("=" * 70)


def main():
    if len(sys.argv) < 2:
        print("=" * 70)
        print("COMPARISON TOOL - So sánh phân tích cơ bản vs nâng cao")
        print("=" * 70)
        print("\nCách sử dụng:")
        print("  python compare_analysis.py <file_âm_thanh>")
        print("\nVí dụ:")
        print("  python compare_analysis.py good_quality_flute.wav")
        print("\nChương trình sẽ:")
        print("  1. Chạy phân tích cơ bản (bamboo_flute_analyzer.py)")
        print("  2. Chạy phân tích nâng cao (advanced_bamboo_analyzer.py)")
        print("  3. So sánh kết quả 2 phiên bản")
        return

    audio_file = sys.argv[1]

    if not Path(audio_file).exists():
        print(f"❌ Lỗi: Không tìm thấy file {audio_file}")
        return

    print("=" * 70)
    print(f"📁 File: {audio_file}")
    print("=" * 70)

    # Chạy cả 2 phiên bản
    basic_results = run_basic_analysis(audio_file)
    advanced_results = run_advanced_analysis(audio_file)

    # So sánh
    compare_results(basic_results, advanced_results)

    print("\n✅ Hoàn thành so sánh!")


if __name__ == "__main__":
    main()