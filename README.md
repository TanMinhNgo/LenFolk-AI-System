# 🎋 Bamboo Flute Audio Quality Analyzer

Công cụ phân tích chất lượng âm thanh sáo trúc sử dụng Librosa và các kỹ thuật xử lý tín hiệu âm thanh.

## ✨ Tính Năng

- **Phân tích cao độ (Pitch)**: Xác định tần số trung bình, độ dao động và khoảng tần số
- **Đặc trưng phổ tần**: Spectral Centroid, Rolloff, Bandwidth, Contrast, Flatness
- **Đặc trưng thời gian**: Zero Crossing Rate, RMS Energy, Tempo
- **MFCC**: Mel-frequency cepstral coefficients cho nhận dạng âm thanh
- **Phân tích hài hòa**: Tách thành phần hài và tiếng ồn
- **Đánh giá chất lượng**: Tính điểm tổng thể (0-100) và đưa ra nhận xét
- **Visualization**: Tạo biểu đồ trực quan cho các đặc trưng âm thanh

## 📋 Yêu Cầu

### Python Dependencies

```bash
pip install librosa numpy matplotlib soundfile audioread --break-system-packages
```

Hoặc cài đặt từ requirements.txt:

```bash
pip install -r requirements.txt --break-system-packages
```

### Các gói cần thiết:
- `librosa >= 0.10.0`: Thư viện phân tích âm thanh
- `numpy`: Xử lý dữ liệu số
- `matplotlib`: Vẽ biểu đồ
- `soundfile`: Đọc/ghi file âm thanh
- `audioread`: Backend đọc MP3/M4A (cần ffmpeg)

### Yêu cầu thêm cho MP3/M4A
- Cài `ffmpeg` để giải mã `.mp3`/`.m4a`

## 🚀 Cách Sử Dụng

### 1. Giao Diện Web (HTML Demo)

Mở file `bamboo_flute_analyzer.html` trong trình duyệt:

```bash
# Linux/Mac
open bamboo_flute_analyzer.html

# Windows
start bamboo_flute_analyzer.html
```

**Tính năng:**
- Upload file âm thanh (drag & drop hoặc chọn file)
- Phân tích tự động và hiển thị kết quả
- Giao diện đẹp, dễ sử dụng
- Hiển thị điểm số và đề xuất cải thiện

**Lưu ý:** Phiên bản HTML này sử dụng dữ liệu mô phỏng. Để phân tích thực tế, sử dụng script Python.

### 2. Python Script (Phân Tích Thực Tế)

Chạy phân tích trên file âm thanh:

```bash
python bamboo_flute_analyzer.py <đường_dẫn_file_âm_thanh>
```

**Ví dụ:**

```bash
# Phân tích file WAV
python bamboo_flute_analyzer.py sao_truc.wav

# Phân tích file MP3
python bamboo_flute_analyzer.py /path/to/music/sao_truc.mp3

# Phân tích file M4A
python bamboo_flute_analyzer.py /path/to/music/sao_truc.m4a

# Phân tích file OGG
python bamboo_flute_analyzer.py recording.ogg
```

**Output:**
- Kết quả phân tích chi tiết in ra console
- File JSON chứa dữ liệu phân tích: `analysis_results.json`
- Biểu đồ visualization: `analysis_plots.png`

### 3. Sử Dụng Như Một Module

```python
from bamboo_flute_analyzer import BambooFluteAnalyzer

# Tạo analyzer
analyzer = BambooFluteAnalyzer('sao_truc.wav')

# Chạy phân tích đầy đủ
results = analyzer.run_full_analysis()

# In kết quả
analyzer.print_results(results)

# Lưu kết quả
analyzer.save_results(results, 'my_results.json')

# Tạo visualization
analyzer.visualize_results('my_plots.png')

# Hoặc phân tích từng phần
analyzer.load_audio()
pitch_data = analyzer.analyze_pitch()
spectral_data = analyzer.analyze_spectral_features()
```

## 📊 Các Chỉ Số Phân Tích

### 1. Phân Tích Cao Độ (Pitch Analysis)

- **Average Frequency**: Tần số trung bình (Hz)
  - Sáo trúc: 250-2000 Hz là tối ưu
- **Frequency Range**: Khoảng tần số
- **Standard Deviation**: Độ ổn định của cao độ

### 2. Đặc Trưng Phổ Tần (Spectral Features)

- **Spectral Centroid**: Đo độ "sáng" của âm thanh
  - Giá trị cao → âm thanh sáng, trong trẻo
  - Tối ưu: 1000-2500 Hz
  
- **Spectral Rolloff**: Tần số chứa 85% năng lượng phổ
  - Phản ánh độ phong phú của âm sắc
  - Tối ưu: 2000-4000 Hz
  
- **Spectral Bandwidth**: Độ rộng phổ tần
  - Đo độ đa dạng của tần số
  
- **Spectral Contrast**: Độ tương phản đỉnh-đáy
  - Giá trị cao → âm thanh sống động
  - Tối ưu: > 15 dB
  
- **Spectral Flatness**: Đo tính "noise-like"
  - Giá trị thấp → âm điệu rõ ràng (tone-like)
  - Giá trị cao → giống tiếng ồn (noise-like)

### 3. Đặc Trưng Thời Gian (Temporal Features)

- **Zero Crossing Rate (ZCR)**: Tần suất đổi dấu
  - Phản ánh độ mượt mà
  - Tối ưu: 0.05-0.15
  
- **RMS Energy**: Năng lượng trung bình
  - Đo cường độ âm thanh
  - Tối ưu: 0.1-0.4

### 4. MFCC (Mel-Frequency Cepstral Coefficients)

- 13 hệ số MFCC chuẩn
- Delta MFCC (tốc độ thay đổi)
- Dùng cho nhận dạng âm thanh và so sánh

### 5. Phân Tích Hài Hòa (Harmony Analysis)

- **Harmonic Ratio**: Tỷ lệ thành phần hài
  - > 0.7: Âm thanh sạch, ít nhiễu
  - 0.5-0.7: Chất lượng khá
  - < 0.5: Nhiều tiếng ồn

## 🎯 Hệ Thống Đánh Giá

### Thang Điểm (0-100)

| Điểm | Đánh Giá | Mô Tả |
|------|----------|-------|
| 85-100 | 🌟 Xuất Sắc | Chất lượng âm thanh rất tốt |
| 70-84 | ✨ Tốt | Chất lượng tốt, có thể cải thiện nhẹ |
| 55-69 | 👍 Khá | Chất lượng ổn, cần cải thiện một số điểm |
| 40-54 | ⚠️ Trung Bình | Cần cải thiện nhiều |
| 0-39 | ❌ Cần Cải Thiện | Chất lượng kém, cần thay đổi đáng kể |

### Tiêu Chí Đánh Giá

1. **Tần số phù hợp** (20 điểm + 5 điểm)
   - Nằm trong khoảng 250-2000 Hz
   - Độ ổn định cao

2. **Độ sáng âm thanh** (20 điểm)
   - Spectral Centroid: 1000-2500 Hz

3. **Độ mượt mà** (15 điểm)
   - Zero Crossing Rate: 0.05-0.15

4. **Cường độ** (15 điểm)
   - RMS Energy: 0.1-0.4

5. **Độ phong phú** (15 điểm)
   - Spectral Contrast > 15 dB

6. **Tính nhạc cao** (15 điểm)
   - Harmonic Ratio > 0.7

## 📈 Ví Dụ Output

### Console Output

```
============================================================
KẾT QUẢ PHÂN TÍCH
============================================================

📁 THÔNG TIN FILE:
   Tên file: sao_truc.wav
   Thời lượng: 15.42 giây
   Sample rate: 44100 Hz

🎯 ĐIỂM TỔNG THỂ: 87/100
   Đánh giá: Xuất Sắc 🌟

🎼 PHÂN TÍCH CAO ĐỘ:
   Tần số trung bình: 523.25 Hz
   Độ lệch chuẩn: 45.32 Hz
   Khoảng tần số: 440.00 - 880.00 Hz

📊 ĐẶC TRƯNG PHỔ TẦN:
   Spectral Centroid: 1842.56 Hz
   Spectral Rolloff: 3245.78 Hz
   Spectral Bandwidth: 1523.45 Hz
   Spectral Contrast: 18.34 dB
   Spectral Flatness: 0.0234

🌊 ĐẶC TRƯNG THỜI GIAN:
   Zero Crossing Rate: 0.0892
   RMS Energy: 0.2145

🎭 PHÂN TÍCH HÀI HÒA:
   Tỷ lệ thành phần hài: 78.45%

💡 NHẬN XÉT & ĐỀ XUẤT:
   1. ✓ Tần số trung bình nằm trong khoảng tối ưu cho sáo trúc
   2. ✓ Tần số ổn định tốt
   3. ✓ Âm thanh có độ sáng và rõ ràng tốt
   4. ✓ Âm thanh mượt mà và ổn định
   5. ✓ Cường độ âm thanh phù hợp
   6. ✓ Âm sắc phong phú và sống động
   7. ✓ Âm thanh có tính nhạc cao, ít tiếng ồn

============================================================
```

### JSON Output (analysis_results.json)

```json
{
  "file_info": {
    "filename": "sao_truc.wav",
    "duration": 15.42,
    "sample_rate": 44100
  },
  "pitch_analysis": {
    "average_frequency": 523.25,
    "std_frequency": 45.32,
    "min_frequency": 440.0,
    "max_frequency": 880.0,
    "frequency_range": 440.0
  },
  "spectral_features": {
    "spectral_centroid_mean": 1842.56,
    "spectral_rolloff_mean": 3245.78,
    "spectral_contrast_mean": 18.34
  },
  "quality_score": {
    "overall_score": 87,
    "quality_label": "Xuất Sắc 🌟",
    "recommendations": [...]
  }
}
```

### Visualization Output

File `analysis_plots.png` chứa 6 biểu đồ:
1. **Waveform**: Dạng sóng âm thanh
2. **Spectrogram**: Phổ tần theo thời gian
3. **Mel Spectrogram**: Phổ tần theo thang Mel
4. **Chromagram**: Phân tích nốt nhạc
5. **Spectral Features**: Centroid và Rolloff
6. **Temporal Features**: ZCR và RMS Energy

## 🎵 Tips Để Có Âm Thanh Tốt

### Kỹ Thuật Thổi

1. **Kiểm soát hơi thở**
   - Thở đều, ổn định
   - Tránh thổi gấp gáp

2. **Góc độ thổi**
   - Điều chỉnh góc độ môi với lỗ thổi
   - Tìm điểm "sweet spot"

3. **Lực thổi**
   - Không quá mạnh (gây méo âm)
   - Không quá yếu (âm không rõ)

### Ghi Âm

1. **Môi trường**
   - Phòng yên tĩnh, ít tiếng vang
   - Tránh tiếng ồn nền

2. **Thiết bị**
   - Microphone chất lượng tốt
   - Vị trí micro thích hợp (20-30cm)

3. **Cài đặt**
   - Sample rate: 44.1 kHz hoặc cao hơn
   - Bit depth: 16-bit hoặc 24-bit
   - Format: WAV (không nén)

## 🛠️ Tùy Chỉnh

### Thay Đổi Tiêu Chí Đánh Giá

Chỉnh sửa hàm `calculate_quality_score()` trong `bamboo_flute_analyzer.py`:

```python
def calculate_quality_score(self, features):
    score = 0
    
    # Thay đổi khoảng tần số tối ưu
    if 200 <= avg_freq <= 2500:  # Thay vì 250-2000
        score += 20
    
    # Điều chỉnh trọng số các tiêu chí
    # Ví dụ: tăng trọng số cho độ sáng
    if 1000 <= centroid <= 2500:
        score += 25  # Thay vì 20
```

### Thêm Đặc Trưng Mới

```python
def analyze_custom_feature(self):
    """Phân tích đặc trưng tùy chỉnh"""
    # Ví dụ: Phân tích tremolo
    onset_env = librosa.onset.onset_strength(y=self.y, sr=self.sr)
    tremolo_rate = librosa.feature.tempogram(onset_envelope=onset_env)
    
    return {
        'tremolo_rate': float(np.mean(tremolo_rate))
    }
```

## 🐛 Troubleshooting

### Lỗi: "No module named 'librosa'"

```bash
pip install librosa --break-system-packages
```

### Lỗi: "Could not load audio file"

- Kiểm tra file tồn tại
- Đảm bảo format được hỗ trợ (WAV, MP3, M4A, OGG, FLAC)
- Với MP3/M4A, cần cài `ffmpeg` và `audioread`
- Thử convert sang WAV

### Âm thanh quá ngắn

Librosa cần ít nhất 1-2 giây để phân tích chính xác.

### Kết quả không chính xác

- Đảm bảo file âm thanh chỉ chứa tiếng sáo (không có nhạc nền)
- Chất lượng ghi âm tốt (không bị méo, nhiễu)
- Sample rate đủ cao (≥ 22050 Hz)

## 📚 Tài Liệu Tham Khảo

- [Librosa Documentation](https://librosa.org/doc/latest/index.html)
- [Audio Signal Processing](https://www.coursera.org/learn/audio-signal-processing)
- [Music Information Retrieval](https://musicinformationretrieval.com/)

## 🤝 Đóng Góp

Contributions are welcome! Feel free to:
- Báo lỗi (bug reports)
- Đề xuất tính năng mới
- Cải thiện thuật toán đánh giá
- Thêm hỗ trợ cho nhạc cụ khác

## 📄 License

MIT License - Tự do sử dụng cho mục đích cá nhân và thương mại.

## 👨‍💻 Tác Giả

Được tạo bởi Claude - AI Assistant

## 🙏 Credits

- **Librosa**: Brian McFee et al.
- **NumPy**: NumPy Developers
- **Matplotlib**: Matplotlib Development Team

---

Made with ❤️ for Vietnamese traditional music lovers 🎋

## 🌐 Webhook API (FastAPI)

### Cài đặt (Windows, venv312)

```bash
# Từ thư mục dự án
python -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r Music_Demo\requirements.txt
```

Nếu cần phân tích nâng cao (CREPE + TensorFlow):

```bash
.\.venv312\Scripts\python.exe -m pip install -r Music_Demo\requirements-advanced.txt
```

### Thiết lập ffmpeg và biến môi trường

- Cập nhật `Music_Demo/.env` với `FFMPEG_BIN` trỏ tới thư mục `bin` của ffmpeg.
- Mẫu tham khảo: `Music_Demo/.env.example`.

### Chạy webhook

```bash
# Chạy từ Music_Demo
.\start_webhook.ps1
```

### Test cấu hình nhanh (không chạy server)

```bash
.\start_webhook.ps1 -NoRun
```

### Gửi nốt mục tiêu từ frontend

Các endpoint `/analyze/basic`, `/analyze/advanced` và `/analyze/compare` nhận
`multipart/form-data` gồm file ghi âm và trường `message`. Ví dụ bài học đang
yêu cầu người dùng thổi nốt Đô:

```javascript
const formData = new FormData();
formData.append("file", recordedAudioFile);
formData.append("message", "Bài nốt cơ bản: người dùng đang thổi nốt Đô (C5)");

const response = await fetch("http://localhost:8000/analyze/basic", {
  method: "POST",
  body: formData,
});

const result = await response.json();
console.log(result.request_context.target_analysis);
```

Nếu `message` chỉ ghi `nốt Đô` mà không có quãng tám, API mặc định dùng `C5`
(`523.25 Hz`). Kết quả `request_context.target_analysis` trả về nốt mục tiêu,
tần số đo được, độ lệch Hz/cents, phần trăm chính xác và nhận xét điều chỉnh.

## Deploy lên Render

Dự án có sẵn `render.yaml` cho Render Blueprint. Cấu hình mặc định dùng Python
3.12 và không cài TensorFlow/CREPE để phù hợp giới hạn RAM của gói miễn phí.
Endpoint nâng cao vẫn dùng YIN. API hiện nằm tại `src/webhook.py`, vì vậy Render
khởi động bằng `uvicorn src.webhook:app`.

1. Đưa thư mục `Music_Demo` lên một repository GitHub, GitLab hoặc Bitbucket.
2. Mở Render Dashboard, chọn **New > Blueprint**.
3. Kết nối repository và chọn repository chứa `render.yaml`.
4. Nhập `OPENROUTER_API_KEY` và `GEMINI_API_KEY` nếu cần dùng `use_llm=true`.
5. Chọn **Apply** và đợi deploy hoàn tất.

Kiểm tra sau khi deploy:

```text
https://<service-name>.onrender.com/health
https://<service-name>.onrender.com/docs
```

Frontend gửi file đến:

```text
POST https://<service-name>.onrender.com/analyze/basic
```

Không đặt `FFMPEG_BIN` trên Render vì native runtime đã có sẵn FFmpeg.
