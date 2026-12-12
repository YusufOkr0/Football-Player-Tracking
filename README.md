<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/banner-light.png">
  <img src="docs/images/banner-dark.png" alt="Taç Çizgisi: maç videosundaki oyuncular kamera görüntüsünden kuş bakışı sahaya aktarılıyor">
</picture>

<div align="center">

**Türkçe** &nbsp;·&nbsp; [English](README.en.md)

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](#hızlı-başlangıç)
[![YOLOv8x](https://img.shields.io/badge/YOLOv8x-SoccerNet%20ince%20ayarı-0B23A9?style=for-the-badge)](#oyuncu-modeli)
[![FastAPI](https://img.shields.io/badge/FastAPI-yerel%20uygulama-009688?style=for-the-badge&logo=fastapi&logoColor=white)](#hızlı-başlangıç)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](#gereksinimler)

**TV yayın kamerasından çekilmiş maç videosunu taktik veriye çeviren yerel web uygulaması.**<br>
Oyuncuları, kalecileri, hakemleri ve topu bulur, herkese kalıcı bir numara verir, iki takımı ayırır<br>
ve hepsini 105×68 metrelik kuş bakışı sahaya yerleştirir. Videolar bilgisayarından çıkmaz.

[Neler yapıyor](#neler-yapıyor) &nbsp;·&nbsp; [Nasıl çalışır](#nasıl-çalışır) &nbsp;·&nbsp; [Sonuçlar](#ne-kadar-iyi-çalışıyor) &nbsp;·&nbsp; [Hızlı başlangıç](#hızlı-başlangıç) &nbsp;·&nbsp; [SSS](#sss)

</div>

<br>

## Yayından takibe

Ham yayın görüntüsü önce tespitlere, sonra takım rengi ve numara taşıyan oyunculara dönüşüyor.

<p align="center">
<img src="docs/images/yayindan-takibe.gif" width="860" alt="Aynı maç karesi sırayla: yayın görüntüsü, sınıf ve güven etiketli tespitler, takım renkli ve numaralı takip">
</p>

## Neler yapıyor

| Özellik | Ne sunuyor |
| --- | --- |
| **Takip** | Kopan izler birleştirilir, oyuncular numarasını korur: Takım 1 → 1–11, Takım 2 → 12–22, hakemler → 23–29 |
| **Takım ayrımı** | Formaların görünüşünden, etiket veya renk seçimi gerekmeden otomatik yapılır |
| **2B taktik saha** | Oyuncular, top ve kameranın gördüğü alan, videoyla eşzamanlı oynar |
| **Isı haritası** | Genel, takım bazında veya tek oyuncu için |
| **Oyuncu izi** | Seçilen numaranın gezdiği yol animasyonla çizilir, kat ettiği mesafe hesaplanır |
| **Kalibrasyon şeridi** | Hangi karenin saha çizgileriyle doğrulandığını, hangisinin tahmin olduğunu gösterir |

Video sahnenin ortasında, taktik saha hemen yanında durur. Geçmiş analizler arşivden tek tıkla yeniden açılır.

<p align="center">
<img src="docs/images/arayuz.png" width="900" alt="Taç Çizgisi arayüzü: solda takip videosu, sağda ısı haritası, üstte analiz modu seçimi">
</p>

<p align="center">
<img src="docs/images/taktik-saha.gif" width="900" alt="Solda kamera alanıyla birlikte hareket eden oyuncuların 2B konumları, sağda 10 numaranın çizilen hareket izi">
</p>

<p align="center"><sub>Arayüz görüntüsü uygulamanın yerleşik demosundan; ısı haritası ve taktik saha animasyonu örnek veriyle hazırlandı.</sub></p>

## Nasıl çalışır

Modeller kare kare tahmin yapar ve hata da yapar. Taç Çizgisi bu yüzden videoyu **iki kez** okur: ilk geçişte yalnız
ham veri toplar, takım, kimlik ve top kararlarını tüm videoyu gördükten sonra verir, ikinci geçişte kesin sonucu çizer.

<p align="center">
<img src="docs/images/akis.png" width="900" alt="Akış: birinci geçişte tespit, saha kalibrasyonu, saha filtresi, takip ve forma kırpıntısı; ara adımda takım ayrımı, rol düzeltme, kimlik, top yörüngesi ve 2B temizlik; ikinci geçişte videolar, 2B konumlar ve ısı haritaları">
</p>

Ayrıntılı mimari diyagramı: [docs/Mimari_Akis.excalidraw](docs/Mimari_Akis.excalidraw) ([excalidraw.com](https://excalidraw.com) ile açılır).

**Kamera görüntüsü sahaya nasıl oturuyor?** NBJW modeli ilk ipucunu verir. Ardından görüntüdeki beyaz çizgiler bulunur
ve saha modeli bu çizgilere oturtulur. Yayın kamerası sabit bir noktadan dönüp yakınlaştığı için sonraki karelerde yalnız
pan, tilt, zoom ve roll aranır. Çizgilerle doğrulanamayan kareler arayüzde açıkça işaretlenir.

**Takımlar nasıl ayrılıyor?** Forma kırpıntıları SigLIP ile sayısal özniteliklere çevrilir, UMAP ve KMeans ile iki kümeye
bölünür. Takım kararı tek kareye değil, oyuncunun bütün görüntülerinin oyuna dayanır; kararsız kalan oyuncu "bilinmiyor" olur.

**Top neden kramponla karışmıyor?** Her karede en güvenli kutuyu seçmek yerine fiziksel olarak mümkün bir yörünge aranır.
Penaltı noktası ve krampon adayları elenir, topun kaçtığı karelere yakın çekimle yeniden bakılır.

<details>
<summary><b>Hangi iş hangi dosyada?</b></summary>
<br>

| Dosya | Görevi |
| --- | --- |
| [`backend/analysis.py`](backend/analysis.py) | İki geçişi yönetir, videoları okur ve yazar |
| [`backend/detection.py`](backend/detection.py) | YOLOv8x ile oyuncu, kaleci, hakem ve top tespiti |
| [`backend/nbjw_field.py`](backend/nbjw_field.py) | NBJW saha modeli, ilk homografi ipucu |
| [`backend/line_calibration.py`](backend/line_calibration.py) | Beyaz çizgi maskesi, çizgiye oturtma, PTZ kamera takibi |
| [`backend/field_mask.py`](backend/field_mask.py) | Tribün ve saha dışındakileri eler |
| [`backend/tracking.py`](backend/tracking.py) | BoT-SORT ve kamera hareketi telafisi |
| [`backend/teams.py`](backend/teams.py) | SigLIP → UMAP → KMeans takım ayrımı |
| [`backend/postprocess.py`](backend/postprocess.py) | Rol düzeltmeleri, iz birleştirme, ara adımın tamamı |
| [`backend/identity.py`](backend/identity.py) | Kimlik takası düzeltme, numara atama |
| [`backend/ball.py`](backend/ball.py) | Top yörüngesi ve yakın çekim doğrulaması |
| [`backend/projection.py`](backend/projection.py) | 2B konumların temizlenmesi, JSON ve ısı haritası |
| [`backend/server.py`](backend/server.py) | API, iş kuyruğu ve arşiv |
| [`frontend/index.html`](frontend/index.html) | Arayüzün tamamı (tek sayfa, saf JavaScript) |

</details>

## Ne kadar iyi çalışıyor?

Aynı dört maç klibi (her biri 20 saniye: tribün, benzer forma renkleri, beyaz/sarı formalar, dik açı) her büyük değişiklikte
yeniden ölçüldü. Dengeli modda dört klibin ortalaması:

| Ölçü | Başlangıç | Şimdi |
| --- | :-: | :-: |
| Kare başına saha dışı "oyuncu" (tribün, kenar) | 2,49 | **0,01** |
| Kişi başına düşen kimlik sayısı (ideal 1) | 2,65 | **1,09** |
| Dakikada açılan yeni kimlik | 103 | **5** |
| Sınıfı değişen iz oranı | %6,4 | **%0** |
| Topun bulunduğu kare oranı | %70 | **%99,7** |
| Topun imkânsız sıçrama oranı | %44 | **%9** |

> [!NOTE]
> Bu klipler elle etiketlenmedi. Tablodaki değerler mutlak doğruluk değil, aynı videoda önce/sonra karşılaştırması için
> kullanılan göstergelerdir. Ham raporlar: [başlangıç](outputs/benchmarks/20261126_150756_baseline_balanced/report.json),
> [şimdi](outputs/benchmarks/20261210_112235_kenar_balanced/report.json).

İyileşmenin bedeli süre: RTX 3070'te bir saniyelik video ortalama 2,7 yerine 4,3 saniyede işleniyor.

### Oyuncu modeli

YOLOv8x önce Roboflow futbol veri setiyle eğitildi, sonra SoccerNet GSR maçlarıyla ince ayar yapıldı.
Elle etiketli Roboflow görüntülerinde, 16:9 oranında ölçülen mAP50:

| Küme | v1 | v2 (ince ayarlı) |
| --- | :-: | :-: |
| Doğrulama | 0,808 | **0,863** |
| Test | 0,841 | **0,863** |

Uygulamayı denediğimiz maç videoları eğitime hiç katılmadı. Eğitim not defteri:
[`colab/soccernet_player_v2.ipynb`](colab/soccernet_player_v2.ipynb).

## Hızlı başlangıç

> [!IMPORTANT]
> Model ağırlıkları boyutları yüzünden depoda yok. Yalnız arayüzü görmek istersen `frontend/index.html` dosyasını tarayıcıda
> aç; yerleşik demo kurulum ve model olmadan çalışır.

1. **Depoyu indir:**
   ```powershell
   git clone https://github.com/YusufOkr0/Football-Player-Tracking.git
   cd Football-Player-Tracking
   ```
2. **Model dosyalarını yerleştir:** aşağıdaki [tabloya](#depoda-olmayan-dosyalar) bak.
3. **Başlat:** `baslat.bat` sanal ortamı kurar, paketleri yükler ve sunucuyu açar.
   ```powershell
   .\baslat.bat
   ```
4. **Aç:** http://127.0.0.1:8000 adresinde videonu seç ya da sayfaya sürükle (MP4, WebM, MOV; en fazla 512 MB).

İlk analizde SigLIP modeli indirildiği için internet gerekir ve işlem daha uzun sürer.

### Depoda olmayan dosyalar

| Dosya | Ne işe yarar | Yoksa |
| --- | --- | --- |
| `models/player.pt` | Oyuncu, kaleci, hakem ve top tespiti (v2) | Analiz başlamaz |
| `third_party/nbjw/weights/SV_kp` ve `SV_lines` | Saha kalibrasyonu; [NBJW sürüm sayfasından](https://github.com/mguti97/No-Bells-Just-Whistles/releases/tag/v1.0.0) indirilir | 2B saha ve ısı haritası kapanır |
| `models/pitch.pt` | Eski saha modeli, isteğe bağlı | Varsayılan akış etkilenmez |

`models/player.pt` herkese açık bir adreste yayımlanmadı; proje ekibinden alınması gerekir. Eski deneyler (`archive/`), deneme
videoları ve analiz çıktıları da depoya dahil değildir.

### Gereksinimler

Windows, Python 3.13 ve tercihen CUDA destekli bir NVIDIA ekran kartı (geliştirme RTX 3070 8 GB ile yapıldı). GPU varsa
otomatik seçilir, yoksa analiz CPU'da çok daha yavaş çalışır. Üst köşedeki rozet "CPU" gösteriyorsa CUDA'lı PyTorch'u kur:

```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### Analiz modları

| Mod | Kare hızı | Model girdisi | Video genişliği |
| --- | --- | --- | --- |
| **Hızlı** (varsayılan) | en fazla 15/sn | 960 px | en fazla 1280 px |
| **Dengeli** | en fazla 20/sn | 960 px | en fazla 1600 px |
| **Kaliteli** | kaynakla aynı | 1280 px | kaynakla aynı |

<details>
<summary><b>Ayarlar (ortam değişkenleri)</b></summary>
<br>

| Değişken | Varsayılan | Ne yapar |
| --- | --- | --- |
| `MODEL_DEVICE` | `auto` | `cpu` ile CPU'yu zorlar |
| `PORT` | `8000` | Sunucu portu |
| `PLAYER_MODEL` | `models/player.pt` | Oyuncu modelinin yolu |
| `SAHA_MODELI` | `nbjw` | `pitch` ile eski `pitch.pt` saha modelini kullanır |
| `FIELD_MODEL` | `models/pitch.pt` | `SAHA_MODELI=pitch` iken kullanılacak dosya |
| `ANALYSIS_OUTPUTS` | `outputs/analyses` | Analiz çıktılarının klasörü |
| `FFMPEG` | otomatik | Farklı bir FFmpeg yolu |

Örnek, yalnız açık olan terminal için geçerlidir:

```powershell
$env:SAHA_MODELI = "pitch"; .\.venv\Scripts\python.exe app.py
```

</details>

<details>
<summary><b>Analiz çıktıları</b></summary>
<br>

Her analiz `outputs/analyses/<id>/` klasörüne kaydedilir:

| Dosya | İçerik |
| --- | --- |
| `original.mp4` | Seçilen modun kare hızına ve boyutuna dönüştürülmüş video |
| `annotated.mp4` | Sınıf ve güven etiketli tespitler |
| `tracked.mp4` | Takım renkleri ve numaralar |
| `keypoints.mp4` | Görüntüye izdüşürülen saha çizgileri ve kalibrasyon durumu |
| `pitch_positions.json` | Kare kare konumlar: `[x, y, takip_id, tür, takım_id]`, bilinmeyen takım `-1` |
| `heatmap.png`, `heatmap_team_0.png`, `heatmap_team_1.png` | Isı haritaları |
| `video_statistics.json` | Süre, tespit, kalibrasyon ve kimlik istatistikleri |

</details>

## Geliştirme

```powershell
.\.venv\Scripts\python.exe -m pip install -r tools/requirements-dev.txt
```

| Komut | Ne yapar |
| --- | --- |
| `.\.venv\Scripts\python.exe -m unittest discover -s tools -p "test_*.py" -v` | Python testleri (98 test) |
| `node tools/test_frontend.cjs` | Arayüz testi, model gerektirmez |
| `.\.venv\Scripts\python.exe tools/smoke_analysis.py video.mp4 quality` | Gerçek modellerle kısa uçtan uca deneme |
| `.\.venv\Scripts\python.exe tools/benchmark.py --label deneme --mode balanced` | Sabit dört klipte ölçüm (deneme videoları gerekir) |
| `.\.venv\Scripts\python.exe tools/benchmark.py --compare eski.json yeni.json` | İki ölçüm raporunu karşılaştırır |

<details>
<summary><b>Klasör yapısı</b></summary>
<br>

```
├── app.py, baslat.bat      # giriş noktası ve tek tıkla kurulum
├── backend/                # analiz akışı ve FastAPI sunucusu
├── frontend/index.html     # arayüz
├── third_party/nbjw/       # NBJW saha modeli kodu (GPL-2.0)
├── training/, colab/       # oyuncu modelinin eğitimi
├── datasets/               # Roboflow futbol veri seti (v20)
├── tools/                  # testler, benchmark, uçtan uca deneme
├── outputs/benchmarks/     # ölçüm raporları
└── docs/                   # README görselleri ve mimari diyagramı
```

</details>

## SSS

<details>
<summary><b>Canlı maçta çalışır mı?</b></summary>
<br>
Hayır. Takım, kimlik ve top kararları video bittikten sonra tamamına bakılarak verilir. İşlem süresi de videonun süresinden uzundur.
</details>

<details>
<summary><b>Numaralar gerçek forma numarası mı?</b></summary>
<br>
Hayır, takip numarasıdır. Uygulama formadaki rakamı okumaz; takım adları da bu yüzden "Takım 1" ve "Takım 2" olarak kalır.
</details>

<details>
<summary><b>Bir oyuncunun numarası yine de değişebilir mi?</b></summary>
<br>
Evet. Farklı takımlardan iki oyuncu kesişirken karışan numaralar düzeltilir, ama aynı takımdan iki oyuncu üst üste binip yer değiştirirse
formaları aynı olduğu için bu fark edilmeyebilir. Uzun süre kadrajdan çıkan oyuncu da yeni numara alabilir.
</details>

<details>
<summary><b>Kat edilen mesafe oyuncunun maçtaki toplam koşusu mu?</b></summary>
<br>
Hayır. Yalnız kameranın oyuncuyu gördüğü anlar toplanır; görünmediği aralar tahmin edilmez.
</details>

<details>
<summary><b>Videom bir yere yükleniyor mu?</b></summary>
<br>
Hayır. Sunucu yalnız kendi bilgisayarında (<code>127.0.0.1</code>) çalışır, video ve çıktılar diskinde kalır. İnternet yalnız paketler, yazı tipleri ve ilk kullanımda SigLIP modeli için gerekir.
</details>

## Katkıda bulunanlar

<table>
  <tr>
    <td align="center"><a href="https://github.com/serhattrgt"><img src="https://github.com/serhattrgt.png?size=120" width="90" alt="Serhat Turgut"><br><b>Serhat Turgut</b></a><br><sub>@serhattrgt</sub></td>
    <td align="center"><a href="https://github.com/YusufOkr0"><img src="https://github.com/YusufOkr0.png?size=120" width="90" alt="Yusuf Okur"><br><b>Yusuf Okur</b></a><br><sub>@YusufOkr0</sub></td>
  </tr>
</table>

## Kaynaklar

- Saha modeli: [No Bells Just Whistles](https://github.com/mguti97/No-Bells-Just-Whistles) (Gutiérrez-Pérez ve Agudo, CVPR 2024). `third_party/nbjw` altındaki kod [GPL-2.0](third_party/nbjw/LICENSE) lisanslıdır.
- Eğitim verisi: Roboflow "football-players-detection" v20 ve [SoccerNet Game State Reconstruction](https://github.com/SoccerNet/sn-gamestate).
- Tespit ve takip: [Ultralytics](https://github.com/ultralytics/ultralytics). Yardımcı araçlar: [supervision](https://github.com/roboflow/supervision).

## Lisans

Bu projenin kendi kodu [MIT](LICENSE) lisanslıdır. Şu parçalar MIT kapsamında değildir ve kendi koşullarına tabidir:

- `third_party/nbjw`: [GPL-2.0](third_party/nbjw/LICENSE).
- Ultralytics (kurulumda indirilir): AGPL-3.0 veya ticari lisans. Uygulamayı bütün olarak dağıtacak ya da servis olarak sunacaksan bu koşulları da karşılaman gerekir.
- `datasets/` içindeki görüntüler ve README ile demodaki maç görüntüleri: hakları kendi sahiplerindedir.
