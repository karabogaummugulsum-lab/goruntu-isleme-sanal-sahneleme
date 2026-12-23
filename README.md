# Mobilyam Bu Odaya Sığar mı?

Görüntü İşleme dersi final projesi: eşyasız odalar için yüzey bölütlendirme, tek görüntüden ölçüm ve perspektifli sanal eşya yerleştirme.

## Çözülen sorun

Ev arayan biri, ilandaki boş odanın fotoğrafına bakarak kendi mobilyalarının sığıp sığmayacağını bilemez; fotoğrafta ölçü yoktur. Bu proje, tek bir oda fotoğrafından:

1. zemin, duvar, tavan, pencere ve kapı bölgelerini bulur,
2. tavan yüksekliği ve kaçış noktası yardımıyla oda ölçeğini (piksel/cm) ve oda genişliğini tahmin eder,
3. kullanıcının gerçek ölçüleriyle girdiği mobilyalar için kapı önünü ve diğer eşyaları boş bırakarak en uygun yeri bulur,
4. her eşya için "sığar / sığmaz, şu kadar boşluk kalır" raporu verir,
5. mobilyaları perspektife uygun, gölge ve ışık uyumuyla fotoğrafa yerleştirir.

## Kurulum

Python 3.10 veya üzeri gerekir.

```bash
pip install -r requirements.txt
```

İlk çalıştırmada SegFormer modeli (`nvidia/segformer-b0-finetuned-ade-512-512`, yaklaşık 15 MB) HuggingFace üzerinden indirilir. Model yüklenemezse sistem klasik OpenCV bölütlendirmesine geçer.

## Çalıştırma

Web arayüzü:

```bash
python -m streamlit run app.py
```

Tarayıcıda `http://localhost:8501` açılır. Oda fotoğrafı seçilir, mobilyalar gerçek genişlikleriyle eklenir; sistem oda ölçeğini, yerleşimi ve sığar mı raporunu üretir. Sonuç görselinde bir eşyanın üstüne basılı tutup sürükleyerek yerini değiştirmek mümkündür; eşya, bırakıldığı derinlikteki ölçeğe göre otomatik olarak büyür ya da küçülür ve rapor yeni konuma göre güncellenir. Sayfanın altındaki sekmeler tüm ara adımları gösterir.

Adım adım inceleme için `goruntu_isleme.ipynb` notebook'u Jupyter ile açılıp hücreler sırayla çalıştırılabilir.

## İşlem akışı

| Adım | Yöntem | Modül |
|---|---|---|
| 1. Ön işleme | En-boy oranı korunarak ölçekleme, LAB uzayının L kanalında CLAHE, bilateral veya Gaussian filtre | `pipeline/preprocessing.py` |
| 2. Yüzey bölütlendirme | SegFormer-B0 (ADE20K) veya klasik yöntem (mean-shift, flood fill, renk kuralları); morfolojik açma/kapama, en büyük bağlı bileşen, renk tabanlı sınır iyileştirme | `pipeline/segmentation.py` |
| 3. Metrikler | Yüzey alan yüzdeleri, pencere açıklık oranı | `pipeline/metrics.py` |
| 4. Tek görüntüden ölçüm | Zemin-duvar çizgilerine `cv2.fitLine`, kaçış noktası ve ufuk çizgisi, tavan yüksekliğinden piksel/cm, `px/cm(y) = (y − ufuk) / kamera yüksekliği`, kapı yüksekliğiyle çapraz kontrol, üç derinlikte tutarlılık testi, kapı önü geçiş alanı | `pipeline/room_geometry.py` |
| 5. Akıllı yerleşim | Aday konum taraması (25 derinlik × 15 yatay), zemin, kapı geçişi, diğer eşyalar ve görünürlük kısıtları, duvara yakınlık skoru, sığar mı raporu; sürükle-bırak ile elle konumlandırma (bırakılan piksel → derinlik ve yatay oran, duvara bırakılırsa en yakın zemin noktasına yapışma) | `pipeline/planner.py` |
| 6. Mobilya hazırlığı | Kenar renklerinin k-means ile kümelenmesi, GrabCut ile arka plan kaldırma | `pipeline/perspective.py` |
| 7. Yerleştirme | `getPerspectiveTransform` ile 3×3 homografi, `warpPerspective`, LAB tabanlı ışık uyumu, temas gölgesi, alfa birleştirme, uzaktan yakına çizim sırası | `pipeline/perspective.py`, `pipeline/planner.py` |

## Klasör yapısı

```text
virtual_staging_project/
├── app.py                  Streamlit arayüzü
├── goruntu_isleme.ipynb    Adım adım inceleme notebook'u
├── pipeline/
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── metrics.py
│   ├── perspective.py      Mobilya hazırlığı, homografi, gölge, birleştirme
│   ├── room_geometry.py    Tek görüntüden ölçüm
│   └── planner.py          Akıllı yerleşim ve sığar mı raporu
├── utils/
│   └── visualization.py    Maske bindirmesi, ölçüm ve plan çizimleri, histogram
├── assets/
│   ├── rooms/              Boş oda fotoğrafları
│   └── furniture/          Mobilya görselleri
└── requirements.txt
```

## Sınırlamalar

- Ölçek, tavan yüksekliğinin bilindiği varsayımına dayanır (varsayılan 260 cm, arayüzden değiştirilebilir). Tavan görünmüyorsa kapı yüksekliği, o da yoksa kullanıcının girdiği oda genişliği kullanılır.
- Yöntem, odaya karşıdan bakan (tek kaçış noktalı) fotoğraflar için tasarlanmıştır. Köşeden çekilmiş fotoğraflarda tutarlılık testi ölçeği güvenilmez olarak işaretler ve elle oda genişliği girilmesi önerilir.
- Mobilya 2B bir görsel olduğu için homografi onu tek bir düzlem olarak dönüştürür; önden çekilmiş mobilya görsellerinde en iyi sonucu verir.
- Yansımalı zeminler ve güçlü güneş lekeleri bölütlendirmeyi ve dolayısıyla ölçümü zorlaştırır.

## Görsel kaynakları

- `oda_beyaz_balkon.jpg`: Point3D Commercial Imaging Ltd., Unsplash
- `oda_kose_pencere.jpg`: Christian Lue, Unsplash
- `oda_jaluzili.jpg`: Monica, Pexels
- `oda_parke_pencereler.jpg`: Curtis Adams, Pexels
- `oda_beyaz_parke.jpg`: Lisa Anna, Unsplash
- `oda_gri_kapili.jpg`: Josh Lemmon, Unsplash
- `koltuk_yesil.jpg`: Engin Akyurt, Pexels
- `koltuk_ahsap_gri.jpg`: José Miguel Nivar, Pexels
- `bos_oda_ornek.jpg`, `kanepe.png`, `sifonyer.png`: proje kapsamında programla üretilmiş sentetik görseller
- `kanepe_bej.jpg`, `kanepe_kahve.jpg`, `koltuk.jpg`: ürün görselleri, yalnızca eğitim amaçlı kullanılmıştır
