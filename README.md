# Eşyasız Odalar İçin Yüzey Bölütlendirme ve Perspektifli Sanal Eşya Yerleştirme

Görüntü İşleme dersi final projesi. Emlak ilanlarındaki boş oda fotoğraflarında zemin, duvar, tavan, pencere ve kapı bölgelerini bulur; seçilen mobilya görselini zemine perspektife uygun şekilde, gölge ve ışık uyumuyla yerleştirir.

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

Tarayıcıda `http://localhost:8501` açılır. Oda ve mobilya seçildikten sonra sonuç görüntülenir. Oda ve mobilya genişliği santimetre olarak girilerek gerçek ölçüyle yerleştirme yapılabilir; yatay konum ve derinlik kaydırıcılarla, köşe noktaları ise elle ayarlanabilir. Sayfanın altındaki sekmeler ara adımları gösterir.

Adım adım inceleme için `goruntu_isleme.ipynb` notebook'u Jupyter ile açılıp hücreler sırayla çalıştırılabilir.

## İşlem akışı

| Adım | Yöntem | Modül |
|---|---|---|
| 1. Ön işleme | En-boy oranı korunarak ölçekleme, LAB uzayının L kanalında CLAHE, bilateral veya Gaussian filtre | `pipeline/preprocessing.py` |
| 2. Yüzey bölütlendirme | SegFormer-B0 (ADE20K) veya klasik yöntem (mean-shift, flood fill, renk kuralları); morfolojik açma/kapama, en büyük bağlı bileşen, renk tabanlı sınır iyileştirme | `pipeline/segmentation.py` |
| 3. Metrikler | Yüzey alan yüzdeleri, pencere açıklık oranı | `pipeline/metrics.py` |
| 4. Mobilya hazırlığı | Kenar renklerinin k-means ile kümelenmesi, GrabCut ile arka plan kaldırma | `pipeline/perspective.py` |
| 5. Gerçek ölçü ve yerleşim | Oda ve mobilya genişliğinden (cm) ölçek oranı; kadraja girmeyen yan duvarlar için zemin-duvar çizgisinin `cv2.fitLine` ile uzatılması; hedef dörtgen önerisi, kapı/pencere kesişimi ve taban izinin zeminde kalma oranı | `pipeline/perspective.py` |
| 6. Yerleştirme | `getPerspectiveTransform` ile 3×3 homografi, `warpPerspective`, LAB tabanlı ışık uyumu, temas gölgesi, alfa birleştirme | `pipeline/perspective.py` |

## Klasör yapısı

```text
virtual_staging_project/
├── app.py                  Streamlit arayüzü
├── goruntu_isleme.ipynb    Adım adım inceleme notebook'u
├── pipeline/
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── perspective.py
│   └── metrics.py
├── utils/
│   └── visualization.py    Maske bindirmesi, perspektif ızgarası, histogram
├── assets/
│   ├── rooms/              Boş oda fotoğrafları
│   └── furniture/          Mobilya görselleri
└── requirements.txt
```

## Sınırlamalar

- Mobilya 2B bir görsel olduğu için homografi onu tek bir düzlem olarak dönüştürür; önden çekilmiş mobilya ve odaya önden bakan fotoğraflarda en iyi sonucu verir.
- Tek bir fotoğrafta gerçek ölçek bilgisi bulunmadığından oda genişliği kullanıcıdan alınır. Yan duvarların hiç görünmediği fotoğraflarda duvar çizgisi uzatılamaz ve ölçek yaklaşık kalır.
- Yansımalı zeminler ve güçlü güneş lekeleri bölütlendirmeyi zorlaştırır.

## Görsel kaynakları

- `oda_beyaz_balkon.jpg`: Point3D Commercial Imaging Ltd., Unsplash
- `oda_kose_pencere.jpg`: Christian Lue, Unsplash
- `oda_jaluzili.jpg`: Monica, Pexels
- `oda_parke_pencereler.jpg`: Curtis Adams, Pexels
- `bos_oda_ornek.jpg`, `kanepe.png`, `sifonyer.png`: proje kapsamında programla üretilmiş sentetik görseller
- `kanepe_bej.jpg`, `kanepe_kahve.jpg`, `koltuk.jpg`: ürün görselleri, yalnızca eğitim amaçlı kullanılmıştır
