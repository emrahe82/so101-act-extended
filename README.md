# SO101 ACT Extended

SO-101 üzerinde iki kameralı ACT deneyleri için veri kontrolü ve robot tabanına göre konum hesabı.

## İlk sürüm

Python 3.10+ ile proje dizininde çalıştırın.

```cmd
python -m pip install -e ".[fk]"
python -m unittest discover -s tests
python -m so101_act "local\episode.zip"
```

Araç ZIP'i diske çıkarmadan Parquet verilerini okur. Altı eklem değerini, kare sırasını, bölüm sayılarını ve varsa D50 durum ve eylem kayıtlarını karşılaştırır. Video dosyalarını sayar. Video çözme veya fiziksel zaman senkronizasyonu testi yapmaz.

## Fiziksel koordinatlar

`RobotFK` yerel D50 One profilinden `calibration.json` ve `skeleton.xml` okur. Kamera konumu değişse de taban koordinatları aynı kalır.

```python
from so101_act.kinematics import RobotFK

fk = RobotFK("local/settings")
# state, motor adlarını (*.pos) kayıtlı encoder değerlerine eşler.
# body_poses = fk.poses(state)
# fingertips = fk.tips(state, offsets_m)
```

`poses` sonuçları gövde orijinleridir. Parmak uçları için `gripper` ve `moving_jaw_so101_v1` gövdelerinde ölçülen üçer yerel koordinatı metre cinsinden verin. FK için kalibre edilen sanal açılar motor komutu olarak kullanılmaz.

## Planlanan çalışma modları

| Mod | İşlev |
| --- | --- |
| Calibration | Dode geometrisi, masa ve robot kalibrasyonu |
| Validation | İsteğe bağlı ArUco kamera kontrolü ve Cuco–FK karşılaştırması |
| Collection | Çift kamera, encoder, action, zaman damgaları ve profil kopyası |
| Autonomous | Aynı FK hesabı ile fiziksel konum girdileri ve ACT çıkarımı |

Bu sürüm çevrimdışı çalışır. Donanım modları ve ACT eğitimi henüz entegre edilmedi. Eğitim sırasında FK özelliklerini kaydedilmiş durumdan üretmeyi, çıkarımda aynı fonksiyonu kullanmayı hedefliyoruz.

## Yerel veriler

Deney kayıtlarını, kalibrasyon profillerini ve model ağırlıklarını `local/` altında saklayın. İlk commit öncesinde `git status` ile dosyaları kontrol edin.
