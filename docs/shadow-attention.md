# Shadow v8 · Kamera attention görünümü

Bu paket v7 üzerine kurulur. Eski Shadow oturumu kapalıyken proje kökünde çalıştır. LeRobot 0.7.1 ile hazırlanan Vanilla ACT ve FK B/C ağırlıkları desteklenir. Model ZIP’i ayrıca gerekir. ZIP içindeki Python dosyaları çalıştırılmaz.

## Donanım olmadan

```cmd
conda activate lerobot
cd /d C:\so101-act-extended
tar -xf "%USERPROFILE%\Downloads\SO101-Shadow-v8.zip"
python -m unittest discover -s tests -p "test_shadow*.py"
set "ACT=%USERPROFILE%\Downloads\ACT_C_best.zip"
python -m so101_act.shadow --check --attention --sticks --model "%ACT%"
```

Kayıt olmadan siyah test görüntüsü kullanılır. Gerçek kare için aynı komuta `--dataset "C:\...\egitim_klasoru" --episode 2 --frame 186` ekle. Klasör açılmış LeRobot verisini içermeli. Sonuç local/shadow/attention.png dosyasına yazılır.

## Canlı görüntü

```cmd
python -m so101_act.shadow --teleop --model "%ACT%" --wrist 0 --attention-hz 6
```

Enter fiziksel teleoperation başlatır. Model yalnızca ekrana tahmin gönderir. X ile görüntüyü kapatmak teleoperation'ı sonlandırmaz. Kolu destekli konuma alıp Q ve Y ile teleoperation'ı bitir. Tek başına --watch encoder üretmez.

- A kamera haritalarını açar ve önceki görünüme döner. Açılışta attention için --attention ekle. G mevcut Ghost ve 3B geçişini korur.
- H tüm head'ler ve 0–7 arasında geçiş yapar. T tüm sorgular, 0, 15, 30, 60, 99 arasında dolaşır. [ ve ] tek tek seçer. 0 ortalamalara döner.
- L üst sırayı canlı kamera ile tahmine giren kare arasında değiştirir. Alt sıra daima tahminle eşleşir. Yeni ölçüm beklenirken alt sıra temizlenir.
- SHARE son decoder katmanındaki toplam ağırlıktır. vs uniform grup büyüklüğüne göre düzeltilmiş orandır. 1x eşit paydır. Kamera renk ölçeği ikisinde de 0–2x aralığında sabittir. Üstü doygun görünür. Attention tek başına nedensel etkiyi ölçmez.
- ACT + capture, tahmin ve çıkışın CPU'ya alınması dahil geçen süredir. Map reduction ağırlıkların özetlenmesi ve aktarımıdır. Blend iki eşleşen karenin ısı haritasıyla birleştirilmesidir. Torch allocated yalnızca bu süreçte PyTorch'un ayırdığı aktif GPU belleğidir. Hz tamamlanan haritaların hızıdır. --attention-hz 1–10 arasında bir üst sınır koyar. Varsayılan 6. Canlı görüntü ve fiziksel kontrol hızları ayrıca değişebilir.
