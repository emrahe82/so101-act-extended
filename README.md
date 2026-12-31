# SO101 ACT Extended

**Bir robot, parmak uçlarının nerede olduğunu bildiğinde nesneleri daha güvenilir kavrayabilir mi?**

SO-101 üzerinde bu soruyu iki kamerayla ve insan gösterimlerinden öğrenen bir modelle araştırıyoruz. İlk görevimiz masadaki bir nesneyi kavrayıp hedef kaba bırakmak. Ortam kamerası çalışma alanını, bilek kamerası kavrama anını gösteriyor. Altı motorun konumundan da iki parmak ucunun robot tabanına göre konumunu hesaplıyoruz.

> **Bugün çalıştırılabilenler** · LeRobot veri seti denetimi ve kalibre edilmiş ileri kinematik (FK). Dört donanım uygulaması, Colab eğitim hattı ve genişletilmiş ACT modeli aşağıda hedef mimari olarak gösteriliyor. Bu sürüm motorlara komut göndermez.

[Hızlı başlangıç](#hizli-baslangic) · [ACT ve FK](#act-ve-fk) · [Sistem mimarisi](#mimari) · [Deney planı](#deney) · [Kod haritası](#kod)

<a id="act-ve-fk"></a>
## ACT nedir, neden bu yolu seçtik?

**ACT (Action Chunking with Transformers)** insanın robotu kullanırken verdiği komutları taklit etmeyi öğrenir. Eğitim verisinde her an için kamera görüntüleri, takipçi kolun ölçülen eklem konumları ve operatörün verdiği hedefler bulunur. Model güncel gözlemden başlayarak sıradaki birkaç adımın hedeflerini birlikte tahmin eder. Bu kısa komut dizisine *action chunk* denir.

Örneğin kavrama sırasında kol nesneye yaklaşır, parmaklar kapanır ve bilek yükselir. Bu hareketlerin zamanlaması birbirine bağlıdır. ACT'ı seçmemizin nedeni, bu sıralamayı gösterimlerden öğrenebilmesi ve aynı modelde birden fazla kamerayı kullanabilmemiz. İlk denemelerimizde kol nesneye yaklaşabiliyordu ama kavrama tutarsızdı. Bu gözlem bizi modelin el konumunu nasıl temsil ettiği sorusuna götürdü.

**Extended** kısmı burada başlıyor. Motor açılarıyla parmak uçlarının konumu arasındaki ilişkiyi robotun geometrisinden hesaplayabiliyoruz. Bu hesabı modele açıkça vermenin etkisini ölçmek istiyoruz.

| Girdi | Taşıdığı bilgi |
| --- | --- |
| XIMEA ortam görüntüsü | Nesnenin, kolun ve hedef kabın sahnedeki ilişkisi |
| C270 bilek görüntüsü | Parmakların arasındaki boşluk ve nesneye yakınlık |
| Altı encoder değeri | Kolun eklem konfigürasyonu ve çene açıklığı |
| FK ile iki uç için XYZ | Sabit ve hareketli parmak ucunun robot tabanındaki konumu |

FK aynı encoder değerlerinden türetilir. Katkısı, bilinen mekanik ilişkiyi modelin kullanabileceği koordinatlara dönüştürmesidir. İlk deneyde iki ucun altı koordinatını sinüzoidal konum kodlamasıyla altı ayrı token olarak sunmayı planlıyoruz. Bunun kavrama başarısını artırıp artırmadığı henüz ölçülmedi.

**Neden robot tabanı?** Kol sabitken kamera birkaç santimetre kayarsa görüntüdeki pikseller değişir, parmakların tabana göre XYZ değerleri aynı kalır. Görsel girdiler yine kamera kaymasından etkilenebilir. Bu yüzden kamera hizasını ayrıca kontrol ediyoruz.

<a id="hizli-baslangic"></a>
## Hızlı başlangıç

Python 3.10 veya üstüyle proje dizininde çalıştırın. Aşağıdaki kontroller için robot bağlantısı gerekmez.

```cmd
python -m pip install -e ".[fk]"
python -m unittest discover -s tests
```

### LeRobot kaydını kontrol etme

Kendi kayıt ZIP'inizi `local/episode.zip` konumuna koyun veya komuttaki yolu değiştirin.

```cmd
python -m so101_act "local\episode.zip"
```

Araç ZIP'i diske çıkarmadan Parquet kayıtlarını okur. Bölüm ve kare sayılarını, kare sırasını, altı eklem değeri ile altı komutun biçimini ve sonlu olduğunu kontrol eder. D50 yan kayıtları varsa durum ve komutları kare kare karşılaştırır. `d50_checked: false` yan kayıtların bulunmadığını gösterir. `video_files` MP4 sayısıdır. Görüntü içeriği ve kameraların fiziksel senkronizasyonu ayrıca sınanmalıdır.

### Kalibre edilmiş FK kullanma

D50 One profilinden `calibration.json` ve `skeleton.xml` dosyalarını `local/settings/` altına koyun. Aşağıdaki fonksiyona bir gözlemdeki motor değerlerini ve iki ucun gövdeye göre ölçülmüş ofsetlerini verin.

```python
from so101_act.kinematics import RobotFK

fk = RobotFK("local/settings")

def jaw_features(state, offsets_m):
    points = fk.tips(state, offsets_m)
    return points["gripper"], points["moving_jaw_so101_v1"]
```

- `state` anahtarları profildeki motor adlarıdır. Örneğin `shoulder_pan.pos` ve `gripper.pos`. Değerleri kayıt birimlerinde verin. Birim dönüşümünü profil uygular.
- `fk.poses(state)` iki gövdenin orijinini ve yönelimini döndürür. Gövde orijini ile temas noktası farklıdır.
- `offsets_m` içinde `gripper` ve `moving_jaw_so101_v1` için kendi gövde eksenlerinde ölçülmüş üçer değer bulunur. Giriş ofsetleri ve çıkış konumları metre cinsindendir.

FK hesabındaki sanal açı düzeltmelerini motor komutu olarak kullanmayın.

<a id="mimari"></a>
## Hedef sistem mimarisi

Dört uygulama aynı kalibrasyon profilini paylaşır. Veri toplama ve otonom çalışma öncesinde doğrulama isteğe bağlıdır. Eğitim ayrı bir çevrimdışı aşamadır.

```mermaid
flowchart TD
    C["01 · Calibration"] --> P[("Kalibrasyon profili")]
    P --> V["02 · FK Validation"]
    P --> D["03 · Data Collection"]
    P --> A["04 · Autopilot"]
    V -.->|İsteğe bağlı onay| D
    V -.->|İsteğe bağlı onay| A
    D --> Z[("LeRobot kayıtları ve profil kopyası")]
    Z --> T["Colab · Trim, FK ve ACT eğitimi"]
    T --> M[("Model ve girdi ayarları")]
    M --> A
```

### 01 · Calibration

Kamera, masa ve robot geometrisini ölçer. XIMEA sabit masa etiketlerini ve hareketli çenedeki 12 yüzlü D50 gövdesini görür. D50'nin 11 yüzünde Cuco etiketi vardır. Masadaki ArUco etiketleri kameranın masaya göre konumunu, Cuco yüzleri ise D50'nin kameraya göre konumunu belirlemeye yarar.

```mermaid
flowchart TD
    X["XIMEA RAW8"] --> AR["ArUco köşeleri"]
    X --> CU["Gri görüntü · Gamma 2,4"]
    CU --> G["Cuco yüz geometrisi"]
    G --> O["PnP ile optik D50 pozu"]
    AR --> T["Kameranın masaya göre pozu"]
    I["Kamera iç parametreleri"] --> T
    I --> O
    T --> W["Masa koordinatlarında D50"]
    O --> W
    E["Takipçi kol encoder değerleri"] --> F["MuJoCo FK"]
    F --> B["17 parametreli uyum"]
    W --> B
    B --> CV["Ayrı pozlarda doğrulama"]
    CV --> P[("Kalibrasyon profili")]
```

17 parametre, taban–masa dönüşümü için 6, hareketli çene–D50 bağlantısı için 6, dört eklemin sıfır düzeltmeleri için 4 ve gripper ölçeği için 1 parametreden oluşur. Dode yüz geometrisi kendi başına da çözülebilir. O aşamada ArUco görünürlüğü kayıt koşulu değildir.

### 02 · FK Validation

Başlangıçta kamera tutucusu kaymış mı, FK tahmini optik ölçümle hâlâ uyumlu mu diye kontrol eder. Bir önceki günün kalibrasyonunu kullanırken özellikle yararlıdır.

```mermaid
flowchart TD
    P["Profil ve sabit masa etiketleri"] --> K{"En az 3 tutarlı ArUco var mı?"}
    K -->|Hayır| H["Görüşü ve etiket yerleşimini kontrol et"]
    H --> K
    K -->|Evet| A["Oturum için kamera hizasını hesapla"]
    A --> S["Teleoperasyonla referans pozları"]
    S --> F["Encoder ve FK tahmini"]
    S --> O["Dinamik ROI, Cuco ve PnP"]
    F --> E["Aynı koordinat sisteminde karşılaştır"]
    O --> E
    E --> R["Konum, açı ve geçerli ölçüm oranı"]
    R --> U{"Kullanıcı kararı"}
    U -->|Kabul| D["Seçilen uygulamaya geç"]
    U -->|Tekrarla| S
    U -->|Yeniden kalibre et| C["Calibration"]
```

ArUco hizalaması masa etiketlerinin ve robot tabanının birbirine göre sabit kaldığını varsayar. Kamera kayması ile etiketin masada yer değiştirmesi farklı sorunlardır. FK–Cuco farkı da iki tahmin arasındaki uyuşmazlıktır. Tek başına mutlak fiziksel doğruluk ölçüsü değildir.

### 03 · Data Collection

Operatör lider kolu kullanır. Takipçi kolun gerçek eklem değerleri ve operatörün hedefleri ayrı kaydedilir. Kayıt döngüsünü hafif tutmak için sürekli Cuco, FK ve MuJoCo çizimi bu aşamanın dışında kalır.

```mermaid
flowchart TD
    X["XIMEA RAW8 · 45 FPS hedefi"] --> RGB["Block RGB, başlangıç beyaz dengesi ve LUT"]
    RGB --> ENV["Ortam · 640 × 480"]
    W["C270 · 30 FPS hedefi"] --> WR["Bilek · 640 × 480"]
    L["Lider kol"] --> A["Hedef eklem değerleri"]
    A --> F["Takipçi kol"]
    F --> Q["Ölçülen eklem değerleri"]
    ENV --> R["LeRobot · 30 Hz kayıt"]
    WR --> R
    Q --> R
    A --> R
    R --> UI["Önizleme ve bölüm kontrolleri"]
    R --> Z[("Ham veri seti")]
    P["Zaman damgaları ve profil kopyası"] --> Z
    Z --> V["Bütünlük kontrolü ve ZIP"]
```

Her kayıtla kullanılan profilin kopyasını saklamak, aynı gösterimlerden farklı FK özellikleri üretmemizi sağlar. Başlangıçtaki hizalanma hareketini ve beklemeyi kesmeden önce trim önerileri incelenir.

### 04 · Autopilot

Eğitilmiş model, iki kamera görüntüsünü ve takipçi kolun güncel durumunu kullanır. FK girdileri eğitimdeki birimler, koordinat sistemi ve token sırasıyla üretilir.

```mermaid
flowchart TD
    I["Ortam ve bilek görüntüleri"] --> V["Görsel token'lar"]
    Q["Takipçi encoder değerleri"] --> J["Eklem girdileri"]
    Q --> F["Kalibre edilmiş FK"]
    F --> XYZ["Sabit ve hareketli uç XYZ"]
    XYZ --> PE["Fiziksel konum token'ları"]
    V --> ACT["Extended ACT"]
    J --> ACT
    PE --> ACT
    ACT --> CH["Komut dizisi"]
    CH --> S{"Gözlem güncel ve komut sınırlar içinde mi?"}
    S -->|Evet| R["Takipçi kola komut"]
    S -->|Hayır| STOP["Yürütmeyi durdur"]
    R --> N["Yeni gözlem"]
    N --> I
    N --> Q
```

Bu şema bir tasarım hedefidir. Gerçek robot üzerinde çalıştırmadan önce komut sınırları, eski gözlemlerin reddi ve durdurma davranışı ayrıca doğrulanmalıdır.

### Çevrimdışı eğitim · Colab

```mermaid
flowchart TD
    Z[("Ham ZIP")] --> D["Bütünlük ve zamanlama kontrolü"]
    D --> T["Trim ve bölüm bazında eğitim/test ayrımı"]
    T --> V["İki kamera görüntüsü"]
    T --> Q["Ölçülen motor durumları"]
    T --> A["Gelecek komut dizileri"]
    Q --> FK["Ortak RobotFK"]
    P["Kayıt anındaki profil ve uç ofsetleri"] --> FK
    FK --> E["Tabana göre XYZ ve konum kodlaması"]
    V --> M["ACT eğitimi"]
    Q --> M
    E --> M
    A --> M
    M --> O[("Model, normalizasyon ve özellik sırası")]
```

<a id="deney"></a>
## FK katkısını nasıl sınayacağız?

Aynı gösterimleri ve aynı bölüm ayrımını kullanarak iki modeli karşılaştıracağız.

| Deney | Girdiler |
| --- | --- |
| Temel ACT | İki kamera ve motor durumları |
| Extended ACT | Temel girdiler ve iki parmak ucunun XYZ token'ları |

Ana ölçüt, nesnenin kavranıp hedef kabın içine bırakıldığı denemelerin oranı olacak. Yaklaşma, kavrama, taşıma ve bırakma hatalarını ayrı sayacağız. Kamera hafifçe kaydırıldığında veya nesnenin başlangıç konumu değiştiğinde başarıyı tekrar ölçeceğiz. Aynı bölümden kareler hem eğitime hem teste girmeyecek.

<a id="kod"></a>
## Kod haritası

| Dosya | Görevi |
| --- | --- |
| [dataset.py](so101_act/dataset.py) | ZIP, Parquet ve D50 yan kayıtlarını denetler |
| [kinematics.py](so101_act/kinematics.py) | MuJoCo ile robot tabanında gövde ve uç konumlarını hesaplar |
| [__main__.py](so101_act/__main__.py) | Veri seti denetimini komut satırından başlatır |
| [test_dataset.py](tests/test_dataset.py) | Geçerli, eksik ve tekrarlı kareleri sınar |
| [tests.yml](.github/workflows/tests.yml) | GitHub Actions üzerinde çevrimdışı testleri çalıştırır |

Kalibrasyonları, deney kayıtlarını ve model ağırlıklarını Git dışında tutmak için `local/` dizinini kullanın.

## Kaynaklar

- Zhao ve arkadaşları, [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://arxiv.org/abs/2304.13705) (2023). ACT yönteminin özgün yayını.
- [ACT referans uygulaması](https://github.com/tonyzhaozh/act)
- [Hugging Face LeRobot](https://github.com/huggingface/lerobot)
- [MuJoCo Menagerie · SO-101](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101)
