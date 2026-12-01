# Hırsızlık Tespiti (Pose Estimation ile)

Bir tezgâhın iki tarafında satıcı ve alıcı olduğu bir senaryoda, alıcının satıcı yokken tezgâhın öbür tarafına uzanmasını yakalayıp alarm veren bir uygulama.

**Kullandıklarım:** Python, OpenCV, Ultralytics YOLO11n-pose, `winsound`

## İzlediğim yol
1. Kamera görüntüsünü dikey bir çizgiyle ikiye böldüm: sol taraf **satıcı**, sağ taraf **alıcı** bölgesi.
2. YOLO11n-pose ile her kişinin vücut eklem noktalarını (keypoint) buldum. Kişinin kutusunun merkezine bakarak hangi tarafta olduğunu belirledim.
3. Alıcının **burun** ve **sağ bilek** noktalarını takip ettim. Güven skoru düşük noktaları dikkate almadım.
4. Karar kuralları:
   - Alıcı başını çizgiden geçirdiyse normal kabul ettim (satıcıyla konuşuyor).
   - Sağ eli çizgiyi geçti ama satıcı oradaysa yine normal.
   - Satıcı yokken eli çizgiyi geçtiyse **alarm**.
5. `tespit2/kendim_yaziyorum.py` dosyasında aynı uygulamayı sıfırdan tekrar yazıp geliştirdim:
   - `predict` yerine `track` kullandım. Böylece her kişiye kareler arasında kalıcı bir ID atanıyor.
   - Alıcı tarafından satıcı tarafına geçen kişiyi kalıcı olarak "hırsız" işaretledim. O kişi satıcı bölgesinde kaldığı sürece ekran kırmızıya dönüyor.
   - Gövdedeki diğer eklem noktalarının çoğunluğu hâlâ sağdaysa ve yalnızca baş ve el uzanıyorsa bunu da şüpheli sayan bir kontrol ekledim.
   - Alarm sesi, durum değişince bir kez başlayıp bitecek şekilde çalışıyor.

## Sonuç
Tek bir webcam ile, ek bir model eğitmeden, sadece eklem noktalarının çizgiye göre konumuna bakarak basit ama çalışan bir hırsızlık uyarı sistemi elde ettim. En zor kısım, normal bir uzanmayı hırsızlıktan ayırmaktı; bunu baş, el ve gövde noktalarını birlikte değerlendirerek çözdüm.

## Çalıştırma
```bash
pip install -r requirements.txt
python theft_detection.py          # ilk sürüm
python tespit2/kendim_yaziyorum.py # geliştirilmiş sürüm
```
- Webcam gerekir. Model dosyası (`yolo11n-pose.pt`) ilk çalıştırmada otomatik indirilir.
- Alarm sesi için `winsound` kullandığım için uygulama **Windows**'ta çalışır.
- Çıkmak için `q` tuşuna basın.
