# ADIM 1: Sadece kamerayı açıp ekrana bastırmak
import cv2
import winsound 
from ultralytics import YOLO

model = YOLO("yolo11n-pose.pt")
cap = cv2.VideoCapture(0)

BURUN = 0
SAG_EL = 10
KEYPOINT_THRESHOLD = 0.5 #modelin keypoint tahmin güven skorunun bu değerin altında olması durumunda o keypoint'i dikkate almıyorum

onceki_durum = "BEKLEMEDE" #bir önceki karedeki durum, alarmın sadece bir kez çalması için kullanılır
hirsiz_id_seti = set() #önce alıcıyken satıcı tarafına geçmiş, kalıcı olarak "hırsız" işaretlenmiş kişilerin takip ID'leri
kisi_gecmis_taraf = {} #her takip ID'sinin en son hangi tarafta görüldüğü (SATICI/ALICI)
ALARM_SESİ = "C:\\Windows\\Media\\tada.wav"

def durum_bildir(pose_image, yeni_durum, mesaj, renk, olcek=1, kalinlik=2):
    #tekrar eden "durum ata + ekrana yazı bas" ikilisini tek yerde topluyor
    cv2.putText(pose_image, mesaj, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, kalinlik)
    return yeni_durum
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    yataycevir= cv2.flip(frame, 1) #kamerayı yatay olarak çeviren komut

#3.Adım Kişi Tespiti Kısmı
#önce modeli yükleyeceğim import cv2 ve yolo11n-pose.pt bunlar yukarıda döngünün
    results = model.track(yataycevir, persist=True, verbose=False)[0] #predict yerine track: her kişiye kareler arası kalıcı bir ID atanıyor
    pose_image = results.plot()

#2.ADIM: Ekranı ikiye bölme kısmı 
    h, w = pose_image.shape[:2]
    line_x = w // 2
    cv2.line(pose_image, (line_x, 0), (line_x, h), (0, 255, 0), 2)

#4.Adım satıcı ve alıcıyı tespit etme kısmı
    #satici_kontrolu: solda biri var mı, alici_kontrolu: sağdaki en yakın kişinin indexi,
    #alici_min_merkez_x: o kişinin çizgiye uzaklığı, aktif_hirsiz_solda: işaretli bir hırsız satıcı tarafında mı
    satici_kontrolu, alici_kontrolu, alici_min_merkez_x, aktif_hirsiz_solda = False, None, None, False

    kisi_id_listesi = results.boxes.id  #her tespitin kalıcı takip ID'si (henüz atanmadıysa None olabilir)

    for i in range(len(results.boxes.xyxy)):
        center_x = (results.boxes.xyxy[i][0] + results.boxes.xyxy[i][2]) / 2  #kutunun sol(x1) ve sağ(x2) kenarının ortası
        track_id = int(kisi_id_listesi[i].item()) if kisi_id_listesi is not None else None

        taraf = "SATICI" if center_x < line_x else "ALICI" #bu kişinin hangi tarafta olduğunu belirle

        onceki_taraf = kisi_gecmis_taraf.get(track_id)#burda kisi_gecmis_taraf sözlüğünden bu kişinin en son hangi tarafta görüldüğünü alıyoruz, yoksa None döner
        if track_id is not None and onceki_taraf == "ALICI" and taraf == "SATICI":
            hirsiz_id_seti.add(track_id)  # daha önce alıcıydı, şimdi satıcı tarafına geçmiş:kalıcı olarak işaretle
        if track_id is not None:
            kisi_gecmis_taraf[track_id] = taraf

        if taraf == "SATICI":
            if track_id in hirsiz_id_seti:
                aktif_hirsiz_solda = True  # işaretli hırsız hala satıcı tarafında
            else:
                satici_kontrolu = True
        else:
            if alici_min_merkez_x is None or center_x < alici_min_merkez_x:
                alici_min_merkez_x = center_x
                alici_kontrolu = i

#5.adım alıcının burun el keypointlerini tespit etme kısmı
    durum = "BEKLEMEDE"

    if aktif_hirsiz_solda:
        # işaretli hırsız satıcı tarafında olduğu sürece bu her karede yeniden tetiklenir, tek seferlik değil
        kirmizi_katman = pose_image.copy()
        cv2.rectangle(kirmizi_katman, (0, 0), (w, h), (0, 0, 255), -1)
        pose_image = cv2.addWeighted(kirmizi_katman, 0.4, pose_image, 0.6, 0)
        durum = durum_bildir(pose_image, "ALARM", "HIRSIZ SATICI BOLGESINDE!!!", (255, 255, 255), 1.3, 3)
    elif alici_kontrolu is not None and results.keypoints is not None:
        keypoints_xy = results.keypoints.xy[alici_kontrolu] #kişinin keypoint koordinatları
        keypoints_conf = results.keypoints.conf[alici_kontrolu] #kişinin keypoint güven skorları
        burun_x, burun_conf = keypoints_xy[BURUN][0].item(), keypoints_conf[BURUN].item()
        sag_el_x, sag_el_conf = keypoints_xy[SAG_EL][0].item(), keypoints_conf[SAG_EL].item()

#6.adım karar verme kısmı
        # burun_x'i sag_el_x ile değil, ikisini de line_x ile ayrı ayrı karşılaştırıyoruz
        burun_gecti = burun_conf > KEYPOINT_THRESHOLD and burun_x < line_x  # güven yeterli ve burun çizginin solunda mı
        el_gecti = sag_el_conf > KEYPOINT_THRESHOLD and sag_el_x < line_x  # güven yeterli VE el çizginin solunda mı

        # amaç: gövde gerçekten karşıya mı geçmiş, yoksa kişi sadece kafa+eliyle mi uzanmış onu ayırt etmek
        sol_sayisi = 0
        sag_sayisi = 0
        for k in range(len(keypoints_xy)):
            if k == BURUN or k == SAG_EL:
                continue
            kp_x, kp_conf = keypoints_xy[k][0].item(), keypoints_conf[k].item()
            if kp_conf > KEYPOINT_THRESHOLD:
                if kp_x < line_x:
                    sol_sayisi += 1
                else:
                    sag_sayisi += 1
        govde_sagda = sag_sayisi >= sol_sayisi  # eşitlik durumunda gövde sağda (güvenli taraf) kabul ettim

        if burun_gecti and el_gecti and not satici_kontrolu and govde_sagda:  # kafa ve el birlikte sola geçmiş ama gövdenin çoğunluğu hâlâ sağda:
            durum = durum_bildir(pose_image, "ALARM", "Dikkat: Hırsızlık Tespit Edildi!!!", (0, 0, 255), 1.3)
        elif burun_gecti: # yukarıdaki özel durum değilse kafa geçmesi kabul, direkt SAFE
            durum = durum_bildir(pose_image, "SAFE", "Normal Davranış", (0, 255, 0))
        elif el_gecti: # kafa geçmedi ama el geçtiyse, artık satici_kontrolu'ne (Adım 4'ün sonucuna) bakıyoruz
            if satici_kontrolu:  # satıcı varken el geçişi normal kabul ediliyor
                durum = durum_bildir(pose_image, "SAFE", "Normal Davranış", (0, 255, 0))
            else:   # satıcı yokken el geçtiyse gerçek alarm durumu bu
                durum = durum_bildir(pose_image, "ALARM", "Dikkat: Hırsızlık Tespit Edildi!!!", (0, 0, 255), 1.3)
    if durum == "ALARM" and onceki_durum != "ALARM": #sadece bir kez alarm çalması için önceki durum kontrolü
        winsound.PlaySound(ALARM_SESİ, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)  # Alarm sesi çal
    elif durum != "ALARM" and onceki_durum == "ALARM": #alarm durumu bittiğinde sesi durdur
        winsound.PlaySound(None, winsound.SND_PURGE)  # Alarm sesini durdur
    onceki_durum = durum
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    cv2.imshow('Hirsizlik Tespiti Uygulamam', pose_image)
cap.release()
cv2.destroyAllWindows()