import cv2
import winsound #sesli alarm için
from ultralytics import YOLO

model = YOLO("yolo11n-pose.pt")
cap = cv2.VideoCapture(0)

# COCO pose keypoint index'leri
NOSE = 0
RIGHT_WRIST = 10

KEYPOINT_CONF_THRESHOLD = 0.3 #modelin keypoint tahmin güven skorunun bu değerin altında olması durumunda o keypoint'i dikkate almayacağız

previous_status = "BEKLENİYOR" #bir önceki karedeki durum, alarmın sadece bir kez çalması için kullanılır

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1) #kamerayı yatay olarak çevir

    height, width = frame.shape[:2] #yükseklik ve genişlik değerlerini alıyor :2 olduğu için
    line_x = width // 2

    results = model.predict(frame, verbose=False)[0] #verbose False ile modelin tahmin sürecinde konsola yazdırdığı detaylı bilgileri kapatıyoruz, 
                                                     #model predict fonksiyonu birden fazla sonuç döndürebileceği için [0] ile ilk sonucu alıyoruz.
                                                     #model predict ne yapıyor: verilen frame üzerinde nesne tespiti ve pose estimation yapıyor, sonuçları results değişkenine atıyor.
    annotated_frame = results.plot()

    seller_present = False
    buyer_idx = None
    buyer_min_center_x = None

    if results.boxes is not None and len(results.boxes) > 0:
        boxes_xyxy = results.boxes.xyxy
        for i in range(len(boxes_xyxy)):
            x1, _, x2, _ = boxes_xyxy[i]
            center_x = (x1 + x2) / 2

            if center_x < line_x:
                seller_present = True
            else:
                # Sağ taraftaki kişilerden çizgiye en yakın olanı "alıcı" kabul et
                if buyer_min_center_x is None or center_x < buyer_min_center_x:
                    buyer_min_center_x = center_x
                    buyer_idx = i

    status = "BEKLENİYOR"
    reason = ""

    if buyer_idx is not None and results.keypoints is not None:
        kpts_xy = results.keypoints.xy[buyer_idx]
        kpts_conf = results.keypoints.conf[buyer_idx]

        nose_x, nose_conf = kpts_xy[NOSE][0].item(), kpts_conf[NOSE].item()
        wrist_x, wrist_conf = kpts_xy[RIGHT_WRIST][0].item(), kpts_conf[RIGHT_WRIST].item()
        nose_y = kpts_xy[NOSE][1].item()
        wrist_y = kpts_xy[RIGHT_WRIST][1].item()

        # Debug: takip edilen iki noktayi ve guven skorlarini ekranda goster
        cv2.circle(annotated_frame, (int(wrist_x), int(wrist_y)), 8, (255, 0, 255), -1)
        cv2.circle(annotated_frame, (int(nose_x), int(nose_y)), 8, (255, 255, 0), -1)
        cv2.putText(annotated_frame, f"el_conf={wrist_conf:.2f}", (20, height - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        cv2.putText(annotated_frame, f"bas_conf={nose_conf:.2f}", (20, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        head_crossed = nose_conf > KEYPOINT_CONF_THRESHOLD and nose_x < line_x
        hand_crossed = wrist_conf > KEYPOINT_CONF_THRESHOLD and wrist_x < line_x

        if head_crossed:
            status = "SAFE"
            reason = "Alıcı başını çizgiden geçirdi"
        elif hand_crossed:
            if seller_present:
                status = "SAFE"
                reason = "Satıcı varken el geçiş yaptı"
            else:
                status = "ALARM"
                reason = "Satıcı yokken sağ el çizgiden geçti!!!"

    # Alarm sesi, durum ilk kez ALARM'a geçtiğinde bir kere çalsın (her karede değil)
    if status == "ALARM" and previous_status != "ALARM":
        winsound.Beep(2500, 300)
    previous_status = status

    if status == "ALARM":
        color = (0, 0, 255)
    elif status == "SAFE":
        color = (0, 200, 0)
    else:
        color = (200, 200, 200)

    cv2.line(annotated_frame, (line_x, 0), (line_x, height), color, 3)
    cv2.putText(annotated_frame, f"SATICI: {'VAR' if seller_present else 'YOK'}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.putText(annotated_frame, f"DURUM: {status}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    if reason:
        cv2.putText(annotated_frame, reason, (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Hırsızlık Tespiti", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
