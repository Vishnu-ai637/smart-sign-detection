import cv2
import os

# Change this label each time
label = "please"

save_path = f"data/{label}"

if not os.path.exists(save_path):
    os.makedirs(save_path)

cap = cv2.VideoCapture(0)

count = 0

while True:
    ret, frame = cap.read()

    cv2.putText(frame, f"Collecting: {label}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Collect Data", frame)

    key = cv2.waitKey(1)

    if key == ord("s"):
        img_name = os.path.join(save_path, f"{count}.jpg")
        cv2.imwrite(img_name, frame)
        print("Saved:", img_name)
        count += 1

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()