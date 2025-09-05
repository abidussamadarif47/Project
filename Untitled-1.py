import cv2
import numpy as np

def frame_pair_features(prev_frame, curr_frame):
    """
    Simple feature: mean and std of frame difference
    """
    diff = np.abs(curr_frame.astype(float) - prev_frame.astype(float))
    return np.array([np.mean(diff), np.std(diff)])

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return

    ret, prev_frame = cap.read()
    if not ret:
        print("Cannot read frame")
        return

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        features = frame_pair_features(prev_gray, gray)
        
        # Simple threshold for motion detection
        motion_threshold = 5  # tweak this if needed
        label = "Motion Detected" if features[1] > motion_threshold else "No Motion"

        cv2.putText(frame, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Motion Detection", frame)

        prev_gray = gray

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
