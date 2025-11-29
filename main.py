import cv2
import numpy as np
from collections import deque
import pygame
import mediapipe as mp

# ------------~`~~-------------
# Configuration (tweak me)
# -------------------------
# Eye Aspect Ratio threshold below which eye is considered "closed"
# !!!!!!! play around and adjust this value for suitable EAR ratio when eye is closed. !!!!!!
EAR_THRESHOLD = 1/7 #6/7 is not a good starting point
# Number of consecutive frames with EAR < threshold to trigger alarm
# change this if you want to increase duration of eye closed before detecting
CONSEC_FRAMES = 20
SMOOTH_WINDOW = CONSEC_FRAMES           # Moving average window for EAR to reduce flicker, inially set to 6
# -------------------------

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
pygame.mixer.init()
wakeywakey = pygame.mixer.Sound("danger-alarm-sound-effect-meme.mp3")
channel1 = pygame.mixer.Channel(0)

# Mediapipe face mesh indices for eyes (commonly used)
# landmarks for left eye used to compute EAR
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [263, 387, 385, 362, 380, 373]  # landmarks for right eye


def landmark_to_point(landmark, w, h):
    '''Takes a landmark and returns a coordinate point (x, y) adjusted to w(idth) and h(eight) of camera frame'''
    return np.array([int(landmark.x * w), int(landmark.y * h)], dtype=np.float32)


def eye_aspect_ratio(landmarks, indices, w, h):
    # EAR is eye aspect ratio
    """
    Compute EAR using six landmarks similar to the classic formula:
    EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    """
    pts = [landmark_to_point(landmarks[i], w, h) for i in indices]
    p1, p2, p3, p4, p5, p6 = pts
    # vertical distances
    v1 = np.linalg.norm(p2 - p6)
    v2 = np.linalg.norm(p3 - p5)
    # horizontal distance
    hdist = np.linalg.norm(p1 - p4)
    if hdist == 0:
        return 0.0 # fail-safe
    ear = (v1 + v2) / (2.0 * hdist)
    return ear


def main():
    cap = cv2.VideoCapture(0) # capture caemera, 0 for default camera
    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        return

    ear_history = deque(maxlen=SMOOTH_WINDOW)
    counter = 0
    alarm_on = False

    with mp_face_mesh.FaceMesh(static_image_mode=False,
                               max_num_faces=1,
                               refine_landmarks=True,
                               min_detection_confidence=0.5,
                               min_tracking_confidence=0.5) as face_mesh:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Can't read from camera.")
                break

            h, w = frame.shape[:2]
            # flip horizontally so it feels like a mirror (optional)
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # convert BGR to RGB color space

            results = face_mesh.process(rgb_frame)

            if results.multi_face_landmarks: # if face is detected, reading all values
                face_landmarks = results.multi_face_landmarks[0].landmark

                left_ear = eye_aspect_ratio(face_landmarks, LEFT_EYE_IDX, w, h)
                right_ear = eye_aspect_ratio(face_landmarks, RIGHT_EYE_IDX, w, h)
                ear = (left_ear + right_ear) / 2.0 # getting the average EAR

                ear_history.append(ear)
                smooth_ear = float(np.mean(ear_history))

                # Draw EAR on frame
                cv2.putText(frame, f"EAR: {smooth_ear:.3f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if smooth_ear > EAR_THRESHOLD else (0, 0, 255), 2)

                # Check drowsiness
                # hihi! create code that detects if the EAR value (smooth_ear) is less than the EAR threshold! increase the counter pls <3
                # - kayden dua (probably) p.s: all variables are already created, if you check the code!

                if smooth_ear < EAR_THRESHOLD:
                    counter += 1
                else:
                    counter = 0
                    alarm_on = False
                    channel1.stop() # stop alarm if eyes are open, so audio file will not keep playing

                if counter >= CONSEC_FRAMES and not alarm_on:
                    alarm_on = True

                # Visual alert
                if alarm_on:
                    cv2.putText(frame, "WAKE UP!", (10, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                    if not channel1.get_busy():
                        channel1.play(wakeywakey)
            else:
                # no face detected: reset counters and show message
                ear_history.clear()
                counter = 0
                alarm_on = False
                cv2.putText(frame, "No face", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            cv2.imshow("Drowsiness Detector", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # 'q' or ESC to quit
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
