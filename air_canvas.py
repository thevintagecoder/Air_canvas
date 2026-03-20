import cv2
import numpy as np
import mediapipe as mp
import time # Added for the save file naming

# ==========================================
# 1. SETUP AND CONFIGURATION
# ==========================================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720) 

# Colors
COLOR_GOLD = (0, 215, 255)
COLOR_SILVER = (230, 230, 230)
COLOR_PINK = (180, 105, 255)

draw_color = COLOR_GOLD
brush_thickness = 18

# The Drawing Stabilizer
SMOOTHING_FACTOR = 0.3 
px, py = 0, 0 

# Canvas and previous points
imgCanvas = np.zeros((720, 1280, 3), np.uint8)
xp, yp = 0, 0

# ==========================================
# 2. MAIN LOOP
# ==========================================
while True:
    success, img = cap.read()
    if not success:
        break
        
    img = cv2.resize(img, (1280, 720))
    img = cv2.flip(img, 1)

    # UI Palette
    cv2.rectangle(img, (20, 20), (170, 90), COLOR_GOLD, cv2.FILLED)
    cv2.putText(img, "Gold", (60, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)
    
    cv2.rectangle(img, (190, 20), (340, 90), COLOR_SILVER, cv2.FILLED)
    cv2.putText(img, "Silver", (215, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)
    
    cv2.rectangle(img, (360, 20), (510, 90), COLOR_PINK, cv2.FILLED)
    cv2.putText(img, "Pink", (405, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)
    
    cv2.rectangle(img, (530, 20), (680, 90), (0, 0, 0), cv2.FILLED)
    cv2.rectangle(img, (530, 20), (680, 90), (255, 255, 255), 2)
    cv2.putText(img, "Clear", (570, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    # ==========================================
    # 3. HAND TRACKING & DRAWING LOGIC
    # ==========================================
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            lmList = []
            for id, lm in enumerate(hand_landmarks.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append([id, cx, cy])

            if len(lmList) != 0:
                raw_x, raw_y = lmList[8][1], lmList[8][2]
                x2, y2 = lmList[12][1], lmList[12][2]
                
                # --- APPLY STABILIZER MATH TO INDEX FINGER ---
                if px == 0 and py == 0:
                    px, py = raw_x, raw_y
                    
                px = px + SMOOTHING_FACTOR * (raw_x - px)
                py = py + SMOOTHING_FACTOR * (raw_y - py)
                x1, y1 = int(px), int(py)

                # --- NEW: STRICT FINGER CHECKING ---
                # Check all 4 fingers (Index, Middle, Ring, Pinky)
                tipIds = [8, 12, 16, 20]
                fingers = []
                for id in range(4):
                    if lmList[tipIds[id]][2] < lmList[tipIds[id] - 2][2]:
                        fingers.append(1)
                    else:
                        fingers.append(0)

                # --- SELECTION MODE --- (Index and Middle are up)
                if fingers[0] == 1 and fingers[1] == 1:
                    xp, yp, px, py = 0, 0, 0, 0 # Lift brush AND reset stabilizer
                    
                    if raw_y < 100:
                        if 20 < raw_x < 170: draw_color = COLOR_GOLD
                        elif 190 < raw_x < 340: draw_color = COLOR_SILVER
                        elif 360 < raw_x < 510: draw_color = COLOR_PINK
                        elif 530 < raw_x < 680: imgCanvas = np.zeros((720, 1280, 3), np.uint8)
                            
                    cv2.rectangle(img, (raw_x, raw_y - 25), (x2, y2 + 25), draw_color, cv2.FILLED)

                # --- DRAWING MODE --- (ONLY Index is up, all others MUST be down)
                elif fingers[0] == 1 and fingers[1] == 0 and fingers[2] == 0 and fingers[3] == 0:
                    cv2.circle(img, (x1, y1), 8, (255,255,255), cv2.FILLED, cv2.LINE_AA)
                    
                    if xp == 0 and yp == 0:
                        xp, yp = x1, y1

                  
                    cv2.line(imgCanvas, (xp, yp), (x1, y1), draw_color, brush_thickness, cv2.LINE_AA)
                    cv2.circle(imgCanvas, (x1, y1), brush_thickness // 2, draw_color, cv2.FILLED, cv2.LINE_AA)
                    
                    
                    core_thickness = int(brush_thickness / 2.5)
                    cv2.line(imgCanvas, (xp, yp), (x1, y1), (255, 255, 255), core_thickness, cv2.LINE_AA)
                    cv2.circle(imgCanvas, (x1, y1), core_thickness // 2, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)
                    
                    xp, yp = x1, y1
                
                # --- ANY OTHER STATE --- (Fist, open hand, peace sign, etc.)
                else:
                    xp, yp, px, py = 0, 0, 0, 0 # Lift brush

    else:
        xp, yp, px, py = 0, 0, 0, 0

    # ==========================================
    # 4. BLENDING & GLOW EFFECT
    # ==========================================
    blurred_canvas = cv2.GaussianBlur(imgCanvas, (15, 15), 0)
    img = cv2.add(img, blurred_canvas)

    cv2.imshow("Glow Air Canvas", img)
    
    # ==========================================
    # 5. KEYBOARD CONTROLS
    # ==========================================
    key = cv2.waitKey(1) & 0xFF
    
    # Press 'q' to quit
    if key == ord('q'):
        break
        
    # Press 's' to save the image
    elif key == ord('s'):
        file_name = f"NeonCanvas_{int(time.time())}.png"
        cv2.imwrite(file_name, img)
        print(f"Masterpiece saved as {file_name}!")

cap.release()
cv2.destroyAllWindows()