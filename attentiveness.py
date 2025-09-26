#
# AI-based Attentiveness Monitoring System (Version 13.0 - 5-Second Strike Buffer)
# Project for Samadhan 2.O Hackathon
# Team: [Your Team Name]
#

import cv2
import pandas as pd
import datetime
import matplotlib.pyplot as plt

# --- Configuration and Initialization ---

# Tuning parameters
SECONDS_TO_DISTRACT = 10 
WEBCAM_FPS = 30 
DISTRACTION_THRESHOLD = SECONDS_TO_DISTRACT * WEBCAM_FPS
EYE_MIN_NEIGHBORS = 5
EYEGLASS_MIN_NEIGHBORS = 6 

# --- UPDATED: Buffer is now 5 seconds ---
# The number of consecutive frames the user must be undetected before a "strike" is counted.
STRIKE_BUFFER_SECONDS = 5
STRIKE_BUFFER_FRAMES = STRIKE_BUFFER_SECONDS * WEBCAM_FPS # Approx. 5 seconds

# Load Haar Cascade models
try:
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier('haarcascade_eye.xml')
    eye_glasses_cascade = cv2.CascadeClassifier('haarcascade_eye_tree_eyeglasses.xml')
    if face_cascade.empty() or eye_cascade.empty() or eye_glasses_cascade.empty():
        raise IOError("Could not load one or more Haar cascade XML files.")
except Exception as e:
    print(f"Error: {e}")
    exit()

# Initialize webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Window and State Variables
window_name = 'Attentiveness Monitor'
cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

attentive_frames = 0
total_frames = 0
attentiveness_log = []
distraction_frames_counter = 0 
status = "ATTENTIVE"
status_color = (0, 255, 0)

# Variables for the "Three Strikes" Logic
distraction_event_counter = 0 
is_currently_inattentive = False
inattentive_frame_buffer_counter = 0

print(f"Starting monitoring with a {STRIKE_BUFFER_SECONDS}-second strike buffer... Press 'q' to quit.")

# --- Main Real-time Monitoring Loop ---
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    total_frames += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    
    is_attentive_this_frame = False

    if len(faces) > 0:
        (x, y, w, h) = faces[0]
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        
        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=EYE_MIN_NEIGHBORS)
        eyes_with_glasses = eye_glasses_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=EYEGLASS_MIN_NEIGHBORS)
        
        if len(eyes) >= 2 or len(eyes_with_glasses) >= 1:
            is_attentive_this_frame = True
            for (ex, ey, ew, eh) in eyes: cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 255), 2)
            for (ex, ey, ew, eh) in eyes_with_glasses: cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 0, 255), 2)
        
        cv2.rectangle(frame, (x, y), (x+w, y+h), status_color, 2)

    # Flicker-Resistant Three Strikes Logic
    if is_attentive_this_frame:
        # If attentive, reset all counters and flags
        inattentive_frame_buffer_counter = 0
        distraction_frames_counter = 0
        if is_currently_inattentive:
            is_currently_inattentive = False
        
        status = "ATTENTIVE"
        status_color = (0, 255, 0)
        attentive_frames += 1
        attentiveness_log.append({'timestamp': datetime.datetime.now(), 'status': 'ATTENTIVE'})
    else:
        # If user is not attentive, start the short buffer counter first
        inattentive_frame_buffer_counter += 1
        
        # A strike is only counted if the buffer is passed
        if inattentive_frame_buffer_counter > STRIKE_BUFFER_FRAMES:
            # Check if this is the start of a NEW confirmed inattentive period
            if not is_currently_inattentive:
                is_currently_inattentive = True
                distraction_event_counter += 1 # This is a "strike"
            
            # The main 10s timer ONLY starts if the strike count is 3 or more
            if distraction_event_counter >= 3:
                distraction_frames_counter += 1
                if distraction_frames_counter > DISTRACTION_THRESHOLD:
                    status = "DISTRACTED"
                    status_color = (0, 0, 255)
        
        attentiveness_log.append({'timestamp': datetime.datetime.now(), 'status': status})

    # Visual Feedback
    if is_currently_inattentive and distraction_event_counter >= 3 and status == "ATTENTIVE":
        seconds_away = distraction_frames_counter // WEBCAM_FPS
        timer_text = f"Timer: {seconds_away}s / {SECONDS_TO_DISTRACT}s"
        cv2.putText(frame, timer_text, (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

    if total_frames > 0: attentiveness_percentage = (attentive_frames / total_frames) * 100
    else: attentiveness_percentage = 100
    
    cv2.putText(frame, f"Status: {status}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, status_color, 3)
    cv2.putText(frame, f"Attentiveness: {attentiveness_percentage:.2f}%", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    
    strike_text = f"Distraction Strikes: {distraction_event_counter}"
    cv2.putText(frame, strike_text, (20, frame.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    
    cv2.imshow(window_name, frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

# --- Cleanup and Report Generation ---
print("Stopping monitor and generating report...")
cap.release()
cv2.destroyAllWindows()
# (The report generation part remains the same)
df = pd.DataFrame(attentiveness_log)
if not df.empty:
    report_filename_csv = f"attentiveness_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(report_filename_csv, index=False)
    print(f"Successfully saved report to {report_filename_csv}")
    final_statuses = df[df['status'].isin(['ATTENTIVE', 'DISTRACTED'])]
    status_counts = final_statuses['status'].value_counts()
    plt.figure(figsize=(8, 8))
    color_map = {'ATTENTIVE': 'green', 'DISTRACTED': 'red'}
    pie_colors = [color_map.get(label, 'gray') for label in status_counts.index]
    plt.pie(status_counts, labels=status_counts.index, autopct='%1.1f%%', startangle=140, colors=pie_colors)
    plt.title('Final Attentiveness Summary')
    plt.ylabel('')
    report_filename_png = f"attentiveness_summary_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(report_filename_png)
    print(f"Successfully saved summary chart to {report_filename_png}")
    plt.show()
else:
    print("No data logged. Report and chart were not generated.")
print("Process finished.")