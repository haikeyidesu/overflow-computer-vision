import cv2

# 1. Setup Camera
capture = cv2.VideoCapture(0)

while True:
    ret, frame = capture.read()
    if not ret:
        break

    # 2. Convert to Grayscale
    # Edge detection works best on single-channel images (no color data)
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 3. Apply Gaussian Blur
    # We blur the image slightly to remove "noise" (tiny specks)
    # If we don't do this, the sketch will look grainy and messy.
    # (7, 7) is the kernel size (must be odd numbers). Higher = Blurry
    blurred_frame = cv2.GaussianBlur(gray_frame, (7, 7), 0)

    # 4. Canny Edge Detection
    # 10 and 100 are the thresholds. 
    # Any gradient change above 100 is an edge. Below 10 is not. 
    # Between 10-100 is an edge only if connected to a strong edge.
    edges = cv2.Canny(blurred_frame, 10, 100)

    # 5. Invert the image
    # Canny gives us White lines on Black background.
    # We want Black lines on White background (like a paper sketch).
    sketch = cv2.bitwise_not(edges)

    # Show the result
    cv2.imshow('Original', frame)
    cv2.imshow('Sketch', sketch)

    # Press 'ESC' to quit
    if cv2.waitKey(1) == 27:
        break

capture.release()
cv2.destroyAllWindows()
