import cv2

# Load the frame where you want to map slots
img = cv2.imread("../assets/frame.jpg")
clone = img.copy()

slots = []

slot_w = 90
slot_h = 40

def click(event, x, y, flags, param):
    global clone

    if event == cv2.EVENT_LBUTTONDOWN:
        x1, y1 = x, y
        x2, y2 = x + slot_w, y + slot_h

        slots.append((x1, y1, x2, y2))
        cv2.rectangle(clone, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.imshow("Map Slots", clone)

cv2.imshow("Map Slots", clone)
cv2.setMouseCallback("Map Slots", click)

cv2.waitKey(0)
cv2.destroyAllWindows()

print("\nSlots:\n")
print(slots)