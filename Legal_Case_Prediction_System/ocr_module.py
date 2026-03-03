import cv2
import easyocr
import os

# Initialize OCR Reader
reader = easyocr.Reader(['en'])

# Image path
image_path = "legal_docs/sample_case.png"

# Check file exists
if not os.path.exists(image_path):
    print("Legal document image not found!")
    exit()

# Read image
image = cv2.imread(image_path)

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# OCR extraction
results = reader.readtext(gray)

print("\n----- Extracted Legal Document Text -----\n")

extracted_text = ""

for (bbox, text, prob) in results:
    extracted_text += text + " "
    print(text)

print("\n---------------------------------------")