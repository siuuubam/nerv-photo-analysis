from transformers import pipeline
from PIL import Image

print("Loading model...")
detector = pipeline("image-classification", model="Organika/sdxl-detector")
print("Model loaded.")
image_path = r"C:\Users\shubham\Downloads\Phone Link\1000222778.jpg"
image = Image.open(image_path).convert("RGB")
results = detector(image)

print("\nResults:")
for r in results:
    print(f"  {r['label']}: {r['score']:.4f}")