import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import os
import random

def create_sample_image(size=(224, 224), is_normal=True):
    """Create a more realistic sample medical image"""
    # Create a blank image with a medical-like background
    img = Image.new('L', size, color=128)
    
    # Add Gaussian noise for texture
    noise = np.random.normal(0, 15, size)
    img_array = np.array(img) + noise
    img_array = np.clip(img_array, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_array)
    
    # Add medical-like features
    draw = ImageDraw.Draw(img)
    
    if is_normal:
        # Normal image: regular patterns and structures
        # Add some regular lines (like blood vessels)
        for i in range(0, size[0], 40):
            draw.line([(i, 0), (i, size[1])], fill=200, width=1)
        
        # Add some circular structures (like cells)
        for _ in range(5):
            x = random.randint(50, size[0]-50)
            y = random.randint(50, size[1]-50)
            r = random.randint(10, 30)
            draw.ellipse([x-r, y-r, x+r, y+r], outline=180, width=1)
        
        # Add some texture
        for _ in range(20):
            x = random.randint(0, size[0])
            y = random.randint(0, size[1])
            r = random.randint(2, 5)
            draw.ellipse([x-r, y-r, x+r, y+r], fill=150)
    
    else:
        # Abnormal image: irregular patterns and structures
        # Add irregular lines
        for i in range(0, size[0], 30):
            y_start = random.randint(0, size[1]//2)
            y_end = random.randint(size[1]//2, size[1])
            draw.line([(i, y_start), (i+15, y_end)], fill=200, width=2)
        
        # Add irregular shapes
        for _ in range(8):
            x = random.randint(50, size[0]-50)
            y = random.randint(50, size[1]-50)
            r = random.randint(15, 40)
            draw.ellipse([x-r, y-r, x+r, y+r], outline=180, width=2)
        
        # Add some texture variations
        for _ in range(30):
            x = random.randint(0, size[0])
            y = random.randint(0, size[1])
            r = random.randint(3, 8)
            draw.ellipse([x-r, y-r, x+r, y+r], fill=random.randint(100, 200))
    
    # Apply Gaussian blur for a more realistic look
    img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
    
    return img

# Create directories if they don't exist
os.makedirs('data/normal', exist_ok=True)
os.makedirs('data/abnormal', exist_ok=True)

# Create sample images
for i in range(10):
    # Create normal images
    img = create_sample_image(is_normal=True)
    img.save(f'data/normal/normal_{i}.jpg')
    
    # Create abnormal images
    img = create_sample_image(is_normal=False)
    img.save(f'data/abnormal/abnormal_{i}.jpg')

print("Sample images created successfully!") 