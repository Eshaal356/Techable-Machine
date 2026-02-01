import io
from PIL import Image

# Create a dummy image
img = Image.new('RGB', (100, 100), color = 'red')
img_byte_arr = io.BytesIO()
img.save(img_byte_arr, format='PNG')
img_byte_arr.seek(0)

# Simulate the bug
# 1. Open image (moves pointer)
try:
    print(f"Original position: {img_byte_arr.tell()}")
    opened_img = Image.open(img_byte_arr)
    print(f"Position after open: {img_byte_arr.tell()}")
    
    # 2. Read bytes (should be truncated if pointer moved)
    data = img_byte_arr.read()
    print(f"Read {len(data)} bytes")
    
    # 3. Try to open from read bytes
    new_img = Image.open(io.BytesIO(data))
    print("Successfully opened image from read bytes")
except Exception as e:
    print(f"Caught expected error: {e}")

# Verify fix
print("\nVerifying fix...")
img_byte_arr.seek(0) # Reset simulation
try:
    opened_img = Image.open(img_byte_arr)
    
    # FIX: Seek before read
    img_byte_arr.seek(0)
    data = img_byte_arr.read()
    print(f"Read {len(data)} bytes after seek(0)")
    
    new_img = Image.open(io.BytesIO(data))
    print("Successfully opened image with fix")
except Exception as e:
    print(f"Verification failed: {e}")
