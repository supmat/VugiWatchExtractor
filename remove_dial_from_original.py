"""
Remove dial from the original watch image
Creates the original photo but with dial area made transparent
"""

from PIL import Image
import cv2
import numpy as np
from pathlib import Path

def remove_dial_from_original(watch_name):
    """
    Take the original watch image and remove only the dial area
    Keeps everything else (case, bracelet, lugs) intact
    
    Args:
        watch_name: Name of the watch (e.g., 'rolex_gmt_master')
    """
    
    # Paths
    base_dir = Path("extracted_components")
    original_path = base_dir / f"{watch_name}_no_background.png"
    output_path = base_dir / f"{watch_name}_original_no_dial.png"
    
    print(f"Removing dial from original watch image: {watch_name}")
    
    if not original_path.exists():
        print(f"Error: Original image not found at {original_path}")
        return
    
    # Load original image
    img = Image.open(original_path).convert("RGBA")
    img_array = np.array(img)
    
    # Convert to BGR for OpenCV
    bgr = cv2.cvtColor(img_array[:, :, :3], cv2.COLOR_RGB2BGR)
    alpha = img_array[:, :, 3]
    
    # Convert to grayscale for circle detection
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    
    # Find the dial circle
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=100,
        param1=50,
        param2=30,
        minRadius=50,
        maxRadius=300
    )
    
    # Create result image (start with original)
    result_rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
    result_rgba[:, :, 3] = alpha.copy()
    
    # Remove dial area (make transparent)
    if circles is not None:
        circles = np.uint16(np.around(circles))
        circle = circles[0, 0]
        dial_x, dial_y, dial_r = circle
        
        # Create mask for dial area
        dial_mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(dial_mask, (dial_x, dial_y), dial_r - 5, 255, -1)
        
        # Make dial area transparent
        result_rgba[:, :, 3][dial_mask == 255] = 0
        
        print(f"   Dial removed at position: ({dial_x}, {dial_y}), radius: {dial_r}")
    else:
        print("   Warning: Could not detect dial circle")
    
    # Save
    result_img = Image.fromarray(result_rgba)
    result_img.save(output_path)
    
    print(f"✅ Original watch without dial saved to: {output_path}")
    print(f"   Structure: Complete watch (case + bracelet + lugs) with transparent dial area")
    
    return result_img

if __name__ == "__main__":
    watch_name = "rolex_gmt_master"
    
    result = remove_dial_from_original(watch_name)
    
    if result:
        print("\n" + "="*60)
        print("SUCCESS!")
        print("="*60)
        print("\nCreated: Original watch photo with dial area removed")
        print("Result: Complete watch structure with transparent dial center")
