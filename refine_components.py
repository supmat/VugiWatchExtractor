"""
Advanced Component Refinement Utilities
Additional processing capabilities for extracted watch components
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from pathlib import Path


class ComponentRefiner:
    """Advanced refinement utilities for watch components"""
    
    @staticmethod
    def remove_artifacts(image_path, output_path=None):
        """
        Remove small artifacts and clean up the alpha channel
        
        Args:
            image_path: Path to the component image
            output_path: Where to save (default: overwrites original)
        """
        img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        
        if img.shape[2] == 4:
            # Process alpha channel
            alpha = img[:, :, 3]
            
            # Remove small noise
            kernel = np.ones((3, 3), np.uint8)
            alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel)
            alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, kernel)
            
            # Smooth edges
            alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
            
            img[:, :, 3] = alpha
        
        if output_path is None:
            output_path = image_path
        
        cv2.imwrite(str(output_path), img)
        print(f"Artifacts removed: {output_path}")
        return img
    
    @staticmethod
    def enhance_colors(image_path, output_path=None, saturation=1.2, contrast=1.1, brightness=1.0):
        """
        Enhance the colors and contrast of a component
        
        Args:
            image_path: Path to the component image
            output_path: Where to save (default: adds '_enhanced' suffix)
            saturation: Saturation multiplier (1.0 = no change)
            contrast: Contrast multiplier (1.0 = no change)
            brightness: Brightness multiplier (1.0 = no change)
        """
        img = Image.open(image_path)
        
        # Enhance saturation
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(saturation)
        
        # Enhance contrast
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(contrast)
        
        # Enhance brightness
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(brightness)
        
        if output_path is None:
            path = Path(image_path)
            output_path = path.parent / f"{path.stem}_enhanced{path.suffix}"
        
        img.save(output_path)
        print(f"Colors enhanced: {output_path}")
        return img
    
    @staticmethod
    def create_shadow(image_path, output_path=None, shadow_offset=(10, 10), blur_radius=15, opacity=0.3):
        """
        Add a drop shadow to a component for web display
        
        Args:
            image_path: Path to the component image
            output_path: Where to save (default: adds '_shadow' suffix)
            shadow_offset: (x, y) offset for shadow
            blur_radius: How blurred the shadow should be
            opacity: Shadow opacity (0-1)
        """
        img = Image.open(image_path).convert('RGBA')
        
        # Create shadow layer
        shadow = Image.new('RGBA', img.size, (0, 0, 0, 0))
        
        # Extract alpha channel for shadow shape
        alpha = img.split()[3]
        
        # Create black shadow
        shadow_img = Image.new('RGBA', img.size, (0, 0, 0, int(255 * opacity)))
        shadow_img.putalpha(alpha)
        
        # Blur the shadow
        shadow_img = shadow_img.filter(ImageFilter.GaussianBlur(blur_radius))
        
        # Create final image with shadow
        final = Image.new('RGBA', 
                         (img.width + abs(shadow_offset[0]), 
                          img.height + abs(shadow_offset[1])),
                         (0, 0, 0, 0))
        
        # Paste shadow
        shadow_pos = (max(0, shadow_offset[0]), max(0, shadow_offset[1]))
        final.paste(shadow_img, shadow_pos, shadow_img)
        
        # Paste original image on top
        img_pos = (max(0, -shadow_offset[0]), max(0, -shadow_offset[1]))
        final.paste(img, img_pos, img)
        
        if output_path is None:
            path = Path(image_path)
            output_path = path.parent / f"{path.stem}_shadow{path.suffix}"
        
        final.save(output_path)
        print(f"Shadow added: {output_path}")
        return final
    
    @staticmethod
    def resize_for_web(image_path, output_path=None, max_dimension=800, quality=90):
        """
        Optimize component images for web use
        
        Args:
            image_path: Path to the component image
            output_path: Where to save (default: adds '_web' suffix)
            max_dimension: Maximum width or height in pixels
            quality: JPEG quality (1-100) for compression
        """
        img = Image.open(image_path)
        
        # Calculate new size maintaining aspect ratio
        ratio = min(max_dimension / img.width, max_dimension / img.height)
        
        if ratio < 1:  # Only resize if image is larger
            new_size = (int(img.width * ratio), int(img.height * ratio))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        
        if output_path is None:
            path = Path(image_path)
            output_path = path.parent / f"{path.stem}_web{path.suffix}"
        
        # Save with optimization
        img.save(output_path, optimize=True, quality=quality)
        
        original_size = Path(image_path).stat().st_size
        new_size = Path(output_path).stat().st_size
        reduction = (1 - new_size / original_size) * 100
        
        print(f"Web optimized: {output_path}")
        print(f"Size reduction: {reduction:.1f}%")
        return img
    
    @staticmethod
    def create_thumbnail(image_path, output_path=None, size=(200, 200)):
        """
        Create a thumbnail for component preview
        
        Args:
            image_path: Path to the component image
            output_path: Where to save (default: adds '_thumb' suffix)
            size: Thumbnail size (width, height)
        """
        img = Image.open(image_path)
        img.thumbnail(size, Image.Resampling.LANCZOS)
        
        if output_path is None:
            path = Path(image_path)
            output_path = path.parent / f"{path.stem}_thumb{path.suffix}"
        
        img.save(output_path, optimize=True)
        print(f"Thumbnail created: {output_path}")
        return img
    
    @staticmethod
    def apply_color_filter(image_path, output_path=None, color_tint=(255, 215, 0), intensity=0.3):
        """
        Apply a color tint to simulate different materials (e.g., gold, rose gold)
        
        Args:
            image_path: Path to the component image
            output_path: Where to save
            color_tint: RGB color to tint with
            intensity: How strong the tint should be (0-1)
        """
        img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        
        if img.shape[2] == 4:
            # Separate alpha channel
            bgr = img[:, :, :3]
            alpha = img[:, :, 3]
        else:
            bgr = img
            alpha = None
        
        # Create tint overlay
        tint = np.full_like(bgr, color_tint[::-1])  # BGR format
        
        # Blend original with tint
        result = cv2.addWeighted(bgr, 1 - intensity, tint, intensity, 0)
        
        # Restore alpha if present
        if alpha is not None:
            result = cv2.cvtColor(result, cv2.COLOR_BGR2BGRA)
            result[:, :, 3] = alpha
        
        if output_path is None:
            path = Path(image_path)
            tint_name = f"tint_{color_tint[0]}{color_tint[1]}{color_tint[2]}"
            output_path = path.parent / f"{path.stem}_{tint_name}{path.suffix}"
        
        cv2.imwrite(str(output_path), result)
        print(f"Color filter applied: {output_path}")
        return result


def process_all_components(components_dir, apply_enhancements=True):
    """
    Apply all refinements to all components in a directory
    
    Args:
        components_dir: Directory containing extracted components
        apply_enhancements: Whether to apply color and contrast enhancements
    """
    refiner = ComponentRefiner()
    components_path = Path(components_dir)
    
    print(f"\n{'='*60}")
    print(f"Processing all components in: {components_dir}")
    print(f"{'='*60}\n")
    
    # Process each subdirectory
    for subdir in ['dials', 'cases', 'bracelets']:
        subdir_path = components_path / subdir
        
        if not subdir_path.exists():
            continue
        
        print(f"\nProcessing {subdir}...")
        print("-" * 40)
        
        for img_file in subdir_path.glob('*_refined.png'):
            print(f"\nProcessing: {img_file.name}")
            
            # Remove artifacts
            refiner.remove_artifacts(img_file)
            
            if apply_enhancements:
                # Enhance colors
                refiner.enhance_colors(img_file)
            
            # Create web-optimized version
            refiner.resize_for_web(img_file, max_dimension=800)
            
            # Create thumbnail
            refiner.create_thumbnail(img_file, size=(200, 200))
            
            # Add shadow version for showcasing
            refiner.create_shadow(img_file)
            
            print()
    
    print(f"\n{'='*60}")
    print("All components processed!")
    print(f"{'='*60}\n")


def create_material_variations(case_image_path):
    """
    Create different material variations from a single case image
    
    Args:
        case_image_path: Path to the case component image
    """
    refiner = ComponentRefiner()
    path = Path(case_image_path)
    
    print(f"\nCreating material variations for: {path.name}\n")
    
    # Create different metal finishes
    variations = {
        'gold': ((255, 215, 0), 0.4),        # Gold tint
        'rose_gold': ((255, 195, 170), 0.35), # Rose gold tint
        'black_pvd': ((50, 50, 50), 0.5),     # Black coating
        'bronze': ((205, 127, 50), 0.4)      # Bronze tint
    }
    
    for name, (color, intensity) in variations.items():
        output_path = path.parent / f"{path.stem}_{name}{path.suffix}"
        refiner.apply_color_filter(case_image_path, output_path, color, intensity)
    
    print("\nMaterial variations created!")


if __name__ == "__main__":
    # Example usage
    print("Component Refinement Utilities")
    print("=" * 60)
    print("\n1. Process all components in extracted_components/")
    print("2. Create material variations for a specific case")
    print("\nRunning option 1...\n")
    
    # Process all components
    process_all_components("extracted_components", apply_enhancements=True)
    
    # Example: Create material variations
    case_path = "extracted_components/cases/rolex_gmt_master_case_refined.png"
    if Path(case_path).exists():
        print("\nCreating material variations...")
        create_material_variations(case_path)
