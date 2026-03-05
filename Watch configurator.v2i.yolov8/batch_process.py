"""
Batch Watch Component Extractor
Process multiple watch images at once
"""

import os
import sys
from pathlib import Path
from main import WatchComponentExtractor


def batch_process_watches(input_dir, output_dir="extracted_components", file_extensions=None):
    """
    Process all watch images in a directory
    
    Args:
        input_dir: Directory containing watch images
        output_dir: Directory to save extracted components
        file_extensions: List of file extensions to process (default: jpg, jpeg, png)
    """
    if file_extensions is None:
        file_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    
    # Initialize extractor
    extractor = WatchComponentExtractor(output_dir=output_dir)
    
    # Find all watch images
    input_path = Path(input_dir)
    watch_images = []
    
    for ext in file_extensions:
        watch_images.extend(input_path.glob(f'*{ext}'))
    
    if not watch_images:
        print(f"No watch images found in {input_dir}")
        print(f"Looking for extensions: {file_extensions}")
        return
    
    print(f"\nFound {len(watch_images)} watch image(s) to process\n")
    
    # Process each image
    results_summary = []
    
    for idx, image_path in enumerate(watch_images, 1):
        print(f"\n{'#'*70}")
        print(f"Processing image {idx}/{len(watch_images)}")
        print(f"{'#'*70}\n")
        
        try:
            # Use filename (without extension) as watch name
            watch_name = image_path.stem
            
            # Process the watch
            results = extractor.process_watch_image(
                image_path=str(image_path),
                watch_name=watch_name,
                remove_bg=True,
                refine=True
            )
            
            # Create preview
            extractor.create_preview(watch_name)
            
            results_summary.append({
                'name': watch_name,
                'status': 'SUCCESS',
                'results': results
            })
            
        except Exception as e:
            print(f"ERROR processing {image_path.name}: {str(e)}")
            results_summary.append({
                'name': image_path.stem,
                'status': 'FAILED',
                'error': str(e)
            })
    
    # Print final summary
    print("\n" + "="*70)
    print("BATCH PROCESSING COMPLETE")
    print("="*70)
    
    successful = sum(1 for r in results_summary if r['status'] == 'SUCCESS')
    failed = sum(1 for r in results_summary if r['status'] == 'FAILED')
    
    print(f"\nTotal: {len(results_summary)} images")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    
    if failed > 0:
        print("\nFailed images:")
        for result in results_summary:
            if result['status'] == 'FAILED':
                print(f"  - {result['name']}: {result['error']}")
    
    print("\n" + "="*70)
    print(f"All extracted components saved to: {output_dir}")
    print("="*70)


def main():
    """Main function for batch processing"""
    
    # Default: process current directory
    if len(sys.argv) > 1:
        input_dir = sys.argv[1]
    else:
        input_dir = "."
    
    # Custom output directory
    if len(sys.argv) > 2:
        output_dir = sys.argv[2]
    else:
        output_dir = "extracted_components"
    
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    
    batch_process_watches(input_dir, output_dir)


if __name__ == "__main__":
    main()
