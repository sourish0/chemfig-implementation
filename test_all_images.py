#!/usr/bin/env python3
"""
Test script to run main.py on all PNG images in the current directory.
Outputs results for each image with clear separation.
"""

import os
import subprocess
import glob
from pathlib import Path

def run_image_test(image_path: str) -> dict:
    """
    Run main.py on a single image and capture the output.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        dict with 'success', 'output', 'error' keys
    """
    try:
        result = subprocess.run(
            ['python', 'main.py', '-i', image_path],
            capture_output=True,
            text=True,
            timeout=120  # 2 minute timeout per image
        )
        
        return {
            'success': result.returncode == 0,
            'output': result.stdout,
            'error': result.stderr,
            'returncode': result.returncode
        }
    except subprocess.TimeoutExpired:
        return {
            'success': False,
            'output': '',
            'error': 'Process timed out after 120 seconds',
            'returncode': -1
        }
    except Exception as e:
        return {
            'success': False,
            'output': '',
            'error': str(e),
            'returncode': -1
        }

def main():
    """Run tests on all PNG images in the current directory."""
    
    # Get all PNG files, sorted numerically
    png_files = sorted(glob.glob('*.png'))
    
    # Filter out any non-numeric prefixed images (keep 0.png, 1.png, etc.)
    test_images = [f for f in png_files if f[0].isdigit()]
    
    # Also include 'image.png' if it exists
    if 'image.png' in png_files:
        test_images.append('image.png')
    
    if not test_images:
        print("❌ No PNG images found in the current directory!")
        return
    
    print("="*80)
    print(f"🧪 TESTING {len(test_images)} IMAGES")
    print("="*80)
    print()
    
    results = {}
    
    for idx, image_file in enumerate(test_images, 1):
        print(f"\n{'='*80}")
        print(f"📸 TEST {idx}/{len(test_images)}: {image_file}")
        print(f"{'='*80}")
        
        # Check if file exists
        if not os.path.exists(image_file):
            print(f"⚠️  File not found: {image_file}")
            results[image_file] = {'success': False, 'error': 'File not found'}
            continue
        
        # Run the test
        print(f"🔄 Processing {image_file}...")
        result = run_image_test(image_file)
        results[image_file] = result
        
        # Display results
        if result['success']:
            print(f"✅ SUCCESS")
            print(f"\n📄 OUTPUT:")
            print("-"*80)
            print(result['output'])
            if result['error']:
                print(f"\n⚠️  STDERR (non-fatal):")
                print("-"*80)
                print(result['error'])
        else:
            print(f"❌ FAILED (exit code: {result['returncode']})")
            if result['output']:
                print(f"\n📄 STDOUT:")
                print("-"*80)
                print(result['output'])
            if result['error']:
                print(f"\n❌ ERROR:")
                print("-"*80)
                print(result['error'])
        
        print(f"{'='*80}\n")
    
    # Summary
    print("\n" + "="*80)
    print("📊 SUMMARY")
    print("="*80)
    
    successful = sum(1 for r in results.values() if r['success'])
    failed = len(results) - successful
    
    print(f"✅ Successful: {successful}/{len(results)}")
    print(f"❌ Failed: {failed}/{len(results)}")
    
    if failed > 0:
        print(f"\n❌ Failed images:")
        for img, result in results.items():
            if not result['success']:
                print(f"   - {img}: {result.get('error', 'Unknown error')[:100]}")
    
    print("="*80)
    
    # Return exit code based on results
    return 0 if failed == 0 else 1

if __name__ == '__main__':
    exit(main())
