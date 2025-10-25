#!/usr/bin/env python3
"""
detect_heptagons.py
Detect 7-sided polygons (heptagons) in an image using OpenCV.
"""

import cv2
import numpy as np
import argparse
import sys

def parse_args():
    p = argparse.ArgumentParser(description="Detect heptagons in an image")
    p.add_argument("--image", "-i", required=True, help="Input image path (e.g., mosaic.jpg)")
    p.add_argument("--out", "-o", default="heptagons_detected.jpg", help="Output annotated image path")
    p.add_argument("--debug", action="store_true", help="Show debug windows")
    p.add_argument("--min-area", type=int, default=1000, help="Minimum contour area to consider")
    return p.parse_args()

def detect_heptagons(img, min_area=1000):
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Blur slightly to reduce noise
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Canny edge detection
    edges = cv2.Canny(blur, 50, 150)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    annotated = img.copy()
    heptagon_count = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        # Approximate contour to polygon
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        # Check if it has 7 vertices → heptagon
        if len(approx) == 7:
            heptagon_count += 1
            cv2.drawContours(annotated, [approx], -1, (0, 255, 0), 3)
            # Label it
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.putText(annotated, "Heptagon", (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return edges, annotated, heptagon_count

def main():
    args = parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print("❌ ERROR: Could not load image:", args.image)
        sys.exit(1)

    edges, annotated, count = detect_heptagons(img, min_area=args.min_area)

    cv2.imwrite(args.out, annotated)
    print(f"✅ Saved annotated image -> {args.out}")
    print(f"🟢 Detected {count} heptagon(s) in the image.")

    if args.debug:
        cv2.imshow("Original", img)
        cv2.imshow("Edges", edges)
        cv2.imshow("Heptagons Detected", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
