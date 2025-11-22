# Road Naive Bayes Segmentation

A Naive Bayes classifier for road segmentation from images using Gaussian probability distributions.

## Installation

```bash
pip install pillow numpy matplotlib
```

## Usage

Run the segmentation script:
```bash
python segment.py
```

The script will:
1. Load training images and masks from `data/images/` and `data/masks/`
2. Train a Gaussian Naive Bayes classifier on pixel colors
3. Segment the test image (`test.jpg`)
4. Display a side-by-side comparison of the original and segmented images
5. Save the output to `test_output.png`

## Method

The implementation uses Gaussian Naive Bayes classification:
- Each pixel's RGB values are modeled as independent Gaussian distributions per class
- Classes: road, marking, sign, car, background
- Classification uses maximum posterior probability
- Road pixels are highlighted in white in the output

## Results

<div align="center">
  <table>
    <tr>
      <td align="center"><b>Test Image (Before)</b></td>
      <td align="center"><b>Segmentation Output (After)</b></td>
    </tr>
    <tr>
      <td><img src="test.jpg" width="400"/></td>
      <td><img src="test_output.png" width="400"/></td>
    </tr>
  </table>
</div>

## Project Structure

```
project/
├── data/
│   ├── images/      # Training images
│   └── masks/       # Training masks (ground truth)
├── segment.py       # Main segmentation script
├── test.jpg         # Test image
└── test_output.png # Segmentation output
```

