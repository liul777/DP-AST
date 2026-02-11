# ConcentrationRecognition

This is an antibiotic concentration recognition project based on Mask R-CNN. It uses a deep learning model to perform instance segmentation on tube images, analyzing the growth percentage in different chambers to calculate the concentration gradient of antibiotics.

## Project Overview

The project implements a Mask R-CNN model using PyTorch and torchvision libraries for segmenting target regions in tube images. The training script (`Tar_train.py`) is used to train the model, and the prediction script (`Pred_final.py`) processes new images and generates concentration gradient analysis results.

Key features:
- Train a Mask R-CNN model for tube instance segmentation
- Predict and segment test images
- Calculate growth percentages and gradients
- Generate CSV outputs and visualization charts

## Dependencies

- Python 3.10
- PyTorch 2.9.1
- torchvision 0.24.1
- Pillow 11.1.0
- NumPy 2.2.6
- Matplotlib 3.7.2
- SciPy 1.16.2
- OpenCV-Python 4.12.0.88

## Installation

1. Clone or download the project to your local machine.

2. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

3. Ensure CUDA is available (if using GPU for training).

## Data Preparation

The project uses data in the `tubedata` folder:
- `target_tube2/`: Training images
- `target_tube_mask2/`: Corresponding mask images

Test data is located in the `20240924/` folder, organized by sample number, with each sample containing images for different antibiotics.

## Training the Model

Run the training script:
```
python Tar_train.py
```

The script will:
- Load the dataset
- Initialize the Mask R-CNN model
- Train for 20 epochs
- Save the model to `Model/TARModel2.pth`

## Running Prediction

Run the prediction script:
```
python Pred_final.py
```

The script will process images for the specified sample (default A1325):
- Segment control images and chamber images for each antibiotic
- Calculate growth percentages
- Apply Savitzky-Golay filtering
- Calculate gradients
- Generate CSV files and charts

## Output Files

- `output_{sample_num}.csv`: Growth percentage data
- `gradient_near_{sample_num}.csv`: Gradient data
- Visualization charts: Growth percentage curves and gradient bar charts

## Usage Instructions

1. Prepare data: Ensure the `tubedata` and `20240924` folder structures are correct.
2. Train the model: Run `Tar_train.py` to train the model.
3. Predict: Modify the `core_flow` call parameter in `Pred_final.py` and run the script.
4. View results: Check the generated CSV files and charts.

## Notes

- The model prediction threshold is set to 0.6, adjustable as needed.
- Ensure sufficient GPU memory (at least 4GB recommended).
- If CUDA errors occur, check PyTorch version and CUDA compatibility.

## License

This project is for educational and research purposes only.