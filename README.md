# Deep Learning Class (VITMMA19) Project Work template

## Project Details

### Project Information

- **Selected Topic**: AnkleAlign
- **Student Name**: Lestyán Ádám Barnabás
- **NEPTUN**: FO6K58
- **Aiming for +1 Mark**: No

### Solution Description

This project addresses the AnkleAlign task: classifying ankle alignment from back-view leg photos into three classes – neutral, pronation, and supination. Labeled data from Label Studio (exported as a JSON file) is processed by 01-data-preprocessing.py, which maps raw labels to canonical class names, splits the dataset into train/validation/test sets, and organizes images into an ImageFolder-compatible directory structure. It also generates a metadata.csv and label_index.json to keep track of file paths and label indices.

The model is a ResNet-18 (PyTorch) with an ImageNet-pretrained backbone and a custom classification head for the three ankle classes. Training (02-training.py) uses data augmentation, Adam optimization, and class-weighted cross-entropy to handle strong class imbalance (since supination is rare in the dataset). Early stopping is based on validation accuracy, and the best checkpoint is saved as best_model.pt. Evaluation (03-evaluation.py) computes accuracy, per-class precision/recall/F1, and a confusion matrix.

### Data preparation

I merged all the provided images from the sharepoint with every image prefixed with the Neptun code of the person that submitted it. Then I removed the incorrectly provided images, like the following:
- Only one leg is visible
- Person's ankle in hidden by socks and shoes
Also I converted webp images to jpg.

### Baseline Model

For using the baseline model, switch the MODEL_ARCH parameter in the config.py to "baseline_cnn".

### Docker Instructions

This project is containerized using Docker. Follow the instructions below to build and run the solution.

#### Build

Run the following command in the root directory of the repository to build the Docker image:

```bash
docker build -t my-dl-project-work-app:1.0 .
```

#### Run

To run the solution, use the following command. You must mount your local data directory to `/app/data` inside the container.

**To capture the logs for submission (required), redirect the output to a file:**

```bash
docker run --rm --gpus all -v C:\eleresi\ut\az\adatokhoz:/data -v C:\eleresi\ut\az\outputhoz:/app/output my-dl-project-work-app:1.0 > training_log.txt 2>&1

```

*   Replace `\eleresi\ut\az\adatokhoz` with the actual path to your dataset on your host machine.
*   Replace `\eleresi\ut\az\outputhoz` with the desired path for the output
*   The `> log/training_log.log 2>&1` part ensures that all output (standard output and errors) is saved to `log/training_log.log`.
*   The container is configured to run every step (data preprocessing, training, evaluation).


### File Structure and Functions

The repository is structured as follows:

- **`src/`**: Contains the source code for the machine learning pipeline.
    - `01-data-preprocessing.py`: Scripts for loading, cleaning, and preprocessing the raw data.
    - `02-training.py`: The main script for defining the model and executing the training loop.
    - `03-evaluation.py`: Scripts for evaluating the trained model on test data and generating metrics.
    - `config.py`: Configuration file containing hyperparameters (e.g., epochs) and paths.
    - `utils.py`: Helper functions and utilities used across different scripts.

- **`notebook/`**: Contains Jupyter notebooks for analysis and experimentation.
    - `01-data-exploration.ipynb`: Notebook for initial exploratory data analysis (EDA) and visualization.
    - `02-label-analysis.ipynb`: Notebook for analyzing the distribution and properties of the target labels.

- **`log/`**: Contains log files.
    - `run.log`: Example log file showing the output of a successful training run.

- **Root Directory**:
    - `Dockerfile`: Configuration file for building the Docker image with the necessary environment and dependencies.
    - `requirements.txt`: List of Python dependencies required for the project.
    - `README.md`: Project documentation and instructions.

## Eltérések

### Eltérés 1: Adatelőkészítés

**Futtatáshoz szükséges módosítás:** A kiértékelésnél használt data foldernek nem ismerem a felépítését, én a következőképpen csináltam: A data folderemen belül van egy annotations.json, ami a Label Studio-ból exportált cimkézést tartalmazza és egy images mappa, ami az összes használt képet tartalmazza egy helyen. 
