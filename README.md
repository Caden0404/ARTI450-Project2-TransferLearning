# ARTI 450 – Project 2: Transfer Learning

**Team:** Caden Raleigh, Garrett Ford, Ferris Farmer  
**Course:** ARTI 450, Ferris State University  
**Instructor:** Dr. Ayomide Afolabi

Image classification of bus, boat, and helicopter images using four pretrained ImageNet CNNs: ResNet50, VGG16, InceptionV3, and ResNet152.

## Project files

- `notebooks/`: executed Google Colab notebook with source code and saved output.
- `scripts/`: ZIP inspection and dataset preparation tools.
- `data_info/`: dataset manifest and split summary, but not the images themselves.
- `requirements.txt`: Python dependencies for local use.

## Dataset and reproducibility

The prepared dataset has 558 images: 391 train, 84 validation, and 83 test. The same splits are used for each architecture. The prepared images are stored separately in the shared OneDrive project folder in `03 - Data and References/transport_prepared_558.zip` (to be uploaded by the team). The original 1.64 GB source archive is not committed to GitHub.

The notebook was run using Google Colab. To rerun it, upload the prepared dataset ZIP into your own Google Drive (My Drive) or update the notebook’s `ARCHIVE_PATH`. Train/validation/test splits must stay fixed, and evaluation on the held-out test set should not be used to tune models.

## Editing as a group

Create a branch for changes, open a pull request, and have another teammate review it before merging. Keep the approved report and slides in the shared OneDrive folder. Do not push local image files, trained weight files, access tokens, or temporary outputs to GitHub.

## Results

The executed notebook includes the actual model evaluations. Keep the numeric results in the notebook, comparison table, report, and presentation consistent. Test-set scores describe performance on these particular 83 held-out images.
