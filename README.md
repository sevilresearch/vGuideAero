
# Traversability-Aware Visual Guidance Through Segmentation for UAVs in Simulated Environments

## Overview
These files are used for image segmentation and traversability analysis In a simulated Urban environment. An output video was split into its frames and labeled for ground truth. These
annotations and frames were used to further train the DeepLabV3_resnet101 model pretrained on the COCO_2017 dataset. The captured AirSim video held 656 frames total 
which were split between train, validate, and test for 420, 105, and 131 frames respectively. 

## Repository Contents

**1.** The python files used, placed in the PythonFiles folder.

**2.** The images and ground annotations as they were split for training, validation and testing. These are in the images folder inside AirSimData folder.

  * Of note, the images and their annotations are placed within their respective folders and have the same file name. **Do not change these names.**

Segementation Model used. This model was trained on the data in this repository.

## Operation Steps
In order to run this process on your own machine, these prerequisite steps are necessary. 

#### Important Notes:
These python files were created using PyCharm.

When downloading the images, ensure that they are placed in a file path outside of the user folder. This will avoid any permission issues.


#### Steps:
**1.** Download this repository.


**2.** Ensure that when you download this, the python files go into your project and the model and images go into the same folder, which does not have to be your 
   python project. Below is the filepath used for the project:

  Images: C:/Python/PytorchSegmentation/... (Replace ... with the AirSim folder in this repository)

  Model: C:/Python/PytorchSegmentation/... (Replace ... with the ModelSaves folder in this repository)

  Segmentation: C:/Python/PyTorchSegmentation/... (Create a segmentations folder with the following structure and replace ... with it)

    Segmentations/  
        morph/
        path/
        pre/
  
   Others: The python files can be placed where ever is convenient for you. However, the files will use the folder system described above, so if you change these
   locations then you need to update the lines that reference these in each file.



**3.** (Only do this if you changed the file directory from what was reccomended in step 2) Rewrite the lines in each file labeled below to reflect the paths you chose:

**AirSimDataset:**

Lines 26 and 27:

These two lines involve naming. If you didn't change the names of the folders for the images and annotations, you can disregard. otherwise, this should reflect the new names.

**AerialAnalysis:**

Line 123: This should be the location of your model

Line 124: This is an ouput file that the segmentations and path outputs go. layout described above

Line 154: This line is the location of your images.

*Note:* Line 159 changes which folder in the splits is used for analysis. Single is for specific images, test val and train were for assessing and training the model.
