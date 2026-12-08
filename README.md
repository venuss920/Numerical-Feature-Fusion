# Master's Thesis Overview

# Title: Detection of Windows in Outdoor RGB Images via Camera Behavior Mode.

# Motivation and Introduction:
1. Building representation according to the CityGML standard with Level-of-detail (LOD) [1].

![image](https://github.com/user-attachments/assets/ac7bc20e-c901-4801-878d-137a1ce38a4c)

2. Germany has overall LOD2
- No facade Information

3. Thesis goal: detecting the windows (glass)
- State of the art: thermal cameras,
- New: RGB cameras + Camera behavior model.


# Research Objectives:
1. Semantic analysis of the windows (Glass).

2. Use a Pre-trained model.

3. Apply State-of-the-Art Deep learning-based models.

4. Examining the mean intersection over union.

5. Semantic analysis - -with two inputs (Numerical + Image) and segmentation as output


# Experimental Setup for Data Acquisition: - https://www.iwt-bodensee.de/mobilitaet/ 

![image](https://github.com/user-attachments/assets/b67d9c0e-5bc1-4632-a4eb-5efd88cac9ca)


   
# Considerations for Object Segmentation:
1. Multi-perspective exposures and data from events [2].

2.  Fusion approach from FGT-NET [5].


3. Fusion while performing Semantic Segmentation (which is Pixel-wise classification).


4. Transfer learning and fine-tuning  for better optimization of results.

 
5. Encoder – Pre-trained model DenseNet201 [6].


6. Decoder – U_net [7].


# Implementation - Feature Fusion (Numerical information with Image Data)
![image](https://github.com/user-attachments/assets/8d71ad1c-bf2d-476c-9bed-923164cd876c)

# Proposed Approach
![image](https://github.com/user-attachments/assets/0bfdffc0-d206-433f-b44e-6d0eb8fe3f3d)



# An instance of Numerical Feature Vector data -
The 12 columns of data are 
(Q = Quality, hdop = Horizontal Degree of 
Precision, ns = nanoseconds, IMU = Inertial Measurement Unit). Note: The table below is an 
example of an image.

![image](https://github.com/user-attachments/assets/2bb1f7ce-66f5-4ebb-a228-c8e755616856)


# Custom Dataset of window glasses. 

1. Images – standard RGB images without depth information of images rather than depth information we would use different numerical data captured from the sensors, the image captured during daytime with the approach; For a better understanding of the complicated scenarios, the image data with event information (Numerical data) in addition to the multi-view perspective of the images would be captured [2]

![image](https://github.com/user-attachments/assets/1f4d58fb-0c82-48bc-928e-231c9539aea3)


# Outcomes and Discussion

- Numerical data related to images has been fused.

- Outdoor environment – Presence of sunlight and a little bit of cloudy atmosphere.

- Multi-view viewpoints of the windows in a complex scene are captured.

- Numerical data – data from events.

- Proposed Model = almost 89 percent mean intersection over union.

- Proposed model without fusion (only image) = almost 95 percent mean intersection over union.

- U_Net with fusion = almost 78 percent mean intersection over union.

- U_net only images = almost 76 percent mean intersection over union.



## Comparison with the Proposed Architecture

The following table compares the validation performance of the standalone U-Net architecture with the proposed DenseNet201 + U-Net architecture.

| Evaluation Metric | U-Net | DenseNet201 + U-Net |
|---|---:|---:|
| Validation Dice Loss | 0.1129 | 0.0645 |
| Validation Precision | 0.9225 | 0.9759 |
| Validation Recall | 0.8505 | 0.8781 |
| Validation Mean IoU | 0.8378 | 0.9213 |

### Key Observations

- The proposed DenseNet201 + U-Net architecture achieved a higher validation Mean IoU of 0.9213 compared with 0.8378 for the standalone U-Net.
- The proposed architecture achieved higher validation precision and recall.
- The validation Dice Loss was lower for the DenseNet201-based architecture.
- The standalone U-Net demonstrated relatively stable training and validation behaviour but achieved lower overall segmentation accuracy.

## Conclusion

The experimental results demonstrate that the standalone U-Net architecture provides a reasonable baseline for window segmentation using RGB images and numerical features.

However, the proposed DenseNet201 + U-Net architecture achieves considerably better segmentation performance.

The validation Mean IoU improves from 0.8378 to 0.9213, corresponding to an improvement of approximately 8.35 percentage points.

This comparison highlights the benefits of using transfer learning with a pre-trained DenseNet201 encoder combined with a U-Net decoder for pixel-wise window segmentation.




# References:

[1] G. Gröger, T. Kolbe, A. Czerwinski, C. Nagel, and P. Henning, “Open GIS city geography markup language (City GML) encoding standard,” Aug. 2008.


[2] L. Yu et al., “Progressive Glass Segmentation,” IEEE Transactions on Image Processing, vol. 31, pp. 2920–2933, 2022, doi: 10.1109/TIP.2022.3162709. 


[3] J. Lin, Y. H. Yeung, and R. W. H. Lau, “Depth-aware Glass Surface Detection with Cross-modal Context Mining,” Jun. 2022. 


[4] H. Mei et al., “Don’t Hit Me! Glass Detection in Real-World Scenes,” in 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), IEEE, Jun. 2020, pp. 3684–3693. doi: 10.1109/CVPR42600.2020.00374.


[5] T. Zhang et al., “A Feature Fusion Method with Guided Training for Classification Tasks,” Comput Intell Neurosci, vol. 2021, pp. 1–11, Apr. 2021, doi: 10.1155/2021/6647220.


[6] G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, “Densely Connected Convolutional Networks,” Aug. 2016.


[7] O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional Networks for Biomedical Image Segmentation,” May 2015.

