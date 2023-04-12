Welcome to the MonteFloor_Reproduction wiki!
This wiki/blogpost will cover why the reproduction project was done, how the reproducibility was achieved, and will cover some important outputs and insights.

# Introduction
In recent months, Machine Learning has received a surge in interest. Research output within this field is only growing, and while this is a net positive, several concerning trends are also coming about as a result of this rapid growth and development [Z. C. Lipton et al., Troubling Trends in Machine Learning Scholarship]. To ensure that ML research is both transparent and reproducible, good practices need to be followed, one of which is reproducibility of results. This blogpost will cover **MonteFloor**, a state-of-the art floor plan reconstruction project, and show how some of its results were reproduced by breaking the project down into simpler blocks.

# Montefloor
MonteFloor [ref], as mentioned, is a floor plan reconstruction algorithm. 3D point clouds are used as an input, from which density maps are derived. These are then segmented into room masks by Mask R-CNN [ref], polygonised minimally (using the Ramer-Douglas-Peucker algorithm) to generate room proposals, the optimum of which is found using a Monte Carlo Tree Search algorithm.

# Reproduction Project Scope and Method
This project is done by a group of 4 for the TU Delft Deep Learning course. The scope of the project, at the beginning, was phrased as:
1. Reproduce as much of the code as feasible
2. Test generalizability to other datasets
3. Draw conclusions and insights on the method, as well as reproducibility projects in general

# Group Work Methodology and Results
The group of 4 was split on different blocks of the process.
The output, in short, is an implementation capable of polygonizing the Mask R-CNN output. While the MCTS was not implemented due to time constraints, the main outputs were that:
1. Mask R-CNN can indeed be trained on the data supplied by the MonteFloor creators, and performs well on the supplied data
2. Using a general standard Python libraries


# Difficulties Encountered in Code
Naturally, the group encountered several (inevitable0 difficulties when attempting to run the MonteFloor code. Firstly, some versions of the packages used were deprecated or old, thus had to be obtained specifically for this project, which was a major concern for some of the steps. Secondly, the datasets were not easily available on GitHub, as was the case for some of the code. This was given on request by the project authors, thus was again a minor hurdle. [need to add more to this one]
Issues and difficulties specific to the blocks reproduced will now be discussed.

## Difficulties with Mask R-CNN
Mask R-CNN is a state-of-the art model for instance segmentation in images. Thus, it is used in MonteFloor (and several other floor plan reconstruction projects) as a pre-processing step for the input data.
The first difficulty arises when attempting to train the model. The issue is with obtaining the dataset, for which intervention from the project authors was needed. 
[needs more in this section]

## Difficulties with Polygnization
Polygonization itself is simple to do with a clear output. However, it was quickly seen that there existed no set of optimal parameters (or method) with which to perform it. First, the segmented output from Mask R-CNN is not perfectly rectangular nor uniform in value across the image - for this reason, setting a lower bound for what is considered 'floor' becomes difficult. Next, the Ramer-Douglas-Peucker algorithm is used to simplify the resulting polygon - that is, reduce the number of vertices. This process relies on an `epsilon` value, which also needed to be tuned for. This again was dependent on the original polygon and Mask R-CNN output, for which reason it was difficult to set.





